"""What MEDIC accepts, what it says about the rest, and what it saves."""

import gzip
import json
import logging
import os
import tracemalloc
from typing import Any

import nibabel as nib
import numpy as np
import pytest

import warpkit.distortion as distortion
import warpkit.unwrap as unwrap_module
from warpkit._svd_filter import svd_filtering
from warpkit.debug import DebugOptions, DebugWriter
from warpkit.distortion import medic
from warpkit.scripts._metadata import (
    frames_without_noise,
    load_acquisition_from_metadata,
)
from warpkit.scripts._outputs import check_series_outputs
from warpkit.scripts._warp_io import write_output
from warpkit.scripts.compute_fieldmap import compute_fieldmap
from warpkit.scripts.compute_fieldmap import main as compute_fieldmap_main
from warpkit.scripts.convert_fieldmap import convert_fieldmap
from warpkit.scripts.convert_warp import convert_warp as convert_warp_files
from warpkit.scripts.medic import main as medic_main
from warpkit.scripts.medic import medic as medic_to_files
from warpkit.scripts.unwrap_phase import main as unwrap_main
from warpkit.scripts.unwrap_phase import unwrap_phase as unwrap_to_files
from warpkit.unwrap import (
    compute_field_maps,
    unwrap_and_compute_field_maps,
    unwrap_phases,
)
from warpkit.utilities import (
    compute_jacobian_determinant,
    convert_warp,
    displacement_field_to_map,
    displacement_map_to_field,
    displacement_maps_to_field_maps,
    field_maps_to_displacement_maps,
    invert_displacement_field,
    invert_displacement_maps,
)


def _first_frames(images, n_frames, change=lambda data: None):
    """Return the first frames as float32 images in memory, after ``change``."""
    out = []
    for img in images:
        data = np.asarray(img.dataobj[..., :n_frames]).astype(np.float32)
        change(data)
        out.append(nib.Nifti1Image(data, img.affine))
    return out


@pytest.fixture
def acquisition(test_data) -> dict[str, Any]:
    return {
        "tes": test_data["tes"],
        "total_readout_time": test_data["total_readout_time"],
        "phase_encoding_direction": test_data["phase_encoding_direction"],
    }


# ---------------------------------------------------------------------------
# saved data types
# ---------------------------------------------------------------------------


def test_medic_saves_what_it_computed(test_data, acquisition, tmp_path):
    """The files hold the results exactly, not in the phase images' uint16."""
    assert test_data["phase"][0].get_data_dtype() == np.uint16
    images = medic(test_data["phase"], test_data["mag"], frames=[0, 1], **acquisition)
    for img in images:
        path = tmp_path / "saved.nii"
        img.to_filename(path)
        saved = nib.Nifti1Image.from_filename(path)
        assert saved.get_data_dtype() == np.float32
        np.testing.assert_array_equal(saved.dataobj, img.dataobj)
        assert np.count_nonzero(np.asarray(saved.dataobj) == 0) > 0


def test_unwrapped_phase_is_saved_as_float(test_data):
    unwrapped, masks = unwrap_phases(
        test_data["phase"], test_data["mag"], test_data["tes"], frames=[0]
    )
    assert [img.get_data_dtype() for img in unwrapped] == [np.float32] * 3
    native = compute_field_maps(
        unwrapped,
        masks,
        [img.slicer[..., :1] for img in test_data["mag"]],
        test_data["tes"],
    )
    assert native.get_data_dtype() == np.float32


def test_conversions_of_integer_images_are_saved_as_float(tmp_path):
    data = np.arange(125, dtype=np.int16).reshape(5, 5, 5)
    img = nib.Nifti1Image(data, np.eye(4))
    field = nib.Nifti1Image(np.stack([data] * 3, axis=-1), np.eye(4))
    results = [
        field_maps_to_displacement_maps(img, 0.05, "j"),
        displacement_maps_to_field_maps(img, 0.05, "j"),
        displacement_field_to_map(field, axis="j", format="itk"),
        compute_jacobian_determinant(field),
    ]
    assert [r.get_data_dtype() for r in results] == [np.float32] * 4
    assert img.get_data_dtype() == np.int16

    for frames, names in (([img, img], ["all"]), ([img, img], ["a", "b"])):
        paths = [str(tmp_path / f"{name}.nii") for name in names]
        write_output(frames, paths, "map")
        for path in paths:
            assert nib.Nifti1Image.from_filename(path).get_data_dtype() == np.float32


@pytest.mark.parametrize("stored", [np.int16, np.float32, np.float64])
def test_output_types_do_not_depend_on_the_input_type(test_data, acquisition, stored):
    """Results are saved as float32 after float64 input too."""

    def store(images):
        out = _first_frames(images, 2)
        for img in out:
            img.set_data_dtype(stored)
        return out

    phase, mag = store(test_data["phase"]), store(test_data["mag"])
    unwrapped, masks = unwrap_phases(phase, mag, test_data["tes"])
    results = [*medic(phase, mag, **acquisition), *unwrapped]
    assert [img.get_data_dtype() for img in results] == [np.float32] * 6
    assert masks.get_data_dtype() == np.uint8


def test_float64_data_is_saved_as_float64():
    data = np.linspace(0, 1, 27).reshape(3, 3, 3)
    img = nib.Nifti1Image(data, np.eye(4))
    assert img.get_data_dtype() == np.float64
    result = field_maps_to_displacement_maps(img, 0.05, "j")
    assert result.get_data_dtype() == np.float64


def test_debug_images_are_saved_as_computed(tmp_path):
    grid = nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.uint16), np.eye(4))
    writer = DebugWriter(DebugOptions(directory=tmp_path), grid)
    data = np.linspace(-1, 1, 27, dtype=np.float32).reshape(3, 3, 3)
    writer.save("offset", data, 0)
    (path,) = tmp_path.iterdir()
    saved = nib.Nifti1Image.from_filename(path)
    assert saved.get_data_dtype() == np.float32
    np.testing.assert_array_equal(saved.dataobj, data)
    path.unlink()

    masks = np.array([0, 1, 2] * 9, dtype=np.int8).reshape(3, 3, 3)
    writer.save("masks", masks)
    (path,) = tmp_path.iterdir()
    saved = nib.Nifti1Image.from_filename(path)
    assert saved.get_data_dtype() == np.uint8
    np.testing.assert_array_equal(saved.dataobj, masks)


# ---------------------------------------------------------------------------
# noise frames
# ---------------------------------------------------------------------------


def test_noise_frames_are_never_read(test_data_paths, acquisition, tmp_path):
    """Leaving frames out gives what a file without them gives."""
    inputs: dict[str, Any] = {
        "phase": test_data_paths["phase"],
        "magnitude": test_data_paths["mag"],
    }
    trimmed = medic_to_files(
        **inputs, **acquisition, noise_frames=12, out_prefix=tmp_path / "trimmed"
    )
    short: dict[str, Any] = {
        key: [nib.Nifti1Image.from_filename(p).slicer[..., :3] for p in paths]
        for key, paths in inputs.items()
    }
    expected = medic_to_files(**short, **acquisition, out_prefix=tmp_path / "short")
    for name in ("fieldmap_native", "displacement_map", "fieldmap"):
        a, b = (
            nib.Nifti1Image.from_filename(getattr(r, name)) for r in (trimmed, expected)
        )
        assert a.shape[-1] == 3
        np.testing.assert_array_equal(a.dataobj, b.dataobj)


@pytest.mark.parametrize("command", ["medic", "unwrap_phase"])
def test_noise_frames_do_not_load_the_series(
    test_data_paths, acquisition, tmp_path, monkeypatch, command
):
    """The frames are read one at a time, not copied into memory first."""
    inputs: dict[str, Any] = {"phase": [], "magnitude": []}
    for key, paths in (
        ("phase", test_data_paths["phase"]),
        ("magnitude", test_data_paths["mag"]),
    ):
        for i, path in enumerate(paths):
            source = nib.Nifti1Image.from_filename(path)
            copy = tmp_path / f"{key}{i}.nii"
            source.to_filename(copy)
            inputs[key].append(copy)
    n_voxels = np.prod(nib.Nifti1Image.from_filename(inputs["phase"][0]).shape)

    class ReachedError(Exception):
        pass

    def stop(phase, mag, *args, frames, **kwargs):
        assert frames == list(range(14))
        assert phase[0].shape[-1] == mag[0].shape[-1] == 15
        raise ReachedError

    import warpkit.scripts.medic as medic_script
    import warpkit.scripts.unwrap_phase as unwrap_script

    monkeypatch.setattr(medic_script, "_medic_distortion", stop)
    monkeypatch.setattr(unwrap_script, "unwrap_phases", stop)
    run, parameters = {
        "medic": (medic_to_files, acquisition),
        "unwrap_phase": (unwrap_to_files, {"tes": acquisition["tes"]}),
    }[command]
    tracemalloc.start()
    try:
        with pytest.raises(ReachedError):
            run(**inputs, **parameters, noise_frames=1, out_prefix=tmp_path / "out")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # less than a single echo in its two bytes per voxel
    assert peak < 2 * n_voxels


def test_frames_without_noise_checks_every_image():
    series = nib.Nifti1Image(np.zeros((2, 2, 2, 5), dtype=np.float32), np.eye(4))
    volume = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    assert frames_without_noise([series], 0) is None
    assert frames_without_noise([series], 2) == [0, 1, 2]
    with pytest.raises(ValueError, match="requires 4D images; image #1"):
        frames_without_noise([series, volume], 1)


# ---------------------------------------------------------------------------
# NaN and infinite values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["phase", "mag"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_background_counts_as_zero(
    test_data, acquisition, caplog, which, value
):
    def put(what):
        def change(data):
            data[0, 0, 0, 0] = what

        return change

    def run(what):
        images = {k: _first_frames(test_data[k], 2) for k in ("phase", "mag")}
        images[which] = _first_frames(test_data[which], 2, put(what))
        return medic(**images, **acquisition)

    # a phase of 0 is the middle of the range, which goes from -4096 to 4094
    expected = run(-1.0 if which == "phase" else 0.0)
    with caplog.at_level(logging.WARNING, logger="warpkit"):
        caplog.clear()
        result = run(value)
    for a, b in zip(result, expected, strict=True):
        np.testing.assert_array_equal(a.dataobj, b.dataobj)
    messages = [r.message for r in caplog.records if "NaN" in r.message]
    assert len(messages) == 1
    assert "1 of 2 frames" in messages[0]


def test_phase_without_finite_values_is_an_error(test_data, acquisition):
    def erase(data):
        data[:] = np.nan

    phase = _first_frames(test_data["phase"], 2, erase)
    mag = _first_frames(test_data["mag"], 2)
    with pytest.raises(ValueError, match="no frame has finite phase values"):
        medic(phase, mag, **acquisition)


@pytest.mark.parametrize("dropped", [[np.nan], [0, np.nan], [np.nan, 0]])
def test_a_run_may_start_with_dropped_volumes(test_data, dropped):
    def drop(data):
        for t, value in enumerate(dropped):
            data[..., t] = value

    n = len(dropped)
    tes = test_data["tes"]
    mag = _first_frames(test_data["mag"], n + 2)
    options = DebugOptions(save=(), skip=("filtering",))
    later = list(range(n, n + 2))
    expected = unwrap_and_compute_field_maps(
        _first_frames(test_data["phase"], n + 2), mag, tes, frames=later, debug=options
    )
    phase = _first_frames(test_data["phase"], n + 2, drop)
    result = unwrap_and_compute_field_maps(phase, mag, tes, debug=options)
    assert not np.any(result.dataobj[..., :n])
    np.testing.assert_array_equal(result.dataobj[..., n:], expected.dataobj)


def test_series_of_different_length_are_an_error():
    """However long they are."""
    rng = np.random.default_rng(0)
    data = rng.integers(1, 4096, (3, 3, 3, 1101)).astype(np.int16)
    phase = [nib.Nifti1Image(data[..., :1100], np.eye(4))] * 2
    mag = [nib.Nifti1Image(data, np.eye(4))] * 2
    with pytest.raises(ValueError, match="do not all match"):
        unwrap_phases(phase, mag, [14.0, 38.0])
    with pytest.raises(ValueError, match="phase and magnitude of echo 1 differ"):
        medic(phase, mag, [14.0, 38.0], 0.05, "j")


# ---------------------------------------------------------------------------
# wrong parameters
# ---------------------------------------------------------------------------


def _unwrapped_echoes(n_frames):
    """Return images for compute_field_maps, one echo for each number of frames."""
    shapes = [(4, 4, 4, n) for n in n_frames]
    images = [nib.Nifti1Image(np.ones(s, np.float32), np.eye(4)) for s in shapes]
    mag = [images[0]] * len(images)
    return images, nib.Nifti1Image(np.ones(shapes[0], np.int8), np.eye(4)), mag


@pytest.mark.parametrize("n_frames", [2, 4])
def test_unwrapped_echoes_of_different_length_are_an_error(n_frames):
    images = _unwrapped_echoes([3, n_frames])
    with pytest.raises(ValueError, match="same shape for every echo"):
        compute_field_maps(*images, [14.0, 38.0], filtering=False)


def test_field_maps_need_valid_echo_times(caplog):
    images = _unwrapped_echoes([3, 3])
    for te in (0.0, -14.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and above 0"):
            compute_field_maps(*images, [te, 38.0], filtering=False)
    compute_field_maps(*images, [14.0, 38.0], filtering=False)
    assert "unusually small" not in caplog.text
    compute_field_maps(*images, [0.014, 0.038], filtering=False)
    assert "unusually small" in caplog.text


@pytest.mark.parametrize(("in_seconds", "warns"), [(False, True), (True, False)])
def test_a_sidecar_with_echo_times_in_ms_gives_a_warning(
    tmp_path, caplog, in_seconds, warns
):
    tes = np.array([14.2, 38.9])
    if in_seconds:
        tes /= 1000
    for i, te in enumerate(tes):
        (tmp_path / f"{i}.json").write_text(json.dumps({"EchoTime": te}))
    paths = [tmp_path / f"{i}.json" for i in range(2)]
    read, _, _ = load_acquisition_from_metadata(paths, require_trt_pe=False)
    compute_field_maps(*_unwrapped_echoes([3, 3]), read, filtering=False)
    assert ("which is unusually long" in caplog.text) == warns


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"frames": [0, 7]}, r"frames \[7\] are out of range; .* 2 frame"),
        ({"frames": [-3]}, r"frames \[-3\] are out of range"),
        ({"frames": []}, "frames is empty"),
        ({"tes": [14.0, 14.0]}, "its own echo time; got 14, 14 ms"),
        ({"tes": [14.0]}, "at least two echoes"),
        ({"tes": []}, "at least two echoes are needed; got 0"),
        ({"tes": [0.0, 38.0]}, "finite and above 0; got 0, 38 ms"),
        ({"tes": [-14.0, 38.0]}, "finite and above 0"),
        ({"tes": [14.0, np.nan]}, "finite and above 0"),
        ({"tes": [14.0, np.inf]}, "finite and above 0"),
    ],
)
def test_wrong_frames_and_echo_times_are_named(monkeypatch, change, match):
    """Before any work, and without blaming noise frames."""
    img = nib.Nifti1Image(np.zeros((4, 4, 4, 2), dtype=np.float32), np.eye(4))
    parameters: dict[str, Any] = {"tes": [14.0, 38.0], "frames": None, **change}
    images = [img] * max(1, len(parameters["tes"]))
    with pytest.raises(ValueError, match=match):
        unwrap_phases(images, images, **parameters)

    def fail(*args, **kwargs):
        raise AssertionError("unwrapping started before validation")

    monkeypatch.setattr(distortion, "unwrap_and_compute_field_maps", fail)
    with pytest.raises(ValueError, match=match):
        medic(
            images,
            images,
            total_readout_time=0.05,
            phase_encoding_direction="j",
            **parameters,
        )


def test_frames_can_count_from_the_end(test_data):
    last, _ = unwrap_phases(
        test_data["phase"], test_data["mag"], test_data["tes"], frames=[-1]
    )
    expected, _ = unwrap_phases(
        test_data["phase"], test_data["mag"], test_data["tes"], frames=[14]
    )
    np.testing.assert_array_equal(last[0].dataobj, expected[0].dataobj)


@pytest.mark.parametrize(("readout_time", "warns"), [(50.0, True), (0.05, False)])
def test_readout_time_in_ms_gives_a_warning(tmp_path, caplog, readout_time, warns):
    img = nib.Nifti1Image(np.ones((4, 4, 4, 3), dtype=np.float32), np.eye(4))
    with caplog.at_level(logging.WARNING, logger="warpkit"):
        convert_fieldmap(
            input=[img],
            output=[tmp_path / "out.nii"],
            from_type="fieldmap",
            to_type="map",
            total_readout_time=readout_time,
            phase_encoding_direction="j",
        )
    messages = [r.message for r in caplog.records if "readout time" in r.message]
    assert len(messages) == warns


# ---------------------------------------------------------------------------
# SVD filter settings
# ---------------------------------------------------------------------------


def _medic_command(test_data_paths, out_prefix, *options):
    return [
        "wk-medic",
        "--magnitude",
        *test_data_paths["mag"],
        "--phase",
        *test_data_paths["phase"],
        "--metadata",
        *test_data_paths["metadata"],
        "--out-prefix",
        str(out_prefix),
        *options,
    ]


def test_medic_command_passes_on_the_svd_settings(
    monkeypatch, test_data, acquisition, test_data_paths, tmp_path
):
    settings: dict[str, Any] = {
        "border_filt": (2, 3),
        "border_fwhm": 8.0,
        "svd_filt": 4,
    }
    options = ["--border-filt", "2", "3", "--border-fwhm", "8", "--svd-filt", "4"]
    options += ["-f", "9"]
    monkeypatch.setattr(
        "sys.argv", _medic_command(test_data_paths, tmp_path / "out", *options)
    )
    medic_main()
    saved = nib.Nifti1Image.from_filename(tmp_path / "out_fieldmaps_native.nii")

    def run(**kwargs):
        return medic(
            test_data["phase"],
            test_data["mag"],
            frames=list(range(6)),
            **acquisition,
            **kwargs,
        )[0]

    np.testing.assert_array_equal(saved.dataobj, run(**settings).dataobj)
    for name in settings:
        others = {k: v for k, v in settings.items() if k != name}
        assert not np.array_equal(saved.dataobj, run(**others).dataobj)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--svd-filt", "0"], "--svd-filt must be at least 1; got 0"),
        (["--border-filt", "0", "5"], "--border-filt must be at least 1"),
        (["--border-fwhm", "-1"], "--border-fwhm must be 0 mm or more; got -1"),
        (["--border-fwhm", "nan"], "--border-fwhm must be 0 mm or more"),
    ],
)
def test_invalid_svd_settings_are_errors(
    monkeypatch, capsys, test_data_paths, tmp_path, options, message
):
    """Keeping no components, for example, would give field maps of 0."""
    command = _medic_command(test_data_paths, tmp_path / "out", *options)
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit):
        medic_main()
    assert message in capsys.readouterr().err

    mag = test_data_paths["mag"]
    command[0] = "wk-compute-fieldmap"
    command[command.index("--phase")] = "--unwrapped"
    monkeypatch.setattr("sys.argv", [*command, "--masks", mag[0]])
    with pytest.raises(SystemExit):
        compute_fieldmap_main()
    assert message in capsys.readouterr().err


def test_skipped_svd_filters_are_logged(caplog):
    field_maps = np.ones((3, 3, 3, 4), dtype=np.float32)
    masks = np.full(field_maps.shape, 2, dtype=np.int8)
    with caplog.at_level(logging.INFO, logger="warpkit"):
        svd_filtering(field_maps, masks, 2.0, 4, (1, 3), 10)
    assert [r.message for r in caplog.records] == [
        "Skipping the global SVD filter: it needs 10 frames, there are 4"
    ]


@pytest.mark.parametrize("blank", [0, 3, 4])
def test_svd_filters_leave_out_frames_with_an_empty_mask(blank, caplog):
    """They neither count towards the frames a filter needs nor change others."""
    rng = np.random.default_rng(3)
    data = rng.normal(0.0, 20.0, (8, 7, 6, 4)).astype(np.float32)
    masks = rng.choice(np.array([0, 1, 2], dtype=np.int8), size=data.shape)
    # values outside the masks have no say either
    with_blank = np.insert(data, blank, 1000, axis=3)
    masks_with_blank = np.insert(masks, blank, 0, axis=3)
    others = [t for t in range(5) if t != blank]
    for border_filt, svd_filt in (((1, 5), 5), ((1, 4), 5), ((1, 5), 3), ((1, 2), 3)):
        expected, result = data.copy(), with_blank.copy()
        svd_filtering(expected, masks, 2.0, 4, border_filt, svd_filt)
        with caplog.at_level(logging.INFO, logger="warpkit"):
            svd_filtering(result, masks_with_blank, 2.0, 5, border_filt, svd_filt)
        np.testing.assert_allclose(result[..., others], expected, atol=1e-5)
        np.testing.assert_array_equal(result[..., blank], with_blank[..., blank])
        changed = not np.array_equal(expected, data)
        assert changed == (min(border_filt[1], svd_filt) <= 4)
    assert "it needs 5 frames, there are 4" in caplog.text


def test_border_fwhm_sets_the_smoothing():
    """In mm, 4 by default, and none for 0."""
    rng = np.random.default_rng(0)
    data = rng.normal(0.0, 20.0, (8, 8, 8, 6)).astype(np.float32)
    masks = np.full(data.shape, 2, dtype=np.int8)
    masks[:2] = 1

    def run(series, voxel_size, **kwargs):
        out = series.copy()
        svd_filtering(out, masks, voxel_size, 6, (6, 6), 6, **kwargs)
        return out

    np.testing.assert_array_equal(run(data, 2.0), run(data, 2.0, border_fwhm=4))
    np.testing.assert_array_equal(
        run(data, 2.0, border_fwhm=6), run(data, 3.0, border_fwhm=9)
    )
    # every component is kept, so only the smoothing can change anything
    np.testing.assert_allclose(run(data, 2.0, border_fwhm=0), data, atol=1e-4)
    border = [run(data, 2.0, border_fwhm=w)[:2].std() for w in (0, 2, 4, 8)]
    assert border == sorted(border, reverse=True)


# ---------------------------------------------------------------------------
# masks, thresholds, compression
# ---------------------------------------------------------------------------

FRAMES = [0, 1, 2]
OUTPUTS = ("fieldmaps_native", "displacementmaps", "fieldmaps")


def _box_mask(img) -> np.ndarray:
    mask = np.zeros(img.shape[:3], dtype=np.uint8)
    mask[tuple(slice(n // 4, -(n // 4)) for n in mask.shape)] = 1
    return mask


def _data(path) -> np.ndarray:
    return np.asarray(nib.Nifti1Image.from_filename(path).dataobj)


def test_medic_command_passes_on_the_unwrapping_settings(
    monkeypatch, test_data_paths, tmp_path
):
    given = {}

    def record(*args, **kwargs):
        given.update(kwargs)
        raise ValueError("mask is wrong; so are automask_dilation, svd_filt")

    monkeypatch.setattr("warpkit.scripts.medic._medic_distortion", record)
    path = test_data_paths["mag"][0]
    changed = ["--automask-dilation", "0", "--temporal-threshold", "0.9"]
    changed += ["--no-decompress", "--mask", path]
    for options, expected in (
        ([], (None, 3, 0.98, True)),
        (changed, (path, 0, 0.9, False)),
    ):
        command = _medic_command(test_data_paths, tmp_path / "out", *options)
        monkeypatch.setattr("sys.argv", command)
        with pytest.raises(SystemExit):
            medic_main()
        mask = given["mask"] and given["mask"].get_filename()
        names = ("automask_dilation", "temporal_threshold", "decompress")
        assert (mask, *(given[name] for name in names)) == expected


@pytest.mark.parametrize("command", ["wk-medic", "wk-unwrap-phase"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--automask-dilation", "-1"], "--automask-dilation must be 0 voxels or more"),
        (["--temporal-threshold", "1"], "--temporal-threshold must be at least -1"),
        (["--temporal-threshold", "nan"], "--temporal-threshold must be at least -1"),
        (["--mask", "empty.nii"], "--mask is empty"),
        (["--mask", "small.nii"], "--mask has shape (2, 2, 2), which does not fit"),
        (["--mask", "moved.nii"], "--mask has another affine"),
    ],
)
def test_invalid_unwrapping_settings_are_errors(
    monkeypatch, capsys, test_data, test_data_paths, tmp_path, command, options, message
):
    grid = test_data["phase"][0]
    empty = np.zeros(grid.shape[:3], dtype=np.uint8)
    moved = grid.affine + np.eye(4)[:, [3, 0, 1, 2]]
    for name, data, affine in (
        ("empty", empty, grid.affine),
        ("small", empty[:2, :2, :2], grid.affine),
        ("moved", empty + 1, moved),
    ):
        nib.Nifti1Image(data, affine).to_filename(tmp_path / f"{name}.nii")
    monkeypatch.chdir(tmp_path)
    argv = _medic_command(test_data_paths, tmp_path / "out", *options)
    monkeypatch.setattr("sys.argv", [command, *argv[1:]])
    with pytest.raises(SystemExit):
        (medic_main if command == "wk-medic" else unwrap_main)()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("frame_axis", [None, 1, "all"])
def test_a_mask_replaces_the_automask(test_data, acquisition, frame_axis):
    phase, mag = test_data["phase"], test_data["mag"]
    box = _box_mask(phase[0])
    data = box
    if frame_axis is not None:
        n = 1 if frame_axis == 1 else phase[0].shape[3]
        data = np.repeat(box[..., np.newaxis], n, axis=3)
    mask = nib.Nifti1Image(data, phase[0].affine)
    _, masks = unwrap_phases(
        phase, mag, test_data["tes"], mask=mask, automask=False, frames=FRAMES
    )
    for t in range(len(FRAMES)):
        np.testing.assert_array_equal(np.asarray(masks.dataobj)[..., t], box)
    native = medic(phase, mag, frames=FRAMES, mask=mask, **acquisition)[0]
    values = np.asarray(native.dataobj)
    assert np.any(values[box > 0]) and not np.any(values[box == 0])


def test_each_frame_can_have_its_own_mask(test_data):
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    data = np.zeros(phase[0].shape, dtype=np.uint8)
    for t in range(data.shape[-1]):
        data[t + 2 : t + 12, ..., t] = 1
    mask = nib.Nifti1Image(data, phase[0].affine)
    frames = [4, 1]
    _, masks = unwrap_phases(phase, mag, tes, mask=mask, automask=False, frames=frames)
    np.testing.assert_array_equal(np.asarray(masks.dataobj), data[..., frames])


def test_automask_dilation_grows_the_mask(test_data):
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    masks = [
        np.asarray(
            unwrap_phases(phase, mag, tes, frames=[0], automask_dilation=n)[1].dataobj
        )
        for n in (0, 1, 3)
    ]
    # the core is the same, and without dilation there is nothing else
    for mask in masks:
        np.testing.assert_array_equal(mask == 2, masks[0] == 2)
    sizes = [np.count_nonzero(mask) for mask in masks]
    assert np.count_nonzero(masks[0] == 1) == 0
    assert 0 < sizes[0] < sizes[1] < sizes[2]


def test_temporal_threshold_sets_which_frames_are_averaged(test_data, monkeypatch):
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    thresholds = []
    original = unwrap_module.FrameGroups

    def record(echo_1, masks, brain_masks, threshold):
        thresholds.append(threshold)
        return original(echo_1, masks, brain_masks, threshold)

    monkeypatch.setattr(unwrap_module, "FrameGroups", record)
    unwrap_phases(phase, mag, tes, frames=FRAMES)
    unwrap_phases(phase, mag, tes, frames=FRAMES, temporal_threshold=0.5)
    unwrap_and_compute_field_maps(
        phase, mag, tes, frames=FRAMES, temporal_threshold=0.6
    )
    options = DebugOptions(save=())
    medic(phase, mag, tes, 0.05, "j", FRAMES, temporal_threshold=0.7, debug=options)
    assert thresholds == [0.98, 0.5, 0.6, 0.7]


@pytest.mark.parametrize("frames", [None, [0, 1, 2], [3, 1]])
def test_reading_compressed_inputs_changes_nothing(
    test_data, tmp_path, monkeypatch, frames
):
    phase, mag = [], []
    for name, images in (("phase", phase), ("mag", mag)):
        for i, img in enumerate(test_data[name]):
            img.slicer[..., :5].to_filename(tmp_path / f"{name}{i}.nii.gz")
            images.append(nib.Nifti1Image.from_filename(tmp_path / f"{name}{i}.nii.gz"))
    tes = test_data["tes"]
    expected = medic(phase, mag, tes, 0.05, "j", frames)

    def fail(*args, **kwargs):
        raise AssertionError("an input was decompressed")

    monkeypatch.setattr(unwrap_module, "_decompressed_inputs", fail)
    result = medic(phase, mag, tes, 0.05, "j", frames, decompress=False)
    for a, b in zip(result, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(a.dataobj), np.asarray(b.dataobj))


def test_compressed_outputs_hold_the_same_files(
    monkeypatch, test_data, test_data_paths, acquisition, tmp_path
):
    phase, mag = test_data["phase"], test_data["mag"]
    n_noise = str(phase[0].shape[3] - len(FRAMES))
    options = ["-f", n_noise]

    def run(main, name, prefix, *extra):
        command = _medic_command(test_data_paths, tmp_path / prefix, *options, *extra)
        monkeypatch.setattr("sys.argv", [name, *command[1:]])
        main()

    run(medic_main, "wk-medic", "plain")
    run(medic_main, "wk-medic", "small", "-z")
    run(unwrap_main, "wk-unwrap-phase", "plain")
    run(unwrap_main, "wk-unwrap-phase", "small", "--compress")
    echoes = [f"unwrapped_echo-{i:02d}" for i in range(1, len(phase) + 1)]
    names = [*OUTPUTS, *echoes, "masks"]
    for name in names:
        with gzip.open(tmp_path / f"small_{name}.nii.gz") as file:
            assert file.read() == (tmp_path / f"plain_{name}.nii").read_bytes()
        assert not (tmp_path / f"small_{name}.nii").exists()

    first = [m.slicer[..., : len(FRAMES)] for m in mag]
    result = compute_fieldmap(
        unwrapped=[tmp_path / f"small_{name}.nii.gz" for name in echoes],
        magnitude=first,
        masks=tmp_path / "small_masks.nii.gz",
        out_prefix=tmp_path / "stages",
        compress=True,
        **acquisition,
    )
    paths = (result.fieldmap_native, result.displacement_map, result.fieldmap)
    assert [p.name for p in paths] == [f"stages_{name}.nii.gz" for name in OUTPUTS]
    for path, name in zip(paths, OUTPUTS, strict=True):
        np.testing.assert_array_equal(
            _data(path), _data(tmp_path / f"plain_{name}.nii")
        )


# ---------------------------------------------------------------------------
# masks and frames that leave nothing to unwrap
# ---------------------------------------------------------------------------


def _in_memory(images, n_frames) -> list[nib.Nifti1Image]:
    return [
        nib.Nifti1Image(np.asarray(img.dataobj[..., :n_frames]).copy(), img.affine)
        for img in images
    ]


@pytest.mark.parametrize("blank_phase", [False, True])
@pytest.mark.parametrize("blank", [0, 2])
def test_a_blank_volume_does_not_change_the_others(
    test_data, caplog, blank, blank_phase
):
    phase, mag = (_in_memory(test_data[k], 5) for k in ("phase", "mag"))
    others = [t for t in range(5) if t != blank]
    # filters that run on this few frames
    settings: dict[str, Any] = {"border_filt": (1, 2), "svd_filt": 3}

    def run(frames) -> np.ndarray:
        images = medic(phase, mag, test_data["tes"], 0.05, "j", frames, **settings)
        return np.stack([np.asarray(img.dataobj) for img in images])

    expected = run(others)
    for img in [*mag, *(phase if blank_phase else [])]:
        np.asarray(img.dataobj)[..., blank] = 0
    with caplog.at_level(logging.WARNING, logger="warpkit"):
        result = run(None)
    assert [r.message for r in caplog.records] == [
        "1 of 5 frames have no signal inside their mask, and their field maps will "
        f"be 0: {blank}"
    ]
    assert not np.any(result[..., blank])
    np.testing.assert_allclose(result[..., others], expected, atol=1e-3)


def test_an_empty_frame_of_a_mask_series_is_zero(test_data, caplog):
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    data = np.repeat(_box_mask(phase[0])[..., np.newaxis], phase[0].shape[3], axis=3)
    expected = medic(
        phase, mag, tes, 0.05, "j", [0, 2], mask=nib.Nifti1Image(data, phase[0].affine)
    )
    data = data.copy()
    data[..., 1] = 0
    mask = nib.Nifti1Image(data, phase[0].affine)
    result = medic(phase, mag, tes, 0.05, "j", FRAMES, mask=mask)
    assert "1 of 3 frames have no signal" in caplog.text
    for a, b in zip(result, expected, strict=True):
        assert not np.any(a.dataobj[..., 1])
        np.testing.assert_array_equal(a.dataobj[..., [0, 2]], b.dataobj)
    with pytest.raises(ValueError, match="no frame has any signal inside its mask"):
        medic(phase, mag, tes, 0.05, "j", [1], mask=mask)


@pytest.mark.parametrize("series", [False, True])
def test_nan_is_outside_a_mask(test_data, series):
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    box = _box_mask(phase[0])
    data = np.where(box > 0, 1, np.nan).astype(np.float32)
    if series:
        data = np.repeat(data[..., np.newaxis], phase[0].shape[3], axis=3)
    mask = nib.Nifti1Image(data, phase[0].affine)
    _, masks = unwrap_phases(phase, mag, tes, mask=mask, automask=False, frames=[0])
    np.testing.assert_array_equal(np.asarray(masks.dataobj)[..., 0], box)
    empty = nib.Nifti1Image(np.full(box.shape, np.nan, np.float32), phase[0].affine)
    with pytest.raises(ValueError, match="mask is empty"):
        unwrap_phases(phase, mag, tes, mask=empty, automask=False, frames=[0])


def test_only_the_given_mask_decides(test_data, monkeypatch):
    """No voxel outside the mask counts in choosing branches, turns or frames."""
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    box = _box_mask(phase[0]) > 0
    used = []

    def record(name, position):
        original = getattr(unwrap_module, name)

        def wrapper(*args, **kwargs):
            used.append(kwargs.get("voxel_mask", args[position]))
            return original(*args, **kwargs)

        monkeypatch.setattr(unwrap_module, name, wrapper)

    record("_mcpc_3d_s", 6)
    record("echo_turns", 3)
    record("pack_mask", 0)
    mask = nib.Nifti1Image(box.astype(np.uint8), phase[0].affine)
    unwrap_phases(phase, mag, tes, mask=mask, automask=False, frames=[0])
    assert len(used) == 3
    assert all(voxels.any() and not np.any(voxels & ~box) for voxels in used)
    used.clear()
    unwrap_phases(phase, mag, tes, frames=[0])
    assert all(np.any(voxels & ~box) for voxels in used)


# ---------------------------------------------------------------------------
# inputs of compute_field_maps, and the output folder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "dtype"), [(255, np.uint8), (1000, np.int16), (0.5, np.float32)]
)
def test_any_nonzero_value_is_inside_a_mask(test_data, value, dtype):
    phase, mag = (_in_memory(test_data[k], 4) for k in ("phase", "mag"))
    tes = test_data["tes"]
    unwrapped, masks = unwrap_phases(phase, mag, tes)
    inside = np.asarray(masks.dataobj) > 0

    def run(data, **kwargs) -> np.ndarray:
        img = nib.Nifti1Image(data, masks.affine)
        maps = compute_field_maps(unwrapped, img, mag, tes, svd_filt=2, **kwargs)
        return np.asarray(maps.dataobj)

    ones = run(inside.astype(np.uint8))
    np.testing.assert_array_equal(run((inside * value).astype(dtype)), ones)
    assert not np.array_equal(ones, run(inside.astype(np.uint8), filtering=False))
    # 2 marks the core, in any data type
    np.testing.assert_array_equal(
        run(np.asarray(masks.dataobj).astype(np.float32)),
        run(np.asarray(masks.dataobj)),
    )


def test_compute_field_maps_checks_the_magnitude(test_data):
    tes = test_data["tes"]
    phase, mag = (_in_memory(test_data[k], 3) for k in ("phase", "mag"))
    unwrapped, masks = unwrap_phases(phase, mag, tes)
    for bad in (_in_memory(mag, 2), [m.slicer[1:] for m in mag]):
        with pytest.raises(ValueError, match="magnitude image has shape"):
            compute_field_maps(unwrapped, masks, bad, tes)

    flip = np.diag([-1.0, 1, 1, 1])
    flip[0, 3] = mag[0].shape[0] - 1
    flipped = [
        nib.Nifti1Image(np.asarray(m.dataobj)[::-1], m.affine @ flip) for m in mag
    ]
    with pytest.raises(ValueError, match="must have the same affine"):
        compute_field_maps(unwrapped, masks, flipped, tes)

    phase, mag = ([i.slicer[..., 0] for i in images] for images in (phase, mag))
    unwrapped, masks = unwrap_phases(phase, mag, tes)
    maps = compute_field_maps(unwrapped, masks, mag, tes)
    expected = unwrap_and_compute_field_maps(phase, mag, tes)
    np.testing.assert_array_equal(maps.dataobj, expected.dataobj)


@pytest.mark.parametrize("main", [medic_main, unwrap_main, compute_fieldmap_main])
def test_missing_output_folder_is_found_before_processing(
    monkeypatch, capsys, test_data_paths, tmp_path, main
):
    def fail(*args, **kwargs):
        raise AssertionError("processing started")

    for name in ("medic._medic_distortion", "unwrap_phase.unwrap_phases"):
        monkeypatch.setattr(f"warpkit.scripts.{name}", fail)
    monkeypatch.setattr("warpkit.scripts.compute_fieldmap.compute_field_maps", fail)
    command = _medic_command(test_data_paths, tmp_path / "missing" / "out")
    if main is compute_fieldmap_main:
        command[command.index("--phase")] = "--unwrapped"
        command += ["--masks", test_data_paths["mag"][0]]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit):
        main()
    # argparse may wrap the message
    assert "output folder does not exist" in " ".join(capsys.readouterr().err.split())


def test_results_from_a_field_do_not_keep_its_type_or_intent():
    data = np.random.default_rng(0).normal(0, 0.1, (8, 9, 7, 3)).astype(np.float32)
    field = nib.Nifti1Image(data, np.eye(4))
    field.set_data_dtype(np.int16)
    field.header.set_intent("vector")
    inverse = invert_displacement_field(field)
    assert inverse.get_data_dtype() == np.float32
    assert inverse.header.get_intent()[0] == "vector"
    jacobian = compute_jacobian_determinant(field)
    assert jacobian.header.get_intent()[0] == "none"
    assert field.header.get_intent()[0] == "vector"


@pytest.mark.parametrize("key", ["EchoTime", "TotalReadoutTime"])
@pytest.mark.parametrize(
    ("value", "message"), [(None, "missing required key"), ("fast", "not a number")]
)
def test_bad_times_in_a_sidecar_are_named(tmp_path, key, value, message):
    values = {
        "EchoTime": 0.01,
        "TotalReadoutTime": 0.05,
        "PhaseEncodingDirection": "j",
    }
    path = tmp_path / "echo.json"
    path.write_text(json.dumps({**values, key: value}))
    with pytest.raises(ValueError, match=message) as error:
        load_acquisition_from_metadata([path])
    assert key in str(error.value) and str(path) in str(error.value)


# ---------------------------------------------------------------------------
# outputs that replace an input, complex images, contradictory headers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("main", [medic_main, unwrap_main, compute_fieldmap_main])
def test_outputs_never_replace_an_input(
    monkeypatch, capsys, test_data_paths, tmp_path, main, compress
):
    """Such as a mask that is an edited output of an earlier run."""

    def fail(*args, **kwargs):
        raise AssertionError("processing started")

    for name in ("medic._medic_distortion", "unwrap_phase.unwrap_phases"):
        monkeypatch.setattr(f"warpkit.scripts.{name}", fail)
    monkeypatch.setattr("warpkit.scripts.compute_fieldmap.compute_field_maps", fail)
    stem = "out_masks" if main is unwrap_main else "out_fieldmaps"
    mask = tmp_path / (f"{stem}.nii.gz" if compress else f"{stem}.nii")
    nib.Nifti1Image(np.ones((4, 4, 4), np.uint8), np.eye(4)).to_filename(mask)
    before = mask.read_bytes()
    command = _medic_command(test_data_paths, tmp_path / "out")
    if main is compute_fieldmap_main:
        command[command.index("--phase")] = "--unwrapped"
    command += ["--masks" if main is compute_fieldmap_main else "--mask", str(mask)]
    command += ["--compress"] if compress else []
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit):
        main()
    assert "would overwrite the input" in " ".join(capsys.readouterr().err.split())
    assert mask.read_bytes() == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
def test_a_folder_without_write_permission_is_found_before_processing(tmp_path):
    folder = tmp_path / "read_only"
    folder.mkdir()
    for name in ("old.nii", "old.nii.gz"):
        (folder / name).touch()
    folder.chmod(0o555)
    try:
        # an old file would be replaced, which takes permission for the folder
        for name in ("a", "old"):
            for compress in (False, True):
                with pytest.raises(ValueError, match="no permission to write"):
                    check_series_outputs([str(folder / name)], compress, [])
    finally:
        folder.chmod(0o755)
    for name, compress in (("old.nii", False), ("old.nii.gz", True)):
        (folder / name).chmod(0o444)
        with pytest.raises(ValueError, match="no permission to write"):
            check_series_outputs([str(folder / "old")], compress, [])
    check_series_outputs([str(folder / "a")], False, [None])


@pytest.mark.parametrize("link", ["hardlink_to", "symlink_to"])
def test_outputs_that_are_one_file_are_an_error(tmp_path, link):
    stems = [str(tmp_path / name) for name in ("native", "maps", "fieldmaps")]
    check_series_outputs(stems, False, [])
    native = tmp_path / "native.nii"
    native.touch()
    check_series_outputs(stems, False, [])
    getattr(tmp_path / "fieldmaps.nii", link)(native)
    with pytest.raises(ValueError, match=r"same file|more than once"):
        check_series_outputs(stems, False, [])
    check_series_outputs(stems, True, [])


@pytest.mark.parametrize("which", ["phase", "mag", "mask"])
def test_complex_images_are_an_error(which):
    real = nib.Nifti1Image(np.ones((4, 4, 4, 2), np.float32), np.eye(4))
    bad = nib.Nifti1Image(np.ones((4, 4, 4, 2), np.complex64), np.eye(4))
    phase, mag, mask = (bad if which == name else real for name in _INPUTS)
    images, tes = ([phase] * 2, [mag] * 2), [14.0, 38.0]
    with pytest.raises(ValueError, match="one real number"):
        medic(*images, tes, 0.05, "j", mask=mask)
    with pytest.raises(ValueError, match="one real number"):
        unwrap_phases(*images, tes, mask=mask, automask=False)
    with pytest.raises(ValueError, match="one real number"):
        compute_field_maps([phase] * 2, mask, [mag] * 2, tes)


_INPUTS = ("phase", "mag", "mask")


def test_complex_maps_and_fields_are_an_error(tmp_path):
    path = tmp_path / "in.nii"
    grid, out = (6, 6, 6), [tmp_path / "out.nii"]
    maps = nib.Nifti1Image(np.full((*grid, 1), 1 + 5j, np.complex64), np.eye(4))
    field = nib.Nifti1Image(np.full((*grid, 3), 1 + 5j, np.complex64), np.eye(4))
    maps.to_filename(path)
    calls = [
        lambda: convert_warp_files(input=[path], output=out, from_type="map"),
        lambda: field_maps_to_displacement_maps(maps, 0.05, "j"),
        lambda: displacement_maps_to_field_maps(maps, 0.05, "j"),
        lambda: invert_displacement_maps(maps, "j"),
        lambda: displacement_map_to_field(maps, "j"),
        lambda: displacement_field_to_map(field, "j"),
        lambda: convert_warp(field, "itk", "fsl"),
        lambda: invert_displacement_field(field),
        lambda: compute_jacobian_determinant(field),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="one real number"):
            call()


def test_voxel_size_is_that_of_the_affine():
    """Also if the header has others: the kernels work on the affine's grid."""
    data = np.full((6, 6, 6, 1), 20.0, np.float32)
    img = nib.Nifti1Image(data, np.diag([2.0, 3.0, 4.0, 1.0]))
    expected = field_maps_to_displacement_maps(img, 0.05, "j").get_fdata()
    np.testing.assert_allclose(expected, 3.0)
    img.header["pixdim"][1:4] = 1.0
    for direction, size in (("i", 2.0), ("j", 3.0), ("k-", -4.0)):
        maps = field_maps_to_displacement_maps(img, 0.05, direction)
        np.testing.assert_allclose(maps.get_fdata(), size, rtol=1e-6)
        back = displacement_maps_to_field_maps(maps, 0.05, direction)
        np.testing.assert_allclose(back.get_fdata(), 20.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# thin volumes, NaN, and errors before any work
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_slices", [1, 3, 4])
def test_thin_volumes_can_be_masked(test_data, n_slices):
    def middle(images):
        return [
            nib.Nifti1Image(
                np.asarray(i.dataobj[:, :, 18 : 18 + n_slices, :2]), i.affine
            )
            for i in images
        ]

    phase, mag = middle(test_data["phase"]), middle(test_data["mag"])
    _, masks = unwrap_phases(phase, mag, test_data["tes"])
    inside = np.asarray(masks.dataobj) > 0
    assert 0.1 < inside.mean() < 0.9


def test_nan_outside_the_masks_does_not_stop_the_filters():
    rng = np.random.default_rng(0)
    shape = (8, 8, 6, 12)
    masks = np.zeros(shape, np.int8)
    masks[2:6, 2:6, 1:5] = 2
    masks[1, 2:6, 1:5] = 1
    phase = [rng.normal(0, 1, shape).astype(np.float32) * (masks > 0) for _ in range(2)]
    mag = [nib.Nifti1Image(np.ones(shape, np.float32), np.eye(4))] * 2

    def fit(fill):
        echoes = [np.where(masks > 0, p, fill).astype(np.float32) for p in phase]
        return compute_field_maps(
            [nib.Nifti1Image(p, np.eye(4)) for p in echoes],
            nib.Nifti1Image(masks, np.eye(4)),
            mag,
            [10.0, 20.0],
        ).get_fdata()

    np.testing.assert_array_equal(fit(np.nan), fit(0.0))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"tes": [10.0, 20.0, 30.0]}, "Number of echo times"),
        ({"frames": [99]}, "out of range"),
        ({"border_filt": (1,)}, "border_filt must have 2 numbers"),
        ({"border_filt": (1, 2.5)}, "border_filt must be a whole number; got 2.5"),
        ({"svd_filt": 3.0}, "svd_filt must be a whole number"),
        ({"mask": np.ones((3, 3, 3), np.uint8)}, "mask has shape"),
    ],
)
def test_wrong_inputs_are_found_before_decompressing(monkeypatch, change, match):
    def fail(*_args):
        raise AssertionError("the inputs were decompressed")

    monkeypatch.setattr(unwrap_module, "_decompressed_inputs", fail)
    img = nib.Nifti1Image(np.zeros((8, 8, 8, 2), np.float32), np.eye(4))
    if "mask" in change:
        mask = nib.Nifti1Image(change["mask"], np.eye(4))
        change = {"mask": mask, "automask": False}
    arguments: dict[str, Any] = {"tes": [10.0, 20.0], **change}
    with pytest.raises(ValueError, match=match):
        unwrap_and_compute_field_maps([img, img], [img, img], **arguments)


def test_no_sidecars_are_an_error():
    with pytest.raises(ValueError, match="no metadata sidecar"):
        load_acquisition_from_metadata([])


def test_debug_images_are_numbered_by_frame(test_data, tmp_path):
    n_frames = test_data["phase"][0].shape[3]
    unwrap_phases(
        test_data["phase"],
        test_data["mag"],
        test_data["tes"],
        frames=[3, -1],
        debug=DebugOptions(directory=tmp_path, save=["difference"]),
    )
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {"ud3.nii", f"ud{n_frames - 1}.nii"}

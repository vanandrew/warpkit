"""Conversions of long series: what is held in memory, and what is overwritten."""

import tracemalloc
from functools import partial

import nibabel as nib
import numpy as np
import pytest

from warpkit.concurrency import cpu_limit
from warpkit.debug import DebugOptions
from warpkit.scripts.compute_jacobian import compute_jacobian
from warpkit.scripts.convert_fieldmap import convert_fieldmap
from warpkit.scripts.convert_warp import convert_warp
from warpkit.unwrap import unwrap_and_compute_field_maps, unwrap_phases
from warpkit.utilities import (
    compute_hausdorff_distance,
    compute_jacobian_determinant,
    displacement_map_to_field,
    invert_displacement_maps,
)
from warpkit.utilities import convert_warp as convert_warp_image

AFFINE = np.diag([-2.0, 2.0, 3.0, 1.0])


def _maps(n_frames, shape=(24, 24, 16)):
    rng = np.random.default_rng(0)
    return rng.normal(0.0, 0.3, (*shape, n_frames)).astype(np.float32)


def _save(data, path):
    nib.Nifti1Image(data, AFFINE).to_filename(path)
    return str(path)


def _read(path):
    img = nib.load(path)
    assert isinstance(img, nib.Nifti1Image)
    return np.asarray(img.dataobj)


to_hz = partial(
    convert_fieldmap,
    from_type="map",
    to_type="fieldmap",
    total_readout_time=0.05,
    phase_encoding_direction="j",
)
to_ants = partial(
    convert_warp, from_type="map", to_type="field", axis="j", to_format="ants"
)
to_fsl = partial(convert_warp, from_type="field", to_type="field", to_format="fsl")
invert = partial(convert_warp, from_type="map", to_type="map", axis="j", invert=True)
unchanged = partial(convert_warp, from_type="map", to_type="map", axis="j")
jacobian = partial(compute_jacobian, from_type="map", axis="j")


@pytest.mark.parametrize(
    ("command", "volumes"),
    [(to_hz, 0), (jacobian, 0), (to_ants, 3), (to_fsl, 3), (invert, 2)],
    ids=["fieldmap", "jacobian", "map-to-field", "field-to-field", "invert"],
)
def test_memory_per_frame(tmp_path, command, volumes):
    """In float32 volumes, on one CPU: more would hold more frames at a time."""
    peaks, counts = [], (5, 25)
    for n_frames in counts:
        data = _maps(n_frames)
        if command is to_fsl:
            data = np.stack([data] * 3, axis=-1)
        path = _save(data, tmp_path / f"in{n_frames}.nii")
        del data
        tracemalloc.start()
        try:
            with cpu_limit(1):
                command(input=[path], output=[tmp_path / "out.nii"])
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    volume = 4 * 24 * 24 * 16
    per_frame = (peaks[1] - peaks[0]) / (counts[1] - counts[0]) / volume
    assert per_frame < volumes + 0.75


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("command", [to_hz, jacobian, to_ants, invert, unchanged])
def test_a_series_can_be_written_over_its_input(tmp_path, command, suffix):
    path, other = tmp_path / f"maps{suffix}", tmp_path / f"other{suffix}"
    _save(_maps(3, (8, 7, 6)), path)
    command(input=[path], output=[other])
    command(input=[path], output=[path])
    np.testing.assert_array_equal(_read(path), _read(other))


@pytest.mark.parametrize("command", [to_hz, jacobian, to_ants, invert, unchanged])
def test_frames_can_be_written_over_each_others_inputs(tmp_path, command):
    """Every frame is read before the first file is replaced."""
    data = _maps(3, (8, 7, 6))
    paths = [_save(data[..., t], tmp_path / f"{t}.nii") for t in range(3)]
    others = [str(tmp_path / f"other{t}.nii") for t in range(3)]
    command(input=paths, output=others)
    command(input=paths, output=paths[::-1])
    for path, other in zip(paths[::-1], others, strict=True):
        np.testing.assert_array_equal(_read(path), _read(other))


@pytest.mark.parametrize("command", [to_hz, jacobian, to_ants, invert, unchanged])
def test_the_same_output_twice_is_refused(tmp_path, command):
    """The first frame would be lost."""
    path = _save(_maps(2, (8, 7, 6)), tmp_path / "maps.nii")
    output = tmp_path / "out.nii"
    with pytest.raises(ValueError, match="given more than once"):
        command(input=[path], output=[output, f"{tmp_path}/./out.nii"])
    assert not output.exists()


def test_saved_frames_do_not_depend_on_the_file_they_replace(tmp_path, monkeypatch):
    """Data mapped from a file is lost, or a crash, when the file is truncated."""
    path = _save(_maps(1, (8, 7, 6))[..., 0], tmp_path / "map.nii")
    mapped = []

    def to_filename(img, _filename):
        base = img.dataobj
        while base is not None and not isinstance(base, np.memmap):
            base = getattr(base, "base", None)
        mapped.append(base is not None)

    monkeypatch.setattr(nib.Nifti1Image, "to_filename", to_filename)
    unchanged(input=[path], output=[path])
    assert mapped == [False]


@pytest.mark.parametrize("command", [to_hz, to_ants, invert])
def test_frames_of_different_shapes_are_an_error(tmp_path, command):
    paths = [
        _save(_maps(1, shape)[..., 0], tmp_path / f"{shape[0]}.nii")
        for shape in ((8, 7, 6), (9, 7, 6))
    ]
    out = tmp_path / "out.nii"
    with pytest.raises(ValueError, match="shape"):
        command(input=paths, output=[out])
    assert not out.exists()


def test_the_callers_images_keep_no_float64_copy():
    img = nib.Nifti1Image(_maps(2, (8, 7, 6)), AFFINE)
    field = displacement_map_to_field(img, "j", frame=0)
    invert_displacement_maps(img, "j")
    compute_jacobian_determinant(field)
    convert_warp_image(field, "itk", "fsl")
    mask = nib.Nifti1Image((_maps(1, (8, 7, 6))[..., 0] > 0).astype(np.uint8), AFFINE)
    compute_hausdorff_distance(mask, mask)
    assert not any(
        i.in_memory and i._fdata_cache is not None for i in (img, field, mask)
    )


def test_no_mask_and_no_automask_unwraps_every_voxel(test_data):
    frames = [0, 1]
    phase, mag, tes = (test_data[k] for k in ("phase", "mag", "tes"))
    ones = nib.Nifti1Image(np.ones(phase[0].shape, dtype=np.uint8), phase[0].affine)
    unwrapped, masks = unwrap_phases(phase, mag, tes, automask=False, frames=frames)
    expected, expected_masks = unwrap_phases(
        phase, mag, tes, mask=ones, automask=False, frames=frames
    )
    for a, b in zip([*unwrapped, masks], [*expected, expected_masks], strict=True):
        np.testing.assert_array_equal(np.asarray(a.dataobj), np.asarray(b.dataobj))


def test_debug_on_a_single_volume_changes_nothing(test_data, tmp_path):
    phase, mag = (
        [nib.Nifti1Image(np.asarray(i.dataobj[..., 2]), i.affine) for i in test_data[k]]
        for k in ("phase", "mag")
    )
    plain = unwrap_and_compute_field_maps(phase, mag, test_data["tes"])
    options = DebugOptions(directory=tmp_path)
    saved = unwrap_and_compute_field_maps(phase, mag, test_data["tes"], debug=options)
    np.testing.assert_array_equal(plain.dataobj, saved.dataobj)

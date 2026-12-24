"""What the ``wk-convert-*`` and ``wk-compute-jacobian`` commands make of series."""

import os
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from warpkit import transforms
from warpkit._warp_formats import _voxel_sizes
from warpkit.scripts.apply_warp import apply_warp
from warpkit.scripts.compute_jacobian import compute_jacobian
from warpkit.scripts.convert_fieldmap import convert_fieldmap
from warpkit.scripts.convert_warp import convert_warp
from warpkit.transforms import check_distinct_paths, same_grid
from warpkit.utilities import (
    reconstruct_displacement_and_field_maps,
    resample_image,
)

SHAPE = (12, 14, 10)


def _map(seed=0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 20, SHAPE)
    return gaussian_filter(noise, 2).astype(np.float32)


def _save(path, data, voxel_size, repetition_time=None):
    img = nib.Nifti1Image(data, np.diag([voxel_size] * 3 + [1.0]))
    if repetition_time is not None:
        zooms = (voxel_size,) * 3 + (repetition_time,) + (1.0,) * (data.ndim - 4)
        img.header.set_zooms(zooms)
        img.header.set_xyzt_units("mm", "sec")
    img.to_filename(path)
    return path


@pytest.fixture
def two_grids(tmp_path):
    return [_save(tmp_path / f"{size}mm.nii", _map(), size) for size in (2.0, 3.0)]


@pytest.mark.parametrize("one_output", [False, True])
def test_warps_on_different_grids_are_not_inverted_together(
    two_grids, tmp_path, one_output
):
    names = ["a.nii"] if one_output else ["a.nii", "b.nii"]
    outputs = [tmp_path / name for name in names]
    with pytest.raises(ValueError, match="must be on the same grid"):
        convert_warp(
            input=two_grids, output=outputs, from_type="map", axis="j", invert=True
        )
    assert not any(path.exists() for path in outputs)


@pytest.mark.parametrize("to_type", ["map", "field"])
def test_frames_on_different_grids_are_not_bundled(two_grids, tmp_path, to_type):
    options: dict[str, Any] = {"from_type": "map", "to_type": to_type, "axis": "j"}
    with pytest.raises(ValueError, match="must be on the same grid"):
        convert_warp(input=two_grids, output=[tmp_path / "out.nii"], **options)
    assert not (tmp_path / "out.nii").exists()

    # with a file for each, every one keeps its own
    outputs = [tmp_path / "a.nii", tmp_path / "b.nii"]
    convert_warp(input=two_grids, output=outputs, **options)
    for path, size in zip(outputs, (2.0, 3.0), strict=True):
        zooms = nib.Nifti1Image.from_filename(path).header.get_zooms()
        assert zooms[:3] == (size,) * 3


@pytest.mark.parametrize("from_type", ["map", "field"])
@pytest.mark.parametrize("n_files", [1, 2])
def test_series_keep_their_repetition_time(tmp_path, from_type, n_files):
    data = np.stack([_map(seed) for seed in range(3)], axis=-1)
    if from_type == "field":
        data = np.stack([0 * data, data, 0 * data], axis=-1)
    inputs = [_save(tmp_path / f"in{i}.nii", data, 2.0, 2.5) for i in range(n_files)]
    output = [tmp_path / "out.nii"]

    def check() -> None:
        img = nib.Nifti1Image.from_filename(output[0])
        assert img.shape[3] == 3 * n_files
        assert img.header.get_zooms()[:4] == (2.0, 2.0, 2.0, 2.5)
        assert img.header.get_xyzt_units() == ("mm", "sec")

    for to_type in ("map", "field"):
        for invert in (False, True):
            convert_warp(
                input=inputs,
                output=output,
                from_type=from_type,
                to_type=to_type,
                axis="j",
                invert=invert,
            )
            check()
    compute_jacobian(input=inputs, output=output, from_type=from_type, axis="j")
    check()
    convert_fieldmap(
        input=inputs,
        output=output,
        from_type=from_type,
        to_type="fieldmap",
        total_readout_time=0.05,
        phase_encoding_direction="j",
    )
    check()


@pytest.mark.parametrize("value", [0.0, -0.05, np.nan, np.inf])
def test_readout_time_must_be_positive(two_grids, tmp_path, value):
    with pytest.raises(ValueError, match="must be a positive number of seconds"):
        convert_fieldmap(
            input=two_grids[:1],
            output=[tmp_path / "out.nii"],
            from_type="map",
            to_type="fieldmap",
            total_readout_time=value,
            phase_encoding_direction="j",
        )


def _hard_link(path):
    link = path.with_name("link.nii")
    link.hardlink_to(path)
    return link


@pytest.mark.parametrize(
    "other_name",
    [
        _hard_link,
        lambda path: path.with_suffix(""),
        lambda path: path.with_stem(path.stem.upper()),
    ],
    ids=["hard link", "no extension", "upper case"],
)
def test_an_input_can_be_replaced_under_another_name(tmp_path, other_name):
    frames = np.stack([_map(i) for i in range(3)], axis=-1)
    path = _save(tmp_path / "warp.nii", frames, 2.0)
    outputs = [other_name(path), tmp_path / "1.nii", tmp_path / "2.nii"]
    result = convert_warp(input=[path], output=outputs, from_type="map")
    for t, written in enumerate(result.output):
        assert written.suffix.lower() == ".nii"
        np.testing.assert_array_equal(
            nib.Nifti1Image.from_filename(written).get_fdata(), frames[..., t]
        )


def test_a_name_without_extension_counts_as_nii(tmp_path):
    path = _save(tmp_path / "warp.nii", np.zeros((*SHAPE, 2), np.float32), 2.0)
    with pytest.raises(ValueError, match="more than once"):
        convert_warp(
            input=[path], output=[tmp_path / "a", tmp_path / "a.nii"], from_type="map"
        )


@pytest.mark.parametrize("n_frames", [1, 3])
@pytest.mark.parametrize("format", ["itk", "fsl", "ants", "afni"])
def test_fields_keep_the_layout_of_their_format(tmp_path, format, n_frames):
    data = np.random.default_rng(0).normal(size=(*SHAPE, n_frames, 3))
    path = _save(tmp_path / "in.nii", data.astype(np.float32), 2.0)
    result = convert_warp(
        input=[path],
        output=[tmp_path / f"{t}.nii" for t in range(n_frames)],
        from_type="field",
        from_format=format,
        to_format=format,
    )
    axis = (1,) if format in ("ants", "afni") else ()
    for t, written in enumerate(result.output):
        img = nib.Nifti1Image.from_filename(written)
        assert img.shape == (*SHAPE, *axis, 3)
        assert img.header.get_intent()[0] == "vector"
        np.testing.assert_array_equal(
            img.get_fdata().reshape(*SHAPE, 3), data[:, :, :, t].astype(np.float32)
        )


@pytest.mark.parametrize(
    ("outputs", "match"),
    [
        (["missing/out.nii"], "folder does not exist"),
        (["a.nii", "b.nii"], "got 2 --output"),
        (["out.txt"], r"must end in .nii or .nii.gz"),
    ],
)
def test_outputs_are_checked_before_inverting(tmp_path, monkeypatch, outputs, match):
    path = _save(tmp_path / "warp.nii", np.zeros((*SHAPE, 3), np.float32), 2.0)

    def fail(*_args, **_kwargs):
        raise AssertionError("inverted before the outputs were checked")

    monkeypatch.setattr("warpkit.scripts.convert_warp.invert_displacement_maps", fail)
    with pytest.raises(ValueError, match=match):
        convert_warp(
            input=[path],
            output=[tmp_path / name for name in outputs],
            from_type="map",
            axis="j",
            invert=True,
        )


@pytest.mark.parametrize("voxel_size", [3.0, -2.0])
def test_slices_of_another_thickness_or_direction_are_another_grid(voxel_size):
    data = np.zeros((4, 4, 1), np.float32)
    a = nib.Nifti1Image(data, np.diag([2.0, 2, 2, 1]))
    b = nib.Nifti1Image(data, np.diag([2.0, 2, voxel_size, 1]))
    assert same_grid(a, a)
    assert not same_grid(a, b)
    assert not same_grid(b, a)


@pytest.mark.parametrize("interpolation", ["nearest", "linear"])
def test_complex_images_are_not_resampled(tmp_path, interpolation):
    path = _save(tmp_path / "in.nii", np.full(SHAPE, 1j, np.complex64), 2.0)
    warp = _save(tmp_path / "warp.nii", np.zeros(SHAPE, np.float32), 2.0)
    with pytest.raises(ValueError, match="real number"):
        apply_warp(
            input=path,
            output=tmp_path / "out.nii",
            transform=[warp],
            transform_type="map",
            phase_encoding_axis="j",
            interpolation=interpolation,
        )
    assert not (tmp_path / "out.nii").exists()
    field = nib.Nifti1Image(np.zeros((*SHAPE, 3)), np.diag([2.0, 2, 2, 1]))
    img = nib.Nifti1Image.from_filename(path)
    with pytest.raises(ValueError, match="real number"):
        resample_image(img, img, field, interpolation=interpolation)


def test_output_names_that_lead_to_one_file_are_refused(tmp_path):
    path = _save(tmp_path / "warp.nii", np.zeros((*SHAPE, 2), np.float32), 2.0)

    def convert(*names):
        output = [tmp_path / name for name in names]
        convert_warp(input=[path], output=output, from_type="map")

    old = _save(tmp_path / "old.nii", np.zeros(SHAPE, np.float32), 2.0)
    (tmp_path / "link.nii").hardlink_to(old)
    with pytest.raises(ValueError, match=r"old.nii and .*link.nii are the same file"):
        convert("old.nii", "link.nii")

    (tmp_path / "probe").touch()
    if (tmp_path / "PROBE").exists():
        with pytest.raises(ValueError, match="more than once"):
            convert("Frame.nii", "frame.nii")
    else:
        convert("Frame.nii", "frame.nii")
        assert (tmp_path / "Frame.nii").exists()
    assert not list(tmp_path.glob(".tmp-*"))


@pytest.mark.parametrize("ignores_case", [False, True])
def test_every_output_name_is_compared(tmp_path, monkeypatch, ignores_case):
    """A repeated name is found behind one that differs from it only in case."""

    def same_name(a, b):
        fold = str.casefold if ignores_case else str
        return fold(a.name) == fold(b.name)

    monkeypatch.setattr(transforms, "_same_name", same_name)
    with pytest.raises(ValueError, match="more than once"):
        check_distinct_paths([tmp_path / n for n in ("Foo.nii", "foo.nii", "foo.nii")])
    names = [tmp_path / n for n in ("Foo.nii", "foo.nii", "FOO.nii")]
    if ignores_case:
        with pytest.raises(ValueError, match="more than once"):
            check_distinct_paths(names)
    else:
        check_distinct_paths(names)


@pytest.mark.parametrize("existing", [("Foo.nii", "bar.nii"), ("Foo.nii",)])
def test_names_of_existing_files_are_compared_without_writing(tmp_path, existing):
    """The folder may be read-only although the files in it are not."""
    for name in existing:
        (tmp_path / name).touch()
    tmp_path.chmod(0o555)
    try:
        assert not transforms._same_name(tmp_path / "Foo.nii", tmp_path / "bar.nii")
        assert not transforms._same_name(tmp_path / "bar.nii", tmp_path / "Foo.nii")
    finally:
        tmp_path.chmod(0o755)
    (tmp_path / "link.nii").hardlink_to(tmp_path / "Foo.nii")
    assert transforms._same_name(tmp_path / "Foo.nii", tmp_path / "link.nii")


def test_output_names_in_a_folder_that_does_not_exist(tmp_path):
    folder = tmp_path / "new"
    check_distinct_paths([folder / "Foo.nii", folder / "foo.nii"])
    with pytest.raises(ValueError, match="more than once"):
        check_distinct_paths([folder / "foo.nii", folder / "." / "foo.nii"])
    assert not folder.exists()


def test_voxel_sizes_without_an_affine():
    img = nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), None)
    img.header.set_zooms((2.0, 3.0, 4.0))
    np.testing.assert_array_equal(_voxel_sizes(img), [2, 3, 4])


@pytest.mark.parametrize("direction", ["j", "j-"])
def test_flip_sign_converts_between_the_maps_of_medic(tmp_path, direction):
    native = nib.Nifti1Image(5 * _map()[..., np.newaxis], np.diag([2.0, 2, 2, 1]))
    maps, undistorted = reconstruct_displacement_and_field_maps(native, 0.05, direction)
    images = {"map": maps, "fieldmap": undistorted}
    for source, target in (("map", "fieldmap"), ("fieldmap", "map")):
        result = convert_fieldmap(
            input=[images[source]],
            output=[tmp_path / "out.nii"],
            from_type=source,
            to_type=target,
            total_readout_time=0.05,
            phase_encoding_direction=direction,
            flip_sign=True,
        )
        found = nib.Nifti1Image.from_filename(result.output[0]).get_fdata()
        expected = images[target].get_fdata()[..., 0]
        np.testing.assert_allclose(found.reshape(SHAPE), expected, atol=1e-4)


def test_field_maps_keep_the_rounding_of_the_header_voxel_size():
    """The header has float32: a float64 voxel size gives other last digits."""
    img = nib.Nifti1Image(
        np.zeros((*SHAPE, 1), np.float32), np.diag([2.4, 2.4, 2.4, 1])
    )
    assert _voxel_sizes(img).dtype == np.float32


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
@pytest.mark.parametrize("to_type", ["map", "field"])
@pytest.mark.parametrize("locked", ["file", "folder"])
def test_permissions_are_those_the_output_needs(tmp_path, to_type, locked):
    """A series of maps replaces a file, and one of fields is written into it.

    A write-protected file is left alone either way.
    """
    path = _save(tmp_path / "warp.nii", np.zeros((*SHAPE, 2), np.float32), 2.0)
    folder = tmp_path / "out"
    folder.mkdir()
    output = folder / "out.nii"
    output.touch()

    def convert():
        convert_warp(
            input=[path], output=[output], from_type="map", to_type=to_type, axis="j"
        )

    target, mode = (output, 0o444) if locked == "file" else (folder, 0o555)
    before = target.stat().st_mode
    target.chmod(mode)
    try:
        if to_type == "field" and locked == "folder":
            convert()
            assert output.stat().st_size > 352
        else:
            with pytest.raises(ValueError, match="no permission to write"):
                convert()
    finally:
        target.chmod(before)


def test_jacobian_of_an_fsl_field_between_two_orientations(tmp_path):
    """Without the image it leads to, the turned axes count as a change of volume."""
    sagittal = np.array([[0, 0, 2.0, -9], [2, 0, 0, -9], [0, 2, 0, -9], [0, 0, 0, 1]])
    source = nib.Nifti1Image(np.zeros((10, 10, 10), np.float32), sagittal)
    warp = nib.Nifti1Image(
        np.zeros((*SHAPE, 3), np.float32),
        np.array([[-2.0, 0, 0, 11], [0, 2, 0, -13], [0, 0, 2, -9], [0, 0, 0, 1]]),
    )
    fsl = transforms.field_from_itk(warp, "fsl", source)
    out = tmp_path / "jacobian.nii"
    options: dict[str, Any] = {"from_type": "field", "from_format": "fsl"}
    compute_jacobian(input=[fsl], output=[out], source=source, **options)
    jacobian = nib.Nifti1Image.from_filename(out).get_fdata()
    np.testing.assert_allclose(jacobian, 1.0, atol=1e-6)
    with pytest.raises(ValueError, match="source does not apply"):
        compute_jacobian(
            input=[_map_image()], output=[out], from_type="map", axis="j", source=source
        )


def _map_image(affine=None) -> nib.Nifti1Image:
    return nib.Nifti1Image(_map(), np.eye(4) if affine is None else affine)


@pytest.mark.parametrize("invert", [False, True])
def test_another_grid_is_found_before_any_frame_is_processed(
    tmp_path, monkeypatch, invert
):
    moved = np.eye(4)
    moved[0, 3] = 5
    maps = [_map_image(), _map_image(), _map_image(moved)]

    def fail(*_args, **_kwargs):
        raise AssertionError("a frame was processed")

    monkeypatch.setattr("warpkit.scripts.convert_warp.displacement_map_to_field", fail)
    monkeypatch.setattr("warpkit.scripts.convert_warp.invert_displacement_maps", fail)
    options: dict[str, Any] = {"from_type": "map", "to_type": "field", "axis": "j"}
    one = [tmp_path / "all.nii"]
    each = [tmp_path / f"{i}.nii" for i in range(3)]
    with pytest.raises(ValueError, match="same grid"):
        convert_warp(input=maps, output=one, invert=invert, **options)
    if invert:
        with pytest.raises(ValueError, match="same grid"):
            convert_warp(input=maps, output=each, invert=True, **options)
    monkeypatch.undo()
    if not invert:
        convert_warp(input=maps, output=each, **options)
        # one of them alone is no series
        convert_warp(input=maps, output=one, frame=2, **options)

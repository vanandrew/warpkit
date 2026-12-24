"""What the ``wk-convert-*`` and ``wk-compute-jacobian`` commands make of series."""

from typing import Any

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from warpkit.scripts.compute_jacobian import compute_jacobian
from warpkit.scripts.convert_fieldmap import convert_fieldmap
from warpkit.scripts.convert_warp import convert_warp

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

"""Displacement-field conventions of FSL, AFNI and ANTs.

``TOOL_OFFSETS`` records where each tool itself samples an image, for every
storage orientation below, flat and tilted. The tests check warpkit against that
table, so they need no tool installed. ``test_recorded_offsets_match_the_tool``
re-measures the table and is skipped for tools that are not on ``PATH``.

Recorded with ``3dNwarpApply`` (AFNI 26.1.02), ``applywarp`` (fsl-warpfns 2501.0) and
``antsApplyTransforms`` (ANTs 2.6.5).
"""

import itertools
import os
import shutil
import subprocess
from typing import cast

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from warpkit.scripts.convert_warp import convert_warp as convert_warp_files
from warpkit.utilities import (
    compute_jacobian_determinant,
    convert_warp,
    displacement_field_to_map,
    displacement_map_to_field,
    resample_image,
)

SHAPE = (18, 20, 22)
ZOOMS = np.array([2.0, 2.5, 3.0])
FORMATS = ("itk", "fsl", "ants", "afni")

# the vector stored at every voxel of the field file handed to each tool
RAW_VECTOR = np.array([3.0, -4.0, 5.0])

# format -> (storage, tilt in degrees) -> offset in voxels, along the voxel axes,
# between an output voxel and the point the tool samples for it
TOOL_OFFSETS = {
    "fsl": {
        ("RAS", 0): (-1.5000, -1.6000, 1.6667),
        ("RAS", 20): (-1.5000, -1.6000, 1.6667),
        ("LAS", 0): (1.5000, -1.6000, 1.6667),
        ("LAS", 20): (1.5000, -1.6000, 1.6667),
        ("LPS", 0): (-1.5000, -1.6000, 1.6667),
        ("LPS", 20): (-1.5000, -1.6000, 1.6667),
        ("LPI", 0): (1.5000, -1.6000, 1.6667),
        ("LPI", 20): (1.5000, -1.6000, 1.6667),
        ("RSA", 0): (1.5000, -1.6000, 1.6667),
        ("RSA", 20): (1.5000, -1.6000, 1.6667),
        ("ASR", 0): (-1.5000, -1.6000, 1.6667),
        ("ASR", 20): (-1.5000, -1.6000, 1.6667),
        ("PIL", 0): (1.5000, -1.6000, 1.6667),
        ("PIL", 20): (1.5000, -1.6000, 1.6667),
    },
    "afni": {
        ("RAS", 0): (-1.5000, 1.6000, 1.6667),
        ("RAS", 20): (-1.5000, 1.6000, 1.6667),
        ("LAS", 0): (1.5000, 1.6000, 1.6667),
        ("LAS", 20): (1.5000, 1.6000, 1.6667),
        ("LPS", 0): (1.5000, -1.6000, 1.6667),
        ("LPS", 20): (1.5000, -1.6000, 1.6667),
        ("LPI", 0): (1.5000, -1.6000, -1.6667),
        ("LPI", 20): (1.5000, -1.6000, -1.6667),
        ("RSA", 0): (-1.5000, 2.0000, 1.3333),
        ("RSA", 20): (-1.5000, 2.0000, 1.3333),
        ("ASR", 0): (2.0000, 2.0000, -1.0000),
        ("ASR", 20): (2.0000, 2.0000, -1.0000),
        ("PIL", 0): (-2.0000, -2.0000, 1.0000),
        ("PIL", 20): (-2.0000, -2.0000, 1.0000),
    },
    "ants": {
        ("RAS", 0): (-1.5000, 1.6000, 1.6667),
        ("RAS", 20): (-1.0024, 2.3627, 1.1101),
        ("LAS", 0): (1.5000, 1.6000, 1.6667),
        ("LAS", 20): (1.0024, 2.3627, 1.1101),
        ("LPS", 0): (1.5000, -1.6000, 1.6667),
        ("LPS", 20): (1.0024, -2.3627, 1.1101),
        ("LPI", 0): (1.5000, -1.6000, -1.6667),
        ("LPI", 20): (1.0024, -2.3627, -1.1101),
        ("RSA", 0): (-1.5000, 2.0000, 1.3333),
        ("RSA", 20): (-1.0024, 1.3322, 1.9689),
        ("ASR", 0): (2.0000, 2.0000, -1.0000),
        ("ASR", 20): (2.9534, 1.3322, -0.6683),
        ("PIL", 0): (-2.0000, -2.0000, 1.0000),
        ("PIL", 20): (-2.9534, -1.3322, 0.6683),
    },
}
CASES = list(TOOL_OFFSETS["fsl"])
STORAGES = list(dict.fromkeys(storage for storage, _ in CASES))


def _rotation(axis: int, degrees: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    i, j = (a for a in range(3) if a != axis)
    rotation = np.eye(3)
    rotation[i, i] = rotation[j, j] = c
    rotation[i, j], rotation[j, i] = -s, s
    return rotation


def _affine(storage: str, tilt: float) -> np.ndarray:
    """Affine of a grid stored as ``storage``, tilted about x and z."""
    affine = np.eye(4)
    affine[:3, :3] = 0
    for voxel_axis, code in enumerate(storage):
        world_axis = "RAS".find(code) if code in "RAS" else "LPI".find(code)
        affine[world_axis, voxel_axis] = ZOOMS[voxel_axis] * (
            1 if code in "RAS" else -1
        )
    if tilt:
        affine[:3, :3] = _rotation(0, tilt) @ _rotation(2, tilt / 2) @ affine[:3, :3]
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(SHAPE) - 1) / 2) + [3, -4, 5]
    return affine


def _voxel_offset(field_itk: nib.Nifti1Image) -> np.ndarray:
    """Per-voxel offset, in voxels, of an ITK-format field (world mm)."""
    to_voxels = np.linalg.inv(np.asarray(field_itk.affine)[:3, :3])
    return field_itk.get_fdata() @ to_voxels.T


def _smooth_map(affine: np.ndarray) -> nib.Nifti1Image:
    grid = np.indices(SHAPE)
    centre = np.array([8.0, 11.0, 10.0])
    data = 5.0 * np.exp(
        -sum(((grid[a] - centre[a]) / 4.0) ** 2 for a in range(3))
    ).astype(np.float32)
    return nib.Nifti1Image(data, affine)


# ---------------------------------------------------------------------------
# against the recorded behaviour of the tools
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage, tilt", CASES)
@pytest.mark.parametrize("fmt", sorted(TOOL_OFFSETS))
def test_field_is_read_as_the_tool_reads_it(fmt, storage, tilt):
    data = np.broadcast_to(RAW_VECTOR, (*SHAPE, 3)).astype(np.float32)
    field = convert_warp(nib.Nifti1Image(data, _affine(storage, tilt)), fmt, "itk")
    expected = np.array(TOOL_OFFSETS[fmt][storage, tilt])
    assert_allclose(_voxel_offset(field)[9, 10, 11], expected, atol=1e-3)


@pytest.mark.parametrize("storage, tilt", CASES)
@pytest.mark.parametrize("fmt", sorted(TOOL_OFFSETS))
def test_field_is_written_as_the_tool_reads_it(fmt, storage, tilt):
    """A world-space field that asks for the offset the tool made of RAW_VECTOR
    must be written out as RAW_VECTOR."""
    affine = _affine(storage, tilt)
    world = affine[:3, :3] @ np.array(TOOL_OFFSETS[fmt][storage, tilt])
    data = np.broadcast_to(world, (*SHAPE, 3)).astype(np.float32)
    out = convert_warp(nib.Nifti1Image(data, affine), "itk", fmt)
    assert_allclose(
        out.get_fdata().reshape(*SHAPE, 3)[9, 10, 11], RAW_VECTOR, atol=2e-3
    )


def _run_tool(fmt: str, field: np.ndarray, affine: np.ndarray, tmp_path) -> np.ndarray:
    """Voxel offsets at which a tool samples, from images of voxel indices."""

    def save(data, name):
        img = nib.Nifti1Image(data.astype(np.float32), affine)
        img.set_sform(affine, 1)
        img.set_qform(affine, 1)
        if name == "warp.nii":
            cast(nib.Nifti1Header, img.header).set_intent("vector", (), "")
        img.to_filename(tmp_path / name)

    save(field if fmt == "fsl" else field[..., None, :], "warp.nii")
    commands = {
        "fsl": "applywarp --rel -i in.nii -r in.nii -w warp.nii -o out.nii "
        "--interp=trilinear",
        "afni": "3dNwarpApply -overwrite -source in.nii -nwarp warp.nii "
        "-interp linear -prefix out.nii",
        "ants": "antsApplyTransforms -d 3 -i in.nii -r in.nii -n Linear -t warp.nii "
        "-o out.nii",
    }
    offsets = []
    for index in np.indices(SHAPE):
        save(index, "in.nii")
        subprocess.run(
            commands[fmt].split(),
            cwd=tmp_path,
            env={**os.environ, "FSLOUTPUTTYPE": "NIFTI"},
            check=True,
            capture_output=True,
        )
        out = cast(nib.Nifti1Image, nib.load(tmp_path / "out.nii"))
        # the subtraction reads it into memory: the next run overwrites the file
        offsets.append(np.asarray(out.dataobj).reshape(SHAPE) - index)
    return np.stack(offsets, axis=-1)


@pytest.mark.parametrize("storage, tilt", CASES)
@pytest.mark.parametrize(
    "fmt, program",
    [("fsl", "applywarp"), ("afni", "3dNwarpApply"), ("ants", "antsApplyTransforms")],
)
def test_recorded_offsets_match_the_tool(fmt, program, storage, tilt, tmp_path):
    if shutil.which(program) is None:
        pytest.skip(f"{program} is not installed")
    field = np.broadcast_to(RAW_VECTOR, (*SHAPE, 3))
    offsets = _run_tool(fmt, field, _affine(storage, tilt), tmp_path)
    assert_allclose(offsets[9, 10, 11], TOOL_OFFSETS[fmt][storage, tilt], atol=1e-3)


# ---------------------------------------------------------------------------
# maps and fields on any grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tilt", [0, 20])
@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("axis", ["i", "j", "k"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_map_moves_content_along_its_voxel_axis(fmt, axis, storage, tilt):
    """A map of +d mm samples d mm back along its voxel axis, and nowhere else."""
    dmap = _smooth_map(_affine(storage, tilt))
    field = displacement_map_to_field(dmap, axis=axis, format=fmt)
    offset = _voxel_offset(convert_warp(field, fmt, "itk"))
    voxel_axis = "ijk".index(axis)
    expected = np.zeros((*SHAPE, 3))
    expected[..., voxel_axis] = -dmap.get_fdata() / ZOOMS[voxel_axis]
    assert_allclose(offset, expected, atol=1e-5)

    back = displacement_field_to_map(field, axis=axis, format=fmt)
    assert_allclose(back.get_fdata(), dmap.get_fdata(), atol=1e-5)


def test_map_conversions_reject_an_unknown_format():
    affine = _affine("RAS", 0)
    with pytest.raises(ValueError, match="bogus not recognized"):
        displacement_map_to_field(_smooth_map(affine), axis="j", format="bogus")
    field = nib.Nifti1Image(np.zeros((*SHAPE, 3), np.float32), affine)
    with pytest.raises(ValueError, match="bogus not recognized"):
        displacement_field_to_map(field, axis="j", format="bogus")


@pytest.mark.parametrize("storage, tilt", CASES)
def test_map_shifts_image_by_whole_voxels(storage, tilt):
    """End to end through the resampler: +2 voxels moves content up by 2."""
    affine = _affine(storage, tilt)
    image = np.random.default_rng(0).random(SHAPE).astype(np.float32)
    moving = nib.Nifti1Image(image, affine)
    dmap = nib.Nifti1Image(np.full(SHAPE, 2 * ZOOMS[1], np.float32), affine)
    field = displacement_map_to_field(dmap, axis="j")
    out = resample_image(moving, moving, field).get_fdata()
    assert_allclose(out[1:-1, 3:-1, 1:-1], image[1:-1, 1:-3, 1:-1], atol=1e-5)


@pytest.mark.parametrize("storage, tilt", CASES)
def test_converting_through_every_format_returns_the_field(storage, tilt):
    data = np.random.default_rng(1).standard_normal((*SHAPE, 3)) * 5
    field = nib.Nifti1Image(data, _affine(storage, tilt))
    for first, second in itertools.permutations(FORMATS, 2):
        there = convert_warp(field, first, second)
        assert_allclose(
            convert_warp(there, second, first).get_fdata().reshape(data.shape),
            data,
            atol=1e-10,
        )


@pytest.mark.parametrize("fmt", ["fsl", "ants", "afni"])
def test_conversion_is_exact_on_an_axis_aligned_grid(fmt):
    """Rounding noise in the affine, as a float32 qform leaves, must not turn a
    sign flip into a rotation: every output value is an input value or its
    negative."""
    data = np.random.default_rng(2).standard_normal((*SHAPE, 3))
    data[0, 0, 0] = [np.nan, 1.0, 2.0]
    affine = _affine("LAS", 0)
    affine[:3, :3] += 1e-7
    out = convert_warp(nib.Nifti1Image(data, affine), "itk", fmt).get_fdata()
    assert_array_equal(np.abs(out.reshape(data.shape)), np.abs(data))


# ---------------------------------------------------------------------------
# operations on tilted maps agree with the same maps on a flat grid
# ---------------------------------------------------------------------------


def test_jacobian_of_a_map_does_not_depend_on_tilt():
    flat, tilted = (
        compute_jacobian_determinant(
            displacement_map_to_field(_smooth_map(_affine("LAS", tilt)), axis="j")
        ).get_fdata()
        for tilt in (0, 20)
    )
    assert np.ptp(flat) > 0.5  # the map does change volume
    assert_allclose(tilted, flat, atol=1e-6)


@pytest.mark.parametrize("frames", [1, 2])
def test_inverting_a_map_does_not_depend_on_tilt(frames, tmp_path):
    """One frame is inverted as a 3D field and several as 1-channel maps."""
    results = []
    for tilt in (0, 20):
        out = tmp_path / f"inverse_{tilt}.nii"
        convert_warp_files(
            input=[_smooth_map(_affine("LAS", tilt))] * frames,
            output=[out],
            from_type="map",
            axis="j",
            invert=True,
        )
        results.append(cast(nib.Nifti1Image, nib.load(out)).get_fdata())
    flat, tilted = results
    assert np.abs(flat).max() > 1
    # the single-frame inverter caps its steps by the largest voxel-scaled
    # residual, which rounding can shift slightly
    assert_allclose(tilted, flat, atol=1e-4)

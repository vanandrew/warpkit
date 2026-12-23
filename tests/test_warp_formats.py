"""Displacement-field conventions of FSL, AFNI and ANTs.

``TOOL_OFFSETS`` records where each tool itself samples an image, for every
storage orientation below, flat and tilted. The tests check warpkit against that
table, so they need no tool installed. Tests that use the ``tool`` fixture run
the tools themselves, and are skipped for any that is not on ``PATH``.

Recorded with ``3dNwarpApply`` (AFNI 26.1.02), ``applywarp`` (fsl-warpfns 2501.0) and
``antsApplyTransforms`` (ANTs 2.6.5).
"""

import itertools
import os
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from warpkit._warp_formats import _map_to_vectors
from warpkit.distortion import medic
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


PROGRAMS = {
    "fsl": ("applywarp", "convertwarp"),
    "afni": ("3dNwarpApply", "3dNwarpCat", "3dNwarpFuncs"),
    "ants": ("antsApplyTransforms", "CreateJacobianDeterminantImage"),
}


@pytest.fixture(params=sorted(PROGRAMS))
def tool(request):
    """A field format whose own programs are installed."""
    missing = [p for p in PROGRAMS[request.param] if shutil.which(p) is None]
    if missing:
        pytest.skip(f"{', '.join(missing)} not installed")
    return request.param


def _save(data: np.ndarray, affine: np.ndarray, path, dtype: type = np.float32) -> None:
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    img.set_sform(affine, 1)
    img.set_qform(affine, 1)
    img.set_data_dtype(dtype)
    img.to_filename(path)


def _load(path) -> np.ndarray:
    """Data of an image, in memory so that the file can be overwritten."""
    return np.array(nib.Nifti1Image.from_filename(path).get_fdata())


def _run(command: str, cwd) -> None:
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI"}
    done = subprocess.run(
        command.split(), cwd=cwd, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, f"{command}\n{done.stdout}{done.stderr}"


def _tool_offsets(fmt: str, warps: str, affine: np.ndarray, shape, cwd) -> np.ndarray:
    """Offset, in voxels, at which a tool samples for every output voxel.

    Resamples a series of three images holding each voxel's own indices.
    ``warps`` is one field file, or for ANTs several, output side first.
    """
    index = np.moveaxis(np.indices(shape), 0, -1)
    _save(index, affine, cwd / "in.nii")
    _save(index[..., 0], affine, cwd / "ref.nii")
    ants_warps = " ".join(f"-t {w}" for w in warps.split())
    _run(
        {
            "fsl": f"applywarp --rel -i in.nii -r ref.nii -w {warps} -o out.nii "
            "--interp=trilinear",
            "afni": "3dNwarpApply -overwrite -source in.nii -master ref.nii "
            f"-nwarp {warps} -interp linear -prefix out.nii",
            "ants": "antsApplyTransforms -d 3 -e 3 -i in.nii -r ref.nii -n Linear "
            f"{ants_warps} -o out.nii",
        }[fmt],
        cwd,
    )
    return _load(cwd / "out.nii").reshape(*shape, 3) - index


def _interior(offset: np.ndarray, margin: int = 2) -> np.ndarray:
    """Voxels that lie, and sample, at least ``margin`` voxels inside the grid."""
    index = np.moveaxis(np.indices(offset.shape[:3]), 0, -1)
    shape = np.array(offset.shape[:3])
    inside = [
        (p >= margin) & (p <= shape - 1 - margin) for p in (index, index + offset)
    ]
    return np.logical_and(*inside).all(axis=-1)


def _expected_offset(dmap: np.ndarray, axis: str, zoom: float) -> np.ndarray:
    offset = np.zeros((*dmap.shape, 3))
    offset[..., "ijk".index(axis)] = -dmap / zoom
    return offset


# The offset 3dNwarpApply gives RAW_VECTOR on grids tilted by nearly 45 degrees.
# nibabel and AFNI can disagree on the nearest scanner axes there; for some storage
# orders that depends on the versions of nibabel and numpy
NEAR_45_DEGREES = {
    "RAS": (-1.5000, 1.6000, 1.6667),
    "LAS": (1.5000, 1.6000, 1.6667),
    "LPS": (1.5000, -1.6000, 1.6667),
    "LPI": (1.5000, -1.6000, -1.6667),
    "RSA": (-1.5000, 2.0000, 1.3333),
    "ASR": (2.0000, 2.0000, -1.0000),
    "PIL": (-2.0000, -2.0000, 1.0000),
}


def _near_45_affine(storage: str) -> np.ndarray:
    affine = _affine(storage, 0)
    rotation = _rotation(2, 46) @ _rotation(1, -18) @ _rotation(0, 39)
    affine[:3, :3] = rotation @ affine[:3, :3]
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(SHAPE) - 1) / 2)
    return affine


@pytest.mark.parametrize("storage", NEAR_45_DEGREES)
def test_afni_axes_on_a_grid_tilted_by_nearly_45_degrees(storage):
    affine = _near_45_affine(storage)
    field = np.broadcast_to(RAW_VECTOR, (*SHAPE, 3)).astype(np.float32)
    itk = convert_warp(nib.Nifti1Image(field, affine), "afni", "itk")
    assert_allclose(_voxel_offset(itk)[0, 0, 0], NEAR_45_DEGREES[storage], atol=1e-3)


@pytest.mark.parametrize("storage", NEAR_45_DEGREES)
def test_recorded_near_45_offsets_match_afni(storage, tmp_path):
    if shutil.which("3dNwarpApply") is None:
        pytest.skip("3dNwarpApply not installed")
    affine = _near_45_affine(storage)
    field = np.broadcast_to(RAW_VECTOR, (*SHAPE, 3)).astype(np.float32)
    img = nib.Nifti1Image(field[..., None, :], affine)
    img.header.set_intent("vector", (), "")
    img.to_filename(tmp_path / "warp.nii")
    offset = _tool_offsets("afni", "warp.nii", affine, SHAPE, tmp_path)
    expected = np.array(NEAR_45_DEGREES[storage])
    inside = _interior(np.broadcast_to(expected, offset.shape))
    assert_allclose(
        offset[inside], np.broadcast_to(expected, offset[inside].shape), atol=1e-3
    )


@pytest.mark.parametrize("storage, tilt", CASES)
def test_recorded_offsets_match_the_tool(tool, storage, tilt, tmp_path):
    affine = _affine(storage, tilt)
    field = np.broadcast_to(RAW_VECTOR, (*SHAPE, 3)).astype(np.float32)
    img = nib.Nifti1Image(field if tool == "fsl" else field[..., None, :], affine)
    img.header.set_intent("vector", (), "")
    img.to_filename(tmp_path / "warp.nii")
    offsets = _tool_offsets(tool, "warp.nii", affine, SHAPE, tmp_path)
    assert_allclose(offsets[9, 10, 11], TOOL_OFFSETS[tool][storage, tilt], atol=1e-3)


# ---------------------------------------------------------------------------
# files from wk-convert-warp, used by the tools themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage, tilt", CASES)
@pytest.mark.parametrize("axis", ["i", "j", "k"])
def test_tool_applies_an_exported_map(tool, axis, storage, tilt, tmp_path):
    """A varying map, stored as integers as scanner data is, moves every voxel by
    the map's value along its axis."""
    affine = _affine(storage, tilt)
    _save(_smooth_map(affine).get_fdata(), affine, tmp_path / "map.nii", np.int16)
    convert_warp_files(
        input=[tmp_path / "map.nii"],
        output=[tmp_path / "warp.nii"],
        from_type="map",
        to_type="field",
        to_format=tool,
        axis=axis,
    )
    offsets = _tool_offsets(tool, "warp.nii", affine, SHAPE, tmp_path)
    expected = _expected_offset(
        _load(tmp_path / "map.nii"), axis, ZOOMS["ijk".index(axis)]
    )
    inside = _interior(expected)
    assert np.abs(expected[inside]).max() > 1.5
    assert_allclose(offsets[inside], expected[inside], atol=1e-3)


@pytest.mark.parametrize("frames", [1, 2])
@pytest.mark.parametrize("storage, tilt", [("LAS", 0), ("LAS", 20), ("PIL", 20)])
def test_tool_undoes_a_map_with_its_exported_inverse(
    tool, storage, tilt, frames, tmp_path
):
    """Chained by the tool, a warp and its inverse sample each voxel at itself.

    The tolerance is the inverter's: it stops at a mean residual of 0.001 voxel,
    which leaves up to about 0.1 voxel where this map is steepest."""
    affine = _affine(storage, tilt)
    dmap = nib.Nifti1Image(_smooth_map(affine).get_fdata() * 0.6, affine)
    for name, invert in (("warp", False), ("inverse", True)):
        convert_warp_files(
            input=[dmap] * frames,
            output=[tmp_path / f"{name}{i}.nii" for i in range(frames)],
            from_type="map",
            to_type="field",
            to_format=tool,
            axis="j",
            invert=invert,
        )
    _save(dmap.get_fdata(), affine, tmp_path / "ref.nii")
    chain = "chain.nii"
    if tool == "fsl":
        _run(
            "convertwarp --ref=ref.nii --warp1=warp0.nii --warp2=inverse0.nii "
            "--rel --relout --out=chain.nii",
            tmp_path,
        )
    elif tool == "afni":
        _run(
            "3dNwarpCat -overwrite -interp linear -prefix chain.nii "
            "-warp1 warp0.nii -warp2 inverse0.nii",
            tmp_path,
        )
    else:
        chain = "warp0.nii inverse0.nii"
    residual = _tool_offsets(tool, chain, affine, SHAPE, tmp_path)
    forward = _expected_offset(dmap.get_fdata(), "j", ZOOMS[1])
    inside = _interior(forward, margin=3)
    assert np.abs(forward[inside]).max() > 1
    assert np.abs(residual[inside]).max() < 0.15
    assert np.abs(residual[inside]).mean() < 0.005


@pytest.mark.parametrize("storage, tilt", CASES)
def test_jacobian_matches_the_tool(tool, storage, tilt, tmp_path):
    """Uses a map with a constant gradient: each tool takes derivatives with a
    different difference scheme, and only then do they all agree."""
    affine = _affine(storage, tilt)
    slope = np.array([0.05, -0.12, 0.08])  # mm per voxel
    dmap = nib.Nifti1Image(
        np.tensordot(slope, np.indices(SHAPE), axes=1).astype(np.float32), affine
    )
    field = displacement_map_to_field(dmap, axis="j", format=tool)
    field.to_filename(tmp_path / "warp.nii")
    _save(dmap.get_fdata(), affine, tmp_path / "ref.nii")
    _run(
        {
            "fsl": "convertwarp --ref=ref.nii --warp1=warp.nii --rel --relout "
            "--out=copy.nii --jacobian=jacobian.nii",
            "afni": "3dNwarpFuncs -overwrite -nwarp warp.nii -bulk "
            "-prefix jacobian.nii",
            "ants": "CreateJacobianDeterminantImage 3 warp.nii jacobian.nii",
        }[tool],
        tmp_path,
    )
    theirs = _load(tmp_path / "jacobian.nii").reshape(*SHAPE, -1)[..., 0]
    if tool == "afni":
        theirs = theirs + 1  # "bulk" is the determinant minus 1
    ours = compute_jacobian_determinant(displacement_map_to_field(dmap, axis="j"))
    inner = (slice(3, -3),) * 3
    assert_allclose(ours.get_fdata()[inner], 1 + 0.12 / ZOOMS[1], atol=1e-5)
    assert_allclose(theirs[inner], ours.get_fdata()[inner], atol=1e-4)


def test_tool_applies_a_real_medic_map(tool, test_data, tmp_path):
    """MEDIC's own output for the bundled scan, which is tilted by 24 degrees and
    stored as 16-bit integers."""
    pe_dir = test_data["phase_encoding_direction"]

    def first_frame(img):
        return nib.Nifti1Image(img.dataobj[..., :1], img.affine, img.header)

    _, dmaps, _ = medic(
        [first_frame(p) for p in test_data["phase"]],
        [first_frame(m) for m in test_data["mag"]],
        test_data["tes"],
        test_data["total_readout_time"],
        pe_dir,
    )
    dmaps.to_filename(tmp_path / "maps.nii")
    convert_warp_files(
        input=[tmp_path / "maps.nii"],
        output=[tmp_path / "warp.nii"],
        from_type="map",
        to_type="field",
        to_format=tool,
        axis=pe_dir,
    )
    dmap = _load(tmp_path / "maps.nii")[..., 0]
    zoom = float(dmaps.header.get_zooms()["ijk".index(pe_dir[0])])
    offsets = _tool_offsets(
        tool, "warp.nii", np.asarray(dmaps.affine), dmap.shape, tmp_path
    )
    expected = _expected_offset(dmap, pe_dir[0], zoom)
    inside = _interior(expected)
    assert np.abs(expected[inside]).max() > 1
    assert_allclose(offsets[inside], expected[inside], atol=1e-3)


@pytest.mark.parametrize("outputs", [1, 2])
@pytest.mark.parametrize("from_type", ["map", "field"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_fields_are_saved_as_float(fmt, from_type, outputs, tmp_path):
    """ITK ignores the NIfTI scale factor on vector images, so ANTs misreads a
    field saved as scaled integers."""
    source = _smooth_map(_affine("LAS", 20))
    if from_type == "field":
        source = displacement_map_to_field(source, axis="j", format=fmt)
    source.set_data_dtype(np.int16)
    paths = [tmp_path / f"field{i}.nii" for i in range(outputs)]
    convert_warp_files(
        input=[source, source],
        output=paths,
        from_type=from_type,
        to_type="field",
        from_format=fmt,
        to_format=fmt,
        axis="j",
    )
    assert source.get_data_dtype() == np.int16  # the caller's image is untouched
    for path in paths:
        assert nib.Nifti1Image.from_filename(path).get_data_dtype() == np.float32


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


def test_map_to_field_rejects_what_no_converter_can_read():
    affine = _affine("RAS", 0)
    with pytest.raises(ValueError, match="must be 3D or 4D"):
        displacement_map_to_field(
            nib.Nifti1Image(np.zeros((*SHAPE, 2, 2), np.float32), affine), axis="j"
        )
    # the name of an internal component frame, not a format
    with pytest.raises(ValueError, match="grid not recognized"):
        displacement_map_to_field(_smooth_map(affine), axis="j", format="grid")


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
        results.append(nib.Nifti1Image.from_filename(out).get_fdata())
    flat, tilted = results
    assert np.abs(flat).max() > 1
    # the single-frame inverter caps its steps by the largest voxel-scaled
    # residual, which rounding can shift slightly
    assert_allclose(tilted, flat, atol=1e-4)


def test_vectors_of_a_map_are_products_in_double_precision():
    """Whatever type NumPy gives the product of a float32 array and a scalar."""
    data = np.random.default_rng(0).normal(0, 3, (6, 5, 4)).astype(np.float32)
    img = nib.Nifti1Image(data, _affine("LAS", 20))
    unit = nib.Nifti1Image(np.ones_like(data), img.affine)
    direction = _map_to_vectors(np.asarray(unit.dataobj), unit, "j", "itk")[0, 0, 0]
    assert np.count_nonzero(direction) > 1
    vectors = _map_to_vectors(data, img, "j", "itk")
    assert vectors.dtype == np.float64
    assert_array_equal(vectors, data.astype(np.float64)[..., None] * direction)

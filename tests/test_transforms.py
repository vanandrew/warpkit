"""Affine files of AFNI, FSL and ANTs/ITK.

Two kinds of reference, both in ``tests/data/affines``, let these tests run without
the tools:

* files the tools themselves wrote when registering a volume moved by a known
  amount, on an oblique grid;
* ``sampling.json``: for hand-written files on many grids, where each tool samples
  the moving image. ``python tests/test_transforms.py`` records it again.

Tests that use ``needs`` run the tools, and are skipped for any not on ``PATH``.

Recorded with AFNI 26.1.02, FLIRT and MCFLIRT (fsl-flirt, fsl-mcflirt 2111) and ANTs 2.6.5.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import savemat

from warpkit.transforms import (
    _expand_folder,
    field_from_itk,
    field_to_itk,
    read_affines,
)
from warpkit.utilities import afni_orientation, convert_warp

DATA = Path(__file__).parent / "data" / "affines"
RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])

# ---------------------------------------------------------------------------
# grids and files
# ---------------------------------------------------------------------------

# the two images differ in shape and voxel size, so a mix-up between them shows
MOVING_SHAPE, MOVING_ZOOMS = (26, 28, 30), (2.0, 2.5, 3.0)
REFERENCE_SHAPE, REFERENCE_ZOOMS = (24, 30, 22), (2.4, 2.2, 3.2)

STORAGES = ("RAS", "LAS", "LPS", "LPI", "RSA", "ASR", "PIL")
# rotations about x, y and z in degrees. nibabel and AFNI disagree on the axes
# nearest to the last one.
TILTS = {"flat": (0, 0, 0), "oblique": (20, 0, 10), "near45": (39, 18, 46)}
# grid axes that are not perpendicular, as a registration's sform can have. AFNI
# straightens this one onto other axes than its columns are nearest to.
SHEAR = np.array([[0.64, 0.0, 0.1], [0.77, 1.0, 0.0], [0.0, -0.1, 1.0]])

LINEAR = [[1.02, 0.03, -0.05], [-0.04, 0.97, 0.06], [0.02, -0.07, 1.01]]
OFFSET = [2.5, -1.5, 3.0]
CENTRE = [5.0, -7.0, 9.0]
MATRIX = np.eye(4)
MATRIX[:3] = np.column_stack([LINEAR, OFFSET])

AFFINE_PARAMETERS = [*np.ravel(LINEAR), *OFFSET]
RIGID_PARAMETERS = [0.1, -0.15, 0.2, *OFFSET]
ITK_TRANSFORMS = {
    "affine": ("AffineTransform_double_3_3", AFFINE_PARAMETERS, CENTRE),
    "affine-float": ("AffineTransform_float_3_3", AFFINE_PARAMETERS, CENTRE),
    "matrix-offset": (
        "MatrixOffsetTransformBase_double_3_3",
        AFFINE_PARAMETERS,
        CENTRE,
    ),
    "euler": ("Euler3DTransform_double_3_3", RIGID_PARAMETERS, [*CENTRE, 0.0]),
    "euler-zyx": ("Euler3DTransform_double_3_3", RIGID_PARAMETERS, [*CENTRE, 1.0]),
    "euler-no-flag": ("Euler3DTransform_double_3_3", RIGID_PARAMETERS, CENTRE),
    "versor": ("VersorRigid3DTransform_double_3_3", RIGID_PARAMETERS, CENTRE),
    "similarity": (
        "Similarity3DTransform_double_3_3",
        [*RIGID_PARAMETERS, 1.1],
        CENTRE,
    ),
    "translation": ("TranslationTransform_double_3_3", OFFSET, []),
    # the vector part of a rotation cannot be longer than 1: ITK shortens it
    "versor-too-long": (
        "VersorRigid3DTransform_double_3_3",
        [0.8, 0.8, 0.1, *OFFSET],
        CENTRE,
    ),
    "similarity-too-long": (
        "Similarity3DTransform_double_3_3",
        [0.8, 0.8, 0.1, *OFFSET, 1.1],
        CENTRE,
    ),
}


def _rotation(degrees) -> np.ndarray:
    """Rotation about x, then y, then z."""
    rotation = np.eye(3)
    for axis, angle in enumerate(np.deg2rad(degrees)):
        c, s = np.cos(angle), np.sin(angle)
        i, j = (a for a in range(3) if a != axis)
        step = np.eye(3)
        step[i, i] = step[j, j] = c
        step[i, j], step[j, i] = (s, -s) if axis == 1 else (-s, s)
        rotation = step @ rotation
    return rotation


def _grid(storage: str, tilt, shape, zooms, shear=None) -> nib.Nifti1Image:
    """An empty image stored as ``storage`` and tilted, centred near the origin."""
    affine = np.eye(4)
    affine[:3, :3] = 0
    for voxel_axis, code in enumerate(storage):
        world_axis = "RAS".find(code) if code in "RAS" else "LPI".find(code)
        affine[world_axis, voxel_axis] = zooms[voxel_axis] * (
            1 if code in "RAS" else -1
        )
    affine[:3, :3] = _rotation(tilt) @ affine[:3, :3]
    if shear is not None:
        affine[:3, :3] = shear @ affine[:3, :3]
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(shape) - 1) / 2) + [3, -4, 5]
    img = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)
    img.set_sform(affine, 1)
    img.set_qform(affine if shear is None else None, int(shear is None))  # no shear
    return img


def _grids(storage: str, tilt: str) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """A moving and a reference grid, stored and tilted differently."""
    other = STORAGES[(STORAGES.index(storage) + 1) % len(STORAGES)]
    if tilt == "sheared":  # one storage: AFNI would move two apart
        return (
            _grid(storage, (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS, SHEAR),
            _grid(storage, (0, 0, 0), REFERENCE_SHAPE, REFERENCE_ZOOMS, SHEAR),
        )
    angles = np.array(TILTS[tilt])
    return (
        _grid(storage, angles, MOVING_SHAPE, MOVING_ZOOMS),
        _grid(other, angles / 2, REFERENCE_SHAPE, REFERENCE_ZOOMS),
    )


def _itk_text(transforms) -> str:
    lines = ["#Insight Transform File V1.0"]
    for index, (name, parameters, fixed) in enumerate(transforms):
        lines += [
            f"#Transform {index}",
            f"Transform: {name}",
            f"Parameters: {' '.join(map(repr, map(float, parameters)))}",
            f"FixedParameters: {' '.join(map(repr, map(float, fixed)))}",
        ]
    return "\n".join(lines) + "\n"


def _write(kind: str, folder: Path) -> Path:
    """Write the test transform for a tool, or one of ``ITK_TRANSFORMS``."""
    if kind == "afni":
        path = folder / "m.aff12.1D"
        np.savetxt(path, MATRIX[:3].reshape(1, 12), header="matrices", fmt="%.12g")
    elif kind == "fsl":
        path = folder / "m.mat"
        np.savetxt(path, MATRIX, fmt="%.12g")
    else:
        path = folder / "m.txt"
        path.write_text(_itk_text([ITK_TRANSFORMS[kind]]))
    return path


def _format(kind: str) -> str:
    return kind if kind in ("afni", "fsl") else "ants"


def _lps(img: nib.Nifti1Image) -> np.ndarray:
    return RAS_TO_LPS @ np.asarray(img.affine)


def _voxel_matrix(matrix: np.ndarray, moving, reference) -> np.ndarray:
    """Reference voxel to moving voxel, for a matrix from ``read_affines``."""
    return np.linalg.inv(_lps(moving)) @ matrix @ _lps(reference)


def _worst_offset(a: np.ndarray, b: np.ndarray, shape=REFERENCE_SHAPE) -> float:
    """Largest distance between two affine maps over the corners of a grid."""
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * (np.array(shape) - 1)
    corners = np.column_stack([corners, np.ones(8)])
    return float(np.linalg.norm(corners @ (a - b)[:3].T, axis=1).max())


# ---------------------------------------------------------------------------
# running the tools
# ---------------------------------------------------------------------------

PROGRAMS = {"afni": "3dAllineate", "fsl": "flirt", "ants": "antsApplyTransforms"}


def _run(command: str | list[str], cwd: Path) -> str:
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI"}
    words = command.split() if isinstance(command, str) else command
    done = subprocess.run(words, cwd=cwd, env=env, capture_output=True, text=True)
    assert done.returncode == 0, f"{command}\n{done.stdout}{done.stderr}"
    return done.stdout


def _tool_voxel_matrix(
    fmt: str, transform: str, moving, reference, cwd: Path
) -> np.ndarray:
    """Reference voxel to moving voxel, measured by running a tool.

    Resamples three images holding each voxel's own indices, and fits a matrix to
    the voxels sampled from well inside the moving image.
    """
    reference.to_filename(cwd / "ref.nii")
    sampled = []
    for axis, index in enumerate(np.indices(moving.shape)):
        img = nib.Nifti1Image(index.astype(np.float32), moving.affine, moving.header)
        img.to_filename(cwd / "in.nii")
        _run(
            {
                "afni": "3dAllineate -overwrite -source in.nii -master ref.nii "
                f"-1Dmatrix_apply {transform} -final linear -float "
                f"-prefix out{axis}.nii",
                "fsl": f"flirt -in in.nii -ref ref.nii -applyxfm -init {transform} "
                f"-interp trilinear -datatype float -out out{axis}.nii",
                "ants": "antsApplyTransforms -d 3 -i in.nii -r ref.nii -n Linear "
                f"-t {transform} -o out{axis}.nii",
            }[fmt],
            cwd,
        )
        out = nib.Nifti1Image.from_filename(cwd / f"out{axis}.nii")
        sampled.append(np.array(out.get_fdata()).reshape(reference.shape))
    points = np.stack(sampled, axis=-1).reshape(-1, 3)
    voxels = np.indices(reference.shape).reshape(3, -1).T
    inside = ((points > 1.5) & (points < np.array(moving.shape) - 2.5)).all(axis=1)
    assert inside.sum() > 200
    design = np.column_stack([voxels, np.ones(len(voxels))])[inside]
    solution, *_ = np.linalg.lstsq(design, points[inside], rcond=None)
    # a linear fit that is not exact would mean voxels at the edge got in
    assert np.abs(design @ solution - points[inside]).max() < 1e-3
    matrix = np.eye(4)
    matrix[:3] = solution.T
    return matrix


GRID_CASES = [(s, t) for t in (*TILTS, "sheared") for s in STORAGES]
CASES = [(tool, s, t) for tool in ("afni", "fsl") for s, t in GRID_CASES] + [
    # scanner coordinates whatever the grid, so one grid covers the other types
    ("affine", "LAS", "flat"),
    *((kind, "PIL", "oblique") for kind in ITK_TRANSFORMS),
]


def _key(kind: str, storage: str, tilt: str) -> str:
    return f"{kind} {storage} {tilt}"


def _record() -> dict[str, Any]:
    table = {}
    for case in CASES:
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            grids = _grids(*case[1:])
            matrix = _tool_voxel_matrix(
                _format(case[0]), _write(case[0], cwd).name, *grids, cwd
            )
        table[_key(*case)] = matrix[:3].round(6).tolist()
    return table


# ---------------------------------------------------------------------------
# against the tools
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind, storage, tilt", CASES)
def test_matches_where_the_tool_samples(kind, storage, tilt, tmp_path):
    recorded = json.loads((DATA / "sampling.json").read_text())
    moving, reference = _grids(storage, tilt)
    matrices = read_affines(_write(kind, tmp_path), _format(kind), moving, reference)
    assert matrices.shape == (1, 4, 4)
    assert_array_equal(matrices[0, 3], [0, 0, 0, 1])
    expected = np.vstack([recorded[_key(kind, storage, tilt)], [0, 0, 0, 1]])
    found = _voxel_matrix(matrices[0], moving, reference)
    assert _worst_offset(found, expected) < 1e-3


@pytest.mark.parametrize("kind, storage, tilt", CASES)
def test_recorded_sampling_is_what_the_tool_does(kind, storage, tilt, needs, tmp_path):
    fmt = _format(kind)
    needs(PROGRAMS[fmt])
    recorded = json.loads((DATA / "sampling.json").read_text())
    measured = _tool_voxel_matrix(
        fmt, _write(kind, tmp_path).name, *_grids(storage, tilt), tmp_path
    )
    expected = np.vstack([recorded[_key(kind, storage, tilt)], [0, 0, 0, 1]])
    assert _worst_offset(measured, expected) < 1e-3


@pytest.mark.parametrize("kind", [k for k, v in ITK_TRANSFORMS.items() if v[2]])
def test_itk_matlab_and_text_files_agree(kind, tmp_path):
    name, parameters, fixed = ITK_TRANSFORMS[kind]
    path = tmp_path / "m.mat"
    savemat(path, {name: np.c_[parameters], "fixed": np.c_[fixed]}, format="4")
    text = read_affines(_write(kind, tmp_path), "itk")
    assert_array_equal(read_affines(path, "itk"), text)
    assert_array_equal(read_affines(str(path), "ants"), text)


# the volumes registered to make the files in DATA: frame t was moved by _motion(t)
def _registered_grid() -> nib.Nifti1Image:
    shape = (40, 44, 30)
    affine = np.eye(4)
    affine[:3, :3] = (
        _rotation((20, 0, 0)) @ _rotation((0, 0, 10)) @ np.diag([-3.0, 3.0, 3.5])
    )
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(shape) - 1) / 2) + [3, -4, 5]
    return nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)


REGISTERED = _registered_grid()


def _motion(frame: int) -> np.ndarray:
    motion = np.eye(4)
    motion[:3, :3] = _rotation((1.5 * frame, 0, 0)) @ _rotation((0, 0, -2 * frame))
    motion[:3, 3] = np.array([1.0, -0.8, 0.5]) * frame
    return motion


def _registration_error(matrix: np.ndarray, frame: int) -> float:
    """Largest error in mm over the middle of the image, where the object is."""
    centre = (np.array(REGISTERED.shape) - 1) / 2
    corners = (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1) * [8, 8, 6] + centre
    points = np.column_stack([corners, np.ones(8)]) @ _lps(REGISTERED).T
    difference = points @ (matrix - _motion(frame)).T
    return float(np.linalg.norm(difference[:, :3], axis=1).max())


@pytest.mark.parametrize(
    "name, fmt, frames, tolerance",
    [
        ("3dvolreg.aff12.1D", "afni", range(4), 0.01),
        ("3dAllineate.aff12.1D", "afni", range(4), 0.3),
        ("mcflirt.mat", "fsl", range(4), 0.3),
        ("flirt.mat", "fsl", [2], 0.3),
        ("ants_0GenericAffine.mat", "ants", [2], 0.3),
    ],
)
def test_real_files_recover_the_known_motion(name, fmt, frames, tolerance):
    """The motion is 3.3 mm per frame, so a frame out of place fails too."""
    matrices = read_affines(DATA / name, fmt, REGISTERED, REGISTERED)
    assert len(matrices) == len(frames)
    for matrix, frame in zip(matrices, frames, strict=True):
        assert _registration_error(matrix, frame) < tolerance


@pytest.mark.parametrize("stage", ["Rigid", "Similarity", "Affine"])
def test_real_ants_stages_chain_by_multiplication(stage):
    """``-t initial -t stage``, output side first."""
    initial = read_affines(DATA / "ants_0DerivedInitialMovingTranslation.mat", "ants")
    matrices = read_affines(DATA / f"ants_1{stage}.mat", "ants")
    assert _registration_error(initial[0] @ matrices[0], 2) < 0.3


# ---------------------------------------------------------------------------
# inverting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("kind", ["afni", "fsl", "affine"])
def test_invert_is_the_tools_own_inverse(kind, tilt, needs, tmp_path):
    """Inverting the file with the tool, then swapping the images, gives the same."""
    moving, reference = _grids("LPS", tilt)
    path = _write(kind, tmp_path)
    inverted = read_affines(path, _format(kind), moving, reference, invert=True)
    if kind == "affine":
        needs("antsApplyTransforms")
        measured = _tool_voxel_matrix(
            "ants", f"[{path.name},1]", reference, moving, tmp_path
        )
        found = _voxel_matrix(inverted[0], reference, moving)
        assert _worst_offset(found, measured, MOVING_SHAPE) < 1e-3
        return
    other = tmp_path / "inverse.mat"
    if kind == "afni":
        needs("cat_matvec")
        other.write_text(_run(f"cat_matvec -ONELINE {path.name} -I", tmp_path))
    else:
        needs("convert_xfm")
        _run(f"convert_xfm -omat {other.name} -inverse {path.name}", tmp_path)
    expected = read_affines(other, kind, reference, moving)
    # the tools print six or more significant digits
    assert _worst_offset(inverted[0], expected[0], (60, 60, 60)) < 2e-3


@pytest.mark.parametrize("kind", ["afni", "fsl", "affine"])
def test_invert_undoes_the_transform(kind, tmp_path):
    grids = _grids("PIL", "oblique")
    path = _write(kind, tmp_path)
    forward = read_affines(path, _format(kind), *grids)
    backward = read_affines(path, _format(kind), *grids, invert=True)
    assert_allclose(forward @ backward, np.eye(4)[None], atol=1e-10)
    assert_array_equal(backward[0, 3], [0, 0, 0, 1])


# ---------------------------------------------------------------------------
# one transform per frame
# ---------------------------------------------------------------------------


def _shifts(count: int) -> np.ndarray:
    matrices = np.tile(np.eye(4), (count, 1, 1))
    matrices[:, 0, 3] = np.arange(count)
    return matrices


def test_afni_rows_are_frames(tmp_path):
    img = _grid("LPS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS)
    path = tmp_path / "motion.aff12.1D"
    np.savetxt(path, _shifts(12)[:, :3].reshape(12, 12))
    found = read_affines(path, "afni", img, img)
    assert_allclose(found, _shifts(12), atol=1e-12)


def test_afni_three_by_four_matrix_is_one_transform(tmp_path):
    img = _grid("LPS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS)
    path = tmp_path / "m.1D"
    path.write_text("\n# a comment\n1 0 0 5  # another\n0 1 0 6\n0 0 1 7\n\n")
    (matrix,) = read_affines(path, "afni", img, img)
    assert_allclose(matrix[:3, 3], [5, 6, 7], atol=1e-12)


def test_folder_order_is_by_number_past_9999(tmp_path):
    """By name, MAT_10000 would come before MAT_1001."""
    for index in range(10_002):
        (tmp_path / f"MAT_{index:04d}").touch()
    (tmp_path / "MAT_0003.bak").touch()
    names = [path.name for path in _expand_folder(tmp_path)]
    assert names == [f"MAT_{index:04d}" for index in range(10_002)]


def test_sequence_of_files_keeps_its_order(tmp_path):
    paths = []
    for index in (2, 0, 1):
        path = tmp_path / f"{index}.txt"
        path.write_text(
            _itk_text([("TranslationTransform_double_3_3", [index, 0, 0], [])])
        )
        paths.append(path)
    assert_array_equal(read_affines(paths, "itk")[:, 0, 3], [2, 0, 1])


def test_itk_text_with_several_transforms(tmp_path):
    path = tmp_path / "motion.txt"
    path.write_text(_itk_text([ITK_TRANSFORMS["euler"], ITK_TRANSFORMS["affine"]]))
    found = read_affines(path, "itk")
    for matrix, kind in zip(found, ("euler", "affine"), strict=True):
        assert_array_equal(matrix, read_affines(_write(kind, tmp_path), "itk")[0])


# ---------------------------------------------------------------------------
# input that must be refused
# ---------------------------------------------------------------------------

ONE_TRANSFORM = _itk_text([ITK_TRANSFORMS["affine"]])
IDENTITY_ROW = "1 0 0 0 0 1 0 0 0 0 1 0\n"


@pytest.mark.parametrize(
    "fmt, text, message",
    [
        ("afni", "1 2 3 4 5 6\n1 2 3 4 5 6\n", "1Dmatrix_save"),
        ("afni", "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", "4 rows of 4"),
        ("afni", IDENTITY_ROW + "1 0 0\n", "not a table"),
        ("afni", "# only a comment\n", "not a table"),
        ("afni", "one two\n", "not an AFNI matrix"),
        ("afni", IDENTITY_ROW + "0 0 0 0 0 1 0 0 0 0 1 0\n", "transform 1.*singular"),
        ("afni", IDENTITY_ROW.replace("1", "nan", 1), "not finite"),
        ("fsl", "1 0 0 0\n0 1 0 0\n0 0 1 0\n", "3 rows of 4"),
        ("fsl", "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 2\n", "0 0 0 1"),
        ("fsl", ONE_TRANSFORM, "not an FSL matrix"),
        ("fsl", "1 0 0 0\n1 0 0 0\n0 0 1 0\n0 0 0 1\n", "singular"),
        ("ants", "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", "format 'fsl'"),
        ("ants", "", "not an ITK transform"),
        ("ants", "#Insight Transform File V1.0\n", "no transforms"),
        ("ants", "#Insight Transform File V1.0\nParameters: 1\n", "unexpected line"),
        ("ants", ONE_TRANSFORM + "Rubbish: 1\n", "unexpected line"),
        ("ants", ONE_TRANSFORM + "Parameters: 1\n", "two Parameters"),
        ("ants", ONE_TRANSFORM.split("FixedParameters")[0], "no FixedParameters"),
        ("ants", ONE_TRANSFORM.replace("1.02", "x"), "transform 0"),
        ("ants", ONE_TRANSFORM.replace("1.02 ", ""), "11 parameters"),
        ("ants", ONE_TRANSFORM.replace("_3_3", "_2_2"), "not supported"),
        (
            "ants",
            _itk_text([("CompositeTransform_double_3_3", [], [])]) + ONE_TRANSFORM,
            "CompositeTransform_double_3_3 is not supported",
        ),
        (
            "ants",
            _itk_text([("BSplineTransform_double_3_3", [1], [1])]),
            "not supported",
        ),
    ],
)
def test_malformed_files_are_refused(fmt, text, message, tmp_path):
    img = _grid("LPS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS)
    path = tmp_path / "bad"
    path.write_text(text)
    with pytest.raises(ValueError, match=message) as error:
        read_affines(path, fmt, img, img)
    assert str(path) in str(error.value)


def test_binary_file_is_not_an_fsl_matrix():
    with pytest.raises(ValueError, match="not an FSL matrix"):
        read_affines(DATA / "ants_1Rigid.mat", "fsl", REGISTERED, REGISTERED)


def test_composite_h5_is_refused(tmp_path):
    path = tmp_path / "Composite.h5"
    path.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(64))
    with pytest.raises(ValueError, match="CompositeTransformUtil"):
        read_affines(path, "ants")


def test_matlab_file_with_other_variables_is_refused(tmp_path):
    path = tmp_path / "m.mat"
    savemat(path, {"a": np.eye(3), "b": np.eye(3), "fixed": np.eye(3)}, format="4")
    with pytest.raises(ValueError, match="found variables a, b, fixed"):
        read_affines(path, "ants")


@pytest.mark.parametrize("kind", ["afni", "fsl"])
def test_both_images_are_required(kind, tmp_path):
    img = _grid("LPS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS)
    path = _write(kind, tmp_path)
    for moving, reference in ((None, None), (img, None), (None, img)):
        with pytest.raises(ValueError, match="both the moving and the reference"):
            read_affines(path, kind, moving, reference)


def test_unknown_format_missing_files_and_gaps(tmp_path):
    img = _grid("LPS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS)
    with pytest.raises(ValueError, match="'spm' not recognized"):
        read_affines(tmp_path, "spm")
    with pytest.raises(ValueError, match="no affine files"):
        read_affines([], "itk")
    with pytest.raises(FileNotFoundError):
        read_affines(tmp_path / "missing.1D", "afni", img, img)
    with pytest.raises(ValueError, match="no MAT_0000"):
        read_affines(tmp_path, "fsl", img, img)
    for index in (0, 1, 3):
        np.savetxt(tmp_path / f"MAT_{index:04d}", np.eye(4))
    with pytest.raises(ValueError, match="MAT_0002 is missing"):
        read_affines(tmp_path, "fsl", img, img)


@pytest.mark.parametrize("contradictory", [0, 1])
def test_fsl_refuses_an_image_with_contradictory_handedness(contradictory, tmp_path):
    grids = [
        _grid("RAS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS),
        _grid("RAS", (0, 0, 0), REFERENCE_SHAPE, REFERENCE_ZOOMS),
    ]
    path = _write("fsl", tmp_path)
    read_affines(path, "fsl", grids[0], grids[1])
    img = grids[contradictory]
    img.set_qform(np.asarray(img.affine) @ np.diag([-1, 1, 1, 1]), 1)
    with pytest.raises(ValueError, match="disagree about left and right"):
        read_affines(path, "fsl", grids[0], grids[1])


def test_fsl_refuses_voxel_sizes_that_are_not_those_of_the_sform(tmp_path):
    """FSL measures millimetres with the voxel sizes in the header."""
    img = _grid("RAS", (0, 0, 0), MOVING_SHAPE, MOVING_ZOOMS)
    field = nib.Nifti1Image(np.ones((*img.shape[:3], 3), np.float32), img.affine)
    path = _write("fsl", tmp_path)
    for image in (img, field):
        image.set_qform(None, 0)
    convert_warp(field, "fsl", "itk")
    for image in (img, field):
        sizes = np.multiply(image.header.get_zooms(), 1.2)
        image.header["pixdim"][1 : len(sizes) + 1] = sizes
    for convert in (
        lambda: read_affines(path, "fsl", img, img),
        lambda: convert_warp(field, "fsl", "itk"),
        lambda: convert_warp(field, "itk", "fsl"),
        lambda: field_to_itk(field, "fsl", img),
        lambda: field_from_itk(field, "fsl", img),
    ):
        with pytest.raises(ValueError, match="voxel sizes"):
            convert()
    convert_warp(field, "ants", "itk")


# ---------------------------------------------------------------------------
# AFNI's choice of axes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tilt", ["flat", "oblique"])
@pytest.mark.parametrize("storage", STORAGES)
def test_afni_orientation_is_nibabels_away_from_45_degrees(storage, tilt):
    affine = np.asarray(_grids(storage, tilt)[0].affine)
    assert_array_equal(
        afni_orientation(affine), nib.orientations.io_orientation(affine)
    )


def test_nibabel_and_afni_disagree_on_near45_grids():
    """So the recorded AFNI sampling covers the difference.

    Not on every grid: for some storage orders it depends on the versions of
    nibabel and numpy.
    """
    disagree = []
    for storage in STORAGES:
        affine = np.asarray(_grids(storage, "near45")[0].affine)
        orientation = afni_orientation(affine)
        assert sorted(orientation[:, 0]) == [0, 1, 2]
        nibabels = nib.orientations.io_orientation(affine)
        disagree.append((orientation != nibabels).any())
    assert any(disagree)


def test_afni_orientation_of_a_sheared_grid():
    """The axes ``3dinfo -orient`` gives; the columns are nearest to R, A and S."""
    affine = np.eye(4)
    c, s = np.cos(np.deg2rad(50)), np.sin(np.deg2rad(50))
    affine[:3, :3] = [[c, 0, 0], [s, 1, 0], [0, 0, 1]]
    codes = nib.orientations.ornt2axcodes(afni_orientation(affine))
    assert codes == ("A", "L", "S")


@pytest.mark.parametrize("kind", ["versor-too-long", "similarity-too-long"])
def test_too_long_versor_adds_no_scaling(kind, tmp_path):
    (matrix,) = read_affines(_write(kind, tmp_path), "itk")
    scale = 1.1 if kind.startswith("similarity") else 1.0
    linear = matrix[:3, :3] / scale
    assert_allclose(linear @ linear.T, np.eye(3), atol=1e-9)


if __name__ == "__main__":
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in _record().items()]
    (DATA / "sampling.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")

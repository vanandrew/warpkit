"""Affine transform files of AFNI, FSL and ANTs/ITK, and fields between two grids.

:func:`read_affines` turns any affine into one internal form: 4x4 matrices that
take a point of the output (reference) image to the matching point of the input
(moving) image, both in LPS scanner millimetres. That is the direction resampling
needs, and transforms in this form chain by matrix multiplication whichever tool
they came from. :func:`write_affines` does the opposite.

What each tool writes:

* **AFNI**: base to source, in DICOM (LPS) millimetres of a grid straightened onto
  the nearest scanner axes.
* **FSL**: input to reference, in millimetres along each image's own voxel axes,
  with x flipped for images whose affine has a positive determinant.
* **ANTs/ITK**: fixed to moving, in LPS scanner millimetres, about a centre stored
  with the transform.
"""

import re
import tempfile
import unicodedata
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from ._dataobj import _file_identity
from ._warp_formats import _check_warp, _finish_warp
from .utilities import afni_orientation, convert_warp

# the names WARP_ITK_FLIPS uses for displacement fields; "itk" and "ants" are the
# same thing for an affine file
AFFINE_FORMATS = ("itk", "fsl", "ants", "afni")

_RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])

_ITK_TEXT_HEADER = "#Insight Transform File"


def read_affines(
    path: str | PathLike[str] | Sequence[str | PathLike[str]],
    format: str,
    moving: nib.Nifti1Image | None = None,
    reference: nib.Nifti1Image | None = None,
    invert: bool = False,
) -> npt.NDArray[np.float64]:
    """Read affine transforms saved by AFNI, FSL or ANTs/ITK.

    Parameters
    ----------
    path : path-like or sequence of path-like
        The transform file. A sequence of files, or a folder of ``MAT_0000``,
        ``MAT_0001``, ... as written by ``mcflirt -mats``, gives one transform per
        frame in order. So does a single AFNI ``.aff12.1D`` file with several rows,
        or an ITK text file with several transforms.
    format : str
        ``"afni"`` (``.aff12.1D``, or a 3x4 ``.1D`` matrix), ``"fsl"`` (FLIRT
        matrices) or, equivalently, ``"ants"`` / ``"itk"`` (``.mat`` and ``.txt``).
    moving, reference : nibabel.Nifti1Image, optional
        The images the transform goes between: the one that was registered (AFNI's
        source, FLIRT's ``-in``) and the one it was registered to (AFNI's base,
        FLIRT's ``-ref``). Only their grids are used. Required for ``"afni"`` and
        ``"fsl"``, whose files cannot be interpreted without them; ignored
        otherwise.
    invert : bool, optional
        Return the opposite direction, from ``moving`` to ``reference``. The two
        images still describe the file, as above. Default ``False``.

    Returns
    -------
    numpy.ndarray of float64, shape (N, 4, 4)
        For each transform, the matrix from a point in ``reference`` to the
        matching point in ``moving``, in LPS scanner millimetres.

    Raises
    ------
    ValueError
        If the format is unknown, an image it needs is missing or has a
        contradictory header, or a file is not a 3D affine in that format.

    Notes
    -----
    A text file with several ITK transforms is read as one per frame.
    """
    if format not in AFFINE_FORMATS:
        raise ValueError(
            f"affine format {format!r} not recognized; use one of "
            f"{', '.join(AFFINE_FORMATS)}"
        )
    if isinstance(path, str | PathLike):
        files = _expand_folder(Path(path))
    else:
        files = [Path(p) for p in path]
    if not files:
        raise ValueError("no affine files given")

    if format in ("itk", "ants"):
        matrices = _read_each(files, _read_itk)
    else:
        if moving is None or reference is None:
            raise ValueError(
                f"{format} affines depend on the image grids: both the moving and "
                "the reference image are needed"
            )
        if format == "afni":
            matrices = (
                _afni_to_lps(moving)
                @ _read_each(files, _read_afni)
                @ np.linalg.inv(_afni_to_lps(reference))
            )
        else:
            # the file maps moving to reference
            matrices = (
                _fsl_to_lps(moving)
                @ np.linalg.inv(_read_each(files, _read_fsl))
                @ np.linalg.inv(_fsl_to_lps(reference))
            )
    if invert:
        matrices = np.linalg.inv(matrices)
    # exact, whatever the products and inverses above rounded it to
    matrices[:, 3] = [0, 0, 0, 1]
    return matrices


def write_affines(
    path: str | PathLike[str] | Sequence[str | PathLike[str]],
    matrices: npt.NDArray[np.floating[Any]],
    format: str,
    moving: nib.Nifti1Image | None = None,
    reference: nib.Nifti1Image | None = None,
) -> list[Path]:
    """Save affine transforms the way AFNI, FSL or ANTs/ITK would.

    Parameters
    ----------
    path : path-like or sequence of path-like
        Where to save. With as many paths as there are transforms, each gets a file
        of its own. With one path for several transforms, that is an AFNI file with
        one row for each, a folder of ``MAT_0000``, ``MAT_0001``, ... for FSL (as
        ``mcflirt -mats`` makes), or an ITK text file holding all of them.
    matrices : numpy.ndarray, shape (N, 4, 4)
        Matrices as :func:`read_affines` returns them: from a point in
        ``reference`` to the matching point in ``moving``, in LPS scanner
        millimetres.
    format : str
        ``"afni"`` (names must end in ``.1D``), ``"fsl"`` or, equivalently,
        ``"ants"`` / ``"itk"`` (``.txt`` or ``.tfm`` for text, ``.mat`` for ITK's
        binary format, which holds one transform).
    moving, reference : nibabel.Nifti1Image, optional
        The images the transform goes between, as for :func:`read_affines`.
        Required for ``"afni"`` and ``"fsl"``.

    Returns
    -------
    list of pathlib.Path
        ``path``, as a list.

    Raises
    ------
    ValueError
        If the format is unknown, an image it needs is missing or has a
        contradictory header, a matrix is not an affine that can be inverted, the
        number of paths is wrong, a path is given twice, a name does not suit the
        format, or a folder has matrices of a longer series in it. Nothing is written then.

    Notes
    -----
    :func:`read_affines` takes a text file with several ITK transforms as one per
    frame.
    """
    if format not in AFFINE_FORMATS:
        raise ValueError(
            f"affine format {format!r} not recognized; use one of "
            f"{', '.join(AFFINE_FORMATS)}"
        )
    single = isinstance(path, str | PathLike)
    paths = [Path(path)] if single else [Path(p) for p in path]
    matrices = np.asarray(matrices, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or not len(matrices):
        raise ValueError(f"matrices must have shape (N, 4, 4); got {matrices.shape}")
    if not np.array_equal(matrices[:, 3], np.tile([0, 0, 0, 1], (len(matrices), 1))):
        raise ValueError("the last row of an affine must be 0 0 0 1")
    for index, matrix in enumerate(matrices):
        _check_matrix(matrix, f"transform {index}:")
    if len(paths) not in (1, len(matrices)):
        raise ValueError(
            f"got {len(paths)} output path(s) for {len(matrices)} transform(s); give "
            "one for all of them, or one for each"
        )
    check_distinct_paths(paths)

    if format in ("afni", "fsl"):
        if moving is None or reference is None:
            raise ValueError(
                f"{format} affines depend on the image grids: both the moving and "
                "the reference image are needed"
            )
        to_lps = _afni_to_lps if format == "afni" else _fsl_to_lps
        matrices = np.linalg.inv(to_lps(moving)) @ matrices @ to_lps(reference)
        if format == "fsl":
            # the file maps moving to reference
            matrices = np.linalg.inv(matrices)
        matrices[:, 3] = [0, 0, 0, 1]

    suffixes = {"afni": (".1D",), "fsl": ()}.get(format, (".txt", ".tfm", ".mat"))
    for p in paths:
        # the tools go by the name
        if suffixes and p.suffix not in suffixes:
            raise ValueError(
                f"{p}: the name of an {format} affine must end in "
                f"{' or '.join(suffixes)}"
            )
    groups = np.split(matrices, len(paths))
    if format == "fsl" and len(groups[0]) > 1:
        _write_mcflirt_folder(paths[0], matrices)
        return paths
    if any(p.is_dir() for p in paths):
        raise ValueError(f"{next(p for p in paths if p.is_dir())} is a folder")
    write = {"afni": _write_afni, "fsl": _write_fsl}.get(format, _write_itk)
    if write is _write_itk and paths[0].suffix == ".mat" and len(groups[0]) > 1:
        raise ValueError(
            f"{paths[0]}: an ITK .mat file holds one transform; save "
            f"{len(matrices)} as .txt, or give a path for each"
        )
    for p, group in zip(paths, groups, strict=True):
        write(p, group)
    return paths


def check_distinct_paths(paths: Sequence[PathLike[str] | str]) -> None:
    """Raise ValueError if two output paths are the same file, however it is spelled."""
    seen: dict[tuple[object, str], list[Path]] = {}
    files: dict[tuple[int, int], Path] = {}
    for path in paths:
        resolved = Path(path).resolve()
        identity = _file_identity(resolved)
        # some file systems ignore case, or how accents are encoded
        plain = unicodedata.normalize("NFC", resolved.name).casefold()
        folder = _file_identity(resolved.parent) or resolved.parent
        alike = seen.setdefault((folder, plain), [])
        if any(_same_name(other, resolved) for other in alike):
            raise ValueError(f"output path {path} is given more than once")
        alike.append(resolved)
        if identity is not None:
            if identity in files:
                raise ValueError(
                    f"the outputs {files[identity]} and {resolved} are the same file"
                )
            files[identity] = resolved


def _same_name(a: Path, b: Path) -> bool:
    """Whether two paths in one folder lead to the same file, which need not exist."""
    if a.name == b.name:
        return True
    # a file answers to all of its names, and needs no writing to the folder
    identities = _file_identity(a), _file_identity(b)
    if identities != (None, None):
        return identities[0] == identities[1]
    if not a.parent.is_dir():
        return False
    with tempfile.TemporaryDirectory(prefix=".tmp-", dir=a.parent) as folder:
        Path(folder, a.name).touch()
        return Path(folder, b.name).exists()


def field_to_itk(
    warp: nib.Nifti1Image, format: str, moving: nib.Nifti1Image
) -> nib.Nifti1Image:
    """Convert a displacement field that leads from one grid to another.

    FSL and AFNI fields give the *difference between two positions, each measured
    in the coordinates of its own image*. When the image being pulled from has
    another grid than the field, as for a T1w-to-template warp, that difference
    includes the change of coordinates.
    :func:`warpkit.utilities.convert_warp` converts a field for an image on the
    field's own grid; this function gives the same result there.

    Parameters
    ----------
    warp : nibabel.Nifti1Image
        Displacement field in mm, shape ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``.
        FSL fields must hold relative displacements.
    format : str
        Convention of ``warp``: ``"itk"``, ``"fsl"``, ``"ants"`` or ``"afni"``.
    moving : nibabel.Nifti1Image
        Image the field leads to. Only its grid is used.

    Returns
    -------
    nibabel.Nifti1Image
        The field in warpkit's ``"itk"`` convention, on the grid of ``warp``.

    Raises
    ------
    ValueError
        If the shape or the format is not supported, or an image has a
        contradictory header.
    """
    if format == "fsl":
        for img in (warp, moving):
            _check_fsl_handedness(img)
    to_lps = {"afni": _afni_to_lps, "fsl": _fsl_to_lps}.get(format)
    if to_lps is None or same_grid(warp, moving):
        return convert_warp(warp, in_type=format, out_type="itk")
    from_moving, from_field = to_lps(moving), to_lps(warp)
    if np.allclose(from_moving, from_field, rtol=0, atol=1e-9):
        return convert_warp(warp, in_type=format, out_type="itk")

    _check_warp(warp, format, "Input")
    vectors = np.asarray(warp.dataobj, dtype=np.float64)
    if vectors.ndim == 5:
        vectors = vectors[..., 0, :]
    # with x and y in RAS mm: y = to_ras (from_field^-1 x + vector)
    to_ras = _RAS_TO_LPS @ from_moving
    voxel_to_ras = np.asarray(warp.affine, dtype=np.float64)
    change = to_ras @ np.linalg.inv(from_field) @ _RAS_TO_LPS @ voxel_to_ras
    change -= voxel_to_ras
    index = np.moveaxis(np.indices(warp.shape[:3], dtype=np.float64), 0, -1)
    displacement = vectors @ to_ras[:3, :3].T + index @ change[:3, :3].T + change[:3, 3]
    return _finish_warp(nib.Nifti1Image(displacement, warp.affine, warp.header), "itk")


def field_from_itk(
    warp: nib.Nifti1Image, format: str, moving: nib.Nifti1Image
) -> nib.Nifti1Image:
    """Convert a displacement field for the image it will be applied to.

    The opposite of :func:`field_to_itk`, which explains why ``moving`` matters.

    Parameters
    ----------
    warp : nibabel.Nifti1Image
        Displacement field in mm in warpkit's ``"itk"`` convention, shape
        ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``.
    format : str
        Convention to convert to: ``"itk"``, ``"fsl"``, ``"ants"`` or ``"afni"``.
    moving : nibabel.Nifti1Image
        Image the field is applied to. Only its grid is used.

    Returns
    -------
    nibabel.Nifti1Image
        The field in the convention ``format``, on the grid of ``warp``.

    Raises
    ------
    ValueError
        If the shape or the format is not supported, or an image has a
        contradictory header.
    """
    if format == "fsl":
        for img in (warp, moving):
            _check_fsl_handedness(img)
    to_lps = {"afni": _afni_to_lps, "fsl": _fsl_to_lps}.get(format)
    if to_lps is None or same_grid(warp, moving):
        return convert_warp(warp, in_type="itk", out_type=format)
    from_moving, from_field = to_lps(moving), to_lps(warp)
    if np.allclose(from_moving, from_field, rtol=0, atol=1e-9):
        return convert_warp(warp, in_type="itk", out_type=format)

    _check_warp(warp, "itk", "Input")
    displacement = np.asarray(warp.dataobj, dtype=np.float64)
    if displacement.ndim == 5:
        displacement = displacement[..., 0, :]
    # with x and y in RAS mm: vector = from_moving^-1 y - from_field^-1 x
    from_ras = np.linalg.inv(from_moving) @ _RAS_TO_LPS
    voxel_to_ras = np.asarray(warp.affine, dtype=np.float64)
    change = (from_ras - np.linalg.inv(from_field) @ _RAS_TO_LPS) @ voxel_to_ras
    index = np.moveaxis(np.indices(warp.shape[:3], dtype=np.float64), 0, -1)
    vectors = (
        displacement @ from_ras[:3, :3].T + index @ change[:3, :3].T + change[:3, 3]
    )
    return _finish_warp(nib.Nifti1Image(vectors, warp.affine, warp.header), format)


def same_grid(a: nib.Nifti1Image, b: nib.Nifti1Image) -> bool:
    """Whether two images have the same voxels, to a thousandth of a voxel."""
    if a.shape[:3] != b.shape[:3]:
        return False
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * (
        # not 0 along an axis with one voxel: its thickness and direction count too
        np.maximum(np.array(a.shape[:3]) - 1, 1)
    )
    # offset of each corner of `b`, in voxels of `a`
    change = np.linalg.solve(np.asarray(a.affine), np.asarray(b.affine)) - np.eye(4)
    offsets = corners @ change[:3, :3].T + change[:3, 3]
    return bool(np.abs(offsets).max() < 1e-3)


def _expand_folder(path: Path) -> list[Path]:
    """The files to read for ``path``: itself, or the matrices in a folder."""
    if not path.is_dir():
        return [path]
    numbered = {
        int(match[1]): entry
        for entry in path.iterdir()
        if (match := re.fullmatch(r"MAT_(\d+)", entry.name))
    }
    if not numbered:
        raise ValueError(f"{path}: no MAT_0000, MAT_0001, ... files in this folder")
    if sorted(numbered) != list(range(len(numbered))):
        missing = next(i for i in range(len(numbered)) if i not in numbered)
        raise ValueError(f"{path}: MAT_{missing:04d} is missing")
    return [numbered[i] for i in range(len(numbered))]


def _read_each(
    files: Sequence[Path], read: Callable[[Path], npt.NDArray[np.float64]]
) -> npt.NDArray[np.float64]:
    """Read every file and check that the result is a stack of usable affines."""
    stacks: list[npt.NDArray[np.float64]] = []
    for file in files:
        matrices = read(file)
        for index, matrix in enumerate(matrices):
            where = f"{file}: transform {index}" if len(matrices) > 1 else f"{file}:"
            _check_matrix(matrix, where)
        stacks.append(matrices)
    return np.concatenate(stacks)


def _check_matrix(matrix: npt.NDArray[np.float64], where: str) -> None:
    """Raise ValueError unless an affine is finite and can be inverted."""
    if not np.isfinite(matrix).all():
        raise ValueError(f"{where} has values that are not finite")
    # relative to the size of the columns, so scaling does not matter
    linear: npt.NDArray[np.float64] = matrix[:3, :3]
    scale = np.prod(np.linalg.norm(linear, axis=0))
    if abs(np.linalg.det(linear)) <= 1e-9 * scale:
        raise ValueError(f"{where} matrix is singular")


def _numbers(values: npt.NDArray[np.float64]) -> str:
    # adding 0 turns -0 into 0
    return " ".join(f"{value + 0.0:.15g}" for value in values.ravel())


def _homogeneous(top: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Complete ``(N, 3, 4)`` matrices with the constant last row."""
    matrices = np.zeros((len(top), 4, 4))
    matrices[:, :3] = top
    matrices[:, 3, 3] = 1
    return matrices


def _read_table(path: Path, tool: str) -> npt.NDArray[np.float64]:
    """Read a whitespace-separated table of numbers with ``#`` comments."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [
            [float(value) for value in line.split()]
            for line in (line.partition("#")[0] for line in lines)
            if line.strip()
        ]
    except ValueError as error:  # includes UnicodeDecodeError
        raise ValueError(f"{path}: not {tool} matrix file ({error})") from error
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError(f"{path}: not {tool} matrix file (not a table of numbers)")
    return np.array(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# AFNI
# ---------------------------------------------------------------------------


def _read_afni(path: Path) -> npt.NDArray[np.float64]:
    """AFNI matrices as written: base to source, in AFNI coordinates."""
    table = _read_table(path, "an AFNI")
    if table.shape[1] == 12:
        return _homogeneous(table.reshape(-1, 3, 4))
    if table.shape == (3, 4):
        return _homogeneous(table[None])
    hint = (
        "; six or nine columns are motion parameters: save the matrices with "
        "3dvolreg -1Dmatrix_save"
        if table.shape[1] in (6, 9)
        else ""
    )
    raise ValueError(
        f"{path}: an AFNI affine has 12 numbers per row, or 3 rows of 4; got "
        f"{table.shape[0]} rows of {table.shape[1]}{hint}"
    )


def _write_afni(path: Path, matrices: npt.NDArray[np.float64]) -> None:
    """The opposite of :func:`_read_afni`."""
    rows = ["# 3dAllineate matrices (DICOM-to-DICOM, row-by-row):"]
    rows += [_numbers(matrix[:3]) for matrix in matrices]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _afni_to_lps(img: nib.Nifti1Image) -> npt.NDArray[np.float64]:
    """Matrix from AFNI's coordinates for a grid to LPS scanner millimetres.

    AFNI's coordinates are those of the grid turned onto the scanner axes nearest
    its own, with the first voxel kept in place.
    """
    affine = np.asarray(img.affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    straight = np.zeros((4, 4))
    for voxel_axis, (world_axis, sign) in enumerate(afni_orientation(affine)):
        straight[int(world_axis), voxel_axis] = sign * spacing[voxel_axis]
    straight[:, 3] = affine[:, 3]
    return _RAS_TO_LPS @ affine @ np.linalg.inv(straight) @ _RAS_TO_LPS


# ---------------------------------------------------------------------------
# FSL
# ---------------------------------------------------------------------------


def _read_fsl(path: Path) -> npt.NDArray[np.float64]:
    """A FLIRT matrix as written: input to reference, in FSL coordinates."""
    table = _read_table(path, "an FSL")
    if table.shape != (4, 4) or not np.allclose(table[3], [0, 0, 0, 1]):
        raise ValueError(
            f"{path}: an FSL affine has 4 rows of 4 numbers, the last 0 0 0 1; got "
            f"{table.shape[0]} rows of {table.shape[1]}"
        )
    return table[None]


def _write_fsl(path: Path, matrices: npt.NDArray[np.float64]) -> None:
    """The opposite of :func:`_read_fsl`."""
    (matrix,) = matrices
    rows = [_numbers(row) for row in matrix]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_mcflirt_folder(path: Path, matrices: npt.NDArray[np.float64]) -> None:
    """Save one file per frame, in a folder that :func:`_expand_folder` reads."""
    names = [f"MAT_{index:04d}" for index in range(len(matrices))]
    if path.exists() and not path.is_dir():
        raise ValueError(
            f"{path} is a file; {len(matrices)} FSL matrices are saved in a folder"
        )
    # they would be taken for more frames of this series
    left = sorted({entry.name for entry in path.glob("MAT_*")} - set(names))
    if left:
        raise ValueError(f"{path} already has other matrices in it, such as {left[0]}")
    path.mkdir(exist_ok=True)
    for name, matrix in zip(names, matrices, strict=True):
        _write_fsl(path / name, matrix[None])


def _check_fsl_handedness(img: nib.Nifti1Image) -> None:
    """Raise ValueError if an image's header is contradictory about left and right."""
    header = img.header
    # FSL's x axis depends on the handedness, so the two orientations must agree
    right_handed = {
        bool(np.linalg.det(np.asarray(form)[:3, :3]) > 0)
        for form in (header.get_sform(coded=True)[0], header.get_qform(coded=True)[0])
        if form is not None
    }
    if len(right_handed) > 1:
        raise ValueError(
            "cannot use FSL transforms with an image whose sform and qform disagree "
            "about left and right; correct its header first"
        )


def _fsl_to_lps(img: nib.Nifti1Image) -> npt.NDArray[np.float64]:
    """Matrix from FSL's coordinates for a grid to LPS scanner millimetres.

    FSL measures millimetres along the voxel axes from the first voxel, or from the
    last one along x when the affine has a positive determinant.
    """
    affine = np.asarray(img.affine, dtype=np.float64)
    _check_fsl_handedness(img)
    spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
    voxel_to_fsl = np.diag([*spacing, 1.0])
    if np.linalg.det(affine[:3, :3]) > 0:
        voxel_to_fsl[0, 0] = -spacing[0]
        voxel_to_fsl[0, 3] = (img.shape[0] - 1) * spacing[0]
    return _RAS_TO_LPS @ affine @ np.linalg.inv(voxel_to_fsl)


# ---------------------------------------------------------------------------
# ANTs / ITK
# ---------------------------------------------------------------------------


def _read_itk(path: Path) -> npt.NDArray[np.float64]:
    """ITK transforms as written: fixed to moving, in LPS scanner millimetres."""
    with open(path, "rb") as file:
        start = file.read(len(_ITK_TEXT_HEADER))
    if start == _ITK_TEXT_HEADER.encode():
        transforms = _parse_itk_text(path)
    elif start.startswith(b"\x89HDF"):
        raise ValueError(
            f"{path}: composite .h5 transforms are not supported; split it with "
            "CompositeTransformUtil --disassemble"
        )
    else:
        transforms = [_parse_itk_matlab(path)]
    return np.stack([_itk_matrix(path, *transform) for transform in transforms])


def _parse_itk_text(
    path: Path,
) -> list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """``(type, parameters, fixed parameters)`` of each transform in a text file."""
    transforms: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        key, separator, value = line.partition(":")
        if key == "Transform" and separator:
            transforms.append({})
        elif key not in ("Parameters", "FixedParameters") or not transforms:
            raise ValueError(f"{path}: unexpected line in ITK transform: {line!r}")
        if key in transforms[-1]:
            raise ValueError(f"{path}: a transform has two {key} lines")
        transforms[-1][key] = value
    if not transforms:
        raise ValueError(f"{path}: no transforms in this file")
    parsed: list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
    for index, entry in enumerate(transforms):
        try:
            parameters, fixed = (
                np.array([float(v) for v in entry[key].split()])
                for key in ("Parameters", "FixedParameters")
            )
        except KeyError as error:
            raise ValueError(
                f"{path}: transform {index} has no {error.args[0]} line"
            ) from error
        except ValueError as error:
            raise ValueError(f"{path}: transform {index}: {error}") from error
        parsed.append((entry["Transform"].strip(), parameters, fixed))
    return parsed


def _parse_itk_matlab(
    path: Path,
) -> tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``(type, parameters, fixed parameters)`` of a binary ``.mat`` transform."""
    # imported here because it is slow and few commands need it
    from scipy.io import loadmat, whosmat

    try:
        # lists every variable, where loadmat keeps the last of any that share a name
        names = [name for name, _, _ in whosmat(str(path))]
        # deprecated only for sparse matrices, which transforms do not hold; the
        # argument that settles it is missing from the oldest scipy we support
        variables = loadmat(str(path))  # pyright: ignore[reportDeprecated]
    except Exception as error:  # scipy raises many types on a file it cannot parse
        raise ValueError(
            f"{path}: not an ITK transform file (a FLIRT .mat is format 'fsl')"
        ) from error
    if len(names) != 2 or names[1] != "fixed":
        raise ValueError(
            f"{path}: expected one ITK transform, found variables {', '.join(names)}"
        )
    parameters, fixed = (
        np.asarray(variables[name], dtype=np.float64).ravel() for name in names
    )
    return names[0], parameters, fixed


def _write_itk(path: Path, matrices: npt.NDArray[np.float64]) -> None:
    """The opposite of :func:`_read_itk`: affines about a centre of 0."""
    name = "AffineTransform_double_3_3"
    parameters = [np.concatenate([m[:3, :3].ravel(), m[:3, 3]]) for m in matrices]
    if path.suffix == ".mat":
        from scipy.io import savemat

        # version 4 and this order are what ITK reads
        variables = {name: parameters[0][:, None], "fixed": np.zeros((3, 1))}
        savemat(str(path), variables, format="4")
        return
    lines = ["#Insight Transform File V1.0"]
    for index, values in enumerate(parameters):
        lines += [
            f"#Transform {index}",
            f"Transform: {name}",
            f"Parameters: {_numbers(values)}",
            "FixedParameters: 0 0 0",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _itk_matrix(
    path: Path,
    name: str,
    parameters: npt.NDArray[np.float64],
    fixed: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """4x4 matrix of an ITK transform, from its type and parameters."""
    # "AffineTransform_double_3_3": class, precision, input and output dimension
    kind, _, dimensions = re.sub("_(double|float)_", " _ ", name).partition(" _ ")
    if kind not in _ITK_LINEAR or dimensions != "3_3":
        raise ValueError(
            f"{path}: transform type {name} is not supported; expected a 3D "
            f"{', '.join(k.removesuffix('Transform') for k in _ITK_LINEAR)}"
        )
    n_parameters, linear = _ITK_LINEAR[kind]
    # A centre has three values. Euler transforms can add a flag for the rotation
    # order; translations have no centre.
    n_fixed = {"Euler3DTransform": (3, 4), "TranslationTransform": (0,)}
    if len(parameters) != n_parameters or len(fixed) not in n_fixed.get(kind, (3,)):
        raise ValueError(
            f"{path}: {name} has {len(parameters)} parameters and {len(fixed)} fixed "
            "parameters, which is not a valid transform of that type"
        )
    matrix = np.eye(4)
    matrix[:3, :3], translation = linear(parameters, fixed)
    centre = fixed[:3] if len(fixed) else np.zeros(3)
    matrix[:3, 3] = translation + centre - matrix[:3, :3] @ centre
    return matrix


_Linear = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _itk_affine(
    parameters: npt.NDArray[np.float64], fixed: npt.NDArray[np.float64]
) -> _Linear:
    return parameters[:9].reshape(3, 3), parameters[9:]


def _itk_translation(
    parameters: npt.NDArray[np.float64], fixed: npt.NDArray[np.float64]
) -> _Linear:
    return np.eye(3), parameters


def _itk_euler(
    parameters: npt.NDArray[np.float64], fixed: npt.NDArray[np.float64]
) -> _Linear:
    (cx, cy, cz), (sx, sy, sz) = np.cos(parameters[:3]), np.sin(parameters[:3])
    about_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    about_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    about_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    if len(fixed) == 4 and fixed[3] != 0:
        return about_z @ about_y @ about_x, parameters[3:]
    return about_z @ about_x @ about_y, parameters[3:]


def _itk_versor(
    parameters: npt.NDArray[np.float64], fixed: npt.NDArray[np.float64]
) -> _Linear:
    """Rigid transform whose rotation is the vector part of a unit quaternion."""
    vector = np.asarray(parameters[:3], dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm >= 1 - 1e-10:
        # too long for a rotation, if only by rounding: ITK shortens it like this
        vector = vector / (norm + 1e-10 * norm)
    x, y, z = vector
    w = np.sqrt(1.0 - (x * x + y * y + z * z))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rotation, parameters[3:6]


def _itk_similarity(
    parameters: npt.NDArray[np.float64], fixed: npt.NDArray[np.float64]
) -> _Linear:
    rotation, translation = _itk_versor(parameters, fixed)
    return parameters[6] * rotation, translation


# type -> number of parameters, and the function giving its matrix and translation
_ITK_LINEAR: dict[
    str,
    tuple[int, Callable[[npt.NDArray[np.float64], npt.NDArray[np.float64]], _Linear]],
] = {
    "AffineTransform": (12, _itk_affine),
    "MatrixOffsetTransformBase": (12, _itk_affine),
    "Euler3DTransform": (6, _itk_euler),
    "VersorRigid3DTransform": (6, _itk_versor),
    "Similarity3DTransform": (7, _itk_similarity),
    "TranslationTransform": (3, _itk_translation),
}

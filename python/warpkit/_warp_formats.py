"""Displacement maps, displacement fields and the formats they are stored in.

Conversion between scalar displacement maps and vector fields, and between the
ITK, FSL, ANTs and AFNI conventions for fields. Each convention's axes and signs
are described at :func:`_ras_to_format_matrix`.
"""

import functools
import itertools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from ._dataobj import _read_slice, _require_real

logger = logging.getLogger(__name__)

# map axis names to axis codes
AXIS_MAP = {
    "x": 0,
    "y": 1,
    "z": 2,
    "x-": 0,
    "y-": 1,
    "z-": 2,
    "i": 0,
    "j": 1,
    "k": 2,
    "i-": 0,
    "j-": 1,
    "k-": 2,
}

# accepted phase-encoding direction strings (the keys of AXIS_MAP), shared by
# the field-map conversions and the CLI ``choices=`` lists.
PE_DIRECTIONS = tuple(AXIS_MAP)

# warpkit's scalar displacement maps give how far image content moves along the
# phase-encoding axis (a positive value moves it toward the +axis end). ITK
# displacement fields give, for each output voxel, the offset to sample the
# input at, which is the opposite direction. Converting between the two
# negates the value, on every axis.
_MAP_FIELD_SIGN = -1.0

# Signs that take a displacement vector from warpkit's "itk" convention (world
# components, x toward R and y toward A) to each format, for an image stored
# RAS or LAS with no obliquity. The keys are the accepted format names. On other
# grids the AFNI and FSL components also turn with the grid: see
# _ras_to_format_matrix.
WARP_ITK_FLIPS = {
    "itk": np.array([1, 1, 1]),
    "fsl": np.array([-1, 1, 1]),
    "ants": np.array([-1, -1, 1]),
    "afni": np.array([-1, -1, 1]),
}

# Component frame of a displacement vector along the grid's own axes, each
# pointing toward R, A or S. Scalar maps live on one of these axes. Internal:
# not one of the formats convert_warp accepts.
_GRID_FRAME = "grid"

# nibabel's function, with the types it does not declare
_ornt_transform: Callable[  # pyright: ignore[reportUnknownVariableType]
    [npt.NDArray[Any], npt.NDArray[Any]], npt.NDArray[Any]
] = nib.orientations.ornt_transform
_apply_orientation: Callable[  # pyright: ignore[reportUnknownVariableType]
    [npt.NDArray[Any], npt.NDArray[Any]], npt.NDArray[Any]
] = nib.orientations.apply_orientation


def get_x_orient_transform(
    img: nib.Nifti1Image, x: str
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Compute the reorientation to a target axis orientation and back.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose affine defines the current orientation.
    x : str
        Target orientation as nibabel axis codes, for example ``"RAS"`` or
        ``"LPS"``.

    Returns
    -------
    to_canonical : numpy.ndarray
        Orientation transform from the image orientation to ``x``, an
        ``(N, 2)`` array for :meth:`nibabel.Nifti1Image.as_reoriented`.
    from_canonical : numpy.ndarray
        Orientation transform from ``x`` back to the image orientation.

    Raises
    ------
    ValueError
        If the image has no affine.
    """
    if img.affine is None:
        raise ValueError("The image has no affine.")
    img_orientation = nib.orientations.io_orientation(img.affine)
    x_orientation = nib.orientations.axcodes2ornt(x)
    return (
        _ornt_transform(img_orientation, x_orientation),
        _ornt_transform(x_orientation, img_orientation),
    )


def get_ras_orient_transform(
    img: nib.Nifti1Image,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Compute the reorientation to RAS and back.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose affine defines the current orientation.

    Returns
    -------
    to_canonical : numpy.ndarray
        Orientation transform from the image orientation to RAS, an
        ``(N, 2)`` array for :meth:`nibabel.Nifti1Image.as_reoriented`.
    from_canonical : numpy.ndarray
        Orientation transform from RAS back to the image orientation.

    See Also
    --------
    get_x_orient_transform : Same computation for any target orientation.
    """
    # Data is reoriented to RAS before it is handed to the Rust warp kernels so
    # that no zooms are negative. Vector components depend on the warp convention
    # as well; convert_warp handles those.
    return get_x_orient_transform(img, "RAS")


def _reorient(img: nib.Nifti1Image, transform: npt.NDArray[Any]) -> nib.Nifti1Image:
    """Return ``img`` with its axes reordered and flipped by ``transform``."""
    # nibabel's hint asks for nested sequences, but it indexes this as an array
    return img.as_reoriented(transform)  # pyright: ignore[reportArgumentType]


def afni_orientation(affine: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
    """Scanner axes AFNI takes the voxel axes of a grid to run along.

    They follow ``nifti_mat44_to_orientation`` of the NIfTI library: of the 24
    signed permutations with the grid's handedness, the one closest to its
    directions.
    ``nibabel.orientations.io_orientation`` assigns the axes one at a time, which
    can give another answer on a grid tilted by nearly 45 degrees.

    Parameters
    ----------
    affine : numpy.ndarray, shape (4, 4)
        Affine of the grid.

    Returns
    -------
    numpy.ndarray of float64, shape (3, 2)
        Row ``q`` is ``(n, f)``: voxel axis ``q`` runs along world (RAS) axis ``n``
        with sign ``f``, as returned by ``io_orientation``.
    """
    # The grid axes, made perpendicular in turn as the NIfTI library does. That
    # matters only for a sheared sform. It leaves projections up to 1e-4 alone.
    directions = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    for axis, earlier in ((1, 0), (2, 0), (2, 1)):
        projection = directions[:, axis] @ directions[:, earlier]
        if abs(projection) > 1e-4:
            directions[:, axis] -= projection * directions[:, earlier]
            directions[:, axis] /= np.linalg.norm(directions[:, axis])
    handedness = np.linalg.det(directions)
    best, best_score = np.zeros((3, 2)), -np.inf
    for world_axes in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            candidate = np.zeros((3, 3))
            candidate[list(world_axes), range(3)] = signs
            score = np.sum(candidate * directions)
            if np.linalg.det(candidate) * handedness > 0 and score > best_score:
                best, best_score = np.column_stack([world_axes, signs]), score
    return best


def _split_affine(
    affine: npt.NDArray[np.floating[Any]] | None,
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
]:
    """Split an affine into the origin, axis directions and spacing of its grid.

    These describe a grid to the compiled kernels. The axes are made orthogonal
    in order, the first keeping its direction, so any shear is dropped. The
    arithmetic is that of ``transforms3d.affines.decompose44``, so the result is
    the same to the last bit: keep the order of the operations.

    Parameters
    ----------
    affine : numpy.ndarray, shape (4, 4)
        Voxel-to-world affine, as in ``image.affine``.

    Returns
    -------
    origin : numpy.ndarray, shape (3,)
        World position of the first voxel.
    directions : numpy.ndarray, shape (3, 3)
        Unit vectors of the grid axes, in columns; a rotation, without
        reflection.
    spacing : numpy.ndarray, shape (3,)
        Voxel size along each axis. The first is negative if the affine has a
        reflection.

    Raises
    ------
    ValueError
        If ``affine`` is None, as for an image without one.
    """
    if affine is None:
        raise ValueError("The image has no affine.")
    axes = np.array(affine[:3, :3]).T
    x: npt.NDArray[np.floating[Any]] = axes[0]
    y: npt.NDArray[np.floating[Any]] = axes[1]
    z: npt.NDArray[np.floating[Any]] = axes[2]
    size_x = math.sqrt(np.sum(x**2))
    x /= size_x
    y -= np.dot(x, y) * x
    size_y = math.sqrt(np.sum(y**2))
    y /= size_y
    z -= np.dot(x, z) * x + np.dot(y, z) * y
    size_z = math.sqrt(np.sum(z**2))
    z /= size_z

    directions = np.array([x, y, z]).T
    if np.linalg.det(directions) < 0:
        size_x *= -1
        directions[:, 0] *= -1
    return affine[:3, 3], directions, np.array([size_x, size_y, size_z])


def _split_grid(
    affine: npt.NDArray[np.floating[Any]] | None, shape: tuple[int, ...]
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
]:
    """Split an affine with :func:`_split_affine`, with a warning if it is sheared.

    ``affine`` and ``shape`` are those the kernels are given, in RAS order: which
    voxels a dropped shear moves depends on the order of the axes. ``shape`` may have
    more than three axes.
    """
    parts = _split_affine(affine)
    given = np.asarray(affine, dtype=np.float64)
    _warn_if_sheared(given.tobytes(), (shape[0], shape[1], shape[2]))
    return parts


# remembered, so that a grid gives one warning and not one for each frame
@functools.lru_cache(maxsize=32)
def _warn_if_sheared(affine_bytes: bytes, shape: tuple[int, int, int]) -> None:
    """Log a warning if :func:`_split_affine` moves voxels of a grid noticeably."""
    affine = np.frombuffer(affine_bytes, dtype=np.float64).reshape(4, 4)
    origin, directions, spacing = _split_affine(affine)
    corners = (
        np.indices((2, 2, 2)).reshape(3, -1)
        * (np.maximum(np.array(shape) - 1, 0)[:, np.newaxis])
    )
    given = affine[:3, :3] @ corners + affine[:3, 3:]
    used = (directions * spacing) @ corners + origin[:, np.newaxis]
    moved = np.linalg.norm(given - used, axis=0).max()
    if moved > 0.05 * np.abs(spacing).min():
        logger.warning(
            "The affine of an image of shape %s (in RAS order) is sheared, which is "
            "not supported: its voxels are taken to be up to %.2g mm from where the "
            "affine puts them. Resample the image to a grid without shear first",
            shape,
            moved,
        )


@dataclass(frozen=True, slots=True)
class _RasGrid:
    """A grid with its axes reordered and flipped to RAS, as the kernels take it.

    The arrays are shared between callers and cannot be written to.
    """

    to_ras: npt.NDArray[Any]
    """Orientation transform of the stored data to RAS, for `_apply_orientation`."""
    from_ras: npt.NDArray[Any]
    """The transform back."""
    shape: tuple[int, int, int]
    origin: npt.NDArray[np.floating[Any]]
    directions: npt.NDArray[np.floating[Any]]
    spacing: npt.NDArray[np.floating[Any]]


def _ras_grid(img: nib.Nifti1Image) -> _RasGrid:
    """The grid of an image, in RAS orientation.

    Only the image's shape and affine are used. The last grids are remembered:
    working one out takes many small steps in Python, which only one thread at a
    time can run, and the frames of a series all have the same one.
    """
    if img.affine is None:
        raise ValueError("The image has no affine.")
    nx, ny, nz = img.shape[:3]
    affine = np.asarray(img.affine, dtype=np.float64)
    return _cached_ras_grid(affine.tobytes(), (nx, ny, nz))


@functools.lru_cache(maxsize=32)
def _cached_ras_grid(affine_bytes: bytes, shape: tuple[int, int, int]) -> _RasGrid:
    affine = np.frombuffer(affine_bytes, dtype=np.float64).reshape(4, 4)
    stored = nib.orientations.io_orientation(affine)
    ras = nib.orientations.axcodes2ornt("RAS")
    to_ras = _ornt_transform(stored, ras)
    from_ras = _ornt_transform(ras, stored)
    ras_shape = [0, 0, 0]
    for size, axis in zip(shape, to_ras[:, 0], strict=True):
        ras_shape[int(axis)] = size
    origin, directions, spacing = _split_grid(
        affine @ nib.orientations.inv_ornt_aff(to_ras, shape), tuple(ras_shape)
    )
    for array in (to_ras, from_ras, origin, directions, spacing):
        array.setflags(write=False)
    return _RasGrid(
        to_ras,
        from_ras,
        (ras_shape[0], ras_shape[1], ras_shape[2]),
        origin,
        directions,
        spacing,
    )


def _check_fsl_header(img: nib.Nifti1Image) -> None:
    """Raise ValueError if an image's header contradicts itself where FSL reads it.

    That is about left and right, and about the voxel sizes: FSL takes those in the
    header, and the affine may have others.
    """
    header = img.header
    if not _has_voxel_sizes_of_affine(img):
        raise ValueError(
            "cannot use FSL transforms with an image whose voxel sizes (pixdim) are not "
            "those of its sform; correct its header first"
        )
    sform = header.get_sform(coded=True)[0]
    if sform is None or int(header["qform_code"]) == 0:
        return
    # FSL's x axis depends on the handedness, so the two orientations must agree. That
    # of the qform is the sign of pixdim[0], also if its rotation is not valid.
    sform_right_handed = np.linalg.det(np.asarray(sform)[:3, :3]) > 0
    if sform_right_handed != (float(header["pixdim"][0]) >= 0):
        raise ValueError(
            "cannot use FSL transforms with an image whose sform and qform disagree "
            "about left and right; correct its header first"
        )


def _ras_to_format_matrix(
    affine: npt.NDArray[np.floating[Any]], format: str
) -> npt.NDArray[np.floating[Any]]:
    """Matrix from world (RAS) vector components to a warp format's components.

    ``"itk"`` and ``"ants"`` fields hold world components. The other formats
    follow the voxel grid instead, so on an oblique grid they differ from the
    world components by a rotation, not only by signs:

    * ``"afni"``: x, y and z are the grid axes closest to L, P and S.
    * ``"fsl"``: components are along the voxel axes in storage order, with the
      first negated when the affine has a positive determinant.

    Parameters
    ----------
    affine : numpy.ndarray, shape (4, 4)
        Affine of the field, in its storage orientation.
    format : str
        A key of ``WARP_ITK_FLIPS``, or ``_GRID_FRAME``.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        ``M`` such that ``M @ ras_vector`` gives the components in ``format``.

    Raises
    ------
    ValueError
        If ``format`` is not recognized.
    """
    if format in ("itk", "ants"):
        return np.diag(WARP_ITK_FLIPS[format]).astype(np.float64)

    # ornt[q] = (n, f): voxel axis q runs along world axis n with sign f
    if format == "afni":
        ornt = afni_orientation(affine)
    else:
        ornt = nib.orientations.io_orientation(affine)
    canonical = affine @ nib.orientations.inv_ornt_aff(ornt, (1, 1, 1))
    # columns: world directions of the grid axes nearest R, A and S (the same
    # decomposition the kernels are given)
    _, directions, _ = _split_affine(canonical)
    ras_to_grid = np.linalg.inv(directions)

    if format == _GRID_FRAME:
        return ras_to_grid
    if format == "afni":
        return np.diag(WARP_ITK_FLIPS["afni"]) @ ras_to_grid
    if format != "fsl":
        raise ValueError(f"warp format {format} not recognized")
    grid_to_voxel = np.zeros((3, 3))
    for voxel_axis, (world_axis, sign) in enumerate(ornt):
        grid_to_voxel[voxel_axis, int(world_axis)] = sign
    if np.linalg.det(affine[:3, :3]) > 0:
        grid_to_voxel[0] *= -1
    return grid_to_voxel @ ras_to_grid


@functools.lru_cache(maxsize=32)
def _component_matrix(
    affine_bytes: bytes, in_frame: str, out_frame: str
) -> npt.NDArray[np.floating[Any]]:
    """Matrix between two component frames, on the grid of a float64 affine."""
    affine = np.frombuffer(affine_bytes, dtype=np.float64).reshape(4, 4)
    matrix = _ras_to_format_matrix(affine, out_frame) @ np.linalg.inv(
        _ras_to_format_matrix(affine, in_frame)
    )
    # Most conversions only swap and negate components. Drop rounding noise (and
    # the ~1e-7 a qform leaves in an axis-aligned affine) so those are exact.
    rounded = np.round(matrix)
    if np.abs(matrix - rounded).max() < 1e-6:
        matrix = rounded
    matrix.setflags(write=False)
    return matrix


def _convert_components(
    warp: nib.Nifti1Image, in_frame: str, out_frame: str
) -> nib.Nifti1Image:
    """Re-express a displacement field's vectors in another component frame.

    Parameters
    ----------
    warp : nibabel.Nifti1Image
        Displacement field, ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``.
    in_frame, out_frame : str
        Component frames: keys of ``WARP_ITK_FLIPS``, or ``_GRID_FRAME``.

    Returns
    -------
    nibabel.Nifti1Image
        Field of shape ``(X, Y, Z, 3)`` on the same grid, float64 in memory.
    """
    affine = np.asarray(warp.affine, dtype=np.float64)
    matrix = _component_matrix(affine.tobytes(), in_frame, out_frame)

    data = np.asarray(warp.get_fdata(caching="unchanged"))
    # drop only the singleton frame axis of a 5D warp, so a spatial axis of
    # size 1 (a single-slice image) is kept
    if data.ndim == 5:
        data = data[..., 0, :]
    # a new array: get_fdata() can return the caller's own data
    out = np.zeros(data.shape, dtype=np.float64)
    for row in range(3):
        for col in range(3):
            # skipping zeros keeps a NaN or inf in one component out of the others
            if matrix[row, col] != 0:
                out[..., row] += matrix[row, col] * data[..., col]
    return nib.Nifti1Image(out, warp.affine, warp.header)


def _map_to_vectors(
    data: npt.NDArray[Any], img: nib.Nifti1Image, axis: str, format: str
) -> npt.NDArray[np.float64]:
    """The displacement vectors of one frame of a displacement map.

    Parameters
    ----------
    data : numpy.ndarray
        The frame, shape ``(X, Y, Z)``.
    img : nibabel.Nifti1Image
        The displacement map, for its grid.
    axis : str
        Voxel axis the map is along, one of the keys of ``AXIS_MAP``.
    format : str
        Convention of the vectors, a key of ``WARP_ITK_FLIPS``.

    Returns
    -------
    numpy.ndarray
        Vectors of shape ``(X, Y, Z, 3)`` on the grid of the map, in Fortran
        order, as the kernels use them.
    """
    _require_real(img)
    # The value is along the grid axis that the voxel axis is nearest to, with the
    # sign of that axis, and negated from the map's content-shift convention to
    # the field's sampling convention.
    grid_axis, axis_sign = _ras_grid(img).to_ras[AXIS_MAP[axis]]
    affine = np.asarray(img.affine, dtype=np.float64)
    matrix = _component_matrix(affine.tobytes(), _GRID_FRAME, format)
    direction = matrix[:, int(grid_axis)] * (axis_sign * _MAP_FIELD_SIGN)

    values = data.astype(np.float32, copy=False)
    vectors = np.zeros((*data.shape, 3), dtype=np.float64, order="F")
    for component in range(3):
        # skipping zeros keeps a NaN or inf out of the other components
        if direction[component] != 0:
            # in float64: NumPy 1 would keep the product with a scalar in float32
            vectors[..., component] += np.multiply(
                values, direction[component], dtype=np.float64
            )
    return vectors


def displacement_map_to_field(
    displacement_map: nib.Nifti1Image,
    axis: str = "y",
    format: str = "itk",
    frame: int = 0,
) -> nib.Nifti1Image:
    """Convert a 1-channel displacement map to a 3-channel displacement field.

    The scalar displacement becomes a vector along the voxel axis ``axis``, for
    any storage orientation. In the ``"itk"`` and ``"ants"`` conventions, whose
    components are along the world axes, an oblique image gives a vector with
    more than one nonzero component.

    Parameters
    ----------
    displacement_map : nibabel.Nifti1Image
        Displacement map in mm along the voxel axis ``axis``, 3D or 4D
        (``(X, Y, Z)`` or ``(X, Y, Z, frames)``).
    axis : str, default "y"
        Voxel axis the displacement map is along, one of the keys of
        ``AXIS_MAP``. Only the axis is used; a trailing ``"-"`` has no effect.
    format : str, default "itk"
        Warp convention of the output field: ``"itk"``, ``"fsl"``, ``"ants"``
        or ``"afni"``.
    frame : int, default 0
        Frame to convert when ``displacement_map`` is 4D. Ignored for 3D maps.

    Returns
    -------
    nibabel.Nifti1Image
        Displacement field in mm with the vector intent, on the same grid as
        ``displacement_map``. Its shape is ``(X, Y, Z, 3)`` for ``"itk"`` and
        ``"fsl"`` and ``(X, Y, Z, 1, 3)`` for ``"ants"`` and ``"afni"``.

    Raises
    ------
    ValueError
        If ``format`` is not recognized, or the map is not 3D or 4D, or ``format``
        is ``"fsl"`` and the map's sform and qform disagree about left and right.

    See Also
    --------
    displacement_field_to_map : Inverse operation.
    convert_warp : Conversion between warp conventions.
    """
    # select the frame before anything else: reorienting a 4D image reads all of
    # it, so converting a series frame by frame would be quadratic in its length
    if displacement_map.ndim == 4:
        displacement_map = nib.Nifti1Image(
            np.asarray(_read_slice(displacement_map.dataobj, (..., frame))),
            displacement_map.affine,
            displacement_map.header,
        )

    if displacement_map.ndim != 3:
        raise ValueError(
            f"displacement map must be 3D or 4D; got shape {displacement_map.shape}"
        )
    if format not in WARP_ITK_FLIPS:
        raise ValueError(f"Output type {format} not recognized")
    if format == "fsl":
        _check_fsl_header(displacement_map)

    # Reoriented to RAS and back: the voxels stay as they are, but if they are not
    # in RAS order, nibabel now gives the affine as an aligned sform alone.
    to_canonical, from_canonical = get_ras_orient_transform(displacement_map)
    grid = _reorient(_reorient(displacement_map, to_canonical), from_canonical)
    vectors = _map_to_vectors(np.asarray(grid.dataobj), grid, axis, format)
    return _finish_warp(nib.Nifti1Image(vectors, grid.affine, grid.header), format)


def displacement_field_to_map(
    displacement_field: nib.Nifti1Image,
    axis: str = "y",
    format: str = "itk",
) -> nib.Nifti1Image:
    """Extract a 1-channel displacement map from a 3-channel displacement field.

    This is the inverse of :func:`displacement_map_to_field`. The component of
    each vector along the voxel axis ``axis`` is returned as a scalar map; the
    components along the other two voxel axes are discarded. Nothing is lost for
    EPI distortion-correction warps, whose displacement lies entirely along the
    phase-encoding axis.

    Parameters
    ----------
    displacement_field : nibabel.Nifti1Image
        Displacement field in mm, in the ``format`` convention. Either 4D
        ``(X, Y, Z, 3)`` or 5D ``(X, Y, Z, 1, 3)``.
    axis : str, default "y"
        Voxel axis to extract along, one of the keys of ``AXIS_MAP``. Only the
        axis is used; a trailing ``"-"`` has no effect.
    format : str, default "itk"
        Warp convention of ``displacement_field``: ``"itk"``, ``"fsl"``,
        ``"ants"`` or ``"afni"``.

    Returns
    -------
    nibabel.Nifti1Image
        Displacement map in mm along ``axis``, shape ``(X, Y, Z)``, on the same
        grid as ``displacement_field`` and with no NIfTI intent set.

    Raises
    ------
    ValueError
        If the field is not ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``, if
        ``format`` is not recognized, or if it is ``"fsl"`` and the field's sform
        and qform disagree about left and right.

    See Also
    --------
    displacement_map_to_field : Inverse operation.
    """
    axis_code = AXIS_MAP[axis]
    _check_warp(displacement_field, format, "Input")

    # Inverse of displacement_map_to_field: take the components along the grid's
    # own axes, reorient to RAS, pick the channel for the PE axis and undo the
    # map/field sign and reorient flip to recover the data-space scalar; then
    # reorient that scalar to the field's original grid.
    field_grid = _convert_components(displacement_field, format, _GRID_FRAME)
    to_canonical, from_canonical = get_ras_orient_transform(field_grid)
    field_ras = _reorient(field_grid, to_canonical)

    to_canonical_arr = np.asarray(to_canonical)
    ras_axis_code = int(to_canonical_arr[axis_code, 0])
    reorient_sign = float(to_canonical_arr[axis_code, 1])
    map_field_sign = _MAP_FIELD_SIGN

    data = field_ras.get_fdata(caching="unchanged")
    map_data = data[..., ras_axis_code] * (reorient_sign * map_field_sign)
    # Drop the vector intent so downstream tools don't misread the 1-channel
    # result as a field.
    map_header = field_ras.header.copy()
    map_header.set_intent("none", (), "")
    map_ras = nib.Nifti1Image(map_data, field_ras.affine, map_header)
    _as_new_data(map_ras)
    return _reorient(map_ras, from_canonical)


def _check_warp(warp: nib.Nifti1Image, format: str, label: str) -> None:
    """Raise ValueError unless ``warp`` is a single field in a known format.

    Parameters
    ----------
    warp : nibabel.Nifti1Image
        Displacement field to check.
    format : str
        Warp convention, which must be a key of ``WARP_ITK_FLIPS``.
    label : str
        ``"Input"`` or ``"Output"``, used in the message for a bad ``format``.

    Raises
    ------
    ValueError
        If the shape, the data type or the format is not supported, or the format
        is ``"fsl"`` and the header is contradictory about left and right.
    """
    # 4D (X,Y,Z,3) or 5D (X,Y,Z,1,3) (ANTs/AFNI single warp)
    if warp.ndim == 4:
        if warp.shape[-1] != 3:
            raise ValueError("Warp must have size 3 in last axis.")
    elif warp.ndim == 5:
        if warp.shape[3] != 1 or warp.shape[-1] != 3:
            raise ValueError(
                "5D warp must have singleton 4th axis and size 3 in last axis "
                f"(got shape {tuple(warp.shape)})."
            )
    else:
        raise ValueError("Input warp must be 4D or 5D.")
    _require_real(warp)
    if format not in WARP_ITK_FLIPS:
        raise ValueError(f"{label} type {format} not recognized")
    if format == "fsl":
        _check_fsl_header(warp)


def _voxel_sizes(img: nib.Nifti1Image) -> npt.NDArray[np.floating[Any]]:
    """Return the voxel sizes in mm along the three voxel axes.

    They are the ones in the header, unless the affine has others: the grid that the
    kernels work on is the affine's. The header's keep their type, float32, which the
    rounding of the field maps depends on.
    """
    if img.affine is None or _has_voxel_sizes_of_affine(img):
        return np.asarray(img.header.get_zooms()[:3])
    return _affine_voxel_sizes(img)


def _affine_voxel_sizes(img: nib.Nifti1Image) -> npt.NDArray[np.float64]:
    columns = np.asarray(img.affine, dtype=np.float64)[:3, :3]
    return np.sqrt((columns**2).sum(axis=0))


def _has_voxel_sizes_of_affine(img: nib.Nifti1Image) -> bool:
    """Whether the voxel sizes in an image's header are those of its affine."""
    sizes = np.asarray(img.header.get_zooms()[:3])
    return np.allclose(sizes, _affine_voxel_sizes(img), rtol=1e-3, atol=0)


def _forget_old_data(header: nib.Nifti1Header) -> None:
    """Remove what a header says about the values of the image it came from, in place.

    That is the display range, the description, and the extensions: AFNI's holds the
    dataset's name, history, labels and range. The grid, units, intent and timing
    stay.
    """
    header.extensions.clear()
    header["cal_min"] = header["cal_max"] = 0
    header["descrip"] = header["aux_file"] = b""


def _as_new_data(img: nib.Nifti1Image) -> None:
    """Fit the header of an image to its data, in place, and save it as floating point.

    Results take their header from another image, whose values it may describe; see
    :func:`_forget_old_data`. It often has an integer data type. nibabel would then
    save them as scaled integers, which loses precision and is not supported for
    displacement fields by every reader. A float64 header would double the size of
    float32 results.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose header is set to float32, or left at float64 if its data is
        float64 too. Its data is not touched.
    """
    _forget_old_data(img.header)
    data_dtype = _read_slice(img.dataobj, (slice(1),) * img.ndim).dtype
    if not (img.get_data_dtype() == np.float64 and data_dtype == np.float64):
        img.set_data_dtype(np.float32)


def _finish_warp(warp: nib.Nifti1Image, format: str) -> nib.Nifti1Image:
    """Give an ``(X, Y, Z, 3)`` field the shape and intent ``format`` expects.

    Parameters
    ----------
    warp : nibabel.Nifti1Image
        Displacement field whose components are already in ``format``.
    format : str
        A key of ``WARP_ITK_FLIPS``.

    Returns
    -------
    nibabel.Nifti1Image
        The field with the vector intent and a floating-point data type,
        ``(X, Y, Z, 1, 3)`` for ``"ants"`` and ``"afni"`` and ``(X, Y, Z, 3)``
        otherwise.
    """
    data = np.asarray(warp.dataobj)
    if format in ("afni", "ants"):
        data = data[..., np.newaxis, :]
    out = nib.Nifti1Image(data, warp.affine, warp.header)
    # part of the ANTs convention, and harmless in the others
    out.header.set_intent("vector", (), "")
    _as_new_data(out)
    return out


def convert_warp(
    in_warp: nib.Nifti1Image, in_type: str, out_type: str
) -> nib.Nifti1Image:
    """Convert a displacement field between warp conventions.

    The conventions differ in the axes the vector components are along, and in
    shape: ``"ants"`` and ``"afni"`` fields are 5D with a singleton fourth axis.
    ``"itk"`` and ``"ants"`` components are along the world axes, ``"afni"``
    components along the grid axes nearest to them, and
    ``"fsl"`` components along the voxel axes in storage order. Converting
    between the two groups on an oblique grid therefore rotates the vectors.

    The field is taken to lead to an image on its own grid. For FSL and AFNI fields
    between two grids, such as a T1w-to-template warp, use
    :func:`warpkit.transforms.field_to_itk` and
    :func:`warpkit.transforms.field_from_itk`.

    Parameters
    ----------
    in_warp : nibabel.Nifti1Image
        Displacement field in mm, either 4D ``(X, Y, Z, 3)`` or 5D
        ``(X, Y, Z, 1, 3)``.
    in_type : str
        Convention of ``in_warp``: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.
    out_type : str
        Convention of the output: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.

    Returns
    -------
    nibabel.Nifti1Image
        Displacement field in the ``out_type`` convention, on the same grid as
        ``in_warp`` and with the vector intent set. Its shape is
        ``(X, Y, Z, 1, 3)`` for ``"ants"`` and ``"afni"`` and ``(X, Y, Z, 3)``
        otherwise.

    Raises
    ------
    ValueError
        If ``in_warp`` is not 4D or 5D, its last axis does not have size 3, a
        5D warp does not have a singleton fourth axis, ``in_type`` or
        ``out_type`` is not recognized, or one of them is ``"fsl"`` and the header
        of ``in_warp`` contradicts itself about left and right or the voxel sizes.
    """
    _check_warp(in_warp, in_type, "Input")
    _check_warp(in_warp, out_type, "Output")
    return _finish_warp(_convert_components(in_warp, in_type, out_type), out_type)

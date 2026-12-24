"""Warp inversion, composition, resampling and measures on NIfTI images.

Each function reorients its images to RAS, hands them to a compiled kernel of
``warpkit._core`` and returns the result on the original grid.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from . import _core
from ._dataobj import _read_slice, _require_real
from ._progress import Stage
from ._warp_formats import (
    _MAP_FIELD_SIGN,
    AXIS_MAP,
    _apply_orientation,
    _as_new_data,
    _finish_warp,
    _forget_old_data,
    _ras_grid,
    _RasGrid,
    _reorient,
    _split_grid,
    get_ras_orient_transform,
)
from .concurrency import limits_cpus, run_executor

logger = logging.getLogger(__name__)

# image interpolation modes of resample_image, also the CLI ``choices=`` list
INTERPOLATIONS = ("nearest", "linear", "cubic", "lanczos")


@limits_cpus()
def invert_displacement_maps(
    displacement_maps: nib.Nifti1Image,
    axis: str = "y",
    verbose: bool = False,
    ignore_rotation: bool = False,
    n_cpus: int | None = None,
) -> nib.Nifti1Image:
    """Invert a series of 1-channel displacement maps frame by frame.

    Each frame is inverted iteratively. The volume is padded by one
    voxel on every side during inversion and cropped back afterwards. Progress
    is logged at INFO level.

    Parameters
    ----------
    displacement_maps : nibabel.Nifti1Image
        4D displacement maps in mm along the voxel axis ``axis``, shape
        ``(X, Y, Z, frames)``.
    axis : str, default "y"
        Voxel axis the displacement maps are along, one of the keys of
        ``AXIS_MAP``. Only the axis is used; a trailing ``"-"`` has no effect.
    verbose : bool, default False
        If True, print per-iteration output from the inverter.
    ignore_rotation : bool, default False
        If True, invert in voxel (data) space by passing an identity rotation
        to the inverter instead of the rotation from the affine. Use this for
        maps defined along a voxel axis of an oblique acquisition, so the
        inversion is done in the grid frame the maps are defined in.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: all available).
        The result does not depend on it.

    Returns
    -------
    nibabel.Nifti1Image
        Inverted displacement maps in mm along ``axis``, float32, on the same
        grid as ``displacement_maps``.

    Raises
    ------
    ValueError
        If ``displacement_maps`` is not 4D.
    """
    return _invert_maps(displacement_maps, axis, verbose, ignore_rotation)


def _invert_maps(
    maps: nib.Nifti1Image,
    axis: str,
    verbose: bool,
    ignore_rotation: bool,
    to_mm: Callable[[npt.NDArray[Any]], npt.NDArray[Any]] = lambda frame: frame,
) -> nib.Nifti1Image:
    """Invert maps that ``to_mm`` turns into displacement maps, frame by frame.

    ``to_mm`` gets one frame of ``maps`` at a time, so that converting a series
    takes no second copy of it. The rest is described at
    :func:`invert_displacement_maps`.
    """
    if maps.ndim != 4:
        raise ValueError(
            "displacement_maps must be 4D (X, Y, Z, frames); got shape "
            f"{tuple(maps.shape)}. Add a trailing frame axis of "
            "length 1 to invert a single 3D map."
        )
    _require_real(maps)
    # get the axis (in the native data grid) this displacement map is along
    axis_code = AXIS_MAP[axis]

    # we convert the data to RAS, for passing to the Rust inverter
    # but then return to original coordinate system after
    to_canonical, from_canonical = get_ras_orient_transform(maps)

    # get to RAS orientation
    maps_ras = _reorient(maps, to_canonical)

    # as_reoriented moves the grid to RAS but carries neither the PE axis index
    # nor the sign of the (scalar, data-space) displacement values with it.
    # Reconstruct both here, in RAS.
    # to_canonical[q] = (n, f) means native axis q maps to RAS axis n with flip f:
    #   * ras_axis_code  - the RAS axis the native PE axis (axis_code) maps to.
    #   * reorient_sign  - if that mapping flipped the axis (f == -1), "+axis"
    #     now points the other way, so the values need negating to stay in the
    #     +RAS-axis convention.
    #   * map_field_sign - the content-shift -> sampling-offset sign
    #     (_MAP_FIELD_SIGN), the same on every axis: the Rust inverter works on
    #     sampling-offset fields.
    to_canonical_arr = np.asarray(to_canonical)
    ras_axis_code = int(to_canonical_arr[axis_code, 0])
    reorient_sign = float(to_canonical_arr[axis_code, 1])
    map_field_sign = _MAP_FIELD_SIGN
    sign = reorient_sign * map_field_sign

    # get data
    data = maps_ras.dataobj

    # split affine into components
    translations, rotations, zooms = _split_grid(maps_ras.affine, maps_ras.shape)

    # invert in data space: drop the affine's rotation so the inverter works in the
    # voxel grid frame the map is composed along, not the physical orientation
    if ignore_rotation:
        rotations = np.eye(3)

    # invert maps
    new_data = np.zeros(data.shape, dtype=np.float32, order="F")

    def frames() -> Iterator[tuple[npt.NDArray[Any]]]:
        for i_vol in range(data.shape[-1]):
            # convert the values to the sampling-offset, +RAS-axis convention
            # the inverter expects, and pad to avoid edge effects of the inverse
            yield (np.pad(to_mm(_read_slice(data, (..., i_vol))) * sign, pad_width=1),)

    def invert_frame(mod_data: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
        # the Rust inverter releases the GIL, so frames run in parallel threads
        return _core.invert_displacement_map(
            mod_data,
            translations,
            rotations,
            zooms,
            axis=ras_axis_code,
            verbose=verbose,
        )

    def store_frame(i_vol: int, inverted: npt.NDArray[np.float64]) -> None:
        logger.debug("Inverted the displacement map of frame %d", i_vol)
        # crop the padding and convert back to the native data-space convention
        new_data[..., i_vol] = (
            inverted[
                1 : data.shape[0] + 1, 1 : data.shape[1] + 1, 1 : data.shape[2] + 1
            ]
            * sign
        )
        stage.step()

    with Stage("Inverting displacement maps", data.shape[-1]) as stage:
        run_executor(
            ncpus=_core.thread_count(),
            fn=invert_frame,
            iterator=frames(),
            post_fn=store_frame,
            n_items=data.shape[-1],
        )

    # make new image in original orientation
    inv_displacement_maps = _reorient(
        nib.Nifti1Image(new_data, maps_ras.affine, maps_ras.header),
        from_canonical,
    )
    _as_new_data(inv_displacement_maps)

    # return inverted maps
    return inv_displacement_maps


def invert_displacement_field(
    displacement_field: nib.Nifti1Image,
    verbose: bool = False,
    ignore_rotation: bool = False,
) -> nib.Nifti1Image:
    """Invert a 3-channel displacement field.

    The field is inverted iteratively. The spatial axes are padded by
    one voxel on every side during inversion and cropped back afterwards.

    Parameters
    ----------
    displacement_field : nibabel.Nifti1Image
        Displacement field in mm in the ITK convention, shape
        ``(X, Y, Z, 3)``.
    verbose : bool, default False
        If True, print per-iteration output from the inverter.
    ignore_rotation : bool, default False
        If True, invert in voxel (data) space by passing an identity rotation
        to the inverter instead of the rotation from the affine.

    Returns
    -------
    nibabel.Nifti1Image
        Inverted displacement field in mm, shape ``(X, Y, Z, 3)``, on the same
        grid as ``displacement_field``.

    See Also
    --------
    invert_displacement_maps : Inversion of 1-channel displacement maps.
    """
    # we convert the data to RAS, for passing to the Rust inverter
    # but then return to original coordinate system after
    _require_real(displacement_field)
    to_canonical, from_canonical = get_ras_orient_transform(displacement_field)

    # get to RAS orientation
    displacement_field_ras = _reorient(displacement_field, to_canonical)

    # get data
    data = displacement_field_ras.get_fdata(caching="unchanged")

    # split affine into components
    translations, rotations, zooms = _split_grid(
        displacement_field_ras.affine, displacement_field_ras.shape
    )

    # invert in data space: drop the affine's rotation so the inverter works in the
    # voxel grid frame rather than the physical orientation
    if ignore_rotation:
        rotations = np.eye(3)

    # Pad spatial dims only — leaving the 3-channel axis at size 3 — so we
    # can avoid edge effects of the inverse without adding channels.
    mod_data = np.pad(data, ((1, 1), (1, 1), (1, 1), (0, 0)))

    # invert displacement field
    new_data = _core.invert_displacement_field(
        mod_data, translations, rotations, zooms, verbose=verbose
    )[1 : data.shape[0] + 1, 1 : data.shape[1] + 1, 1 : data.shape[2] + 1, :]

    # make new image
    inv_displacement_field = _reorient(
        nib.Nifti1Image(
            new_data, displacement_field_ras.affine, displacement_field_ras.header
        ),
        from_canonical,
    )
    _as_new_data(inv_displacement_field)

    # return inverted maps
    return inv_displacement_field


# a field as the kernels take it: data, origin, axis directions, spacing
type _KernelField = tuple[
    npt.NDArray[np.inexact[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
]


def _kernel_field(
    transform: nib.Nifti1Image,
) -> _KernelField:
    """An ITK-format field as the kernels take it, in RAS orientation.

    Parameters
    ----------
    transform : nibabel.Nifti1Image
        Displacement field, shape ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``.

    Returns
    -------
    tuple of numpy.ndarray
        The vectors, then the origin, directions and spacing of their grid.

    Raises
    ------
    ValueError
        If the last axis of ``transform`` does not have size 3.
    """
    _require_real(transform)
    grid = _ras_grid(transform)
    data = np.asarray(transform.get_fdata(caching="unchanged"))
    data = _apply_orientation(data, grid.to_ras)

    # drop the singleton frame axis of a 5D (X, Y, Z, 1, 3) field; a plain
    # squeeze would also drop a spatial axis of size 1 (a single-slice image)
    if data.ndim == 5 and data.shape[3] == 1:
        data = data[..., 0, :]

    # check the last dimension for size 3
    if data.shape[-1] != 3:
        raise ValueError("Transform data must have size 3 in last axis")

    return data, grid.origin, grid.directions, grid.spacing


def _resample_frame(
    output_grid: _RasGrid,
    data: npt.NDArray[Any],
    input_grid: _RasGrid,
    transform: nib.Nifti1Image,
    interpolation: str,
) -> npt.NDArray[Any]:
    """:func:`resample_image` for the data of an image alone.

    Parameters
    ----------
    output_grid, input_grid : _RasGrid
        Grids of the reference image and the input image.
    data : numpy.ndarray
        The input image's data, shape ``(X, Y, Z)``, as it is stored.
    transform, interpolation
        See :func:`resample_image`.

    Returns
    -------
    numpy.ndarray
        The resampled data, **in RAS orientation**: integers of the type of
        ``data`` if that is an integer type and ``interpolation`` is
        ``"nearest"``, and float64 otherwise.
    """
    # Nearest only repeats input values, so integers stay integers
    keep_integers = interpolation == "nearest" and np.issubdtype(data.dtype, np.integer)
    in_dtype = data.dtype
    labels = None
    if keep_integers:
        # The kernel works in float64, which holds every integer only up to 2^53.
        # Beyond that, resample positions in a table of the values instead. Entry 0
        # is the 0 that points outside the image get.
        if data.size and (int(data.max()) > 2**53 or int(data.min()) < -(2**53)):
            values, positions = np.unique(data, return_inverse=True)
            labels = np.concatenate([np.zeros(1, values.dtype), values])
            data = positions.reshape(data.shape) + 1
    else:
        data = data.astype(np.float64, copy=False)

    resampled = _core.resample(
        _apply_orientation(data, input_grid.to_ras),
        input_grid.origin,
        input_grid.directions,
        input_grid.spacing,
        output_grid.shape,
        output_grid.origin,
        output_grid.directions,
        output_grid.spacing,
        *_kernel_field(transform),
        interpolation,
    )
    if not keep_integers:
        return resampled
    if labels is not None:
        return labels[resampled.astype(np.intp)]
    return resampled.astype(in_dtype)


def compose_transforms(
    reference_image: nib.Nifti1Image,
    transforms: Sequence[npt.NDArray[np.floating[Any]] | nib.Nifti1Image],
) -> nib.Nifti1Image:
    """Combine a chain of transforms into one displacement field.

    Resampling an image once through the result is the same as resampling it
    through each transform in turn, without the blurring of repeated
    interpolation.

    Parameters
    ----------
    reference_image : nibabel.Nifti1Image
        Image that defines the output grid. Its data is not used.
    transforms : sequence of numpy.ndarray or nibabel.Nifti1Image
        The transforms, **output side first**: the first is applied to the points
        of ``reference_image``. Each takes a point to the point it samples, and is
        either a 4x4 matrix in RAS scanner millimetres or a displacement field in
        the ITK convention. A field is interpolated linearly, and holds the value
        at its nearest edge for points outside it.

    Returns
    -------
    nibabel.Nifti1Image
        Displacement field in mm in the ITK convention, shape ``(X, Y, Z, 3)``, on
        the grid of ``reference_image``. Give it to :func:`resample_image`.

    Raises
    ------
    ValueError
        If a matrix is not 4x4 with a last row of ``0 0 0 1``, or a field does not
        have three components.

    See Also
    --------
    warpkit.transforms.read_affines : Read affines written by other tools. It
        returns LPS matrices.
    """
    to_canonical, from_canonical = get_ras_orient_transform(reference_image)
    # only the grid matters, so do not reorient (and read) the data
    shape = [0, 0, 0]
    ras_axes = np.asarray(to_canonical)[:, 0]
    for size, ras_axis in zip(reference_image.shape[:3], ras_axes, strict=True):
        shape[int(ras_axis)] = size
    affine = reference_image.affine @ nib.orientations.inv_ornt_aff(
        to_canonical, reference_image.shape[:3]
    )
    chain: list[
        tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]
        | _KernelField
    ] = []
    for transform in transforms:
        if isinstance(transform, np.ndarray):
            if transform.shape != (4, 4) or not np.array_equal(
                transform[3], [0, 0, 0, 1]
            ):
                raise ValueError("an affine must be 4x4 with a last row of 0 0 0 1")
            chain.append((transform[:3, :3], transform[:3, 3]))
        else:
            chain.append(_kernel_field(transform))
    origin, rotations, zooms = _split_grid(affine, tuple(shape))
    field = _reorient(
        nib.Nifti1Image(
            _core.compose_transforms(np.array(shape), origin, rotations, zooms, chain),
            affine,
        ),
        from_canonical,
    )
    return _finish_warp(field, "itk")


def resample_image(
    reference_image: nib.Nifti1Image,
    input_image: nib.Nifti1Image,
    transform: nib.Nifti1Image,
    interpolation: str = "lanczos",
) -> nib.Nifti1Image:
    """Warp an image onto a reference grid with a displacement field.

    Points more than half a voxel outside ``input_image`` are set to 0.

    Parameters
    ----------
    reference_image : nibabel.Nifti1Image
        Image that defines the output grid (shape and affine). Its data is
        not used.
    input_image : nibabel.Nifti1Image
        3D image to resample.
    transform : nibabel.Nifti1Image
        Displacement field in mm in the ITK convention, shape ``(X, Y, Z, 3)``
        or ``(X, Y, Z, 1, 3)``. Use :func:`convert_warp` to convert fields from
        other conventions.
    interpolation : str, default "lanczos"
        How ``input_image`` is interpolated:

        * ``"nearest"``: value of the nearest voxel. Use it for label images
          and masks; no new values appear.
        * ``"linear"``: trilinear. Fastest of the smooth modes; blurs slightly.
        * ``"cubic"``: interpolating cubic B-spline. A NaN or infinite voxel
          spreads along whole rows, so replace those first.
        * ``"lanczos"``: Lanczos windowed sinc, radius 5. Slowest; preserves the
          most detail.

        ``transform`` is always interpolated linearly.

    Returns
    -------
    nibabel.Nifti1Image
        Resampled image on the grid of ``reference_image``. With
        ``"nearest"``, an unscaled integer ``input_image`` gives an image of the
        same integer type, so labels are saved exactly. Otherwise it saves as
        floating point.

    Raises
    ------
    ValueError
        If the last axis of ``transform`` does not have size 3, if
        ``interpolation`` is not recognized, or if ``input_image`` is complex or
        has several values per voxel.
    """
    # Nearest only repeats input values, so integers stay integers
    in_dtype = np.asarray(_read_slice(input_image.dataobj, (slice(1),) * 3)).dtype
    _require_real(input_image)
    keep_integers = interpolation == "nearest" and np.issubdtype(in_dtype, np.integer)
    data = np.asarray(
        input_image.dataobj
        if keep_integers
        else input_image.get_fdata(caching="unchanged")
    )
    resampled = _resample_frame(
        _ras_grid(reference_image),
        data,
        _ras_grid(input_image),
        transform,
        interpolation,
    )

    # return to the orientation of the reference
    to_canonical, from_canonical = get_ras_orient_transform(reference_image)
    reference_ras = _reorient(reference_image, to_canonical)
    resampled_image = _reorient(
        nib.Nifti1Image(resampled, reference_ras.affine, reference_ras.header),
        from_canonical,
    )

    # The header comes from the reference: its data type may not hold integer
    # labels, and saving floats to an integer type would rescale them.
    if keep_integers:
        _forget_old_data(resampled_image.header)
        resampled_image.set_data_dtype(in_dtype)
    else:
        _as_new_data(resampled_image)
    return resampled_image


def compute_hausdorff_distance(
    image1: nib.Nifti1Image, image2: nib.Nifti1Image
) -> float:
    """Compute the average Hausdorff distance between two 3D images.

    The distance is computed from exact Euclidean distance maps using image
    spacing, so it is in mm. Each image is reoriented to RAS before the
    comparison, so the two may store their voxel axes in different orders.

    Parameters
    ----------
    image1 : nibabel.Nifti1Image
        First 3D image, typically a binary mask.
    image2 : nibabel.Nifti1Image
        Second 3D image, typically a binary mask.

    Returns
    -------
    float
        Average Hausdorff distance in mm.
    """
    _require_real(image1, image2)
    # get each image in RAS orientation with its own transform, so two images
    # on the same grid line up voxel for voxel however each one is stored
    image1_ras = _reorient(image1, get_ras_orient_transform(image1)[0])
    image2_ras = _reorient(image2, get_ras_orient_transform(image2)[0])

    # get data
    image1_data = image1_ras.get_fdata(caching="unchanged")
    image2_data = image2_ras.get_fdata(caching="unchanged")

    # split affine into components
    image1_origin, image1_rotations, image1_zooms = _split_grid(
        image1_ras.affine, image1_ras.shape
    )
    image2_origin, image2_rotations, image2_zooms = _split_grid(
        image2_ras.affine, image2_ras.shape
    )

    # compute hausdorff distance
    hausdorff_distance = _core.compute_hausdorff_distance(
        image1_data,
        image1_origin,
        image1_rotations,
        image1_zooms,
        image2_data,
        image2_origin,
        image2_rotations,
        image2_zooms,
    )

    # return hausdorff distance
    return hausdorff_distance


def compute_jacobian_determinant(
    displacement_field: nib.Nifti1Image,
) -> nib.Nifti1Image:
    """Compute the voxelwise Jacobian determinant of a displacement field.

    Parameters
    ----------
    displacement_field : nibabel.Nifti1Image
        Displacement field in mm in the ITK convention, shape ``(X, Y, Z, 3)``.

    Returns
    -------
    nibabel.Nifti1Image
        3D image of the Jacobian determinant, shape ``(X, Y, Z)``, on the same
        grid as ``displacement_field``.
    """
    # get data in RAS orientation
    _require_real(displacement_field)
    to_canonical, from_canonical = get_ras_orient_transform(displacement_field)

    # get to RAS orientation
    displacement_field_ras = _reorient(displacement_field, to_canonical)

    # get data
    data = displacement_field_ras.get_fdata(caching="unchanged")

    # split affine into components
    origin, rotations, zooms = _split_grid(
        displacement_field_ras.affine, displacement_field_ras.shape
    )

    # compute jacobian determinant
    jacobian_determinant = _core.compute_jacobian_determinant(
        data, origin, rotations, zooms
    )

    # make new image
    jacobian_determinant_image = _reorient(
        nib.Nifti1Image(
            jacobian_determinant,
            displacement_field_ras.affine,
            displacement_field_ras.header,
        ),
        from_canonical,
    )
    _as_new_data(jacobian_determinant_image)
    # the field's header may say that it holds vectors
    jacobian_determinant_image.header.set_intent("none", (), "")

    # return jacobian determinant
    return jacobian_determinant_image

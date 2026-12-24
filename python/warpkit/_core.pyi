"""
Compiled core of warpkit: ROMEO phase unwrapping, warp operations
(displacement inversion, resampling, Jacobian determinant, Hausdorff distance),
binary morphology on 3D masks, and MEDIC's per-frame field-map fit and
temporal-consistency correction.

These are low-level functions that operate on plain NumPy arrays. Most users
should call the NIfTI-aware wrappers in :mod:`warpkit.unwrap` and
:mod:`warpkit.utilities` instead, which handle image orientation and the sign
conventions of the different warp formats.

Array arguments are converted to Fortran-ordered arrays of the annotated dtype,
copying when necessary.
"""

from __future__ import annotations

import collections.abc
import typing

import numpy
import numpy.typing

__all__: list[str] = [
    "average_frame_groups",
    "binary_dilation",
    "binary_erosion",
    "binary_fill_holes",
    "calculate_weights",
    "compose_transforms",
    "compute_hausdorff_distance",
    "compute_jacobian_determinant",
    "correlated_frames",
    "echo_turns",
    "invert_displacement_field",
    "invert_displacement_map",
    "largest_connected_component",
    "phase_slopes",
    "resample",
    "romeo_correct_global",
    "romeo_unwrap3d",
    "romeo_unwrap4d",
    "romeo_unwrap_echoes",
    "romeo_voxelquality",
    "set_thread_limit",
    "temporal_consistency",
    "thread_count",
    "wrap_phase",
]

def binary_dilation(
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
    connectivity: int = 1,
    iterations: int = 1,
) -> numpy.typing.NDArray[numpy.bool_]:
    """
    Dilate a 3D binary mask.

    Same result as ``scipy.ndimage.binary_dilation(mask,
    generate_binary_structure(3, connectivity), iterations)``.

    Parameters
    ----------
    mask : array_like of bool, shape (nx, ny, nz)
        Mask to dilate.
    connectivity : int, default 1
        Neighbourhood, as in ``scipy.ndimage.generate_binary_structure(3,
        connectivity)``: 1 (6 neighbours), 2 (18) or 3 (26).
    iterations : int, default 1
        Number of times the dilation is repeated; at least 1.

    Returns
    -------
    numpy.ndarray of bool, shape (nx, ny, nz)
        Dilated mask. Voxels outside the array count as background.

    Raises
    ------
    ValueError
        If `mask` is not 3D, `connectivity` is not 1, 2 or 3, or `iterations`
        is less than 1.
    """

def binary_erosion(
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
    connectivity: int = 1,
    iterations: int = 1,
    border_value: bool = False,
) -> numpy.typing.NDArray[numpy.bool_]:
    """
    Erode a 3D binary mask.

    Same result as ``scipy.ndimage.binary_erosion(mask,
    generate_binary_structure(3, connectivity), iterations,
    border_value=border_value)``.

    Parameters
    ----------
    mask : array_like of bool, shape (nx, ny, nz)
        Mask to erode.
    connectivity : int, default 1
        Neighbourhood, as in ``scipy.ndimage.generate_binary_structure(3,
        connectivity)``: 1 (6 neighbours), 2 (18) or 3 (26).
    iterations : int, default 1
        Number of times the erosion is repeated; at least 1.
    border_value : bool, default False
        Value assumed for voxels outside the array.

    Returns
    -------
    numpy.ndarray of bool, shape (nx, ny, nz)
        Eroded mask.

    Raises
    ------
    ValueError
        If `mask` is not 3D, `connectivity` is not 1, 2 or 3, or `iterations`
        is less than 1.
    """

def binary_fill_holes(
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
    connectivity: int = 1,
) -> numpy.typing.NDArray[numpy.bool_]:
    """
    Fill the holes in a 3D binary mask.

    Same result as ``scipy.ndimage.binary_fill_holes(mask,
    generate_binary_structure(3, connectivity))``: a background voxel becomes
    foreground when no path through background voxels (stepping between
    neighbours) leads from it out of the array.

    Parameters
    ----------
    mask : array_like of bool, shape (nx, ny, nz)
        Mask to fill.
    connectivity : int, default 1
        Neighbourhood of a background voxel: 1 (6 neighbours), 2 (18) or
        3 (26).

    Returns
    -------
    numpy.ndarray of bool, shape (nx, ny, nz)
        Mask with its holes filled.

    Raises
    ------
    ValueError
        If `mask` is not 3D or `connectivity` is not 1, 2 or 3.
    """

def calculate_weights(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    mag: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None = None,
    phase2: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None = None,
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None = None,
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_] | None = None,
) -> numpy.typing.NDArray[numpy.uint8]:
    """
    Compute ROMEO edge weights for a 3D phase image.

    Each weight scores how reliable it is to unwrap across the edge between a
    voxel and its next neighbor along one axis. These are the weights that drive
    the region-growing order in :func:`romeo_unwrap3d`; this function is mainly
    useful for inspecting or debugging unwrapping.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz)
        Wrapped phase in radians.
    mag : array_like of float32, shape (nx, ny, nz), optional
        Magnitude image. Enables the magnitude-coherence term.
    phase2 : array_like of float32, shape (nx, ny, nz), optional
        Wrapped phase of a second echo. Enables the phase-gradient-coherence
        term. Requires `tes`.
    tes : array_like of float32, shape (2,), optional
        Echo times of `phase` and `phase2`, in any consistent unit (only their
        ratio is used). Required when `phase2` is given.
    mask : array_like of bool, shape (nx, ny, nz), optional
        Voxels to include. Edges touching a voxel outside the mask get weight 0.

    Returns
    -------
    numpy.ndarray of uint8, shape (3, nx, ny, nz)
        ``weights[d, i, j, k]`` is the weight of the edge from voxel
        ``(i, j, k)`` to its next neighbor along axis ``d``. Valid edges are
        binned to 1-255, where **lower is more reliable**; 0 marks an edge that
        is invalid, masked out, or falls off the end of the volume.

    Raises
    ------
    ValueError
        If `phase` is not 3D, if an optional array's shape does not match
        `phase`, or if `phase2` is given without two echo times.

    See Also
    --------
    romeo_unwrap3d, romeo_voxelquality

    References
    ----------
    .. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
       spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
       doi:10.1002/mrm.28563
    """

def compute_hausdorff_distance(
    image1: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image1_origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image1_direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image1_spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image2: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image2_origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image2_direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    image2_spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
) -> float:
    """
    Compute the average Hausdorff distance between two images.

    Each image is treated as a binary mask of its nonzero voxels. For every
    nonzero voxel of one image, the distance to the nearest nonzero voxel of the
    other image is measured; these distances are averaged in each direction, and
    the two averages are averaged. This is less sensitive to outliers than the
    classic (maximum) Hausdorff distance.

    Parameters
    ----------
    image1 : array_like of float64, shape (nx, ny, nz)
        First image; nonzero voxels are foreground.
    image1_origin : array_like of float64, shape (3,)
        Physical coordinates of `image1`'s voxel ``(0, 0, 0)``.
    image1_direction : array_like of float64, shape (3, 3)
        Direction cosines of `image1`.
    image1_spacing : array_like of float64, shape (3,)
        Voxel size of `image1`.
    image2 : array_like of float64, shape (nx, ny, nz)
        Second image; nonzero voxels are foreground. Must have the same shape as
        `image1`; reconcile differing image extents before calling this function.
    image2_origin : array_like of float64, shape (3,)
        Physical coordinates of `image2`'s voxel ``(0, 0, 0)``.
    image2_direction : array_like of float64, shape (3, 3)
        Direction cosines of `image2`.
    image2_spacing : array_like of float64, shape (3,)
        Voxel size of `image2`.

    Returns
    -------
    float
        Average Hausdorff distance, in the physical units of the geometry
        (normally mm).

    Raises
    ------
    RuntimeError
        If the two images are not on the same grid, or either has no nonzero
        voxels.

    See Also
    --------
    warpkit.utilities.compute_hausdorff_distance : NIfTI-aware wrapper.
    """

def compute_jacobian_determinant(
    displacement_field: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
) -> numpy.typing.NDArray[numpy.float64]:
    """
    Compute the Jacobian determinant of a displacement field.

    The determinant measures local volume change: 1 means no change, values below
    1 mean compression and values above 1 mean expansion.

    Parameters
    ----------
    displacement_field : array_like of float64, shape (nx, ny, nz, 3)
        Displacement vectors in physical coordinates (normally mm). The last axis
        holds the components along the physical axes defined by `direction`.
    origin : array_like of float64, shape (3,)
        Physical coordinates of voxel ``(0, 0, 0)``. Does not affect the result.
    direction : array_like of float64, shape (3, 3)
        Direction cosines; column ``j`` is the physical direction of voxel axis
        ``j``.
    spacing : array_like of float64, shape (3,)
        Voxel size along each voxel axis, in the same units as the displacements.

    Returns
    -------
    numpy.ndarray of float64, shape (nx, ny, nz)
        Jacobian determinant at each voxel.

    See Also
    --------
    warpkit.utilities.compute_jacobian_determinant : NIfTI-aware wrapper.

    Notes
    -----
    The result is ``det(I + du/dx)``, where ``u`` is the displacement and ``x`` the
    physical position, i.e. the volume change of the mapping ``x -> x + u(x)``
    used by :func:`resample`. Derivatives are central differences between
    neighboring voxels; at the edge of the volume the outermost value is
    repeated.
    """

def correlated_frames(
    echo_1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    first: int,
    brain_masks: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
    threshold: float = 0.98,
) -> numpy.typing.NDArray[numpy.bool_]:
    """
    Find the frames whose first echo is like that of each frame of a batch.

    Two frames are alike if their Pearson correlation over the brain mask of the
    frame of the batch is above `threshold`. Frames that are done together share
    each read of `echo_1`, which takes most of the time. Rounding (about 1e-14)
    depends on which frames are in a batch.

    Parameters
    ----------
    echo_1 : array_like of float32, shape (nx, ny, nz, n_frames)
        Unwrapped first-echo phase of every frame. All values must be finite,
        also those outside the masks. Pass a Fortran-ordered array to avoid a copy
        on every call.
    first : int
        Index in `echo_1` of the first frame of the batch.
    brain_masks : array_like of bool, shape (nx, ny, nz, n_batch)
        Brain masks of the frames of the batch, which are consecutive.
    threshold : float, default 0.98
        Minimum correlation, compared in float32.

    Returns
    -------
    numpy.ndarray of bool, shape (n_frames, n_batch)
        Whether each frame of `echo_1` is like each frame of the batch. A frame
        that is constant over the brain mask is like none.

    Raises
    ------
    ValueError
        If the shapes do not match or the batch goes past the last frame.
    """

def echo_turns(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    weights: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
) -> numpy.typing.NDArray[numpy.int64]:
    """
    Find the whole turns that bring each echo in line with the echoes before it.

    For each echo after the first, the weighted fit through the origin of the
    echoes before it (see :func:`phase_slopes`, in float32) predicts its phase in
    every voxel of `mask`. The most common number of turns between the prediction
    and the phase is the result for that echo, and the lowest of equally common
    ones. The fits for later echoes see it shifted by these.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz, n_echoes)
        Unwrapped phase, echoes in ascending echo time.
    weights : array_like of float32, shape (nx, ny, nz, n_echoes)
        Weight of each echo, for example its magnitude.
    tes : array_like of float64, shape (n_echoes,)
        Echo times.
    mask : array_like of bool, shape (nx, ny, nz)
        Voxels to compare.

    Returns
    -------
    numpy.ndarray of int64, shape (n_echoes,)
        Multiples of 2*pi to add to each echo. 0 for the first.

    Raises
    ------
    ValueError
        If the shapes do not match or `tes` is empty.
    """

def invert_displacement_field(
    displacement_field: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    iterations: typing.SupportsIndex = 50,
    verbose: bool = False,
) -> numpy.typing.NDArray[numpy.float64]:
    """
    Invert a 3D displacement field.

    The field is inverted iteratively, so that composing it with its
    inverse is approximately the identity.

    Parameters
    ----------
    displacement_field : array_like of float64, shape (nx, ny, nz, 3)
        Displacement vectors in physical coordinates (normally mm). The last axis
        holds the components along the physical axes defined by `direction`.
    origin : array_like of float64, shape (3,)
        Physical coordinates of voxel ``(0, 0, 0)``.
    direction : array_like of float64, shape (3, 3)
        Direction cosines; column ``j`` is the physical direction of voxel axis
        ``j``.
    spacing : array_like of float64, shape (3,)
        Voxel size along each voxel axis.
    iterations : int, default 50
        Maximum number of inversion iterations. Iteration stops earlier once the
        largest residual is 0.01 voxel or less.
    verbose : bool, default False
        Print the residual error at each iteration.

    Returns
    -------
    numpy.ndarray of float64, shape (nx, ny, nz, 3)
        Inverse displacement field, in the same units as `displacement_field`.
        Displacements on the outermost voxels are fixed to 0, so pad the input
        if the edges matter.

    Raises
    ------
    ValueError
        If `iterations` is negative.

    See Also
    --------
    invert_displacement_map : Invert a single-axis displacement map.
    warpkit.utilities.invert_displacement_field : NIfTI-aware wrapper.
    """

def invert_displacement_map(
    displacement_map: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    axis: typing.SupportsIndex = 1,
    iterations: typing.SupportsIndex = 50,
    verbose: bool = False,
) -> numpy.typing.NDArray[numpy.float64]:
    """
    Invert a displacement map that moves voxels along a single axis.

    The map is treated as one component of a displacement field (the other two
    components are zero) and inverted iteratively, so that composing the
    map with its inverse is approximately the identity.

    Parameters
    ----------
    displacement_map : array_like of float64, shape (nx, ny, nz)
        Displacement along `axis`, in the physical units of the image geometry
        (normally mm).
    origin : array_like of float64, shape (3,)
        Physical coordinates of voxel ``(0, 0, 0)``.
    direction : array_like of float64, shape (3, 3)
        Direction cosines; column ``j`` is the physical direction of voxel axis
        ``j``.
    spacing : array_like of float64, shape (3,)
        Voxel size along each voxel axis.
    axis : int, default 1
        Physical axis the displacements point along: 0, 1 or 2. This is an axis
        of the physical frame defined by `direction`, so for an oblique image it
        is not the same as a voxel axis.
    iterations : int, default 50
        Maximum number of inversion iterations. Iteration stops earlier once the
        largest residual is 0.01 voxel or less.
    verbose : bool, default False
        Print the residual error at each iteration.

    Returns
    -------
    numpy.ndarray of float64, shape (nx, ny, nz)
        Inverse displacement map, in the same units as `displacement_map`.
        Displacements on the outermost voxels are fixed to 0, so pad the input
        if the edges matter.

    Raises
    ------
    ValueError
        If `axis` is not 0, 1 or 2, or `iterations` is negative.

    See Also
    --------
    invert_displacement_field : Invert a full 3-component field.
    warpkit.utilities.invert_displacement_maps : NIfTI-aware wrapper.
    """

def largest_connected_component(
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
    connectivity: int = 3,
) -> numpy.typing.NDArray[numpy.bool_]:
    """
    Keep only the largest connected component of a 3D binary mask.

    Components are those ``skimage.measure.label(mask,
    connectivity=connectivity)`` finds. Among equally large components the
    one with the lowest label wins, which is the one whose first voxel in C
    order comes first.

    Parameters
    ----------
    mask : array_like of bool, shape (nx, ny, nz)
        Binary mask.
    connectivity : int, default 3
        Neighbourhood: 1 (6 neighbours), 2 (18) or 3 (26).

    Returns
    -------
    numpy.ndarray of bool, shape (nx, ny, nz)
        True only in the largest component; all False if `mask` is.

    Raises
    ------
    ValueError
        If `mask` is not 3D or `connectivity` is not 1, 2 or 3.
    """

def phase_slopes(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    weights: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    wx_float32: bool = False,
    wy_float32: bool = False,
) -> numpy.typing.NDArray[numpy.float64]:
    """
    Fit the weighted slope of phase against echo time in every voxel.

    For each voxel this fits ``phase = slope * tes`` through the origin,
    weighting each echo by ``weights``: ``slope = sum(w x * w y) / sum((w
    x)**2)`` with ``x`` the echo times, as
    :func:`warpkit.model.weighted_regression` does. A voxel whose weights are
    all 0 gets a slope of 0. The sums add the echoes in the order numpy does,
    which is pairwise for some of them from 8 echoes on. ``wx_float32`` and
    ``wy_float32`` round the products ``w * x`` and ``w * y`` to float32, for
    results identical to ``weighted_regression`` on float32 operands.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz, n_echoes)
        Unwrapped phase.
    weights : array_like of float64, shape (nx, ny, nz, n_echoes)
        Weight of each echo, for example its magnitude.
    tes : array_like of float64, shape (n_echoes,)
        Echo times.
    wx_float32 : bool, default False
        Compute ``w * x``, its sum of squares and the division by it in
        float32.
    wy_float32 : bool, default False
        Compute ``w * y`` in float32.

    Returns
    -------
    numpy.ndarray of float64, shape (nx, ny, nz)
        Slope in each voxel, in radians per unit of `tes`.

    Raises
    ------
    ValueError
        If the shapes do not match or `tes` is empty.
    """

def compose_transforms(
    output_shape: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    transforms: collections.abc.Iterable[
        tuple[numpy.typing.ArrayLike, numpy.typing.ArrayLike]
        | tuple[
            numpy.typing.ArrayLike,
            numpy.typing.ArrayLike,
            numpy.typing.ArrayLike,
            numpy.typing.ArrayLike,
        ]
    ],
) -> numpy.typing.NDArray[numpy.float64]:
    """
    Combine a chain of transforms into one displacement field.

    Each transform takes a point of its output space to the point of its input space
    it samples. They are applied to every output voxel in the order given, so the
    first is the one nearest the output. All points and displacements are in the one
    physical space.

    Parameters
    ----------
    output_shape : array_like of float64, shape (3,)
        Number of voxels along each axis of the output grid (integer values).
    output_origin : array_like of float64, shape (3,)
        Physical coordinates of the output's voxel ``(0, 0, 0)``.
    output_direction : array_like of float64, shape (3, 3)
        Output direction cosines; column ``j`` is the physical direction of voxel
        axis ``j``.
    output_spacing : array_like of float64, shape (3,)
        Output voxel size.
    transforms : sequence of tuple
        Each is either an affine ``(matrix, offset)``, of shapes (3, 3) and (3,), or
        a displacement field ``(field, origin, direction, spacing)``, with ``field``
        of shape (tx, ty, tz, 3). A field is linearly interpolated between its
        voxels; points outside it take the value at its nearest edge.

    Returns
    -------
    numpy.ndarray of float64, shape (nx, ny, nz, 3)
        Displacement from each output voxel to the point the whole chain samples,
        ready to be the ``transform`` of :func:`resample`.

    Raises
    ------
    ValueError
        If a transform is not one of the two kinds of tuple, or an array has the
        wrong shape.
    MemoryError
        If the output does not fit in memory.

    See Also
    --------
    warpkit.utilities.compose_transforms : NIfTI-aware wrapper.
    """

def resample(
    input_image: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    input_origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    input_direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    input_spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_shape: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    output_spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    transform: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    transform_origin: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    transform_direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    transform_spacing: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    interpolation: str = "lanczos",
) -> numpy.typing.NDArray[numpy.float64]:
    """
    Resample an image through a displacement field.

    Each output voxel at physical point ``p`` takes the value of the input image at
    ``p + T(p)``, where ``T`` is the displacement field. Points more than half a
    voxel outside the input image are set to 0.

    Parameters
    ----------
    input_image : array_like of float64, shape (nx, ny, nz)
        Image to resample.
    input_origin : array_like of float64, shape (3,)
        Physical coordinates of the input's voxel ``(0, 0, 0)``.
    input_direction : array_like of float64, shape (3, 3)
        Input direction cosines; column ``j`` is the physical direction of voxel
        axis ``j``.
    input_spacing : array_like of float64, shape (3,)
        Input voxel size.
    output_shape : array_like of float64, shape (3,)
        Number of voxels along each axis of the output grid (integer values).
    output_origin : array_like of float64, shape (3,)
        Physical coordinates of the output's voxel ``(0, 0, 0)``.
    output_direction : array_like of float64, shape (3, 3)
        Output direction cosines.
    output_spacing : array_like of float64, shape (3,)
        Output voxel size.
    transform : array_like of float64, shape (tx, ty, tz, 3)
        Displacement field ``T``: vectors in physical coordinates (normally mm),
        defined on its own grid. If that grid differs from the output grid,
        the field is linearly interpolated at the output points; points outside
        the field take the value at its nearest edge.
    transform_origin : array_like of float64, shape (3,)
        Physical coordinates of the field's voxel ``(0, 0, 0)``.
    transform_direction : array_like of float64, shape (3, 3)
        Field direction cosines.
    transform_spacing : array_like of float64, shape (3,)
        Field voxel size.
    interpolation : str, default "lanczos"
        How the image is interpolated: ``"nearest"``, ``"linear"``, ``"cubic"``
        (interpolating B-spline) or ``"lanczos"`` (windowed sinc, radius 5). The
        displacement field is always interpolated linearly.

    Returns
    -------
    numpy.ndarray of float64, shape `output_shape`
        Resampled image on the output grid.

    Raises
    ------
    ValueError
        If `interpolation` is not one of the names above, or an array has the
        wrong shape.
    MemoryError
        If the output does not fit in memory.

    See Also
    --------
    warpkit.utilities.resample_image : NIfTI-aware wrapper.
    """

def romeo_correct_global(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_] | None = None,
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Remove the global 2π offset from unwrapped phase.

    The median multiple of 2π over the (masked) volume is subtracted from every
    voxel, so the result is centered near 0. :func:`romeo_unwrap3d` does this with
    `correct_global`, over the voxels that it unwrapped.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz)
        Unwrapped phase in radians.
    mask : array_like of bool, shape (nx, ny, nz), optional
        Voxels the median is taken over. Pass an empty array to use every voxel.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz)
        Phase in radians, shifted by a whole number of turns.

    Raises
    ------
    ValueError
        If `phase` is not 3D, or if a non-empty `mask` does not match `phase`.

    See Also
    --------
    romeo_unwrap3d : Unwraps a volume, then shifts it like this.
    """

def romeo_unwrap3d(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    weights: str,
    mag: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None,
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_] | None,
    correct_global: bool = True,
    maxseeds: typing.SupportsIndex = 1,
    merge_regions: bool = False,
    correct_regions: bool = False,
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Unwrap a single 3D phase image with ROMEO.

    ROMEO grows the unwrapped region outward from a seed voxel, always crossing
    the most reliable remaining edge first (see :func:`calculate_weights`).

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz)
        Wrapped phase in radians.
    weights : str
        Edge-weight preset. Only ``"romeo"`` is supported.
    mag : array_like of float32, shape (nx, ny, nz)
        Magnitude image, used to weight edges. Pass ``None`` or an empty array
        to unwrap from phase alone.
    mask : array_like of bool, shape (nx, ny, nz)
        Voxels to unwrap. Voxels outside the mask are not unwrapped. Pass an empty
        array to unwrap every voxel.
    correct_global : bool, default True
        Remove the global 2π offset after unwrapping, by subtracting the median
        multiple of 2π over the voxels that were unwrapped, so the result is
        centered near 0. Voxels that no edge leads to, such as those in a
        background with a magnitude of 0, do not count.
        Pieces of the volume that no path of voxels connects, as in a mask with
        gaps, are shifted each on its own.
    maxseeds : int, default 1
        Maximum number of seed voxels (capped at 255). Extra seeds are placed
        when the region growth reaches low-quality edges, which helps with
        regions that are poorly connected to the rest of the volume. The regions
        grown from different seeds can end up whole turns apart.
    merge_regions : bool, default False
        Not supported; must be False.
    correct_regions : bool, default False
        Not supported; must be False.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz)
        Unwrapped phase in radians.

    Raises
    ------
    ValueError
        If `weights` is not ``"romeo"``, if `merge_regions` or `correct_regions`
        is True, if `phase` is not 3D, or if a non-empty `mag` or `mask` does not
        match `phase`.
    RuntimeError
        If there is nothing to unwrap: no two neighbouring voxels in the mask have
        signal.

    See Also
    --------
    romeo_unwrap4d : Multi-echo unwrapping.

    Notes
    -----
    The GIL is released while unwrapping, so several volumes can be unwrapped
    concurrently from a thread pool.

    References
    ----------
    .. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
       spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
       doi:10.1002/mrm.28563
    """

def romeo_unwrap4d(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    weights: str,
    mag: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None,
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_] | None,
    correct_global: bool = True,
    maxseeds: typing.SupportsIndex = 1,
    merge_regions: bool = False,
    correct_regions: bool = False,
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Unwrap multi-echo phase with ROMEO.

    The first echo is unwrapped spatially, using the second echo to improve the
    edge weights. Each later echo is then unwrapped voxel by voxel against the
    previous echo's unwrapped phase, scaled by the ratio of their echo times.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz, ne)
        Wrapped phase in radians for ``ne >= 2`` echoes.
    tes : array_like of float32, shape (ne,)
        Echo times, in any consistent unit (only ratios are used).
    weights : str
        Edge-weight preset. Only ``"romeo"`` is supported.
    mag : array_like of float32, shape (nx, ny, nz, ne)
        Magnitude images. Only the first echo's magnitude is used. Pass an empty
        array to unwrap from phase alone.
    mask : array_like of bool, shape (nx, ny, nz)
        Voxels to unwrap spatially in the first echo. Pass an empty array to
        unwrap every voxel. The echo-to-echo step is applied to every voxel.
    correct_global : bool, default True
        Remove the global 2π offset from the first echo after unwrapping (see
        :func:`romeo_unwrap3d`).
    maxseeds : int, default 1
        Maximum number of seed voxels for the first echo (see
        :func:`romeo_unwrap3d`).
    merge_regions : bool, default False
        Not supported; must be False.
    correct_regions : bool, default False
        Not supported; must be False.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz, ne)
        Unwrapped phase in radians.

    Raises
    ------
    ValueError
        If `weights` is not ``"romeo"``, if `merge_regions` or `correct_regions`
        is True, if `phase` is not 4D or has fewer than 2 echoes, if `tes` does
        not have one entry per echo, or if a non-empty `mag` or `mask` has the
        wrong shape.
    RuntimeError
        If there is nothing to unwrap: no two neighbouring voxels in the mask have
        signal.

    See Also
    --------
    romeo_unwrap3d : Single-volume unwrapping.
    romeo_voxelquality : Quality map, often used to build `mask`.

    Notes
    -----
    The GIL is released while unwrapping, so several volumes can be unwrapped
    concurrently from a thread pool.

    References
    ----------
    .. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
       spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
       doi:10.1002/mrm.28563
    """

def romeo_unwrap_echoes(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    start_echo: typing.SupportsIndex = 1,
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Unwrap the later echoes of multi-echo phase voxel by voxel.

    This is the second step of :func:`romeo_unwrap4d` on its own: each echo
    ``e >= start_echo`` is unwrapped against echo ``e - 1``'s unwrapped phase,
    scaled by ``tes[e] / tes[e - 1]``. Echoes before `start_echo` are taken as
    already unwrapped and returned unchanged.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz, ne)
        Phase in radians: unwrapped for echoes before `start_echo`, wrapped
        from it on.
    tes : array_like of float32, shape (ne,)
        Echo times, in any consistent unit (only ratios are used).
    start_echo : int, default 1
        First echo to unwrap; at least 1. A value of ``ne`` or more returns
        `phase` unchanged.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz, ne)
        Unwrapped phase in radians.

    Raises
    ------
    ValueError
        If `phase` is not 4D, if `tes` does not have one entry per echo, or if
        `start_echo` is less than 1.

    See Also
    --------
    romeo_unwrap4d : Unwraps the first echo spatially, then runs this step.
    """

def romeo_voxelquality(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    mag: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None,
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Compute a per-voxel ROMEO quality map from multi-echo phase.

    The quality of a voxel is the mean of the ROMEO weights of its six edges
    (see :func:`calculate_weights`), computed from the first echo with the second
    echo used for the phase-gradient-coherence term. High values mark voxels
    whose phase is smooth and consistent across echoes; low values typically mark
    noise, signal dropout, or areas outside the head. It is often thresholded to
    build a brain mask for unwrapping.

    Parameters
    ----------
    phase : array_like of float32, shape (nx, ny, nz, ne)
        Wrapped phase in radians for ``ne >= 2`` echoes.
    tes : array_like of float32, shape (ne,)
        Echo times, in any consistent unit (only ratios are used).
    mag : array_like of float32, shape (nx, ny, nz, ne)
        Magnitude images. Pass an empty array to compute the map from phase only.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz)
        Quality map with values in [0, 1]; higher is better.

    Raises
    ------
    ValueError
        If `phase` is not 4D or has fewer than 2 echoes, if `tes` does not have
        one entry per echo, or if a non-empty `mag` does not match `phase`.

    See Also
    --------
    calculate_weights, romeo_unwrap4d
    """

def set_thread_limit(limit: int) -> int:
    """
    Limit the threads that kernels called from the current thread may use.

    Use :func:`warpkit.concurrency.cpu_limit` instead, which also restores the
    previous limit.

    Parameters
    ----------
    limit : int
        Most threads one call may use, the calling thread included. 0 removes
        the limit.

    Returns
    -------
    int
        The limit this replaces; 0 if there was none.
    """

def average_frame_groups(
    echo_1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    masks: typing.Annotated[numpy.typing.ArrayLike, numpy.int8],
    members: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Average groups of frames, voxel by voxel.

    A voxel of a frame counts where its mask is above 0. An average does not depend
    on the other groups. Groups that are done together share each read of `echo_1`,
    which takes most of the time.

    Parameters
    ----------
    echo_1 : array_like of float32, shape (nx, ny, nz, n_frames)
        Frames to average. Pass a Fortran-ordered array to avoid a copy.
    masks : array_like of int8, shape (nx, ny, nz, n_frames)
        Mask of each frame. Pass a Fortran-ordered array to avoid a copy.
    members : array_like of bool, shape (n_frames, n_groups)
        Whether each frame is in each group, as from :func:`correlated_frames`.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz, n_groups)
        The average over each group; NaN where none of its frames counts.

    Raises
    ------
    ValueError
        If `echo_1` is not 4D or has no frames, or the shapes do not match.
    """

def temporal_consistency(
    frame: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    average: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
    mask: typing.Annotated[numpy.typing.ArrayLike, numpy.bool_],
    weights: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    tes: typing.Annotated[numpy.typing.ArrayLike, numpy.float64],
    wx_float32: bool = False,
    wy_float32: bool = False,
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Make one frame's unwrapped phase temporally consistent.

    Each voxel of `mask` in the first echo of `frame` is shifted by the multiple
    of 2*pi that brings it closest to the average over the frames like it. Each
    later echo is then shifted, voxel by voxel, to the multiple of 2*pi closest
    to the weighted fit through the origin of the echoes before it (see
    :func:`phase_slopes`, whose precision flags `wx_float32` and `wy_float32`
    are). Shifts round half to even.

    Parameters
    ----------
    frame : array_like of float32, shape (nx, ny, nz, n_echoes)
        Unwrapped phase of the frame to correct, echoes in ascending echo
        time.
    average : array_like of float32, shape (nx, ny, nz)
        Average of the first echo over the frames like this one, from
        :func:`average_frame_groups`. Where it is NaN the first echo is not
        shifted.
    mask : array_like of bool, shape (nx, ny, nz)
        Voxels to correct.
    weights : array_like of float64, shape (nx, ny, nz, n_echoes)
        Regression weight of each echo, for example its magnitude.
    tes : array_like of float64, shape (n_echoes,)
        Echo times, ascending.
    wx_float32 : bool, default False
        As in :func:`phase_slopes`.
    wy_float32 : bool, default False
        As in :func:`phase_slopes`.

    Returns
    -------
    numpy.ndarray of float32, shape (nx, ny, nz, n_echoes)
        The corrected frame.

    Raises
    ------
    ValueError
        If the shapes do not match or `tes` is empty.
    """

def thread_count(default: int | None = None) -> int:
    """
    Return the number of threads that kernels called from the current thread use.

    Parameters
    ----------
    default : int or None, optional
        Number to use if there is no limit. None stands for the number of CPUs
        available to the process.

    Returns
    -------
    int
        Number of threads, at least 1. A limit above the number of CPUs is returned
        as it is, though the kernels use no more threads than there are CPUs.
    """

def wrap_phase(
    phase: typing.Annotated[numpy.typing.ArrayLike, numpy.float32],
) -> numpy.typing.NDArray[numpy.float32]:
    """
    Wrap phase into [-pi, pi] with plain arithmetic.

    Gives ``x - 2*pi*round(x / (2*pi))`` (rounding half to even) for every
    value, computed in float64 and rounded once to float32. It matches
    ``np.angle(np.exp(1j * x))`` up to the last bits, but gives the same result
    on every platform: numpy hands complex ``exp`` and ``arctan2`` to the
    platform's maths library. Phase already in [-pi, pi] comes back unchanged; a
    non-finite value gives NaN.

    Parameters
    ----------
    phase : array_like of float32
        Phase in radians, any shape.

    Returns
    -------
    numpy.ndarray of float32
        Wrapped phase, same shape as `phase`, Fortran-ordered.
    """

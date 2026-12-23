"""Provide utilities for field maps, displacement maps and warps.

This module holds the helpers shared by the MEDIC pipeline and the ``wk-*``
command-line tools: conversion between field maps (Hz) and displacement maps
(mm), conversion between displacement maps, displacement fields and the
ITK/FSL/ANTs/AFNI warp conventions, warp inversion and resampling, Jacobian
determinants, brain masking, phase rescaling, filtering and logging setup.
"""

import itertools
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy import signal
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    generate_binary_structure,
)
from scipy.ndimage import label as nd_label
from skimage.filters import threshold_otsu  # type: ignore
from skimage.measure import label
from transforms3d.affines import decompose44

from . import _core
from . import compose_transforms as compose_transforms_cpp
from . import (
    compute_hausdorff_distance as compute_hausdorff_distance_cpp,
)
from . import (
    compute_jacobian_determinant as compute_jacobian_determinant_cpp,
)
from . import invert_displacement_field as invert_displacement_field_cpp
from . import invert_displacement_map as invert_displacement_map_cpp
from . import resample as resample_cpp
from .concurrency import run_executor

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
# negates the value, on every axis. (Until 1.6.1 this sign was applied only
# when the PE axis lay along world x or y, which reversed the correction for
# PE along S/I.)
_MAP_FIELD_SIGN = -1.0


def _validate_acquisition(
    phase_encoding_direction: str, total_readout_time: float
) -> None:
    """Raise ValueError for an unknown PE direction or non-positive readout time.

    Parameters
    ----------
    phase_encoding_direction : str
        Phase-encoding direction; must be one of ``PE_DIRECTIONS``.
    total_readout_time : float
        Total readout time in seconds; must be finite and positive.

    Raises
    ------
    ValueError
        If either value is invalid.
    """
    if phase_encoding_direction not in PE_DIRECTIONS:
        raise ValueError(
            f"phase encoding direction must be one of {', '.join(PE_DIRECTIONS)}; "
            f"got {phase_encoding_direction!r}"
        )
    if not (np.isfinite(total_readout_time) and total_readout_time > 0):
        raise ValueError(
            "total readout time must be a positive number of seconds; "
            f"got {total_readout_time!r}"
        )


# image interpolation modes of resample_image, also the CLI ``choices=`` list
INTERPOLATIONS = ("nearest", "linear", "cubic", "lanczos")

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


def setup_logging(log_file: str | None = None) -> None:
    """Configure the root logger to write INFO-level messages.

    Messages are formatted as ``[time] LEVEL: message`` and always written to
    standard output. The configuration is applied with
    :func:`logging.basicConfig`, so it has no effect if the root logger
    already has handlers.

    Parameters
    ----------
    log_file : str or None, optional
        Path to a log file that also receives the messages. Parent directories
        are created as needed and an existing file is overwritten. If None, log
        only to standard output.
    """
    # create handlers list
    handlers = list()

    # create file write handler if log file specified
    if log_file:
        # get log file path
        log_file_path = Path(log_file).resolve()

        # create path to log if needed
        log_file_path.parent.mkdir(parents=True, exist_ok=True)

        # append to handlers
        handlers.append(
            logging.FileHandler(str(log_file_path), mode="w")
        )  # will overwrite logs if they exist at path

    # add stdout streaming to handlers
    handlers.append(logging.StreamHandler(sys.stdout))

    # setup log output config
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=handlers,
    )


def normalize(data: npt.NDArray) -> npt.NDArray:
    """Min-max normalize an array to the range [0, 1].

    Parameters
    ----------
    data : numpy.ndarray
        Array to normalize. It should not be constant, because the range
        ``max - min`` is used as the divisor.

    Returns
    -------
    numpy.ndarray
        Array of the same shape with its minimum mapped to 0 and its maximum
        mapped to 1.
    """
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def corr2_coeff(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """Compute Pearson correlation coefficients between the columns of two arrays.

    Parameters
    ----------
    a : numpy.ndarray
        First 2D array, shape ``(n, p)``. Each column is one variable with
        ``n`` observations.
    b : numpy.ndarray
        Second 2D array, shape ``(n, q)``, with the same number of rows as
        ``a``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(p, q)`` whose element ``[i, j]`` is the correlation
        between column ``i`` of ``a`` and column ``j`` of ``b``.
    """
    # Transpose A and B
    a = a.T
    b = b.T

    # Rowwise mean of input arrays & subtract from input arrays themeselves
    a_ma = a - a.mean(axis=1, keepdims=True)
    b_mb = b - b.mean(axis=1, keepdims=True)

    # Sum of squares across rows
    ss_a = (a_ma**2).sum(axis=1, keepdims=True)
    ss_b = (b_mb**2).sum(axis=1, keepdims=True).T

    # Finally get corr coeff
    return np.dot(a_ma, b_mb.T) / np.sqrt(np.dot(ss_a, ss_b))


def rescale_phase(
    data: npt.NDArray[Any], min: float = -4096, max: float = 4096
) -> npt.NDArray[Any]:
    """Linearly rescale phase data to radians in the range [-pi, pi].

    Parameters
    ----------
    data : numpy.ndarray
        Phase data in scanner units (for example, integer values from a
        DICOM-converted phase image).
    min : float, default -4096
        Input value that is mapped to -pi.
    max : float, default 4096
        Input value that is mapped to pi.

    Returns
    -------
    numpy.ndarray
        Phase data in radians, float64, same shape as ``data``. Values
        outside ``[min, max]`` map outside ``[-pi, pi]``.

    Raises
    ------
    ValueError
        If ``min`` equals ``max``.
    """
    # compute in float64: integer phase (e.g. int16 with a wide value range)
    # would otherwise overflow in the subtractions
    data = np.asarray(data, dtype=np.float64)
    span = float(max) - float(min)
    if span == 0:
        raise ValueError(
            f"cannot rescale phase: min and max are both {min}, so the phase "
            "range is empty (is the first frame constant?)"
        )
    return (data - float(min)) / span * 2 * np.pi - np.pi


def _structure_connectivity(
    mask_data: npt.NDArray, structure: npt.ArrayLike
) -> int | None:
    """Return ``c`` if ``structure`` is ``generate_binary_structure(3, c)``.

    Returns None unless ``mask_data`` is 3D, so callers can hand exactly the
    cases the compiled morphology kernels cover to :mod:`warpkit._core` and
    everything else to scipy.
    """
    if np.ndim(mask_data) != 3:
        return None
    structure = np.asarray(structure)
    for connectivity in (1, 2, 3):
        if np.array_equal(structure, generate_binary_structure(3, connectivity)):
            return connectivity
    return None


def _binary_erosion(
    mask_data: npt.NDArray,
    structure: npt.NDArray[np.bool_],
    iterations: int = 1,
    border_value: int = 0,
) -> npt.NDArray[np.bool_]:
    """:func:`scipy.ndimage.binary_erosion`, compiled for 3D masks.

    A 3D mask with a ``generate_binary_structure(3, c)`` structure and at
    least one iteration goes to :func:`warpkit._core.binary_erosion`, which
    gives the same result and releases the GIL; anything else goes to scipy.
    """
    connectivity = _structure_connectivity(mask_data, structure)
    if connectivity is None or iterations < 1:
        return cast(
            npt.NDArray[np.bool_],
            binary_erosion(
                mask_data,
                structure=structure,
                iterations=iterations,
                border_value=border_value,
            ),
        )
    return _core.binary_erosion(
        mask_data,
        connectivity=connectivity,
        iterations=iterations,
        border_value=bool(border_value),
    )


def _binary_dilation(
    mask_data: npt.NDArray,
    structure: npt.NDArray[np.bool_],
    iterations: int = 1,
) -> npt.NDArray[np.bool_]:
    """:func:`scipy.ndimage.binary_dilation`, compiled for 3D masks.

    A 3D mask with a ``generate_binary_structure(3, c)`` structure and at
    least one iteration goes to :func:`warpkit._core.binary_dilation`, which
    gives the same result and releases the GIL; anything else goes to scipy.
    """
    connectivity = _structure_connectivity(mask_data, structure)
    if connectivity is None or iterations < 1:
        return cast(
            npt.NDArray[np.bool_],
            binary_dilation(mask_data, structure=structure, iterations=iterations),
        )
    return _core.binary_dilation(
        mask_data, connectivity=connectivity, iterations=iterations
    )


def fill_holes(
    mask_data: npt.NDArray, structure: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """Fill the holes in a binary mask.

    Gives the same result as :func:`scipy.ndimage.binary_fill_holes`: a
    background voxel is a hole when the background component it belongs to
    (connected through ``structure``) does not reach outside the array.
    scipy finds those components by dilating from the edge until nothing
    changes. A 3D mask with a ``generate_binary_structure(3, c)`` structure
    goes to the compiled :func:`warpkit._core.binary_fill_holes`; for any
    other symmetric 3-wide ``structure`` this labels the background once
    instead, which is much faster than scipy. Any other structure is passed
    to scipy.

    Parameters
    ----------
    mask_data : numpy.ndarray
        Mask; nonzero values are foreground.
    structure : numpy.ndarray of bool
        Connectivity structure with the same number of dimensions as
        ``mask_data``, for example from
        :func:`scipy.ndimage.generate_binary_structure`.

    Returns
    -------
    numpy.ndarray of bool
        ``mask_data`` with its holes filled.
    """
    structure = np.asarray(structure, dtype=np.bool_)
    mask_data = np.asarray(mask_data)
    connectivity = _structure_connectivity(mask_data, structure)
    if connectivity is not None:
        return _core.binary_fill_holes(mask_data, connectivity=connectivity)
    if structure.shape != (3,) * mask_data.ndim or not np.array_equal(
        structure, np.flip(structure)
    ):
        return cast(npt.NDArray[np.bool_], binary_fill_holes(mask_data, structure))

    background = np.logical_not(mask_data)
    labels = cast(
        npt.NDArray[np.int32], cast(tuple, nd_label(background, structure))[0]
    )
    # A background component reaches outside the array when it has a voxel
    # on a face that the structure connects across: only voxels on a face have
    # neighbours outside, and only if the structure has an offset across that
    # face (a True entry in its outer plane along that axis; by symmetry both
    # outer planes agree).
    reaches_edge = np.zeros(labels.max() + 1, dtype=np.bool_)
    for axis in range(labels.ndim):
        if not np.take(structure, 0, axis=axis).any():
            continue
        for end in (0, -1):
            reaches_edge[np.take(labels, end, axis=axis)] = True
    # label 0 is the foreground itself, which stays set
    reaches_edge[0] = False
    return cast(npt.NDArray[np.bool_], np.logical_not(reaches_edge[labels]))


def get_largest_connected_component(
    mask_data: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """Keep only the largest connected component of a binary mask.

    Parameters
    ----------
    mask_data : numpy.ndarray of bool
        Binary mask.

    Returns
    -------
    numpy.ndarray of bool
        Mask of the same shape that is True only in the largest connected
        component (by voxel count) of ``mask_data``. All False if
        ``mask_data`` has no nonzero voxels.
    """
    if np.ndim(mask_data) == 3 and np.asarray(mask_data).dtype == np.bool_:
        # same components and tie-break as below, compiled. Only for bool:
        # label() keeps touching voxels with different nonzero values apart,
        # so another dtype (e.g. a label map) goes the way below
        return _core.largest_connected_component(mask_data, connectivity=3)
    # get the largest connected component
    labelled_mask = cast(npt.NDArray[np.intp], label(mask_data))
    # voxel count of each component (label 0 is the background); argmax takes
    # the lowest label among equally large components
    areas = np.bincount(labelled_mask.ravel())
    if areas.size <= 1:
        return np.zeros(np.shape(mask_data), dtype=np.bool_)
    mask_data = labelled_mask == int(np.argmax(areas[1:])) + 1

    # return the mask
    return mask_data


def create_brain_mask(
    mag_shortest: npt.NDArray[np.float32], extra_dilation: int = 0
) -> npt.NDArray[np.bool_]:
    """Create a quick brain mask for a single frame.

    The magnitude image is thresholded with Otsu's method, holes are filled,
    the mask is eroded twice, reduced to its largest connected component and
    dilated twice. ``extra_dilation`` is then applied. If the resulting mask is
    empty, a mask of all True is returned instead.

    Parameters
    ----------
    mag_shortest : numpy.ndarray of float32
        3D magnitude image from the shortest echo time.
    extra_dilation : int, default 0
        Number of additional dilation iterations to apply at the end. A
        negative value applies that many erosion iterations instead.

    Returns
    -------
    numpy.ndarray of bool
        Brain mask with the same shape as ``mag_shortest``.
    """
    return _finish_brain_mask(_brain_mask_base(mag_shortest), extra_dilation)


def _brain_mask_base(mag_shortest: npt.NDArray) -> npt.NDArray[np.bool_]:
    """Compute the brain mask before any extra dilation or erosion.

    This is the shared first part of :func:`create_brain_mask`. Callers that
    need several masks from the same magnitude image (with different
    ``extra_dilation``) compute it once and finish each mask with
    :func:`_finish_brain_mask`.

    Parameters
    ----------
    mag_shortest : numpy.ndarray
        3D magnitude image from the shortest echo time.

    Returns
    -------
    numpy.ndarray of bool
        Otsu-thresholded, hole-filled, eroded, largest-component, dilated mask.
    """
    # create structuring element
    strel = generate_binary_structure(3, 2)

    # get the otsu threshold
    threshold = threshold_otsu(mag_shortest)
    mask_data = mag_shortest > threshold
    mask_data = fill_holes(mask_data, strel)

    # erode mask
    mask_data = _binary_erosion(mask_data, strel, iterations=2, border_value=1)

    # get largest connected component
    mask_data = get_largest_connected_component(mask_data)

    # dilate the mask
    return _binary_dilation(mask_data, strel, iterations=2)


def _finish_brain_mask(
    base: npt.NDArray[np.bool_], extra_dilation: int = 0
) -> npt.NDArray[np.bool_]:
    """Apply the extra dilation/erosion and empty-mask fallback to a base mask.

    Parameters
    ----------
    base : numpy.ndarray of bool
        Output of :func:`_brain_mask_base`. Not modified.
    extra_dilation : int, default 0
        As in :func:`create_brain_mask`.

    Returns
    -------
    numpy.ndarray of bool
        The brain mask :func:`create_brain_mask` returns for the same input.
    """
    strel = generate_binary_structure(3, 2)
    mask_data = base

    # extra dilation to get areas on the edge of the brain
    if extra_dilation > 0:
        mask_data = _binary_dilation(mask_data, strel, iterations=extra_dilation)
    # if negative, erode instead
    if extra_dilation < 0:
        mask_data = _binary_erosion(mask_data, strel, iterations=abs(extra_dilation))

    # since we can't have a completely empty mask, set all zeros to ones
    # if the mask is all empty
    if not np.any(mask_data):
        mask_data = np.ones(mask_data.shape)

    # return the mask
    return mask_data.astype(np.bool_)


def _signed_pe_voxel_size(img: nib.Nifti1Image, phase_encoding_direction: str) -> float:
    """Return the voxel size along the phase-encoding axis, signed by polarity.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose header zooms give the voxel size.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of the keys of
        ``AXIS_MAP`` (``"i"``, ``"j"``, ``"k"``, ``"x"``, ``"y"``, ``"z"``,
        optionally with a trailing ``"-"``).

    Returns
    -------
    float
        Voxel size in mm along the phase-encoding voxel axis, negated when
        ``phase_encoding_direction`` ends with ``"-"``. The value depends only
        on the voxel grid, not on the image orientation.
    """
    # This is a pure data-space quantity: the displacement magnitude is
    # fieldmap * total_readout_time * |voxel| along the PE voxel axis, as a
    # content shift. The sign change to ITK's sampling-offset convention
    # (_MAP_FIELD_SIGN) is applied where maps become fields instead
    # (invert_displacement_maps / displacement_map_to_field /
    # displacement_field_to_map), after reorienting to RAS.
    axis_code = AXIS_MAP[phase_encoding_direction]
    voxel_size = img.header.get_zooms()[axis_code]  # type: ignore
    if "-" in phase_encoding_direction:
        voxel_size *= -1
    return voxel_size


def field_maps_to_displacement_maps(
    field_maps: nib.Nifti1Image,
    total_readout_time: float,
    phase_encoding_direction: str,
) -> nib.Nifti1Image:
    """Convert field maps (Hz) to displacement maps (mm).

    Each value is computed as ``field_map * total_readout_time * voxel_size``,
    where ``voxel_size`` is the voxel size along the phase-encoding voxel axis,
    negated if ``phase_encoding_direction`` ends with ``"-"``.

    Parameters
    ----------
    field_maps : nibabel.Nifti1Image
        Field maps in Hz, 3D or 4D (one frame per volume).
    total_readout_time : float
        Total readout time in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of ``PE_DIRECTIONS``
        (for example ``"j"`` or ``"j-"``).

    Returns
    -------
    nibabel.Nifti1Image
        Displacement maps in mm along the phase-encoding voxel axis, with the
        same shape, affine and header as ``field_maps``.
    """
    voxel_size = _signed_pe_voxel_size(field_maps, phase_encoding_direction)

    # convert field maps to displacement maps
    data = field_maps.get_fdata()

    new_data = data * total_readout_time * voxel_size

    return nib.Nifti1Image(new_data, field_maps.affine, field_maps.header)


def displacement_maps_to_field_maps(
    displacement_maps: nib.Nifti1Image,
    total_readout_time: float,
    phase_encoding_direction: str,
    flip_sign: bool = False,
) -> nib.Nifti1Image:
    """Convert displacement maps (mm) to field maps (Hz).

    This is the inverse of :func:`field_maps_to_displacement_maps`: each value
    is computed as ``displacement / (total_readout_time * voxel_size)``.

    Parameters
    ----------
    displacement_maps : nibabel.Nifti1Image
        Displacement maps in mm along the phase-encoding voxel axis, 3D or 4D.
    total_readout_time : float
        Total readout time in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of ``PE_DIRECTIONS``
        (for example ``"j"`` or ``"j-"``).
    flip_sign : bool, default False
        If True, negate the resulting field maps.

    Returns
    -------
    nibabel.Nifti1Image
        Field maps in Hz, with the same shape, affine and header as
        ``displacement_maps``.
    """
    voxel_size = _signed_pe_voxel_size(displacement_maps, phase_encoding_direction)

    # convert displacement maps to field maps
    data = displacement_maps.get_fdata()
    new_data = data / (total_readout_time * voxel_size)
    if flip_sign:
        new_data *= -1

    return nib.Nifti1Image(new_data, displacement_maps.affine, displacement_maps.header)


def _same_sign(undistorted: Any, native: Any) -> bool:
    """Return whether undistorted and native field maps have the same sign.

    Uses the correlation of the first frames. If that is undefined (a frame
    is constant or has fewer than two finite voxels), the correlation over
    all frames is used, and if that is undefined too, the sign of the sum of
    their voxelwise product. Non-finite voxels are ignored.

    Statistics are accumulated one frame at a time in float64 (with the
    pairwise update of Chan et al.), so no full-series copy is made.

    Parameters
    ----------
    undistorted, native : numpy.ndarray or nibabel.arrayproxy.ArrayProxy
        4D field maps ``(X, Y, Z, frames)`` of the same shape; anything that
        supports ``[..., t]`` indexing and ``.shape``, such as an image's
        ``dataobj``.

    Returns
    -------
    bool
        False if the maps are anti-correlated, True otherwise.
    """

    def frame_stats(t: int) -> tuple[float, float, float, float, float, float]:
        # count, means, centered sums of squares and cross-products of frame t
        x = np.asarray(undistorted[..., t], dtype=np.float64)
        y = np.asarray(native[..., t], dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        if x.size == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        mx, my = x.mean(), y.mean()
        dx, dy = x - mx, y - my
        return (
            float(x.size),
            mx,
            my,
            float(dx @ dx),
            float(dy @ dy),
            float(dx @ dy),
        )

    def merge(s1, s2):
        n1, mx1, my1, sxx1, syy1, sxy1 = s1
        n2, mx2, my2, sxx2, syy2, sxy2 = s2
        n = n1 + n2
        if n2 == 0:
            return s1
        if n1 == 0:
            return s2
        dx, dy, w = mx2 - mx1, my2 - my1, n1 * n2 / n
        return (
            n,
            mx1 + dx * n2 / n,
            my1 + dy * n2 / n,
            sxx1 + sxx2 + dx * dx * w,
            syy1 + syy2 + dy * dy * w,
            sxy1 + sxy2 + dx * dy * w,
        )

    def correlation_sign(s) -> bool | None:
        n, _, _, sxx, syy, sxy = s
        if n < 2 or sxx <= 0 or syy <= 0:
            return None  # correlation undefined
        return sxy >= 0

    stats = frame_stats(0)
    sign = correlation_sign(stats)
    if sign is not None:
        return sign
    for t in range(1, undistorted.shape[-1]):
        stats = merge(stats, frame_stats(t))
    sign = correlation_sign(stats)
    if sign is not None:
        return sign
    # constant maps: sign of sum(x * y) = sxy + n * mean_x * mean_y
    n, mx, my, _, _, sxy = stats
    return sxy + n * mx * my >= 0


def reconstruct_displacement_and_field_maps(
    field_maps_native: nib.Nifti1Image,
    total_readout_time: float,
    phase_encoding_direction: str,
    n_cpus: int = 1,
) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """Compute distortion-correction displacement maps and undistorted field maps.

    The native-space field maps are converted to displacement maps, which are
    inverted frame by frame in the voxel grid to give the correction maps.
    The correction maps are then converted back to field maps in undistorted
    space. The sign of these field maps is set so that their first frame
    correlates positively with the first frame of ``field_maps_native``.
    When that correlation is undefined (for example a constant or empty first
    frame), all frames are compared instead, and for constant maps the sign
    of their product is used.

    Parameters
    ----------
    field_maps_native : nibabel.Nifti1Image
        4D field maps in Hz, shape ``(X, Y, Z, frames)``, in native
        (distorted) space.
    total_readout_time : float
        Total readout time in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of ``PE_DIRECTIONS``
        (for example ``"j"`` or ``"j-"``).
    n_cpus : int, default 1
        Number of frames to invert at once (see
        :func:`invert_displacement_maps`). The result does not depend on it.

    Returns
    -------
    displacement_maps : nibabel.Nifti1Image
        Distortion-correction displacement maps in mm along the
        phase-encoding voxel axis, same shape as ``field_maps_native``.
    field_maps : nibabel.Nifti1Image
        Field maps in Hz in undistorted space, same shape as
        ``field_maps_native``.

    Raises
    ------
    ValueError
        If ``field_maps_native`` is not 4D, ``phase_encoding_direction`` is
        not one of ``PE_DIRECTIONS``, or ``total_readout_time`` is not
        positive.

    See Also
    --------
    warpkit.distortion.medic : Full MEDIC pipeline that returns these maps.
    """
    # Shared reconstruction tail of warpkit.distortion.medic and
    # warpkit.scripts.compute_fieldmap.compute_fieldmap.
    # Require a 4D (x, y, z, frame) series: invert_displacement_maps() iterates
    # over the trailing axis as frames, so a 3D input would be silently treated
    # as a stack of 2D slices and fed to the Rust inverter as such.
    if field_maps_native.ndim != 4:
        raise ValueError(
            "field_maps_native must be 4D (x, y, z, frames); got "
            f"{field_maps_native.ndim}D with shape {field_maps_native.shape}."
        )

    _validate_acquisition(phase_encoding_direction, total_readout_time)

    # convert to displacement maps (these are in distorted space)
    inv_displacement_maps = field_maps_to_displacement_maps(
        field_maps_native, total_readout_time, phase_encoding_direction
    )

    # invert displacement maps (these are in undistorted space). The maps are
    # composed along the phase-encode voxel axis, so invert in the voxel grid
    # frame (ignore_rotation=True) rather than the affine's physical frame —
    # otherwise oblique acquisitions pick up an obliquity-dependent error.
    displacement_maps = invert_displacement_maps(
        inv_displacement_maps,
        phase_encoding_direction,
        ignore_rotation=True,
        n_cpus=n_cpus,
    )

    # convert correction maps back to undistorted-space field map. No flip_sign
    # here: the correlation check below sets the sign relative to the native
    # field map, which makes an up-front flip redundant.
    field_maps = displacement_maps_to_field_maps(
        displacement_maps, total_readout_time, phase_encoding_direction
    )

    # flip sign of the field maps if needed, determined by the sign of the
    # correlation between the native and undistorted field maps.
    # pass the data objects: _same_sign reads one frame at a time, so a
    # file-backed series is never loaded whole just for this check
    if not _same_sign(field_maps.dataobj, field_maps_native.dataobj):
        field_map_data = field_maps.get_fdata() * -1
        field_maps = nib.Nifti1Image(
            field_map_data, field_maps.affine, field_maps.header
        )

    return displacement_maps, field_maps


# Component frame of a displacement vector along the grid's own axes, each
# pointing toward R, A or S. Scalar maps live on one of these axes. Internal:
# not one of the formats convert_warp accepts.
_GRID_FRAME = "grid"


def afni_orientation(affine: npt.NDArray) -> npt.NDArray[np.float64]:
    """Scanner axes AFNI takes the voxel axes of a grid to run along.

    AFNI ignores obliquity by straightening a grid onto these axes. They follow
    ``nifti_mat44_to_orientation`` of the NIfTI library: of the 24 signed
    permutations with the grid's handedness, the one closest to its directions.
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


def _ras_to_format_matrix(affine: npt.NDArray, format: str) -> npt.NDArray[np.float64]:
    """Matrix from world (RAS) vector components to a warp format's components.

    ``"itk"`` and ``"ants"`` fields hold world components. The other formats
    follow the voxel grid instead, so on an oblique grid they differ from the
    world components by a rotation, not only by signs:

    * ``"afni"``: AFNI ignores obliquity. Its x, y and z are the grid axes
      closest to L, P and S.
    * ``"fsl"``: components are along the voxel axes in storage order, with the
      first negated when the affine has a positive determinant (FSL's
      "neurological" storage).

    Parameters
    ----------
    affine : numpy.ndarray, shape (4, 4)
        Affine of the field, in its storage orientation.
    format : str
        A key of ``WARP_ITK_FLIPS``, or ``_GRID_FRAME``.

    Returns
    -------
    numpy.ndarray of float64, shape (3, 3)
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
    _, directions, _, _ = decompose44(canonical)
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
    affine = np.asarray(warp.affine)
    matrix = _ras_to_format_matrix(affine, out_frame) @ np.linalg.inv(
        _ras_to_format_matrix(affine, in_frame)
    )
    # Most conversions only swap and negate components. Drop rounding noise (and
    # the ~1e-7 a qform leaves in an axis-aligned affine) so those are exact.
    rounded = np.round(matrix)
    if np.abs(matrix - rounded).max() < 1e-6:
        matrix = rounded

    data = np.asarray(warp.get_fdata())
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
        If ``format`` is not recognized, or the map is not 3D or 4D.

    See Also
    --------
    displacement_field_to_map : Inverse operation.
    convert_warp : Conversion between warp conventions.
    """
    # the (data-space) axis the scalar map is composed along
    axis_code = AXIS_MAP[axis]
    displacement_map = cast(nib.Nifti1Image, displacement_map)

    # select the frame before anything else: reorienting a 4D image reads all of
    # it, which made converting a series frame by frame quadratic in its length
    if displacement_map.ndim == 4:
        displacement_map = nib.Nifti1Image(
            np.asarray(displacement_map.dataobj[..., frame]),
            displacement_map.affine,
            displacement_map.header,
        )

    # Build the field along the grid's own axes, in RAS order: the scalar goes in
    # the channel its voxel axis maps to, negated from the map's content-shift
    # convention to the field's sampling convention (_MAP_FIELD_SIGN).
    to_canonical, from_canonical = get_ras_orient_transform(displacement_map)
    displacement_map_ras = displacement_map.as_reoriented(to_canonical)

    to_canonical_arr = np.asarray(to_canonical)
    ras_axis_code = int(to_canonical_arr[axis_code, 0])
    reorient_sign = float(to_canonical_arr[axis_code, 1])
    map_field_sign = _MAP_FIELD_SIGN

    data = np.asarray(displacement_map_ras.dataobj)

    # create a new array to hold the displacement field (built in RAS)
    new_data = np.zeros((*data.shape, 3), dtype=np.float32)

    # insert the scalar into the channel for the PE axis, carrying the
    # reorient flip and the map -> field sign
    new_data[..., ras_axis_code] = data * (reorient_sign * map_field_sign)  # type: ignore

    # form the RAS field, then return it to the map's original orientation (a
    # relabelling of the grid, which leaves the vector components alone)
    warp = nib.Nifti1Image(
        new_data, displacement_map_ras.affine, displacement_map_ras.header
    ).as_reoriented(from_canonical)

    _check_warp(warp, format, "Output")

    # convert to whatever format is needed and return
    return _finish_warp(_convert_components(warp, _GRID_FRAME, format), format)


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
        If the field is not ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``, or
        ``format`` is not recognized.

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
    field_ras = field_grid.as_reoriented(to_canonical)

    to_canonical_arr = np.asarray(to_canonical)
    ras_axis_code = int(to_canonical_arr[axis_code, 0])
    reorient_sign = float(to_canonical_arr[axis_code, 1])
    map_field_sign = _MAP_FIELD_SIGN

    data = field_ras.get_fdata()
    map_data = data[..., ras_axis_code] * (reorient_sign * map_field_sign)
    # Drop the vector intent so downstream tools don't misread the 1-channel
    # result as a field.
    map_header = cast(nib.Nifti1Header, field_ras.header.copy())
    map_header.set_intent("none", (), "")
    map_ras = nib.Nifti1Image(map_data, field_ras.affine, map_header)
    return cast(nib.Nifti1Image, map_ras.as_reoriented(from_canonical))


def get_x_orient_transform(
    img: nib.Nifti1Image, x: str
) -> tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]:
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
    to_canonical : Sequence[Sequence[int]]
        Orientation transform from the image orientation to ``x``, in the form
        accepted by :meth:`nibabel.Nifti1Image.as_reoriented` (an
        ``(N, 2)`` array at runtime).
    from_canonical : Sequence[Sequence[int]]
        Orientation transform from ``x`` back to the image orientation.
    """
    img_orientation = nib.orientations.io_orientation(img.affine)
    x_orientation = nib.orientations.axcodes2ornt(x)
    to_canonical = nib.orientations.ornt_transform(img_orientation, x_orientation)
    from_canonical = nib.orientations.ornt_transform(x_orientation, img_orientation)
    return (
        cast(Sequence[Sequence[int]], to_canonical),
        cast(Sequence[Sequence[int]], from_canonical),
    )


def get_ras_orient_transform(
    img: nib.Nifti1Image,
) -> tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]:
    """Compute the reorientation to RAS and back.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose affine defines the current orientation.

    Returns
    -------
    to_canonical : Sequence[Sequence[int]]
        Orientation transform from the image orientation to RAS, in the form
        accepted by :meth:`nibabel.Nifti1Image.as_reoriented`.
    from_canonical : Sequence[Sequence[int]]
        Orientation transform from RAS back to the image orientation.

    See Also
    --------
    get_x_orient_transform : Same computation for any target orientation.
    """
    # Data is reoriented to RAS before it is handed to the Rust warp kernels so
    # that no zooms are negative. Vector components depend on the warp convention
    # as well; convert_warp handles those.
    return get_x_orient_transform(img, "RAS")


def invert_displacement_maps(
    displacement_maps: nib.Nifti1Image,
    axis: str = "y",
    verbose: bool = False,
    ignore_rotation: bool = False,
    n_cpus: int = 1,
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
    n_cpus : int, default 1
        Number of frames to invert at once, each on its own thread. The result
        does not depend on it.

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
    if displacement_maps.ndim != 4:
        raise ValueError(
            "displacement_maps must be 4D (X, Y, Z, frames); got shape "
            f"{tuple(displacement_maps.shape)}. Add a trailing frame axis of "
            "length 1 to invert a single 3D map."
        )
    # get the axis (in the native data grid) this displacement map is along
    axis_code = AXIS_MAP[axis]

    # we convert the data to RAS, for passing to the Rust inverter
    # but then return to original coordinate system after
    to_canonical, from_canonical = get_ras_orient_transform(displacement_maps)

    # get to RAS orientation
    displacement_maps_ras = displacement_maps.as_reoriented(to_canonical)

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
    data = displacement_maps_ras.dataobj

    # split affine into components
    translations, rotations, zooms, _ = decompose44(displacement_maps_ras.affine)

    # invert in data space: drop the affine's rotation so the inverter works in the
    # voxel grid frame the map is composed along, not the physical orientation
    if ignore_rotation:
        rotations = np.eye(3)

    # invert maps
    new_data = np.zeros(data.shape, dtype=np.float32)
    logging.info("Inverting displacement maps...")

    def frames():
        for i_vol in range(data.shape[-1]):
            # convert the values to the sampling-offset, +RAS-axis convention
            # the inverter expects, and pad to avoid edge effects of the inverse
            yield (np.pad(data[..., i_vol] * sign, pad_width=1),)

    def invert_frame(mod_data):
        # the Rust inverter releases the GIL, so frames run in parallel threads
        return invert_displacement_map_cpp(
            mod_data,
            translations,
            rotations,
            zooms,
            axis=ras_axis_code,
            verbose=verbose,
        )

    def store_frame(i_vol, inverted):
        logging.info(f"Inverted frame: {i_vol}")
        # crop the padding and convert back to the native data-space convention
        new_data[..., i_vol] = (
            inverted[
                1 : data.shape[0] + 1, 1 : data.shape[1] + 1, 1 : data.shape[2] + 1
            ]
            * sign
        )

    run_executor(
        ncpus=n_cpus,
        type="thread",
        fn=invert_frame,
        iterator=frames(),
        post_fn=store_frame,
    )

    # make new image in original orientation
    inv_displacement_maps = nib.Nifti1Image(
        new_data, displacement_maps_ras.affine, displacement_maps_ras.header
    ).as_reoriented(from_canonical)

    # return inverted maps
    return cast(nib.Nifti1Image, inv_displacement_maps)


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
    to_canonical, from_canonical = get_ras_orient_transform(displacement_field)

    # get to RAS orientation
    displacement_field_ras = displacement_field.as_reoriented(to_canonical)

    # get data
    data = displacement_field_ras.get_fdata()

    # split affine into components
    translations, rotations, zooms, _ = decompose44(displacement_field_ras.affine)

    # invert in data space: drop the affine's rotation so the inverter works in the
    # voxel grid frame rather than the physical orientation
    if ignore_rotation:
        rotations = np.eye(3)

    # Pad spatial dims only — leaving the 3-channel axis at size 3 — so we
    # can avoid edge effects of the inverse without inflating the channel
    # count. (Earlier versions padded all 4 axes which produced a 5-channel
    # output.)
    mod_data = np.pad(data, ((1, 1), (1, 1), (1, 1), (0, 0)))

    # invert displacement field
    new_data = invert_displacement_field_cpp(
        mod_data, translations, rotations, zooms, verbose=verbose
    )[1 : data.shape[0] + 1, 1 : data.shape[1] + 1, 1 : data.shape[2] + 1, :]

    # make new image
    inv_displacement_field = nib.Nifti1Image(
        new_data, displacement_field_ras.affine, displacement_field_ras.header
    ).as_reoriented(from_canonical)

    # return inverted maps
    return cast(nib.Nifti1Image, inv_displacement_field)


def _kernel_field(
    transform: nib.Nifti1Image,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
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
    to_canonical, _ = get_ras_orient_transform(transform)
    transform_ras = transform.as_reoriented(to_canonical)
    data = transform_ras.get_fdata()

    # drop the singleton frame axis of a 5D (X, Y, Z, 1, 3) field; a plain
    # squeeze would also drop a spatial axis of size 1 (a single-slice image)
    if data.ndim == 5 and data.shape[3] == 1:
        data = data[..., 0, :]

    # check the last dimension for size 3
    if data.shape[-1] != 3:
        raise ValueError("Transform data must have size 3 in last axis")

    origin, rotations, zooms, _ = decompose44(transform_ras.affine)
    return data, origin, rotations, zooms


def compose_transforms(
    reference_image: nib.Nifti1Image,
    transforms: Sequence[npt.NDArray | nib.Nifti1Image],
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
    shape = np.zeros(3)
    shape[np.asarray(to_canonical)[:, 0].astype(int)] = reference_image.shape[:3]
    affine = reference_image.affine @ nib.orientations.inv_ornt_aff(
        to_canonical, reference_image.shape[:3]
    )
    chain = []
    for transform in transforms:
        if isinstance(transform, np.ndarray):
            if transform.shape != (4, 4) or not np.array_equal(
                transform[3], [0, 0, 0, 1]
            ):
                raise ValueError("an affine must be 4x4 with a last row of 0 0 0 1")
            chain.append((transform[:3, :3], transform[:3, 3]))
        else:
            chain.append(_kernel_field(transform))
    origin, rotations, zooms, _ = decompose44(affine)
    field = nib.Nifti1Image(
        compose_transforms_cpp(shape, origin, rotations, zooms, chain), affine
    ).as_reoriented(from_canonical)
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
        If the last axis of ``transform`` does not have size 3, or
        ``interpolation`` is not recognized.
    """
    # get all data in RAS orientation
    ref_to_canonical, ref_from_canonical = get_ras_orient_transform(reference_image)
    in_to_canonical, _ = get_ras_orient_transform(input_image)

    # get to RAS orientation
    reference_image_ras = reference_image.as_reoriented(ref_to_canonical)
    input_image_ras = input_image.as_reoriented(in_to_canonical)

    # get data
    ref_shape = reference_image_ras.shape
    # Nearest only repeats input values, so integers stay integers
    in_dtype = np.asarray(input_image.dataobj[:1, :1, :1]).dtype
    keep_integers = interpolation == "nearest" and np.issubdtype(in_dtype, np.integer)
    labels = None
    if keep_integers:
        input_data = np.asarray(input_image_ras.dataobj)
        # The kernel works in float64, which holds every integer only up to 2^53.
        # Beyond that, resample positions in a table of the values instead. Entry 0
        # is the 0 that points outside the image get.
        if input_data.size and (
            int(input_data.max()) > 2**53 or int(input_data.min()) < -(2**53)
        ):
            values, positions = np.unique(input_data, return_inverse=True)
            labels = np.concatenate([np.zeros(1, values.dtype), values])
            input_data = positions.reshape(input_data.shape) + 1
    else:
        input_data = input_image_ras.get_fdata()
    transform_data, tr_origin, tr_rotations, tr_zooms = _kernel_field(transform)

    # split affine into components
    ref_origin, ref_rotations, ref_zooms, _ = decompose44(reference_image_ras.affine)
    in_origin, in_rotations, in_zooms, _ = decompose44(input_image_ras.affine)

    # call resample function
    resampled_data = resample_cpp(
        input_data,
        in_origin,
        in_rotations,
        in_zooms,
        ref_shape,
        ref_origin,
        ref_rotations,
        ref_zooms,
        transform_data,
        tr_origin,
        tr_rotations,
        tr_zooms,
        interpolation,
    )

    # make new image
    resampled_image = nib.Nifti1Image(
        resampled_data, reference_image_ras.affine, reference_image_ras.header
    ).as_reoriented(ref_from_canonical)

    # The header comes from the reference: its data type may not hold integer
    # labels, and saving floats to an integer type would rescale them.
    if keep_integers:
        out = np.asarray(resampled_image.dataobj)
        if labels is not None:
            out = labels[out.astype(np.intp)]
        resampled_image = nib.Nifti1Image(
            out.astype(in_dtype), resampled_image.affine, resampled_image.header
        )
        resampled_image.set_data_dtype(in_dtype)
    else:
        _store_as_float(resampled_image)

    # return resampled image
    return cast(nib.Nifti1Image, resampled_image)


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
        If the shape or the format is not supported.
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
    if format not in WARP_ITK_FLIPS:
        raise ValueError(f"{label} type {format} not recognized")


def _store_as_float(img: nib.Nifti1Image) -> None:
    """Make an image save as floating point, in place.

    Results take their header from another image, often with an integer data
    type. nibabel would then save them as scaled integers. That loses precision
    (an 8-bit header leaves 256 levels), and ITK does not apply the scaling to
    vector images, so ANTs would read a displacement field's raw integers as mm.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose header is set to float32, unless its data type is already
        floating point. Its data is not touched.
    """
    if not np.issubdtype(img.get_data_dtype(), np.floating):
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
    # ANTs needs the vector intent; it has no effect on FSL/AFNI
    cast(nib.Nifti1Header, out.header).set_intent("vector", (), "")
    _store_as_float(out)
    return out


def convert_warp(
    in_warp: nib.Nifti1Image, in_type: str, out_type: str
) -> nib.Nifti1Image:
    """Convert a displacement field between warp conventions.

    The conventions differ in the axes the vector components are along, and in
    shape: ``"ants"`` and ``"afni"`` fields are 5D with a singleton fourth axis.
    ``"itk"`` and ``"ants"`` components are along the world axes, ``"afni"``
    components along the grid axes nearest to them (AFNI ignores obliquity), and
    ``"fsl"`` components along the voxel axes in storage order. Converting
    between the two groups on an oblique grid therefore rotates the vectors.

    The field is taken to lead to an image on its own grid. For FSL and AFNI fields
    between two grids, such as a T1w-to-template warp, use
    :func:`warpkit.transforms.field_to_itk`.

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
        5D warp does not have a singleton fourth axis, or ``in_type`` or
        ``out_type`` is not recognized.
    """
    _check_warp(in_warp, in_type, "Input")
    _check_warp(in_warp, out_type, "Output")
    return _finish_warp(_convert_components(in_warp, in_type, out_type), out_type)


def build_low_pass_filter(
    tr_in_sec: float,
    critical_freq: float = 0.01,
    filter_order: int = 6,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Design a Butterworth low-pass IIR filter for a time series.

    Parameters
    ----------
    tr_in_sec : float
        Repetition time (sampling interval) in seconds.
    critical_freq : float, default 0.01
        Cutoff frequency in Hz. Must be below the Nyquist frequency
        ``1 / (2 * tr_in_sec)``.
    filter_order : int, default 6
        Order of the filter.

    Returns
    -------
    b : numpy.ndarray
        Numerator coefficients of the filter transfer function.
    a : numpy.ndarray
        Denominator coefficients of the filter transfer function.
    """

    fs = 1.0 / tr_in_sec  # Sampling frequency (Hz)
    fn = fs / 2.0  # Nyquist frequency (Hz)
    w0_cutoff = critical_freq / fn  # Normalized cutoff frequency
    b, a = cast(
        tuple[npt.NDArray, npt.NDArray],
        signal.iirfilter(
            filter_order, w0_cutoff, btype="lowpass", output="ba", ftype="butter"
        ),
    )
    return b, a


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
    # get each image in RAS orientation with its own transform, so two images
    # on the same grid line up voxel for voxel however each one is stored
    image1_ras = image1.as_reoriented(get_ras_orient_transform(image1)[0])
    image2_ras = image2.as_reoriented(get_ras_orient_transform(image2)[0])

    # get data
    image1_data = image1_ras.get_fdata()
    image2_data = image2_ras.get_fdata()

    # split affine into components
    image1_origin, image1_rotations, image1_zooms, _ = decompose44(image1_ras.affine)
    image2_origin, image2_rotations, image2_zooms, _ = decompose44(image2_ras.affine)

    # compute hausdorff distance
    hausdorff_distance = compute_hausdorff_distance_cpp(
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
    to_canonical, from_canonical = get_ras_orient_transform(displacement_field)

    # get to RAS orientation
    displacement_field_ras = displacement_field.as_reoriented(to_canonical)

    # get data
    data = displacement_field_ras.get_fdata()

    # split affine into components
    origin, rotations, zooms, _ = decompose44(displacement_field_ras.affine)

    # compute jacobian determinant
    jacobian_determinant = compute_jacobian_determinant_cpp(
        data, origin, rotations, zooms
    )

    # make new image
    jacobian_determinant_image = nib.Nifti1Image(
        jacobian_determinant,
        displacement_field_ras.affine,
        displacement_field_ras.header,
    ).as_reoriented(from_canonical)

    # return jacobian determinant
    return cast(nib.Nifti1Image, jacobian_determinant_image)

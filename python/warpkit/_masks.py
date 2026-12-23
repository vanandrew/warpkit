"""Brain masks and the binary morphology behind them.

The morphology runs in the compiled kernels for 3D masks with a standard
neighbourhood, and in scipy or scikit-image otherwise, with the same result.
"""

from typing import cast

import numpy as np
import numpy.typing as npt
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    generate_binary_structure,
)
from scipy.ndimage import label as nd_label
from skimage.filters import threshold_otsu  # type: ignore
from skimage.measure import label

from . import _core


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

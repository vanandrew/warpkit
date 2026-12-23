"""Spatial and temporal filtering of field maps with truncated SVDs."""

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter

from .concurrency import run_executor, thread_count

logger = logging.getLogger(__name__)


# values of a reconstruction that each thread holds at a time
_BLOCK_SIZE = 1 << 20


def _check_filter_settings(
    border_filt: Sequence[int], svd_filt: int, border_fwhm: float
) -> None:
    """Raise a :class:`ValueError` if a setting of :func:`svd_filtering` is invalid.

    Keeping no components would set the field maps to 0, not leave them
    unfiltered.
    """
    if min(border_filt) < 1:
        listed = ", ".join(str(k) for k in border_filt)
        raise ValueError(f"border_filt must be at least 1 in both passes; got {listed}")
    if svd_filt < 1:
        raise ValueError(f"svd_filt must be at least 1; got {svd_filt}")
    if not (np.isfinite(border_fwhm) and border_fwhm >= 0):
        raise ValueError(f"border_fwhm must be 0 mm or more; got {border_fwhm}")


def _voxel_series(
    frame_at: Callable[[int], npt.NDArray[np.floating[Any]]],
    n_frames: int,
    voxels: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Collect the values of some voxels over time.

    Parameters
    ----------
    frame_at : Callable[[int], numpy.ndarray]
        Returns a frame, of shape ``(x, y, z)``, given its index. Called from
        several threads.
    n_frames : int
        Number of frames.
    voxels : numpy.ndarray of bool
        Voxels to take, shape ``(x, y, z)``.

    Returns
    -------
    numpy.ndarray
        Matrix of shape ``(n_voxels, n_frames)``, float64, with the voxels in
        C order.
    """
    series = np.empty((np.count_nonzero(voxels), n_frames), dtype=np.float64)

    def collect(t: int) -> None:
        series[:, t] = frame_at(t)[voxels]

    run_executor(
        thread_count(), collect, ((t,) for t in range(n_frames)), n_items=n_frames
    )
    return series


def _rank_k_factors(
    x: npt.NDArray[np.float64], k: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return two factors of the best rank-``k`` approximation of a tall matrix.

    The approximation is ``u[:, :k] * s[:k] @ vt[:k]`` from the thin SVD of
    ``x``, which equals ``x @ v_k @ v_k.T`` for ``v_k`` the top ``k`` right
    singular vectors. Those are the top ``k`` eigenvectors of the small
    ``(n_cols, n_cols)`` Gram matrix ``x.T @ x``, so this finds them with a
    symmetric eigendecomposition of it instead of decomposing ``x`` itself:
    for a field-map matrix (voxels by frames) that is 20 to 30 times faster
    than the SVD and its cost grows only linearly with the number of voxels.
    Everything is computed in float64, so squaring the singular values in the
    Gram matrix costs no accuracy at float32 output precision.

    The factors are far smaller than their product, which is as large as ``x``
    and can be formed a few rows at a time.

    Parameters
    ----------
    x : numpy.ndarray
        Matrix of shape ``(n_rows, n_cols)``, with ``n_rows >= n_cols``.
    k : int
        Rank of the approximation, at most ``n_cols``.

    Returns
    -------
    left : numpy.ndarray
        ``x @ v_k``, shape ``(n_rows, k)``.
    right : numpy.ndarray
        ``v_k.T``, shape ``(k, n_cols)``. The approximation is
        ``left @ right``.
    """
    # eigh returns the eigenvalues in ascending order
    _, vecs = np.linalg.eigh(x.T @ x)
    # a copy, so that the other eigenvectors are freed
    v_k = vecs[:, ::-1][:, :k].copy()
    return x @ v_k, v_k.T


def _replace_voxels(
    field_maps: npt.NDArray[np.floating[Any]],
    voxels: npt.NDArray[np.bool_],
    factors: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    masks: npt.NDArray[np.integer[Any]],
    border_only: bool,
) -> None:
    """Overwrite field-map voxels in place with a low-rank reconstruction.

    Parameters
    ----------
    field_maps : numpy.ndarray
        Field maps, shape ``(x, y, z, frame)``. Modified in place.
    voxels : numpy.ndarray of bool
        Voxels that were reconstructed, shape ``(x, y, z)``.
    factors : tuple[numpy.ndarray, numpy.ndarray]
        Output of :func:`_rank_k_factors` for those voxels. Their product is
        rounded to float32 before being written.
    masks : numpy.ndarray
        Per-frame masks, shape ``(x, y, z, frame)``. Only voxels inside the
        mask of a frame are overwritten.
    border_only : bool
        Whether to overwrite only the border voxels (mask value 1).
    """
    left, right = factors
    x, y, z = np.nonzero(voxels)
    step = max(1, _BLOCK_SIZE // right.shape[1])

    def replace(start: int) -> None:
        rows = slice(start, start + step)
        block = (x[rows], y[rows], z[rows])
        mask = masks[block]
        values = field_maps[block]
        # rounded to float32 whatever the field-map dtype
        np.copyto(
            values,
            (left[rows] @ right).astype(np.float32),
            where=mask == 1 if border_only else mask > 0,
        )
        field_maps[block] = values

    starts = range(0, len(left), step)
    run_executor(thread_count(), replace, ((s,) for s in starts), n_items=len(starts))


def svd_filtering(
    field_maps: npt.NDArray[np.floating[Any]],
    new_masks: npt.NDArray[np.integer[Any]],
    voxel_size: float,
    n_frames: int,
    border_filt: tuple[int, int],
    svd_filt: int,
    border_fwhm: float = 4.0,
) -> None:
    """Denoise a 4D field map in place with temporal SVD filtering.

    Two optional stages are applied, both over the union of all frame masks:

    1. Border filtering, run only when ``new_masks`` contains the value 2 and
       ``n_frames >= max(border_filt)``. The field maps are smoothed with a
       Gaussian of ``border_fwhm``, reconstructed from their first
       ``border_filt[0]`` SVD components, and the result replaces the field
       map at border voxels (mask value 1). The field maps are then
       reconstructed from their first ``border_filt[1]`` SVD components, and
       that result again replaces the border voxels.
    2. Global denoising, run only when ``n_frames >= svd_filt``. The field
       maps are reconstructed from their first ``svd_filt`` SVD components,
       and the result replaces every voxel inside each frame's mask.

    Parameters
    ----------
    field_maps : numpy.ndarray
        Field maps in Hz, shape ``(x, y, z, n_frames)``. Modified in place.
    new_masks : numpy.ndarray
        Per-frame masks, shape ``(x, y, z, n_frames)``. Either binary, or
        0 = outside, 1 = border, 2 = core as returned by
        :func:`unwrap_phases` with ``automask=True``.
    voxel_size : float
        Voxel size in millimeters, used to convert the smoothing kernel
        to voxels. The same kernel width is applied along every axis.
    n_frames : int
        Number of frames in ``field_maps``.
    border_filt : tuple[int, int]
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int
        Number of SVD components kept in the global denoising stage.
    border_fwhm : float, default 4.0
        Full width at half maximum in mm of the Gaussian used by the border
        filter. 0 turns the smoothing off.

    Raises
    ------
    ValueError
        If a number of components is less than 1, or ``border_fwhm`` is negative
        or not finite.
    """
    _check_filter_settings(border_filt, svd_filt, border_fwhm)
    for name, needed in (("border", max(border_filt)), ("global", svd_filt)):
        if n_frames < needed:
            logger.info(
                "Skipping the %s SVD filter: it needs %d frames, there are %d",
                name,
                needed,
                n_frames,
            )

    # voxels in the mask of any frame; only their time series are filtered
    voxels = new_masks.max(axis=-1) > 0

    def frame(t: int) -> npt.NDArray[np.floating[Any]]:
        return field_maps[..., t]

    if new_masks.max() == 2 and n_frames >= np.max(border_filt):
        logger.debug("Filtering the border voxels")
        # smooth each frame spatially
        sigma = (border_fwhm / voxel_size) / 2.355

        def smoothed(t: int) -> npt.NDArray[np.float32]:
            return gaussian_filter(frame(t), sigma=sigma).astype(np.float32, copy=False)

        # set the border voxels to the smoothed ones, filtered in time, and
        # then filter once more
        for source, k in ((smoothed, border_filt[0]), (frame, border_filt[1])):
            factors = _rank_k_factors(_voxel_series(source, n_frames, voxels), k)
            _replace_voxels(field_maps, voxels, factors, new_masks, border_only=True)

    # use svd filter to denoise the field maps
    if n_frames >= svd_filt:
        logger.debug("Denoising with %d SVD components", svd_filt)
        factors = _rank_k_factors(_voxel_series(frame, n_frames, voxels), svd_filt)
        _replace_voxels(field_maps, voxels, factors, new_masks, border_only=False)

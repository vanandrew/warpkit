"""Spatial and temporal filtering of field maps with truncated SVDs."""

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter


def _replace_in_union(
    field_maps: npt.NDArray[np.floating[Any]],
    union_mask: npt.NDArray[np.bool_],
    recon: npt.NDArray[np.floating[Any]],
    select: npt.NDArray[np.bool_],
) -> None:
    """Overwrite selected field-map voxels in place with an SVD reconstruction.

    Parameters
    ----------
    field_maps : numpy.ndarray
        Field maps, shape ``(x, y, z, frame)``. Modified in place.
    union_mask : numpy.ndarray of bool
        Spatial mask, shape ``(x, y, z)``, that ``recon`` was computed over.
    recon : numpy.ndarray
        Reconstructed values for the voxels in ``union_mask``, shape
        ``(n_voxels, frame)``. Rounded to float32 before being written.
    select : numpy.ndarray of bool
        Voxels to overwrite, shape ``(x, y, z, frame)``. Must be False outside
        ``union_mask``.
    """
    values = field_maps[union_mask]
    # the reconstruction is rounded to float32 whatever the field-map dtype,
    # as the float32 scratch volume it used to be staged in did
    np.copyto(
        values,
        recon.astype(np.float32, copy=False),
        where=select[union_mask],
        casting="unsafe",
    )
    field_maps[union_mask] = values


def _rank_k_reconstruction(
    x: npt.NDArray[np.floating[Any]], k: int
) -> npt.NDArray[np.float64]:
    """Return the best rank-``k`` approximation of a tall matrix.

    This is ``u[:, :k] * s[:k] @ vt[:k]`` from the thin SVD of ``x``, which
    equals ``x @ v_k @ v_k.T`` for ``v_k`` the top ``k`` right singular
    vectors. Those are the top ``k`` eigenvectors of the small
    ``(n_cols, n_cols)`` Gram matrix ``x.T @ x``, so this finds them with a
    symmetric eigendecomposition of it instead of decomposing ``x`` itself:
    for a field-map matrix (voxels by frames) that is 20 to 30 times faster
    than the SVD and its cost grows only linearly with the number of voxels.
    Everything is computed in float64, so squaring the singular values in the
    Gram matrix costs no accuracy at float32 output precision.

    Parameters
    ----------
    x : numpy.ndarray
        Matrix of shape ``(n_rows, n_cols)``, with ``n_rows >= n_cols``.
    k : int
        Rank of the approximation, at most ``n_cols``.

    Returns
    -------
    numpy.ndarray
        The rank-``k`` approximation, float64, shape ``(n_rows, n_cols)``.
    """
    x = np.asarray(x, dtype=np.float64)
    # eigh returns the eigenvalues in ascending order
    _, vecs = np.linalg.eigh(x.T @ x)
    v_k = vecs[:, ::-1][:, :k]
    return (x @ v_k) @ v_k.T


def svd_filtering(
    field_maps: npt.NDArray[np.floating[Any]],
    new_masks: npt.NDArray[np.integer[Any]],
    voxel_size: float,
    n_frames: int,
    border_filt: tuple[int, int],
    svd_filt: int,
) -> None:
    """Denoise a 4D field map in place with temporal SVD filtering.

    Two optional stages are applied, both over the union of all frame masks:

    1. Border filtering, run only when ``new_masks`` contains the value 2 and
       ``n_frames >= max(border_filt)``. The field maps are smoothed with a
       Gaussian of 4 mm FWHM, reconstructed from their first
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
        Voxel size in millimeters, used to convert the 4 mm smoothing kernel
        to voxels. The same kernel width is applied along every axis.
    n_frames : int
        Number of frames in ``field_maps``.
    border_filt : tuple[int, int]
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int
        Number of SVD components kept in the global denoising stage.
    """
    if new_masks.max() == 2 and n_frames >= np.max(border_filt):
        logging.info("Performing spatial/temporal filtering of border voxels...")
        # smooth each frame spatially by a 4 mm kernel (a zero sigma on the
        # frame axis leaves frames independent, as a per-frame loop would)
        sigma = (4 / voxel_size) / 2.355
        smoothed_field_maps = gaussian_filter(
            field_maps, sigma=(sigma, sigma, sigma, 0)
        ).astype(np.float32, copy=False)

        # compute the union of all the masks
        union_mask = np.sum(new_masks, axis=-1) > 0

        # first pass: temporal filtering of the smoothed border voxels with SVD
        recon = _rank_k_reconstruction(smoothed_field_maps[union_mask], border_filt[0])
        del smoothed_field_maps

        # set the border voxels in the field map to the recon values
        _replace_in_union(field_maps, union_mask, recon, new_masks == 1)
        # free the reconstruction before the next pass allocates its own
        del recon

        # second SVD filtering pass
        recon = _rank_k_reconstruction(field_maps[union_mask], border_filt[1])

        # set the border voxels in the field map to the recon values
        _replace_in_union(field_maps, union_mask, recon, new_masks == 1)
        del recon

    # use svd filter to denoise the field maps
    if n_frames >= svd_filt:
        logging.info("Denoising field maps with SVD...")
        logging.info(f"Keeping {svd_filt} components...")

        # compute the union of all the masks
        union_mask = np.sum(new_masks, axis=-1) > 0

        # reconstruct from the first svd_filt SVD components
        recon = _rank_k_reconstruction(field_maps[union_mask], svd_filt)

        # set the voxel values in the mask to the recon values
        _replace_in_union(field_maps, union_mask, recon, new_masks > 0)

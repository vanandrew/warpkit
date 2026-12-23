"""Multi-echo phase unwrapping and field map estimation for MEDIC.

This module unwraps multi-echo EPI phase frame by frame with ROMEO (via the
compiled ``warpkit._core`` bindings), removes the per-voxel phase offset
with MCPC-3D-S, enforces temporal consistency across frames, and fits
per-frame B0 field maps in Hz from the unwrapped phase. The main entry points
are :func:`unwrap_phases`, :func:`compute_field_maps` and
:func:`unwrap_and_compute_field_maps`.

The phase offset (``_phase_offset``), the field-map filters (``_svd_filter``) and
the handling of input files (``_inputs``) are in private modules.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy.ndimage import generate_binary_structure
from scipy.stats import mode

from ._core import (
    phase_slopes,
    romeo_unwrap_echoes,
    romeo_voxelquality,
    sum_frames,
    temporal_consistency,
    thread_count,
)
from ._dataobj import _read_slice, _zero_non_finite
from ._inputs import (
    _as_series,
    _check_echo_times,
    _check_frames,
    _decompressed_inputs,
    _require_affines,
    _same_affine,
)
from ._masks import (
    _binary_dilation,
    _binary_erosion,
    _brain_mask_base,
    _finish_brain_mask,
    _otsu_threshold,
    create_brain_mask,
    fill_holes,
    get_largest_connected_component,
)
from ._phase_offset import _mcpc_3d_s
from ._progress import Stage
from ._svd_filter import _check_filter_settings, svd_filtering
from ._warp_formats import _store_as_float
from .concurrency import limits_cpus, run_executor
from .debug import DebugOptions, DebugWriter
from .model import weighted_regression
from .utilities import rescale_phase

logger = logging.getLogger(__name__)


def unwrap_phase(
    phase_data: npt.NDArray[np.float32],
    mag_data: npt.NDArray[np.float32],
    tes: npt.NDArray[np.float32],
    mask_data: npt.NDArray[np.bool_],
    automask: bool = True,
    automask_dilation: int = 3,
    idx: int | None = None,
    debug: DebugWriter | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]]:
    """Unwrap the phase of a single frame of multi-echo EPI data.

    The per-voxel phase offset is estimated from the first two echoes with
    MCPC-3D-S and subtracted from every echo. All echoes are then
    unwrapped jointly with ROMEO, and each echo after the first is shifted by
    the global multiple of 2*pi (see :func:`compute_offset`) that best matches
    a magnitude-weighted linear fit through the preceding echoes, evaluated
    over a brain mask from the shortest-echo magnitude. Voxels outside the
    unwrapping mask are set to 0.

    Parameters
    ----------
    phase_data : numpy.ndarray
        Wrapped phase in radians for one frame, shape ``(x, y, z, echo)``,
        float32, with at least two echoes. Modified in place: the MCPC-3D-S
        phase offset is subtracted from it.
    mag_data : numpy.ndarray
        Magnitude for one frame, shape ``(x, y, z, echo)``, float32.
    tes : numpy.ndarray
        Echo times in milliseconds, one per echo, float32.
    mask_data : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``. Ignored when
        ``automask`` is True.
    automask : bool, default True
        If True, build the unwrapping mask from the data: the union of an
        Otsu-thresholded ROMEO voxel-quality mask and a magnitude brain mask
        of the shortest echo, cleaned up morphologically and then dilated by
        ``automask_dilation`` voxels.
    automask_dilation : int, default 3
        Number of binary dilation iterations used to grow the automask into
        its border region. Only used when ``automask`` is True.
    idx : int or None, default None
        Frame index, used for logging and for naming debug output files.
    debug : warpkit.debug.DebugWriter or None, default None
        Saves this frame's phase offset and unwrapped phase difference, if
        given.

    Returns
    -------
    unwrapped : numpy.ndarray
        Unwrapped phase in radians, shape ``(x, y, z, echo)``, float32, with
        voxels outside the unwrapping mask set to 0.
    final_mask : numpy.ndarray
        Unwrapping mask, shape ``(x, y, z)``, int8. With ``automask`` it is 0
        outside the mask, 1 in the dilated border and 2 in the core mask;
        otherwise it is ``mask_data`` as 0/1.
    """
    if idx is not None:
        logger.debug("Unwrapping frame %d", idx)

    # the brain mask of the shortest echo is used up to three times below;
    # the morphology behind it is the costly part, so build it once
    echo_idx = int(np.argmin(tes))
    brain_mask_base = _brain_mask_base(mag_data[..., echo_idx])

    # if automask is True, generate a mask for the frame, instead of using mask_data
    if not automask:
        final_mask = mask_data.astype(np.int8)
    else:
        # the magnitude/otsu base mask can occasionally be too aggressive, and
        # the voxel quality mask picks up extra non-brain voxels but is noisy,
        # so the two masks are combined
        vq = romeo_voxelquality(
            phase_data, tes, np.ones(shape=mag_data.shape, dtype=np.float32)
        )

        vq_mask = vq > _otsu_threshold(vq)
        strel = generate_binary_structure(3, 2)
        vq_mask = fill_holes(vq_mask, strel)
        # get largest connected component
        vq_mask = get_largest_connected_component(vq_mask)

        # combine masks
        brain_mask = _finish_brain_mask(brain_mask_base)
        combined_mask = brain_mask | vq_mask
        combined_mask = get_largest_connected_component(combined_mask)

        # erode then dilate
        combined_mask = _binary_erosion(combined_mask, strel, iterations=2)
        combined_mask = get_largest_connected_component(combined_mask)
        combined_mask = _binary_dilation(combined_mask, strel, iterations=2)

        # get a dilated version of the mask
        combined_mask_dilated = _binary_dilation(
            combined_mask, strel, iterations=automask_dilation
        )

        # get sum of masks (we can select dilated vs original version by indexing)
        final_mask = combined_mask.astype(np.int8) + combined_mask_dilated.astype(
            np.int8
        )

        # let mask_data be the dilated version
        mask_data = final_mask > 0

    # Do MCPC-3D-S algo to compute phase offset
    phase_offset, unwrapped_diff, unwrapped_pair = _mcpc_3d_s(
        mag_data[..., 0],
        mag_data[..., 1],
        phase_data[..., 0],
        phase_data[..., 1],
        tes[0],
        tes[1],
        mask_data,
        # _mcpc_3d_s scores branches over the eroded brain mask of echo 0; reuse
        # the shared base when echo 0 is the shortest echo
        voxel_mask=_finish_brain_mask(brain_mask_base, -2) if echo_idx == 0 else None,
    )
    if debug is not None:
        debug.save("offset", phase_offset, idx)
        debug.save("difference", unwrapped_diff, idx)

    # remove phase offset from data
    phase_data -= phase_offset[..., np.newaxis]

    # unwrap the phase data. romeo_unwrap4d unwraps echo 0 spatially (with
    # echo 1 in the weights) and then each later echo voxel by voxel against
    # the one before. Its first two echoes depend only on the first two
    # offset-corrected echoes, the mask and mag echo 0, which is the dual-echo
    # unwrap branch selection already ran for the selected branch: take it and
    # unwrap only the remaining echoes
    unwrapped = np.array(phase_data, dtype=np.float32, order="F")
    unwrapped[..., :2] = unwrapped_pair
    unwrapped = romeo_unwrap_echoes(unwrapped, tes, start_echo=2)

    # global mode correction
    # this computes the global mode offset for the first echo then tries to find the offset
    # that minimizes the residuals for each subsequent echo
    # use auto mask to get brain mask
    brain_mask = _finish_brain_mask(brain_mask_base)

    # for each of these matrices tes are on rows, voxels are columns
    # get design matrix
    x_mat = tes[:, np.newaxis]

    # get magnitude weight matrix
    w_mat = mag_data[brain_mask, :].T

    # loop over each index past 1st echo
    for i_echo in range(1, tes.shape[0]):
        # get matrix with the masked unwrapped data (weighted by magnitude)
        y_mat = unwrapped[brain_mask, :].T

        # Compute offset through linear regression method
        best_offset = compute_offset(i_echo, w_mat, x_mat, y_mat)

        # apply the offset
        unwrapped[..., i_echo] += 2 * np.pi * best_offset

    # set anything outside of mask_data to 0
    unwrapped[~mask_data] = 0

    # return the unwrapped data
    return unwrapped, final_mask


def _regression_precision(
    weights: npt.NDArray[np.floating[Any]],
    x: npt.NDArray[np.floating[Any]],
    y: npt.NDArray[np.floating[Any]],
) -> dict[str, bool]:
    """Say which products :func:`weighted_regression` would form in float32.

    The compiled fits take float64 weights and are told which of ``w * x``
    and ``w * y`` numpy computes in float32 for these dtypes, so that they
    round them the same way.
    """
    return {
        "wx_float32": np.result_type(weights.dtype, x.dtype) == np.float32,
        "wy_float32": np.result_type(weights.dtype, y.dtype) == np.float32,
    }


def check_temporal_consistency_corr(
    frame: npt.NDArray[np.float32],
    unwrapped_echo_1: npt.NDArray[np.float32],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mag: list[nib.Nifti1Image],
    t: int,
    frame_idx: int,
    mask: npt.NDArray[Any],
    threshold: float = 0.98,
    echo_1_sum: npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.float32]:
    """Make one frame's unwrapping solution temporally consistent.

    The first echo of frame ``t`` is compared, by spatial correlation over a
    brain mask, with the first echo of every frame. Frames whose correlation
    exceeds ``threshold`` are averaged voxelwise, and each voxel of frame
    ``t`` is shifted by the integer multiple of 2*pi that brings its first
    echo closest to that average. Each later echo is then shifted voxelwise
    by the integer multiple of 2*pi closest to the prediction of a
    magnitude-weighted, through-origin linear fit of phase against echo time
    over the preceding echoes. The work is done by the compiled
    :func:`warpkit._core.temporal_consistency`, with the GIL released.

    Parameters
    ----------
    frame : numpy.ndarray
        Unwrapped phase of frame ``t`` in radians, shape ``(x, y, z, echo)``.
        Not modified.
    unwrapped_echo_1 : numpy.ndarray
        Unwrapped first-echo phase in radians for all frames, before any
        correction, shape ``(x, y, z, frame)``. Used as the reference for the
        correlation and the voxelwise average; not modified. Pass it
        Fortran-ordered (as :func:`numpy.asfortranarray` makes it) when
        calling this for many frames: any other layout is copied on every call.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one 4D image per echo, in the same order as
        ``tes``.
    t : int
        Index of the frame along the frame axis of ``unwrapped_echo_1``.
    frame_idx : int
        Index of the same frame along the frame axis of the ``mag`` images.
    mask : numpy.ndarray
        Mask of the frame, shape ``(x, y, z)``. Voxels with a value greater
        than 0 are corrected.
    threshold : float, default 0.98
        Minimum correlation with frame ``t`` for a frame to contribute to the
        voxelwise average.
    echo_1_sum : numpy.ndarray or None, default None
        ``warpkit._core.sum_frames(unwrapped_echo_1)``, shape ``(x, y, z)``.
        Optional: when every frame correlates with frame ``t``, the voxelwise
        average is taken from it instead of adding up every frame again,
        with the same result. Compute it once when calling this for many
        frames.

    Returns
    -------
    numpy.ndarray
        The corrected frame, shape ``(x, y, z, echo)``.
    """
    logger.debug("Checking the temporal consistency of frame %d", t)

    # generate brain mask (with 1 voxel erosion)
    echo_idx = np.argmin(tes)
    mag_shortest = _zero_non_finite(
        _read_slice(mag[echo_idx].dataobj, (..., frame_idx))
    )
    brain_mask = create_brain_mask(mag_shortest, -1)

    # weights for the regression through the earlier echoes
    weights = _zero_non_finite(
        np.stack([_read_slice(m.dataobj, (..., frame_idx)) for m in mag], axis=-1)
    )
    tes = np.asarray(tes)
    return temporal_consistency(
        frame,
        unwrapped_echo_1,
        t,
        brain_mask,
        mask > 0,
        weights,
        tes,
        threshold=threshold,
        frame_sum=echo_1_sum,
        **_regression_precision(weights, tes, frame),
    )


def compute_field_map(
    unwrapped_mat: npt.NDArray[np.floating[Any]],
    mag: list[nib.Nifti1Image],
    num_echos: int,
    tes_mat: npt.NDArray[np.floating[Any]],
    frame_num: int,
) -> npt.NDArray[np.floating[Any]]:
    """Compute the field map for one frame from its unwrapped phase.

    In each voxel, the unwrapped phase is fit against echo time with a
    magnitude-weighted, through-origin linear regression; the slope is
    converted from radians per millisecond to Hz. The fit is the compiled
    :func:`warpkit._core.phase_slopes`, which gives the same result as
    :func:`warpkit.model.weighted_regression` (bit for bit with fewer than 8
    echoes) with the GIL released.

    Parameters
    ----------
    unwrapped_mat : numpy.ndarray
        Unwrapped phase in radians for one frame, shape
        ``(x, y, z, num_echos)``.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one 4D image per echo, used as regression weights.
    num_echos : int
        Number of echoes.
    tes_mat : numpy.ndarray
        Echo times in milliseconds, shape ``(num_echos, 1)``.
    frame_num : int
        Index of the frame along the frame axis of the ``mag`` images.

    Returns
    -------
    numpy.ndarray
        Field map in Hz, shape ``(x, y, z)``.
    """
    logger.debug("Computing the field map of frame %d", frame_num)
    mag_data = _zero_non_finite(
        np.stack([_read_slice(m.dataobj, (..., frame_num)) for m in mag], axis=-1)
    ).astype(np.float32)
    unwrapped_mat = np.reshape(unwrapped_mat, (*mag_data.shape[:3], num_echos))
    tes = np.asarray(tes_mat).ravel()
    b0 = phase_slopes(
        unwrapped_mat,
        mag_data,
        tes,
        **_regression_precision(mag_data, tes, unwrapped_mat),
    )
    b0 *= 1000 / (2 * np.pi)
    return b0


def compute_offset(
    echo_ind: int,
    w_mat: npt.NDArray[np.floating[Any]],
    x_mat: npt.NDArray[np.floating[Any]],
    y_mat: npt.NDArray[np.floating[Any]],
) -> np.integer[Any]:
    """Compute the global 2*pi offset of one echo relative to the earlier echoes.

    A weighted, through-origin linear fit of phase against echo time over
    echoes ``0 .. echo_ind - 1`` predicts the phase of echo ``echo_ind`` in
    every voxel. The voxelwise difference between prediction and data is
    rounded to an integer number of 2*pi wraps, and the most common value
    across voxels is returned.

    Parameters
    ----------
    echo_ind : int
        Index of the echo to compute the offset for. Must be at least 1.
    w_mat : numpy.ndarray
        Regression weights (typically magnitude), shape
        ``(num_echos, n_voxels)``.
    x_mat : numpy.ndarray
        Echo times in milliseconds, shape ``(num_echos, 1)``.
    y_mat : numpy.ndarray
        Unwrapped phase in radians, shape ``(num_echos, n_voxels)``.

    Returns
    -------
    numpy.integer
        Number of 2*pi wraps to add to echo ``echo_ind`` to bring it in line
        with the fit through the earlier echoes.
    """
    # fit the model to the up to previous echo
    coefficients, _ = weighted_regression(
        x_mat[:echo_ind], y_mat[:echo_ind], w_mat[:echo_ind]
    )

    # compute the predicted phase for the current echo
    y_pred: npt.NDArray[np.floating[Any]] = x_mat[echo_ind] * coefficients

    # compute the difference between the predicted phase and the unwrapped phase
    y_diff: npt.NDArray[np.floating[Any]] = y_pred - y_mat[echo_ind]

    # compute closest multiple of 2pi to the difference
    int_map = np.round(y_diff / (2 * np.pi)).astype(int)

    # compute the most often occurring multiple
    return mode(int_map, axis=0, keepdims=False).mode


def _phase_range(
    phase: list[nib.Nifti1Image], frame: int, in_radians: bool
) -> tuple[float, float] | None:
    """Return the values that stand for -pi and pi, or None for phase in radians.

    They are the most common minimum and maximum across echoes of one frame.
    NaN and infinite values are left out.

    Raises
    ------
    ValueError
        If ``in_radians`` is True but an echo spans clearly more than 2*pi, or
        if an echo has no finite values.
    """
    firsts = [_read_slice(p.dataobj, (..., frame)) for p in phase]
    firsts = [f[np.isfinite(f)] for f in firsts]
    if any(f.size == 0 for f in firsts):
        raise ValueError(f"the phase of frame {frame} has no finite values")
    lows, highs = [f.min() for f in firsts], [f.max() for f in firsts]
    if in_radians:
        for low, high in zip(lows, highs, strict=True):
            if float(high) - float(low) > 2 * np.pi * 1.01:
                raise ValueError(
                    f"the phase goes from {low:g} to {high:g}, which is more than "
                    "2*pi, so it is not wrapped phase in radians; leave out "
                    "phase_in_radians to have it rescaled"
                )
        logger.info("Phase is in radians: not rescaled")
        return None
    low = float(mode(lows, keepdims=False).mode)
    high = float(mode(highs, keepdims=False).mode)
    logger.info("Phase rescaled from [%g, %g] to [-pi, pi]", low, high)
    if np.pi < high - low < 2 * np.pi * 0.99:
        logger.warning(
            "the phase spans a little less than 2*pi. If it is in radians already, "
            "rescaling changes it: use phase_in_radians (--phase-in-radians)"
        )
    return low, high


@dataclass(slots=True)
class _UnwrappedPhase:
    """Unwrapped phase of every frame, before the temporal-consistency check.

    Parameters
    ----------
    echoes : list[numpy.ndarray]
        Phase in radians of each echo, in ascending echo-time order, float32,
        shape ``(x, y, z, frame)``. Fortran order keeps each frame contiguous.
    masks : numpy.ndarray
        Masks of every frame, int8, shape ``(x, y, z, frame)``.
    mag : list[nibabel.Nifti1Image]
        4D magnitude images, in the order of ``echoes``.
    tes : numpy.ndarray
        Echo times in milliseconds, in the order of ``echoes``.
    given_order : list[int]
        Position in ``echoes`` of each echo as the caller ordered them.
    frames : list[int]
        Index in ``mag`` of each unwrapped frame.
    grid : nibabel.Nifti1Image
        The caller's first phase image, for its affine and header.
    """

    echoes: list[npt.NDArray[np.float32]]
    masks: npt.NDArray[np.int8]
    mag: list[nib.Nifti1Image]
    tes: npt.NDArray[np.floating[Any]]
    given_order: list[int]
    frames: list[int]
    grid: nib.Nifti1Image

    def frame(self, t: int) -> npt.NDArray[np.float32]:
        """Return a copy of frame ``t``, shape ``(x, y, z, echo)``."""
        return np.stack([echo[..., t] for echo in self.echoes], axis=-1)


def _unwrap_frames(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None,
    automask: bool,
    automask_dilation: int,
    frames: list[int] | None,
    options: DebugOptions,
    phase_in_radians: bool,
) -> _UnwrappedPhase:
    """Check the inputs and unwrap each frame on its own.

    The first part of :func:`unwrap_phases`, which describes the parameters and
    the errors raised. Saves the masks if ``options`` asks for them.
    """
    _check_echo_times(tes)

    # check tes if < 0.1, tell user they probably need to convert to ms
    if np.min(tes) < 0.1:
        logger.warning(
            "tes are unusually small. Your inputs may be incorrect. Did you forget to convert to ms?"
        )

    # convert tes to np array
    tes = np.array(tes)

    # make sure affines/shapes are all correct
    _require_affines((*phase, *mag))
    for p1, m1 in zip(phase, mag, strict=True):
        for p2, m2 in zip(phase, mag, strict=True):
            if not (
                _same_affine(p1, p2)
                and np.allclose(p1.shape, p2.shape, rtol=1e-3, atol=1e-3)
                and _same_affine(m1, m2)
                and np.allclose(m1.shape, m2.shape, rtol=1e-3, atol=1e-3)
                and _same_affine(p1, m1)
                and np.allclose(p1.shape, m1.shape, rtol=1e-3, atol=1e-3)
                and _same_affine(p2, m2)
                and np.allclose(p2.shape, m2.shape, rtol=1e-3, atol=1e-3)
            ):
                raise ValueError("Affines/Shapes of images do not all match.")

    _check_frames(frames, phase[0])

    # check if data is 4D or 3D
    if len(phase[0].shape) == 3:
        # convert data to 4D
        phase = [
            nib.Nifti1Image(
                p.get_fdata(caching="unchanged")[..., np.newaxis], p.affine, p.header
            )
            for p in phase
        ]
        mag = [
            nib.Nifti1Image(
                m.get_fdata(caching="unchanged")[..., np.newaxis], m.affine, m.header
            )
            for m in mag
        ]
        if frames is None:
            frames = [0]
    elif len(phase[0].shape) == 4:
        # if frames is None, set it to all frames
        if frames is None:
            frames = list(range(phase[0].shape[-1]))
    else:
        raise ValueError("Data must be 3D or 4D.")

    # check echo times = number of mag and phase images
    if len(tes) != len(phase) or len(tes) != len(mag):
        raise ValueError(
            "Number of echo times must equal number of mag and phase images."
        )

    debug_writer = DebugWriter(options, phase[0])

    # Process echoes in ascending echo-time order: MCPC-3D-S, the ROMEO
    # template echo and the temporal-consistency fit all treat the first
    # echoes as the shortest. The unwrapped output is returned in the
    # caller's echo order.
    grid = phase[0]
    echo_order = np.argsort(tes, kind="stable")
    tes = tes[echo_order]
    phase = [phase[i] for i in echo_order]
    mag = [mag[i] for i in echo_order]

    phase_range = _phase_range(phase, frames[0], phase_in_radians)

    # allocate space for unwrapped phases and per-frame masks
    # Fortran order keeps each frame contiguous: frames are written and read one
    # at a time, and the outputs are NIfTI volumes. Each echo has an array of
    # its own, so that it can be freed or reused on its own.
    shape = (*grid.shape[:3], len(frames))
    echoes = [np.zeros(shape, dtype=np.float32, order="F") for _ in tes]
    new_masks = np.zeros(shape, dtype=np.int8, order="F")

    # with no mask, every voxel is unwrapped (automasking ignores the mask)
    if not mask:
        mask = SimpleNamespace()
        mask.dataobj = np.broadcast_to(np.True_, phase[0].shape)

    # frames with NaN or infinite values, to warn about once
    non_finite: list[int] = []

    # write a function to iterate over each frame for phase unwrapping
    def phase_iterator(
        phase: list[nib.Nifti1Image],
        mag: list[nib.Nifti1Image],
        tes: npt.NDArray[np.float32],
        mask: nib.Nifti1Image | SimpleNamespace,
        frames: list[int],
        automask: bool,
        automask_dilation: int,
    ) -> Iterator[
        tuple[
            npt.NDArray[np.float32],
            npt.NDArray[np.float32],
            npt.NDArray[np.float32],
            npt.NDArray[np.bool_],
            bool,
            int,
            int,
            DebugWriter,
        ]
    ]:
        # note that I separate out idx and frame_idx for the case when the user wants to process a subset of
        # non-contiguous frames
        # this will always reindex the frames to be contiguous however
        # e.g. if the user passes in frames [3, 5, 13] it will be reindexed to [0, 1, 2]

        for idx, frame_idx in enumerate(frames):
            # get the phase and magnitude data from each echo
            raw_phase = np.stack(
                [_read_slice(p.dataobj, (..., frame_idx)) for p in phase], axis=-1
            )
            if phase_range is not None:
                raw_phase = rescale_phase(
                    raw_phase, min=phase_range[0], max=phase_range[1]
                )
            raw_mag = np.stack(
                [_read_slice(m.dataobj, (..., frame_idx)) for m in mag], axis=-1
            )
            # after rescaling, so that 0 is a phase of 0
            finite_phase = _zero_non_finite(raw_phase)
            finite_mag = _zero_non_finite(raw_mag)
            if finite_phase is not raw_phase or finite_mag is not raw_mag:
                non_finite.append(frame_idx)
            phase_data: npt.NDArray[np.float32] = finite_phase.astype(np.float32)
            mag_data: npt.NDArray[np.float32] = finite_mag.astype(np.float32)
            mask_data = _read_slice(mask.dataobj, (..., frame_idx)).astype(bool)
            yield (
                phase_data,
                mag_data,
                tes.astype(np.float32),
                mask_data,
                automask,
                automask_dilation,
                idx,
                debug_writer,
            )

    def save_unwrapped_and_mask(
        idx: int, result: tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]]
    ) -> None:
        unwrapped, new_masks[..., idx] = result
        for i, echo in enumerate(echoes):
            echo[..., idx] = unwrapped[..., i]
        stage.step()

    # unwrap the phase of each frame. romeo_unwrap* releases the GIL around the
    # Rust kernel, so threads parallelize it as well as processes while avoiding
    # per-frame array pickling and per-worker memory copies.
    with Stage("Unwrapping phase", len(frames)) as stage:
        run_executor(
            ncpus=thread_count(),
            fn=unwrap_phase,
            iterator=phase_iterator(
                phase, mag, tes, mask, frames, automask, automask_dilation
            ),
            post_fn=save_unwrapped_and_mask,
        )

    if non_finite:
        logger.warning(
            "the phase or magnitude has NaN or infinite values in %d of %d frames; "
            "they were taken as 0",
            len(non_finite),
            len(frames),
        )

    debug_writer.save("masks", new_masks)
    return _UnwrappedPhase(
        echoes, new_masks, mag, tes, np.argsort(echo_order).tolist(), frames, grid
    )


@limits_cpus(default=4)
def unwrap_phases(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None = None,
    automask: bool = True,
    automask_dilation: int = 3,
    frames: list[int] | None = None,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
) -> tuple[list[nib.Nifti1Image], nib.Nifti1Image]:
    """Unwrap multi-echo phase frame by frame and enforce temporal consistency.

    Each frame is unwrapped with :func:`unwrap_phase` (MCPC-3D-S phase offset
    removal followed by ROMEO), then each frame is made consistent with the
    others with :func:`check_temporal_consistency_corr`. Frames are processed
    in a thread pool. The unwrapped phase can be passed to
    :func:`compute_field_maps` to obtain B0 field maps.

    Input phase may be in any linear units: it is rescaled to ``[-pi, pi]``
    using the most common minimum and maximum across echoes of the first
    requested frame, unless ``phase_in_radians`` is True. NaN and infinite
    values in the phase or magnitude are taken as 0, with a warning.

    Parameters
    ----------
    phase : list[nibabel.Nifti1Image]
        Wrapped phase images, one per echo, at least two echoes. All images
        must be 3D ``(x, y, z)`` or all 4D ``(x, y, z, n_frames)``.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo, in the same order and with the same
        shape and affine as ``phase``.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo. A warning is logged if any
        echo time is below 0.1. Echoes may be given in any order: they are
        processed in ascending echo-time order and the outputs are returned
        in the order given.
    mask : nibabel.Nifti1Image or types.SimpleNamespace or None, optional
        Unwrapping mask with a trailing frame axis, ``(x, y, z, n_frames)``,
        indexed by the values in ``frames``; any object with a ``dataobj``
        attribute is accepted. Ignored when ``automask`` is True. If None and
        ``automask`` is False, every voxel is unwrapped.
    automask : bool, default True
        If True, compute an unwrapping mask for each frame from the data
        instead of using ``mask``.
    automask_dilation : int, default 3
        Number of binary dilation iterations used to grow each automask into
        its border region.
    frames : list[int] or None, optional
        Indices of the frames to process. If None, all frames are processed
        (a 3D input is treated as a single frame).
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.debug.DebugOptions, default False
        Which intermediate images to save, where, and whether to skip the
        temporal consistency step. True saves all of them to the current
        working directory and skips that step.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.

    Returns
    -------
    unwrapped_imgs : list[nibabel.Nifti1Image]
        Unwrapped phase in radians, one float32 image per echo, each of shape
        ``(x, y, z, len(frames))``, with the affine and header of
        ``phase[0]``. Voxels outside each frame's mask are 0. The frame axis
        follows the order of ``frames``.
    masks_img : nibabel.Nifti1Image
        Per-frame masks, int8, shape ``(x, y, z, len(frames))``, with the
        affine and header of ``mag[0]``. With ``automask`` the values are
        0 = outside, 1 = dilated border, 2 = core mask; otherwise 0/1.

    Raises
    ------
    ValueError
        If any input image has no affine, if the affines or shapes of the
        phase and magnitude images do not all match, if the images are not
        3D or 4D, if the number of echo times differs from the number of
        phase or magnitude images, if there are fewer than two echoes or two
        with the same echo time, if ``frames`` is empty or out of range, if the
        phase of the first requested frame has no finite values, or if
        ``phase_in_radians`` is True but the phase spans more than 2*pi.
    """
    options = DebugOptions.resolve(debug, skip=("temporal",))
    unwrapped = _unwrap_frames(
        phase,
        mag,
        tes,
        mask,
        automask,
        automask_dilation,
        frames,
        options,
        phase_in_radians,
    )

    if "temporal" not in options.skip:
        # Make a copy of the first echo data, as frames are corrected in place
        # while others still read it.
        echo_1 = unwrapped.echoes[0].copy(order="F")
        # When a frame correlates with every frame (the usual case in a
        # quiescent run), its average is this sum over all frames: add it up
        # once rather than once per frame.
        echo_1_sum = sum_frames(echo_1)

        def check_frame(t: int, frame_idx: int) -> None:
            corrected = check_temporal_consistency_corr(
                unwrapped.frame(t),
                echo_1,
                unwrapped.tes,
                unwrapped.mag,
                t,
                frame_idx,
                unwrapped.masks[..., t],
                echo_1_sum=echo_1_sum,
            )
            for i, echo in enumerate(unwrapped.echoes):
                echo[..., t] = corrected[..., i]

        with Stage("Checking consistency", len(unwrapped.frames)) as stage:
            run_executor(
                ncpus=thread_count(),
                fn=check_frame,
                iterator=enumerate(unwrapped.frames),
                post_fn=lambda _idx, _result: stage.step(),
            )

    # one 4D image per echo, in the caller's order
    grid = unwrapped.grid
    echoes = [unwrapped.echoes[i] for i in unwrapped.given_order]
    debug_writer = DebugWriter(options, grid)
    for i_echo, echo in enumerate(echoes):
        debug_writer.save("unwrapped", echo, i_echo)
    unwrapped_imgs = [
        nib.Nifti1Image(echo, grid.affine, grid.header) for echo in echoes
    ]
    for img in unwrapped_imgs:
        _store_as_float(img)
    mag_grid = unwrapped.mag[unwrapped.given_order[0]]
    masks_img = nib.Nifti1Image(unwrapped.masks, mag_grid.affine, mag_grid.header)
    # not in the data type of the magnitude, which can take 8 bytes per voxel
    masks_img.set_data_dtype(np.uint8)
    return unwrapped_imgs, masks_img


@limits_cpus(default=4)
def compute_field_maps(
    unwrapped: list[nib.Nifti1Image],
    masks: nib.Nifti1Image,
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    n_cpus: int | None = None,
    filtering: bool = True,
    border_fwhm: float = 4.0,
) -> nib.Nifti1Image:
    """Compute native-space B0 field maps from unwrapped phase.

    For each frame, the field map is the slope of a magnitude-weighted,
    through-origin linear fit of unwrapped phase against echo time,
    converted to Hz. The field maps are then denoised with
    :func:`svd_filtering` using ``masks``, with the smoothing kernel sized
    from the voxel size along the first axis of ``unwrapped[0]``. Frames are
    processed in a thread pool.

    Parameters
    ----------
    unwrapped : list[nibabel.Nifti1Image]
        Unwrapped phase in radians, one 4D image of shape
        ``(x, y, z, n_frames)`` per echo, in the same order as ``mag`` and
        ``tes``. Typically the first output of :func:`unwrap_phases`.
    masks : nibabel.Nifti1Image
        Per-frame masks of shape ``(x, y, z, n_frames)``, either binary or
        with values 0 = outside, 1 = border, 2 = core as returned by
        :func:`unwrap_phases`.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one 4D image per echo, used as regression weights.
        Frame ``i`` of the output uses frame ``i`` of these images.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int, default 10
        Number of SVD components kept in the global denoising stage.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    filtering : bool, default True
        Whether to denoise the field maps. If False, ``border_filt`` and
        ``svd_filt`` are not used.
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.

    Returns
    -------
    nibabel.Nifti1Image
        Field maps in Hz, float32, shape ``(x, y, z, n_frames)``, with the
        affine and header of ``unwrapped[0]``.

    Raises
    ------
    ValueError
        If ``unwrapped``, ``mag`` and ``tes`` differ in length, if ``masks``
        is not 4D with the spatial shape and frame count of ``unwrapped``, if
        ``border_filt`` or ``svd_filt`` is less than 1, or if ``border_fwhm``
        is negative.
    """
    return _fit_unwrapped(
        unwrapped,
        masks,
        mag,
        tes,
        border_filt,
        svd_filt,
        filtering,
        border_fwhm,
        mag_frames=None,
    )


def _fit_unwrapped(
    unwrapped: list[nib.Nifti1Image],
    masks: nib.Nifti1Image,
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    border_filt: tuple[int, int],
    svd_filt: int,
    filtering: bool,
    border_fwhm: float,
    mag_frames: list[int] | None,
) -> nib.Nifti1Image:
    """Do the work of :func:`compute_field_maps`.

    ``mag_frames`` says which frame of ``mag`` belongs to each frame of
    ``unwrapped``; None stands for the same one.
    """
    _check_filter_settings(border_filt, svd_filt, border_fwhm)
    if len(unwrapped) != len(mag) or len(unwrapped) != len(tes):
        raise ValueError(
            "Number of unwrapped phase images, magnitude images, and echo "
            "times must all match."
        )

    tes = np.array(tes, dtype=np.float32)

    # float32 data in memory is used as it is, without a copy
    echoes = [np.asarray(u.dataobj, dtype=np.float32) for u in unwrapped]
    new_masks = np.asarray(masks.dataobj, dtype=np.int8)
    shape = echoes[0].shape

    if len(shape) != 4 or new_masks.shape != shape:
        raise ValueError(
            "masks must have shape (x, y, z, n_frames) matching the spatial "
            "dimensions and frame count of the unwrapped data; got masks shape "
            f"{new_masks.shape} and expected {shape}."
        )

    field_maps = np.zeros(shape, dtype=np.float32, order="F")
    tes_mat = tes[:, np.newaxis]

    def fit_frame(t: int) -> npt.NDArray[np.floating[Any]]:
        frame = np.stack([echo[..., t] for echo in echoes], axis=-1)
        mag_frame = t if mag_frames is None else mag_frames[t]
        return compute_field_map(frame, mag, len(tes), tes_mat, mag_frame)

    _fill_field_maps(field_maps, fit_frame)
    # read from a file, they are not needed again: make room for the filters
    echoes.clear()

    return _finish_field_maps(
        field_maps,
        new_masks,
        unwrapped[0],
        border_filt,
        svd_filt,
        filtering,
        border_fwhm,
    )


def _fill_field_maps(
    field_maps: npt.NDArray[np.float32],
    fit_frame: Callable[[int], npt.NDArray[np.floating[Any]]],
) -> None:
    """Fit the field map of every frame, in parallel.

    Parameters
    ----------
    field_maps : numpy.ndarray
        Where to put the field maps, shape ``(x, y, z, frame)``. Frame ``t`` is
        written after ``fit_frame(t)`` has returned.
    fit_frame : Callable
        Returns the field map of a frame, given its position in ``field_maps``.
    """

    def store(t: int, field_map: npt.NDArray[np.floating[Any]]) -> None:
        field_maps[..., t] = field_map
        stage.step()

    n_frames = field_maps.shape[-1]
    with Stage("Computing field maps", n_frames) as stage:
        run_executor(
            ncpus=thread_count(),
            fn=fit_frame,
            iterator=((t,) for t in range(n_frames)),
            post_fn=store,
        )


def _finish_field_maps(
    field_maps: npt.NDArray[np.float32],
    masks: npt.NDArray[np.int8],
    grid: nib.Nifti1Image,
    border_filt: tuple[int, int],
    svd_filt: int,
    filtering: bool,
    border_fwhm: float,
) -> nib.Nifti1Image:
    """Filter field maps in place, if asked to, and make an image of them.

    ``grid`` is the image whose affine and header the result gets; the other
    parameters are those of :func:`compute_field_maps`.
    """
    # border-aware + global SVD filtering of the field maps
    if filtering:
        with Stage("Filtering field maps"):
            svd_filtering(
                field_maps,
                masks,
                grid.header.get_zooms()[0],
                field_maps.shape[-1],
                border_filt,
                svd_filt,
                border_fwhm,
            )
    result = nib.Nifti1Image(field_maps, grid.affine, grid.header)
    _store_as_float(result)
    return result


def _correct_and_fit(
    unwrapped: _UnwrappedPhase, temporal: bool
) -> npt.NDArray[np.float32]:
    """Compute field maps straight from unwrapped phase, reusing its memory.

    Gives what the temporal-consistency check of :func:`unwrap_phases` followed
    by the fit of :func:`compute_field_maps` gives, but keeps no corrected
    phase. All a frame needs of the other frames is their first echo as it was
    unwrapped, so that one is left alone, and the field map of each frame
    replaces its last echo.

    Parameters
    ----------
    unwrapped : _UnwrappedPhase
        Unwrapped phase of at least two echoes. Its echoes are taken out: only
        the returned array is left of them.
    temporal : bool
        Whether to run the temporal-consistency check.

    Returns
    -------
    numpy.ndarray
        Unfiltered field maps in Hz, float32, shape ``(x, y, z, frame)``.
    """
    echo_1, field_maps = unwrapped.echoes[0], unwrapped.echoes[-1]
    echo_1_sum = sum_frames(echo_1) if temporal else None
    # fit the echoes in the caller's order, which the last bits depend on
    order = unwrapped.given_order
    mag = [unwrapped.mag[i] for i in order]
    tes_mat = unwrapped.tes[order].astype(np.float32)[:, np.newaxis]

    def fit_frame(t: int) -> npt.NDArray[np.floating[Any]]:
        frame, frame_idx = unwrapped.frame(t), unwrapped.frames[t]
        if temporal:
            frame = check_temporal_consistency_corr(
                frame,
                echo_1,
                unwrapped.tes,
                unwrapped.mag,
                t,
                frame_idx,
                unwrapped.masks[..., t],
                echo_1_sum=echo_1_sum,
            )
        return compute_field_map(frame[..., order], mag, len(order), tes_mat, frame_idx)

    _fill_field_maps(field_maps, fit_frame)
    unwrapped.echoes.clear()
    return field_maps


@limits_cpus(default=4)
def unwrap_and_compute_field_maps(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None = None,
    automask: bool = True,
    automask_dilation: int = 3,
    border_size: int = 5,
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    frames: list[int] | None = None,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
    border_fwhm: float = 4.0,
) -> nib.Nifti1Image:
    """Unwrap multi-echo phase and compute native-space field maps.

    Gives the same result as passing the outputs of :func:`unwrap_phases` to
    :func:`compute_field_maps`, with less memory: apart from the inputs, at its
    peak it holds one float32 series per echo and the masks. Saving the
    ``"unwrapped"`` images of ``debug`` takes about as much as the two
    functions.

    Parameters
    ----------
    phase : list[nibabel.Nifti1Image]
        Wrapped phase images, one per echo, at least two echoes. All images
        must be 3D ``(x, y, z)`` or all 4D ``(x, y, z, n_frames)``; a 3D image
        is treated as a single frame.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo, in the same order and with the same
        shape and affine as ``phase``. The magnitude frames selected by
        ``frames`` weight the field-map fit for the matching phase frames.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo, in any order.
    mask : nibabel.Nifti1Image or types.SimpleNamespace or None, optional
        Unwrapping mask of shape ``(x, y, z, n_frames)``. Ignored when
        ``automask`` is True. See :func:`unwrap_phases`.
    automask : bool, default True
        If True, compute an unwrapping mask for each frame from the data.
    automask_dilation : int, default 3
        Number of binary dilation iterations used to grow each automask into
        its border region.
    border_size : int, default 5
        Unused; accepted for backwards compatibility.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int, default 10
        Number of SVD components kept in the global denoising stage.
    frames : list[int] or None, optional
        Indices of the frames to process. If None, all frames are processed.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.debug.DebugOptions, default False
        Which intermediate images to save, where, and which stages to skip.
        True saves all of them to the current working directory and skips the
        temporal consistency step.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.

    Returns
    -------
    nibabel.Nifti1Image
        Field maps in Hz, float32, shape ``(x, y, z, len(frames))``; output
        frame ``i`` corresponds to input frame ``frames[i]``.

    See Also
    --------
    unwrap_phases : Phase unwrapping stage.
    compute_field_maps : Field map fitting and SVD filtering stage.
    """
    del border_size  # accepted for back-compat; not consumed by either stage
    _check_filter_settings(border_filt, svd_filt, border_fwhm)
    debug = DebugOptions.resolve(debug, skip=("temporal",))
    n_phase = len(phase)
    with _decompressed_inputs([*phase, *mag], thread_count()) as imgs:
        phase, mag = imgs[:n_phase], imgs[n_phase:]
        if "unwrapped" not in debug.save:
            unwrapped = _unwrap_frames(
                phase,
                mag,
                tes,
                mask,
                automask,
                automask_dilation,
                frames,
                debug,
                phase_in_radians,
            )
            return _finish_field_maps(
                _correct_and_fit(unwrapped, "temporal" not in debug.skip),
                unwrapped.masks,
                unwrapped.grid,
                border_filt,
                svd_filt,
                "filtering" not in debug.skip,
                border_fwhm,
            )

        # the corrected phase is to be saved, so all of it has to be kept
        unwrapped_imgs, masks_img = unwrap_phases(
            phase,
            mag,
            tes,
            mask=mask,
            automask=automask,
            automask_dilation=automask_dilation,
            frames=frames,
            n_cpus=n_cpus,
            debug=debug,
            phase_in_radians=phase_in_radians,
        )
        return _fit_unwrapped(
            unwrapped_imgs,
            masks_img,
            _as_series(mag),
            tes,
            border_filt,
            svd_filt,
            "filtering" not in debug.skip,
            border_fwhm,
            mag_frames=frames,
        )

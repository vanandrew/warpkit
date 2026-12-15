"""Multi-echo phase unwrapping and field map estimation for MEDIC.

This module unwraps multi-echo EPI phase frame by frame with ROMEO (via the
compiled ``warpkit._core`` bindings), removes the per-voxel phase offset
with MCPC-3D-S, enforces temporal consistency across frames, and fits
per-frame B0 field maps in Hz from the unwrapped phase. The main entry points
are :func:`unwrap_phases`, :func:`compute_field_maps` and
:func:`unwrap_and_compute_field_maps`.
"""

import gzip
import logging
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
from nibabel.arrayproxy import ArrayProxy
from scipy.ndimage import gaussian_filter, generate_binary_structure
from scipy.stats import mode
from skimage.filters import threshold_otsu  # type: ignore

from ._core import (
    phase_slopes,
    romeo_unwrap3d,
    romeo_unwrap4d,
    romeo_unwrap_echoes,
    romeo_voxelquality,
    sum_frames,
    temporal_consistency,
    wrap_phase,
)
from .concurrency import run_executor
from .model import weighted_regression
from .utilities import (
    _binary_dilation,
    _binary_erosion,
    _brain_mask_base,
    _finish_brain_mask,
    create_brain_mask,
    fill_holes,
    get_largest_connected_component,
    rescale_phase,
)

# Candidate global 2*pi branches scanned by the intercept selector. One wrap is
# 1/dTE Hz of global field (~59 Hz for a 17 ms echo spacing), and ROMEO's
# ``correct_global`` already pins |median field| below 1/(2*dTE), so +/-1 covers
# everything reachable in practice.
BRANCH_CANDIDATES = (-1, 0, 1)


def reject_outliers(data, m=2.0):
    """Remove outliers from an array using a median-absolute-deviation test.

    Parameters
    ----------
    data : numpy.ndarray
        1D array of values to filter.
    m : float, default 2.0
        Cutoff, in units of the median absolute deviation from the median.
        Elements whose absolute deviation from the median is at least ``m``
        times the median absolute deviation are removed.

    Returns
    -------
    numpy.ndarray
        The elements of ``data`` that are not outliers, in their original
        order. If the median absolute deviation is zero, every element is kept
        (for ``m > 0``).
    """
    d = np.abs(data - np.median(data))
    mdev = np.median(d)
    s = d / mdev if mdev else np.zeros(len(d))
    return data[s < m]


def get_dual_echo_fieldmap(phases, tes, mags, mask):
    """Unwrap multi-echo phase and compute a field map from the first two echoes.

    All echoes are unwrapped jointly with ``romeo_unwrap4d`` (ROMEO weights,
    global correction on, a single seed, no region merging or correction).
    The field map is the difference between the unwrapped phase of echo 1
    and echo 0 divided by their echo-time difference.

    Parameters
    ----------
    phases : numpy.ndarray
        Wrapped phase in radians, shape ``(x, y, z, echo)``, float32.
    tes : numpy.ndarray
        Echo times in milliseconds, one per echo, float32.
    mags : numpy.ndarray
        Magnitude images, shape ``(x, y, z, echo)``, float32. Used as ROMEO
        weights.
    mask : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``.

    Returns
    -------
    fieldmap : numpy.ndarray
        Field map in Hz, shape ``(x, y, z)``.
    unwrapped_phases : numpy.ndarray
        Unwrapped phase in radians, shape ``(x, y, z, echo)``.
    """
    # unwrap the phases
    unwrapped_phases = romeo_unwrap4d(
        phase=phases,
        tes=tes,
        weights="romeo",
        mag=mags,
        mask=mask,
        correct_global=True,
        maxseeds=1,
        merge_regions=False,
        correct_regions=False,
    )

    phase_diff = unwrapped_phases[..., 1] - unwrapped_phases[..., 0]
    fieldmap = (1000 / (2 * np.pi)) * phase_diff / (tes[1] - tes[0])
    return fieldmap, unwrapped_phases


def _evaluate_branch(
    n_wraps: int,
    unwrapped_diff: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    mag0: npt.NDArray[np.float32],
    mag1: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
    score_mask: npt.NDArray[np.bool_],
    mags: npt.NDArray[np.float32] | None = None,
):
    """Evaluate one candidate global 2*pi branch of the phase difference.

    The unwrapped phase difference is shifted by ``2*pi*n_wraps``, the
    MCPC-3D-S phase offset implied by the shifted difference is removed from
    both echoes, the two echoes are re-unwrapped with
    :func:`get_dual_echo_fieldmap`, and a line through the two unwrapped
    echoes is extrapolated to TE = 0 in every voxel of ``score_mask``. The
    score is the absolute value of the median of those intercepts.

    Parameters
    ----------
    n_wraps : int
        Number of 2*pi wraps to add to ``unwrapped_diff``.
    unwrapped_diff : numpy.ndarray
        Unwrapped phase difference ``phase1 - phase0`` in radians, shape
        ``(x, y, z)``.
    phase0 : numpy.ndarray
        Wrapped phase of the first echo in radians, shape ``(x, y, z)``.
    phase1 : numpy.ndarray
        Wrapped phase of the second echo in radians, shape ``(x, y, z)``.
    mag0 : numpy.ndarray
        Magnitude of the first echo, shape ``(x, y, z)``.
    mag1 : numpy.ndarray
        Magnitude of the second echo, shape ``(x, y, z)``.
    te0 : numpy.float32 or float
        Echo time of the first echo in milliseconds.
    te1 : numpy.float32 or float
        Echo time of the second echo in milliseconds.
    mask : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``.
    score_mask : numpy.ndarray
        Boolean mask of voxels used to compute the intercept score, shape
        ``(x, y, z)``.
    mags : numpy.ndarray or None, default None
        ``mag0`` and ``mag1`` stacked along a last axis as float32, shape
        ``(x, y, z, 2)``. Every candidate uses the same stack, so
        :func:`_select_branch` builds it once; if None it is built here.

    Returns
    -------
    intercept : float
        Absolute median TE = 0 intercept in radians over ``score_mask``. A
        value near zero means the echoes are proportional to TE. ``inf`` if
        ``score_mask`` is empty.
    offset : numpy.ndarray
        Phase offset in radians implied by this branch, shape ``(x, y, z)``.
    fieldmap : numpy.ndarray
        Dual-echo field map in Hz implied by this branch, shape ``(x, y, z)``.
    unwrapped_phases : numpy.ndarray
        Dual-echo unwrapped phase in radians implied by this branch, shape
        ``(x, y, z, 2)``.
    """
    # Shifting the unwrapped phase difference by 2*pi*n_wraps moves the
    # MCPC-3D-S phase offset by wrap(2*pi*n_wraps*te0/dTE). That lands as the
    # same additive constant on every echo, so the echoes no longer extrapolate
    # back through zero at TE=0. The intercept of a line through the two echoes
    # measures that constant directly: the right branch gives ~0, a wrong
    # branch gives roughly one _branch_intercept_step. The median over
    # score_mask is used because the error is a single global constant, not a
    # per-voxel effect.
    shifted = unwrapped_diff + 2 * np.pi * n_wraps
    offset = wrap_phase(phase0 - ((te0 * shifted) / (te1 - te0)))
    proposed_phases = (
        np.stack([phase0, phase1], axis=-1) - offset[..., np.newaxis]
    ).astype(np.float32)
    if mags is None:
        mags = np.stack([mag0, mag1], axis=-1).astype(np.float32)
    fieldmap, unwrapped_phases = get_dual_echo_fieldmap(
        proposed_phases, np.array([te0, te1], dtype=np.float32), mags, mask
    )
    y0 = unwrapped_phases[score_mask, 0].astype(np.float64)
    y1 = unwrapped_phases[score_mask, 1].astype(np.float64)
    if y0.size == 0:
        return float("inf"), offset, fieldmap, unwrapped_phases
    slope = (y1 - y0) / (float(te1) - float(te0))
    intercept = float(abs(np.median(y0 - slope * float(te0))))
    return intercept, offset, fieldmap, unwrapped_phases


def _weighted_median(values: npt.NDArray, weights: npt.NDArray) -> float:
    """Compute the weighted median of an array.

    Parameters
    ----------
    values : numpy.ndarray
        1D array of values.
    weights : numpy.ndarray
        1D array of non-negative weights, same length as ``values``.

    Returns
    -------
    float
        The smallest element of ``values`` at which the cumulative weight
        (in ascending order of ``values``) reaches half the total weight. If
        the total weight is not positive, the unweighted median of
        ``values``.
    """
    # A median, not a mean or an M-estimator: the field distribution over the
    # brain is wide (~2 wraps) and right-skewed, and the 1/(2*dTE) threshold
    # this feeds sits inside its bulk (between the 50th and 75th percentiles),
    # so "is most of the brain within half a wrap of zero" is a question about
    # the 50% point. Mean-like estimators read ~2 Hz higher and push toward the
    # boundary (a Huber M-estimator cut the worst-case margin from 1.5 Hz to
    # 0.05 Hz). Not an argmax/mode either: field distributions are often
    # bimodal and a near-tie flips frame to frame, whereas a median moves
    # smoothly (a half-sample mode was tried and reverted for that reason).
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    if cumulative[-1] <= 0:
        return float(np.median(values))
    return float(values[np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def _branch_intercept_step(te0: np.float32 | float, te1: np.float32 | float) -> float:
    """Compute the TE = 0 intercept introduced by one wrap of branch error.

    Parameters
    ----------
    te0 : numpy.float32 or float
        Echo time of the first echo in milliseconds.
    te1 : numpy.float32 or float
        Echo time of the second echo in milliseconds.

    Returns
    -------
    float
        ``|wrap(2*pi*te0/(te1 - te0))|`` in radians, in ``[0, pi]``. Zero when
        ``te1 <= te0`` or when ``te0/(te1 - te0)`` is an integer, in which
        case all candidate branches give the same phase offset.
    """
    # Candidate branches are spaced exactly this far apart in intercept, so it
    # is the natural scale for "this branch does not fit". It depends only on
    # the echo times. When te0/dTE is an integer the branch does not move the
    # phase offset at all, so the candidates are indistinguishable (and the
    # choice cannot affect the output either).
    dte = float(te1) - float(te0)
    if dte <= 0:
        return 0.0
    # wrapped with plain float arithmetic (as wrap_phase does), which gives
    # the same bits on every platform, unlike numpy's complex exp and angle
    step = 2 * np.pi * float(te0) / dte
    return abs(step - 2 * np.pi * round(step / (2 * np.pi)))


def _select_branch(
    unwrapped_diff: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    mag0: npt.NDArray[np.float32],
    mag1: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
    score_mask: npt.NDArray[np.bool_],
    evaluated_out: dict | None = None,
) -> tuple[int, dict[int, float]]:
    """Select the global 2*pi branch of the unwrapped phase difference.

    Each candidate in ``BRANCH_CANDIDATES`` is scored with
    :func:`_evaluate_branch`. Candidates whose intercept score is below half
    of a calibration scale (the smaller of the largest observed score and
    :func:`_branch_intercept_step`) are considered consistent with the data.
    If exactly one candidate is consistent it is selected. If several are,
    the one whose field map has the smallest absolute ``mag1**2``-weighted
    median over ``score_mask`` is selected. If none are, or if the
    calibration scale is not a positive finite number, 0 is returned.

    Parameters
    ----------
    unwrapped_diff : numpy.ndarray
        Unwrapped phase difference ``phase1 - phase0`` in radians, shape
        ``(x, y, z)``.
    phase0 : numpy.ndarray
        Wrapped phase of the first echo in radians, shape ``(x, y, z)``.
    phase1 : numpy.ndarray
        Wrapped phase of the second echo in radians, shape ``(x, y, z)``.
    mag0 : numpy.ndarray
        Magnitude of the first echo, shape ``(x, y, z)``.
    mag1 : numpy.ndarray
        Magnitude of the second echo, shape ``(x, y, z)``. Its square is used
        as the weight when breaking ties.
    te0 : numpy.float32 or float
        Echo time of the first echo in milliseconds.
    te1 : numpy.float32 or float
        Echo time of the second echo in milliseconds.
    mask : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``.
    score_mask : numpy.ndarray
        Boolean mask of voxels used for scoring and tie-breaking, shape
        ``(x, y, z)``.
    evaluated_out : dict or None, default None
        If given, filled with the :func:`_evaluate_branch` result of every
        candidate, keyed by number of wraps, so the caller can reuse the
        selected one's phase offset and unwrapped echoes.

    Returns
    -------
    n_wraps : int
        Selected number of 2*pi wraps to add to ``unwrapped_diff``.
    scores : dict[int, float]
        Intercept score in radians for every candidate branch, keyed by
        number of wraps.
    """
    # Two stages:
    # 1. Consistency. A branch carrying a leftover intercept is not a valid
    #    explanation of the data, so discard it. If exactly one candidate
    #    survives it is the answer, whatever its field looks like. If none
    #    survives, return 0 -- a failed fit is not evidence for any branch.
    # 2. Prior, only to break a tie. Depending on te0/dTE several branches can
    #    be exactly through-origin; no statistic computed from the phase can
    #    separate them. Among the survivors, take the smallest weighted-median
    #    field. This is the same prior correct_global applies, but on a better
    #    conditioned statistic (mag1**2-weighted, eroded brain mask, on the
    #    field itself rather than an unweighted median of rounded wrap counts
    #    over a dilated mask); correct_global's ballot becomes unstable and
    #    flips frame to frame when the global field sits near 1/(2*dTE).
    #    The prior is consulted only between branches that already fit, so it
    #    can never select something the data contradicts.
    # The tie-break weight is the second echo's magnitude because the field
    # comes from phase1 - phase0, whose noise is dominated by the weaker echo;
    # weighting on mag0 lets fast-T2* voxels (air-tissue interfaces) carry full
    # weight. Over 29 runs the estimator's between-subject offset spread was
    # 0.43 Hz under mag1**2 vs 0.99 Hz under mag0**2. On ds006131 sub-20828
    # (field 17.7 Hz, 2.5 Hz under the half-wrap boundary) correct_global
    # flipped 19 of 243 frames by a full wrap; the tie-break fixes all 19 and
    # leaves the other 224 untouched.
    mags = np.stack([mag0, mag1], axis=-1).astype(np.float32)
    evaluated = {
        n: _evaluate_branch(
            n,
            unwrapped_diff,
            phase0,
            phase1,
            mag0,
            mag1,
            te0,
            te1,
            mask,
            score_mask,
            mags=mags,
        )
        for n in BRANCH_CANDIDATES
    }
    if evaluated_out is not None:
        evaluated_out.update(evaluated)
    scores = {n: e[0] for n, e in evaluated.items()}
    # Calibrate "how big is a wrong branch" two ways and take the stricter.
    # The analytic scale depends only on the TEs, so it still calibrates when
    # every candidate happens to fit; the observed scale stays honest when
    # ROMEO absorbs part of the intercept into its own 2*pi steps and the real
    # penalty comes out smaller than theory predicts. Taking the minimum makes
    # the consistency test harder to pass, which biases toward doing nothing.
    step = _branch_intercept_step(te0, te1)
    if step <= 0:
        # te0/dTE is an integer: the branch does not move the phase offset, so
        # every candidate returns the same result and there is nothing to pick.
        return 0, scores
    scale = min(max(scores.values()), step)
    if not np.isfinite(scale) or scale <= 0:
        return 0, scores
    # Nearest-neighbour on the lattice: candidate intercepts sit at 0 or at one
    # ``scale``, so the boundary is the midpoint. Not a tuned threshold -- the
    # two clusters are separated by 6-9 orders of magnitude on measured data, so
    # any boundary strictly inside (0, scale) gives the same answer. The
    # midpoint is simply the one that needs no justifying, and it keeps a branch
    # that is most of a wrap out from ever counting as a fit.
    cutoff = scale / 2
    consistent = [n for n, s in scores.items() if s < cutoff]
    if not consistent:
        # nothing fits; a failed fit is not evidence for any branch
        return 0, scores
    if len(consistent) == 1:
        return consistent[0], scores
    # Tie: every survivor explains the phase equally well, so fall back to the
    # prior and take the one closest to zero global field.
    weights = np.square(mag1[score_mask].astype(np.float64))
    fields = {
        n: _weighted_median(evaluated[n][2][score_mask].astype(np.float64), weights)
        for n in consistent
    }
    return min(consistent, key=lambda n: abs(fields[n])), scores


def mcpc_3d_s(
    mag0: npt.NDArray[np.float32],
    mag1: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
    voxel_mask: npt.NDArray[np.bool_] | None = None,
):
    """Estimate the per-voxel phase offset with MCPC-3D-S.

    The complex phase difference between the two echoes is unwrapped in 3D
    with ROMEO (magnitude-weighted, global correction on). The global 2*pi
    branch of the unwrapped difference is then chosen with
    :func:`_select_branch`, scored over a brain mask computed from ``mag0``
    and eroded by two voxels. The phase offset is the first-echo phase
    extrapolated back to TE = 0 using the unwrapped difference, wrapped to
    ``[-pi, pi]``.

    Parameters
    ----------
    mag0 : numpy.ndarray
        Magnitude of the first echo, shape ``(x, y, z)``.
    mag1 : numpy.ndarray
        Magnitude of the second echo, shape ``(x, y, z)``.
    phase0 : numpy.ndarray
        Wrapped phase of the first echo in radians, shape ``(x, y, z)``.
    phase1 : numpy.ndarray
        Wrapped phase of the second echo in radians, shape ``(x, y, z)``.
    te0 : numpy.float32 or float
        Echo time of the first echo in milliseconds.
    te1 : numpy.float32 or float
        Echo time of the second echo in milliseconds.
    mask : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``.
    voxel_mask : numpy.ndarray or None, default None
        Brain mask used to score the branch candidates, shape ``(x, y, z)``.
        If None, it is computed as ``create_brain_mask(mag0, -2)``.

    Returns
    -------
    phase_offset : numpy.ndarray
        Phase offset in radians, in ``[-pi, pi]``, shape ``(x, y, z)``.
    unwrapped_diff : numpy.ndarray
        Unwrapped phase difference ``phase1 - phase0`` in radians after branch
        selection, shape ``(x, y, z)``.
    """
    phase_offset, unwrapped_diff, _ = _mcpc_3d_s(
        mag0, mag1, phase0, phase1, te0, te1, mask, voxel_mask
    )
    return phase_offset, unwrapped_diff


def _mcpc_3d_s(
    mag0: npt.NDArray[np.float32],
    mag1: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
    voxel_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray[np.float32]]:
    """Run :func:`mcpc_3d_s` and also return the selected branch's unwrap.

    Parameters are those of :func:`mcpc_3d_s`.

    Returns
    -------
    phase_offset : numpy.ndarray
        Phase offset in radians, in ``[-pi, pi]``, shape ``(x, y, z)``.
    unwrapped_diff : numpy.ndarray
        Unwrapped phase difference ``phase1 - phase0`` in radians after branch
        selection, shape ``(x, y, z)``.
    unwrapped_pair : numpy.ndarray
        ``romeo_unwrap4d`` of ``phase0`` and ``phase1`` with ``phase_offset``
        removed (mask ``mask``, magnitude ``mag0``), shape ``(x, y, z, 2)``.
        Branch selection computed it for every candidate; it is what
        unwrapping the first two offset-corrected echoes would give.
    """
    # the phase and magnitude of mag0 * mag1 * exp(1j * (phase1 - phase0)),
    # without complex numbers: numpy's complex exp and angle come from the
    # platform's maths library, so their last bits (and MEDIC's output with
    # them) differed between platforms. Where mag0 * mag1 is 0 the angle of
    # the complex product was 0 or pi; the phase difference is kept instead
    mag_diff = mag0 * mag1
    phase_diff = wrap_phase(phase1 - phase0)
    unwrapped_diff = romeo_unwrap3d(
        phase=phase_diff,
        weights="romeo",
        mag=mag_diff,
        mask=mask,
        correct_global=True,
    )
    if voxel_mask is None:
        voxel_mask = _finish_brain_mask(_brain_mask_base(mag0), -2)

    evaluated: dict = {}
    n_wraps, scores = _select_branch(
        unwrapped_diff,
        phase0,
        phase1,
        mag0,
        mag1,
        te0,
        te1,
        mask,
        voxel_mask,
        evaluated_out=evaluated,
    )
    logging.info(
        "branch selection: n=%+d (intercepts=%s)",
        n_wraps,
        {n: f"{s_:.4e}" for n, s_ in scores.items()},
    )

    # _evaluate_branch computed the selected branch's phase offset (from
    # unwrapped_diff + 2*pi*n_wraps, the same expression as below) and its
    # dual-echo unwrap; reuse both
    _, phase_offset, _, unwrapped_pair = evaluated[n_wraps]
    unwrapped_diff = unwrapped_diff + 2 * np.pi * n_wraps
    return phase_offset, unwrapped_diff, unwrapped_pair


def unwrap_phase(
    phase_data: npt.NDArray[np.float32],
    mag_data: npt.NDArray[np.float32],
    tes: npt.NDArray[np.float32],
    mask_data: npt.NDArray[np.bool_],
    automask: bool = True,
    automask_dilation: int = 3,
    idx: int | None = None,
    debug: bool = False,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]]:
    """Unwrap the phase of a single frame of multi-echo EPI data.

    The per-voxel phase offset is estimated from the first two echoes with
    :func:`mcpc_3d_s` and subtracted from every echo. All echoes are then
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
    debug : bool, default False
        If True, write the phase offset and the unwrapped phase difference to
        ``phase_offset{idx}.nii`` and ``ud{idx}.nii`` in the current working
        directory. Requires the module-level ``affine`` and ``header`` globals
        that :func:`unwrap_phases` sets when called with ``debug=True``.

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
        logging.info(f"Processing frame: {idx}")

    # the brain mask of the shortest echo is used up to three times below;
    # the morphology behind it is the costly part, so build it once
    echo_idx = int(np.argmin(tes))
    brain_mask_base = _brain_mask_base(mag_data[..., echo_idx])

    # if automask is True, generate a mask for the frame, instead of using mask_data
    if automask:
        # the magnitude/otsu base mask can occasionally be too aggressive, and
        # the voxel quality mask picks up extra non-brain voxels but is noisy,
        # so the two masks are combined
        vq = romeo_voxelquality(
            phase_data, tes, np.ones(shape=mag_data.shape, dtype=np.float32)
        )

        vq_mask = vq > threshold_otsu(vq)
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
        mask_data_select = combined_mask.astype(np.int8) + combined_mask_dilated.astype(
            np.int8
        )

        # let mask_data be the dilated version
        mask_data = mask_data_select > 0

    # Do MCPC-3D-S algo to compute phase offset
    phase_offset, unwrapped_diff, unwrapped_pair = _mcpc_3d_s(
        mag_data[..., 0],
        mag_data[..., 1],
        phase_data[..., 0],
        phase_data[..., 1],
        tes[0],
        tes[1],
        mask_data,
        # mcpc_3d_s scores branches over the eroded brain mask of echo 0; reuse
        # the shared base when echo 0 is the shortest echo
        voxel_mask=_finish_brain_mask(brain_mask_base, -2) if echo_idx == 0 else None,
    )
    if debug:
        global affine
        global header
        nib.Nifti1Image(phase_offset, affine, header).to_filename(
            f"phase_offset{idx}.nii"
        )
        nib.Nifti1Image(unwrapped_diff, affine, header).to_filename(f"ud{idx}.nii")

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

    # set final mask to return
    final_mask = mask_data_select if automask else mask_data.astype(np.int8)  # type: ignore

    # return the unwrapped data
    return unwrapped, final_mask


def _regression_precision(
    weights: npt.NDArray, x: npt.NDArray, y: npt.NDArray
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
    unwrapped_data: npt.NDArray,
    unwrapped_echo_1: npt.NDArray,
    tes,
    mag: list[nib.Nifti1Image],
    t,
    frame_idx,
    masks: npt.NDArray,
    threshold: float = 0.98,
    echo_1_frames: npt.NDArray | None = None,
    echo_1_sum: npt.NDArray | None = None,
):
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
    unwrapped_data : numpy.ndarray
        Unwrapped phase in radians, shape ``(x, y, z, echo, frame)``.
        Frame ``t`` is corrected in place.
    unwrapped_echo_1 : numpy.ndarray
        Unwrapped first-echo phase in radians for all frames, shape
        ``(x, y, z, frame)``. Used as the reference for the correlation and
        the voxelwise average; not modified. Pass it Fortran-ordered (as
        :func:`numpy.asfortranarray` makes it) when calling this for many
        frames: any other layout is copied on every call.
    tes : numpy.ndarray
        Echo times in milliseconds, one per echo.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one 4D image per echo, in the same order as
        ``tes``.
    t : int
        Index of the frame to correct along the frame axis of
        ``unwrapped_data``, ``unwrapped_echo_1`` and ``masks``.
    frame_idx : int
        Index of the same frame along the frame axis of the ``mag`` images.
    masks : numpy.ndarray
        Per-frame masks, shape ``(x, y, z, frame)``. Voxels with a value
        greater than 0 in frame ``t`` are corrected.
    threshold : float, default 0.98
        Minimum correlation with frame ``t`` for a frame to contribute to the
        voxelwise average.
    echo_1_frames : numpy.ndarray or None, default None
        Ignored. Accepted for backwards compatibility: it was a frame-major
        copy of ``unwrapped_echo_1`` that sped up the voxelwise average.
    echo_1_sum : numpy.ndarray or None, default None
        ``warpkit._core.sum_frames(unwrapped_echo_1)``, shape ``(x, y, z)``.
        Optional: when every frame correlates with frame ``t``, the voxelwise
        average is taken from it instead of adding up every frame again,
        with the same result. Compute it once when calling this for many
        frames.
    """
    del echo_1_frames  # accepted for backwards compatibility; no longer needed
    logging.info(f"Computing temporal consistency check for frame: {t}")

    # generate brain mask (with 1 voxel erosion)
    echo_idx = np.argmin(tes)
    mag_shortest = mag[echo_idx].dataobj[..., frame_idx]
    brain_mask = create_brain_mask(mag_shortest, -1)

    # weights for the regression through the earlier echoes
    weights = np.stack([m.dataobj[..., frame_idx] for m in mag], axis=-1)
    tes = np.asarray(tes)
    frame = unwrapped_data[..., t]
    unwrapped_data[..., t] = temporal_consistency(
        frame,
        unwrapped_echo_1,
        t,
        brain_mask,
        masks[..., t] > 0,
        weights,
        tes,
        threshold=threshold,
        frame_sum=echo_1_sum,
        **_regression_precision(weights, tes, frame),
    )


def compute_field_map(
    unwrapped_mat: npt.NDArray,
    mag: list[nib.Nifti1Image],
    num_echos: int,
    tes_mat: npt.NDArray,
    frame_num: int,
) -> npt.NDArray:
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
    logging.info(f"Computing field map for frame: {frame_num}")
    mag_data = np.stack([m.dataobj[..., frame_num] for m in mag], axis=-1).astype(
        np.float32
    )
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
    echo_ind: int, w_mat: npt.NDArray, x_mat: npt.NDArray, y_mat: npt.NDArray
) -> int:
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
    int
        Number of 2*pi wraps to add to echo ``echo_ind`` to bring it in line
        with the fit through the earlier echoes.
    """
    # fit the model to the up to previous echo
    coefficients, _ = weighted_regression(
        x_mat[:echo_ind], y_mat[:echo_ind], w_mat[:echo_ind]
    )

    # compute the predicted phase for the current echo
    y_pred = x_mat[echo_ind] * coefficients

    # compute the difference between the predicted phase and the unwrapped phase
    y_diff = y_pred - y_mat[echo_ind]

    # compute closest multiple of 2pi to the difference
    int_map = np.round(y_diff / (2 * np.pi)).astype(int)

    # compute the most often occurring multiple
    best_offset = mode(int_map, axis=0, keepdims=False).mode
    best_offset = cast(int, best_offset)

    return best_offset


def _replace_in_union(
    field_maps: npt.NDArray,
    union_mask: npt.NDArray[np.bool_],
    recon: npt.NDArray,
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


def _rank_k_reconstruction(x: npt.NDArray, k: int) -> npt.NDArray[np.float64]:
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
    field_maps: npt.NDArray,
    new_masks: npt.NDArray,
    voxel_size: float,
    n_frames: int,
    border_filt: tuple[int, int],
    svd_filt: int,
):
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


def unwrap_phases(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: list[float] | tuple[float] | npt.NDArray[np.float32],
    mask: nib.Nifti1Image | SimpleNamespace | None = None,
    automask: bool = True,
    automask_dilation: int = 3,
    frames: list[int] | None = None,
    n_cpus: int = 4,
    debug: bool = False,
) -> tuple[list[nib.Nifti1Image], nib.Nifti1Image]:
    """Unwrap multi-echo phase frame by frame and enforce temporal consistency.

    Each frame is unwrapped with :func:`unwrap_phase` (MCPC-3D-S phase offset
    removal followed by ROMEO), then each frame is made consistent with the
    others with :func:`check_temporal_consistency_corr`. Frames are processed
    in a thread pool. The unwrapped phase can be passed to
    :func:`compute_field_maps` to obtain B0 field maps.

    Input phase may be in any linear units: it is rescaled to ``[-pi, pi]``
    using the most common minimum and maximum across echoes of the first
    requested frame.

    Parameters
    ----------
    phase : list[nibabel.Nifti1Image]
        Wrapped phase images, one per echo, at least two echoes. All images
        must be 3D ``(x, y, z)`` or all 4D ``(x, y, z, n_frames)``.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo, in the same order and with the same
        shape and affine as ``phase``.
    tes : list[float] or tuple[float] or numpy.ndarray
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
    n_cpus : int, default 4
        Number of threads. With 1, frames are processed in the calling
        thread.
    debug : bool, default False
        If True, skip the temporal consistency step and write intermediate
        images (``phase_offset{idx}.nii``, ``ud{idx}.nii``, ``phase{echo}.nii``
        and ``masks.nii``) to the current working directory.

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
        3D or 4D, or if the number of echo times differs from the number of
        phase or magnitude images.
    """
    # check tes if < 0.1, tell user they probably need to convert to ms
    if np.min(tes) < 0.1:
        logging.warning(
            "WARNING: tes are unusually small. Your inputs may be incorrect. Did you forget to convert to ms?"
        )

    # convert tes to np array
    tes = cast(npt.NDArray[np.float32], np.array(tes))

    # make sure affines/shapes are all correct
    for img in (*phase, *mag):
        if img.affine is None:
            raise ValueError("All input images must have a non-None affine.")
    for p1, m1 in zip(phase, mag, strict=True):
        p1_aff = cast(np.ndarray, p1.affine)
        m1_aff = cast(np.ndarray, m1.affine)
        for p2, m2 in zip(phase, mag, strict=True):
            p2_aff = cast(np.ndarray, p2.affine)
            m2_aff = cast(np.ndarray, m2.affine)
            if not (
                np.allclose(p1_aff, p2_aff, rtol=1e-3, atol=1e-3)
                and np.allclose(p1.shape, p2.shape, rtol=1e-3, atol=1e-3)
                and np.allclose(m1_aff, m2_aff, rtol=1e-3, atol=1e-3)
                and np.allclose(m1.shape, m2.shape, rtol=1e-3, atol=1e-3)
                and np.allclose(p1_aff, m1_aff, rtol=1e-3, atol=1e-3)
                and np.allclose(p1.shape, m1.shape, rtol=1e-3, atol=1e-3)
                and np.allclose(p2_aff, m2_aff, rtol=1e-3, atol=1e-3)
                and np.allclose(p2.shape, m2.shape, rtol=1e-3, atol=1e-3)
            ):
                raise ValueError("Affines/Shapes of images do not all match.")

    # check if data is 4D or 3D
    if len(phase[0].shape) == 3:
        # convert data to 4D
        phase = [
            nib.Nifti1Image(p.get_fdata()[..., np.newaxis], p.affine, p.header)
            for p in phase
        ]
        mag = [
            nib.Nifti1Image(m.get_fdata()[..., np.newaxis], m.affine, m.header)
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
    # frames should be a list at this point
    frames = cast(list[int], frames)

    # check echo times = number of mag and phase images
    if len(tes) != len(phase) or len(tes) != len(mag):
        raise ValueError(
            "Number of echo times must equal number of mag and phase images."
        )

    # Process echoes in ascending echo-time order: MCPC-3D-S, the ROMEO
    # template echo and the temporal-consistency fit all treat the first
    # echoes as the shortest. The unwrapped output is returned in the
    # caller's echo order.
    echo_order = np.argsort(tes, kind="stable")
    tes = tes[echo_order]
    phase = [phase[i] for i in echo_order]
    mag = [mag[i] for i in echo_order]

    # allocate space for unwrapped phases and per-frame masks
    # Fortran order keeps each frame (and each echo of it) contiguous: frames
    # are written and read one at a time, and the outputs are NIfTI volumes.
    unwrapped = np.zeros(
        (*phase[0].shape[:3], len(tes), len(frames)), dtype=np.float32, order="F"
    )
    new_masks = np.zeros((*mag[0].shape[:3], len(frames)), dtype=np.int8, order="F")

    # FOR DEBUGGING
    if debug:
        global affine
        affine = phase[0].affine
        global header
        header = phase[0].header

    # allocate mask if needed
    if not mask:
        mask = SimpleNamespace()
        if (
            automask
        ):  # if we are automasking use a fake array that plays nice with the logic
            mask.dataobj = np.ones((1, 1, 1, phase[0].shape[-1]))
        else:
            mask.dataobj = np.ones(phase[0].shape)

    # write a function to iterate over each frame for phase unwrapping
    def phase_iterator(phase, mag, tes, mask, frames, automask, automask_dilation):
        # note that I separate out idx and frame_idx for the case when the user wants to process a subset of
        # non-contiguous frames
        # this will always reindex the frames to be contiguous however
        # e.g. if the user passes in frames [3, 5, 13] it will be reindexed to [0, 1, 2]

        # estimate the min and max phase values, we assume the phase ranges from -pi to pi
        min_phases = []
        max_phases = []
        for phase_echo in phase:
            # only look at the first frame
            phase_data = phase_echo.dataobj[..., frames[0]]
            # get the min and max phase value
            min_phases.append(phase_data.min())
            max_phases.append(phase_data.max())
        min_phase = mode(min_phases, keepdims=False).mode
        max_phase = mode(max_phases, keepdims=False).mode
        logging.info("Estimated min phase: %f", min_phase)
        logging.info("Estimated max phase: %f", max_phase)

        for idx, frame_idx in enumerate(frames):
            # get the phase and magnitude data from each echo
            phase_data: npt.NDArray[np.float32] = rescale_phase(
                np.stack([p.dataobj[..., frame_idx] for p in phase], axis=-1),
                min=min_phase,
                max=max_phase,
            ).astype(np.float32)
            mag_data: npt.NDArray[np.float32] = np.stack(
                [m.dataobj[..., frame_idx] for m in mag], axis=-1
            ).astype(np.float32)
            mask_data = cast(
                npt.NDArray[np.bool_], mask.dataobj[..., frame_idx].astype(bool)
            )
            tes = tes.astype(np.float32)
            yield (
                phase_data,
                mag_data,
                tes,
                mask_data,
                automask,
                automask_dilation,
                idx,
                debug,
            )

    def save_unwrapped_and_mask(idx, result):
        # get the unwrapped image
        logging.info(f"Collecting frame: {idx}")
        # store in the captured unwrapped and new_mask_data arrays
        unwrapped[..., idx], new_masks[..., idx] = result

    # unwrap the phase of each frame. romeo_unwrap* releases the GIL around the
    # Rust kernel, so threads parallelize it as well as processes while avoiding
    # per-frame array pickling and per-worker memory copies.
    run_executor(
        ncpus=n_cpus,
        type="thread",
        fn=unwrap_phase,
        iterator=phase_iterator(
            phase, mag, tes, mask, frames, automask, automask_dilation
        ),
        post_fn=save_unwrapped_and_mask,
    )

    def temporal_consistency_iterator(
        unwrapped, unwrapped_echo_1, tes, mag, frames, masks
    ):
        logging.info("Computing temporal consistency...")
        for t, frame_idx in enumerate(frames):
            yield (
                unwrapped,
                unwrapped_echo_1,
                tes,
                mag,
                t,
                frame_idx,
                cast(npt.NDArray, masks),
            )

    def post_temporal_consistency_check(idx, result):
        logging.info(f"Temporal consistency check for frame {idx} complete.")

    if not debug:
        # Make a copy of the first echo data, as frames are corrected in place
        # while others still read it. Fortran order keeps each frame
        # contiguous and is what the compiled check reads without a copy.
        unwrapped_echo_1 = np.asfortranarray(unwrapped[..., 0, :])
        # When a frame correlates with every frame (the usual case in a
        # quiescent run), its average is this sum over all frames: add it up
        # once rather than once per frame.
        echo_1_sum = sum_frames(unwrapped_echo_1)

        def check_frame(*args):
            return check_temporal_consistency_corr(*args, echo_1_sum=echo_1_sum)

        run_executor(
            ncpus=n_cpus,
            type="thread",
            fn=check_frame,
            iterator=temporal_consistency_iterator(
                unwrapped, unwrapped_echo_1, tes, mag, frames, new_masks
            ),
            post_fn=post_temporal_consistency_check,
        )

    # Map each echo in the caller's order to its slot in the sorted buffer.
    # Outputs are views into that slot (no copy of the 5D buffer), labelled
    # with the caller's first phase/magnitude image as documented.
    sorted_slot = np.argsort(echo_order)
    phase = [phase[i] for i in sorted_slot]
    mag = [mag[i] for i in sorted_slot]

    # Save out unwrapped phase for debugging
    if debug:
        logging.info("Saving unwrapped phase images...")
        for i_vol, slot in enumerate(sorted_slot):
            nib.Nifti1Image(
                unwrapped[:, :, :, slot, :],
                phase[0].affine,
                phase[0].header,
            ).to_filename(f"phase{i_vol}.nii")

        logging.info("Saving masks..")
        nib.Nifti1Image(new_masks, phase[0].affine, phase[0].header).to_filename(
            "masks.nii"
        )

    # split the (x, y, z, echo, frame) array into a list of 4D Niftis (one per echo)
    unwrapped_imgs = [
        nib.Nifti1Image(unwrapped[:, :, :, slot, :], phase[0].affine, phase[0].header)
        for slot in sorted_slot
    ]
    masks_img = nib.Nifti1Image(new_masks, mag[0].affine, mag[0].header)
    return unwrapped_imgs, masks_img


def compute_field_maps(
    unwrapped: list[nib.Nifti1Image],
    masks: nib.Nifti1Image,
    mag: list[nib.Nifti1Image],
    tes: list[float] | tuple[float] | npt.NDArray[np.float32],
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    n_cpus: int = 4,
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
    tes : list[float] or tuple[float] or numpy.ndarray
        Echo times in milliseconds, one per echo.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int, default 10
        Number of SVD components kept in the global denoising stage.
    n_cpus : int, default 4
        Number of threads. With 1, frames are processed in the calling
        thread.

    Returns
    -------
    nibabel.Nifti1Image
        Field maps in Hz, float32, shape ``(x, y, z, n_frames)``, with the
        affine and header of ``unwrapped[0]``.

    Raises
    ------
    ValueError
        If ``unwrapped``, ``mag`` and ``tes`` differ in length, or if
        ``masks`` is not 4D with the spatial shape and frame count of
        ``unwrapped``.
    """
    if len(unwrapped) != len(mag) or len(unwrapped) != len(tes):
        raise ValueError(
            "Number of unwrapped phase images, magnitude images, and echo "
            "times must all match."
        )

    tes = cast(npt.NDArray[np.float32], np.array(tes, dtype=np.float32))

    # stack per-echo 4D unwrapped images into (x, y, z, n_echoes, n_frames)
    # Fortran order keeps each frame contiguous for the per-frame fits
    unwrapped_arr = np.empty(
        (*unwrapped[0].shape[:3], len(unwrapped), unwrapped[0].shape[3]),
        dtype=np.float32,
        order="F",
    )
    for echo, u in enumerate(unwrapped):
        unwrapped_arr[..., echo, :] = np.asarray(u.dataobj, dtype=np.float32)
    new_masks = np.asarray(masks.dataobj, dtype=np.int8)
    n_frames = unwrapped_arr.shape[-1]

    if (
        new_masks.ndim != 4
        or new_masks.shape[:3] != unwrapped_arr.shape[:3]
        or new_masks.shape[-1] != n_frames
    ):
        raise ValueError(
            "masks must have shape (x, y, z, n_frames) matching the spatial "
            "dimensions and frame count of the unwrapped data; got masks shape "
            f"{new_masks.shape} and expected "
            f"({unwrapped_arr.shape[0]}, {unwrapped_arr.shape[1]}, "
            f"{unwrapped_arr.shape[2]}, {n_frames})."
        )

    # allocate output
    field_maps = np.zeros((*unwrapped_arr.shape[:3], n_frames), dtype=np.float32)

    def field_map_iterator(unwrapped_arr, mag, tes):
        logging.info("Running field map computation...")
        tes_mat = tes[:, np.newaxis]
        for frame_num in range(unwrapped_arr.shape[-1]):
            yield (unwrapped_arr[..., frame_num], mag, tes.shape[0], tes_mat, frame_num)

    def post_field_map(idx, result):
        logging.info(f"Field map computation for frame {idx} complete.")
        field_maps[..., idx] = result

    run_executor(
        ncpus=n_cpus,
        type="thread",
        fn=compute_field_map,
        iterator=field_map_iterator(unwrapped_arr, mag, tes),
        post_fn=post_field_map,
    )

    # border-aware + global SVD filtering of the field maps
    svd_filtering(
        field_maps,
        new_masks,
        unwrapped[0].header.get_zooms()[0],  # type: ignore
        n_frames,
        border_filt,
        svd_filt,
    )

    return nib.Nifti1Image(field_maps, unwrapped[0].affine, unwrapped[0].header)


def _select_frames(
    imgs: list[nib.Nifti1Image], frames: list[int] | None
) -> list[nib.Nifti1Image]:
    """Return images holding only the requested frames, as 4D.

    A 3D image is treated as a single frame and gains a trailing frame axis
    of length 1. With ``frames`` None, every frame is kept and 4D images are
    returned unchanged.

    Parameters
    ----------
    imgs : list[nibabel.Nifti1Image]
        3D ``(x, y, z)`` or 4D ``(x, y, z, n_frames)`` images.
    frames : list[int] or None
        Indices of the frames to keep, in output order. None keeps every
        frame.

    Returns
    -------
    list[nibabel.Nifti1Image]
        4D images whose frame ``i`` is input frame ``frames[i]``.
    """
    selected = []
    for img in imgs:
        if img.ndim == 3:
            frame_list = frames if frames is not None else [0]
            data = np.asanyarray(img.dataobj)[..., np.newaxis][..., frame_list]
        elif frames is None:
            selected.append(img)
            continue
        else:
            data = np.stack([img.dataobj[..., f] for f in frames], axis=-1)
        selected.append(nib.Nifti1Image(data, img.affine, img.header))
    return selected


def _gzipped_proxy(img: nib.Nifti1Image) -> ArrayProxy | None:
    """Return the image's data proxy if it reads a gzipped file, else None."""
    proxy = img.dataobj
    if type(proxy) is not ArrayProxy:
        return None
    file_like = proxy.file_like
    if not isinstance(file_like, str | Path) or not str(file_like).endswith(".gz"):
        return None
    return proxy


@contextmanager
def _decompressed_inputs(
    imgs: Sequence[nib.Nifti1Image], n_cpus: int
) -> Iterator[list[nib.Nifti1Image]]:
    """Give gzipped images an uncompressed copy of their data for the duration.

    MEDIC reads every magnitude frame three times (unwrapping, the temporal
    consistency check and the field-map fit) and every phase frame once. Read
    from a ``.nii.gz``, each of those reads decompresses the frame again. This
    decompresses each gzipped file once, into a temporary directory, and
    returns images that read the same bytes from there: their data proxies
    keep the shape, dtype, offset and scaling of the originals, and their
    affines and headers are the originals', so the arrays read are identical.

    Images that are not file-backed ``.nii.gz`` images are returned unchanged,
    and so is everything when the temporary directory lacks the space.

    Parameters
    ----------
    imgs : Sequence[nibabel.Nifti1Image]
        Input images.
    n_cpus : int
        Number of files decompressed at once.

    Yields
    ------
    list[nibabel.Nifti1Image]
        The images, in the same order. The uncompressed copies are deleted
        when the context exits, so the images must not be read after that.
    """
    proxies = [_gzipped_proxy(img) for img in imgs]
    gzipped = [i for i, p in enumerate(proxies) if p is not None]
    if not gzipped:
        yield list(imgs)
        return
    with tempfile.TemporaryDirectory(prefix="warpkit-") as tmp:
        needed = 0
        for i in gzipped:
            proxy = cast(ArrayProxy, proxies[i])
            needed += proxy.offset + int(np.prod(proxy.shape)) * proxy.dtype.itemsize
        free = shutil.disk_usage(tmp).free
        # leave room for whatever else wants the temporary directory
        if needed > free // 2:
            logging.info(
                "Not decompressing inputs: %d bytes needed, %d free in %s",
                needed,
                free,
                tmp,
            )
            yield list(imgs)
            return

        def decompress(i: int) -> nib.Nifti1Image:
            proxy = cast(ArrayProxy, proxies[i])
            path = Path(tmp) / f"{i}.nii"
            with gzip.open(proxy.file_like, "rb") as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            spec = (proxy.shape, proxy.dtype, proxy.offset, proxy.slope, proxy.inter)
            new_proxy = ArrayProxy(str(path), spec, order=proxy.order)
            return nib.Nifti1Image(new_proxy, imgs[i].affine, imgs[i].header)

        out = list(imgs)
        with ThreadPoolExecutor(max(1, min(n_cpus, len(gzipped)))) as pool:
            for i, img in zip(gzipped, pool.map(decompress, gzipped), strict=True):
                out[i] = img
        yield out


def unwrap_and_compute_field_maps(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: list[float] | tuple[float] | npt.NDArray[np.float32],
    mask: nib.Nifti1Image | SimpleNamespace | None = None,
    automask: bool = True,
    automask_dilation: int = 3,
    border_size: int = 5,
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    frames: list[int] | None = None,
    n_cpus: int = 4,
    debug: bool = False,
) -> nib.Nifti1Image:
    """Unwrap multi-echo phase and compute native-space field maps.

    Runs :func:`unwrap_phases` and passes its outputs to
    :func:`compute_field_maps`.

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
    tes : list[float] or tuple[float] or numpy.ndarray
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
    n_cpus : int, default 4
        Number of threads used by both stages.
    debug : bool, default False
        If True, skip the temporal consistency step and write intermediate
        images to the current working directory.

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
    n_phase = len(phase)
    with _decompressed_inputs([*phase, *mag], n_cpus) as imgs:
        phase, mag = imgs[:n_phase], imgs[n_phase:]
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
        )
        # compute_field_maps pairs output frame i with magnitude frame i, so
        # give it the magnitude frames that were unwrapped (as 4D, for 3D
        # input) rather than the full input series.
        return compute_field_maps(
            unwrapped_imgs,
            masks_img,
            _select_frames(mag, frames),
            tes,
            border_filt=border_filt,
            svd_filt=svd_filt,
            n_cpus=n_cpus,
        )

"""Per-voxel phase offset (MCPC-3D-S) and its global 2*pi branch.

:func:`_mcpc_3d_s` estimates the phase offset from the first two echoes. The
unwrapped phase difference it starts from is only known up to a global multiple
of 2*pi, which :func:`_select_branch` picks.
"""

import logging
from typing import Any

import numpy as np
import numpy.typing as npt

from ._core import (
    romeo_correct_global,
    romeo_unwrap3d,
    romeo_unwrap4d,
    romeo_unwrap_echoes,
    wrap_phase,
)
from ._masks import _brain_mask_base, _finish_brain_mask

logger = logging.getLogger(__name__)

# Candidate global 2*pi branches scanned by the intercept selector. One wrap is
# 1/dTE Hz of global field (~59 Hz for a 17 ms echo spacing), and ROMEO's
# ``correct_global`` already pins |median field| below 1/(2*dTE), so +/-1 covers
# everything reachable in practice.
BRANCH_CANDIDATES = (-1, 0, 1)

# Intercepts below this, in radians, count as zero. Rounding leaves less than 1e-6,
# and at usual echo times a wrong branch leaves 0.1 or more.
_ZERO_INTERCEPT = 1e-3


# what _evaluate_branch returns: intercept, offset, field map, unwrapped phases
type _Branch = tuple[
    float,
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]


def _implied_offset(
    n_wraps: int,
    unwrapped_diff: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
) -> npt.NDArray[np.float32]:
    """Phase offset implied by the phase difference shifted by some wraps.

    The first-echo phase extrapolated back to TE = 0 with
    ``unwrapped_diff + 2*pi*n_wraps``, wrapped to ``[-pi, pi]``.
    """
    shifted = unwrapped_diff + 2 * np.pi * n_wraps
    return wrap_phase(phase0 - ((te0 * shifted) / (te1 - te0)))


def _unwrap_first_echo(
    unwrapped_diff: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    mag0: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float32]:
    """Unwrap the first echo with the phase offset of branch 0 removed.

    Parameters
    ----------
    unwrapped_diff : numpy.ndarray
        Unwrapped phase difference ``phase1 - phase0`` in radians, shape
        ``(x, y, z)``.
    phase0 : numpy.ndarray
        Wrapped phase of the first echo in radians, shape ``(x, y, z)``.
    phase1 : numpy.ndarray
        Wrapped phase of the second echo in radians, shape ``(x, y, z)``. Used
        for ROMEO's weights.
    mag0 : numpy.ndarray
        Magnitude of the first echo, shape ``(x, y, z)``. Used for ROMEO's
        weights.
    te0 : numpy.float32 or float
        Echo time of the first echo in milliseconds.
    te1 : numpy.float32 or float
        Echo time of the second echo in milliseconds.
    mask : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``.

    Returns
    -------
    numpy.ndarray
        Unwrapped phase of the first echo in radians, shape ``(x, y, z)``.
    """
    offset = _implied_offset(0, unwrapped_diff, phase0, te0, te1)
    # ROMEO's weights allow for one wrap between neighbours, so they need
    # phases in [-pi, pi]
    phases = wrap_phase(np.stack([phase0 - offset, phase1 - offset], axis=-1))
    unwrapped = romeo_unwrap4d(
        phase=phases,
        tes=np.array([te0, te1], dtype=np.float32),
        weights="romeo",
        # one magnitude per echo, of which only the first is used
        mag=np.stack([mag0, mag0], axis=-1),
        mask=mask,
        correct_global=True,
        maxseeds=1,
    )
    return unwrapped[..., 0]


def _evaluate_branch(
    n_wraps: int,
    unwrapped_diff: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    mag0: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
    score_mask: npt.NDArray[np.bool_],
    first_echo: npt.NDArray[np.float32] | None = None,
) -> _Branch:
    """Evaluate one candidate global 2*pi branch of the phase difference.

    The unwrapped phase difference is shifted by ``2*pi*n_wraps``, the
    MCPC-3D-S phase offset implied by the shifted difference is removed from
    both echoes, the two echoes are unwrapped, and a line through them is
    extrapolated to TE = 0 in every voxel of ``score_mask``. The score is the
    absolute value of the median of those intercepts.

    Removing the offset of another branch changes the first echo by a constant,
    up to whole turns in each voxel, so one spatial unwrap (``first_echo``)
    serves every branch. The second echo is unwrapped against the first, voxel
    by voxel.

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
    te0 : numpy.float32 or float
        Echo time of the first echo in milliseconds.
    te1 : numpy.float32 or float
        Echo time of the second echo in milliseconds.
    mask : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``.
    score_mask : numpy.ndarray
        Boolean mask of voxels used to compute the intercept score, shape
        ``(x, y, z)``.
    first_echo : numpy.ndarray or None, default None
        Result of :func:`_unwrap_first_echo`, shape ``(x, y, z)``. Every
        candidate uses the same one, so :func:`_select_branch` computes it once;
        if None it is computed here.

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
    # MCPC-3D-S phase offset by wrap(2*pi*n_wraps*te0/dTE), the same constant on
    # every echo. The echoes extrapolate back through zero at TE=0 only if the
    # re-unwrapped field belongs to the same branch as the offset. If the two are
    # m branches apart, the intercept of a line through the two echoes is
    # |wrap(2*pi*m*te0/dTE)|. A wrong branch can also give ~0, so this tests
    # whether offset and field match, not whether the branch is right. The median
    # over score_mask is used because the error is a single global constant, not
    # a per-voxel effect.
    offset = _implied_offset(n_wraps, unwrapped_diff, phase0, te0, te1)
    if first_echo is None:
        first_echo = _unwrap_first_echo(
            unwrapped_diff, phase0, phase1, mag0, te0, te1, mask
        )
    # what the offset of this branch adds to the first echo, less whole turns
    shift = float(np.remainder(n_wraps * te0 / (te1 - te0), 1)) * 2 * np.pi
    # voxels without signal were not unwrapped, so they say nothing about the turns
    unwrapped0 = romeo_correct_global(
        first_echo + np.float32(shift), mask & (mag0 != 0)
    )
    unwrapped_phases = romeo_unwrap_echoes(
        np.stack([unwrapped0, phase1 - offset], axis=-1),
        np.array([te0, te1], dtype=np.float32),
    )
    phase_diff = unwrapped_phases[..., 1] - unwrapped_phases[..., 0]
    fieldmap = (1000 / (2 * np.pi)) * phase_diff / (te1 - te0)
    y0 = unwrapped_phases[score_mask, 0].astype(np.float64)
    y1 = unwrapped_phases[score_mask, 1].astype(np.float64)
    if y0.size == 0:
        return float("inf"), offset, fieldmap, unwrapped_phases
    slope = (y1 - y0) / (float(te1) - float(te0))
    intercept = float(abs(np.median(y0 - slope * float(te0))))
    return intercept, offset, fieldmap, unwrapped_phases


def _weighted_median(
    values: npt.NDArray[np.floating[Any]], weights: npt.NDArray[np.floating[Any]]
) -> float:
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
    # smoothly.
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
    # This is the intercept left when the offset and the field are one branch
    # apart, so it is a natural scale for "these do not match". It depends only
    # on the echo times. When te0/dTE is an integer the branch does not move the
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
    evaluated_out: dict[int, _Branch] | None = None,
) -> tuple[int, dict[int, float]]:
    """Select the global 2*pi branch of the unwrapped phase difference.

    Each candidate in ``BRANCH_CANDIDATES`` is scored with
    :func:`_evaluate_branch`. Candidates whose intercept score is below half
    of a calibration scale (the smaller of the largest observed score and
    :func:`_branch_intercept_step`), or too small to tell from rounding, are
    considered consistent with the data.
    If exactly one candidate is consistent it is selected. If several are,
    the one whose field map has the smallest absolute ``mag1**2``-weighted
    median over ``score_mask`` is selected. If none are, or if the echo times
    make every candidate the same, 0 is returned.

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
    # weight. Over 29 runs the estimator's between-subject offset spread is
    # 0.43 Hz under mag1**2 vs 0.99 Hz under mag0**2.
    first_echo = _unwrap_first_echo(
        unwrapped_diff, phase0, phase1, mag0, te0, te1, mask
    )
    evaluated = {
        n: _evaluate_branch(
            n,
            unwrapped_diff,
            phase0,
            phase1,
            mag0,
            te0,
            te1,
            mask,
            score_mask,
            first_echo=first_echo,
        )
        for n in BRANCH_CANDIDATES
    }
    if evaluated_out is not None:
        evaluated_out.update(evaluated)
    scores = {n: e[0] for n, e in evaluated.items()}
    # Calibrate "how big is a wrong branch" two ways and take the stricter.
    # The analytic scale is the intercept of an offset and field one branch
    # apart. It depends only on the TEs. The observed scale is needed because an
    # offset and field two branches apart can leave a smaller intercept than one
    # branch apart (0.93 against 2.68 rad at TEs of 14.2 and 38.93 ms), which half
    # the analytic scale would let through. Taking the minimum makes the consistency
    # test harder to pass, which biases toward doing nothing.
    step = _branch_intercept_step(te0, te1)
    if step <= 0:
        # te0/dTE is an integer: the branch does not move the phase offset, so
        # every candidate returns the same result and there is nothing to pick.
        return 0, scores
    scale = min(max(scores.values()), step)
    # Matched candidates have intercepts near 0 and mismatched ones near
    # ``scale`` or above, so the boundary is the midpoint. Not a tuned threshold
    # -- the two clusters are separated by 6-9 orders of magnitude on measured
    # data, so any boundary well inside (0, scale) gives the same answer.
    # When every candidate fits, which takes a first echo shorter than dTE/2, the
    # observed scale is itself only rounding. The lower limit then keeps them all. It
    # is at most half the analytic scale, so as not to keep one that is a branch off.
    cutoff = max(scale / 2, min(_ZERO_INTERCEPT, step / 2))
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


def _mcpc_3d_s(
    mag0: npt.NDArray[np.float32],
    mag1: npt.NDArray[np.float32],
    phase0: npt.NDArray[np.float32],
    phase1: npt.NDArray[np.float32],
    te0: np.float32 | float,
    te1: np.float32 | float,
    mask: npt.NDArray[np.bool_],
    voxel_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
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
    unwrapped_pair : numpy.ndarray
        Unwrapped ``phase0`` and ``phase1`` with ``phase_offset`` removed,
        shape ``(x, y, z, 2)``, from branch selection.
    """
    # the phase and magnitude of mag0 * mag1 * exp(1j * (phase1 - phase0)),
    # without complex numbers: numpy's complex exp and angle come from the
    # platform's maths library, so their last bits (and MEDIC's output with
    # them) would differ between platforms. Where mag0 * mag1 is 0, the angle of
    # the complex product would be 0 or pi; the phase difference is kept instead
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

    evaluated: dict[int, _Branch] = {}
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
    logger.debug(
        "branch selection: n=%+d (intercepts=%s)",
        n_wraps,
        {n: f"{s_:.4e}" for n, s_ in scores.items()},
    )

    # _evaluate_branch computed the selected branch's phase offset (from
    # unwrapped_diff + 2*pi*n_wraps, the same expression as below) and unwrapped
    # both echoes; reuse both
    _, phase_offset, _, unwrapped_pair = evaluated[n_wraps]
    unwrapped_diff = unwrapped_diff + 2 * np.pi * n_wraps
    return phase_offset, unwrapped_diff, unwrapped_pair

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nibabel.arrayproxy import ArrayProxy
from numpy.testing import assert_allclose

import warpkit.unwrap as unwrap_module
from warpkit import _phase_offset
from warpkit._core import echo_turns, wrap_phase
from warpkit._phase_offset import _branch_intercept_step, _mcpc_3d_s, _select_branch
from warpkit.unwrap import (
    compute_field_maps,
    svd_filtering,
    unwrap_and_compute_field_maps,
    unwrap_phase,
    unwrap_phases,
)
from warpkit.utilities import rescale_phase

# ---------------------------------------------------------------------------
# echo_turns: whole turns between each echo and the fit through earlier ones
# ---------------------------------------------------------------------------


def _echo_turns_reference(phase, weights, tes, mask):
    """The turns found with numpy, one echo after the other."""
    from scipy.stats import mode

    from warpkit.model import weighted_regression

    x, w, turns = tes[:, np.newaxis], weights[mask, :].T, [0]
    phase = phase.copy()
    for echo in range(1, len(tes)):
        y = phase[mask, :].T
        slope, _ = weighted_regression(x[:echo], y[:echo], w[:echo])
        off = (x[echo] * slope - y[echo]) / (2 * np.pi)
        turns.append(mode(np.round(off).astype(int), keepdims=False).mode)
        phase[..., echo] += 2 * np.pi * turns[-1]
    return turns


@pytest.mark.parametrize("n_echoes", [2, 3, 5, 9, 12])
@pytest.mark.parametrize("seed", range(5))
def test_echo_turns_match_numpy(n_echoes, seed):
    """The same turns, also where voxels disagree and where counts are equal."""
    rng = np.random.default_rng(seed)
    shape = (6, 5, 4)
    tes = np.linspace(10.0, 60.0, n_echoes).astype(np.float32)
    phase = rng.normal(0.0, 0.1, shape)[..., np.newaxis] * tes
    phase += 2 * np.pi * rng.integers(-3, 4, n_echoes)
    phase += 2 * np.pi * rng.integers(-1, 2, phase.shape)
    phase = phase.astype(np.float32)
    weights = rng.uniform(0, 3000, phase.shape).astype(np.float32)
    weights[0] = 0
    # few voxels give equal counts often
    for mask in (np.ones(shape, dtype=bool), rng.random(shape) < 0.05):
        mask[1, 1, 1] = True
        turns = echo_turns(phase, weights, tes, mask)
        assert turns.dtype == np.int64
        assert turns.tolist() == _echo_turns_reference(phase, weights, tes, mask)


def test_echo_turns_undo_whole_turns():
    tes = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    phase = np.linspace(0.1, 0.5, 60).reshape(5, 4, 3, 1) * tes
    phase = (phase + 2 * np.pi * np.array([0, 1, -2, 0])).astype(np.float32)
    ones = np.ones(phase.shape, dtype=np.float32)
    assert echo_turns(phase, ones, tes, ones[..., 0] > 0).tolist() == [0, -1, 2, 0]


def test_echo_turns_rejects_mismatched_shapes():
    phase = np.zeros((2, 2, 2, 3), dtype=np.float32)
    mask = np.ones((2, 2, 2), dtype=bool)
    with pytest.raises(ValueError, match="same shape as phase"):
        echo_turns(phase, phase[..., :2], np.ones(3), mask)
    with pytest.raises(ValueError, match="same spatial shape"):
        echo_turns(phase, phase, np.ones(3), mask[:1])
    with pytest.raises(ValueError, match="one entry per echo"):
        echo_turns(phase, phase, np.ones(2), mask)


# ---------------------------------------------------------------------------
# Romeo bindings — light smoke test that the lowercase free-function names
# exist at module level (the heavy property tests live in test_romeo).
# ---------------------------------------------------------------------------


def test_romeo_lowercase_bindings_exist():
    import warpkit._core as cpp

    # Python-visible names are lowercase free functions on the module;
    # there is no Romeo class wrapper, and the original uppercase names
    # should not appear at module level either.
    assert hasattr(cpp, "romeo_unwrap3d")
    assert hasattr(cpp, "romeo_unwrap4d")
    assert hasattr(cpp, "romeo_voxelquality")
    assert hasattr(cpp, "calculate_weights")
    assert not hasattr(cpp, "Romeo")
    assert not hasattr(cpp, "romeo_unwrap3D")
    assert not hasattr(cpp, "romeo_unwrap4D")


def _make_field_inputs(spatial=(4, 4, 4), n_frames=2, n_echoes=3):
    """Build minimal valid ``compute_field_maps`` inputs (unwrapped per-echo
    4D images + per-frame masks). Caller can swap the masks to break the
    expected shape."""
    affine = np.eye(4)
    unwrapped = [
        nib.Nifti1Image(
            np.zeros((*spatial, n_frames), dtype=np.float32),
            affine,
        )
        for _ in range(n_echoes)
    ]
    mag = [
        nib.Nifti1Image(
            np.ones((*spatial, n_frames), dtype=np.float32),
            affine,
        )
        for _ in range(n_echoes)
    ]
    masks = nib.Nifti1Image(
        np.ones((*spatial, n_frames), dtype=np.int8),
        affine,
    )
    tes = [10.0, 20.0, 30.0]
    return unwrapped, mag, masks, tes


def test_compute_field_maps_rejects_3d_masks():
    """A masks input that's missing the time axis must fail loudly, not
    silently broadcast or crash deeper inside the SVD pass."""
    unwrapped, mag, _masks, tes = _make_field_inputs()
    bad_masks = nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.int8), np.eye(4))
    with pytest.raises(ValueError, match="masks must have shape"):
        compute_field_maps(unwrapped, bad_masks, mag, tes)


def test_compute_field_maps_rejects_mismatched_frame_count():
    """masks frame count must match the unwrapped time dimension."""
    unwrapped, mag, _masks, tes = _make_field_inputs(n_frames=2)
    bad_masks = nib.Nifti1Image(np.ones((4, 4, 4, 5), dtype=np.int8), np.eye(4))
    with pytest.raises(ValueError, match="masks must have shape"):
        compute_field_maps(unwrapped, bad_masks, mag, tes)


def test_compute_field_maps_rejects_mismatched_spatial_shape():
    unwrapped, mag, _masks, tes = _make_field_inputs(spatial=(4, 4, 4))
    bad_masks = nib.Nifti1Image(np.ones((5, 4, 4, 2), dtype=np.int8), np.eye(4))
    with pytest.raises(ValueError, match="masks must have shape"):
        compute_field_maps(unwrapped, bad_masks, mag, tes)


# ---------------------------------------------------------------------------
# unwrap_and_compute_field_maps: frame selection
# ---------------------------------------------------------------------------


def _take_frames(imgs, frames):
    return [
        nib.Nifti1Image(np.asanyarray(img.dataobj)[..., frames], img.affine, img.header)
        for img in imgs
    ]


def test_unwrap_and_compute_field_maps_frames_use_matching_magnitude(test_data):
    """With a ``frames`` subset, each output frame is fitted with the magnitude
    of the same input frame: the result matches running on pre-sliced data."""
    frames = [3, 7]
    tes = test_data["tes"]
    subset = unwrap_and_compute_field_maps(
        test_data["phase"], test_data["mag"], tes, frames=frames, n_cpus=1
    )
    sliced = unwrap_and_compute_field_maps(
        _take_frames(test_data["phase"], frames),
        _take_frames(test_data["mag"], frames),
        tes,
        n_cpus=1,
    )
    assert subset.shape == (*test_data["phase"][0].shape[:3], len(frames))
    assert_allclose(subset.get_fdata(), sliced.get_fdata(), atol=1e-5)


def test_unwrap_and_compute_field_maps_accepts_3d(test_data):
    """A 3D (single-volume) input is processed as one frame."""
    tes = test_data["tes"]
    as_3d = unwrap_and_compute_field_maps(
        [img.slicer[..., 0] for img in test_data["phase"]],
        [img.slicer[..., 0] for img in test_data["mag"]],
        tes,
        n_cpus=1,
    )
    as_4d = unwrap_and_compute_field_maps(
        _take_frames(test_data["phase"], [0]),
        _take_frames(test_data["mag"], [0]),
        tes,
        n_cpus=1,
    )
    assert as_3d.shape == (*test_data["phase"][0].shape[:3], 1)
    assert_allclose(as_3d.get_fdata(), as_4d.get_fdata(), atol=1e-5)


# ---------------------------------------------------------------------------
# Global 2*pi branch selection
# ---------------------------------------------------------------------------


def _patch_scores(monkeypatch, scores, fields=None):
    """Stub _evaluate_branch so only the decision rule is under test.

    ``scores`` are intercepts in radians; ``fields`` are per-branch field maps
    (constant-valued), consulted only when the consistency test ties.
    """
    fields = fields or dict.fromkeys(scores, 0.0)

    def fake(n_wraps, *args, **kwargs):
        fmap = np.full((2, 2, 2), fields[n_wraps], dtype=np.float32)
        return scores[n_wraps], None, fmap, None

    monkeypatch.setattr(_phase_offset, "_evaluate_branch", fake)


def _sel(te0: float = 12.0, te1: float = 28.97):
    """Call the selector with the bundled protocol's TEs by default.

    ``_evaluate_branch`` is stubbed out by ``_patch_scores`` in every test that
    uses this, so the array arguments are never read -- they just need to be the
    right type. Defaults give the bundled protocol, k = 0.7071.
    """
    vol = np.zeros((2, 2, 2), dtype=np.float32)
    flags = np.ones((2, 2, 2), dtype=bool)
    return _select_branch(
        vol,  # unwrapped_diff
        vol,  # phase0
        vol,  # phase1
        np.ones((2, 2, 2), dtype=np.float32),  # mag0
        vol,  # mag1
        np.float32(te0),
        np.float32(te1),
        flags,  # mask
        flags,  # score_mask
    )


# ---------------------------------------------------------------------------
# wrap_phase: the platform-independent np.angle(np.exp(1j * x))
# ---------------------------------------------------------------------------


def _wrap_reference(x):
    """wrap_phase's definition in numpy's correctly rounded float64 arithmetic."""
    x64 = np.asarray(x, dtype=np.float32).astype(np.float64)
    turns = np.round(x64 / (2 * np.pi))  # half to even
    return np.where(turns == 0, x64, x64 - 2 * np.pi * turns).astype(np.float32)


def test_wrap_phase_is_plain_arithmetic():
    """Bit for bit x - 2*pi*round(x / 2*pi) in float64, rounded once."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-200, 200, (9, 7, 5)).astype(np.float32)
    out = wrap_phase(x)
    assert out.shape == x.shape and out.dtype == np.float32
    np.testing.assert_array_equal(
        out.view(np.uint32), _wrap_reference(x).view(np.uint32)
    )


def test_wrap_phase_matches_numpy_angle_exp():
    """It stands in for np.angle(np.exp(1j * x)), up to the last bits."""
    rng = np.random.default_rng(1)
    x = rng.uniform(-60, 60, 100_000).astype(np.float32)
    out = wrap_phase(x)
    assert np.abs(out.astype(np.float64) - np.angle(np.exp(1j * x))).max() < 5e-7
    assert np.abs(out).max() <= np.float32(np.pi)


def test_wrap_phase_keeps_phase_in_range():
    x = np.array([0.0, -0.0, 1.0, -3.0, 3.1415925, -3.1415925], dtype=np.float32)
    assert wrap_phase(x).tobytes() == x.tobytes()


def test_wrap_phase_non_finite_gives_nan():
    out = wrap_phase(np.array([np.nan, np.inf, -np.inf, 7.0], dtype=np.float32))
    assert np.isnan(out[:3]).all() and np.isfinite(out[3])


# ---------------------------------------------------------------------------
# _branch_intercept_step: how far apart candidate branches sit, from TEs alone
# ---------------------------------------------------------------------------


def test_branch_intercept_step_matches_measured_offset():
    """The bundled protocol's wrong branches measure an intercept of 1.8402 rad.
    The analytic step must reproduce that without touching any data."""
    assert _branch_intercept_step(np.float32(12.0), np.float32(28.97)) == pytest.approx(
        1.8402, rel=1e-4
    )


def test_branch_intercept_step_matches_ds007637():
    assert _branch_intercept_step(
        np.float32(14.20), np.float32(38.93)
    ) == pytest.approx(2.6754, rel=1e-4)


@pytest.mark.parametrize(("te0", "te1"), [(10.0, 20.0), (15.0, 20.0), (20.0, 30.0)])
def test_branch_intercept_step_zero_for_integer_ratio(te0, te1):
    """te0/dTE integer -> the branch cannot move the offset at all."""
    assert _branch_intercept_step(np.float32(te0), np.float32(te1)) == pytest.approx(
        0.0
    )


def test_branch_intercept_step_rejects_nonincreasing_tes():
    assert _branch_intercept_step(np.float32(20.0), np.float32(20.0)) == 0.0


def test_branch_selector_noop_for_integer_te_ratio(monkeypatch):
    """With an integer te0/dTE the selector must not act, even on a score
    spread that would otherwise look decisive -- the branch is a no-op there,
    so any apparent difference is numerical noise."""
    _patch_scores(monkeypatch, {-1: 1.84, 0: 1.84, 1: 1.0e-7})
    best, _ = _sel(te0=10.0, te1=20.0)
    assert best == 0


def test_branch_selector_corrects_inconsistent_zero(monkeypatch):
    """N=0 carries an intercept and exactly one alternative does not: move."""
    _patch_scores(monkeypatch, {-1: 1.8402, 0: 1.8402, 1: 1.0e-7})
    best, _ = _sel()
    assert best == 1


def test_branch_selector_tie_keeps_zero_when_its_field_is_smaller(monkeypatch):
    """A healthy ds006131 frame: N=0 and N=-1 are both through-origin, so the
    field prior decides. N=0 has the smaller |field|, so nothing moves.

    A bare argmin on the intercepts would flip between them on numerical noise
    and inject a full wrap of field into the time series.
    """
    _patch_scores(
        monkeypatch,
        {-1: 9.12e-08, 0: 3.86e-08, 1: 0.9324},
        fields={-1: -24.29, 0: 16.15, 1: 16.15},
    )
    best, _ = _sel(te0=14.2, te1=38.93)
    assert best == 0


def test_branch_selector_tie_recovers_correct_global_flip(monkeypatch):
    """The ds006131 sub-20828 failure, frame 44.

    correct_global's ballot tipped over the half-wrap boundary and the
    dual-echo field flipped a full wrap, from +16.2 Hz to -22.8 Hz. Branch 0
    and branch +1 are both through-origin so the intercept cannot rank them,
    but +1 restores +17.7 Hz against 0's -22.8 Hz and the prior picks it.

    This is the case that motivated keeping the tiebreaker: 19 of 243 frames in
    that run, each a single-frame ~40 Hz excursion in the field time series.
    """
    _patch_scores(
        monkeypatch,
        {-1: 0.9324, 0: 8.64e-08, 1: 6.43e-08},
        fields={-1: -22.78, 0: -22.78, 1: 17.66},
    )
    best, _ = _sel(te0=14.2, te1=38.93)
    assert best == 1


def test_branch_selector_noop_when_all_candidates_tie(monkeypatch):
    """Integer TE0/dTE makes the branch a no-op; scores are all ~equal."""
    _patch_scores(
        monkeypatch,
        {-1: 1.1e-8, 0: 2.0e-8, 1: 1.9e-8},
        fields={-1: -58.8, 0: 0.1, 1: 58.9},
    )
    best, _ = _sel()
    assert best == 0


@pytest.mark.parametrize(
    "scores",
    [
        {-1: 0.0, 0: 0.0, 1: 0.0},
        {-1: 0.0, 0: 5.96e-09, 1: 0.0},
        {-1: 5.96e-09, 0: 0.0, 1: 0.0},
        {-1: 7.7e-08, 0: 6.2e-07, 1: 0.0},
    ],
)
@pytest.mark.parametrize("smallest", [-1, 0, 1])
def test_rounding_does_not_choose_between_branches_that_all_fit(
    monkeypatch, scores, smallest
):
    """Intercepts of 0 up to rounding rank nothing: the smallest field wins."""
    fields = {n: 5.0 + 50 * (n - smallest) for n in (-1, 0, 1)}
    _patch_scores(monkeypatch, scores, fields=fields)
    best, _ = _sel(te0=8.0, te1=28.0)
    assert best == smallest


def test_a_small_intercept_of_a_wrong_branch_is_not_taken_for_rounding(monkeypatch):
    """Near an integer te0/dTE, a wrong branch leaves little."""
    te0, te1 = 20.0, 39.999
    step = _branch_intercept_step(te0, te1)
    assert 1e-4 < step < 1e-3
    _patch_scores(
        monkeypatch, {-1: step, 0: step, 1: 1e-7}, fields={-1: 1.0, 0: 1.0, 1: 40.0}
    )
    best, _ = _sel(te0=te0, te1=te1)
    assert best == 1


@pytest.mark.parametrize("tes", [(8.0, 28.0), (12.0, 42.0)])
def test_field_is_right_with_a_first_echo_below_half_the_spacing(tes):
    """All three branches fit there, and no frame must land on a wrong one."""
    rng = np.random.default_rng(3)
    grid = np.indices((16, 16, 16)) - 7.5
    ball = (grid**2).sum(axis=0) < 7**2
    te0, te1 = (np.float32(te) for te in tes)
    # below this, all three fit
    limit = 500 / tes[0] - 1000 / (tes[1] - tes[0])
    for middle in np.linspace(-0.9 * limit, 0.9 * limit, 72):
        field = middle + np.tensordot(rng.uniform(-0.1, 0.1, 3), grid, axes=1)
        offset = rng.uniform(-3, 3) + np.sin(grid[1] / 9)
        noise = rng.normal(0, 0.01, (2, 2, *ball.shape))
        echoes = [
            ball * np.exp(-te / 45 + 1j * (offset + 2 * np.pi * field * te / 1000))
            + real
            + 1j * imaginary
            for te, (real, imaginary) in zip(tes, noise, strict=True)
        ]
        mag0, mag1 = (np.abs(echo).astype(np.float32) for echo in echoes)
        phase0, phase1 = (np.angle(echo).astype(np.float32) for echo in echoes)
        _, _, pair = _mcpc_3d_s(
            mag0, mag1, phase0, phase1, te0, te1, ball, voxel_mask=ball
        )
        found = 1000 * (pair[..., 1] - pair[..., 0]) / (2 * np.pi * (te1 - te0))
        assert abs(np.median((found - field)[ball])) < 1


def test_branch_selector_noop_when_nothing_fits(monkeypatch):
    """Every candidate carries roughly a full step of intercept, so none of them
    explains the phase. A failed fit is not evidence for any branch, so change
    nothing rather than take the least-bad one."""
    _patch_scores(monkeypatch, {-1: 1.71, 0: 1.80, 1: 1.74})
    best, _ = _sel()
    assert best == 0


def test_branch_selector_recovers_injected_wrap(test_data):
    """End-to-end: shift the unwrapped difference by a known number of wraps and
    confirm the selector undoes it, landing on the same phase offset."""
    from warpkit._core import romeo_unwrap3d
    from warpkit.utilities import create_brain_mask, rescale_phase

    phase, mag, tes = test_data["phase"], test_data["mag"], test_data["tes"]
    tes = np.asarray(tes, dtype=np.float32)
    raw = np.stack([p.dataobj[..., 0] for p in phase], axis=-1)
    mn = min(float(np.asarray(p.dataobj[..., 0]).min()) for p in phase)
    mx = max(float(np.asarray(p.dataobj[..., 0]).max()) for p in phase)
    ph = rescale_phase(raw, min=mn, max=mx).astype(np.float32)
    mg = np.stack([m.dataobj[..., 0] for m in mag], axis=-1).astype(np.float32)

    mag0, mag1 = mg[..., 0], mg[..., 1]
    phase0, phase1 = ph[..., 0], ph[..., 1]
    mask = create_brain_mask(mag0, 3)
    score_mask = create_brain_mask(mag0, -2)

    unwrapped_diff = romeo_unwrap3d(
        phase=wrap_phase(phase1 - phase0),
        weights="romeo",
        mag=mag0 * mag1,
        mask=mask,
        correct_global=True,
    )

    for injected in (-1, 0, 1):
        best, scores = _select_branch(
            unwrapped_diff + 2 * np.pi * injected,
            phase0,
            phase1,
            mag0,
            mag1,
            tes[0],
            tes[1],
            mask,
            score_mask,
        )
        assert best == -injected, f"injected {injected}, got {best} (scores={scores})"


def _branch_flip_frame(branch_flip_data, index):
    """Reconstruct one fixture frame's selector inputs, as _mcpc_3d_s would."""
    from warpkit._core import romeo_unwrap3d
    from warpkit.utilities import create_brain_mask, rescale_phase

    phase, mag = branch_flip_data["phase"], branch_flip_data["mag"]
    tes = np.asarray(branch_flip_data["tes"], dtype=np.float32)
    mn = min(float(np.asarray(p.dataobj[..., 0]).min()) for p in phase)
    mx = max(float(np.asarray(p.dataobj[..., 0]).max()) for p in phase)
    ph = rescale_phase(
        np.stack([p.dataobj[..., index] for p in phase], axis=-1), min=mn, max=mx
    ).astype(np.float32)
    mg = np.stack([m.dataobj[..., index] for m in mag], axis=-1).astype(np.float32)
    mag0, mag1 = mg[..., 0], mg[..., 1]
    phase0, phase1 = ph[..., 0], ph[..., 1]
    mask = create_brain_mask(mag0, 3)
    score_mask = create_brain_mask(mag0, -2)
    unwrapped_diff = romeo_unwrap3d(
        phase=wrap_phase(phase1 - phase0),
        weights="romeo",
        mag=mag0 * mag1,
        mask=mask,
        correct_global=True,
    )
    # ordered to splat straight into _select_branch / _evaluate_branch
    return (
        unwrapped_diff,
        phase0,
        phase1,
        mag0,
        mag1,
        tes[0],
        tes[1],
        mask,
        score_mask,
    )


@pytest.mark.parametrize("index", [0, 1])
def test_branch_selector_fixes_correct_global_flip(branch_flip_data, index):
    """Regression: `ds006131` sub-20828, a real ``correct_global`` branch flip.

    Frame 0 is healthy and must be left alone; frame 1 is one of the 19 frames
    (of 243) where ROMEO's ballot tipped and the dual-echo field jumped a full
    40.44 Hz wrap. The selector must return +1 there to undo it.

    Before the field prior was in place this run produced 34 wrap-sized steps
    in the field time series with a 35.9 Hz maximum; afterwards, zero, with a
    1.5 Hz maximum.
    """
    args = _branch_flip_frame(branch_flip_data, index)
    best, scores = _select_branch(*args)
    expected = branch_flip_data["expected_branch"][index]
    assert best == expected, f"frame {index}: got {best}, want {expected} ({scores})"


def test_branch_flip_frame_is_a_genuine_tie(branch_flip_data):
    """The intercept test alone cannot fix the flip -- it needs the field prior.

    On the broken frame, branch 0 and branch +1 are *both* through-origin at
    ~1e-7 while branch -1 carries most of a step. Any rule that only classifies
    by intercept has to defer here, which would leave the 40 Hz error in place.
    This is the evidence for keeping the tiebreaker, so pin it.
    """
    args = _branch_flip_frame(branch_flip_data, 1)
    diff, phase0, phase1, mag0, _, te0, te1, mask, score_mask = args
    step = _branch_intercept_step(te0, te1)
    scores = {
        n: _phase_offset._evaluate_branch(
            n, diff, phase0, phase1, mag0, te0, te1, mask, score_mask
        )[0]
        for n in (-1, 0, 1)
    }
    cutoff = min(max(scores.values()), step) / 2
    fits = sorted(n for n, s in scores.items() if s < cutoff)
    assert fits == [0, 1], f"expected a 0/+1 tie, got {fits} from {scores}"


def test_romeo_unwrap3d_rejects_unknown_weight_preset():
    """`weights` is a preset name string; only "romeo" is supported."""
    from warpkit._core import romeo_unwrap3d

    phase = np.zeros((3, 3, 3), dtype=np.float32)
    mag = np.ones_like(phase)
    mask = np.ones(phase.shape, dtype=bool)
    with pytest.raises(Exception, match='only the "romeo" weight preset'):
        romeo_unwrap3d(phase, "ramen", mag, mask)


@pytest.mark.parametrize("index", [0, 1])
def test_mcpc_3d_s_returns_the_selected_branch(branch_flip_data, index):
    """_mcpc_3d_s returns the selected branch's phase offset and its unwrap of
    the first two echoes with the offset removed."""
    from warpkit._phase_offset import _mcpc_3d_s

    _, phase0, phase1, mag0, mag1, te0, te1, mask, score_mask = _branch_flip_frame(
        branch_flip_data, index
    )
    args = (mag0, mag1, phase0, phase1, te0, te1, mask)
    offset, unwrapped_diff, pair = _mcpc_3d_s(*args, voxel_mask=score_mask)
    expected_offset = wrap_phase(phase0 - ((te0 * unwrapped_diff) / (te1 - te0)))
    assert offset.tobytes() == expected_offset.tobytes()

    # whole turns away from the wrapped phase
    phases = np.stack([phase0, phase1], axis=-1) - offset[..., np.newaxis]
    assert pair.shape == phases.shape
    assert np.abs(wrap_phase(pair - phases)).max() < 1e-5


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("n_wraps", [-1, 1])
def test_branches_share_one_spatial_unwrap(branch_flip_data, index, n_wraps):
    """Deriving a branch's first echo from branch 0 gives what unwrapping it
    spatially does."""
    from warpkit._core import romeo_unwrap4d

    diff, phase0, phase1, mag0, mag1, te0, te1, mask, score_mask = _branch_flip_frame(
        branch_flip_data, index
    )
    _, offset, _, pair = _phase_offset._evaluate_branch(
        n_wraps, diff, phase0, phase1, mag0, te0, te1, mask, score_mask
    )
    phases = np.stack([phase0, phase1], axis=-1) - offset[..., np.newaxis]
    expected = romeo_unwrap4d(
        phase=wrap_phase(phases),
        tes=np.array([te0, te1], dtype=np.float32),
        weights="romeo",
        mag=np.stack([mag0, mag1], axis=-1),
        mask=mask,
    )
    np.testing.assert_allclose(pair[mask, 0], expected[mask, 0], atol=1e-4)


def test_unwrap_phases_echo_order_does_not_change_results(test_data):
    """Echoes given out of echo-time order give the same result as sorted
    input, with the unwrapped echoes returned in the order given."""
    frames = [0, 1]
    order = [1, 0, 2]
    phase, mag, tes = test_data["phase"], test_data["mag"], test_data["tes"]
    sorted_uw, sorted_masks = unwrap_phases(phase, mag, tes, frames=frames, n_cpus=1)
    shuffled_uw, shuffled_masks = unwrap_phases(
        [phase[i] for i in order],
        [mag[i] for i in order],
        [tes[i] for i in order],
        frames=frames,
        n_cpus=1,
    )
    assert_allclose(shuffled_masks.get_fdata(), sorted_masks.get_fdata())
    for out_pos, in_pos in enumerate(order):
        assert_allclose(
            shuffled_uw[out_pos].get_fdata(), sorted_uw[in_pos].get_fdata(), atol=1e-5
        )

    sorted_fmaps = unwrap_and_compute_field_maps(
        phase, mag, tes, frames=frames, n_cpus=1
    )
    shuffled_fmaps = unwrap_and_compute_field_maps(
        [phase[i] for i in order],
        [mag[i] for i in order],
        [tes[i] for i in order],
        frames=frames,
        n_cpus=1,
    )
    assert_allclose(shuffled_fmaps.get_fdata(), sorted_fmaps.get_fdata(), atol=1e-4)


def _temporal_reference(unwrapped_data, unwrapped_echo_1, tes, mag, t, masks, thr):
    """The temporal consistency check written with numpy."""
    from warpkit.model import weighted_regression
    from warpkit.utilities import create_brain_mask

    brain_mask = create_brain_mask(mag[np.argmin(tes)].dataobj[..., t], -1)
    corr = np.corrcoef(unwrapped_echo_1[brain_mask, :], rowvar=False)[t]
    indices = np.where(corr > thr)[0]
    mask = masks[..., t] > 0
    inside = masks[mask][:, indices] > 0
    alike = np.where(inside, unwrapped_echo_1[mask][:, indices], np.float32(0))
    mean_voxels = alike.sum(axis=-1) / np.count_nonzero(inside, axis=-1)
    mean_voxels = mean_voxels.astype(np.float32)
    int_map = np.round((mean_voxels - unwrapped_echo_1[mask, t]) / (2 * np.pi))
    unwrapped_data[mask, 0, t] += 2 * np.pi * int_map.astype(int)
    weights_mat = np.stack([m.dataobj[..., t] for m in mag], axis=-1)[mask].T
    x_mat = tes[:, np.newaxis]
    for echo in range(1, unwrapped_data.shape[-2]):
        y_mat = unwrapped_data[mask, :echo, t].T
        coefficients, _ = weighted_regression(x_mat[:echo], y_mat, weights_mat[:echo])
        y_pred = coefficients * tes[echo]
        int_map = np.round((y_pred - unwrapped_data[mask, echo, t]) / (2 * np.pi))
        unwrapped_data[mask, echo, t] += 2 * np.pi * int_map.astype(int)


def _temporal_data(n_echoes, mag_dtype, seed=0):
    """Frames of two families (well and poorly correlated), with injected
    wraps, and a bright blob of magnitude for the brain mask."""
    rng = np.random.default_rng(seed)
    shape, n_frames = (14, 13, 10), 12
    tes = np.linspace(12.0, 12.0 + 20.0 * (n_echoes - 1), n_echoes)
    grid = np.stack(np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij"))
    field = 0.05 * (1.0 + grid[0] + 0.5 * grid[1] ** 2)
    other = 0.05 * (1.0 - grid[2] + grid[0] * grid[1])
    unwrapped = np.empty((*shape, n_echoes, n_frames), dtype=np.float32)
    for f in range(n_frames):
        base = field if f % 3 else other
        noise = rng.normal(0.0, 0.01, (*shape, n_echoes))
        unwrapped[..., f] = base[..., None] * tes + noise
    wraps = rng.integers(-1, 2, unwrapped.shape) * (rng.random(unwrapped.shape) < 0.1)
    unwrapped += (2 * np.pi * wraps).astype(np.float32)
    blob = np.exp(-(grid**2).sum(0) * 2.0)
    mag = []
    for e in range(n_echoes):
        data = (blob[..., None] * 3000.0 * np.exp(-tes[e] / 50.0)) + rng.uniform(
            0, 200, (*shape, n_frames)
        )
        mag.append(nib.Nifti1Image(data.astype(mag_dtype), np.eye(4)))
    masks = (rng.random((*shape, n_frames)) < 0.7).astype(np.int8)
    # as unwrapping leaves it, but not in the brain, where frames are compared
    outside = (masks == 0) & (blob[..., None] < 0.3)
    unwrapped[np.broadcast_to(outside[..., None, :], unwrapped.shape)] = 0
    return unwrapped, tes, mag, masks


@pytest.mark.parametrize("n_echoes", [2, 3, 5, 8, 9, 17])
@pytest.mark.parametrize("mag_dtype", [np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("threshold", [0.98, -1.0])
@pytest.mark.parametrize("grouped", [False, True])
def test_temporal_consistency_matches_numpy_reference(
    n_echoes, mag_dtype, threshold, grouped
):
    """The compiled check makes the same corrections as numpy
    code, bit for bit, for integer and float magnitudes, whether frames
    are alike partly (0.98) or all together (-1), and whether the frames like
    each are found one frame at a time or for all at once."""
    from warpkit._frame_groups import FrameGroups, pack_mask
    from warpkit.unwrap import check_temporal_consistency_corr
    from warpkit.utilities import create_brain_mask

    unwrapped, tes, mag, masks = _temporal_data(n_echoes, mag_dtype)
    expected = unwrapped.copy()
    echo_1 = unwrapped[..., 0, :].copy()
    echo_1_f, masks_f = np.asfortranarray(echo_1), np.asfortranarray(masks)
    frames = range(unwrapped.shape[-1])
    groups = {}
    if grouped:
        shortest = mag[0].dataobj
        packed = [pack_mask(create_brain_mask(shortest[..., t], -1)) for t in frames]
        found = FrameGroups(echo_1_f, masks_f, np.stack(packed, axis=-1), threshold)
        groups = {t: mean for b in found.batches() for t, mean in found.averages(b)}
        assert list(groups) == list(frames)
    for t in frames:
        _temporal_reference(expected, echo_1, tes, mag, t, masks, threshold)
        unwrapped[..., t] = check_temporal_consistency_corr(
            unwrapped[..., t],
            echo_1_f,
            tes,
            mag,
            t,
            t,
            masks[..., t],
            threshold=threshold,
            average=groups.get(t),
            masks=masks_f,
        )
    assert not np.array_equal(expected, _temporal_data(n_echoes, mag_dtype)[0])
    np.testing.assert_array_equal(unwrapped, expected)


def test_average_frame_groups_goes_by_the_masks():
    from warpkit._core import average_frame_groups

    rng = np.random.default_rng(4)
    # more voxels than are added at a time
    data = rng.normal(0.0, 50.0, (40, 30, 7, 9)).astype(np.float32)
    masks = rng.choice(np.array([0, 0, 1, 2], dtype=np.int8), size=data.shape)
    # a phase of 0 counts inside a mask, and no phase does outside it
    data[rng.random(data.shape) < 0.2] = 0
    members = rng.random((9, 5)) < 0.6
    members[:, 0], members[:, 1] = True, False
    averages = average_frame_groups(data, masks, members)
    for group in range(members.shape[1]):
        alike = members[:, group]
        expected = _average(data[..., alike], masks[..., alike])
        np.testing.assert_array_equal(averages[..., group], expected)
    assert np.isnan(averages[..., 1]).all()
    assert 0 < np.isnan(averages[..., 0]).sum() < 60
    assert average_frame_groups(data, masks, members[:, :0]).shape == (40, 30, 7, 0)
    with pytest.raises(ValueError, match="must be 4D"):
        average_frame_groups(data[..., 0], masks, members)
    with pytest.raises(ValueError, match="one row per frame"):
        average_frame_groups(data, masks, members[:4])
    with pytest.raises(ValueError, match="shape of echo_1"):
        average_frame_groups(data, masks[..., :8], members)
    with pytest.raises(ValueError, match="at least one voxel and frame"):
        average_frame_groups(data[..., :0], masks[..., :0], members[:0])


def _average(frames, masks) -> np.ndarray:
    """Average over the last axis of the values in the masks, added in order."""
    total = np.zeros(frames.shape[:3], dtype=np.float32)
    for f in range(frames.shape[-1]):
        total += np.where(masks[..., f] > 0, frames[..., f], np.float32(0))
    with np.errstate(invalid="ignore"):
        average = total / np.count_nonzero(masks, axis=-1)
    return average.astype(np.float32)


def test_masks_that_differ_do_not_shift_a_voxel():
    """Frames that leave a voxel out have no say in it."""
    from warpkit._frame_groups import FrameGroups, pack_mask
    from warpkit.unwrap import check_temporal_consistency_corr

    shape, n_frames = (12, 11, 9), 20
    tes = np.array([10.0, 20.0])
    ramp = np.linspace(0.5, 4.5, int(np.prod(shape))).reshape(shape)
    unwrapped = np.empty((*shape, 2, n_frames), dtype=np.float32, order="F")
    unwrapped[..., 0, :] = ramp[..., None]
    unwrapped[..., 1, :] = 2 * ramp[..., None]
    # one voxel with a phase of more than pi, in the masks of two frames only
    edge = (11, 5, 5)
    assert ramp[edge] > np.pi
    masks = np.ones((*shape, n_frames), dtype=np.int8)
    masks[(*edge, slice(2, None))] = 0
    unwrapped[(*edge, slice(None), slice(2, None))] = 0
    # a third holds it one turn too high
    masks[(*edge, 2)] = 1
    unwrapped[(*edge, slice(None), 2)] = ramp[edge] * tes / 10 + 2 * np.pi

    brain = np.ones(shape, dtype=bool)
    brain[-1] = False
    echo_1 = np.asfortranarray(unwrapped[..., 0, :])
    # counting the frames that leave it out would move the ones that agree
    assert ramp[edge] - echo_1[edge].mean() > np.pi
    packed = np.stack([pack_mask(brain)] * n_frames, axis=-1)
    mag = [nib.Nifti1Image(np.ones((*shape, n_frames), np.float32), np.eye(4))] * 2
    groups = FrameGroups(echo_1, np.asfortranarray(masks), packed)
    for batch in groups.batches():
        for t, average in groups.averages(batch):
            fixed = check_temporal_consistency_corr(
                unwrapped[..., t],
                echo_1,
                tes,
                mag,
                t,
                t,
                masks[..., t],
                average=average,
            )
            expected = np.stack([ramp, 2 * ramp], axis=-1) * (masks[..., t, None] > 0)
            assert_allclose(fixed, expected, atol=1e-5)


@pytest.mark.parametrize("grouped", [False, True])
def test_a_phase_of_zero_inside_the_mask_counts(grouped):
    """Frames of 0 and 4 rad average to 2, which moves neither by a turn."""
    from warpkit._frame_groups import FrameGroups, pack_mask
    from warpkit.unwrap import check_temporal_consistency_corr

    shape = (12, 11, 9)
    ramp = np.linspace(0.5, 4.5, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    echo_1 = np.stack([ramp, ramp], axis=-1).copy(order="F")
    # outside the brain, where frames are not compared
    voxel = (0, 5, 4)
    echo_1[voxel] = 0, 4
    masks = np.ones(echo_1.shape, dtype=np.int8, order="F")
    mag_data = np.ones(echo_1.shape, np.float32)
    mag_data[2:-2, 2:-2, 2:-2] = 100
    mag = [nib.Nifti1Image(mag_data, np.eye(4))] * 2
    averages: dict[int, np.ndarray] = {}
    if grouped:
        packed = np.stack([pack_mask(mag_data[..., 0] > 1)] * 2, axis=-1)
        groups = FrameGroups(echo_1, masks, packed)
        averages = {t: a for b in groups.batches() for t, a in groups.averages(b)}
        assert averages[0][voxel] == 2
    for t in range(2):
        frame = np.stack([echo_1[..., t], 2 * echo_1[..., t]], axis=-1)
        fixed = check_temporal_consistency_corr(
            frame,
            echo_1,
            [10.0, 20.0],
            mag,
            t,
            t,
            masks[..., t],
            average=averages.get(t),
            masks=masks,
        )
        np.testing.assert_array_equal(fixed, frame)


def test_whole_turns_between_echoes_are_removed(monkeypatch):
    """An echo that ``echo_turns`` finds off is shifted inside the mask."""
    shape = (12, 12, 10, 3)
    tes = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    mag = np.zeros(shape, np.float32, order="F")
    mag[2:-2, 2:-2, 2:-2] = 100
    phase = np.broadcast_to(0.05 * tes, shape).astype(np.float32, order="F")
    mask = mag[..., 0] > 0

    def run():
        return unwrap_module.unwrap_phase(phase.copy("F"), mag, tes, mask, False)[0]

    expected = run()
    monkeypatch.setattr(unwrap_module, "echo_turns", lambda *_: [0, 0, 2])
    shift = run() - expected
    assert not shift[..., :2].any() and not shift[~mask].any()
    assert_allclose(shift[mask, 2], 4 * np.pi, atol=1e-5)


def _many_frames(n_frames):
    """First echoes of three kinds of frame, brain masks that differ, and which
    frames are alike according to numpy."""
    rng = np.random.default_rng(9)
    shape = (20, 17, 11)
    kinds = rng.normal(0.0, 2.0, (*shape, 3))
    echo_1 = kinds[..., rng.integers(0, 3, n_frames)]
    echo_1 = echo_1 + 5 + rng.normal(0.0, 0.2, echo_1.shape)
    echo_1 = np.asfortranarray(echo_1.astype(np.float32))
    masks = np.zeros(echo_1.shape, dtype=bool)
    masks[3:-3, 3:-3, 2:-2] = True
    masks ^= rng.random(masks.shape) < 0.02
    # a frame that is constant in its brain mask is like no other
    echo_1[masks[..., 5], 5] = 0.1
    with np.errstate(invalid="ignore"):
        alike = [
            np.atleast_2d(np.corrcoef(echo_1[masks[..., t], :].T))[t] > 0.98
            for t in range(n_frames)
        ]
    return echo_1, masks, np.stack(alike, axis=-1)


@pytest.mark.parametrize("n_batch", [1, 7, 16])
def test_correlated_frames_match_corrcoef(n_batch):
    from warpkit._core import correlated_frames

    echo_1, masks, alike = _many_frames(40)
    assert 0.2 < alike.mean() < 0.5
    for start in range(0, 40, n_batch):
        batch = slice(start, start + n_batch)
        found = correlated_frames(echo_1, start, masks[..., batch])
        np.testing.assert_array_equal(found, alike[:, batch])


def test_correlated_frames_without_a_brain_are_alike_to_none():
    from warpkit._core import correlated_frames

    echo_1 = np.random.default_rng(0).normal(size=(4, 4, 4, 3)).astype(np.float32)
    masks = np.zeros((4, 4, 4, 2), dtype=bool)
    assert not correlated_frames(echo_1, 0, masks).any()
    masks[..., 1] = True
    found = correlated_frames(echo_1, 1, masks)
    np.testing.assert_array_equal(found, [[0, 0], [0, 0], [0, 1]])
    with pytest.raises(ValueError, match="past the last frame"):
        correlated_frames(echo_1, 2, masks)
    with pytest.raises(ValueError, match="same spatial shape"):
        correlated_frames(echo_1, 0, masks[:2])


@pytest.mark.parametrize("n_cpus", [1, 3])
@pytest.mark.parametrize("n_frames", [6, 75])
def test_frame_groups_do_not_depend_on_the_cpus(n_cpus, n_frames):
    from warpkit._frame_groups import FrameGroups, pack_mask
    from warpkit.concurrency import cpu_limit

    echo_1, masks, alike = _many_frames(n_frames)
    inside = np.random.default_rng(1).integers(0, 3, echo_1.shape, dtype=np.int8)
    inside = np.asfortranarray(inside)
    packed = np.stack([pack_mask(masks[..., t]) for t in range(n_frames)], axis=-1)
    with cpu_limit(n_cpus):
        groups = FrameGroups(echo_1, inside, packed)
        batches = groups.batches()
        assert [t for batch in batches for t in batch] == list(range(n_frames))
        for batch in batches:
            for t, average in groups.averages(batch):
                like_t = alike[:, t]
                expected = _average(echo_1[..., like_t], inside[..., like_t])
                np.testing.assert_array_equal(average, expected)


@pytest.mark.parametrize("n_echoes", [1, 2, 3, 4, 7, 8, 9, 16, 17, 40, 129, 200])
@pytest.mark.parametrize("mag_dtype", [np.uint16, np.float32, np.float64])
def test_compute_field_map_matches_weighted_regression(n_echoes, mag_dtype):
    """The compiled fit gives weighted_regression's slopes bit for bit at any
    number of echoes (numpy sums 8 or more pairwise, and splits more than 128
    in halves), including voxels whose weights are all zero."""
    from warpkit.model import weighted_regression
    from warpkit.unwrap import compute_field_map

    rng = np.random.default_rng(n_echoes)
    shape = (7, 6, 5)
    tes = np.linspace(10.0, 70.0, n_echoes).astype(np.float32)
    phase = rng.normal(0.0, 30.0, (*shape, n_echoes)).astype(np.float32)
    data = rng.uniform(0, 4000, (*shape, n_echoes, 2)).astype(mag_dtype)
    data[0, 0, 0] = 0
    mag = [nib.Nifti1Image(data[..., e, :], np.eye(4)) for e in range(n_echoes)]
    got = compute_field_map(phase, mag, n_echoes, tes[:, None], 1)

    weights = data[..., 1].astype(np.float32).reshape(-1, n_echoes).T
    y = phase.reshape(-1, n_echoes).T
    expected = weighted_regression(tes[:, None], y, weights)[0].reshape(shape)
    expected *= 1000 / (2 * np.pi)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))


@pytest.mark.parametrize("n_echoes", [3, 9, 20])
@pytest.mark.parametrize(
    ("w_dtype", "x_dtype"),
    [(np.uint16, np.float64), (np.uint16, np.float32), (np.float64, np.float32)],
)
def test_phase_slopes_matches_weighted_regression_dtypes(w_dtype, x_dtype, n_echoes):
    """The precision flags reproduce numpy's promotion of w * x and w * y."""
    from warpkit._core import phase_slopes
    from warpkit.model import weighted_regression
    from warpkit.unwrap import _regression_precision

    rng = np.random.default_rng(3)
    tes = np.linspace(11.0, 48.25, n_echoes).astype(x_dtype)
    phase = rng.normal(0.0, 30.0, (5, 4, 3, n_echoes)).astype(np.float32)
    weights = rng.uniform(0, 4000, phase.shape).astype(w_dtype)
    got = phase_slopes(
        phase, weights, tes, **_regression_precision(weights, tes, phase)
    )
    expected = weighted_regression(
        tes[:, None],
        phase.reshape(-1, n_echoes).T,
        weights.reshape(-1, n_echoes).T,
    )[0].reshape(phase.shape[:3])
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))


@pytest.mark.parametrize("n_echoes", [3, 8, 9, 12, 17, 40, 129])
@pytest.mark.parametrize("w_dtype", [np.uint16, np.float32, np.float64])
def test_phase_slopes_single_voxel_matches_weighted_regression(w_dtype, n_echoes):
    """With one voxel numpy's (echo, 1) arrays are contiguous both ways and it
    sums the fit pairwise as well; the compiled fit follows it."""
    from warpkit._core import phase_slopes
    from warpkit.model import weighted_regression
    from warpkit.unwrap import _regression_precision

    rng = np.random.default_rng(n_echoes)
    tes = np.linspace(10.0, 70.0, n_echoes).astype(np.float32)
    for _ in range(50):
        phase = rng.normal(0.0, 30.0, (1, 1, 1, n_echoes)).astype(np.float32)
        weights = rng.uniform(0, 4000, phase.shape).astype(w_dtype)
        got = phase_slopes(
            phase, weights, tes, **_regression_precision(weights, tes, phase)
        )
        expected = weighted_regression(
            tes[:, None], phase.reshape(1, n_echoes).T, weights.reshape(1, n_echoes).T
        )[0].reshape(1, 1, 1)
        assert got.tobytes() == expected.tobytes()


def test_phase_slopes_rejects_mismatched_shapes():
    from warpkit._core import phase_slopes

    phase = np.zeros((2, 2, 2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="same shape as phase"):
        phase_slopes(phase, np.zeros((2, 2, 2, 2)), np.ones(3))
    with pytest.raises(ValueError, match="one entry per echo"):
        phase_slopes(phase, np.zeros(phase.shape), np.ones(2))
    with pytest.raises(ValueError, match="must be 4D"):
        phase_slopes(phase[..., 0], np.zeros((2, 2, 2)), np.ones(3))


def test_temporal_consistency_rejects_bad_arguments():
    from warpkit._core import temporal_consistency

    frame = np.zeros((2, 2, 2, 3), dtype=np.float32)
    total = np.zeros((2, 2, 2), dtype=np.float32)
    mask = np.ones((2, 2, 2), dtype=bool)
    weights = np.ones(frame.shape)
    with pytest.raises(ValueError, match="same spatial shape"):
        temporal_consistency(frame, total[:1], mask, weights, np.ones(3))
    with pytest.raises(ValueError, match="same spatial shape"):
        temporal_consistency(frame, total, mask[:1], weights, np.ones(3))
    with pytest.raises(ValueError, match="one entry per echo"):
        temporal_consistency(frame, total, mask, weights, np.ones(2))
    with pytest.raises(ValueError, match="must be 4D"):
        temporal_consistency(total, total, mask, weights, np.ones(3))


def test_rank_k_reconstruction_matches_svd():
    from warpkit._svd_filter import _rank_k_factors

    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, (500, 3)) @ rng.normal(0.0, 1.0, (3, 20))
    x += rng.normal(0.0, 0.01, x.shape)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    for k in (1, 3, 20):
        expected = (u[:, :k] * s[:k]) @ vt[:k]
        left, right = _rank_k_factors(x, k)
        assert_allclose(left @ right, expected, atol=1e-9)


def _svd_filtering_reference(field_maps, new_masks, voxel_size, n_frames, bf, sf):
    """The original per-frame loop implementation of svd_filtering."""
    from scipy.ndimage import gaussian_filter

    def replace(union_mask, recon, select):
        recon_img = np.zeros(field_maps.shape, dtype=np.float32)
        recon_img[union_mask] = recon
        for i in range(field_maps.shape[-1]):
            field_maps[select[..., i], i] = recon_img[select[..., i], i]

    union_mask = np.sum(new_masks, axis=-1) > 0
    if new_masks.max() == 2 and n_frames >= np.max(bf):
        smoothed = np.zeros(field_maps.shape, dtype=np.float32)
        sigma = (4 / voxel_size) / 2.355
        for i in range(field_maps.shape[-1]):
            smoothed[..., i] = gaussian_filter(field_maps[..., i], sigma=sigma)
        for k, source in ((bf[0], smoothed), (bf[1], None)):
            data = (source if source is not None else field_maps)[union_mask]
            u, s, vt = np.linalg.svd(data, full_matrices=False)
            replace(union_mask, np.dot(u[:, :k] * s[:k], vt[:k, :]), new_masks == 1)
    if n_frames >= sf:
        u, s, vt = np.linalg.svd(field_maps[union_mask], full_matrices=False)
        replace(union_mask, np.dot(u[:, :sf] * s[:sf], vt[:sf, :]), new_masks > 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_svd_filtering_matches_reference(dtype):
    """svd_filtering reproduces the original loop implementation, which used
    full SVDs, to float32 precision (the reconstructions come from the Gram
    matrix's eigenvectors instead)."""
    rng = np.random.default_rng(7)
    shape = (9, 8, 7, 12)
    field_maps = rng.normal(0.0, 20.0, shape).astype(dtype)
    new_masks = rng.choice(np.array([0, 1, 2], dtype=np.int8), size=shape)
    expected = field_maps.copy()
    _svd_filtering_reference(expected, new_masks, 2.0, 12, (1, 5), 10)
    svd_filtering(field_maps, new_masks, 2.0, 12, (1, 5), 10)
    assert field_maps.dtype == dtype
    # values are ~N(0, 20); float32 rounding of them is ~1e-6
    assert_allclose(field_maps, expected, rtol=0, atol=5e-5)


def test_svd_filtering_rounds_reconstruction_to_float32():
    field_maps = np.full((1, 1, 1, 1), 1 + 2**-30, dtype=np.float64)
    new_masks = np.ones((1, 1, 1, 1), dtype=np.int8)
    svd_filtering(field_maps, new_masks, 2.0, 1, (1, 5), 1)
    assert field_maps[0, 0, 0, 0] == 1.0


# ---------------------------------------------------------------------------
# decompressing gzipped inputs once
# ---------------------------------------------------------------------------


def _load(path) -> nib.Nifti1Image:
    return nib.Nifti1Image.from_filename(path)


def _file_like(img: nib.Nifti1Image) -> str:
    assert isinstance(img.dataobj, ArrayProxy)
    return str(img.dataobj.file_like)


def test_decompressed_inputs_read_the_same_data(tmp_path):
    from warpkit._inputs import _decompressed_inputs

    rng = np.random.default_rng(0)
    data = rng.integers(0, 4000, (5, 4, 3, 6)).astype(np.int16)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    gz = nib.Nifti1Image(data, affine)
    gz.header.set_data_dtype(np.int16)
    gz.header.set_slope_inter(0.5, 3.0)
    nib.save(gz, tmp_path / "a.nii.gz")
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "b.nii")
    in_memory = nib.Nifti1Image(data.astype(np.float32), affine)
    imgs = [_load(tmp_path / "a.nii.gz"), _load(tmp_path / "b.nii"), in_memory]

    with _decompressed_inputs(imgs, 2) as out:
        assert out[1] is imgs[1] and out[2] is imgs[2]
        assert out[0] is not imgs[0]
        assert not _file_like(out[0]).endswith(".gz")
        assert out[0].header is not None
        np.testing.assert_array_equal(out[0].affine, imgs[0].affine)
        for f in range(data.shape[-1]):
            np.testing.assert_array_equal(
                out[0].dataobj[..., f], imgs[0].dataobj[..., f]
            )
        copy = Path(_file_like(out[0]))
        assert copy.exists()
    assert not copy.exists()


def test_decompressed_inputs_skips_when_space_is_short(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    from warpkit._inputs import _decompressed_inputs

    nib.save(
        nib.Nifti1Image(np.zeros((4, 4, 4, 2), np.float32), np.eye(4)),
        tmp_path / "a.nii.gz",
    )
    imgs = [_load(tmp_path / "a.nii.gz")]
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with _decompressed_inputs(imgs, 1) as out:
        assert out[0] is imgs[0]


def test_decompressed_inputs_passes_through_plain_inputs():
    from warpkit._inputs import _decompressed_inputs

    imgs = [nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4))]
    with _decompressed_inputs(imgs, 1) as out:
        assert out[0] is imgs[0]


# ---------------------------------------------------------------------------
# phase_in_radians
# ---------------------------------------------------------------------------


def _frames_given_to_romeo(monkeypatch, phase, **kwargs) -> np.ndarray:
    """Run unwrap_phases on 2 echoes; return the phase of its first frame."""
    given = []

    def record(phase_data, *args, **kwargs):
        given.append(phase_data.copy())
        mask = np.ones(phase_data.shape[:3], dtype=np.int8)
        return phase_data, mask, mask.astype(bool)

    monkeypatch.setattr("warpkit.unwrap._unwrap_frame", record)
    mag = [nib.Nifti1Image(np.ones(p.shape, np.float32), p.affine) for p in phase]
    unwrap_phases(phase, mag, [10.0, 20.0], n_cpus=1, **kwargs)
    return given[0]


def _radians(low: float, high: float) -> list[nib.Nifti1Image]:
    values = np.linspace(low, high, 64, dtype=np.float32).reshape(4, 4, 4, 1)
    return [nib.Nifti1Image(values, np.eye(4)) for _ in range(2)]


@pytest.mark.parametrize(("low", "high"), [(-3.0, 3.0), (-np.pi, np.pi), (0, 6.28)])
def test_phase_in_radians_is_used_as_it_is(monkeypatch, low, high):
    phase = _radians(low, high)
    given = _frames_given_to_romeo(monkeypatch, phase, phase_in_radians=True)
    assert given.dtype == np.float32
    for echo in range(2):
        np.testing.assert_array_equal(
            given[..., echo], np.asarray(phase[echo].dataobj)[..., 0]
        )


def test_phase_is_rescaled_by_default(monkeypatch, caplog):
    given = _frames_given_to_romeo(monkeypatch, _radians(-3.0, 3.0))
    assert_allclose([given.min(), given.max()], [-np.pi, np.pi], rtol=1e-6)
    # it looks like radians, so the option is pointed out
    assert "--phase-in-radians" in caplog.text


def test_no_hint_for_scanner_units(monkeypatch, caplog):
    _frames_given_to_romeo(monkeypatch, _radians(-4096, 4095))
    assert not caplog.records


def test_phase_in_radians_refuses_scanner_units(monkeypatch):
    with pytest.raises(ValueError, match=r"from -4096 to 4095.*phase_in_radians"):
        _frames_given_to_romeo(
            monkeypatch, _radians(-4096, 4095), phase_in_radians=True
        )


def test_field_maps_do_not_depend_on_the_phase_units(test_data):
    """The same data in scanner units and in radians gives the same field maps."""
    low, high = -4096, 4094
    scanner = [
        nib.Nifti1Image(np.asarray(p.dataobj)[..., :2].astype(np.int16), p.affine)
        for p in test_data["phase"]
    ]
    # frame 0 sets the range, so give it the whole one
    for img in scanner:
        data = np.asarray(img.dataobj)
        data[0, 0, 0, 0], data[0, 0, 1, 0] = low, high
    radians = [
        nib.Nifti1Image(
            rescale_phase(np.asarray(p.dataobj), min=low, max=high).astype(np.float32),
            p.affine,
        )
        for p in scanner
    ]
    mag = [
        nib.Nifti1Image(np.asarray(m.dataobj)[..., :2], m.affine, m.header)
        for m in test_data["mag"]
    ]
    expected = unwrap_and_compute_field_maps(scanner, mag, test_data["tes"])
    result = unwrap_and_compute_field_maps(
        radians, mag, test_data["tes"], phase_in_radians=True
    )
    np.testing.assert_array_equal(
        np.asarray(result.dataobj), np.asarray(expected.dataobj)
    )


@pytest.mark.parametrize(
    ("lows", "highs", "expected"),
    [
        ([-10, -10, -9], [9, 10, 10], (-10, 10)),
        # in one echo nothing wraps, and the others just miss the ends
        ([-9.9, -9.7, -9.8], [5.0, 9.7, 9.8], (-9.9, 9.8)),
        # as many echoes at each of two values
        ([-9, -9, -10, -10], [5, 5, 10, 10], (-10, 10)),
        # one echo with an odd value
        ([-99, -10, -10], [99, 10, 10], (-10, 10)),
    ],
)
def test_phase_range_is_that_of_the_scanner(lows, highs, expected):
    from warpkit.unwrap import _phase_range

    ends = np.stack([lows, highs], axis=-1).astype(np.float64)
    images = []
    for number, (low, high) in enumerate(ends):
        # first a frame without finite values, and one that is constant in each echo
        frames = [np.full(27, np.nan), np.full(27, number), np.linspace(low, high, 27)]
        data = np.stack(frames, axis=-1).reshape(3, 3, 3, 3)
        images.append(nib.Nifti1Image(data, np.eye(4)))
    assert _phase_range(images, [0, 1, 2], in_radians=False) == expected


def test_an_echo_without_wraps_does_not_set_the_phase_range():
    """Field maps are right although no two echoes have the same highest phase."""
    shape, tes = (24, 24, 16), [10.0, 30.0, 50.0]
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij"))
    inside = (grid**2).sum(0) < 0.8
    field = 24.0 * np.exp(-((grid - 0.2) ** 2).sum(0))
    mag, phase = [], []
    for te in tes:
        angle = 2 * np.pi * field * te / 1000
        wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
        wrapped = np.where(inside, wrapped, 0) * 4096 / np.pi
        strength = np.where(inside, 1000.0 * np.exp(-te / 40), 1.0)
        for images, data in ((phase, wrapped), (mag, strength)):
            data = data[..., np.newaxis].astype(np.float32)
            images.append(nib.Nifti1Image(data, np.eye(4)))
    assert len({float(np.asarray(p.dataobj).max()) for p in phase}) == 3
    mask = nib.Nifti1Image(inside.astype(np.uint8), np.eye(4))
    imgs, masks = unwrap_phases(phase, mag, tes, mask=mask, automask=False)
    maps = compute_field_maps(imgs, masks, mag, tes, filtering=False)
    error = np.abs(np.asarray(maps.dataobj)[..., 0] - field)[inside]
    assert error.max() < 0.1


@pytest.mark.parametrize("empty_gap", [False, True])
def test_a_mask_in_pieces_gives_the_field_maps_of_a_whole_one(test_data, empty_gap):
    """Whether or not there is signal between the pieces."""
    tes = test_data["tes"]
    phase, mag = (
        [nib.Nifti1Image(np.asarray(i.dataobj)[..., :1], i.affine) for i in images]
        for images in (test_data["phase"], test_data["mag"])
    )
    _, masks = unwrap_phases(phase, mag, tes)
    whole = np.asarray(masks.dataobj)[..., 0] == 2
    centre = int(np.median(np.nonzero(whole)[2]))

    def field_map(mask, mag):
        img = nib.Nifti1Image(mask.astype(np.uint8), phase[0].affine)
        images, masks = unwrap_phases(phase, mag, tes, mask=img, automask=False)
        maps = compute_field_maps(images, masks, mag, tes, filtering=False)
        return np.asarray(maps.dataobj)[..., 0]

    expected = field_map(whole, mag)
    cut = whole.copy()
    cut[:, :, centre - 6] = False
    if empty_gap:
        data = [np.array(m.dataobj) for m in mag]
        for d in data:
            d[:, :, centre - 6] = 0
        mag = [nib.Nifti1Image(d, phase[0].affine) for d in data]
    found = field_map(cut, mag)
    assert not found[~cut].any()
    for piece in (np.s_[:, :, : centre - 6], np.s_[:, :, centre - 5 :]):
        wrong = np.abs(found - expected)[piece] > 10
        assert wrong[cut[piece]].mean() < 0.02


def test_a_mask_of_single_voxels_is_unwrapped_through_the_signal_between():
    from warpkit.unwrap import unwrap_phase

    tes = np.array([10.0, 25.0, 40.0], np.float32)
    shape = (16, 16, 12)
    # the last echo wraps at both ends
    expected = 0.04 * (np.indices(shape)[0][..., np.newaxis] - 7.5) * tes
    wrapped = np.angle(np.exp(1j * expected)).astype(np.float32)
    mag = np.full((*shape, 3), 1, np.float32)
    mag[2:-2, 2:-2, 2:-2] = 100
    mask = np.zeros(shape, dtype=bool)
    mask[3:-3:2, 3:-3:2, 3:-3:2] = True
    result, found = unwrap_phase(wrapped.copy(), mag, tes, mask, automask=False)
    np.testing.assert_array_equal(found > 0, mask)
    assert not result[~mask].any()
    assert_allclose(result[mask], expected[mask], atol=1e-4)
    # a voxel on its own has no neighbour to unwrap it against
    alone = np.zeros(shape, dtype=bool)
    alone[7, 7, 5] = True
    result, found = unwrap_phase(wrapped.copy(), mag, tes, alone, automask=False)
    assert not result.any() and not found.any()
    # signal next to the mask does not make up for none in it
    mag[mask] = 0
    result, found = unwrap_phase(wrapped.copy(), mag, tes, mask, automask=False)
    assert not result.any() and not found.any()


def test_only_masks_in_pieces_are_grown():
    from warpkit.unwrap import _join_pieces

    mask = np.zeros((20, 20, 20), dtype=bool)
    mag = np.full((*mask.shape, 3), 1000, dtype=np.float32)
    mask[4:9, 4:9, 4:9] = True
    assert _join_pieces(mask, mag) is mask
    mask[4:9, 4:9, 13:16] = True
    grown = _join_pieces(mask, mag)
    assert grown[6, 6, 4:16].all()
    assert _join_pieces(grown, mag) is grown
    # not where an echo has no signal
    mag[:, :, 10, 1] = 50
    grown = _join_pieces(mask, mag)
    assert grown[6, 6, 9]
    assert not grown[:, :, 10].any()


def test_turns_are_not_carried_through_noise_between_pieces():
    """Pieces with only noise between them are unwrapped each on its own."""
    rng = np.random.default_rng(0)
    tes, shape, n_frames = np.array([14.0, 38.0, 62.0]), (24, 24, 24), 8
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij"))
    field = 14 * grid[0] + 4 * grid[1] ** 2
    mask = np.zeros(shape, dtype=bool)
    mask[3:21, 3:21, 2:9] = mask[3:21, 3:21, 13:22] = True
    phase, mag = [], []
    for te in tes:
        signal = np.where(mask, 1000 * np.exp(-te / 40), 0)
        signal = signal * np.exp(2j * np.pi * field * te / 1000)
        noise = rng.normal(0, 10, (2, *shape, n_frames))
        data = signal[..., np.newaxis] + noise[0] + 1j * noise[1]
        for images, part in ((phase, np.angle(data)), (mag, np.abs(data))):
            images.append(nib.Nifti1Image(part.astype(np.float32), np.eye(4)))
    img = nib.Nifti1Image(mask.astype(np.uint8), np.eye(4))
    imgs, masks = unwrap_phases(
        phase, mag, tes, mask=img, automask=False, phase_in_radians=True
    )
    maps = compute_field_maps(imgs, masks, mag, tes, filtering=False)
    error = np.abs(np.asarray(maps.dataobj) - field[..., np.newaxis])[mask]
    assert (error > 10).mean(axis=0).max() < 0.01


@pytest.mark.parametrize("start", [(10, 10, 4), (10, 10, 10)], ids=["edge", "corner"])
def test_parts_of_a_mask_that_share_no_face_are_unwrapped_together(start):
    """ROMEO goes across faces only."""
    from warpkit.unwrap import unwrap_phase

    tes = np.array([14.2, 38.93, 63.66], np.float32)
    field = 3.0 * np.indices((20, 20, 20))[0]
    phase = np.stack([2 * np.pi * field * te / 1000 for te in tes], axis=-1)
    mask = np.zeros(field.shape, dtype=bool)
    mask[4:10, 4:10, 4:10] = True
    mask[tuple(slice(s, s + 6) for s in start)] = True
    wrapped = np.angle(np.exp(1j * phase)).astype(np.float32)
    mag = np.where(mask[..., None], 1000.0, 900.0).repeat(3, -1).astype(np.float32)
    result, found = unwrap_phase(wrapped, mag, tes, mask, automask=False)
    assert np.array_equal(found > 0, mask)
    slopes = np.diff(result, axis=-1)[..., 0] * 1000 / (2 * np.pi * (tes[1] - tes[0]))
    error = (slopes - field)[mask]
    assert np.ptp(error) < 1  # the same number of turns everywhere


def _object_on_zeros(inside, amplitudes, hz, tes, start, rng):
    """Phase and magnitude of an object with noise, and zeros around it."""
    phase, mag = [], []
    for te, amplitude in zip(tes, amplitudes, strict=True):
        noise = rng.normal(size=(2, *inside.shape)) * 20
        signal = amplitude * np.exp(1j * (2 * np.pi * hz * te / 1000 + start))
        signal = (signal + noise[0] + 1j * noise[1]) * inside
        phase.append(np.angle(signal))
        mag.append(np.abs(signal))
    return (np.stack(x, axis=-1).astype(np.float32) for x in (phase, mag))


def _median_field(unwrapped, tes, where):
    turns = (unwrapped[..., 1] - unwrapped[..., 0])[where] / (2 * np.pi)
    return np.median(turns) * 1000 / (tes[1] - tes[0])


@pytest.mark.parametrize("blank", ["both", "phase", "phase at -pi"])
@pytest.mark.parametrize("field", [-16.0, 8.0, 16.0])
def test_the_automask_is_not_the_background_of_a_stripped_image(field, blank):
    """The object has a rim of noise, as brains do.

    The constant phase around it is of perfect quality, and has more voxels.
    """
    tes = np.array([14.2, 38.93, 63.66], np.float32)
    grid = np.indices((44, 44, 44)) - 21.5
    radius = np.sqrt((grid**2).sum(axis=0))
    core, inside = radius < 13, radius < 16
    hz = field + 0.3 * grid[0] + 2 * np.sin(grid[1] / 6)
    amplitudes = [np.where(core, 1000 * np.exp(-te / 40), 0) for te in tes]
    rng = np.random.default_rng(3)
    phase, mag = _object_on_zeros(inside, amplitudes, hz, tes, 1, rng)
    if blank != "both":
        mag[~inside] = np.abs(rng.normal(size=(np.count_nonzero(~inside), 3))) * 20
    if blank == "phase at -pi":
        phase[~inside] = -np.pi
    everywhere = np.ones(inside.shape, bool)
    unwrapped, mask = unwrap_phase(phase, mag, tes, everywhere)
    assert (mask[core] > 0).all()
    assert np.mean(mask[~inside] > 0) < 0.2
    expected = np.median(hz[core])
    assert_allclose(_median_field(unwrapped, tes, core), expected, atol=0.2)


def test_a_mask_that_reaches_into_zeros_gives_the_same_field():
    """A field near the largest that can be told from one a turn away."""
    tes = np.array([14.2, 38.93, 63.66], np.float32)
    grid = np.indices((40, 40, 40)) - 19.5
    inside = np.sqrt((grid**2).sum(axis=0)) < 10
    hz = 18 + 0.5 * grid[0] + 2 * np.sin(grid[1] / 4)
    amplitudes = 1000 * np.exp(-tes / 40)
    everywhere = np.ones(inside.shape, bool)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        phase, mag = _object_on_zeros(inside, amplitudes, hz, tes, seed, rng)
        unwrapped, _ = unwrap_phase(phase, mag, tes, everywhere, automask=False)
        expected = np.median(hz[inside])
        assert_allclose(_median_field(unwrapped, tes, inside), expected, atol=0.2)

"""
Tests for warpkit's Rust port of ROMEO (phase unwrapping + voxel quality).

Test strategy mirrors ROMEO.jl v1.0.0's own test suite:

- Literal-golden tests (`test_unwrap_1d_literals`, `test_weight_calc_literals`)
  port numeric constants directly from upstream `dsp_tests.jl` and
  `specialcases.jl`.
- Property tests (`test_unwrap3d_property`, `test_unwrap4d_property`) replay
  the `mri.jl` strategy: an unwrapped result must differ from the wrapped input
  by exact multiples of 2π inside the mask.
- Behavioral tests (`test_voxelquality_behavior`) mirror `voxelquality.jl`:
  outputs must be finite, in [0, 1], and differ across kwarg variants.

The Phase.nii + Mag.nii volumes under `tests/data/romeo/` are copied from
ROMEO.jl's `test/data/small/` at commit 9faef5bb (MIT, attribution in
src/romeo/LICENSE).
"""

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

ROMEO_TEST_DATA = Path(__file__).parent / "data" / "romeo"


def _load_nii(path: Path) -> np.ndarray:
    """Load a NIfTI file as float32, bypassing the slope=NaN header that
    ROMEO's bundled test data ships with."""
    img = nib.load(str(path))
    # nibabel's base type signature doesn't promise `.dataobj`; narrow to
    # Nifti1Image since these are concretely .nii files. `.get_unscaled()` is
    # on ArrayProxy but nibabel's stubs type dataobj as ArrayLike.
    assert isinstance(img, nib.Nifti1Image)
    return np.asarray(img.dataobj.get_unscaled(), dtype=np.float32)  # pyright: ignore[reportAttributeAccessIssue]


@pytest.fixture(scope="module")
def phase4d() -> np.ndarray:
    """Synthetic phase volume from ROMEO.jl, shape (51, 51, 41, 3), float32, wrapped to [-π, π]."""
    return _load_nii(ROMEO_TEST_DATA / "Phase.nii")


@pytest.fixture(scope="module")
def mag4d() -> np.ndarray:
    """Matching magnitude volume, shape (51, 51, 41, 3), float32, non-negative."""
    return _load_nii(ROMEO_TEST_DATA / "Mag.nii")


# ---------------------------------------------------------------------------
# Literal goldens — ported from ROMEO.jl test/dsp_tests.jl
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wrapped",
    [
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2 + 2 * np.pi, 0.3, 0.4],
        [0.1, 0.2 - 2 * np.pi, 0.3, 0.4],
        [0.1, 0.2 - 2 * np.pi, 0.3 - 2 * np.pi, 0.4],
        [0.1 + 2 * np.pi, 0.2, 0.3, 0.4],
    ],
    ids=[
        "nowrap",
        "wrap-up-idx1",
        "wrap-down-idx1",
        "wrap-down-idx1-2",
        "wrap-up-idx0",
    ],
)
def test_unwrap_1d_literals(wrapped):
    """ROMEO.jl's unwrap!() reshapes <=2D input to 3D before running. Reproduce
    by feeding a (N, 1, 1) volume through the 3D entry point."""
    from warpkit._core import romeo_unwrap3d

    expected = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    phase = np.asarray(wrapped, dtype=np.float32).reshape(-1, 1, 1)
    mag = np.ones_like(phase)
    mask = np.ones(phase.shape, dtype=bool)
    unwrapped = romeo_unwrap3d(phase, "romeo", mag, mask).reshape(-1)
    np.testing.assert_allclose(unwrapped, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Weight-calculation literals — ported from ROMEO.jl test/specialcases.jl
#
# The NaN-neighbor expected value is 119, as in ROMEO.jl master, where
# `phaselinearity` returns 0.5 when its input triplet contains a NaN. The
# v1.0.0 test file has 157.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phase,expected",
    [
        (
            [0.1, 0.2 + 2 * np.pi, 0.3, 0.4],
            [30, 7, 30, 0],
        ),  # phase-linearity penalty (30) at borders
        (
            [0.1, 0.2 + 2 * np.pi, 0.3, np.nan],
            [30, 119, 0, 0],
        ),  # 119 via phaselinearity NaN→0.5 guard
    ],
    ids=["linearity-border", "nan-neighbor"],
)
def test_weight_calc_literals(phase, expected):
    """Port of the weight_test() assertions from specialcases.jl."""
    from warpkit._core import calculate_weights

    phase_arr = np.asarray(phase, dtype=np.float32).reshape(-1, 1, 1)
    # (3, nx, ny, nz) uint8 — we check dim-0 edges along the length-4 x-axis.
    weights = calculate_weights(phase_arr)
    np.testing.assert_array_equal(
        weights[0, :, 0, 0], np.asarray(expected, dtype=np.uint8)
    )


def _edges_inside(mask):
    """Edges with both voxels in the volume and in the mask, (3, nx, ny, nz)."""
    inside = np.zeros((3, *mask.shape), dtype=bool)
    inside[0, :-1] = mask[:-1] & mask[1:]
    inside[1, :, :-1] = mask[:, :-1] & mask[:, 1:]
    inside[2, :, :, :-1] = mask[:, :, :-1] & mask[:, :, 1:]
    return inside


@pytest.mark.parametrize("with_mag", [False, True])
def test_weights_are_zero_on_edges_that_leave_the_mask(with_mag):
    """An edge needs both its voxels in the mask, whichever side it leaves on;
    the other edges do not depend on the mask."""
    from warpkit._core import calculate_weights

    rng = np.random.default_rng(0)
    phase = rng.uniform(-1, 1, (7, 6, 5)).astype(np.float32)
    mag = rng.uniform(1, 2, phase.shape).astype(np.float32) if with_mag else None
    mask = rng.random(phase.shape) < 0.7

    masked = calculate_weights(phase, mag, mask=mask)
    unmasked = calculate_weights(phase, mag)

    np.testing.assert_array_equal(
        masked, np.where(_edges_inside(mask), unmasked, 0).astype(np.uint8)
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_weights_do_not_reach_across_the_volume(axis):
    """The first and last edges along an axis have no voxel beyond one of their
    ends. Their weights depend on their own two voxels only."""
    from warpkit._core import calculate_weights

    rng = np.random.default_rng(1)
    phase = rng.uniform(-3, 3, (6, 6, 6)).astype(np.float32)
    weights = np.moveaxis(calculate_weights(phase)[axis], axis, 0)
    along = np.moveaxis(phase, axis, 0)
    for first, edge in ((0, 0), (4, 4)):
        pair = np.moveaxis(along[first : first + 2], 0, axis)
        alone = np.moveaxis(calculate_weights(pair)[axis], axis, 0)
        np.testing.assert_array_equal(weights[edge], alone[0])


# ---------------------------------------------------------------------------
# Property tests on the 4D Phase.nii / Mag.nii fixtures — ported from mri.jl
# ---------------------------------------------------------------------------


def _rem2pi_nearest(x: np.ndarray) -> np.ndarray:
    """Equivalent of Julia's rem2pi(x, RoundNearest): fold x into (-π, π]."""
    return x - 2 * np.pi * np.round(x / (2 * np.pi))


def test_unwrap3d_property(phase4d, mag4d):
    """ROMEO's 3D unwrap must differ from wrapped input only by multiples of 2π."""
    from warpkit._core import romeo_unwrap3d

    echo = 2  # index for the 3rd echo, matching Julia's `echo = 3` (1-based)
    wrapped = np.ascontiguousarray(phase4d[..., echo])
    mag = np.ascontiguousarray(mag4d[..., echo])
    mask = np.ones(wrapped.shape, dtype=bool)

    unwrapped = romeo_unwrap3d(wrapped, "romeo", mag, mask)

    assert unwrapped.shape == wrapped.shape
    assert not np.array_equal(unwrapped, wrapped), "unwrap returned the input unchanged"
    assert np.isfinite(unwrapped).all(), "unwrap produced non-finite values"
    residual = _rem2pi_nearest(unwrapped - wrapped)
    np.testing.assert_allclose(residual, 0.0, atol=1e-5)


def test_correct_global_removes_whole_turns():
    """With an even number of voxels, the median number of turns can fall
    between two integers. The shift must still be a whole number of turns."""
    from warpkit._core import romeo_unwrap3d

    halfway = 0
    for n in range(2, 40):
        true_phase = 0.9 * np.arange(n, dtype=np.float32).reshape(-1, 1, 1)
        wrapped = _rem2pi_nearest(true_phase).astype(np.float32)
        turns = np.round(true_phase / (2 * np.pi))
        halfway += np.median(turns) % 1 != 0

        for sign in (1, -1):
            unwrapped = romeo_unwrap3d(sign * wrapped, "romeo", None, None)
            residual = _rem2pi_nearest(unwrapped - sign * wrapped)
            np.testing.assert_allclose(residual, 0.0, atol=1e-5, err_msg=f"{n} voxels")
    assert halfway > 0, "no case has its median between two integers"


@pytest.mark.parametrize("phases", [[-3.5, -2.9], [2.9, 3.5], [-9.7, -9.0, 0.0, 3.5]])
def test_correct_global_ignores_whole_turns_in_its_input(phases):
    """Phases a whole number of turns apart give the same result, also where the
    median number of turns falls between two integers, on either side of zero."""
    from warpkit._core import romeo_correct_global

    phase = np.array(phases, dtype=np.float32).reshape(-1, 1, 1)
    assert np.median(np.round(phase / (2 * np.pi))) % 1 == 0.5
    expected = romeo_correct_global(phase)
    residual = _rem2pi_nearest(expected - phase)
    np.testing.assert_allclose(residual, 0.0, atol=1e-5)
    for turns in range(-3, 4):
        shifted = romeo_correct_global(phase + np.float32(2 * np.pi * turns))
        np.testing.assert_allclose(shifted, expected, atol=1e-5, err_msg=f"{turns}")


def test_correct_global_is_the_last_step_of_unwrap3d(phase4d, mag4d):
    from warpkit._core import romeo_correct_global, romeo_unwrap3d

    phase, mag = phase4d[..., 2], mag4d[..., 2]
    # in one piece: each piece is shifted on its own
    pieces, _ = ndimage.label(mag > np.median(mag))
    mask = pieces == np.bincount(pieces[pieces > 0]).argmax()
    expected = romeo_unwrap3d(phase, "romeo", mag, mask, correct_global=True)
    grown = romeo_unwrap3d(phase, "romeo", mag, mask, correct_global=False)
    assert np.array_equal(romeo_correct_global(grown, mask), expected)
    # whole turns added beforehand do not matter
    shifted = romeo_correct_global(grown + np.float32(6 * np.pi), mask)
    np.testing.assert_allclose(shifted, expected, atol=1e-5)


@pytest.mark.parametrize(
    ("phase_shape", "mask_shape", "message"),
    [
        ((4, 4), None, "phase must be 3D"),
        ((4, 4, 4), (4, 4, 3), "mask shape mismatch"),
    ],
)
def test_correct_global_rejects_bad_arguments(phase_shape, mask_shape, message):
    from warpkit._core import romeo_correct_global

    mask = None if mask_shape is None else np.ones(mask_shape, dtype=bool)
    with pytest.raises(ValueError, match=message):
        romeo_correct_global(np.zeros(phase_shape, dtype=np.float32), mask)


def test_unwrap4d_property(phase4d, mag4d):
    """Same 2π-modulo invariant across every echo of the 4D multi-echo unwrap."""
    from warpkit._core import romeo_unwrap4d

    tes = np.array([4.0, 8.0, 12.0], dtype=np.float32)  # matches voxelquality.jl
    mask = np.ones(phase4d.shape[:3], dtype=bool)

    unwrapped = romeo_unwrap4d(phase4d, tes, "romeo", mag4d, mask)

    assert unwrapped.shape == phase4d.shape
    assert np.isfinite(unwrapped).all()
    for e in range(phase4d.shape[-1]):
        residual = _rem2pi_nearest(unwrapped[..., e] - phase4d[..., e])
        np.testing.assert_allclose(
            residual, 0.0, atol=1e-5, err_msg=f"echo {e} failed 2π-modulo check"
        )


@pytest.mark.parametrize("start_echo", [1, 2])
def test_unwrap_echoes_matches_unwrap4d(phase4d, mag4d, start_echo):
    """romeo_unwrap_echoes is romeo_unwrap4d's echo-to-echo step: given the
    echoes before start_echo unwrapped, it reproduces the rest exactly."""
    from warpkit._core import romeo_unwrap4d, romeo_unwrap_echoes

    tes = np.array([4.0, 8.0, 12.0], dtype=np.float32)
    mask = np.ones(phase4d.shape[:3], dtype=bool)
    expected = romeo_unwrap4d(phase4d, tes, "romeo", mag4d, mask)

    partial = np.array(phase4d, order="F")
    partial[..., :start_echo] = expected[..., :start_echo]
    unwrapped = romeo_unwrap_echoes(partial, tes, start_echo=start_echo)

    assert unwrapped.flags.f_contiguous
    assert unwrapped.tobytes(order="F") == expected.tobytes(order="F")
    # the input is not modified
    assert np.array_equal(partial[..., start_echo:], phase4d[..., start_echo:])


def test_unwrap_echoes_past_last_echo_is_identity(phase4d):
    from warpkit._core import romeo_unwrap_echoes

    tes = np.array([4.0, 8.0, 12.0], dtype=np.float32)
    for start_echo in (3, 10):
        out = romeo_unwrap_echoes(phase4d, tes, start_echo=start_echo)
        assert np.array_equal(out, phase4d)


@pytest.mark.parametrize(
    ("phase_shape", "n_tes", "start_echo", "message"),
    [
        ((4, 4, 4), 3, 1, "phase must be 4D"),
        ((4, 4, 4, 3), 2, 1, "TEs must be 1D with length equal to number of echoes"),
        ((4, 4, 4, 3), 3, 0, "start_echo must be at least 1"),
    ],
)
def test_unwrap_echoes_rejects_bad_arguments(phase_shape, n_tes, start_echo, message):
    from warpkit._core import romeo_unwrap_echoes

    with pytest.raises(ValueError, match=message):
        romeo_unwrap_echoes(
            np.zeros(phase_shape, dtype=np.float32),
            np.arange(1, n_tes + 1, dtype=np.float32),
            start_echo=start_echo,
        )


# ---------------------------------------------------------------------------
# Voxel quality behavior — ported from voxelquality.jl
# ---------------------------------------------------------------------------


def test_voxelquality_behavior(phase4d, mag4d):
    """
    Mirror the three-variant comparison from voxelquality.jl. ROMEO's
    voxelquality entry point requires tes and mag, so we reuse the 4D volume
    and vary the echo time ordering to produce distinct qmaps.
    """
    from warpkit._core import romeo_voxelquality

    tes = np.array([4.0, 8.0, 12.0], dtype=np.float32)

    qm_uniform_mag = romeo_voxelquality(phase4d, tes, np.ones_like(mag4d))
    qm_real_mag = romeo_voxelquality(phase4d, tes, mag4d)
    qm_reordered = romeo_voxelquality(phase4d, tes[::-1].copy(), mag4d)

    for qmap, label in [
        (qm_uniform_mag, "uniform-mag"),
        (qm_real_mag, "real-mag"),
        (qm_reordered, "reordered-tes"),
    ]:
        assert qmap.shape == phase4d.shape[:3], f"{label}: wrong shape {qmap.shape}"
        assert np.isfinite(qmap).all(), f"{label}: non-finite qmap values"
        assert (qmap >= 0).all() and (qmap <= 1).all(), f"{label}: qmap out of [0, 1]"

    # Julia asserts qm1 != qm2 != qm3; mirror that here.
    assert not np.array_equal(qm_uniform_mag, qm_real_mag)
    assert not np.array_equal(qm_uniform_mag, qm_reordered)
    assert not np.array_equal(qm_real_mag, qm_reordered)


@pytest.mark.parametrize("echoes", [1, 2])
def test_every_piece_of_a_mask_is_unwrapped(echoes):
    """Also those that no path of voxels connects to the piece with the seed."""
    from warpkit import _core

    ramp = np.linspace(-9, 9, 40, dtype=np.float32)[:, None, None]
    truth = np.broadcast_to(ramp, (40, 12, 10)).copy()
    mask = np.ones(truth.shape, dtype=bool)
    mask[:, 5] = False  # two pieces
    mask[:, :, 4] = False  # four
    mask[0:4] = False
    mask[1, 1, 1] = True  # a voxel alone
    mag = np.ones_like(truth)
    mag[:, 7:] = 3
    if echoes == 1:
        phase = np.angle(np.exp(1j * truth)).astype(np.float32)
        result = _core.romeo_unwrap3d(phase, "romeo", mag, mask)
    else:
        both = np.stack([truth, 2 * truth], axis=-1)
        result = _core.romeo_unwrap4d(
            np.angle(np.exp(1j * both)).astype(np.float32),
            np.array([10.0, 20.0], np.float32),
            "romeo",
            np.stack([mag, mag], axis=-1),
            mask,
        )[..., 0]
    large = mask.copy()
    large[1, 1, 1] = False
    np.testing.assert_allclose(result[large], truth[large], atol=1e-4)
    alone = (result[1, 1, 1] - truth[1, 1, 1]) / (2 * np.pi)
    assert abs(alone - round(float(alone))) < 1e-4


def test_extra_seeds_stay_inside_the_mask():
    """Phase outside the mask is returned as it was, however many seeds there are."""
    from warpkit import romeo_unwrap4d

    rng = np.random.default_rng(0)
    mask = np.zeros((6, 6, 6), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    for _ in range(100):
        phase = rng.uniform(-np.pi, np.pi, (*mask.shape, 2)).astype(np.float32)
        unwrapped = romeo_unwrap4d(
            phase, [14.0, 38.0], "romeo", None, mask, correct_global=False, maxseeds=5
        )
        np.testing.assert_array_equal(unwrapped[~mask][:, 0], phase[~mask][:, 0])


def test_the_first_seed_is_inside_the_mask():
    """Also if every edge is as bad as a missing one."""
    from warpkit import romeo_unwrap4d

    rng = np.random.default_rng(0)
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1, 1] = True
    mag = np.ones((*mask.shape, 2), dtype=np.float32)
    mag[1, 1, 1] = 0.01
    for _ in range(50):
        phase = rng.uniform(-np.pi, np.pi, mag.shape).astype(np.float32)
        # the last voxel: correcting the phase of a seed would take a turn off it
        phase[3, 3, 3, 0] = 4
        unwrapped = romeo_unwrap4d(
            phase, [14.0, 38.0], "romeo", mag, mask, correct_global=False, maxseeds=1
        )
        np.testing.assert_array_equal(unwrapped[~mask][:, 0], phase[~mask][:, 0])


@pytest.mark.parametrize("turns", [-0.3, 0.24, 0.4])
def test_voxels_without_signal_do_not_vote_on_the_global_turns(turns):
    """They stay wrapped, and a background of them can outnumber the object."""
    from warpkit._core import romeo_unwrap3d, wrap_phase

    ramp = 2 * np.pi * (turns + 0.08 * (np.arange(20) - 9.5))
    inside = np.zeros((20, 20, 20), bool)
    inside[4:16, 4:16, 4:16] = True
    truth = np.where(inside, ramp[:, None, None], 0).astype(np.float32)
    mag = np.where(inside, 1000, 0).astype(np.float32)
    for mask in (None, inside):
        unwrapped = romeo_unwrap3d(wrap_phase(truth), "romeo", mag, mask)
        np.testing.assert_allclose(unwrapped[inside], truth[inside], atol=1e-4)

//! The per-frame field-map fit and temporal-consistency correction of MEDIC.
//!
//! Both fit, in every voxel, a magnitude-weighted line through the origin to
//! phase against echo time, as `warpkit.model.weighted_regression` does. The
//! fit here repeats numpy's arithmetic: each
//! sum over echoes is added in the order numpy adds it (see [`numpy_sum`] and
//! [`with_sum_order`]), and the products `w * x` and `w * y` are rounded to
//! float32 where numpy's type promotion would compute them in float32 (see
//! [`Precision`]).
//!
//! Arrays are Fortran-ordered: a `(x, y, z, n)` array holds volume `k` at
//! `k * n_voxels .. (k + 1) * n_voxels`.

use std::collections::BTreeMap;
use std::ops::Add;

use crate::error::{Error, Result};

/// 2*pi, as Python's `2 * np.pi`.
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// Which products numpy computes in float32.
///
/// `weighted_regression(x, y, w)` computes `w * x` and `w * y` in the result
/// type of the operands: float32 when both are float32 or smaller (for
/// example uint16 magnitudes with float32 echo times), else float64. With
/// `wx_f32`, `w * x`, its squared sum and `w * x / sum` are float32 (numpy
/// divides in float32 and only then stores into its float64 output).
#[derive(Clone, Copy, Debug)]
pub struct Precision {
    pub wx_f32: bool,
    pub wy_f32: bool,
}

/// numpy's `add.reduce` of `n >= 1` terms, up to the sign of a zero result
/// (see below): pairwise with `PAIRWISE`, else one term at a time.
///
/// numpy adds along a contiguous axis pairwise and along an outer one a term
/// at a time. Its pairwise sum adds fewer than 8 terms one at a time as well,
/// so `PAIRWISE` is only needed from 8 terms; from there it keeps 8 running
/// sums, one per term position modulo 8, adds the rest of the terms past a
/// multiple of 8 after combining them, and above 128 terms splits the terms
/// in two halves at a multiple of 8.
///
/// The order is a constant so the per-voxel loops that call this carry no
/// switch on it, and the short sums no test of `n`: either more than doubles
/// the time of `phase_slopes`. See [`with_sum_order`].
///
/// numpy starts the reduction from +0.0. That changes nothing unless every
/// term is -0.0, when numpy gives +0.0 and this gives -0.0; a caller whose
/// terms can be -0.0 adds 0.0 to the result.
#[inline(always)]
fn numpy_sum<const PAIRWISE: bool, T: Copy + Add<Output = T>>(
    n: usize,
    term: impl Fn(usize) -> T,
) -> T {
    if PAIRWISE {
        pairwise_sum(0, n, &term)
    } else {
        let mut sum = term(0);
        for i in 1..n {
            sum = sum + term(i);
        }
        sum
    }
}

/// numpy's pairwise sum of `term(start..start + n)` for `n >= 8`.
fn pairwise_sum<T: Copy + Add<Output = T>>(
    start: usize,
    n: usize,
    term: &impl Fn(usize) -> T,
) -> T {
    debug_assert!(n >= 8);
    if n <= 128 {
        let mut r: [T; 8] = std::array::from_fn(|j| term(start + j));
        let mut i = 8;
        while i < n - n % 8 {
            for (j, r) in r.iter_mut().enumerate() {
                *r = *r + term(start + i + j);
            }
            i += 8;
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            sum = sum + term(start + i);
            i += 1;
        }
        sum
    } else {
        // halves of at least 64 terms, split at a multiple of 8
        let half = n / 2 - (n / 2) % 8;
        pairwise_sum(start, half, term) + pairwise_sum(start + half, n - half, term)
    }
}

/// Calls `f::<PAIRWISE_SQ, PAIRWISE_FIT>(args)` with the orders numpy adds
/// the two sums of [`slope`] in, over `n` echoes.
///
/// `weighted_regression` sums `wx**2` over an echo axis that is contiguous,
/// so pairwise. It sums the fit `inv_wx * wy` over an outer axis (`inv_wx`
/// is created C-ordered by `np.zeros`), a term at a time, except over a
/// single voxel, where the `(echo, 1)` arrays are contiguous both ways and
/// numpy sums the fit pairwise too.
macro_rules! with_sum_order {
    ($n:expr, $single_voxel:expr, $f:ident($($arg:expr),* $(,)?)) => {{
        let long = $n >= 8;
        if !long {
            $f::<false, false>($($arg),*)
        } else if $single_voxel {
            $f::<true, true>($($arg),*)
        } else {
            $f::<true, false>($($arg),*)
        }
    }};
}

/// The fit sum of [`slope`]: [`numpy_sum`], with numpy's +0.0 start, as its
/// terms can be -0.0 (`0 * wy` with a negative `wy`, say).
#[inline(always)]
fn fit_sum<const PAIRWISE: bool>(n: usize, term: impl Fn(usize) -> f64) -> f64 {
    numpy_sum::<PAIRWISE, _>(n, term) + 0.0
}

/// The weighted through-origin slope of one voxel, over the first `n`
/// echoes: `sum_i (wx_i / sum_j wx_j^2) * wy_i`, 0 when every `wx_i` is 0.
///
/// `w(i)` and `y(i)` give echo `i`'s weight and phase. Weights are passed as
/// float64; with `wy_f32` (or `wx_f32`) they must be exactly representable in
/// float32, as integer magnitudes up to 16 bits and float32 values are.
/// `PAIRWISE_SQ` and `PAIRWISE_FIT` say how numpy adds the sum of squares
/// and the fit: the caller picks them with [`with_sum_order`].
#[inline(always)]
fn slope<const PAIRWISE_SQ: bool, const PAIRWISE_FIT: bool>(
    n: usize,
    w: impl Fn(usize) -> f64,
    y: impl Fn(usize) -> f32,
    x: &[f64],
    precision: Precision,
) -> f64 {
    let wy = |i: usize| -> f64 {
        if precision.wy_f32 {
            (w(i) as f32 * y(i)) as f64
        } else {
            w(i) * y(i) as f64
        }
    };
    // numpy multiplies every wy by 0 where the sum of squares is 0, rather
    // than skipping the fit: 0, or NaN where a wy is not finite
    let zero_fit = || fit_sum::<PAIRWISE_FIT>(n, |i| 0.0 * wy(i));
    if precision.wx_f32 {
        let wx = |i: usize| w(i) as f32 * x[i] as f32;
        // squares are never -0.0, so numpy's +0.0 start changes nothing
        let sq = numpy_sum::<PAIRWISE_SQ, _>(n, |i| wx(i) * wx(i));
        if sq == 0.0 {
            return zero_fit();
        }
        fit_sum::<PAIRWISE_FIT>(n, |i| (wx(i) / sq) as f64 * wy(i))
    } else {
        let wx = |i: usize| w(i) * x[i];
        let sq = numpy_sum::<PAIRWISE_SQ, _>(n, |i| wx(i) * wx(i));
        if sq == 0.0 {
            return zero_fit();
        }
        fit_sum::<PAIRWISE_FIT>(n, |i| wx(i) / sq * wy(i))
    }
}

fn check_volumes(len: usize, n_voxels: usize, count: usize, name: &str) -> Result<()> {
    if len != n_voxels * count {
        return Err(Error::Value(format!(
            "{name} does not match the other arrays' shape"
        )));
    }
    Ok(())
}

/// The weighted slope of phase against echo time in every voxel.
///
/// `phase` and `weights` are `(n_voxels, n_echoes)`; `tes` has `n_echoes`
/// entries. Returns `n_voxels` slopes, in radians per unit of `tes`.
pub fn phase_slopes(
    phase: &[f32],
    weights: &[f64],
    tes: &[f64],
    n_voxels: usize,
    precision: Precision,
) -> Result<Vec<f64>> {
    let n_echoes = tes.len();
    if n_echoes == 0 {
        return Err(Error::Value("tes must not be empty".into()));
    }
    check_volumes(phase.len(), n_voxels, n_echoes, "phase")?;
    check_volumes(weights.len(), n_voxels, n_echoes, "weights")?;
    Ok(with_sum_order!(
        n_echoes,
        n_voxels == 1,
        all_slopes(phase, weights, tes, n_voxels, precision)
    ))
}

/// The body of [`phase_slopes`], once its arguments are checked.
fn all_slopes<const PAIRWISE_SQ: bool, const PAIRWISE_FIT: bool>(
    phase: &[f32],
    weights: &[f64],
    tes: &[f64],
    n_voxels: usize,
    precision: Precision,
) -> Vec<f64> {
    (0..n_voxels)
        .map(|v| {
            slope::<PAIRWISE_SQ, PAIRWISE_FIT>(
                tes.len(),
                |i| weights[v + i * n_voxels],
                |i| phase[v + i * n_voxels],
                tes,
                precision,
            )
        })
        .collect()
}

/// Whole turns that bring each echo in line with the echoes before it.
///
/// `phase` and `weights` are `(n_voxels, n_echoes)`; only the voxels of `mask`
/// count. The weighted fit through the origin of echoes `0..e`, in the float32
/// arithmetic of `weighted_regression` on float32 operands, predicts echo `e` in
/// every voxel. The echo gets the most common number of turns between the
/// prediction and its phase, the lowest of equally common ones, and later fits
/// see it shifted. The first echo gets 0, and so do all without any voxels.
pub fn echo_turns(phase: &[f32], weights: &[f32], tes: &[f64], mask: &[bool]) -> Result<Vec<i64>> {
    let n_voxels = mask.len();
    let n_echoes = tes.len();
    if n_echoes == 0 {
        return Err(Error::Value("tes must not be empty".into()));
    }
    check_volumes(phase.len(), n_voxels, n_echoes, "phase")?;
    check_volumes(weights.len(), n_voxels, n_echoes, "weights")?;
    let voxels: Vec<usize> = (0..n_voxels).filter(|&v| mask[v]).collect();
    // the echoes of a voxel next to each other, as the fits read them
    let gather = |from: &[f32]| -> Vec<f32> {
        let echoes = |&v: &usize| (0..n_echoes).map(move |e| from[v + e * n_voxels]);
        voxels.iter().flat_map(echoes).collect()
    };
    let (mut phase, weights) = (gather(phase), gather(weights));
    let mut turns = vec![0; n_echoes];
    for echo in 1..n_echoes {
        let k = with_sum_order!(
            echo,
            voxels.len() == 1,
            most_common_turns(&phase, &weights, tes, echo)
        );
        for value in phase.iter_mut().skip(echo).step_by(n_echoes) {
            *value = (*value as f64 + TWO_PI * k as f64) as f32;
        }
        turns[echo] = k;
    }
    Ok(turns)
}

/// The body of [`echo_turns`] for one echo. The arrays hold `tes.len()` echoes
/// for one voxel after the other.
fn most_common_turns<const PAIRWISE_SQ: bool, const PAIRWISE_FIT: bool>(
    phase: &[f32],
    weights: &[f32],
    tes: &[f64],
    echo: usize,
) -> i64 {
    let precision = Precision {
        wx_f32: true,
        wy_f32: true,
    };
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    // neighbours mostly agree, so count runs rather than voxels
    let (mut current, mut run) = (0, 0);
    let voxels = phase
        .chunks_exact(tes.len())
        .zip(weights.chunks_exact(tes.len()));
    for (phase, weights) in voxels {
        let fit = slope::<PAIRWISE_SQ, PAIRWISE_FIT>(
            echo,
            |i| weights[i] as f64,
            |i| phase[i],
            tes,
            precision,
        );
        let difference = tes[echo] * fit - phase[echo] as f64;
        let k = (difference / TWO_PI).round_ties_even() as i64;
        if k != current {
            *counts.entry(current).or_default() += run;
            (current, run) = (k, 0);
        }
        run += 1;
    }
    *counts.entry(current).or_default() += run;
    let most = counts.values().copied().max().unwrap_or(0);
    if most == 0 {
        return 0;
    }
    let lowest = counts.iter().find(|&(_, &count)| count == most);
    lowest.map_or(0, |(&k, _)| k)
}

/// Voxels that [`correlated_frames`] works on at a time: few enough that their
/// values in every frame of a batch stay in the cache.
const VOXEL_BLOCK: usize = 1024;

/// Voxels that [`average_frame_groups`] adds at a time.
const SUM_BLOCK: usize = 4096;

/// `sum(a * b)`, in 8 running sums so that the compiler can vectorize it.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0; 8];
    let (a, b) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest = a.remainder().iter().zip(b.remainder());
    let rest: f64 = rest.map(|(x, y)| x * y).sum();
    for (a, b) in a.zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// Which frames have a first echo like that of each frame of a batch.
///
/// `echo_1` is `(n_voxels, n_frames)` and `brain_masks` `(n_voxels, n_batch)`,
/// for the frames `first..first + n_batch`. Entry `f + i * n_frames` of the
/// result says whether the Pearson correlation of frame `f` with frame
/// `first + i`, over the brain mask of the latter, is above `threshold` in
/// float32. A frame that is constant there correlates with none.
///
/// The frames of a batch share each read of `echo_1`, which is what takes the
/// time: it is far larger than the cache. Most voxels are in all masks of a
/// batch, so the sums over the other frame alone are formed once for those.
/// Rounding depends on which frames are in a batch, so a caller must not
/// let that depend on the number of threads.
pub fn correlated_frames(
    echo_1: &[f32],
    first: usize,
    brain_masks: &[bool],
    n_voxels: usize,
    threshold: f32,
) -> Result<Vec<bool>> {
    if n_voxels == 0 || echo_1.len() % n_voxels != 0 || brain_masks.len() % n_voxels != 0 {
        return Err(Error::Value(
            "echo_1 and brain_masks must have the same spatial shape".into(),
        ));
    }
    let n_frames = echo_1.len() / n_voxels;
    let n_batch = brain_masks.len() / n_voxels;
    if first.saturating_add(n_batch) > n_frames {
        return Err(Error::Value("the batch goes past the last frame".into()));
    }
    let frame = |f: usize| &echo_1[f * n_voxels..(f + 1) * n_voxels];
    let mask = |i: usize| &brain_masks[i * n_voxels..(i + 1) * n_voxels];

    // voxels in the masks of the whole batch, and in only some of them
    let mut votes = vec![0usize; n_voxels];
    for i in 0..n_batch {
        for (count, &inside) in votes.iter_mut().zip(mask(i)) {
            *count += inside as usize;
        }
    }
    let shared: Vec<usize> = (0..n_voxels).filter(|&v| votes[v] == n_batch).collect();
    let partial: Vec<usize> = (0..n_voxels)
        .filter(|&v| votes[v] > 0 && votes[v] < n_batch)
        .collect();
    let Some(&origin) = shared.first().or(partial.first()) else {
        return Ok(vec![false; n_frames * n_batch]);
    };

    let mut count = vec![0.0; n_batch];
    let mut mean = vec![0.0; n_batch];
    for i in 0..n_batch {
        let (data, mask) = (frame(first + i), mask(i));
        let inside = || shared.iter().chain(partial.iter().filter(|&&v| mask[v]));
        count[i] = inside().count() as f64;
        mean[i] = inside().map(|&v| data[v] as f64).sum::<f64>() / count[i];
    }

    // with `a` a frame of the batch less its mean and `b` any frame less its
    // value at one voxel, which keeps the cancellation below small: the sums of
    // a, a * a, a * b, b and b * b
    let (mut sum_a, mut sum_aa) = (vec![0.0; n_batch], vec![0.0; n_batch]);
    let mut sum_ab = vec![0.0; n_frames * n_batch];
    let (mut sum_b, mut sum_bb) = (sum_ab.clone(), sum_ab.clone());
    let (mut all_b, mut all_bb) = (vec![0.0; n_frames], vec![0.0; n_frames]);
    let mut a = vec![0.0; VOXEL_BLOCK * n_batch];
    let mut inside = vec![0.0; VOXEL_BLOCK * n_batch];
    let mut b = [0.0; VOXEL_BLOCK];
    let mut bb = [0.0; VOXEL_BLOCK];
    let blocks = shared.chunks(VOXEL_BLOCK).map(|voxels| (voxels, true));
    let blocks = blocks.chain(partial.chunks(VOXEL_BLOCK).map(|voxels| (voxels, false)));
    for (voxels, is_shared) in blocks {
        let n = voxels.len();
        for i in 0..n_batch {
            let (data, mask) = (frame(first + i), mask(i));
            let a = &mut a[i * VOXEL_BLOCK..][..n];
            let inside = &mut inside[i * VOXEL_BLOCK..][..n];
            for ((a, inside), &v) in a.iter_mut().zip(inside).zip(voxels) {
                *inside = f64::from(u8::from(mask[v]));
                *a = (data[v] as f64 - mean[i]) * *inside;
                sum_a[i] += *a;
                sum_aa[i] += *a * *a;
            }
        }
        for f in 0..n_frames {
            let data = frame(f);
            let shift = data[origin] as f64;
            for (b, &v) in b.iter_mut().zip(voxels) {
                *b = data[v] as f64 - shift;
            }
            for (bb, b) in bb[..n].iter_mut().zip(&b) {
                *bb = b * b;
            }
            for i in 0..n_batch {
                sum_ab[f + i * n_frames] += dot(&a[i * VOXEL_BLOCK..][..n], &b[..n]);
            }
            if is_shared {
                for (b, bb) in b[..n].iter().zip(&bb) {
                    all_b[f] += b;
                    all_bb[f] += bb;
                }
            } else {
                for i in 0..n_batch {
                    let inside = &inside[i * VOXEL_BLOCK..][..n];
                    sum_b[f + i * n_frames] += dot(inside, &b[..n]);
                    sum_bb[f + i * n_frames] += dot(inside, &bb[..n]);
                }
            }
        }
    }

    let mut members = vec![false; n_frames * n_batch];
    for i in 0..n_batch {
        for f in 0..n_frames {
            let at = f + i * n_frames;
            let (sum_b, sum_bb) = (all_b[f] + sum_b[at], all_bb[f] + sum_bb[at]);
            let mean_b = sum_b / count[i];
            let var_b = sum_bb - sum_b * mean_b;
            // what rounding leaves of a constant frame is not a variance
            if var_b > 1e-13 * sum_bb {
                let cross = sum_ab[at] - mean_b * sum_a[i];
                members[at] = (cross / (sum_aa[i] * var_b).sqrt()) as f32 > threshold;
            }
        }
    }
    Ok(members)
}

/// Average groups of frames, voxel by voxel.
///
/// `echo_1` and `masks` are `(n_voxels, n_frames)`. A voxel of a frame counts where
/// its mask is above 0. Entry `f + g * n_frames` of
/// `members` says whether frame `f` is in group `g`. Returns `(n_voxels,
/// n_groups)`, with NaN where no frame of the group counts. The values are
/// added in float32 in the order of the frames, so an average does not depend on
/// the other groups, and divided in float64. Groups done together share each read
/// of `echo_1`.
pub fn average_frame_groups(
    echo_1: &[f32],
    masks: &[i8],
    members: &[bool],
    n_voxels: usize,
) -> Result<Vec<f32>> {
    if n_voxels == 0 || echo_1.is_empty() || echo_1.len() % n_voxels != 0 {
        return Err(Error::Value(
            "echo_1 must have at least one voxel and frame".into(),
        ));
    }
    let n_frames = echo_1.len() / n_voxels;
    check_volumes(masks.len(), n_voxels, n_frames, "masks")?;
    if members.len() % n_frames != 0 {
        return Err(Error::Value(
            "members must have one row per frame of echo_1".into(),
        ));
    }
    let n_groups = members.len() / n_frames;
    let mut averages = vec![0.0; n_voxels * n_groups];
    let mut counts = vec![0u32; SUM_BLOCK * n_groups];
    for start in (0..n_voxels).step_by(SUM_BLOCK) {
        let block = start..n_voxels.min(start + SUM_BLOCK);
        counts.fill(0);
        for f in 0..n_frames {
            let data = &echo_1[f * n_voxels..][block.clone()];
            let mask = &masks[f * n_voxels..][block.clone()];
            for g in (0..n_groups).filter(|g| members[f + g * n_frames]) {
                let sums = &mut averages[g * n_voxels..][block.clone()];
                let counts = &mut counts[g * SUM_BLOCK..][..block.len()];
                let voxels = data.iter().zip(mask);
                for ((sum, count), (&value, &mask)) in sums.iter_mut().zip(counts).zip(voxels) {
                    *sum += if mask > 0 { value } else { 0.0 };
                    *count += u32::from(mask > 0);
                }
            }
        }
        for g in 0..n_groups {
            let sums = &mut averages[g * n_voxels..][block.clone()];
            // 0 / 0 gives the NaN
            for (sum, &count) in sums.iter_mut().zip(&counts[g * SUM_BLOCK..]) {
                *sum = (*sum as f64 / count as f64) as f32;
            }
        }
    }
    Ok(averages)
}

/// One frame's inputs to [`temporal_consistency`].
pub struct TemporalFrame<'a> {
    /// Average of the first echo over the frames like this one, `(n_voxels,)`,
    /// from [`average_frame_groups`]. Where it is NaN the first echo is left as
    /// it is.
    pub average: &'a [f32],
    /// Voxels to correct.
    pub mask: &'a [bool],
    /// Regression weights of this frame, `(n_voxels, n_echoes)`.
    pub weights: &'a [f64],
    /// Echo times, ascending.
    pub tes: &'a [f64],
    pub precision: Precision,
}

/// Make one frame's unwrapping temporally consistent, in place.
///
/// `frame` is the unwrapped phase of a frame, `(n_voxels, n_echoes)`. Each
/// masked voxel of its first echo is shifted by the multiple of 2*pi that brings
/// it closest to the average over the frames like it (see
/// [`correlated_frames`]). Each later echo is then shifted to the multiple of
/// 2*pi closest to the weighted fit through the echoes before it.
///
/// The shifts round half to even, as numpy does.
pub fn temporal_consistency(frame: &mut [f32], inputs: &TemporalFrame<'_>) -> Result<()> {
    let n_voxels = inputs.mask.len();
    let n_echoes = inputs.tes.len();
    if n_echoes == 0 {
        return Err(Error::Value("tes must not be empty".into()));
    }
    check_volumes(inputs.average.len(), n_voxels, 1, "average")?;
    check_volumes(frame.len(), n_voxels, n_echoes, "frame")?;
    check_volumes(inputs.weights.len(), n_voxels, n_echoes, "weights")?;
    let masked: Vec<usize> = (0..n_voxels).filter(|&v| inputs.mask[v]).collect();

    // the first echo against the average of its group
    let step = TWO_PI as f32;
    for &v in masked.iter().filter(|&&v| !inputs.average[v].is_nan()) {
        let k = ((inputs.average[v] - frame[v]) / step).round_ties_even();
        frame[v] = (frame[v] as f64 + TWO_PI * k as f64) as f32;
    }

    // then each later echo against the fit through the echoes before it
    for echo in 1..n_echoes {
        with_sum_order!(
            echo,
            masked.len() == 1,
            correct_echo(frame, inputs, &masked, echo)
        );
    }
    Ok(())
}

/// The last step of [`temporal_consistency`] for one echo after the first:
/// moves it by whole turns to lie nearest the fit through the echoes before
/// it.
fn correct_echo<const PAIRWISE_SQ: bool, const PAIRWISE_FIT: bool>(
    frame: &mut [f32],
    inputs: &TemporalFrame<'_>,
    masked: &[usize],
    echo: usize,
) {
    let n_voxels = inputs.mask.len();
    for &v in masked {
        let fit = slope::<PAIRWISE_SQ, PAIRWISE_FIT>(
            echo,
            |i| inputs.weights[v + i * n_voxels],
            |i| frame[v + i * n_voxels],
            inputs.tes,
            inputs.precision,
        );
        let value = &mut frame[v + echo * n_voxels];
        let k = ((fit * inputs.tes[echo] - *value as f64) / TWO_PI).round_ties_even();
        *value = (*value as f64 + TWO_PI * k) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F64: Precision = Precision {
        wx_f32: false,
        wy_f32: false,
    };

    #[test]
    fn slope_recovers_a_line() {
        let tes = [10.0, 20.0, 30.0];
        let phase = [1.5f32, 3.0, 4.5];
        let s = phase_slopes(&phase, &[1.0, 2.0, 3.0], &tes, 1, F64).unwrap();
        assert!((s[0] - 0.15).abs() < 1e-12);
    }

    #[test]
    fn zero_weights_give_a_positive_zero_slope() {
        // numpy's sum starts from 0, so 0 * negative phase still gives +0
        let s = phase_slopes(&[-1.0, -2.0], &[0.0, 0.0], &[1.0, 2.0], 1, F64).unwrap();
        assert_eq!(s[0].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn numpy_sum_follows_numpy_pairwise_order() {
        // terms whose sum depends on the order they are added in
        let term = |i: usize| if i % 2 == 0 { 1e16 } else { 1.0 + i as f64 };
        let sequential = |n: usize| (0..n).fold(0.0, |s, i| s + term(i));
        for n in 1..10 {
            assert_eq!(numpy_sum::<false, _>(n, term), sequential(n));
        }
        // 8 terms: ((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7))
        let tree = ((term(0) + term(1)) + (term(2) + term(3)))
            + ((term(4) + term(5)) + (term(6) + term(7)));
        assert_eq!(numpy_sum::<true, _>(8, term), tree);
        // 9 terms: the 8-term tree, then the ninth
        assert_eq!(numpy_sum::<true, _>(9, term), tree + term(8));
        // numpy starts from +0.0, so its sum of negative zeros is +0.0
        for n in [1, 3, 9] {
            let sum = fit_sum::<false>(n, |_| -0.0f64);
            assert_eq!(sum.to_bits(), 0.0f64.to_bits());
        }
        for n in [8, 9, 200] {
            let sum = fit_sum::<true>(n, |_| -0.0f64);
            assert_eq!(sum.to_bits(), 0.0f64.to_bits());
        }
    }

    #[test]
    fn temporal_consistency_removes_a_wrap() {
        // three frames of four voxels with the same first echo, except that
        // frame 0 is off by one wrap in voxel 1; frame 0's second echo is off
        // by one wrap in voxel 0
        let w = TWO_PI as f32;
        let ramp = [1.0f32, 2.0, 3.0, 4.0];
        let mut echo_1 = vec![1.0, 2.0 + w, 3.0, 4.0];
        echo_1.extend(ramp);
        echo_1.extend(ramp);
        let mut frame = vec![1.0, 2.0 + w, 3.0, 4.0, 2.0 + w, 4.0, 6.0, 8.0];
        let members = correlated_frames(&echo_1, 0, &[true; 4], 4, -2.0).unwrap();
        assert_eq!(members, [true; 3]);
        let inputs = TemporalFrame {
            average: &average_frame_groups(&echo_1, &[1; 12], &members, 4).unwrap(),
            mask: &[true; 4],
            weights: &[1.0; 8],
            tes: &[1.0, 2.0],
            precision: F64,
        };
        temporal_consistency(&mut frame, &inputs).unwrap();
        let expected = [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
        for (got, want) in frame.iter().zip(expected) {
            assert!((got - want).abs() < 1e-5, "{frame:?}");
        }
    }

    #[test]
    fn averages_leave_out_frames_without_the_voxel() {
        // four voxels in three frames; a phase of 0 counts inside the mask
        let echo_1 = [
            1.0, 0.0, 9.0, 4.0, 2.0, 5.0, 0.0, 0.0, 6.0, 7.0, 0.0, 0.0f32,
        ];
        let masks = [1, 0, 0, 2, 1, 1, 0, 1, 1, 2, 0, 0];
        let members = [true, true, true, false, true, false, false, false, false];
        let averages = average_frame_groups(&echo_1, &masks, &members, 4).unwrap();
        assert_eq!(averages[..2], [3.0, 6.0]);
        assert_eq!(averages[3..6], [2.0, 2.0, 5.0]);
        assert_eq!(averages[7], 0.0);
        assert!(averages[8..].iter().all(|a| a.is_nan()));
        assert!(averages[2].is_nan() && averages[6].is_nan());
    }

    #[test]
    fn a_constant_frame_correlates_with_none() {
        let ramp: Vec<f32> = (0..3000).map(|v| (v % 97) as f32).collect();
        let mut echo_1 = ramp.clone();
        echo_1.extend(vec![0.3; 3000]);
        echo_1.extend(ramp.iter().map(|v| 2.0 * v + 1.0));
        // the voxel the values are taken relative to is outside the first mask
        echo_1[3000] = 7.7;
        let mut masks = vec![true; 6000];
        masks[0] = false;
        let members = correlated_frames(&echo_1, 0, &masks, 3000, 0.98).unwrap();
        assert_eq!(members, [true, false, true, false, true, false]);
    }

    #[test]
    fn echo_turns_line_up_each_echo_with_the_ones_before() {
        let w = TWO_PI as f32;
        // three voxels of 0.1, 0.2 and 0.3 rad/ms; echo 1 is two turns too low,
        // echo 2 one too high, and an outlier has one vote
        let slopes = [0.1f32, 0.2, 0.3, 0.1];
        let tes = [10.0, 20.0, 30.0];
        let off = [0.0, -2.0 * w, w];
        let mut phase: Vec<f32> = Vec::new();
        for (te, off) in tes.iter().zip(off) {
            phase.extend(slopes.iter().map(|s| s * *te as f32 + off));
        }
        phase[7] += 3.0 * w;
        let turns = echo_turns(&phase, &[1.0; 12], &tes, &[true; 4]).unwrap();
        assert_eq!(turns, [0, 2, -1]);
        let none = echo_turns(&phase, &[1.0; 12], &tes, &[false; 4]).unwrap();
        assert_eq!(none, [0, 0, 0]);
    }
}

//! The per-frame field-map fit and temporal-consistency correction of MEDIC.
//!
//! Both fit, in every voxel, a magnitude-weighted line through the origin to
//! phase against echo time, as `warpkit.model.weighted_regression` does. The
//! fit here repeats numpy's arithmetic for the call sites it replaces: each
//! sum over echoes adds in echo order starting from the first term (what
//! numpy's reduction over an axis of fewer than 8 elements does), and the
//! products `w * x` and `w * y` are rounded to float32 where numpy's type
//! promotion would compute them in float32 (see [`Precision`]).
//!
//! Arrays are Fortran-ordered: a `(x, y, z, n)` array holds volume `k` at
//! `k * n_voxels .. (k + 1) * n_voxels`.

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

/// The weighted through-origin slope of one voxel, over the first `n`
/// echoes: `sum_i (wx_i / sum_j wx_j^2) * wy_i`, 0 when every `wx_i` is 0.
///
/// `w(i)` and `y(i)` give echo `i`'s weight and phase. Weights are passed as
/// float64; with `wy_f32` (or `wx_f32`) they must be exactly representable in
/// float32, as integer magnitudes up to 16 bits and float32 values are.
#[inline]
fn slope(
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
    // than skipping the fit, which only matters for the sign of the zero
    let zero_fit = || {
        let mut fit = 0.0 * wy(0);
        for i in 1..n {
            fit += 0.0 * wy(i);
        }
        fit
    };
    if precision.wx_f32 {
        let wx = |i: usize| w(i) as f32 * x[i] as f32;
        let mut sq = wx(0) * wx(0);
        for i in 1..n {
            sq += wx(i) * wx(i);
        }
        if sq == 0.0 {
            return zero_fit();
        }
        let mut fit = (wx(0) / sq) as f64 * wy(0);
        for i in 1..n {
            fit += (wx(i) / sq) as f64 * wy(i);
        }
        fit
    } else {
        let wx = |i: usize| w(i) * x[i];
        let mut sq = wx(0) * wx(0);
        for i in 1..n {
            sq += wx(i) * wx(i);
        }
        if sq == 0.0 {
            return zero_fit();
        }
        let mut fit = wx(0) / sq * wy(0);
        for i in 1..n {
            fit += wx(i) / sq * wy(i);
        }
        fit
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
    Ok((0..n_voxels)
        .map(|v| {
            slope(
                n_echoes,
                |i| weights[v + i * n_voxels],
                |i| phase[v + i * n_voxels],
                tes,
                precision,
            )
        })
        .collect())
}

/// One frame's inputs to [`temporal_consistency`].
pub struct TemporalFrame<'a> {
    /// First-echo unwrapped phase of every frame, `(n_voxels, n_frames)`.
    pub echo_1: &'a [f32],
    /// Index of this frame in `echo_1`.
    pub t: usize,
    /// Voxels the correlation between frames is measured over.
    pub brain_mask: &'a [bool],
    /// Voxels to correct.
    pub mask: &'a [bool],
    /// Regression weights of this frame, `(n_voxels, n_echoes)`.
    pub weights: &'a [f64],
    /// Echo times, ascending.
    pub tes: &'a [f64],
    /// Minimum correlation for a frame to join the average.
    pub threshold: f32,
    pub precision: Precision,
    /// Optionally, the sum of every frame of `echo_1`, `(n_voxels,)`, added
    /// in float32 in frame order starting from frame 0 (see
    /// [`sum_frames`]). Used in place of the group sum when every frame
    /// joins the group, which gives the same bits without adding the frames
    /// again for each frame.
    pub frame_sum: Option<&'a [f32]>,
}

/// The sum of every frame of `echo_1` (`(n_voxels, n_frames)`), added in
/// float32 in frame order starting from frame 0: the group sum
/// [`temporal_consistency`] forms when every frame joins the group.
pub fn sum_frames(echo_1: &[f32], n_voxels: usize) -> Vec<f32> {
    let mut frames = echo_1.chunks_exact(n_voxels.max(1));
    let mut total = frames.next().map(<[f32]>::to_vec).unwrap_or_default();
    for frame in frames {
        for (sum, &value) in total.iter_mut().zip(frame) {
            *sum += value;
        }
    }
    total
}

/// Pearson correlation of frame `t` with every frame over `voxels`.
///
/// One pass over each frame: with `a` frame `t` centred on its mean and `b`
/// the other frame, `sum(a (b - mean_b)) = sum(a b)` (the centred `a` sums
/// to zero up to rounding, which is subtracted too) and `sum((b - mean_b)^2)`
/// is accumulated around the frame's first value, which keeps the
/// cancellation small. This is O(voxels x frames) per call, and the
/// correlations are only compared with a float32 threshold.
fn correlations(echo_1: &[f32], n_voxels: usize, t: usize, voxels: &[usize]) -> Vec<f64> {
    let n_frames = echo_1.len() / n_voxels;
    let frame = |f: usize| &echo_1[f * n_voxels..(f + 1) * n_voxels];
    let count = voxels.len() as f64;
    let current = frame(t);
    let mean_a = voxels.iter().map(|&v| current[v] as f64).sum::<f64>() / count;
    let centred: Vec<f64> = voxels.iter().map(|&v| current[v] as f64 - mean_a).collect();
    let sum_a: f64 = centred.iter().sum();
    let ss_a: f64 = centred.iter().map(|a| a * a).sum();
    (0..n_frames)
        .map(|f| {
            let data = frame(f);
            let shift = voxels.first().map_or(0.0, |&v| data[v] as f64);
            let (mut sum_ab, mut sum_b, mut sum_bb) = (0.0, 0.0, 0.0);
            for (&v, &a) in voxels.iter().zip(&centred) {
                let b = data[v] as f64 - shift;
                sum_ab += a * b;
                sum_b += b;
                sum_bb += b * b;
            }
            let mean_b = sum_b / count;
            let cross = sum_ab - mean_b * sum_a;
            let ss_b = sum_bb - sum_b * mean_b;
            cross / (ss_a * ss_b).sqrt()
        })
        .collect()
}

/// Make one frame's unwrapping temporally consistent, in place.
///
/// `frame` is the unwrapped phase of frame `t`, `(n_voxels, n_echoes)`.
/// The frames whose first echo correlates with frame `t`'s above the
/// threshold over the brain mask are averaged; each masked voxel of the first
/// echo is shifted by the multiple of 2*pi that brings it closest to that
/// average (no shift if no frame qualifies, which needs frame `t` itself to
/// be constant). Each later echo is then shifted to the multiple of 2*pi
/// closest to the weighted fit through the echoes before it.
///
/// The average adds the selected frames in float32 in frame order and
/// divides in float64, and the shifts round half to even, as
/// `check_temporal_consistency_corr` did with numpy. The correlations are
/// computed in float64 rather than numpy's float32, so a frame whose
/// correlation lies within float32 rounding of the threshold can be chosen
/// differently.
pub fn temporal_consistency(frame: &mut [f32], inputs: &TemporalFrame<'_>) -> Result<()> {
    let n_voxels = inputs.mask.len();
    let n_echoes = inputs.tes.len();
    if n_echoes == 0 {
        return Err(Error::Value("tes must not be empty".into()));
    }
    if n_voxels == 0 || inputs.echo_1.len() % n_voxels != 0 {
        return Err(Error::Value(
            "echo_1 does not match the other arrays' shape".into(),
        ));
    }
    let n_frames = inputs.echo_1.len() / n_voxels;
    if inputs.t >= n_frames {
        return Err(Error::Value("t is out of range".into()));
    }
    if let Some(all) = inputs.frame_sum {
        check_volumes(all.len(), n_voxels, 1, "frame_sum")?;
    }
    check_volumes(inputs.brain_mask.len(), n_voxels, 1, "brain_mask")?;
    check_volumes(frame.len(), n_voxels, n_echoes, "frame")?;
    check_volumes(inputs.weights.len(), n_voxels, n_echoes, "weights")?;

    let brain: Vec<usize> = (0..n_voxels).filter(|&v| inputs.brain_mask[v]).collect();
    let masked: Vec<usize> = (0..n_voxels).filter(|&v| inputs.mask[v]).collect();

    // average the first echo over the frames that correlate with this one
    let selected: Vec<usize> = correlations(inputs.echo_1, n_voxels, inputs.t, &brain)
        .iter()
        .enumerate()
        .filter(|(_, c)| (**c as f32) > inputs.threshold)
        .map(|(f, _)| f)
        .collect();
    if let Some((&first, rest)) = selected.split_first() {
        let volume = |f: usize| &inputs.echo_1[f * n_voxels..(f + 1) * n_voxels];
        let total: Vec<f32> = match inputs.frame_sum {
            // every frame is in the group: the same sum, already added up
            Some(all) if selected.len() == n_frames => masked.iter().map(|&v| all[v]).collect(),
            _ => {
                let mut total: Vec<f32> = masked.iter().map(|&v| volume(first)[v]).collect();
                for &f in rest {
                    let data = volume(f);
                    for (sum, &v) in total.iter_mut().zip(&masked) {
                        *sum += data[v];
                    }
                }
                total
            }
        };
        let count = selected.len() as f64;
        let step = TWO_PI as f32;
        for (&sum, &v) in total.iter().zip(&masked) {
            let mean = (sum as f64 / count) as f32;
            let k = ((mean - frame[v]) / step).round_ties_even();
            frame[v] = (frame[v] as f64 + TWO_PI * k as f64) as f32;
        }
    }

    // then each later echo against the fit through the echoes before it
    for echo in 1..n_echoes {
        for &v in &masked {
            let fit = slope(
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
    Ok(())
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
    fn zero_weights_give_a_zero_slope() {
        let s = phase_slopes(&[1.0, 2.0], &[0.0, 0.0], &[1.0, 2.0], 1, F64).unwrap();
        assert_eq!(s, [0.0]);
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
        let inputs = TemporalFrame {
            echo_1: &echo_1,
            t: 0,
            brain_mask: &[true; 4],
            mask: &[true; 4],
            weights: &[1.0; 8],
            tes: &[1.0, 2.0],
            threshold: -2.0,
            precision: F64,
            frame_sum: None,
        };
        let mut with_sum = frame.clone();
        let all = sum_frames(&echo_1, 4);
        let summed = TemporalFrame {
            frame_sum: Some(&all),
            ..inputs
        };
        temporal_consistency(&mut with_sum, &summed).unwrap();
        temporal_consistency(&mut frame, &inputs).unwrap();
        assert_eq!(frame, with_sum);
        let expected = [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
        for (got, want) in frame.iter().zip(expected) {
            assert!((got - want).abs() < 1e-5, "{frame:?}");
        }
    }
}

//! ROMEO edge weights: a port of the `:romeo` preset of ROMEO.jl
//! src/weights.jl (flags 1-4; flags 5-6, `magweight` and `magweight2`, are
//! not ported).

use std::f32::consts::PI;
use std::iter::repeat_n;

use super::Dims;
use super::utility::{NBINS, gamma_fold, max0, rem2pi_nearest};

/// Optional inputs to the weight terms. A term whose input is missing is
/// switched off (`updateflags!` in ROMEO.jl).
#[derive(Clone, Copy, Default)]
pub struct WeightInputs<'a> {
    /// Magnitude, enabling the magnitude-coherence term.
    pub mag: Option<&'a [f32]>,
    /// Second-echo phase and the two echo times (of `phase`, then `phase2`),
    /// enabling the phase-gradient-coherence term.
    pub phase2: Option<(&'a [f32], [f32; 2])>,
    /// Voxels to include; edges touching a voxel outside get weight 0.
    pub mask: Option<&'a [bool]>,
}

/// Rescale a raw weight w in [0, 1] to a bin in [1, NBINS]; any other value
/// (including NaN) maps to 0, meaning "edge invalid, not enqueued". Matches
/// `rescale(w)` in ROMEO.jl.
#[inline]
fn rescale_weight(w: f32) -> u8 {
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let invalid = !(w >= 0.0) | !(w <= 1.0);
    let raw = (1.0 - w) * (NBINS - 1) as f32;
    // C lround: half away from zero, as f32::round
    let bin = (raw.round() as i32).max(1) as u8;
    if invalid { 0 } else { bin }
}

#[inline]
fn phase_coherence(a: f32, b: f32) -> f32 {
    1.0 - (gamma_fold(a - b) / PI).abs()
}

#[inline]
fn phase_gradient_coherence(a: f32, b: f32, a2: f32, b2: f32, te1: f32, te2: f32) -> f32 {
    let g1 = gamma_fold(a - b);
    let g2 = gamma_fold(a2 - b2);
    let ratio = te1 / te2;
    max0(1.0 - (g1 - g2 * ratio).abs())
}

#[inline]
fn mag_coherence(small: f32, big: f32) -> f32 {
    let r = small / big;
    r * r
}

/// Three-point phase linearity: Julia's `phaselinearity(P, i, j, k)`.
///
/// The NaN guard matches the post-v1.0.0 ROMEO.jl master: any NaN operand
/// collapses the triplet to 0.5 rather than propagating. Julia's
/// `max(0, NaN)` is NaN, so it checks after the max; here `max0` would hide
/// the NaN, so the check comes first.
#[inline]
fn phase_linearity_triplet(pi: f32, pj: f32, pk: f32) -> f32 {
    let s = pi - 2.0 * pj + pk;
    let r = rem2pi_nearest(s);
    let val = 1.0 - (r / 2.0).abs();
    if val.is_nan() { 0.5 } else { max0(val) }
}

/// Phase linearity of an edge at the border of the volume.
const BORDER_LINEARITY: f32 = 0.9;

/// Whether the edge from position `i` to `i + 1` of an axis with `len` voxels
/// has a voxel beyond each of its ends.
#[inline]
fn has_both_beyond(i: usize, len: usize) -> bool {
    (i >= 1) & (i + 2 < len)
}

/// Phase linearity centred on every voxel along the axis with linear step
/// `stride`, into `out`. The values at the two ends of the axis are not
/// meaningful: they miss a neighbour, or take one from another row.
/// [`calculate_weights_impl`] does not use them.
///
/// An edge's linearity is the product of the values at its two voxels, so
/// each value serves two edges.
fn phase_linearity(phase: &[f32], stride: usize, out: &mut [f32]) {
    let n = phase.len();
    if n <= 2 * stride {
        return;
    }
    let before = &phase[..n - 2 * stride];
    let centre = &phase[stride..n - stride];
    let after = &phase[2 * stride..];
    let out = &mut out[stride..n - stride];
    for (((o, &h), &i), &j) in out.iter_mut().zip(before).zip(centre).zip(after) {
        *o = phase_linearity_triplet(h, i, j);
    }
}

/// The two ends of the edges that start in a row: the row's values in
/// `volume` and those `stride` further on.
#[inline]
fn row_ends(
    volume: &[f32],
    row: usize,
    len: usize,
    stride: usize,
) -> impl Iterator<Item = (f32, f32)> {
    let starts = &volume[row..row + len];
    let ends = &volume[row + stride..row + stride + len];
    starts.iter().copied().zip(ends.iter().copied())
}

/// Multiply each weight by a term's score, rescaled so that no term alone can
/// bring a weight to 0.
#[inline]
fn apply_term(weights: &mut [f32], scores: impl Iterator<Item = f32>) {
    for (w, score) in weights.iter_mut().zip(scores) {
        *w *= 0.1 + 0.9 * score;
    }
}

/// The weight loop shared by the binned (unwrap) and raw (voxel quality)
/// paths: `rescale` maps each raw weight to the output type. Out-of-volume
/// and masked edges are left at `T::default()` (0).
///
/// Mirrors `calculateweights_romeo(wrapped, flags)` plus the edge-zeroing
/// tail of `calculateweights` in ROMEO.jl. It works on a row of edges at a
/// time, one term after the other, so that every loop is simple enough for
/// the compiler to vectorize. The terms multiply each weight in ROMEO's order.
fn calculate_weights_impl<T: Copy + Default>(
    phase: &[f32],
    dims: Dims,
    inputs: WeightInputs,
    rescale: impl Fn(f32) -> T,
) -> Vec<T> {
    let Dims { nx, ny, nz } = dims;
    let n = dims.len();
    let mask = inputs.mask;
    assert_eq!(phase.len(), n, "phase does not match the volume");
    assert!(
        inputs.mag.is_none_or(|m| m.len() == n),
        "mag does not match the volume"
    );
    assert!(
        mask.is_none_or(|m| m.len() == n),
        "mask does not match the volume"
    );
    assert!(
        inputs.phase2.is_none_or(|(p, _)| p.len() == n),
        "phase2 does not match the volume"
    );
    let mut weights = vec![T::default(); 3 * n];
    if n == 0 {
        return weights;
    }

    let mut linearity = vec![0.0f32; n];
    let mut row_weights = vec![0.0f32; nx];
    for (dim, stride) in [1, nx, nx * ny].into_iter().enumerate() {
        phase_linearity(phase, stride, &mut linearity);
        // edges per row, and rows, that have a next voxel along `dim`
        let len = if dim == 0 { nx.saturating_sub(1) } else { nx };
        let rows_y = if dim == 1 { ny.saturating_sub(1) } else { ny };
        let rows_z = if dim == 2 { nz.saturating_sub(1) } else { nz };
        for k in 0..rows_z {
            for j in 0..rows_y {
                let row = nx * (j + ny * k);
                let w = &mut row_weights[..len];
                w.fill(1.0);

                apply_term(
                    w,
                    row_ends(phase, row, len, stride).map(|(a, b)| phase_coherence(a, b)),
                );
                if let Some((phase2, tes)) = inputs.phase2 {
                    apply_term(
                        w,
                        row_ends(phase, row, len, stride)
                            .zip(row_ends(phase2, row, len, stride))
                            .map(|((a, b), (a2, b2))| {
                                phase_gradient_coherence(a, b, a2, b2, tes[0], tes[1])
                            }),
                    );
                }
                // an edge without voxels beyond both its ends gets the border
                // value
                if (dim == 1 && !has_both_beyond(j, ny)) || (dim == 2 && !has_both_beyond(k, nz)) {
                    apply_term(w, repeat_n(BORDER_LINEARITY, len));
                } else {
                    let ends = row_ends(&linearity, row, len, stride).enumerate();
                    apply_term(
                        w,
                        ends.map(|(i, (a, b))| {
                            if dim != 0 || has_both_beyond(i, nx) {
                                a * b
                            } else {
                                BORDER_LINEARITY
                            }
                        }),
                    );
                }
                if let Some(mag) = inputs.mag {
                    apply_term(
                        w,
                        row_ends(mag, row, len, stride).map(|(a, b)| {
                            // std::min / std::max argument order, for NaN
                            let small = if b < a { b } else { a };
                            let big = if a < b { b } else { a };
                            mag_coherence(small, big)
                        }),
                    );
                }

                let edges = weights[3 * row..3 * (row + len)].chunks_exact_mut(3);
                match mask {
                    None => {
                        for (edge, &w) in edges.zip(&*w) {
                            edge[dim] = rescale(w);
                        }
                    }
                    Some(mask) => {
                        let starts = &mask[row..row + len];
                        let ends = &mask[row + stride..row + stride + len];
                        for ((edge, &w), (&a, &b)) in edges.zip(&*w).zip(starts.iter().zip(ends)) {
                            edge[dim] = if a & b { rescale(w) } else { T::default() };
                        }
                    }
                }
            }
        }
    }
    weights
}

/// Binned edge weights (the unwrap path): 0 marks an invalid edge, otherwise
/// a bin in [1, 255] where lower is more reliable.
pub fn calculate_weights_romeo(phase: &[f32], dims: Dims, inputs: WeightInputs) -> Vec<u8> {
    calculate_weights_impl(phase, dims, inputs, rescale_weight)
}

/// Raw edge weights in [0, 1] (the voxel-quality path). Out-of-range and NaN
/// weights collapse to 0, as Julia's `rescale` maps invalid values, which
/// keeps the quality map finite.
pub fn calculate_weights_romeo_raw(phase: &[f32], dims: Dims, inputs: WeightInputs) -> Vec<f32> {
    calculate_weights_impl(phase, dims, inputs, |w| {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(w >= 0.0) || !(w <= 1.0) { 0.0 } else { w }
    })
}

//! ROMEO edge weights: a port of the `:romeo` preset of ROMEO.jl
//! src/weights.jl (flags 1-4; flags 5-6, `magweight` and `magweight2`, are
//! not ported).

use std::f32::consts::PI;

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
    if !(w >= 0.0) || !(w <= 1.0) {
        return 0;
    }
    let raw = (1.0 - w) * (NBINS - 1) as f32;
    // C lround: half away from zero, as f32::round
    let bin = raw.round() as i32;
    bin.max(1) as u8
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
    if val.is_nan() {
        return 0.5;
    }
    max0(val)
}

/// Read `values[i]` without a bounds check.
///
/// The weight loop only forms an edge (i, j) when j's voxel is inside the
/// volume (`i + 1 < nx` and so on, so j < n), phase linearity tests its two
/// outer voxels explicitly, and `calculate_weights_impl` checks once that
/// every input has n voxels. The per-read checks this skips cost about a
/// third of the loop's time.
#[inline(always)]
fn at<T: Copy>(values: &[T], i: usize) -> T {
    debug_assert!(i < values.len());
    // SAFETY: in range, as above.
    unsafe { *values.get_unchecked(i) }
}

/// Two-point phase linearity: Julia's `phaselinearity(P, i, j)`. If the
/// voxels beyond both ends of the edge exist, the product of the two
/// triplets; otherwise the border value 0.9.
///
/// `stride` is the linear step from `i` to `j` (+1, +nx or +nx*ny), so the
/// voxels beyond the ends are `i - stride` and `j + stride`.
#[inline]
fn phase_linearity(phase: &[f32], i: usize, j: usize, stride: usize) -> f32 {
    if i < stride || j + stride >= phase.len() {
        return 0.9;
    }
    let h = i - stride;
    let k = j + stride;
    let (ph, pi, pj, pk) = (at(phase, h), at(phase, i), at(phase, j), at(phase, k));
    phase_linearity_triplet(ph, pi, pj) * phase_linearity_triplet(pi, pj, pk)
}

/// The weight loop shared by the binned (unwrap) and raw (voxel quality)
/// paths: `rescale` maps each raw weight to the output type. Out-of-volume
/// and masked edges are left at `T::default()` (0).
///
/// Mirrors `calculateweights_romeo(wrapped, flags)` plus the edge-zeroing
/// tail of `calculateweights` in ROMEO.jl.
fn calculate_weights_impl<T: Copy + Default>(
    phase: &[f32],
    dims: Dims,
    inputs: WeightInputs,
    rescale: impl Fn(f32) -> T,
) -> Vec<T> {
    let Dims { nx, ny, nz } = dims;
    let n = dims.len();
    let (sx, sy, sz) = (1, nx, nx * ny);
    let mask = inputs.mask;
    // Every input covers the volume; the unchecked reads below rely on it.
    assert_eq!(phase.len(), n, "phase does not match the volume");
    assert!(
        inputs.mag.is_none_or(|m| m.len() == n),
        "mag does not match the volume"
    );
    assert!(
        inputs.mask.is_none_or(|m| m.len() == n),
        "mask does not match the volume"
    );
    assert!(
        inputs.phase2.is_none_or(|(p, _)| p.len() == n),
        "phase2 does not match the volume"
    );
    let mut weights = vec![T::default(); 3 * n];

    // ROMEO's `mag .* mask` pre-pass, without the copy: a masked-out voxel
    // reads as 0 magnitude.
    let mag_at = |mag: &[f32], i: usize| -> f32 {
        if mask.is_some_and(|m| !at(m, i)) {
            0.0
        } else {
            at(mag, i)
        }
    };

    let edge_weight = |i: usize, j: usize, stride: usize| -> f32 {
        let mut w = 1.0f32;
        // phase coherence
        let (pi, pj) = (at(phase, i), at(phase, j));
        w *= 0.1 + 0.9 * phase_coherence(pi, pj);
        if let Some((phase2, tes)) = inputs.phase2 {
            w *= 0.1
                + 0.9
                    * phase_gradient_coherence(
                        pi,
                        pj,
                        at(phase2, i),
                        at(phase2, j),
                        tes[0],
                        tes[1],
                    );
        }
        // phase linearity
        w *= 0.1 + 0.9 * phase_linearity(phase, i, j, stride);
        if let Some(mag) = inputs.mag {
            let mi = mag_at(mag, i);
            let mj = mag_at(mag, j);
            // std::min / std::max argument order, for NaN
            let small = if mj < mi { mj } else { mi };
            let big = if mi < mj { mj } else { mi };
            w *= 0.1 + 0.9 * mag_coherence(small, big);
        }
        w
    };

    // One pass in (k, j, i) order. Edges off the end of the volume are
    // skipped by the bounds tests, so they keep their 0.
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let idx = i + nx * (j + ny * k);
                if mask.is_some_and(|m| !m[idx]) {
                    continue;
                }
                if i + 1 < nx {
                    weights[3 * idx] = rescale(edge_weight(idx, idx + sx, sx));
                }
                if j + 1 < ny {
                    weights[1 + 3 * idx] = rescale(edge_weight(idx, idx + sy, sy));
                }
                if k + 1 < nz {
                    weights[2 + 3 * idx] = rescale(edge_weight(idx, idx + sz, sz));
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

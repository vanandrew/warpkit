use std::f32::consts::{PI, TAU};

/// Number of weight bins used by the bucket priority queue.
/// Matches ROMEO.jl's `const NBINS = 256`.
pub const NBINS: usize = 256;

/// Fold x into [-π, π] when only one wrap can have occurred.
/// Ports `γ(x)` from ROMEO.jl src/utility.jl.
#[inline]
pub fn gamma_fold(x: f32) -> f32 {
    // Both candidates are computed up front so this compiles to selects, not
    // branches: real phase data crosses ±π often enough that the branches
    // mispredict (it more than doubled the cost of the weight loop).
    let up = x + TAU;
    let down = x - TAU;
    let folded = if x > PI { down } else { x };
    if x < -PI { up } else { folded }
}

/// Julia's `rem2pi(x, RoundNearest)`: fold x into (-π, π], no fast path.
#[inline]
pub fn rem2pi_nearest(x: f32) -> f32 {
    x - TAU * (x / TAU).round()
}

/// Unwrap `new` against `old` by snapping their difference to a multiple of
/// 2π. Ports `unwrapvoxel` from ROMEO.jl src/algorithm.jl.
#[inline]
pub fn unwrap_voxel(new: f32, old: f32) -> f32 {
    new - TAU * ((new - old) / TAU).round()
}

/// max(0, v), with NaN giving 0 (as C++'s `std::max(0, v)` does).
///
/// `f32::max` compiles to one instruction (fmaxnm on aarch64) where the
/// comparison form compiled to a branch, and on real phase data the sign of
/// these terms is close to random, so the branch mispredicted constantly.
/// The two differ at most in the sign of a zero result, which no caller can
/// see: each result ends up in `0.1 + 0.9 * x` (the linearity term through a
/// product first), where a signed zero contributes the same 0.1.
#[inline]
pub fn max0(v: f32) -> f32 {
    v.max(0.0)
}

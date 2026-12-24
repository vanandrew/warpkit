use std::f32::consts::TAU;

use super::Dims;
use super::algorithm::GrowRegion;
use super::priority_queue::check_item_count;
use super::utility::unwrap_voxel;
use super::weights::{WeightInputs, calculate_weights_romeo};
use crate::error::{Error, Result};

/// The median; for an even count, the mean of the two middle values.
/// Selection rather than a full sort.
fn median_in_place(xs: &mut [f32]) -> f32 {
    let len = xs.len();
    let mid = len / 2;
    let (left, &mut upper, _) = xs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if len % 2 == 1 {
        return upper;
    }
    // the left partition's max is the other middle value
    let lower = left.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (upper + lower) / 2.0
}

/// Subtract 2π * median(round(wrapped[mask & finite] / 2π)) from every
/// voxel: the `correctglobal` branch of `unwrap!` in ROMEO.jl
/// src/unwrapping.jl.
///
/// A median halfway between two integers is rounded down, which ROMEO.jl does
/// not do: half a turn would shift the volume by π. Always rounding the same way,
/// not towards zero, gives volumes that are whole turns apart the same result.
pub fn correct_global(wrapped: &mut [f32], mask: Option<&[bool]>) {
    let masked = wrapped
        .iter()
        .enumerate()
        .filter(|&(i, _)| mask.is_none_or(|m| m[i]))
        .map(|(_, &w)| w);
    let shift = global_shift(masked);
    for w in wrapped.iter_mut() {
        *w -= shift;
    }
}

/// 2π * median(round(value / 2π)) over the finite `values`, 0 if there are none.
fn global_shift(values: impl Iterator<Item = f32>) -> f32 {
    let mut rounded: Vec<f32> = values
        .filter(|w| w.is_finite())
        .map(|w| (w / TAU).round())
        .collect();
    if rounded.is_empty() {
        return 0.0;
    }
    TAU * median_in_place(&mut rounded).floor()
}

/// [`correct_global`] for each region on its own. The voxels in `others` belong to
/// one region each, and the rest of the `visited` ones to the first. Voxels in no
/// region are shifted with the first.
fn correct_regions(wrapped: &mut [f32], visited: &[u8], others: &[Vec<u32>]) {
    let mut shifts = vec![f32::NAN; wrapped.len()];
    for region in others {
        let shift = global_shift(region.iter().map(|&vox| wrapped[vox as usize]));
        for &vox in region {
            shifts[vox as usize] = shift;
        }
    }
    let first = (0..wrapped.len())
        .filter(|&vox| visited[vox] != 0 && shifts[vox].is_nan())
        .map(|vox| wrapped[vox]);
    let first_shift = global_shift(first);
    for (w, shift) in wrapped.iter_mut().zip(shifts) {
        *w -= if shift.is_nan() { first_shift } else { shift };
    }
}

/// Options for [`unwrap_3d`].
#[derive(Clone, Copy)]
pub struct Unwrap3dOptions<'a> {
    pub mag: Option<&'a [f32]>,
    pub mask: Option<&'a [bool]>,
    /// Apply the global 2π shift after growing, to each region on its own.
    pub correct_global: bool,
    pub maxseeds: i64,
    /// Second echo and the echo times (of the volume, then `phase2`). Feeds
    /// the phase-gradient-coherence weight and the multi-echo seed
    /// correction; only the 4D path sets it.
    pub phase2: Option<(&'a [f32], f32, f32)>,
}

/// 3D ROMEO unwrap of `wrapped`, in place: a port of
/// `unwrap!(::AbstractArray{T,3}; ...)` in ROMEO.jl src/unwrapping.jl with
/// the `:romeo` weights.
pub fn unwrap_3d(wrapped: &mut [f32], dims: Dims, opts: Unwrap3dOptions) -> Result<()> {
    check_item_count(3 * dims.len())?;
    let inputs = WeightInputs {
        mag: opts.mag,
        phase2: opts.phase2.map(|(p2, te1, te2)| (p2, [te1, te2])),
        mask: opts.mask,
    };
    let weights = calculate_weights_romeo(wrapped, dims, inputs);

    // Julia: @assert sum(weights) != 0 "Unwrap-weights are all zero!"
    if weights.iter().all(|&w| w == 0) {
        return Err(Error::Runtime(
            "unwrap_3d: all edge weights are zero".into(),
        ));
    }

    let mut visited = vec![0u8; dims.len()];
    let others = GrowRegion {
        wrapped: &mut *wrapped,
        strides: [1, dims.nx, dims.nx * dims.ny],
        weights: &weights,
        visited: &mut visited,
        phase2: opts.phase2,
    }
    .run(opts.maxseeds);

    if !opts.correct_global {
        return Ok(());
    }
    if others.is_empty() {
        correct_global(wrapped, opts.mask);
    } else {
        correct_regions(wrapped, &visited, &others);
    }
    Ok(())
}

/// Multi-echo ROMEO unwrap of `wrapped` (nx, ny, nz, ne), in place: a port
/// of `unwrap!(::AbstractArray{T,4}; TEs, ...)` in ROMEO.jl
/// src/unwrapping.jl with the default template (the first echo), minus the
/// `individual` and `temporal_uncertain_unwrapping` branches.
///
/// 1. Unwrap the first echo spatially, with the second echo as `phase2`.
/// 2. Unwrap each later echo e voxel by voxel against echo e - 1, scaled by
///    tes[e] / tes[e - 1].
///
/// Only the first echo of `mag4d` is used.
#[allow(clippy::too_many_arguments)]
pub fn unwrap_4d(
    wrapped: &mut [f32],
    dims: Dims,
    ne: usize,
    tes: &[f32],
    mag4d: Option<&[f32]>,
    mask: Option<&[bool]>,
    correct_global: bool,
    maxseeds: i64,
) -> Result<()> {
    if ne < 2 {
        return Err(Error::Value("unwrap_4d: need at least 2 echoes".into()));
    }
    let vol = dims.len();

    {
        let (first, rest) = wrapped.split_at_mut(vol);
        let opts = Unwrap3dOptions {
            mag: mag4d.map(|m| &m[..vol]),
            mask,
            correct_global,
            maxseeds,
            phase2: Some((&rest[..vol], tes[0], tes[1])),
        };
        unwrap_3d(first, dims, opts)?;
    }

    unwrap_later_echoes(wrapped, vol, tes, 1);
    Ok(())
}

/// Step 2 of [`unwrap_4d`]: unwrap each echo `e >= start` of `wrapped`
/// (`tes.len()` volumes of `vol` voxels), in place, voxel by voxel against
/// echo e - 1 scaled by tes[e] / tes[e - 1]. Echoes before `start` must
/// already be unwrapped; `start` is at least 1.
pub fn unwrap_later_echoes(wrapped: &mut [f32], vol: usize, tes: &[f32], start: usize) {
    for e in start.max(1)..tes.len() {
        let ratio = tes[e] / tes[e - 1];
        let (done, rest) = wrapped.split_at_mut(e * vol);
        let reference = &done[(e - 1) * vol..];
        for (value, &r) in rest[..vol].iter_mut().zip(reference) {
            *value = unwrap_voxel(*value, r * ratio);
        }
    }
}

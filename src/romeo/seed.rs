use std::f32::consts::TAU;

use super::utility::rem2pi_nearest;

/// Single-echo seed correction: snap the seed voxel's phase into (-π, π].
/// Ports the `else` branch of `seedcorrection!` in ROMEO.jl src/seed.jl.
#[inline]
pub fn seed_correction_single(wrapped: &mut [f32], vox: usize) {
    wrapped[vox] = rem2pi_nearest(wrapped[vox]);
}

/// Multi-echo seed correction: pick the 2π offset that best aligns the
/// seed's phase evolution with a second echo. Ports the
/// `if haskey(:phase2, :TEs)` branch of `seedcorrection!` verbatim,
/// including the `(|off1| + |off2|) / 100` tiebreaker that penalizes larger
/// offsets (it matters when TE1 == 2 * TE2).
pub fn seed_correction_multiecho(
    wrapped: &mut [f32],
    vox: usize,
    phase2: &[f32],
    te1: f32,
    te2: f32,
) {
    let mut best = f32::INFINITY;
    let mut chosen_off1 = 0i32;
    for off1 in -2i32..=2 {
        for off2 in -1i32..=1 {
            let mut diff = ((wrapped[vox] + TAU * off1 as f32) / te1
                - (phase2[vox] + TAU * off2 as f32) / te2)
                .abs();
            diff += (off1.abs() + off2.abs()) as f32 / 100.0;
            if diff < best {
                best = diff;
                chosen_off1 = off1;
            }
        }
    }
    wrapped[vox] += TAU * chosen_off1 as f32;
}

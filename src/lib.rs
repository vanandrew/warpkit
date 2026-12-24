//! warpkit's compiled core: ROMEO phase unwrapping and the warp kernels,
//! exposed to Python as `warpkit._core`.
//!
//! The kernels (`romeo`, `warps`, `morphology`, `fieldmap`, `geometry`,
//! `parallel`) are plain Rust with
//! no PyO3 types; `bindings` converts arguments and releases the GIL around
//! them.

// The kernels index fixed-size arrays in explicit loops on purpose: they keep
// ITK's statement and evaluation order, which the reference tests depend on.
#![allow(clippy::needless_range_loop)]

mod bindings;
mod error;
mod fieldmap;
mod geometry;
mod morphology;
mod parallel;
mod phase;
mod romeo;
mod warps;

use pyo3::prelude::*;

/// Compiled core of warpkit: ROMEO phase unwrapping, warp operations
/// (displacement inversion, resampling, Jacobian determinant, Hausdorff distance),
/// binary morphology on 3D masks, and MEDIC's per-frame field-map fit and
/// temporal-consistency correction.
///
/// These are low-level functions that operate on plain NumPy arrays. Most users
/// should call the NIfTI-aware wrappers in :mod:`warpkit.unwrap` and
/// :mod:`warpkit.utilities` instead, which handle image orientation and the sign
/// conventions of the different warp formats.
///
/// Array arguments are converted to Fortran-ordered arrays of the annotated dtype,
/// copying when necessary.
#[pymodule(gil_used = false)]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use bindings::{fieldmap, morphology, romeo, threads, warps};
    bindings::warm_up(m.py())?;
    m.add_function(wrap_pyfunction!(romeo::calculate_weights, m)?)?;
    m.add_function(wrap_pyfunction!(romeo::romeo_voxelquality, m)?)?;
    m.add_function(wrap_pyfunction!(romeo::romeo_unwrap3d, m)?)?;
    m.add_function(wrap_pyfunction!(romeo::romeo_unwrap4d, m)?)?;
    m.add_function(wrap_pyfunction!(romeo::romeo_unwrap_echoes, m)?)?;
    m.add_function(wrap_pyfunction!(romeo::romeo_correct_global, m)?)?;
    m.add_function(wrap_pyfunction!(warps::invert_displacement_map, m)?)?;
    m.add_function(wrap_pyfunction!(warps::invert_displacement_field, m)?)?;
    m.add_function(wrap_pyfunction!(warps::compute_jacobian_determinant, m)?)?;
    m.add_function(wrap_pyfunction!(warps::compose_transforms, m)?)?;
    m.add_function(wrap_pyfunction!(warps::resample, m)?)?;
    m.add_function(wrap_pyfunction!(warps::compute_hausdorff_distance, m)?)?;
    m.add_function(wrap_pyfunction!(threads::set_thread_limit, m)?)?;
    m.add_function(wrap_pyfunction!(threads::thread_count, m)?)?;
    m.add_function(wrap_pyfunction!(fieldmap::phase_slopes, m)?)?;
    m.add_function(wrap_pyfunction!(fieldmap::echo_turns, m)?)?;
    m.add_function(wrap_pyfunction!(fieldmap::correlated_frames, m)?)?;
    m.add_function(wrap_pyfunction!(fieldmap::average_frame_groups, m)?)?;
    m.add_function(wrap_pyfunction!(fieldmap::temporal_consistency, m)?)?;
    m.add_function(wrap_pyfunction!(fieldmap::wrap_phase, m)?)?;
    m.add_function(wrap_pyfunction!(morphology::binary_erosion, m)?)?;
    m.add_function(wrap_pyfunction!(morphology::binary_dilation, m)?)?;
    m.add_function(wrap_pyfunction!(morphology::binary_fill_holes, m)?)?;
    m.add_function(wrap_pyfunction!(
        morphology::largest_connected_component,
        m
    )?)?;
    Ok(())
}

//! Bindings for the MEDIC field-map fit and temporal-consistency kernels.

use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{as_farray, data, to_farray};
use crate::fieldmap::{self, Precision, TemporalFrame};
use crate::phase;

fn require_ndim(shape: &[usize], ndim: usize, name: &str) -> PyResult<()> {
    if shape.len() != ndim {
        return Err(PyValueError::new_err(format!("{name} must be {ndim}D")));
    }
    Ok(())
}

/// Fit the weighted slope of phase against echo time in every voxel.
///
/// For each voxel this fits ``phase = slope * tes`` through the origin,
/// weighting each echo by ``weights``: ``slope = sum(w x * w y) / sum((w
/// x)**2)`` with ``x`` the echo times, as
/// :func:`warpkit.model.weighted_regression` does. A voxel whose weights are
/// all 0 gets a slope of 0. The sums add the echoes in the order numpy does,
/// which is pairwise for some of them from 8 echoes on. ``wx_float32`` and
/// ``wy_float32`` round the products ``w * x`` and ``w * y`` to float32, for
/// results identical to ``weighted_regression`` on float32 operands.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz, n_echoes)
///     Unwrapped phase.
/// weights : array_like of float64, shape (nx, ny, nz, n_echoes)
///     Weight of each echo, for example its magnitude.
/// tes : array_like of float64, shape (n_echoes,)
///     Echo times.
/// wx_float32 : bool, default False
///     Compute ``w * x``, its sum of squares and the division by it in
///     float32.
/// wy_float32 : bool, default False
///     Compute ``w * y`` in float32.
///
/// Returns
/// -------
/// numpy.ndarray of float64, shape (nx, ny, nz)
///     Slope in each voxel, in radians per unit of `tes`.
///
/// Raises
/// ------
/// ValueError
///     If the shapes do not match or `tes` is empty.
#[pyfunction]
#[pyo3(signature = (phase, weights, tes, wx_float32=false, wy_float32=false))]
pub fn phase_slopes<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    wx_float32: bool,
    wy_float32: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let phase = as_farray::<f32>(phase)?;
    let weights = as_farray::<f64>(weights)?;
    let tes = as_farray::<f64>(tes)?;
    require_ndim(phase.shape(), 4, "phase")?;
    if weights.shape() != phase.shape() {
        return Err(PyValueError::new_err(
            "weights must have the same shape as phase",
        ));
    }
    if tes.len() != phase.shape()[3] {
        return Err(PyValueError::new_err(
            "tes must have one entry per echo of phase",
        ));
    }
    let shape = phase.shape()[..3].to_vec();
    let n_voxels = shape.iter().product();
    let precision = Precision {
        wx_f32: wx_float32,
        wy_f32: wy_float32,
    };
    let (p, w, x) = (data(&phase)?, data(&weights)?, data(&tes)?);
    let slopes = py.detach(|| fieldmap::phase_slopes(p, w, x, n_voxels, precision))?;
    to_farray(py, slopes, &shape)
}

/// Find the whole turns that bring each echo in line with the echoes before it.
///
/// For each echo after the first, the weighted fit through the origin of the
/// echoes before it (see :func:`phase_slopes`, in float32) predicts its phase in
/// every voxel of `mask`. The most common number of turns between the prediction
/// and the phase is the result for that echo, and the lowest of equally common
/// ones. The fits for later echoes see it shifted by these.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz, n_echoes)
///     Unwrapped phase, echoes in ascending echo time.
/// weights : array_like of float32, shape (nx, ny, nz, n_echoes)
///     Weight of each echo, for example its magnitude.
/// tes : array_like of float64, shape (n_echoes,)
///     Echo times.
/// mask : array_like of bool, shape (nx, ny, nz)
///     Voxels to compare.
///
/// Returns
/// -------
/// numpy.ndarray of int64, shape (n_echoes,)
///     Multiples of 2*pi to add to each echo. 0 for the first.
///
/// Raises
/// ------
/// ValueError
///     If the shapes do not match or `tes` is empty.
#[pyfunction]
pub fn echo_turns<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
    let phase = as_farray::<f32>(phase)?;
    let weights = as_farray::<f32>(weights)?;
    let tes = as_farray::<f64>(tes)?;
    let mask = as_farray::<bool>(mask)?;
    require_ndim(phase.shape(), 4, "phase")?;
    if weights.shape() != phase.shape() || *mask.shape() != phase.shape()[..3] {
        return Err(PyValueError::new_err(
            "weights must have the same shape as phase, and mask the same spatial shape",
        ));
    }
    if tes.len() != phase.shape()[3] {
        return Err(PyValueError::new_err(
            "tes must have one entry per echo of phase",
        ));
    }
    let (p, w, x, m) = (data(&phase)?, data(&weights)?, data(&tes)?, data(&mask)?);
    let turns = py.detach(|| fieldmap::echo_turns(p, w, x, m))?;
    let shape = [turns.len()];
    to_farray(py, turns, &shape)
}

/// Find the frames whose first echo is like that of each frame of a batch.
///
/// Two frames are alike if their Pearson correlation over the brain mask of the
/// frame of the batch is above `threshold`. Frames that are done together share
/// each read of `echo_1`, which takes most of the time. Rounding (about 1e-14)
/// depends on which frames are in a batch.
///
/// Parameters
/// ----------
/// echo_1 : array_like of float32, shape (nx, ny, nz, n_frames)
///     Unwrapped first-echo phase of every frame. All values must be finite,
///     also those outside the masks. Pass a Fortran-ordered array to avoid a copy
///     on every call.
/// first : int
///     Index in `echo_1` of the first frame of the batch.
/// brain_masks : array_like of bool, shape (nx, ny, nz, n_batch)
///     Brain masks of the frames of the batch, which are consecutive.
/// threshold : float, default 0.98
///     Minimum correlation, compared in float32.
///
/// Returns
/// -------
/// numpy.ndarray of bool, shape (n_frames, n_batch)
///     Whether each frame of `echo_1` is like each frame of the batch. A frame
///     that is constant over the brain mask is like none.
///
/// Raises
/// ------
/// ValueError
///     If the shapes do not match or the batch goes past the last frame.
#[pyfunction]
#[pyo3(signature = (echo_1, first, brain_masks, threshold=0.98))]
pub fn correlated_frames<'py>(
    py: Python<'py>,
    echo_1: &Bound<'py, PyAny>,
    first: usize,
    brain_masks: &Bound<'py, PyAny>,
    threshold: f64,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let echo_1 = as_farray::<f32>(echo_1)?;
    let brain_masks = as_farray::<bool>(brain_masks)?;
    require_ndim(echo_1.shape(), 4, "echo_1")?;
    require_ndim(brain_masks.shape(), 4, "brain_masks")?;
    if echo_1.shape()[..3] != brain_masks.shape()[..3] {
        return Err(PyValueError::new_err(
            "echo_1 and brain_masks must have the same spatial shape",
        ));
    }
    let shape = [echo_1.shape()[3], brain_masks.shape()[3]];
    let n_voxels = echo_1.shape()[..3].iter().product();
    let (values, masks) = (data(&echo_1)?, data(&brain_masks)?);
    let members = py
        .detach(|| fieldmap::correlated_frames(values, first, masks, n_voxels, threshold as f32))?;
    to_farray(py, members, &shape)
}

/// Average groups of frames, voxel by voxel.
///
/// A voxel of a frame counts where its mask is above 0. An average does not depend
/// on the other groups. Groups that are done together share each read of `echo_1`,
/// which takes most of the time.
///
/// Parameters
/// ----------
/// echo_1 : array_like of float32, shape (nx, ny, nz, n_frames)
///     Frames to average. Pass a Fortran-ordered array to avoid a copy.
/// masks : array_like of int8, shape (nx, ny, nz, n_frames)
///     Mask of each frame. Pass a Fortran-ordered array to avoid a copy.
/// members : array_like of bool, shape (n_frames, n_groups)
///     Whether each frame is in each group, as from :func:`correlated_frames`.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz, n_groups)
///     The average over each group; NaN where none of its frames counts.
///
/// Raises
/// ------
/// ValueError
///     If `echo_1` is not 4D or has no frames, or the shapes do not match.
#[pyfunction]
pub fn average_frame_groups<'py>(
    py: Python<'py>,
    echo_1: &Bound<'py, PyAny>,
    masks: &Bound<'py, PyAny>,
    members: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let echo_1 = as_farray::<f32>(echo_1)?;
    let masks = as_farray::<i8>(masks)?;
    let members = as_farray::<bool>(members)?;
    require_ndim(echo_1.shape(), 4, "echo_1")?;
    if masks.shape() != echo_1.shape() {
        return Err(PyValueError::new_err("masks must have the shape of echo_1"));
    }
    require_ndim(members.shape(), 2, "members")?;
    if members.shape()[0] != echo_1.shape()[3] {
        return Err(PyValueError::new_err(
            "members must have one row per frame of echo_1",
        ));
    }
    let mut shape = echo_1.shape().to_vec();
    shape[3] = members.shape()[1];
    let n_voxels = shape[..3].iter().product();
    let (values, masks, groups) = (data(&echo_1)?, data(&masks)?, data(&members)?);
    let averages = py.detach(|| fieldmap::average_frame_groups(values, masks, groups, n_voxels))?;
    to_farray(py, averages, &shape)
}

/// Make one frame's unwrapped phase temporally consistent.
///
/// Each voxel of `mask` in the first echo of `frame` is shifted by the multiple
/// of 2*pi that brings it closest to the average over the frames like it. Each
/// later echo is then shifted, voxel by voxel, to the multiple of 2*pi closest
/// to the weighted fit through the origin of the echoes before it (see
/// :func:`phase_slopes`, whose precision flags `wx_float32` and `wy_float32`
/// are). Shifts round half to even.
///
/// Parameters
/// ----------
/// frame : array_like of float32, shape (nx, ny, nz, n_echoes)
///     Unwrapped phase of the frame to correct, echoes in ascending echo
///     time.
/// average : array_like of float32, shape (nx, ny, nz)
///     Average of the first echo over the frames like this one, from
///     :func:`average_frame_groups`. Where it is NaN the first echo is not
///     shifted.
/// mask : array_like of bool, shape (nx, ny, nz)
///     Voxels to correct.
/// weights : array_like of float64, shape (nx, ny, nz, n_echoes)
///     Regression weight of each echo, for example its magnitude.
/// tes : array_like of float64, shape (n_echoes,)
///     Echo times, ascending.
/// wx_float32 : bool, default False
///     As in :func:`phase_slopes`.
/// wy_float32 : bool, default False
///     As in :func:`phase_slopes`.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz, n_echoes)
///     The corrected frame.
///
/// Raises
/// ------
/// ValueError
///     If the shapes do not match or `tes` is empty.
#[pyfunction]
#[pyo3(signature = (
    frame, average, mask, weights, tes,
    wx_float32=false, wy_float32=false
))]
#[allow(clippy::too_many_arguments)]
pub fn temporal_consistency<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyAny>,
    average: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    wx_float32: bool,
    wy_float32: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let frame = as_farray::<f32>(frame)?;
    let average = as_farray::<f32>(average)?;
    let mask = as_farray::<bool>(mask)?;
    let weights = as_farray::<f64>(weights)?;
    let tes = as_farray::<f64>(tes)?;
    require_ndim(frame.shape(), 4, "frame")?;
    let spatial = &frame.shape()[..3];
    if average.shape() != spatial || mask.shape() != spatial || weights.shape() != frame.shape() {
        return Err(PyValueError::new_err(
            "frame, average, mask and weights must have the same spatial shape, and weights \
             the same shape as frame",
        ));
    }
    if tes.len() != frame.shape()[3] {
        return Err(PyValueError::new_err(
            "tes must have one entry per echo of frame",
        ));
    }
    let shape = frame.shape().to_vec();
    let mut corrected = data(&frame)?.to_vec();
    let inputs = TemporalFrame {
        average: data(&average)?,
        mask: data(&mask)?,
        weights: data(&weights)?,
        tes: data(&tes)?,
        precision: Precision {
            wx_f32: wx_float32,
            wy_f32: wy_float32,
        },
    };
    py.detach(|| fieldmap::temporal_consistency(&mut corrected, &inputs))?;
    to_farray(py, corrected, &shape)
}

/// Wrap phase into [-pi, pi] with plain arithmetic.
///
/// Gives ``x - 2*pi*round(x / (2*pi))`` (rounding half to even) for every
/// value, computed in float64 and rounded once to float32. It matches
/// ``np.angle(np.exp(1j * x))`` up to the last bits, but gives the same result
/// on every platform: numpy hands complex ``exp`` and ``arctan2`` to the
/// platform's maths library. Phase already in [-pi, pi] comes back unchanged; a
/// non-finite value gives NaN.
///
/// Parameters
/// ----------
/// phase : array_like of float32
///     Phase in radians, any shape.
///
/// Returns
/// -------
/// numpy.ndarray of float32
///     Wrapped phase, same shape as `phase`, Fortran-ordered.
#[pyfunction]
pub fn wrap_phase<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let phase = as_farray::<f32>(phase)?;
    let shape = phase.shape().to_vec();
    let mut wrapped = data(&phase)?.to_vec();
    py.detach(|| phase::wrap_phase(&mut wrapped));
    to_farray(py, wrapped, &shape)
}

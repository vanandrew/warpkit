//! Bindings for the MEDIC field-map fit and temporal-consistency kernels.

use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{as_farray, data, optional_farray, to_farray};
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
/// all 0 gets a slope of 0. The sums add the echoes in order; ``wx_float32``
/// and ``wy_float32`` round the products ``w * x`` and ``w * y`` to float32,
/// for results identical to ``weighted_regression`` on float32 operands.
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

/// Make one frame's unwrapped phase temporally consistent.
///
/// The first echo of frame `t` is correlated, over `brain_mask`, with the
/// first echo of every frame in `echo_1`. The frames whose correlation
/// exceeds `threshold` are averaged, and each voxel of `mask` in the first
/// echo of `frame` is shifted by the multiple of 2*pi that brings it closest
/// to that average. Each later echo is then shifted, voxel by voxel, to the
/// multiple of 2*pi closest to the weighted fit through the origin of the
/// echoes before it (see :func:`phase_slopes`, whose precision flags
/// `wx_float32` and `wy_float32` are). Shifts round half to even.
///
/// Parameters
/// ----------
/// frame : array_like of float32, shape (nx, ny, nz, n_echoes)
///     Unwrapped phase of the frame to correct, echoes in ascending echo
///     time.
/// echo_1 : array_like of float32, shape (nx, ny, nz, n_frames)
///     Unwrapped first-echo phase of every frame. Pass a Fortran-ordered
///     array to avoid a copy on every call.
/// t : int
///     Index of `frame` in `echo_1`.
/// brain_mask : array_like of bool, shape (nx, ny, nz)
///     Voxels the correlation between frames is measured over.
/// mask : array_like of bool, shape (nx, ny, nz)
///     Voxels to correct.
/// weights : array_like of float64, shape (nx, ny, nz, n_echoes)
///     Regression weight of each echo, for example its magnitude.
/// tes : array_like of float64, shape (n_echoes,)
///     Echo times, ascending.
/// threshold : float, default 0.98
///     Minimum correlation, compared in float32, for a frame to join the
///     average.
/// wx_float32 : bool, default False
///     As in :func:`phase_slopes`.
/// wy_float32 : bool, default False
///     As in :func:`phase_slopes`.
/// frame_sum : array_like of float32, shape (nx, ny, nz), optional
///     The sum of every frame of `echo_1`, from :func:`sum_frames`. When
///     every frame joins the group, the average is taken from it instead of
///     adding the frames up again, with the same result. Compute it once
///     when correcting many frames.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz, n_echoes)
///     The corrected frame.
///
/// Raises
/// ------
/// ValueError
///     If the shapes do not match, `tes` is empty or `t` is out of range.
#[pyfunction]
#[pyo3(signature = (
    frame, echo_1, t, brain_mask, mask, weights, tes,
    threshold=0.98, wx_float32=false, wy_float32=false, frame_sum=None
))]
#[allow(clippy::too_many_arguments)]
pub fn temporal_consistency<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyAny>,
    echo_1: &Bound<'py, PyAny>,
    t: usize,
    brain_mask: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    threshold: f64,
    wx_float32: bool,
    wy_float32: bool,
    frame_sum: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let frame = as_farray::<f32>(frame)?;
    let frame_sum = optional_farray::<f32>(frame_sum)?;
    let echo_1 = as_farray::<f32>(echo_1)?;
    let brain_mask = as_farray::<bool>(brain_mask)?;
    let mask = as_farray::<bool>(mask)?;
    let weights = as_farray::<f64>(weights)?;
    let tes = as_farray::<f64>(tes)?;
    require_ndim(frame.shape(), 4, "frame")?;
    require_ndim(echo_1.shape(), 4, "echo_1")?;
    let spatial = &frame.shape()[..3];
    if echo_1.shape()[..3] != *spatial
        || brain_mask.shape() != spatial
        || mask.shape() != spatial
        || weights.shape() != frame.shape()
        || frame_sum.as_ref().is_some_and(|s| s.shape() != spatial)
    {
        return Err(PyValueError::new_err(
            "frame, echo_1, brain_mask, mask, weights and frame_sum must have the same spatial \
             shape, and weights the same shape as frame",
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
        echo_1: data(&echo_1)?,
        t,
        brain_mask: data(&brain_mask)?,
        mask: data(&mask)?,
        weights: data(&weights)?,
        tes: data(&tes)?,
        threshold: threshold as f32,
        precision: Precision {
            wx_f32: wx_float32,
            wy_f32: wy_float32,
        },
        frame_sum: frame_sum.as_ref().map(data).transpose()?,
    };
    py.detach(|| fieldmap::temporal_consistency(&mut corrected, &inputs))?;
    to_farray(py, corrected, &shape)
}

/// Sum the frames of a 4D array in float32, in frame order.
///
/// Adds the frames one at a time starting from frame 0, which is the sum
/// :func:`temporal_consistency` forms when every frame joins the group, so
/// passing the result as its `frame_sum` leaves its output unchanged.
///
/// Parameters
/// ----------
/// echo_1 : array_like of float32, shape (nx, ny, nz, n_frames)
///     Frames to add. Pass a Fortran-ordered array to avoid a copy.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz)
///     The sum over frames.
///
/// Raises
/// ------
/// ValueError
///     If `echo_1` is not 4D or has no frames.
#[pyfunction]
pub fn sum_frames<'py>(
    py: Python<'py>,
    echo_1: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let echo_1 = as_farray::<f32>(echo_1)?;
    require_ndim(echo_1.shape(), 4, "echo_1")?;
    if echo_1.shape()[3] == 0 {
        return Err(PyValueError::new_err("echo_1 must have at least one frame"));
    }
    let shape = echo_1.shape()[..3].to_vec();
    let n_voxels = shape.iter().product();
    let values = data(&echo_1)?;
    let total = py.detach(|| fieldmap::sum_frames(values, n_voxels));
    to_farray(py, total, &shape)
}

/// Wrap phase into [-pi, pi] with plain arithmetic.
///
/// Gives ``x - 2*pi*round(x / (2*pi))`` (rounding half to even) for every
/// value, computed in float64 and rounded once to float32. It replaces
/// ``np.angle(np.exp(1j * x))``, which it matches up to the last bits, and
/// unlike it gives the same result on every platform: numpy hands complex
/// ``exp`` and ``arctan2`` to the platform's maths library. Phase already in
/// [-pi, pi] comes back unchanged; a non-finite value gives NaN.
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

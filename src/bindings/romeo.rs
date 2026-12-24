//! Bindings for ROMEO phase unwrapping.
//!
//! The function names have a `romeo_` prefix so call sites in
//! warpkit/unwrap.py read naturally.

use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{as_farray, data, optional_farray, to_farray};
use crate::romeo::{self, Dims};

fn dims_of(shape: &[usize]) -> Dims {
    Dims {
        nx: shape[0],
        ny: shape[1],
        nz: shape[2],
    }
}

fn value_error(msg: &str) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

/// Compute ROMEO edge weights for a 3D phase image.
///
/// Each weight scores how reliable it is to unwrap across the edge between a
/// voxel and its next neighbor along one axis. These are the weights that drive
/// the region-growing order in :func:`romeo_unwrap3d`; this function is mainly
/// useful for inspecting or debugging unwrapping.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz)
///     Wrapped phase in radians.
/// mag : array_like of float32, shape (nx, ny, nz), optional
///     Magnitude image. Enables the magnitude-coherence term.
/// phase2 : array_like of float32, shape (nx, ny, nz), optional
///     Wrapped phase of a second echo. Enables the phase-gradient-coherence
///     term. Requires `tes`.
/// tes : array_like of float32, shape (2,), optional
///     Echo times of `phase` and `phase2`, in any consistent unit (only their
///     ratio is used). Required when `phase2` is given.
/// mask : array_like of bool, shape (nx, ny, nz), optional
///     Voxels to include. Edges touching a voxel outside the mask get weight 0.
///
/// Returns
/// -------
/// numpy.ndarray of uint8, shape (3, nx, ny, nz)
///     ``weights[d, i, j, k]`` is the weight of the edge from voxel
///     ``(i, j, k)`` to its next neighbor along axis ``d``. Valid edges are
///     binned to 1-255, where **lower is more reliable**; 0 marks an edge that
///     is invalid, masked out, or falls off the end of the volume.
///
/// Raises
/// ------
/// ValueError
///     If `phase` is not 3D, if an optional array's shape does not match
///     `phase`, or if `phase2` is given without two echo times.
///
/// See Also
/// --------
/// romeo_unwrap3d, romeo_voxelquality
///
/// References
/// ----------
/// .. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
///    spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
///    doi:10.1002/mrm.28563
#[pyfunction]
#[pyo3(signature = (phase, mag=None, phase2=None, tes=None, mask=None))]
pub fn calculate_weights<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    mag: Option<&Bound<'py, PyAny>>,
    phase2: Option<&Bound<'py, PyAny>>,
    tes: Option<&Bound<'py, PyAny>>,
    mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let phase = as_farray::<f32>(phase)?;
    if phase.ndim() != 3 {
        return Err(value_error("calculate_weights: phase must be 3D"));
    }
    let shape = phase.shape().to_vec();
    let mag = optional_farray::<f32>(mag)?;
    if mag.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("calculate_weights: mag shape mismatch"));
    }
    let phase2 = optional_farray::<f32>(phase2)?;
    if phase2
        .as_ref()
        .is_some_and(|p| p.shape() != shape.as_slice())
    {
        return Err(value_error("calculate_weights: phase2 shape mismatch"));
    }
    let tes = optional_farray::<f32>(tes)?;
    if phase2.is_some() && tes.as_ref().is_none_or(|t| t.len() < 2) {
        return Err(value_error(
            "calculate_weights: TEs (length 2) required when phase2 is provided",
        ));
    }
    let mask = optional_farray::<bool>(mask)?;
    if mask.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("calculate_weights: mask shape mismatch"));
    }

    let phase_data = data(&phase)?;
    let mag_data = mag.as_ref().map(data).transpose()?;
    let mask_data = mask.as_ref().map(data).transpose()?;
    let phase2_input = match (&phase2, &tes) {
        (Some(p2), Some(t)) => {
            let t = data(t)?;
            Some((data(p2)?, [t[0], t[1]]))
        }
        _ => None,
    };
    let dims = dims_of(&shape);
    let weights = py.detach(|| {
        romeo::calculate_weights_romeo(
            phase_data,
            dims,
            romeo::WeightInputs {
                mag: mag_data,
                phase2: phase2_input,
                mask: mask_data,
            },
        )
    });
    to_farray(py, weights, &[3, shape[0], shape[1], shape[2]])
}

/// Compute a per-voxel ROMEO quality map from multi-echo phase.
///
/// The quality of a voxel is the mean of the ROMEO weights of its six edges
/// (see :func:`calculate_weights`), computed from the first echo with the second
/// echo used for the phase-gradient-coherence term. High values mark voxels
/// whose phase is smooth and consistent across echoes; low values typically mark
/// noise, signal dropout, or areas outside the head. It is often thresholded to
/// build a brain mask for unwrapping.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz, ne)
///     Wrapped phase in radians for ``ne >= 2`` echoes.
/// tes : array_like of float32, shape (ne,)
///     Echo times, in any consistent unit (only ratios are used).
/// mag : array_like of float32, shape (nx, ny, nz, ne)
///     Magnitude images. Pass an empty array to compute the map from phase only.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz)
///     Quality map with values in [0, 1]; higher is better.
///
/// Raises
/// ------
/// ValueError
///     If `phase` is not 4D or has fewer than 2 echoes, if `tes` does not have
///     one entry per echo, or if a non-empty `mag` does not match `phase`.
///
/// See Also
/// --------
/// calculate_weights, romeo_unwrap4d
#[pyfunction]
#[pyo3(signature = (phase, tes, mag))]
pub fn romeo_voxelquality<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    mag: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let phase = as_farray::<f32>(phase)?;
    if phase.ndim() != 4 {
        return Err(value_error("romeo_voxelquality: phase must be 4D"));
    }
    let shape = phase.shape().to_vec();
    let ne = shape[3];
    let tes = as_farray::<f32>(tes)?;
    if tes.ndim() != 1 || tes.shape()[0] != ne {
        return Err(value_error(
            "romeo_voxelquality: TEs must be 1D with length equal to number of echoes",
        ));
    }
    let mag = optional_farray::<f32>(mag)?;
    if mag.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error(
            "romeo_voxelquality: mag shape must match phase",
        ));
    }

    let phase_data = data(&phase)?;
    let tes_data = data(&tes)?;
    let mag_data = mag.as_ref().map(data).transpose()?;
    let dims = dims_of(&shape);
    let qmap = py.detach(|| romeo::voxel_quality(phase_data, dims, ne, tes_data, mag_data))?;
    to_farray(py, qmap, &shape[..3])
}

/// Unwrap a single 3D phase image with ROMEO.
///
/// ROMEO grows the unwrapped region outward from a seed voxel, always crossing
/// the most reliable remaining edge first (see :func:`calculate_weights`).
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz)
///     Wrapped phase in radians.
/// weights : str
///     Edge-weight preset. Only ``"romeo"`` is supported.
/// mag : array_like of float32, shape (nx, ny, nz)
///     Magnitude image, used to weight edges. Pass ``None`` or an empty array
///     to unwrap from phase alone.
/// mask : array_like of bool, shape (nx, ny, nz)
///     Voxels to unwrap. Voxels outside the mask are not unwrapped. Pass an empty
///     array to unwrap every voxel.
/// correct_global : bool, default True
///     Remove the global 2π offset after unwrapping, by subtracting the median
///     multiple of 2π over the voxels that were unwrapped, so the result is
///     centered near 0. Voxels that no edge leads to, such as those in a
///     background with a magnitude of 0, do not count.
///     Pieces of the volume that no path of voxels connects, as in a mask with
///     gaps, are shifted each on its own.
/// maxseeds : int, default 1
///     Maximum number of seed voxels (capped at 255). Extra seeds are placed
///     when the region growth reaches low-quality edges, which helps with
///     regions that are poorly connected to the rest of the volume. The regions
///     grown from different seeds can end up whole turns apart.
/// merge_regions : bool, default False
///     Not supported; must be False.
/// correct_regions : bool, default False
///     Not supported; must be False.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz)
///     Unwrapped phase in radians.
///
/// Raises
/// ------
/// ValueError
///     If `weights` is not ``"romeo"``, if `merge_regions` or `correct_regions`
///     is True, if `phase` is not 3D, or if a non-empty `mag` or `mask` does not
///     match `phase`.
/// RuntimeError
///     If there is nothing to unwrap: no two neighbouring voxels in the mask have
///     signal.
///
/// See Also
/// --------
/// romeo_unwrap4d : Multi-echo unwrapping.
///
/// Notes
/// -----
/// The GIL is released while unwrapping, so several volumes can be unwrapped
/// concurrently from a thread pool.
///
/// References
/// ----------
/// .. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
///    spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
///    doi:10.1002/mrm.28563
#[pyfunction]
#[pyo3(signature = (
    phase, weights, mag, mask, correct_global=true, maxseeds=1, merge_regions=false, correct_regions=false
))]
#[allow(clippy::too_many_arguments)]
pub fn romeo_unwrap3d<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    weights: &str,
    mag: Option<&Bound<'py, PyAny>>,
    mask: Option<&Bound<'py, PyAny>>,
    correct_global: bool,
    maxseeds: i64,
    merge_regions: bool,
    correct_regions: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    if weights != "romeo" {
        return Err(value_error(
            "romeo_unwrap3D: only the \"romeo\" weight preset is supported.",
        ));
    }
    if merge_regions || correct_regions {
        return Err(value_error(
            "romeo_unwrap3D: merge_regions / correct_regions are not implemented.",
        ));
    }
    let phase = as_farray::<f32>(phase)?;
    if phase.ndim() != 3 {
        return Err(value_error("romeo_unwrap3D: phase must be 3D"));
    }
    let shape = phase.shape().to_vec();
    let mag = optional_farray::<f32>(mag)?;
    if mag.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("romeo_unwrap3D: mag shape mismatch"));
    }
    let mask = optional_farray::<bool>(mask)?;
    if mask.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("romeo_unwrap3D: mask shape mismatch"));
    }

    let mut out = data(&phase)?.to_vec();
    let mag_data = mag.as_ref().map(data).transpose()?;
    let mask_data = mask.as_ref().map(data).transpose()?;
    let dims = dims_of(&shape);
    py.detach(|| {
        romeo::unwrap_3d(
            &mut out,
            dims,
            romeo::Unwrap3dOptions {
                mag: mag_data,
                mask: mask_data,
                correct_global,
                maxseeds,
                phase2: None,
            },
        )
    })?;
    to_farray(py, out, &shape)
}

/// Unwrap multi-echo phase with ROMEO.
///
/// The first echo is unwrapped spatially, using the second echo to improve the
/// edge weights. Each later echo is then unwrapped voxel by voxel against the
/// previous echo's unwrapped phase, scaled by the ratio of their echo times.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz, ne)
///     Wrapped phase in radians for ``ne >= 2`` echoes.
/// tes : array_like of float32, shape (ne,)
///     Echo times, in any consistent unit (only ratios are used).
/// weights : str
///     Edge-weight preset. Only ``"romeo"`` is supported.
/// mag : array_like of float32, shape (nx, ny, nz, ne)
///     Magnitude images. Only the first echo's magnitude is used. Pass an empty
///     array to unwrap from phase alone.
/// mask : array_like of bool, shape (nx, ny, nz)
///     Voxels to unwrap spatially in the first echo. Pass an empty array to
///     unwrap every voxel. The echo-to-echo step is applied to every voxel.
/// correct_global : bool, default True
///     Remove the global 2π offset from the first echo after unwrapping (see
///     :func:`romeo_unwrap3d`).
/// maxseeds : int, default 1
///     Maximum number of seed voxels for the first echo (see
///     :func:`romeo_unwrap3d`).
/// merge_regions : bool, default False
///     Not supported; must be False.
/// correct_regions : bool, default False
///     Not supported; must be False.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz, ne)
///     Unwrapped phase in radians.
///
/// Raises
/// ------
/// ValueError
///     If `weights` is not ``"romeo"``, if `merge_regions` or `correct_regions`
///     is True, if `phase` is not 4D or has fewer than 2 echoes, if `tes` does
///     not have one entry per echo, or if a non-empty `mag` or `mask` has the
///     wrong shape.
/// RuntimeError
///     If there is nothing to unwrap: no two neighbouring voxels in the mask have
///     signal.
///
/// See Also
/// --------
/// romeo_unwrap3d : Single-volume unwrapping.
/// romeo_voxelquality : Quality map, often used to build `mask`.
///
/// Notes
/// -----
/// The GIL is released while unwrapping, so several volumes can be unwrapped
/// concurrently from a thread pool.
///
/// References
/// ----------
/// .. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
///    spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
///    doi:10.1002/mrm.28563
#[pyfunction]
#[pyo3(signature = (
    phase, tes, weights, mag, mask, correct_global=true, maxseeds=1, merge_regions=false, correct_regions=false
))]
#[allow(clippy::too_many_arguments)]
pub fn romeo_unwrap4d<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    weights: &str,
    mag: Option<&Bound<'py, PyAny>>,
    mask: Option<&Bound<'py, PyAny>>,
    correct_global: bool,
    maxseeds: i64,
    merge_regions: bool,
    correct_regions: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    if weights != "romeo" {
        return Err(value_error(
            "romeo_unwrap4D: only the \"romeo\" weight preset is supported.",
        ));
    }
    if merge_regions || correct_regions {
        return Err(value_error(
            "romeo_unwrap4D: merge_regions / correct_regions are not implemented.",
        ));
    }
    let phase = as_farray::<f32>(phase)?;
    if phase.ndim() != 4 {
        return Err(value_error("romeo_unwrap4D: phase must be 4D"));
    }
    let shape = phase.shape().to_vec();
    let ne = shape[3];
    let tes = as_farray::<f32>(tes)?;
    if tes.ndim() != 1 || tes.shape()[0] != ne {
        return Err(value_error(
            "romeo_unwrap4D: TEs must be 1D with length equal to number of echoes",
        ));
    }
    let mag = optional_farray::<f32>(mag)?;
    if mag.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("romeo_unwrap4D: mag shape must match phase"));
    }
    let mask = optional_farray::<bool>(mask)?;
    if mask.as_ref().is_some_and(|m| m.shape() != &shape[..3]) {
        return Err(value_error(
            "romeo_unwrap4D: mask must be 3D matching phase spatial dims",
        ));
    }

    let mut out = data(&phase)?.to_vec();
    let tes_data = data(&tes)?;
    let mag_data = mag.as_ref().map(data).transpose()?;
    let mask_data = mask.as_ref().map(data).transpose()?;
    let dims = dims_of(&shape);
    py.detach(|| {
        romeo::unwrap_4d(
            &mut out,
            dims,
            ne,
            tes_data,
            mag_data,
            mask_data,
            correct_global,
            maxseeds,
        )
    })?;
    to_farray(py, out, &shape)
}

/// Unwrap the later echoes of multi-echo phase voxel by voxel.
///
/// This is the second step of :func:`romeo_unwrap4d` on its own: each echo
/// ``e >= start_echo`` is unwrapped against echo ``e - 1``'s unwrapped phase,
/// scaled by ``tes[e] / tes[e - 1]``. Echoes before `start_echo` are taken as
/// already unwrapped and returned unchanged.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz, ne)
///     Phase in radians: unwrapped for echoes before `start_echo`, wrapped
///     from it on.
/// tes : array_like of float32, shape (ne,)
///     Echo times, in any consistent unit (only ratios are used).
/// start_echo : int, default 1
///     First echo to unwrap; at least 1. A value of ``ne`` or more returns
///     `phase` unchanged.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz, ne)
///     Unwrapped phase in radians.
///
/// Raises
/// ------
/// ValueError
///     If `phase` is not 4D, if `tes` does not have one entry per echo, or if
///     `start_echo` is less than 1.
///
/// See Also
/// --------
/// romeo_unwrap4d : Unwraps the first echo spatially, then runs this step.
#[pyfunction]
#[pyo3(signature = (phase, tes, start_echo=1))]
pub fn romeo_unwrap_echoes<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    tes: &Bound<'py, PyAny>,
    start_echo: i64,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let phase = as_farray::<f32>(phase)?;
    if phase.ndim() != 4 {
        return Err(value_error("romeo_unwrap_echoes: phase must be 4D"));
    }
    let shape = phase.shape().to_vec();
    let ne = shape[3];
    let tes = as_farray::<f32>(tes)?;
    if tes.ndim() != 1 || tes.shape()[0] != ne {
        return Err(value_error(
            "romeo_unwrap_echoes: TEs must be 1D with length equal to number of echoes",
        ));
    }
    if start_echo < 1 {
        return Err(value_error(
            "romeo_unwrap_echoes: start_echo must be at least 1",
        ));
    }
    let start = usize::try_from(start_echo).unwrap_or(usize::MAX).min(ne);
    let mut out = data(&phase)?.to_vec();
    let tes_data = data(&tes)?;
    let vol = shape[0] * shape[1] * shape[2];
    py.detach(|| romeo::unwrap_later_echoes(&mut out, vol, tes_data, start));
    to_farray(py, out, &shape)
}

/// Remove the global 2π offset from unwrapped phase.
///
/// The median multiple of 2π over the (masked) volume is subtracted from every
/// voxel, so the result is centered near 0. :func:`romeo_unwrap3d` does this with
/// `correct_global`, over the voxels that it unwrapped.
///
/// Parameters
/// ----------
/// phase : array_like of float32, shape (nx, ny, nz)
///     Unwrapped phase in radians.
/// mask : array_like of bool, shape (nx, ny, nz), optional
///     Voxels the median is taken over. Pass an empty array to use every voxel.
///
/// Returns
/// -------
/// numpy.ndarray of float32, shape (nx, ny, nz)
///     Phase in radians, shifted by a whole number of turns.
///
/// Raises
/// ------
/// ValueError
///     If `phase` is not 3D, or if a non-empty `mask` does not match `phase`.
///
/// See Also
/// --------
/// romeo_unwrap3d : Unwraps a volume, then shifts it like this.
#[pyfunction]
#[pyo3(signature = (phase, mask=None))]
pub fn romeo_correct_global<'py>(
    py: Python<'py>,
    phase: &Bound<'py, PyAny>,
    mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let phase = as_farray::<f32>(phase)?;
    if phase.ndim() != 3 {
        return Err(value_error("romeo_correct_global: phase must be 3D"));
    }
    let shape = phase.shape().to_vec();
    let mask = optional_farray::<bool>(mask)?;
    if mask.as_ref().is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("romeo_correct_global: mask shape mismatch"));
    }
    let mut out = data(&phase)?.to_vec();
    let mask_data = mask.as_ref().map(data).transpose()?;
    py.detach(|| romeo::correct_global(&mut out, mask_data));
    to_farray(py, out, &shape)
}

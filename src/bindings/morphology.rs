//! Bindings for the binary morphology kernels.

use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{as_farray, data, to_farray};
use crate::error::Error;
use crate::morphology::{self, Dims};

/// Convert a 3D mask argument and run `kernel` on it with the GIL released.
fn run<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    kernel: impl FnOnce(&[bool], Dims) -> Result<Vec<bool>, Error> + Send,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let array = as_farray::<bool>(mask)?;
    if array.ndim() != 3 {
        return Err(PyValueError::new_err("mask must be 3D"));
    }
    let shape = array.shape().to_vec();
    let dims = [shape[0], shape[1], shape[2]];
    let values = data(&array)?;
    let out = py.detach(|| kernel(values, dims))?;
    to_farray(py, out, &shape)
}

fn iteration_count(iterations: i64) -> PyResult<usize> {
    usize::try_from(iterations)
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| PyValueError::new_err("iterations must be at least 1"))
}

/// A connectivity for the kernels, which refuse 0.
fn neighbourhood(connectivity: i64) -> u32 {
    u32::try_from(connectivity).unwrap_or(0)
}

/// Erode a 3D binary mask.
///
/// Same result as ``scipy.ndimage.binary_erosion(mask,
/// generate_binary_structure(3, connectivity), iterations,
/// border_value=border_value)``.
///
/// Parameters
/// ----------
/// mask : array_like of bool, shape (nx, ny, nz)
///     Mask to erode.
/// connectivity : int, default 1
///     Neighbourhood, as in ``scipy.ndimage.generate_binary_structure(3,
///     connectivity)``: 1 (6 neighbours), 2 (18) or 3 (26).
/// iterations : int, default 1
///     Number of times the erosion is repeated; at least 1.
/// border_value : bool, default False
///     Value assumed for voxels outside the array.
///
/// Returns
/// -------
/// numpy.ndarray of bool, shape (nx, ny, nz)
///     Eroded mask.
///
/// Raises
/// ------
/// ValueError
///     If `mask` is not 3D, `connectivity` is not 1, 2 or 3, or `iterations`
///     is less than 1.
#[pyfunction]
#[pyo3(signature = (mask, connectivity=1, iterations=1, border_value=false))]
pub fn binary_erosion<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    connectivity: i64,
    iterations: i64,
    border_value: bool,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let iterations = iteration_count(iterations)?;
    run(py, mask, |m, dims| {
        morphology::binary_erosion(
            m,
            dims,
            neighbourhood(connectivity),
            iterations,
            border_value,
        )
    })
}

/// Dilate a 3D binary mask.
///
/// Same result as ``scipy.ndimage.binary_dilation(mask,
/// generate_binary_structure(3, connectivity), iterations)``.
///
/// Parameters
/// ----------
/// mask : array_like of bool, shape (nx, ny, nz)
///     Mask to dilate.
/// connectivity : int, default 1
///     Neighbourhood, as in ``scipy.ndimage.generate_binary_structure(3,
///     connectivity)``: 1 (6 neighbours), 2 (18) or 3 (26).
/// iterations : int, default 1
///     Number of times the dilation is repeated; at least 1.
///
/// Returns
/// -------
/// numpy.ndarray of bool, shape (nx, ny, nz)
///     Dilated mask. Voxels outside the array count as background.
///
/// Raises
/// ------
/// ValueError
///     If `mask` is not 3D, `connectivity` is not 1, 2 or 3, or `iterations`
///     is less than 1.
#[pyfunction]
#[pyo3(signature = (mask, connectivity=1, iterations=1))]
pub fn binary_dilation<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    connectivity: i64,
    iterations: i64,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let iterations = iteration_count(iterations)?;
    run(py, mask, |m, dims| {
        morphology::binary_dilation(m, dims, neighbourhood(connectivity), iterations)
    })
}

/// Fill the holes in a 3D binary mask.
///
/// Same result as ``scipy.ndimage.binary_fill_holes(mask,
/// generate_binary_structure(3, connectivity))``: a background voxel becomes
/// foreground when no path through background voxels (stepping between
/// neighbours) leads from it out of the array.
///
/// Parameters
/// ----------
/// mask : array_like of bool, shape (nx, ny, nz)
///     Mask to fill.
/// connectivity : int, default 1
///     Neighbourhood of a background voxel: 1 (6 neighbours), 2 (18) or
///     3 (26).
///
/// Returns
/// -------
/// numpy.ndarray of bool, shape (nx, ny, nz)
///     Mask with its holes filled.
///
/// Raises
/// ------
/// ValueError
///     If `mask` is not 3D or `connectivity` is not 1, 2 or 3.
#[pyfunction]
#[pyo3(signature = (mask, connectivity=1))]
pub fn binary_fill_holes<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    connectivity: i64,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    run(py, mask, |m, dims| {
        morphology::fill_holes(m, dims, neighbourhood(connectivity))
    })
}

/// Keep only the largest connected component of a 3D binary mask.
///
/// Components are those ``skimage.measure.label(mask,
/// connectivity=connectivity)`` finds. Among equally large components the
/// one with the lowest label wins, which is the one whose first voxel in C
/// order comes first.
///
/// Parameters
/// ----------
/// mask : array_like of bool, shape (nx, ny, nz)
///     Binary mask.
/// connectivity : int, default 3
///     Neighbourhood: 1 (6 neighbours), 2 (18) or 3 (26).
///
/// Returns
/// -------
/// numpy.ndarray of bool, shape (nx, ny, nz)
///     True only in the largest component; all False if `mask` is.
///
/// Raises
/// ------
/// ValueError
///     If `mask` is not 3D or `connectivity` is not 1, 2 or 3.
#[pyfunction]
#[pyo3(signature = (mask, connectivity=3))]
pub fn largest_connected_component<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    connectivity: i64,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    run(py, mask, |m, dims| {
        morphology::largest_component(m, dims, neighbourhood(connectivity))
    })
}

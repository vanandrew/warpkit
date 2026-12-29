//! PyO3 bindings: argument conversion and validation around the kernels.
//!
//! Array arguments are converted with `numpy.asarray(x, dtype=..., order="F")`
//! (copying only when the dtype or layout differs). Kernels run with the GIL
//! released.

pub mod fieldmap;
pub mod morphology;
pub mod romeo;
pub mod threads;
pub mod warps;

use numpy::ndarray::{Array, IxDyn, ShapeBuilder};
use numpy::{
    Element, IntoPyArray, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyModule};
use std::sync::Mutex;

use crate::error::Error;
use crate::geometry::{Grid, Mat3, Vec3};

impl From<Error> for PyErr {
    fn from(err: Error) -> PyErr {
        match err {
            Error::Value(msg) => PyValueError::new_err(msg),
            Error::Runtime(msg) => PyRuntimeError::new_err(msg),
        }
    }
}

fn numpy_module(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    NUMPY
        .get_or_try_init(py, || py.import("numpy").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// `numpy.asarray(obj, dtype=T, order="F")`, made aligned, borrowed
/// read-only.
///
/// `asarray` leaves an array that is already Fortran-contiguous alone even
/// when its data is misaligned (a view into a byte buffer at an odd offset),
/// and rust-numpy refuses misaligned data; `numpy.require` copies exactly
/// those arrays and passes every other one through.
pub fn as_farray<'py, T: Element>(obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArrayDyn<'py, T>> {
    let py = obj.py();
    let numpy = numpy_module(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy::dtype::<T>(py))?;
    kwargs.set_item("order", "F")?;
    let array = numpy.call_method("asarray", (obj,), Some(&kwargs))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("requirements", ["F", "A"])?;
    let mut array = numpy.call_method("require", (array,), Some(&kwargs))?;
    let bool_type = numpy::dtype::<bool>(py);
    if numpy::dtype::<T>(py).is_equiv_to(&bool_type) {
        // NumPy takes every byte but 0 for true, and a view can hold any, but a
        // Rust `bool` must be 0 or 1
        let bytes = array.call_method1("view", (numpy::dtype::<u8>(py),))?;
        let view = bytes.cast::<PyArrayDyn<u8>>()?.readonly();
        if data(&view)?.iter().any(|&byte| byte > 1) {
            array = numpy.call_method1("not_equal", (&bytes, 0))?;
        }
    }
    Ok(array.cast_into::<PyArrayDyn<T>>()?.readonly())
}

/// An optional array argument: `None` or an empty array means "not given".
pub fn optional_farray<'py, T: Element>(
    obj: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<PyReadonlyArrayDyn<'py, T>>> {
    match obj {
        None => Ok(None),
        Some(obj) if obj.is_none() => Ok(None),
        Some(obj) => {
            let array = as_farray::<T>(obj)?;
            Ok((array.len() > 0).then_some(array))
        }
    }
}

/// The contiguous data of a converted array.
pub fn data<'a, T: Element>(array: &'a PyReadonlyArrayDyn<'_, T>) -> PyResult<&'a [T]> {
    array
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("array is not contiguous: {e}")))
}

/// A new Fortran-ordered NumPy array of `shape` holding `values`.
pub fn to_farray<'py, T: Element>(
    py: Python<'py>,
    values: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let array = Array::from_shape_vec(IxDyn(shape).f(), values)
        .map_err(|e| PyRuntimeError::new_err(format!("output shape mismatch: {e}")))?;
    // into_pyarray hands the buffer over without a copy, keeping the layout.
    Ok(array.into_pyarray(py))
}

/// Read a length-3 vector argument.
pub fn vec3_from(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec3> {
    let array = as_farray::<f64>(obj)?;
    if array.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have 3 elements"
        )));
    }
    let p = data(&array)?;
    Ok([p[0], p[1], p[2]])
}

/// Read a 3x3 matrix argument (Fortran-ordered: element (i, j) at i + 3 j).
pub fn mat3_from(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Mat3> {
    let array = as_farray::<f64>(obj)?;
    if array.ndim() != 2 || array.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 3x3 matrix"
        )));
    }
    let p = data(&array)?;
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = p[i + 3 * j];
        }
    }
    Ok(m)
}

/// Build a grid from an array's leading three dimensions and its geometry
/// arguments.
pub fn grid_from(
    shape: &[usize],
    origin: &Bound<'_, PyAny>,
    direction: &Bound<'_, PyAny>,
    spacing: &Bound<'_, PyAny>,
) -> PyResult<Grid> {
    if shape.len() < 3 {
        return Err(PyValueError::new_err(
            "image must have at least 3 dimensions",
        ));
    }
    let origin = vec3_from(origin, "origin")?;
    let direction = mat3_from(direction, "direction")?;
    let spacing = vec3_from(spacing, "spacing")?;
    Ok(Grid::new(
        [shape[0] as isize, shape[1] as isize, shape[2] as isize],
        origin,
        direction,
        spacing,
    )?)
}

/// Prints the messages of a kernel that runs with the GIL released through
/// Python's `print`, so that they go to `sys.stdout`.
#[derive(Default)]
pub struct Printer {
    error: Mutex<Option<PyErr>>,
}

impl Printer {
    /// Print a line, unless printing has failed before.
    pub fn print(&self, line: &str) {
        let mut error = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if error.is_none() {
            *error = Python::attach(|py| {
                py.import("builtins")?.call_method1("print", (line,))?;
                Ok(())
            })
            .err();
        }
    }

    /// The error of the first line that could not be printed, if any.
    pub fn finish(self) -> PyResult<()> {
        match self.error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

/// Run every lazy one-time initialisation the bindings depend on: the NumPy
/// C-API capsule, the dtypes they use, rust-numpy's shared borrow-tracking
/// capsule, the cached `numpy` module and PyO3's array-container type.
///
/// Called from module init. Done lazily instead, the first calls could be
/// racing to initialise one of these when another thread calls `os.fork()`:
/// an initialiser can detach from the interpreter partway (e.g. while
/// importing), and on free-threaded builds a fork then gives a child whose
/// copy of the cell is marked "being initialised" by a thread it does not
/// have, so its first call waits forever. Module init runs before any other
/// thread can reach the bindings.
pub fn warm_up(py: Python<'_>) -> PyResult<()> {
    fn round_trip<T: Element + Default + Clone>(py: Python<'_>) -> PyResult<()> {
        let array = to_farray(py, vec![T::default(); 1], &[1])?;
        let borrowed = as_farray::<T>(array.as_any())?;
        data(&borrowed)?;
        Ok(())
    }
    round_trip::<f64>(py)?;
    round_trip::<f32>(py)?;
    round_trip::<u8>(py)?;
    round_trip::<i8>(py)?;
    round_trip::<bool>(py)?;
    round_trip::<i64>(py)?;
    // the thread pool's fork handlers are registered once, lazily otherwise
    crate::parallel::register_fork_handlers();
    Ok(())
}

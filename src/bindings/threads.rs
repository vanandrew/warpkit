//! Bindings for the number of threads the kernels use.

use pyo3::prelude::*;

use crate::parallel;

/// Limit the threads that kernels called from the current thread may use.
///
/// Use :func:`warpkit.concurrency.cpu_limit` instead, which also restores the
/// previous limit.
///
/// Parameters
/// ----------
/// limit : int
///     Most threads one call may use, the calling thread included. 0 removes
///     the limit.
///
/// Returns
/// -------
/// int
///     The limit this replaces; 0 if there was none.
#[pyfunction]
pub fn set_thread_limit(limit: usize) -> usize {
    parallel::set_thread_limit(limit)
}

/// Return the number of threads that kernels called from the current thread use.
///
/// Parameters
/// ----------
/// default : int or None, optional
///     Number to use if there is no limit. None stands for the number of CPUs
///     available to the process.
///
/// Returns
/// -------
/// int
///     Number of threads, at least 1. A limit above the number of CPUs is returned
///     as it is, though the kernels use no more threads than there are CPUs.
#[pyfunction]
#[pyo3(signature = (default=None))]
pub fn thread_count(default: Option<usize>) -> usize {
    parallel::thread_count(default)
}

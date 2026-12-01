//! Shared Python exception mapping. Domain crates return typed errors; bind
//! modules convert them here so invalid input raises loudly in Python.

use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::PyErr;

/// Invalid caller input (violated invariant) -> `ValueError`.
pub fn invalid_input(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

/// Filesystem / process failure -> `OSError`.
pub fn os_failure(message: impl Into<String>) -> PyErr {
    PyOSError::new_err(message.into())
}

/// Integrity or internal failure that must not be mistaken for success -> `RuntimeError`.
pub fn integrity_failure(message: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(message.into())
}

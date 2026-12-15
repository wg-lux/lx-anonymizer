//! Typed native failures and the Python exception classes they raise.
//!
//! Domain crates under `rust/crates/` return their own `thiserror` enums and
//! never see PyO3. Each `bind_*.rs` classifies its crate error once with
//! `impl From<CrateError> for NativeError`; after that, `?` converts:
//!
//! * a `#[pyfunction]` returning [`NativeResult<T>`] uses `?` on crate results
//!   directly (PyO3 raises the matching exception class);
//! * a `#[pyfunction]` returning `PyResult<T>` (because it also performs
//!   fallible Python operations) uses `crate_call().into_pyresult()?`.
//!
//! Every class subclasses the built-in it replaces, so existing
//! `except ValueError` / `except RuntimeError` clauses keep working. Invalid
//! caller input is a `ValueError`; integrity, process, timeline and invariant
//! failures are `RuntimeError`s.

use std::fmt;

#[cfg(not(feature = "stub-gen"))]
use pyo3::create_exception as define_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::create_exception as define_exception;

define_exception!(
    lx_anonymizer._lx_anonymizer_native,
    NativeValidationError,
    PyValueError,
    "A caller-supplied argument violates a native input invariant."
);
define_exception!(
    lx_anonymizer._lx_anonymizer_native,
    NativeInvariantError,
    PyRuntimeError,
    "An internal native invariant was broken; this is a defect, never a caller error."
);
define_exception!(
    lx_anonymizer._lx_anonymizer_native,
    NativeIntegrityError,
    PyRuntimeError,
    "Media, DICOM or an intermediate artifact is malformed, truncated or inconsistent."
);
define_exception!(
    lx_anonymizer._lx_anonymizer_native,
    NativeProcessError,
    PyRuntimeError,
    "An owned FFmpeg/FFprobe process, pipe or temporary path failed or could not be cleaned up."
);
define_exception!(
    lx_anonymizer._lx_anonymizer_native,
    NativeTimelineError,
    PyRuntimeError,
    "Frame indices, timestamps or durations violate a timeline invariant."
);

/// Exhaustive failure taxonomy shared by every binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Invalid caller input -> `NativeValidationError(ValueError)`.
    Validation,
    /// Defect inside the extension -> `NativeInvariantError(RuntimeError)`.
    Invariant,
    /// Corrupt or inconsistent data -> `NativeIntegrityError(RuntimeError)`.
    Integrity,
    /// Owned process/pipe/temp-path failure -> `NativeProcessError(RuntimeError)`.
    Process,
    /// Frame/timestamp invariant -> `NativeTimelineError(RuntimeError)`.
    Timeline,
}

impl ErrorKind {
    fn into_py_err(self, message: String) -> PyErr {
        match self {
            Self::Validation => NativeValidationError::new_err(message),
            Self::Invariant => NativeInvariantError::new_err(message),
            Self::Integrity => NativeIntegrityError::new_err(message),
            Self::Process => NativeProcessError::new_err(message),
            Self::Timeline => NativeTimelineError::new_err(message),
        }
    }
}

/// A classified failure that stays GIL-free until a binding returns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeError {
    pub kind: ErrorKind,
    pub message: String,
}

#[allow(dead_code)] // constructors are shared API for every bind_* module
impl NativeError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn validation(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Validation, message)
    }

    pub fn invariant(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Invariant, message)
    }

    pub fn integrity(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Integrity, message)
    }

    pub fn process(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Process, message)
    }

    pub fn timeline(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Timeline, message)
    }
}

impl fmt::Display for NativeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for NativeError {}

impl From<NativeError> for PyErr {
    fn from(error: NativeError) -> Self {
        error.kind.into_py_err(error.message)
    }
}

/// Return type for bindings whose only failures are classified native errors.
pub type NativeResult<T> = Result<T, NativeError>;

/// Convert a crate result into a `PyResult` inside bindings that also do
/// fallible Python work: `lx_geometry::f(x).into_pyresult()?`.
#[allow(dead_code)] // shared API for every bind_* module
pub trait IntoPyResult<T> {
    fn into_pyresult(self) -> PyResult<T>;
}

impl<T, E> IntoPyResult<T> for Result<T, E>
where
    NativeError: From<E>,
{
    fn into_pyresult(self) -> PyResult<T> {
        self.map_err(|error| PyErr::from(NativeError::from(error)))
    }
}

/// Register the exception classes on the extension module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add(
        "NativeValidationError",
        py.get_type_bound::<NativeValidationError>(),
    )?;
    module.add(
        "NativeInvariantError",
        py.get_type_bound::<NativeInvariantError>(),
    )?;
    module.add(
        "NativeIntegrityError",
        py.get_type_bound::<NativeIntegrityError>(),
    )?;
    module.add(
        "NativeProcessError",
        py.get_type_bound::<NativeProcessError>(),
    )?;
    module.add(
        "NativeTimelineError",
        py.get_type_bound::<NativeTimelineError>(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_raises_its_class_and_builtin_base() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let cases = [
                (ErrorKind::Validation, "NativeValidationError", "ValueError"),
                (ErrorKind::Invariant, "NativeInvariantError", "RuntimeError"),
                (ErrorKind::Integrity, "NativeIntegrityError", "RuntimeError"),
                (ErrorKind::Process, "NativeProcessError", "RuntimeError"),
                (ErrorKind::Timeline, "NativeTimelineError", "RuntimeError"),
            ];
            for (kind, class_name, base) in cases {
                let err = PyErr::from(NativeError::new(kind, "boom"));
                let ty = err.get_type_bound(py);
                assert_eq!(ty.name().unwrap(), class_name);
                let base_type = py.import_bound("builtins").unwrap().getattr(base).unwrap();
                assert!(ty.is_subclass(&base_type).unwrap());
                assert_eq!(err.value_bound(py).to_string(), "boom");
            }
        });
    }
}

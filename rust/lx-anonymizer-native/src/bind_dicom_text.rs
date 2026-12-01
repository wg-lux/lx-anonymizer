//! Python bindings for the dicom_text domain. Pure logic lives in the matching crate under rust/crates.

use pyo3::prelude::*;

pub const CAPABILITIES: &[&str] = &[];

pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}

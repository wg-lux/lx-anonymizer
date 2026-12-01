//! Python bindings for the dicom_text domain. Pure logic lives in the matching crate
//! under rust/crates; see rust/README.md for the binding conventions.

use pyo3::prelude::*;

use crate::capabilities::NativeCapability;

pub const CAPABILITIES: &[NativeCapability] = &[];

pub fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}

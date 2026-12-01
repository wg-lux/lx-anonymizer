#![allow(unsafe_op_in_unsafe_fn)]
//! `_lx_anonymizer_native` PyO3 module. Each domain owns one `bind_*` module that
//! adapts a pure-Rust crate under `rust/crates/` and declares its capabilities.

use pyo3::prelude::*;

mod bind_dicom_text;
#[allow(dead_code)]
pub(crate) mod errors;
mod bind_geometry;
mod bind_imaging;
mod bind_video;

const NATIVE_ABI_VERSION: u32 = 2;

#[pyfunction]
fn native_abi_version() -> u32 {
    NATIVE_ABI_VERSION
}

#[pyfunction]
fn native_capabilities() -> Vec<&'static str> {
    [
        bind_geometry::CAPABILITIES,
        bind_imaging::CAPABILITIES,
        bind_video::CAPABILITIES,
        bind_dicom_text::CAPABILITIES,
    ]
    .concat()
}

#[pymodule]
fn _lx_anonymizer_native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(native_abi_version, m)?)?;
    m.add_function(wrap_pyfunction!(native_capabilities, m)?)?;
    bind_geometry::register(m)?;
    bind_imaging::register(m)?;
    bind_video::register(m)?;
    bind_dicom_text::register(m)?;
    Ok(())
}

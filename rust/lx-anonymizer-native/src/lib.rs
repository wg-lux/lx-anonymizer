//! `_lx_anonymizer_native` PyO3 module. Each domain owns one `bind_*` module
//! that adapts a pure-Rust crate under `rust/crates/` and declares its
//! capabilities. This file only registers; see `rust/README.md` for how to add
//! a binding so it reaches the generated `.pyi`.
//!
//! Panicking constructs (`unwrap`, `expect`, `panic!`, indexing, ...) are
//! denied by `[workspace.lints.clippy]` in the root `Cargo.toml`: a panic
//! reaches Python as `PanicException`, a `BaseException` that the
//! `except Exception` boundaries miss. Report failures through
//! [`errors::NativeError`] instead.

use pyo3::prelude::*;

// Crate infrastructure.
mod capabilities;
pub(crate) mod errors;
mod payload;
mod stubs;

// Domains.
mod bind_dicom_text;
mod bind_frame_state;
mod bind_geometry;
mod bind_imaging;
mod bind_report;
mod bind_sensitive_meta;
mod bind_video;

#[cfg(feature = "stub-gen")]
pub use stubs::stub_info;

#[pymodule]
fn _lx_anonymizer_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    errors::register(module)?;
    capabilities::register(module)?;
    bind_geometry::register(module)?;
    bind_frame_state::register(module)?;
    bind_imaging::register(module)?;
    bind_video::register(module)?;
    bind_dicom_text::register(module)?;
    bind_report::register(module)?;
    bind_sensitive_meta::register(module)?;
    Ok(())
}

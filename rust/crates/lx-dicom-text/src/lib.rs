//! Pure-Rust PHI text engine and DICOM rewriting for lx-anonymizer.
//!
//! No PyO3 here; bindings live in `rust/lx-anonymizer-native/src/bind_dicom_text.rs`.
//! Python `re` semantics are reproduced exactly through generated tables
//! (`tools/gen_python_parity.py`); lookbehind and backreference patterns are
//! explicit scanners.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod dates;
pub mod dicom;
pub mod error;
pub mod frame_metadata;
#[rustfmt::skip]
mod generated;
pub mod patterns;
mod pyre;
pub mod pyunicode;
pub mod report;
pub mod text_anon;

pub use error::{DicomError, TextError};

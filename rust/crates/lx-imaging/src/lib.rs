//! Pure-Rust imaging domain for lx-anonymizer. No PyO3 here; bindings live in
//! `rust/lx-anonymizer-native/src/bind_imaging.rs`.
//!
//! Kernels read borrowed `ndarray` views (strided views included, so numpy
//! slices need no copy) and return typed results or [`ImagingError`].
//! Decisions that came from OpenCV (`BGR2HSV`, 5x5 opening, 8-connected
//! components, filled external contours, `dnn.NMSBoxes`) are bit-exact and
//! checked against recorded cv2 output in `tests/cv2_parity.rs`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod east;
pub mod error;
pub mod fill;
pub mod frame;
pub mod image;
pub mod ocr_roi;
pub mod phi_rows;
pub mod pyfloat;
pub mod region_merge;
pub mod roi;
pub mod screening;
pub mod sticker;

pub use error::{ImagingError, ImagingResult};

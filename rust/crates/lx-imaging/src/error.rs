//! Typed failures of the imaging kernels.
//!
//! Every variant is an input or invariant violation that the binding maps to a
//! `ValueError` subclass (`NativeValidationError`), except [`ImagingError::Overflow`],
//! which mirrors Python's `OverflowError` for non-finite or out-of-range numbers.

use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum ImagingError {
    /// A frame or array does not have the required dimensions or channels.
    #[error("invalid shape: {0}")]
    Shape(String),
    /// A region of interest is empty, negative or outside the frame.
    #[error("invalid ROI: {0}")]
    Roi(String),
    /// A box is malformed or lies wholly outside the image.
    #[error("invalid box: {0}")]
    Box(String),
    /// A scalar argument violates its documented range.
    #[error("invalid argument: {0}")]
    Argument(String),
    /// A value cannot be represented (Python `OverflowError` parity).
    #[error("overflow: {0}")]
    Overflow(String),
}

pub type ImagingResult<T> = Result<T, ImagingError>;

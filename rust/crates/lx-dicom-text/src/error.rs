//! Typed errors of the text and DICOM domain.

use thiserror::Error;

/// Errors of the PHI text engine.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TextError {
    /// A generated pattern failed to compile (extension defect).
    #[error("generated pattern {name} does not compile: {message}")]
    Pattern { name: &'static str, message: String },
    /// A pattern that can match the empty string was iterated (extension defect).
    #[error("pattern {name} can match the empty string and must not be iterated")]
    EmptyMatchIteration { name: &'static str },
    /// A shifted date leaves the supported range (Python raised `OverflowError`).
    #[error("shifted date is outside the supported range")]
    DateOutOfRange,
    /// Invalid caller input.
    #[error("{0}")]
    InvalidInput(String),
}

/// Errors of DICOM pseudonymisation and rewriting.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DicomError {
    /// The HMAC secret is shorter than 32 bytes.
    #[error("pseudonym secret must contain at least 32 bytes")]
    SecretTooShort,
    /// An identifier to pseudonymise is empty after stripping.
    #[error("{label} must not be empty")]
    EmptyIdentifier { label: &'static str },
    /// Two originals map to the same pseudonym.
    #[error("{label} pseudonym collision")]
    PseudonymCollision {
        label: &'static str,
        original: String,
        conflicting: String,
    },
    /// A mapping contains an empty original or pseudonym.
    #[error("{label} mappings must not contain empty values")]
    EmptyMappingValue { label: &'static str },
    /// A mapping is not one-to-one.
    #[error("{label} mappings must be one-to-one")]
    NotOneToOne { label: &'static str },
    /// A mapping CSV is malformed.
    #[error("mapping CSV {0}")]
    MappingCsv(String),
    /// Invalid pixel buffer or pixel metadata.
    #[error("{0}")]
    InvalidPixels(String),
    /// A pixel buffer has no finite values.
    #[error("DICOM pixels contain no finite values")]
    NoFinitePixels,
    /// A shifted DICOM date leaves years 1..=9999 (Python raised `OverflowError`).
    #[error("shifted DICOM date is outside years 1..=9999")]
    DateOutOfRange,
    /// HMAC key setup failed (extension defect).
    #[error("HMAC initialisation failed")]
    Hmac,
}

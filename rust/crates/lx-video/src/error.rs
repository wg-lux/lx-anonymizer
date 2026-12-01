//! Typed errors for the video domain.
//!
//! Each error carries an [`ErrorKind`] that the PyO3 binding maps onto the
//! Python exception hierarchy owned by `errors.rs` in the native crate:
//! validation and timeline failures subclass `ValueError`, process failures
//! subclass `RuntimeError`. Process diagnostics (FFmpeg standard error) are
//! carried as fields and never rendered into `Display`, because they may echo
//! file paths that the logging policy must decide about.

use std::path::PathBuf;

use crate::attempt::CleanupError;
use crate::process::ProcessError;

/// The Python exception family an error belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Untrusted or caller input violates an invariant (`ValueError`).
    Validation,
    /// A produced artifact failed an integrity boundary.
    Integrity,
    /// Frame or timestamp invariants were violated.
    Timeline,
    /// FFmpeg or FFprobe process ownership failed (`RuntimeError`).
    Process,
    /// An internal defect; never caused by input.
    Invariant,
}

/// The single error type returned by every fallible public function of the crate.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    /// Invalid input.
    #[error("invalid {field}: {reason}")]
    Validation {
        /// The offending parameter or document field.
        field: &'static str,
        /// What was wrong with it.
        reason: String,
    },
    /// A different owner already reserved the candidate path.
    #[error("output path already exists (collision)")]
    OutputCollision,
    /// A produced artifact is missing, empty or has the wrong shape.
    #[error("integrity failure: {0}")]
    Integrity(String),
    /// Frame-count or timestamp invariants were violated.
    #[error("timeline failure: {0}")]
    Timeline(String),
    /// A child process could not be spawned, failed, timed out or was cancelled.
    #[error(transparent)]
    Process(#[from] ProcessError),
    /// A filesystem operation on an attempt-owned resource failed.
    #[error("filesystem operation {operation} failed for {path}: {source}")]
    Io {
        /// The operation that failed (for example `mkfifo`).
        operation: &'static str,
        /// The attempt-owned path involved.
        path: PathBuf,
        /// The operating-system error.
        #[source]
        source: std::io::Error,
    },
    /// An internal invariant was violated (for example a stale handle).
    #[error("internal invariant violated: {0}")]
    Invariant(String),
    /// The primary failure, with a cleanup failure attached instead of swallowed.
    #[error("{primary}; cleanup after the failure also failed: {cleanup}")]
    WithCleanup {
        /// The failure that triggered cleanup; it determines [`VideoError::kind`].
        primary: Box<VideoError>,
        /// What could not be cleaned up.
        cleanup: Box<CleanupError>,
    },
}

impl VideoError {
    /// Builds a validation error.
    pub fn validation(field: &'static str, reason: impl Into<String>) -> Self {
        Self::Validation {
            field,
            reason: reason.into(),
        }
    }

    /// The Python exception family of this error.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Validation { .. } | Self::OutputCollision => ErrorKind::Validation,
            Self::Integrity(_) => ErrorKind::Integrity,
            Self::Timeline(_) => ErrorKind::Timeline,
            Self::Process(_) | Self::Io { .. } => ErrorKind::Process,
            Self::Invariant(_) => ErrorKind::Invariant,
            Self::WithCleanup { primary, .. } => primary.kind(),
        }
    }

    /// Attaches a cleanup failure to this error. `None` returns the error unchanged.
    pub fn with_cleanup(self, cleanup: Option<CleanupError>) -> Self {
        match cleanup {
            None => self,
            Some(cleanup) => Self::WithCleanup {
                primary: Box::new(self),
                cleanup: Box::new(cleanup),
            },
        }
    }
}

/// Convenience alias used throughout the crate.
pub type VideoResult<T> = Result<T, VideoError>;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn with_cleanup_keeps_primary_kind() {
        let primary = VideoError::Integrity("empty".into());
        let error = primary.with_cleanup(Some(CleanupError::for_tests()));
        assert_eq!(error.kind(), ErrorKind::Integrity);
        assert!(error.to_string().contains("cleanup after the failure"));
    }

    #[test]
    fn with_cleanup_none_is_identity() {
        let error = VideoError::validation("x", "bad").with_cleanup(None);
        assert!(matches!(error, VideoError::Validation { field: "x", .. }));
        assert_eq!(error.kind(), ErrorKind::Validation);
    }
}

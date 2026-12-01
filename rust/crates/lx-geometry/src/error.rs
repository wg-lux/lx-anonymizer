//! Typed failures of the geometry domain.

/// Every way a geometry operation can fail. All variants except
/// [`GeometryError::Invariant`] describe invalid caller input.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GeometryError {
    /// A box whose corners are not ordered (`x1 <= x2`, `y1 <= y2`).
    #[error("invalid box ({x1}, {y1}, {x2}, {y2}): expected x1 <= x2 and y1 <= y2")]
    InvalidBox { x1: i32, y1: i32, x2: i32, y2: i32 },

    /// A scalar argument outside its documented domain.
    #[error("{name} {reason}")]
    InvalidArgument { name: &'static str, reason: String },

    /// A pixel buffer with the wrong layout (ndim, channels, size).
    #[error("invalid image: {0}")]
    InvalidImage(String),

    /// A sampling region that is empty after clamping to the image.
    #[error("box ({x1}, {y1}, {x2}, {y2}) selects no pixels of a {width}x{height} image")]
    EmptyRegion {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        width: usize,
        height: usize,
    },

    /// Coordinate arithmetic left the 32-bit pixel range.
    #[error("coordinate arithmetic overflowed: {0}")]
    Overflow(&'static str),

    /// An internal invariant was broken; this is a defect, not a caller error.
    #[error("internal geometry invariant broken: {0}")]
    Invariant(String),
}

impl GeometryError {
    pub(crate) fn argument(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidArgument {
            name,
            reason: reason.into(),
        }
    }

    /// True when the error is a defect rather than invalid caller input.
    pub fn is_invariant(&self) -> bool {
        matches!(self, Self::Invariant(_))
    }
}

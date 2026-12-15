//! Borrowed frame views and ROI cropping.
//!
//! Kernels read `ndarray` views, so the binding can pass rust-numpy views of
//! strided numpy arrays without copying. Shapes are validated here once.

use ndarray::{ArrayView2, ArrayView3, Axis, Slice};

use crate::error::{ImagingError, ImagingResult};
use crate::roi::{NormalizedRoi, clip_to_frame};

/// An 8-bit grayscale `(H, W)` or BGR `(H, W, 3)` frame.
#[derive(Debug, Clone, Copy)]
pub enum FrameView<'a> {
    Gray(ArrayView2<'a, u8>),
    Bgr(ArrayView3<'a, u8>),
}

impl<'a> FrameView<'a> {
    /// Validate a channel-last colour view: exactly three channels.
    pub fn bgr(view: ArrayView3<'a, u8>) -> ImagingResult<Self> {
        let (_, _, channels) = view.dim();
        if channels != 3 {
            return Err(ImagingError::Shape(format!(
                "expected (H, W) or (H, W, 3) frame, got {:?}",
                view.shape()
            )));
        }
        Ok(Self::Bgr(view))
    }

    pub const fn gray(view: ArrayView2<'a, u8>) -> Self {
        Self::Gray(view)
    }

    pub fn height(&self) -> usize {
        match self {
            Self::Gray(v) => v.nrows(),
            Self::Bgr(v) => v.dim().0,
        }
    }

    pub fn width(&self) -> usize {
        match self {
            Self::Gray(v) => v.ncols(),
            Self::Bgr(v) => v.dim().1,
        }
    }

    /// `frame[y:y+h, x:x+w]` after validating that the ROI is non-negative and
    /// non-empty; an empty intersection with the frame is an error.
    pub fn crop(&self, roi: &NormalizedRoi) -> ImagingResult<Self> {
        validate_roi_extent(roi)?;
        let (r0, r1, c0, c1) = clip_to_frame(roi, self.height(), self.width());
        if r0 >= r1 || c0 >= c1 {
            return Err(ImagingError::Roi(format!(
                "ROI {roi:?} lies outside the ({}, {}) frame",
                self.height(),
                self.width()
            )));
        }
        let rows = Slice::from(r0..r1);
        let cols = Slice::from(c0..c1);
        Ok(match self {
            Self::Gray(v) => {
                let mut view = *v;
                view.slice_axis_inplace(Axis(0), rows);
                view.slice_axis_inplace(Axis(1), cols);
                Self::Gray(view)
            }
            Self::Bgr(v) => {
                let mut view = *v;
                view.slice_axis_inplace(Axis(0), rows);
                view.slice_axis_inplace(Axis(1), cols);
                Self::Bgr(view)
            }
        })
    }

    /// Per-pixel brightness: the grey value, or the BGR channel maximum.
    #[inline]
    pub fn brightness(&self, y: usize, x: usize) -> u8 {
        match self {
            Self::Gray(v) => v.get((y, x)).copied().unwrap_or(0),
            Self::Bgr(v) => {
                let px = |c: usize| v.get((y, x, c)).copied().unwrap_or(0);
                px(0).max(px(1)).max(px(2))
            }
        }
    }
}

/// ROI extent rules shared by screening and sticker scoring.
pub fn validate_roi_extent(roi: &NormalizedRoi) -> ImagingResult<()> {
    if roi.width <= 0 || roi.height <= 0 {
        return Err(ImagingError::Roi(format!(
            "ROI must have positive width and height: {roi:?}"
        )));
    }
    if roi.x < 0 || roi.y < 0 {
        return Err(ImagingError::Roi(format!(
            "ROI origin must be non-negative: {roi:?}"
        )));
    }
    Ok(())
}

/// Read one BGR pixel of a validated 3-channel view.
#[inline]
pub fn bgr_at(view: &ArrayView3<'_, u8>, y: usize, x: usize) -> (u8, u8, u8) {
    let px = |c: usize| view.get((y, x, c)).copied().unwrap_or(0);
    (px(0), px(1), px(2))
}

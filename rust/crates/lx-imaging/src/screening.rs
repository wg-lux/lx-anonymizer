//! `frame_cleaner/frame_screening.py`: decide when a frame needs fresh OCR.
//!
//! Every uncertain frame (sticker, outside the body, changed overlay, anchor
//! interval elapsed, no reference) is sent to OCR; only positive evidence of an
//! unchanged inside-body frame allows reuse.

use ndarray::{Array2, ArrayView2, ArrayView3};

use crate::error::{ImagingError, ImagingResult};
use crate::frame::{FrameView, bgr_at};
use crate::image::hsv::bgr_to_hsv;
use crate::roi::{NormalizedRoi, clip_to_frame};

pub const MUCOSA_RED_HUE_MAX: u8 = 20;
pub const MUCOSA_RED_HUE_MIN_WRAP: u8 = 150;
pub const MUCOSA_MIN_SATURATION: u8 = 70;
pub const MUCOSA_MIN_VALUE: u8 = 40;
pub const INSIDE_MIN_MUCOSA_FRACTION: f64 = 0.4;
pub const OVERLAY_PIXEL_DELTA: i16 = 40;
pub const OVERLAY_MAX_CHANGED_PIXELS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OcrScreenReason {
    Sticker,
    OutsideBody,
    NoReference,
    AnchorInterval,
    OverlayChanged,
    Reused,
}

impl OcrScreenReason {
    /// The value of the Python `OcrScreenReason` enum member.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sticker => "sticker",
            Self::OutsideBody => "outside_body",
            Self::NoReference => "no_reference",
            Self::AnchorInterval => "anchor_interval",
            Self::OverlayChanged => "overlay_changed",
            Self::Reused => "reused",
        }
    }
}

/// Overlay pixels of the last OCR'd clean inside-body frame.
#[derive(Debug, Clone, Copy)]
pub struct ScreenReference<'a> {
    pub frame_shape: &'a [usize],
    pub overlay_pixels: ArrayView2<'a, u8>,
    pub frames_since_ocr: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenDecision {
    pub reason: OcrScreenReason,
    pub clean_inside: bool,
    /// `(N, 3)` copy of every pixel outside the ROI, in row-major order.
    pub overlay_pixels: Array2<u8>,
}

impl ScreenDecision {
    pub fn requires_ocr(&self) -> bool {
        self.reason != OcrScreenReason::Reused
    }
}

/// `_image_region`: the clipped endoscope image area of a BGR frame.
fn image_region<'a>(
    frame: ArrayView3<'a, u8>,
    roi: &NormalizedRoi,
) -> ImagingResult<ArrayView3<'a, u8>> {
    if frame.dim().2 != 3 {
        return Err(ImagingError::Shape(format!(
            "colour screening requires uint8 BGR frames, got {:?}",
            frame.shape()
        )));
    }
    match FrameView::Bgr(frame).crop(roi)? {
        FrameView::Bgr(region) => Ok(region),
        FrameView::Gray(_) => Err(ImagingError::Shape("crop changed frame kind".to_owned())),
    }
}

/// Number of mucosa pixels and the region size.
pub fn mucosa_count(
    frame: ArrayView3<'_, u8>,
    roi: &NormalizedRoi,
) -> ImagingResult<(usize, usize)> {
    let region = image_region(frame, roi)?;
    let (height, width, _) = region.dim();
    let mut count = 0_usize;
    for y in 0..height {
        for x in 0..width {
            let (b, g, r) = bgr_at(&region, y, x);
            let (h, s, v) = bgr_to_hsv(b, g, r);
            let red = h <= MUCOSA_RED_HUE_MAX || h >= MUCOSA_RED_HUE_MIN_WRAP;
            if red && s >= MUCOSA_MIN_SATURATION && v >= MUCOSA_MIN_VALUE {
                count += 1;
            }
        }
    }
    Ok((count, height * width))
}

/// Share of saturated red/pink pixels inside the endoscope image area.
pub fn mucosa_fraction(frame: ArrayView3<'_, u8>, roi: &NormalizedRoi) -> ImagingResult<f64> {
    let (count, size) = mucosa_count(frame, roi)?;
    // Same float division as `float(count) / float(size)`; size > 0 after crop.
    #[allow(clippy::cast_precision_loss)]
    Ok(count as f64 / size as f64)
}

pub fn is_inside_body(frame: ArrayView3<'_, u8>, roi: &NormalizedRoi) -> ImagingResult<bool> {
    Ok(mucosa_fraction(frame, roi)? >= INSIDE_MIN_MUCOSA_FRACTION)
}

/// Copy of every pixel outside the endoscope image area, `(N, 3)` row-major.
pub fn overlay_pixels(frame: ArrayView3<'_, u8>, roi: &NormalizedRoi) -> ImagingResult<Array2<u8>> {
    image_region(frame, roi)?;
    let (height, width, _) = frame.dim();
    let (r0, r1, c0, c1) = clip_to_frame(roi, height, width);
    let inside = (r1 - r0) * (c1 - c0);
    let rows = height * width - inside;
    let mut data = Vec::with_capacity(rows * 3);
    for y in 0..height {
        for x in 0..width {
            if (r0..r1).contains(&y) && (c0..c1).contains(&x) {
                continue;
            }
            let (b, g, r) = bgr_at(&frame, y, x);
            data.extend_from_slice(&[b, g, r]);
        }
    }
    Array2::from_shape_vec((rows, 3), data)
        .map_err(|err| ImagingError::Shape(format!("overlay buffer: {err}")))
}

/// More than [`OVERLAY_MAX_CHANGED_PIXELS`] pixels differ by more than
/// [`OVERLAY_PIXEL_DELTA`] in some channel, or the shapes differ.
pub fn overlay_changed(reference: ArrayView2<'_, u8>, current: ArrayView2<'_, u8>) -> bool {
    if reference.dim() != current.dim() {
        return true;
    }
    let changed = reference
        .rows()
        .into_iter()
        .zip(current.rows())
        .filter(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .any(|(&p, &q)| (i16::from(p) - i16::from(q)).abs() > OVERLAY_PIXEL_DELTA)
        })
        .count();
    changed > OVERLAY_MAX_CHANGED_PIXELS
}

/// Decide whether `frame` may reuse the OCR result of `reference`.
pub fn screen_frame(
    frame: ArrayView3<'_, u8>,
    roi: &NormalizedRoi,
    sticker_detected: bool,
    reference: Option<&ScreenReference<'_>>,
    max_reuse_frames: i64,
) -> ImagingResult<ScreenDecision> {
    if max_reuse_frames <= 0 {
        return Err(ImagingError::Argument(
            "maximum OCR reuse frames must be positive".to_owned(),
        ));
    }
    if let Some(reference) = reference
        && reference.frames_since_ocr < 0
    {
        return Err(ImagingError::Argument(
            "frames since OCR must be non-negative".to_owned(),
        ));
    }
    let current_overlay = overlay_pixels(frame, roi)?;
    let inside = is_inside_body(frame, roi)?;
    let clean_inside = inside && !sticker_detected;
    let reason = if sticker_detected {
        OcrScreenReason::Sticker
    } else if !inside {
        OcrScreenReason::OutsideBody
    } else if let Some(reference) = reference {
        if reference.frames_since_ocr.saturating_add(1) >= max_reuse_frames {
            OcrScreenReason::AnchorInterval
        } else if reference.frame_shape != frame.shape()
            || overlay_changed(reference.overlay_pixels, current_overlay.view())
        {
            OcrScreenReason::OverlayChanged
        } else {
            OcrScreenReason::Reused
        }
    } else {
        OcrScreenReason::NoReference
    };
    Ok(ScreenDecision {
        reason,
        clean_inside,
        overlay_pixels: current_overlay,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    const ROI: NormalizedRoi = NormalizedRoi {
        x: 4,
        y: 4,
        width: 8,
        height: 8,
    };

    fn frame(fill: [u8; 3]) -> Array3<u8> {
        let mut frame = Array3::<u8>::zeros((16, 16, 3));
        for mut px in frame.lanes_mut(ndarray::Axis(2)) {
            px.assign(&ndarray::arr1(&fill));
        }
        frame
    }

    #[test]
    fn mucosa_frame_is_inside() {
        let f = frame([40, 50, 190]);
        assert_eq!(mucosa_fraction(f.view(), &ROI), Ok(1.0));
        let grey = frame([128, 128, 128]);
        assert_eq!(mucosa_fraction(grey.view(), &ROI), Ok(0.0));
    }

    #[test]
    fn reasons_follow_python_priority() {
        let f = frame([40, 50, 190]);
        let overlay = overlay_pixels(f.view(), &ROI).unwrap();
        assert_eq!(overlay.dim(), (16 * 16 - 64, 3));
        let shape = [16, 16, 3];
        let reference = ScreenReference {
            frame_shape: &shape,
            overlay_pixels: overlay.view(),
            frames_since_ocr: 0,
        };
        let decide = |sticker, reference: Option<&ScreenReference<'_>>, max| {
            screen_frame(f.view(), &ROI, sticker, reference, max).map(|d| d.reason)
        };
        assert_eq!(
            decide(true, Some(&reference), 5),
            Ok(OcrScreenReason::Sticker)
        );
        assert_eq!(decide(false, None, 5), Ok(OcrScreenReason::NoReference));
        assert_eq!(
            decide(false, Some(&reference), 1),
            Ok(OcrScreenReason::AnchorInterval)
        );
        assert_eq!(
            decide(false, Some(&reference), 5),
            Ok(OcrScreenReason::Reused)
        );
        let other_shape = [16, 17, 3];
        let moved = ScreenReference {
            frame_shape: &other_shape,
            ..reference
        };
        assert_eq!(
            decide(false, Some(&moved), 5),
            Ok(OcrScreenReason::OverlayChanged)
        );
        assert!(decide(false, None, 0).is_err());
    }

    #[test]
    fn overlay_change_needs_more_than_sixteen_pixels() {
        let a = Array2::<u8>::zeros((20, 3));
        let mut b = a.clone();
        for row in 0..16 {
            b[(row, 1)] = 41;
        }
        assert!(!overlay_changed(a.view(), b.view()));
        b[(16, 2)] = 200;
        assert!(overlay_changed(a.view(), b.view()));
        assert!(overlay_changed(
            a.view(),
            Array2::<u8>::zeros((19, 3)).view()
        ));
    }

    #[test]
    fn rejects_invalid_roi() {
        let f = frame([0, 0, 0]);
        for roi in [
            NormalizedRoi {
                x: 0,
                y: 0,
                width: 0,
                height: 4,
            },
            NormalizedRoi {
                x: -1,
                y: 0,
                width: 4,
                height: 4,
            },
            NormalizedRoi {
                x: 50,
                y: 50,
                width: 4,
                height: 4,
            },
        ] {
            assert!(mucosa_fraction(f.view(), &roi).is_err(), "{roi:?}");
        }
        let four = Array3::<u8>::zeros((4, 4, 4));
        assert!(mucosa_fraction(four.view(), &ROI).is_err());
    }
}

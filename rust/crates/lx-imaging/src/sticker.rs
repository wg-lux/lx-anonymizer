//! `frame_cleaner/sticker_detection.py`: paper stickers in the endoscope image.
//!
//! Stays local to lx-anonymizer (no `lx_dtypes` or endoreg-db export).
//! Pipeline: white mask (HSV) -> 5x5 opening -> largest 8-connected region ->
//! dark print enclosed by that region's filled outline.

use crate::error::{ImagingError, ImagingResult};
use crate::frame::FrameView;
use crate::image::components::label_8;
use crate::image::contour_fill::fill_external_outline;
use crate::image::hsv::saturation;
use crate::image::mask::Mask;
use crate::image::morphology::open_5x5;
use crate::roi::NormalizedRoi;

pub const WHITE_MIN_VALUE: u8 = 180;
pub const WHITE_MAX_SATURATION: u8 = 60;
pub const STICKER_MIN_ROI_FRACTION: f64 = 0.05;
pub const PRINT_MAX_RELATIVE_VALUE: f64 = 0.6;
pub const STICKER_MIN_PRINT_FRACTION: f64 = 0.01;

/// Validated sticker evidence (mirrors the Python `StickerScore` invariants).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StickerScore {
    largest_region_pixels: u64,
    print_pixels: u64,
    roi_pixels: u64,
}

impl StickerScore {
    pub fn new(
        largest_region_pixels: i64,
        print_pixels: i64,
        roi_pixels: i64,
    ) -> ImagingResult<Self> {
        if roi_pixels <= 0 {
            return Err(ImagingError::Argument(format!(
                "ROI must contain pixels, got {roi_pixels}"
            )));
        }
        if largest_region_pixels < 0 || print_pixels < 0 {
            return Err(ImagingError::Argument(
                "region and print pixel counts must be non-negative".to_owned(),
            ));
        }
        if largest_region_pixels.saturating_add(print_pixels) > roi_pixels {
            return Err(ImagingError::Argument(format!(
                "region of {largest_region_pixels} + {print_pixels} pixels does not fit a {roi_pixels}-pixel ROI"
            )));
        }
        let unsigned = |v: i64| u64::try_from(v).unwrap_or(0);
        Ok(Self {
            largest_region_pixels: unsigned(largest_region_pixels),
            print_pixels: unsigned(print_pixels),
            roi_pixels: unsigned(roi_pixels),
        })
    }

    pub const fn largest_region_pixels(&self) -> u64 {
        self.largest_region_pixels
    }

    pub const fn print_pixels(&self) -> u64 {
        self.print_pixels
    }

    pub const fn roi_pixels(&self) -> u64 {
        self.roi_pixels
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn region_fraction(&self) -> f64 {
        self.largest_region_pixels as f64 / self.roi_pixels as f64
    }

    /// Share of the paper outline covered by enclosed dark print.
    #[allow(clippy::cast_precision_loss)]
    pub fn print_fraction(&self) -> f64 {
        let outline = self.largest_region_pixels + self.print_pixels;
        if outline == 0 {
            0.0
        } else {
            self.print_pixels as f64 / outline as f64
        }
    }

    pub fn detected(&self) -> bool {
        self.region_fraction() >= STICKER_MIN_ROI_FRACTION
            && self.print_fraction() >= STICKER_MIN_PRINT_FRACTION
    }

    /// Paper area of a detected sticker; 0 so glare never outranks a sticker.
    pub fn ranking_pixels(&self) -> u64 {
        if self.detected() {
            self.largest_region_pixels
        } else {
            0
        }
    }
}

/// Bright, low-saturation pixels; grayscale uses brightness only.
pub fn white_mask(frame: &FrameView<'_>) -> ImagingResult<Mask> {
    let (height, width) = (frame.height(), frame.width());
    let mut data = Vec::with_capacity(height * width);
    match frame {
        FrameView::Gray(view) => {
            data.extend(view.iter().map(|&v| u8::from(v >= WHITE_MIN_VALUE)));
        }
        FrameView::Bgr(view) => {
            let classify = |&[b, g, r]: &[u8; 3]| {
                let v = b.max(g).max(r);
                u8::from(
                    v >= WHITE_MIN_VALUE
                        && saturation(v, v - b.min(g).min(r)) <= WHITE_MAX_SATURATION,
                )
            };
            for row in view.outer_iter() {
                if let Some(slice) = row.as_slice() {
                    data.extend(slice.as_chunks::<3>().0.iter().map(classify));
                } else {
                    data.extend(row.outer_iter().map(|pixel| {
                        let channel = |index| pixel.get(index).copied().unwrap_or(0);
                        classify(&[channel(0), channel(1), channel(2)])
                    }));
                }
            }
        }
    }
    Mask::from_vec(height, width, data)
}

/// Keep the entire white support plus a zero border of one kernel radius.
/// At the actual frame edges the native morphology still uses neutral padding.
fn white_bounds(mask: &Mask) -> Option<(usize, usize, usize, usize)> {
    let (width, height) = (mask.width(), mask.height());
    let mut bounds: Option<(usize, usize, usize, usize)> = None;
    for (y, row) in mask.as_slice().chunks_exact(width).enumerate() {
        let Some(first) = row.iter().position(|&pixel| pixel != 0) else {
            continue;
        };
        let last = row.iter().rposition(|&pixel| pixel != 0).unwrap_or(first);
        bounds = Some(match bounds {
            Some((left, top, right, _)) => (left.min(first), top, right.max(last + 1), y + 1),
            None => (first, y, last + 1, y + 1),
        });
    }
    bounds.map(|(left, top, right, bottom)| {
        (
            left.saturating_sub(2),
            top.saturating_sub(2),
            right.saturating_add(2).min(width),
            bottom.saturating_add(2).min(height),
        )
    })
}

/// Score the largest white region inside `roi` (clipped to the frame).
pub fn score_sticker(frame: &FrameView<'_>, roi: &NormalizedRoi) -> ImagingResult<StickerScore> {
    let region = frame.crop(roi)?;
    let roi_pixels = region.height() * region.width();
    let to_i64 =
        |v: usize| i64::try_from(v).map_err(|_| ImagingError::Shape("ROI too large".to_owned()));
    let white = white_mask(&region)?;
    let Some((left, top, right, bottom)) = white_bounds(&white) else {
        return StickerScore::new(0, 0, to_i64(roi_pixels)?);
    };
    let (region, white) = if (left, top, right, bottom) == (0, 0, white.width(), white.height()) {
        (region, white)
    } else {
        let tight = region.crop(&NormalizedRoi {
            x: to_i64(left)?,
            y: to_i64(top)?,
            width: to_i64(right - left)?,
            height: to_i64(bottom - top)?,
        })?;
        let data = white
            .as_slice()
            .chunks_exact(white.width())
            .skip(top)
            .take(bottom - top)
            .flat_map(|row| row.get(left..right).unwrap_or(&[]).iter().copied())
            .collect();
        (tight, Mask::from_vec(bottom - top, right - left, data)?)
    };
    let opened = open_5x5(&white)?;
    if !opened.as_slice().contains(&1) {
        return StickerScore::new(0, 0, to_i64(roi_pixels)?);
    }
    let components = label_8(&opened)?;
    let Some((label, area)) = components.largest() else {
        return StickerScore::new(0, 0, to_i64(roi_pixels)?);
    };
    let paper = components.select(label)?;
    let print = enclosed_print_pixels(&region, &paper)?;
    StickerScore::new(to_i64(area)?, to_i64(print)?, to_i64(roi_pixels)?)
}

/// Pixels inside the paper outline that are much darker than the paper.
fn enclosed_print_pixels(region: &FrameView<'_>, paper: &Mask) -> ImagingResult<usize> {
    let outline = fill_external_outline(paper)?;
    let (height, width) = (paper.height(), paper.width());
    let mut histogram = [0_usize; 256];
    for y in 0..height {
        for x in 0..width {
            if paper.get(y, x)
                && let Some(slot) = histogram.get_mut(usize::from(region.brightness(y, x)))
            {
                *slot += 1;
            }
        }
    }
    let paper_value = median_from_histogram(&histogram)
        .ok_or_else(|| ImagingError::Argument("paper region is empty".to_owned()))?;
    let limit = PRINT_MAX_RELATIVE_VALUE * paper_value;
    let mut count = 0_usize;
    for y in 0..height {
        for x in 0..width {
            if outline.get(y, x) && !paper.get(y, x) && f64::from(region.brightness(y, x)) < limit {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// `np.median` of the values counted in `histogram` (mean of the two middle
/// values for an even count, exact in f64).
fn median_from_histogram(histogram: &[usize; 256]) -> Option<f64> {
    let total: usize = histogram.iter().sum();
    if total == 0 {
        return None;
    }
    let nth = |rank: usize| -> Option<u8> {
        let mut seen = 0_usize;
        for (value, &count) in histogram.iter().enumerate() {
            seen += count;
            if seen > rank {
                return u8::try_from(value).ok();
            }
        }
        None
    };
    let upper = nth(total / 2)?;
    if total % 2 == 1 {
        return Some(f64::from(upper));
    }
    let lower = nth(total / 2 - 1)?;
    Some((f64::from(lower) + f64::from(upper)) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};

    const ROI: NormalizedRoi = NormalizedRoi {
        x: 20,
        y: 20,
        width: 100,
        height: 100,
    };

    fn frame(sticker: usize, printed: bool) -> Array3<u8> {
        let mut f = Array3::<u8>::zeros((140, 140, 3));
        for y in 0..140 {
            for x in 0..140 {
                f[(y, x, 0)] = 40;
                f[(y, x, 1)] = 50;
                f[(y, x, 2)] = 190;
            }
        }
        for y in 30..30 + sticker {
            for x in 30..30 + sticker {
                for c in 0..3 {
                    f[(y, x, c)] = 245;
                }
            }
        }
        if printed && sticker > 0 {
            for row in (36..30 + sticker - 6).step_by(8) {
                for y in row..row + 2 {
                    for x in 36..30 + sticker - 6 {
                        for c in 0..3 {
                            f[(y, x, c)] = 30;
                        }
                    }
                }
            }
        }
        f
    }

    fn print_pixels(size: usize) -> u64 {
        ((36..30 + size - 6).step_by(8).count() * 2 * (size - 12)) as u64
    }

    #[test]
    fn printed_sticker_is_detected() {
        let f = frame(40, true);
        let score = score_sticker(&FrameView::bgr(f.view()).unwrap(), &ROI).unwrap();
        assert_eq!(score.print_pixels(), print_pixels(40));
        assert_eq!(score.largest_region_pixels(), 1600 - print_pixels(40));
        assert_eq!(score.roi_pixels(), 10_000);
        assert!(score.detected());
    }

    #[test]
    fn smooth_glare_is_not_a_sticker() {
        let f = frame(60, false);
        let score = score_sticker(&FrameView::bgr(f.view()).unwrap(), &ROI).unwrap();
        assert_eq!(
            (score.largest_region_pixels(), score.print_pixels()),
            (3600, 0)
        );
        assert!(!score.detected());
        assert_eq!(score.ranking_pixels(), 0);
    }

    #[test]
    fn grayscale_uses_brightness() {
        let mut g = Array2::<u8>::zeros((140, 140));
        for y in 30..70 {
            for x in 30..70 {
                g[(y, x)] = 200;
            }
        }
        for y in 40..42 {
            for x in 36..64 {
                g[(y, x)] = 20;
            }
        }
        let score = score_sticker(&FrameView::gray(g.view()), &ROI).unwrap();
        assert_eq!(
            (score.largest_region_pixels(), score.print_pixels()),
            (1600 - 56, 56)
        );
    }

    #[test]
    fn invalid_scores_and_rois_fail() {
        for (a, b, c) in [(1, 0, 0), (-1, 0, 10), (0, -1, 10), (11, 0, 10), (6, 5, 10)] {
            assert!(StickerScore::new(a, b, c).is_err());
        }
        let f = frame(0, false);
        let view = FrameView::bgr(f.view()).unwrap();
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
                x: 500,
                y: 500,
                width: 4,
                height: 4,
            },
        ] {
            assert!(score_sticker(&view, &roi).is_err());
        }
        let four = Array3::<u8>::zeros((4, 4, 4));
        assert!(FrameView::bgr(four.view()).is_err());
    }

    #[test]
    fn median_matches_numpy() {
        let mut h = [0_usize; 256];
        h[10] = 1;
        h[20] = 1;
        assert_eq!(median_from_histogram(&h), Some(15.0));
        h[21] = 1;
        assert_eq!(median_from_histogram(&h), Some(20.0));
    }
}

//! Mean-colour sampling on borrowed channel-last `uint8` pixel buffers.

use crate::{GeometryError, PixelBox};

/// Per-channel mean of the first three channels (channel order as stored).
pub type Rgb = (u8, u8, u8);

/// A validated, borrowed, C-contiguous `height x width x channels` `uint8`
/// buffer with at least three channels.
#[derive(Debug, Clone, Copy)]
pub struct ColorImageView<'a> {
    data: &'a [u8],
    height: usize,
    width: usize,
    channels: usize,
}

impl<'a> ColorImageView<'a> {
    /// Validate `shape` (must be `[height, width, channels]`, non-empty, at
    /// least 3 channels) against the buffer length.
    pub fn new(data: &'a [u8], shape: &[usize]) -> Result<Self, GeometryError> {
        let [height, width, channels] = *shape else {
            return Err(GeometryError::InvalidImage(format!(
                "expected a 3-dimensional height x width x channels array, got shape {shape:?}"
            )));
        };
        if channels < 3 {
            return Err(GeometryError::InvalidImage(format!(
                "expected at least 3 colour channels, got {channels}"
            )));
        }
        if height == 0 || width == 0 {
            return Err(GeometryError::InvalidImage(format!(
                "image must not be empty, got shape {shape:?}"
            )));
        }
        let expected = height
            .checked_mul(width)
            .and_then(|pixels| pixels.checked_mul(channels))
            .ok_or(GeometryError::Overflow("image size"))?;
        if data.len() != expected {
            return Err(GeometryError::InvalidImage(format!(
                "buffer holds {} bytes but shape {shape:?} needs {expected}",
                data.len()
            )));
        }
        Ok(Self {
            data,
            height,
            width,
            channels,
        })
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn width(&self) -> usize {
        self.width
    }

    fn clamp(value: i32, upper: usize) -> usize {
        usize::try_from(value).map_or(0, |v| v.min(upper))
    }

    /// Integer (truncating) mean colour of `region` clamped to the image, or of
    /// the whole image for `None`. An empty clamped region is an error.
    pub fn mean_color(&self, region: Option<PixelBox>) -> Result<Rgb, GeometryError> {
        let (x1, y1, x2, y2) = match region {
            Some(bbox) => (
                Self::clamp(bbox.x1(), self.width),
                Self::clamp(bbox.y1(), self.height),
                Self::clamp(bbox.x2(), self.width),
                Self::clamp(bbox.y2(), self.height),
            ),
            None => (0, 0, self.width, self.height),
        };
        if x1 >= x2 || y1 >= y2 {
            let (bx1, by1, bx2, by2) = region.map_or((0, 0, 0, 0), PixelBox::as_tuple);
            return Err(GeometryError::EmptyRegion {
                x1: bx1,
                y1: by1,
                x2: bx2,
                y2: by2,
                width: self.width,
                height: self.height,
            });
        }

        let row_stride = self.width * self.channels;
        let mut sums = [0_u64; 3];
        let mut count = 0_u64;
        for y in y1..y2 {
            let start = y * row_stride + x1 * self.channels;
            let end = y * row_stride + x2 * self.channels;
            let row = self.data.get(start..end).ok_or_else(|| {
                GeometryError::Invariant(format!("row slice {start}..{end} outside buffer"))
            })?;
            for pixel in row.chunks_exact(self.channels) {
                if let [c0, c1, c2, ..] = *pixel {
                    sums[0] += u64::from(c0);
                    sums[1] += u64::from(c1);
                    sums[2] += u64::from(c2);
                    count += 1;
                }
            }
        }
        let mean = |sum: u64| -> Result<u8, GeometryError> {
            u8::try_from(sum / count)
                .map_err(|_| GeometryError::Invariant("mean of u8 values exceeded 255".into()))
        };
        let [s0, s1, s2] = sums;
        Ok((mean(s0)?, mean(s1)?, mean(s2)?))
    }
}

fn color_distance(left: Rgb, right: Rgb) -> f64 {
    let dr = f64::from(left.0) - f64::from(right.0);
    let dg = f64::from(left.1) - f64::from(right.1);
    let db = f64::from(left.2) - f64::from(right.2);
    (dr * dr + dg * dg + db * db).sqrt()
}

fn strip(x1: i64, y1: i64, x2: i64, y2: i64) -> Result<PixelBox, GeometryError> {
    let convert = |v: i64| i32::try_from(v).map_err(|_| GeometryError::Overflow("strip corner"));
    PixelBox::new(convert(x1)?, convert(y1)?, convert(x2)?, convert(y2)?)
}

/// Grow each box by `margin` px towards any side whose neighbouring strip's
/// mean colour differs from the box's own mean by more than `color_threshold`
/// (Euclidean RGB distance). Sides are checked top, bottom, left, right; the
/// left and right strips use the already-extended vertical range.
pub fn extend_boxes_if_needed(
    image: &ColorImageView<'_>,
    boxes: &[PixelBox],
    margin: i32,
    color_threshold: f64,
) -> Result<Vec<PixelBox>, GeometryError> {
    if margin < 0 {
        return Err(GeometryError::argument(
            "extension_margin",
            format!("must be >= 0, got {margin}"),
        ));
    }
    if !(color_threshold.is_finite() && color_threshold >= 0.0) {
        return Err(GeometryError::argument(
            "color_threshold",
            format!("must be finite and >= 0, got {color_threshold}"),
        ));
    }
    let height = i64::try_from(image.height()).map_err(|_| GeometryError::Overflow("height"))?;
    let width = i64::try_from(image.width()).map_err(|_| GeometryError::Overflow("width"))?;
    let m = i64::from(margin);

    let mut extended = Vec::with_capacity(boxes.len());
    for bbox in boxes {
        let dominant = image.mean_color(Some(*bbox))?;
        if margin == 0 {
            extended.push(*bbox);
            continue;
        }
        let (mut x1, mut y1, mut x2, mut y2) = (
            i64::from(bbox.x1()),
            i64::from(bbox.y1()),
            i64::from(bbox.x2()),
            i64::from(bbox.y2()),
        );
        let differs = |region: PixelBox| -> Result<bool, GeometryError> {
            Ok(color_distance(image.mean_color(Some(region))?, dominant) > color_threshold)
        };

        if y1 - m > 0 && differs(strip(x1, y1 - m, x2, y1)?)? {
            y1 = (y1 - m).max(0);
        }
        if y2 + m < height && differs(strip(x1, y2, x2, y2 + m)?)? {
            y2 = (y2 + m).min(height);
        }
        if x1 - m > 0 && differs(strip(x1 - m, y1, x1, y2)?)? {
            x1 = (x1 - m).max(0);
        }
        if x2 + m < width && differs(strip(x2, y1, x2 + m, y2)?)? {
            x2 = (x2 + m).min(width);
        }
        extended.push(strip(x1, y1, x2, y2)?);
    }
    Ok(extended)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(height: usize, width: usize, fill: [u8; 3]) -> Vec<u8> {
        (0..height * width).flat_map(|_| fill).collect()
    }

    fn paint(
        data: &mut [u8],
        width: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        rgb: [u8; 3],
    ) {
        for y in rows {
            for x in cols.clone() {
                let i = (y * width + x) * 3;
                data[i..i + 3].copy_from_slice(&rgb);
            }
        }
    }

    #[test]
    fn view_validates_layout() {
        let data = image(2, 2, [0, 0, 0]);
        assert!(ColorImageView::new(&data, &[2, 2, 3]).is_ok());
        assert!(ColorImageView::new(&data, &[2, 6]).is_err());
        assert!(ColorImageView::new(&data[..8], &[2, 2, 2]).is_err());
        assert!(ColorImageView::new(&data, &[2, 2, 2]).is_err());
        assert!(ColorImageView::new(&[], &[0, 2, 3]).is_err());
        assert!(ColorImageView::new(&data, &[3, 2, 3]).is_err());
    }

    #[test]
    fn mean_color_clamps_and_rejects_empty_regions() {
        let mut data = image(20, 20, [10, 10, 10]);
        paint(&mut data, 20, 0..10, 0..10, [0, 100, 200]);
        let view = ColorImageView::new(&data, &[20, 20, 3]).unwrap();
        assert_eq!(view.mean_color(None).unwrap(), (7, 32, 57));
        let clamped = PixelBox::new(-5, -5, 10, 10).unwrap();
        assert_eq!(view.mean_color(Some(clamped)).unwrap(), (0, 100, 200));
        let outside = PixelBox::new(100, 100, 101, 101).unwrap();
        assert!(matches!(
            view.mean_color(Some(outside)),
            Err(GeometryError::EmptyRegion { .. })
        ));
    }

    #[test]
    fn extends_towards_differing_neighbours() {
        let mut data = image(100, 100, [0, 0, 0]);
        paint(&mut data, 100, 10..20, 20..40, [100, 0, 0]);
        paint(&mut data, 100, 40..50, 20..40, [100, 0, 0]);
        paint(&mut data, 100, 10..50, 10..20, [100, 0, 0]);
        let view = ColorImageView::new(&data, &[100, 100, 3]).unwrap();
        let bbox = PixelBox::new(20, 20, 40, 40).unwrap();
        let out = extend_boxes_if_needed(&view, &[bbox], 10, 5.0).unwrap();
        assert_eq!(out, vec![PixelBox::new(10, 10, 40, 50).unwrap()]);
        assert!(extend_boxes_if_needed(&view, &[bbox], -1, 5.0).is_err());
        assert!(extend_boxes_if_needed(&view, &[bbox], 1, f64::NAN).is_err());
    }
}

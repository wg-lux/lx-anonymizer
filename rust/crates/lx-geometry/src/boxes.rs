//! Pixel-corner box operations (`runtime_types.Box` is `(x1, y1, x2, y2)`).
//!
//! Coordinates are `i32` like the Python boundary; arithmetic runs in `i64`
//! and is converted back with an explicit overflow error.

use crate::GeometryError;
use crate::pytext::py_strip;

/// A box with ordered pixel corners: `x1 <= x2` and `y1 <= y2`.
/// Corners may lie outside an image; consumers clamp where they sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PixelBox {
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
}

impl PixelBox {
    /// Validate corner order.
    pub fn new(x1: i32, y1: i32, x2: i32, y2: i32) -> Result<Self, GeometryError> {
        if x1 > x2 || y1 > y2 {
            return Err(GeometryError::InvalidBox { x1, y1, x2, y2 });
        }
        Ok(Self { x1, y1, x2, y2 })
    }

    pub fn x1(self) -> i32 {
        self.x1
    }

    pub fn y1(self) -> i32 {
        self.y1
    }

    pub fn x2(self) -> i32 {
        self.x2
    }

    pub fn y2(self) -> i32 {
        self.y2
    }

    pub fn as_tuple(self) -> (i32, i32, i32, i32) {
        (self.x1, self.y1, self.x2, self.y2)
    }

    /// Width (`x2 - x1`), never negative.
    pub fn width(self) -> i64 {
        i64::from(self.x2) - i64::from(self.x1)
    }

    fn union(self, other: Self) -> Self {
        Self {
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
            x2: self.x2.max(other.x2),
            y2: self.y2.max(other.y2),
        }
    }
}

impl TryFrom<(i32, i32, i32, i32)> for PixelBox {
    type Error = GeometryError;

    fn try_from((x1, y1, x2, y2): (i32, i32, i32, i32)) -> Result<Self, Self::Error> {
        Self::new(x1, y1, x2, y2)
    }
}

/// One OCR result: recognized text and its box.
pub type OcrEntry = (String, PixelBox);

fn to_i32(value: i64, what: &'static str) -> Result<i32, GeometryError> {
    i32::try_from(value).map_err(|_| GeometryError::Overflow(what))
}

fn non_negative(name: &'static str, value: i64) -> Result<(), GeometryError> {
    if value < 0 {
        return Err(GeometryError::argument(
            name,
            format!("must be >= 0, got {value}"),
        ));
    }
    Ok(())
}

/// Keep entries whose Python-stripped text has at least `min_text_len` chars.
pub fn filter_empty_boxes(
    entries: Vec<OcrEntry>,
    min_text_len: i64,
) -> Result<Vec<OcrEntry>, GeometryError> {
    non_negative("min_text_len", min_text_len)?;
    Ok(entries
        .into_iter()
        .filter(|(text, _)| {
            i64::try_from(py_strip(text).chars().count()).unwrap_or(i64::MAX) >= min_text_len
        })
        .collect())
}

/// Sort by `(y1, x1)` and merge consecutive boxes on the same line
/// (`|Δy1| <= y_tolerance`) whose horizontal gap is at most 10 px.
pub fn combine_boxes(
    entries: Vec<OcrEntry>,
    y_tolerance: i32,
) -> Result<Vec<OcrEntry>, GeometryError> {
    non_negative("y_tolerance", i64::from(y_tolerance))?;
    let mut sorted = entries;
    sorted.sort_by_key(|(_, bbox)| (bbox.y1, bbox.x1));

    let mut merged: Vec<OcrEntry> = Vec::with_capacity(sorted.len());
    for (text, current) in sorted {
        if let Some((last_text, last)) = merged.last_mut() {
            let dy = (i64::from(last.y1) - i64::from(current.y1)).abs();
            let gap = i64::from(current.x1) - i64::from(last.x2);
            if dy <= i64::from(y_tolerance) && gap <= 10 {
                *last = last.union(current);
                last_text.push(' ');
                last_text.push_str(&text);
                continue;
            }
        }
        merged.push((text, current));
    }
    Ok(merged)
}

/// True when both top-left corners lie within 10 px on each axis.
pub fn close_to_box(name_box: PixelBox, phrase_box: PixelBox) -> bool {
    (i64::from(name_box.x1) - i64::from(phrase_box.x1)).abs() <= 10
        && (i64::from(name_box.y1) - i64::from(phrase_box.y1)).abs() <= 10
}

/// `(x, y, w, h)` to `(x, y, x + w, y + h)`; `w` and `h` must be non-negative.
pub fn make_box_from_device_list(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) -> Result<PixelBox, GeometryError> {
    non_negative("w", i64::from(w))?;
    non_negative("h", i64::from(h))?;
    let x2 = to_i32(i64::from(x) + i64::from(w), "x + w")?;
    let y2 = to_i32(i64::from(y) + i64::from(h), "y + h")?;
    PixelBox::new(x, y, x2, y2)
}

/// Return the first same-line box (`|Δy1| <= 10`) to the right of
/// `phrase_box` by at least its width plus `min_offset`, or create one of the
/// same size there, clamped to `image_width`.
pub fn find_or_create_close_box(
    phrase_box: PixelBox,
    boxes: &[PixelBox],
    image_width: i32,
    min_offset: i32,
) -> Result<(i32, i32, i32, i32), GeometryError> {
    non_negative("image_width", i64::from(image_width))?;
    non_negative("min_offset", i64::from(min_offset))?;

    let box_width = phrase_box.width();
    let required_offset = (box_width + i64::from(min_offset)).max(i64::from(min_offset));
    let threshold = i64::from(phrase_box.x2) + required_offset;

    let mut same_line: Vec<PixelBox> = boxes
        .iter()
        .copied()
        .filter(|candidate| (i64::from(candidate.y1) - i64::from(phrase_box.y1)).abs() <= 10)
        .collect();
    same_line.sort_by_key(|candidate| candidate.x1);
    if let Some(found) = same_line
        .into_iter()
        .find(|candidate| i64::from(candidate.x1) >= threshold)
    {
        return Ok(found.as_tuple());
    }

    let image_width = i64::from(image_width);
    let new_x1 = threshold.min(image_width - box_width);
    let new_x2 = (new_x1 + box_width).min(image_width);
    Ok((
        to_i32(new_x1, "new start x")?,
        phrase_box.y1,
        to_i32(new_x2, "new end x")?,
        phrase_box.y2,
    ))
}

/// Grow `roi` by `expansion` px on every side, clamped to
/// `[0, image_width] x [0, image_height]`.
pub fn expand_roi(
    roi: PixelBox,
    expansion: i32,
    image_height: i32,
    image_width: i32,
) -> Result<(i32, i32, i32, i32), GeometryError> {
    non_negative("expansion", i64::from(expansion))?;
    non_negative("image_height", i64::from(image_height))?;
    non_negative("image_width", i64::from(image_width))?;
    let e = i64::from(expansion);
    Ok((
        to_i32((i64::from(roi.x1) - e).max(0), "expanded x1")?,
        to_i32((i64::from(roi.y1) - e).max(0), "expanded y1")?,
        to_i32(
            (i64::from(roi.x2) + e).min(i64::from(image_width)),
            "expanded x2",
        )?,
        to_i32(
            (i64::from(roi.y2) + e).min(i64::from(image_height)),
            "expanded y2",
        )?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(x1: i32, y1: i32, x2: i32, y2: i32) -> PixelBox {
        PixelBox::new(x1, y1, x2, y2).unwrap()
    }

    #[test]
    fn box_rejects_inverted_corners() {
        assert!(PixelBox::new(2, 0, 1, 0).is_err());
        assert!(PixelBox::new(0, 2, 0, 1).is_err());
        assert!(PixelBox::new(1, 1, 1, 1).is_ok());
    }

    #[test]
    fn combine_merges_same_line_neighbours() {
        let merged = combine_boxes(
            vec![
                ("right".into(), b(15, 10, 25, 20)),
                ("left".into(), b(0, 10, 10, 20)),
                ("next".into(), b(0, 30, 5, 35)),
            ],
            10,
        )
        .unwrap();
        assert_eq!(
            merged,
            vec![
                ("left right".to_owned(), b(0, 10, 25, 20)),
                ("next".to_owned(), b(0, 30, 5, 35)),
            ]
        );
        assert!(combine_boxes(vec![], -1).is_err());
    }

    #[test]
    fn filter_uses_python_strip() {
        let kept = filter_empty_boxes(
            vec![
                ("\u{1c}A\u{1f}".into(), b(0, 0, 1, 1)),
                ("BB".into(), b(0, 0, 1, 1)),
            ],
            2,
        )
        .unwrap();
        assert_eq!(kept.len(), 1);
        assert!(filter_empty_boxes(vec![], -1).is_err());
    }

    #[test]
    fn device_list_checks_extent_and_overflow() {
        assert_eq!(
            make_box_from_device_list(1, 2, 3, 4).unwrap(),
            b(1, 2, 4, 6)
        );
        assert!(make_box_from_device_list(0, 0, -1, 0).is_err());
        assert!(make_box_from_device_list(i32::MAX, 0, 1, 0).is_err());
    }

    #[test]
    fn find_or_create() {
        let found = find_or_create_close_box(
            b(10, 10, 20, 20),
            &[b(80, 12, 90, 22), b(50, 12, 60, 22)],
            120,
            20,
        )
        .unwrap();
        assert_eq!(found, (50, 12, 60, 22));
        let created = find_or_create_close_box(b(90, 10, 100, 20), &[], 110, 20).unwrap();
        assert_eq!(created, (100, 10, 110, 20));
        assert!(find_or_create_close_box(b(0, 0, 1, 1), &[], -1, 0).is_err());
    }

    #[test]
    fn expand_roi_clamps() {
        assert_eq!(
            expand_roi(b(2, 3, 20, 20), 5, 100, 200).unwrap(),
            (0, 0, 25, 25)
        );
        assert_eq!(
            expand_roi(b(0, 0, 50, 50), 10, 30, 40).unwrap(),
            (0, 0, 40, 30)
        );
        assert!(expand_roi(b(0, 0, 1, 1), -1, 10, 10).is_err());
        assert!(close_to_box(b(10, 10, 20, 20), b(20, 20, 30, 30)));
    }
}

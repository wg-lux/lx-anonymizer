//! `ocr/ocr_frame.py`: ROI validation, nested ROI collection, frame cropping
//! and RapidOCR result parsing (untrusted model output).

use crate::error::{ImagingError, ImagingResult};
use crate::pyfloat::{round_half_even_to_i64, trunc_to_i64};

/// One ROI field value as narrowed by the binding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RoiField {
    /// The key is absent.
    Missing,
    /// Python `None`.
    Null,
    Int(i64),
    Float(f64),
    /// Any other object (comparison with 0 raises in Python).
    Other,
}

impl RoiField {
    /// `value > 0` in Python, or `None` where the comparison raises.
    fn positive(self) -> Option<bool> {
        match self {
            Self::Int(v) => Some(v > 0),
            Self::Float(v) => Some(v > 0.0),
            Self::Missing | Self::Null | Self::Other => None,
        }
    }

    /// `int(value)`; `TypeError`/`ValueError` in Python become errors.
    fn to_int(self, name: &str) -> ImagingResult<i64> {
        match self {
            Self::Int(v) => Ok(v),
            Self::Float(v) => trunc_to_i64(v),
            Self::Missing | Self::Null | Self::Other => Err(ImagingError::Roi(format!(
                "ROI field {name} is not a number"
            ))),
        }
    }
}

/// A flat `{"x", "y", "width", "height"}` ROI dictionary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatRoi {
    pub x: RoiField,
    pub y: RoiField,
    pub width: RoiField,
    pub height: RoiField,
}

impl FlatRoi {
    /// `FrameOCR._validate_roi`: all four keys present and positive
    /// `width`/`height`. `x`/`y` values are not inspected here.
    pub fn is_valid(&self) -> bool {
        let present = ![self.x, self.y, self.width, self.height]
            .iter()
            .any(|f| matches!(f, RoiField::Missing));
        present && self.width.positive() == Some(true) && self.height.positive() == Some(true)
    }
}

/// A Python ROI argument narrowed to its structure.
#[derive(Debug, Clone, PartialEq)]
pub enum RoiTree {
    /// A falsy value (`None`, `{}`, `[]`, `0`, `""`): ignored.
    Falsy,
    /// A `dict` containing the key `"x"`.
    Flat(FlatRoi),
    /// Any other mapping: its items in iteration order.
    Mapping(Vec<(String, RoiTree)>),
    /// A `list`: its items.
    List(Vec<RoiTree>),
    /// Any other truthy object: ignored.
    Other,
}

/// `FrameOCR._normalize_roi_input`: every valid flat ROI with its name (the
/// innermost mapping key or list index; `""` at the top level).
pub fn collect_rois(tree: &RoiTree) -> Vec<(String, FlatRoi)> {
    fn walk(tree: &RoiTree, name: &str, out: &mut Vec<(String, FlatRoi)>) {
        match tree {
            RoiTree::Falsy | RoiTree::Other => {}
            RoiTree::Flat(roi) => {
                if roi.is_valid() {
                    out.push((name.to_owned(), *roi));
                }
            }
            RoiTree::Mapping(items) => {
                for (key, value) in items {
                    walk(value, key, out);
                }
            }
            RoiTree::List(items) => {
                for (index, value) in items.iter().enumerate() {
                    walk(value, &index.to_string(), out);
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(tree, "", &mut out);
    out
}

/// A crop rectangle in frame coordinates: rows `y..y2`, columns `x..x2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: usize,
    pub y: usize,
    pub x2: usize,
    pub y2: usize,
}

/// `FrameOCR._crop_frame` geometry. `None` means "use the whole frame with a
/// zero offset" (no ROI, an invalid ROI, or an empty intersection).
pub fn crop_rect(
    roi: Option<&FlatRoi>,
    frame_height: usize,
    frame_width: usize,
) -> ImagingResult<Option<CropRect>> {
    let Some(roi) = roi.filter(|r| r.is_valid()) else {
        return Ok(None);
    };
    let x = roi.x.to_int("x")?.max(0);
    let y = roi.y.to_int("y")?.max(0);
    let width = roi.width.to_int("width")?;
    let height = roi.height.to_int("height")?;
    let fw = i64::try_from(frame_width).unwrap_or(i64::MAX);
    let fh = i64::try_from(frame_height).unwrap_or(i64::MAX);
    let x2 = fw.min(x.saturating_add(width));
    let y2 = fh.min(y.saturating_add(height));
    if x >= fw || y >= fh || x2 <= x || y2 <= y {
        return Ok(None);
    }
    let to_usize = |v: i64| usize::try_from(v).unwrap_or(0);
    Ok(Some(CropRect {
        x: to_usize(x),
        y: to_usize(y),
        x2: to_usize(x2),
        y2: to_usize(y2),
    }))
}

/// One parsed RapidOCR detection in frame coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct RapidOcrEntry {
    pub text: String,
    pub confidence: f64,
    pub points: Vec<(i64, i64)>,
    /// `[x_min, y_min, x_max, y_max]`.
    pub bbox: [i64; 4],
}

/// `FrameOCR._normalize_confidence`; `None` is a score `float()` rejects.
pub fn normalize_confidence(score: Option<f64>) -> f64 {
    let Some(mut confidence) = score else {
        return 0.0;
    };
    if confidence > 1.0 {
        confidence /= 100.0;
    }
    // Python `max(0.0, min(confidence, 1.0))`: min keeps NaN, max then keeps 0.0.
    let upper = if 1.0 < confidence { 1.0 } else { confidence };
    if upper > 0.0 { upper } else { 0.0 }
}

/// `FrameOCR._rapidocr_entry`. `text` is already `str(text or "")`;
/// `coords` is the flattened `np.asarray(box, float)`.
pub fn rapidocr_entry(
    coords: &[f64],
    text: &str,
    score: Option<f64>,
    x_offset: i64,
    y_offset: i64,
) -> ImagingResult<Option<RapidOcrEntry>> {
    let cleaned = crate::pyfloat::python_strip(text);
    if cleaned.is_empty() {
        return Ok(None);
    }
    if coords.is_empty() {
        return Ok(None);
    }
    if !coords.len().is_multiple_of(2) {
        return Err(ImagingError::Shape(format!(
            "cannot reshape {} box values into (-1, 2)",
            coords.len()
        )));
    }
    #[allow(clippy::cast_precision_loss)]
    let (xo, yo) = (x_offset as f64, y_offset as f64);
    let shifted: Vec<(f64, f64)> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[x, y]| (x + xo, y + yo))
        .collect();
    // numpy min/max propagate NaN, and `int(round(nan))` then raises.
    let extreme = |pick: fn(f64, f64) -> f64, axis: fn(&(f64, f64)) -> f64| {
        shifted.iter().map(axis).fold(None, |acc: Option<f64>, v| {
            Some(match acc {
                None => v,
                Some(a) if a.is_nan() || v.is_nan() => f64::NAN,
                Some(a) => pick(a, v),
            })
        })
    };
    let bound = |v: Option<f64>| round_half_even_to_i64(v.unwrap_or(f64::NAN));
    let bbox = [
        bound(extreme(f64::min, |p| p.0))?,
        bound(extreme(f64::min, |p| p.1))?,
        bound(extreme(f64::max, |p| p.0))?,
        bound(extreme(f64::max, |p| p.1))?,
    ];
    let points = shifted
        .iter()
        .map(|&(x, y)| Ok((round_half_even_to_i64(x)?, round_half_even_to_i64(y)?)))
        .collect::<ImagingResult<Vec<_>>>()?;
    Ok(Some(RapidOcrEntry {
        text: cleaned.to_owned(),
        confidence: normalize_confidence(score),
        points,
        bbox,
    }))
}

/// The aggregate `FrameOCR._run_rapidocr` builds from parsed entries.
#[derive(Debug, Clone, PartialEq)]
pub struct RapidOcrSummary {
    /// Entries sorted by `(y_min, x_min)` (stable).
    pub entries: Vec<RapidOcrEntry>,
    pub text: String,
    pub avg_confidence: f64,
}

pub fn summarize_entries(mut entries: Vec<RapidOcrEntry>) -> RapidOcrSummary {
    entries.sort_by_key(|e| (e.bbox[1], e.bbox[0]));
    let text = entries
        .iter()
        .filter(|e| !e.text.is_empty())
        .map(|e| e.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let confs: Vec<f64> = entries
        .iter()
        .map(|e| e.confidence)
        .filter(|&c| c > 0.0)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let avg_confidence = if confs.is_empty() {
        0.0
    } else {
        crate::pyfloat::python_sum(&confs) / confs.len() as f64
    };
    RapidOcrSummary {
        entries,
        text,
        avg_confidence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(x: i64, y: i64, w: i64, h: i64) -> FlatRoi {
        FlatRoi {
            x: RoiField::Int(x),
            y: RoiField::Int(y),
            width: RoiField::Int(w),
            height: RoiField::Int(h),
        }
    }

    #[test]
    fn crops_and_clips() {
        assert_eq!(
            crop_rect(Some(&flat(-5, 2, 20, 4)), 10, 10),
            Ok(Some(CropRect {
                x: 0,
                y: 2,
                x2: 10,
                y2: 6
            }))
        );
        assert_eq!(crop_rect(Some(&flat(10, 0, 5, 5)), 10, 10), Ok(None));
        assert_eq!(crop_rect(Some(&flat(0, 0, 0, 5)), 10, 10), Ok(None));
        assert_eq!(crop_rect(None, 10, 10), Ok(None));
        let null_x = FlatRoi {
            x: RoiField::Null,
            ..flat(0, 0, 3, 3)
        };
        assert!(crop_rect(Some(&null_x), 10, 10).is_err());
    }

    #[test]
    fn collects_nested_rois_with_names() {
        let tree = RoiTree::Mapping(vec![
            ("a".into(), RoiTree::Flat(flat(0, 0, 2, 2))),
            ("bad".into(), RoiTree::Flat(flat(0, 0, 0, 2))),
            (
                "b".into(),
                RoiTree::List(vec![RoiTree::Falsy, RoiTree::Flat(flat(1, 1, 1, 1))]),
            ),
        ]);
        let names: Vec<String> = collect_rois(&tree).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["a".to_owned(), "1".to_owned()]);
    }

    #[test]
    fn parses_entries() {
        let entry = rapidocr_entry(
            &[0.5, 1.5, 10.5, 1.5, 10.5, 5.2, 0.5, 5.2],
            "  Hi ",
            Some(95.0),
            10,
            20,
        )
        .unwrap()
        .unwrap();
        assert_eq!(entry.text, "Hi");
        assert_eq!(entry.confidence, 0.95);
        assert_eq!(entry.bbox, [10, 22, 20, 25]);
        assert_eq!(entry.points[0], (10, 22));
        assert_eq!(rapidocr_entry(&[1.0, 2.0], "  ", None, 0, 0), Ok(None));
        assert_eq!(rapidocr_entry(&[], "x", None, 0, 0), Ok(None));
        assert!(rapidocr_entry(&[1.0, 2.0, 3.0], "x", None, 0, 0).is_err());
        assert!(rapidocr_entry(&[f64::NAN, 2.0], "x", None, 0, 0).is_err());
    }

    #[test]
    fn confidence_rules() {
        assert_eq!(normalize_confidence(None), 0.0);
        assert_eq!(normalize_confidence(Some(f64::NAN)), 0.0);
        assert_eq!(normalize_confidence(Some(-1.0)), 0.0);
        assert_eq!(normalize_confidence(Some(250.0)), 1.0);
        assert_eq!(normalize_confidence(Some(0.4)), 0.4);
    }

    #[test]
    fn summary_sorts_and_averages() {
        let e = |t: &str, x, y, c| RapidOcrEntry {
            text: t.into(),
            confidence: c,
            points: vec![],
            bbox: [x, y, x + 1, y + 1],
        };
        let s = summarize_entries(vec![
            e("b", 5, 1, 0.0),
            e("a", 9, 0, 0.5),
            e("c", 1, 1, 1.0),
        ]);
        assert_eq!(s.text, "a c b");
        assert_eq!(s.avg_confidence, 0.75);
    }
}

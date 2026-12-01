//! `text_detection/east_text_detection.py` post-processing: score/geometry
//! decoding, NMS, clipping, sorting and line merging. Model loading and the
//! `cv2.dnn` forward pass stay in Python.
//!
//! Float semantics follow numpy 2 (NEP 50): Python floats combined with
//! `float32` tensor values compute in `float32`.

use ndarray::ArrayView4;

use crate::error::{ImagingError, ImagingResult};
use crate::pyfloat::{round_half_even_to_i64, trunc_to_i64};

/// `(start_x, start_y, end_x, end_y)`.
pub type EastBox = (i64, i64, i64, i64);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub start_x: i64,
    pub start_y: i64,
    pub end_x: i64,
    pub end_y: i64,
    pub confidence: f64,
}

impl Detection {
    pub const fn width(&self) -> i64 {
        self.end_x - self.start_x
    }

    pub const fn height(&self) -> i64 {
        self.end_y - self.start_y
    }

    pub const fn to_box(&self) -> EastBox {
        (self.start_x, self.start_y, self.end_x, self.end_y)
    }
}

/// Decoded candidate rectangles (already `int32`-checked) and their scores.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecodedRects {
    pub rects: Vec<[i32; 4]>,
    pub confidences: Vec<f32>,
}

/// Decode `scores (N, 1, rows, cols)` and `geometry (N, 5, rows, cols)` of the
/// first batch item. Mirrors the Python loop exactly, including `float32`
/// arithmetic for the end point and `float64` for the size subtraction.
pub fn decode(
    scores: ArrayView4<'_, f32>,
    geometry: ArrayView4<'_, f32>,
    min_confidence: f64,
) -> ImagingResult<DecodedRects> {
    let (sn, sc, rows, cols) = scores.dim();
    let (gn, gc, grows, gcols) = geometry.dim();
    if sn < 1 || sc < 1 || gn < 1 || gc < 5 || grows < rows || gcols < cols {
        return Err(ImagingError::Shape(format!(
            "EAST outputs have incompatible shapes {:?} and {:?}",
            scores.shape(),
            geometry.shape()
        )));
    }
    let at = |c: usize, y: usize, x: usize| geometry.get((0, c, y, x)).copied().unwrap_or(f32::NAN);
    let mut out = DecodedRects::default();
    for y in 0..rows {
        for x in 0..cols {
            let score_f32 = scores.get((0, 0, y, x)).copied().unwrap_or(f32::NAN);
            let score = f64::from(score_f32);
            // `score < min_confidence` skips; NaN is not less, so it is kept.
            if score < min_confidence {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let (offset_x, offset_y) = ((x as f64) * 4.0, (y as f64) * 4.0);
            let angle = f64::from(at(4, y, x));
            let (cos, sin) = (angle.cos(), angle.sin());
            let (x0, x1, x2, x3) = (at(0, y, x), at(1, y, x), at(2, y, x), at(3, y, x));
            let h = f64::from(x0 + x2);
            let w = f64::from(x1 + x3);
            if w <= 0.0 || h <= 0.0 {
                continue;
            }
            // Python float * np.float32 -> float32 (the float is cast first).
            #[allow(clippy::cast_possible_truncation)]
            let (cos32, sin32, ox32, oy32) =
                (cos as f32, sin as f32, offset_x as f32, offset_y as f32);
            let end_x_f = ox32 + cos32 * x1 + sin32 * x2;
            let end_y_f = oy32 - sin32 * x1 + cos32 * x2;
            let end_x = trunc_to_i64(f64::from(end_x_f))?;
            let end_y = trunc_to_i64(f64::from(end_y_f))?;
            #[allow(clippy::cast_precision_loss)]
            let start_x = trunc_to_i64(end_x as f64 - w)?;
            #[allow(clippy::cast_precision_loss)]
            let start_y = trunc_to_i64(end_y as f64 - h)?;
            let int32 = |v: i64| {
                i32::try_from(v).map_err(|_| {
                    ImagingError::Overflow(format!("Python integer {v} out of bounds for int32"))
                })
            };
            out.rects.push([
                int32(start_x)?,
                int32(start_y)?,
                int32(end_x)?,
                int32(end_y)?,
            ]);
            out.confidences.push(score_f32);
        }
    }
    Ok(out)
}

/// Float types `non_max_suppression_with_indices` computes in.
pub trait NmsFloat:
    Copy
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn zero() -> Self;
}

impl NmsFloat for f32 {
    #[allow(clippy::cast_possible_truncation)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn zero() -> Self {
        0.0
    }
}

impl NmsFloat for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn zero() -> Self {
        0.0
    }
}

/// `np.maximum` with NaN propagation.
fn np_max<T: NmsFloat>(a: T, b: T) -> T {
    if a.to_f64().is_nan() || b.to_f64().is_nan() {
        T::from_f64(f64::NAN)
    } else if a >= b {
        a
    } else {
        b
    }
}

fn np_min<T: NmsFloat>(a: T, b: T) -> T {
    if a.to_f64().is_nan() || b.to_f64().is_nan() {
        T::from_f64(f64::NAN)
    } else if a <= b {
        a
    } else {
        b
    }
}

/// `non_max_suppression_with_indices`: indices of the kept boxes in pick order.
///
/// Boxes are `(x1, y1, x2, y2)` in the array's float type (integer input is
/// computed in `float32`, as the Python code casts it). The ascending sort of
/// `probs` (or of `y2`) is **stable**; numpy's default argsort is not, so
/// among exactly equal scores the pick order is now defined (last index first).
pub fn nms_indices<T: NmsFloat>(
    boxes: &[[T; 4]],
    probs: Option<&[f64]>,
    overlap_thresh: f64,
) -> ImagingResult<Vec<usize>> {
    if let Some(p) = probs
        && p.len() != boxes.len()
    {
        return Err(ImagingError::Shape(format!(
            "{} probabilities for {} boxes",
            p.len(),
            boxes.len()
        )));
    }
    let one = T::from_f64(1.0);
    let area: Vec<T> = boxes
        .iter()
        .map(|b| np_max(T::zero(), b[2] - b[0] + one) * np_max(T::zero(), b[3] - b[1] + one))
        .collect();
    let key = |i: usize| -> f64 {
        match probs {
            Some(p) => p.get(i).copied().unwrap_or(f64::NAN),
            None => boxes.get(i).map_or(f64::NAN, |b| b[3].to_f64()),
        }
    };
    let mut idxs: Vec<usize> = (0..boxes.len()).collect();
    // numpy sorts NaN last; total_cmp on non-NaN values matches `<`.
    idxs.sort_by(|&a, &b| {
        let (ka, kb) = (key(a), key(b));
        match (ka.is_nan(), kb.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal),
        }
    });
    let eps = T::from_f64(1e-8);
    let thresh = T::from_f64(overlap_thresh);
    let mut picked = Vec::new();
    while let Some(last) = idxs.pop() {
        picked.push(last);
        let (Some(lb), Some(_)) = (boxes.get(last), area.get(last)) else {
            break;
        };
        idxs.retain(|&i| {
            let (Some(b), Some(&a)) = (boxes.get(i), area.get(i)) else {
                return false;
            };
            let w = np_max(T::zero(), np_min(lb[2], b[2]) - np_max(lb[0], b[0]) + one);
            let h = np_max(T::zero(), np_min(lb[3], b[3]) - np_max(lb[1], b[1]) + one);
            let overlap = (w * h) / np_max(a, eps);
            overlap <= thresh
        });
    }
    Ok(picked)
}

/// `clip_box_to_image`.
pub fn clip_box_to_image(bbox: EastBox, image_width: i64, image_height: i64) -> Option<EastBox> {
    let clamp = |v: i64, limit: i64| v.min(limit - 1).max(0);
    let (sx, sy) = (clamp(bbox.0, image_width), clamp(bbox.1, image_height));
    let (ex, ey) = (clamp(bbox.2, image_width), clamp(bbox.3, image_height));
    if ex <= sx || ey <= sy {
        return None;
    }
    Some((sx, sy, ex, ey))
}

/// `merge_close_detections` over detections already in reading order.
pub fn merge_close_detections(
    detections: &[Detection],
    horizontal_threshold: i64,
    line_threshold: i64,
) -> Vec<Detection> {
    let Some((&first, rest)) = detections.split_first() else {
        return Vec::new();
    };
    let mut merged = Vec::new();
    let mut current = first;
    for &det in rest {
        let same_line =
            det.start_y.abs_diff(current.start_y) < u64::try_from(line_threshold).unwrap_or(0);
        let close =
            det.start_x.abs_diff(current.end_x) < u64::try_from(horizontal_threshold).unwrap_or(0);
        if same_line && close {
            current = Detection {
                start_x: current.start_x,
                start_y: current.start_y.min(det.start_y),
                end_x: current.end_x.max(det.end_x),
                end_y: current.end_y.max(det.end_y),
                confidence: if det.confidence > current.confidence {
                    det.confidence
                } else {
                    current.confidence
                },
            };
        } else {
            merged.push(current);
            current = det;
        }
    }
    merged.push(current);
    merged
}

/// `sort_detections`: stable sort by `(round(start_y / threshold), start_x)`.
pub fn sort_detections(
    detections: &[Detection],
    vertical_threshold: i64,
) -> ImagingResult<Vec<Detection>> {
    #[allow(clippy::cast_precision_loss)]
    let divisor = vertical_threshold.max(1) as f64;
    let mut keyed = detections
        .iter()
        .map(|d| {
            #[allow(clippy::cast_precision_loss)]
            let line = round_half_even_to_i64(d.start_y as f64 / divisor)?;
            Ok(((line, d.start_x), *d))
        })
        .collect::<ImagingResult<Vec<_>>>()?;
    keyed.sort_by_key(|(key, _)| *key);
    Ok(keyed.into_iter().map(|(_, d)| d).collect())
}

/// Geometry of one EAST run: original image size and network input size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EastGeometry {
    pub orig_width: i64,
    pub orig_height: i64,
    pub input_width: i64,
    pub input_height: i64,
}

/// Everything between `net.forward` and `extend_boxes_if_needed`: decode, NMS
/// (overlap 0.2), scale to the original image, clip, size filter, sort and
/// merge. The caller extends the boxes against the image and clips again.
pub fn postprocess(
    scores: ArrayView4<'_, f32>,
    geometry: ArrayView4<'_, f32>,
    min_confidence: f64,
    dims: EastGeometry,
) -> ImagingResult<Vec<Detection>> {
    if dims.input_width <= 0
        || dims.input_height <= 0
        || dims.orig_width <= 0
        || dims.orig_height <= 0
    {
        return Err(ImagingError::Argument(
            "EAST dimensions must be positive".to_owned(),
        ));
    }
    let decoded = decode(scores, geometry, min_confidence)?;
    if decoded.rects.is_empty() {
        return Ok(Vec::new());
    }
    let boxes: Vec<[f32; 4]> = decoded
        .rects
        .iter()
        .map(|r| {
            #[allow(clippy::cast_precision_loss)]
            r.map(|v| v as f32)
        })
        .collect();
    let probs: Vec<f64> = decoded.confidences.iter().map(|&c| f64::from(c)).collect();
    let picked = nms_indices(&boxes, Some(&probs), 0.2)?;

    #[allow(clippy::cast_precision_loss)]
    let (r_w, r_h) = (
        dims.orig_width as f64 / dims.input_width as f64,
        dims.orig_height as f64 / dims.input_height as f64,
    );
    #[allow(clippy::cast_precision_loss)]
    let (orig_w_f, orig_h_f) = (dims.orig_width as f64, dims.orig_height as f64);
    let min_width = 15;
    let max_width = trunc_to_i64(orig_w_f * 0.3)?;
    let min_height = 8;
    let max_height = trunc_to_i64(orig_h_f * 0.1)?;

    let mut detections = Vec::new();
    for index in picked {
        let (Some(rect), Some(&conf)) = (decoded.rects.get(index), decoded.confidences.get(index))
        else {
            continue;
        };
        let scale = |v: i32, r: f64| trunc_to_i64(f64::from(v) * r);
        let scaled = (
            scale(rect[0], r_w)?,
            scale(rect[1], r_h)?,
            scale(rect[2], r_w)?,
            scale(rect[3], r_h)?,
        );
        let Some((sx, sy, ex, ey)) = clip_box_to_image(scaled, dims.orig_width, dims.orig_height)
        else {
            continue;
        };
        let det = Detection {
            start_x: sx,
            start_y: sy,
            end_x: ex,
            end_y: ey,
            confidence: f64::from(conf),
        };
        let (w, h) = (det.width(), det.height());
        #[allow(clippy::cast_precision_loss)]
        let aspect = w as f64 / h.max(1) as f64;
        if !((min_width..=max_width).contains(&w)
            && (min_height..=max_height).contains(&h)
            && aspect < 15.0)
        {
            continue;
        }
        detections.push(det);
    }
    if detections.is_empty() {
        return Ok(Vec::new());
    }
    let vertical = 2.max(trunc_to_i64(0.03 * orig_h_f)?);
    let horizontal = 2.max(trunc_to_i64(0.03 * orig_w_f)?);
    let sorted = sort_detections(&detections, vertical)?;
    Ok(merge_close_detections(&sorted, horizontal, 5))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    fn det(sx: i64, sy: i64, ex: i64, ey: i64, c: f64) -> Detection {
        Detection {
            start_x: sx,
            start_y: sy,
            end_x: ex,
            end_y: ey,
            confidence: c,
        }
    }

    #[test]
    fn nms_keeps_highest_and_drops_overlaps() {
        let boxes = [
            [0.0_f32, 0.0, 10.0, 10.0],
            [1.0, 1.0, 10.0, 10.0],
            [50.0, 50.0, 60.0, 60.0],
        ];
        let picked = nms_indices(&boxes, Some(&[0.9, 0.8, 0.7]), 0.3).unwrap();
        assert_eq!(picked, vec![0, 2]);
        let by_y2 = nms_indices(&boxes, None, 0.3).unwrap();
        assert_eq!(by_y2, vec![2, 1]);
        assert!(nms_indices::<f32>(&[], None, 0.3).unwrap().is_empty());
        assert!(nms_indices(&boxes, Some(&[0.1]), 0.3).is_err());
    }

    #[test]
    fn clip_and_merge() {
        assert_eq!(
            clip_box_to_image((-5, -5, 200, 50), 100, 100),
            Some((0, 0, 99, 50))
        );
        assert_eq!(clip_box_to_image((150, 0, 200, 50), 100, 100), None);
        let merged = merge_close_detections(
            &[
                det(0, 0, 10, 5, 0.5),
                det(15, 2, 30, 8, 0.9),
                det(100, 50, 120, 60, 0.1),
            ],
            10,
            5,
        );
        assert_eq!(
            merged,
            vec![det(0, 0, 30, 8, 0.9), det(100, 50, 120, 60, 0.1)]
        );
    }

    #[test]
    fn sort_rounds_half_to_even() {
        // 5/10 = 0.5 rounds to 0, 15/10 = 1.5 rounds to 2.
        let sorted = sort_detections(
            &[
                det(9, 15, 20, 20, 0.1),
                det(5, 5, 9, 9, 0.1),
                det(1, 0, 2, 2, 0.1),
            ],
            10,
        )
        .unwrap();
        assert_eq!(
            sorted.iter().map(|d| d.start_x).collect::<Vec<_>>(),
            vec![1, 5, 9]
        );
    }

    #[test]
    fn decode_single_cell() {
        let mut scores = Array4::<f32>::zeros((1, 1, 2, 2));
        let mut geometry = Array4::<f32>::zeros((1, 5, 2, 2));
        scores[(0, 0, 1, 1)] = 0.9;
        for (c, v) in [(0, 3.0), (1, 2.0), (2, 5.0), (3, 7.0)] {
            geometry[(0, c, 1, 1)] = v;
        }
        let decoded = decode(scores.view(), geometry.view(), 0.5).unwrap();
        // end = (4 + 2, 4 + 5); size = (9, 8)
        assert_eq!(decoded.rects, vec![[-3, 1, 6, 9]]);
        assert_eq!(decoded.confidences, vec![0.9]);
        let bad = Array4::<f32>::zeros((1, 4, 2, 2));
        assert!(decode(scores.view(), bad.view(), 0.5).is_err());
    }
}

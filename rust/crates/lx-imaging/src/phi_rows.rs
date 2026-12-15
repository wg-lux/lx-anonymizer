//! `text_detection/phi_region_detector.py` post-processing: output tensor
//! shape parsing, row scoring, box conversion, letterbox arithmetic and
//! `cv2.dnn.NMSBoxes`. ONNX/`cv2.dnn` inference and PIL resizing stay Python.

use crate::error::{ImagingError, ImagingResult};
use crate::pyfloat::{numpy_argmax, python_max, round_clamp, round_half_even_to_i64};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxFormat {
    YoloXywh,
    Xyxy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreFormat {
    ClassScores,
    Objectness,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeMode {
    Letterbox,
    Stretch,
}

/// One model output tensor: shape and row-major `float32` values.
#[derive(Debug, Clone, Copy)]
pub struct OutputTensor<'a> {
    pub shape: &'a [usize],
    pub data: &'a [f32],
}

/// Row-major `(rows, cols)` detection matrix.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DetectionRows {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl DetectionRows {
    pub fn row(&self, index: usize) -> Option<&[f32]> {
        let start = index.checked_mul(self.cols)?;
        self.data.get(start..start.checked_add(self.cols)?)
    }
}

/// `_as_detection_rows`: squeeze leading unit axes, promote 1-D to one row,
/// skip empty and non-2-D outputs, transpose `(<=256, >256)` layouts, and
/// concatenate rows (column counts must agree, as `np.concatenate` requires).
pub fn as_detection_rows(outputs: &[OutputTensor<'_>]) -> ImagingResult<DetectionRows> {
    let mut result: Option<DetectionRows> = None;
    for output in outputs {
        let expected: Option<usize> = output
            .shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d));
        if expected != Some(output.data.len()) {
            return Err(ImagingError::Shape(format!(
                "output shape {:?} does not match {} values",
                output.shape,
                output.data.len()
            )));
        }
        if output.data.is_empty() {
            continue;
        }
        let mut shape: Vec<usize> = output.shape.to_vec();
        while shape.len() > 2 && shape.first() == Some(&1) {
            shape.remove(0);
        }
        let (rows, cols) = match shape.as_slice() {
            [n] => (1, *n),
            [r, c] => (*r, *c),
            _ => continue,
        };
        let (rows, cols, data) = if rows <= 256 && cols > 256 {
            let mut transposed = Vec::with_capacity(output.data.len());
            for c in 0..cols {
                for r in 0..rows {
                    transposed.push(output.data.get(r * cols + c).copied().unwrap_or(f32::NAN));
                }
            }
            (cols, rows, transposed)
        } else {
            (rows, cols, output.data.to_vec())
        };
        match result.as_mut() {
            None => result = Some(DetectionRows { rows, cols, data }),
            Some(acc) => {
                if acc.cols != cols {
                    return Err(ImagingError::Shape(format!(
                        "cannot concatenate detection rows with {} and {cols} columns",
                        acc.cols
                    )));
                }
                acc.rows += rows;
                acc.data.extend_from_slice(&data);
            }
        }
    }
    Ok(result.unwrap_or_default())
}

/// `_score_row`: `(score, class_id)`. `row` must have at least 5 values.
pub fn score_row(row: &[f32], format: ScoreFormat) -> (f64, usize) {
    if format == ScoreFormat::Objectness && row.len() >= 6 {
        let classes = row.get(5..).unwrap_or(&[]);
        let index = numpy_argmax(classes).unwrap_or(0);
        let class_score = classes.get(index).map_or(1.0, |&v| f64::from(v));
        let objectness = row.get(4).map_or(f64::NAN, |&v| f64::from(v));
        return (objectness * class_score, index);
    }
    let classes = row.get(4..).unwrap_or(&[]);
    let index = numpy_argmax(classes).unwrap_or(0);
    let score = classes.get(index).map_or(0.0, |&v| f64::from(v));
    (score, index)
}

/// `_InputTransform` plus the resize size the caller hands to PIL.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputTransform {
    pub image_width: i64,
    pub image_height: i64,
    pub input_size: i64,
    pub scale_x: f64,
    pub scale_y: f64,
    pub offset_x: i64,
    pub offset_y: i64,
    pub resized_width: i64,
    pub resized_height: i64,
}

/// The arithmetic of `_prepare_model_input` (the PIL resize stays Python).
#[allow(clippy::cast_precision_loss)]
pub fn input_transform(
    image_width: i64,
    image_height: i64,
    input_size: i64,
    mode: ResizeMode,
) -> ImagingResult<InputTransform> {
    if image_width <= 0 || image_height <= 0 {
        return Err(ImagingError::Shape(
            "PHI detector input image must not be empty".to_owned(),
        ));
    }
    if input_size <= 0 {
        return Err(ImagingError::Argument(
            "PHI detector input size must be positive".to_owned(),
        ));
    }
    let (iw, ih, size) = (image_width as f64, image_height as f64, input_size as f64);
    if mode == ResizeMode::Stretch {
        return Ok(InputTransform {
            image_width,
            image_height,
            input_size,
            scale_x: size / iw,
            scale_y: size / ih,
            offset_x: 0,
            offset_y: 0,
            resized_width: input_size,
            resized_height: input_size,
        });
    }
    let (sx, sy) = (size / iw, size / ih);
    let scale = if sy < sx { sy } else { sx };
    let resized_width = 1.max(input_size.min(round_half_even_to_i64(iw * scale)?));
    let resized_height = 1.max(input_size.min(round_half_even_to_i64(ih * scale)?));
    Ok(InputTransform {
        image_width,
        image_height,
        input_size,
        scale_x: scale,
        scale_y: scale,
        offset_x: (input_size - resized_width).div_euclid(2),
        offset_y: (input_size - resized_height).div_euclid(2),
        resized_width,
        resized_height,
    })
}

/// `(left, top, right, bottom)` in image pixels.
pub type PhiBox = (i64, i64, i64, i64);

/// `_convert_box`: `coords` are the first four row values.
#[allow(clippy::cast_precision_loss)]
pub fn convert_box(
    coords: [f32; 4],
    transform: &InputTransform,
    format: BoxFormat,
) -> ImagingResult<Option<PhiBox>> {
    let values = coords.map(f64::from);
    let magnitudes = values.map(f64::abs);
    let normalized = python_max(&magnitudes).is_some_and(|m| m <= 1.5);
    let [a, b, c, d] = values;
    let (mut x1, mut y1, mut x2, mut y2) = match format {
        BoxFormat::Xyxy => (a, b, c, d),
        BoxFormat::YoloXywh => (a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0),
    };
    if normalized {
        let size = transform.input_size as f64;
        x1 *= size;
        x2 *= size;
        y1 *= size;
        y2 *= size;
    }
    let (ox, oy) = (transform.offset_x as f64, transform.offset_y as f64);
    x1 = (x1 - ox) / transform.scale_x;
    x2 = (x2 - ox) / transform.scale_x;
    y1 = (y1 - oy) / transform.scale_y;
    y2 = (y2 - oy) / transform.scale_y;
    let left = round_clamp(x1, 0, transform.image_width)?;
    let top = round_clamp(y1, 0, transform.image_height)?;
    let right = round_clamp(x2, 0, transform.image_width)?;
    let bottom = round_clamp(y2, 0, transform.image_height)?;
    if right <= left || bottom <= top {
        return Ok(None);
    }
    Ok(Some((left, top, right, bottom)))
}

/// Detector thresholds used by `_rows_to_boxes`.
#[derive(Debug, Clone, PartialEq)]
pub struct RowFilter {
    pub confidence_threshold: f64,
    pub score_format: ScoreFormat,
    pub box_format: BoxFormat,
    /// Empty means every class is allowed.
    pub allowed_class_ids: Vec<i64>,
}

/// `CustomPhiRegionDetector._rows_to_boxes`: boxes and their scores.
pub fn rows_to_boxes(
    rows: &DetectionRows,
    transform: &InputTransform,
    filter: &RowFilter,
) -> ImagingResult<(Vec<PhiBox>, Vec<f64>)> {
    boxes_from_rows(&rows.data, rows.cols, transform, filter)
}

/// Filter a row-major matrix without copying numeric data.
pub fn boxes_from_rows(
    values: &[f32],
    cols: usize,
    transform: &InputTransform,
    filter: &RowFilter,
) -> ImagingResult<(Vec<PhiBox>, Vec<f64>)> {
    let mut boxes = Vec::new();
    let mut scores = Vec::new();
    if cols < 5 {
        return Ok((boxes, scores));
    }
    for row in values.chunks_exact(cols) {
        let &[a, b, c, d, _, ..] = row else {
            continue;
        };
        let (score, class_id) = score_row(row, filter.score_format);
        if score < filter.confidence_threshold {
            continue;
        }
        let class_id = i64::try_from(class_id).unwrap_or(i64::MAX);
        if !filter.allowed_class_ids.is_empty() && !filter.allowed_class_ids.contains(&class_id) {
            continue;
        }
        if let Some(bbox) = convert_box([a, b, c, d], transform, filter.box_format)? {
            boxes.push(bbox);
            scores.push(score);
        }
    }
    Ok((boxes, scores))
}

/// `cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold, nms_threshold)` on
/// integer rectangles: candidates with `float32(score) > score_threshold`,
/// stable-sorted by descending score, suppressed when the IoU (computed in
/// double, rounded to float) exceeds `nms_threshold`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn nms_boxes_xywh(
    boxes: &[(i64, i64, i64, i64)],
    scores: &[f64],
    score_threshold: f64,
    nms_threshold: f64,
) -> ImagingResult<Vec<usize>> {
    if boxes.len() != scores.len() {
        return Err(ImagingError::Shape(format!(
            "{} scores for {} boxes",
            scores.len(),
            boxes.len()
        )));
    }
    let scores32: Vec<f32> = scores.iter().map(|&s| s as f32).collect();
    let threshold32 = score_threshold as f32;
    let nms32 = nms_threshold as f32;
    let mut order: Vec<usize> = (0..boxes.len())
        .filter(|&i| scores32.get(i).is_some_and(|&s| s > threshold32))
        .collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (
            scores32.get(a).copied().unwrap_or(0.0),
            scores32.get(b).copied().unwrap_or(0.0),
        );
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    let overlap = |a: (i64, i64, i64, i64), b: (i64, i64, i64, i64)| -> f32 {
        let (aa, ab) = (a.2 * a.3, b.2 * b.3);
        let ix = (a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0);
        let iy = (a.1 + a.3).min(b.1 + b.3) - a.1.max(b.1);
        let inter = if ix > 0 && iy > 0 {
            (ix * iy) as f64
        } else {
            0.0
        };
        let distance = if aa + ab <= 0 {
            0.0
        } else {
            1.0 - inter / ((aa + ab) as f64 - inter)
        };
        1.0_f32 - distance as f32
    };
    let mut kept: Vec<usize> = Vec::new();
    for index in order {
        let Some(&candidate) = boxes.get(index) else {
            continue;
        };
        let keep = kept
            .iter()
            .filter_map(|&k| boxes.get(k))
            .all(|&other| overlap(candidate, other) <= nms32);
        if keep {
            kept.push(index);
        }
    }
    Ok(kept)
}

/// `_nms_boxes`: NMS on `(x1, y1, x2, y2)` boxes with score threshold 0.
pub fn nms_boxes(
    boxes: &[PhiBox],
    scores: &[f64],
    nms_threshold: f64,
) -> ImagingResult<Vec<PhiBox>> {
    let xywh: Vec<PhiBox> = boxes
        .iter()
        .map(|&(x1, y1, x2, y2)| {
            let overflow = || ImagingError::Box("PHI box coordinates overflow".into());
            Ok((
                x1,
                y1,
                x2.checked_sub(x1).ok_or_else(overflow)?,
                y2.checked_sub(y1).ok_or_else(overflow)?,
            ))
        })
        .collect::<ImagingResult<_>>()?;
    let keep = nms_boxes_xywh(&xywh, scores, 0.0, nms_threshold)?;
    Ok(keep
        .into_iter()
        .filter_map(|i| boxes.get(i).copied())
        .collect())
}

/// `_parse_class_ids`: comma-separated integers, blanks ignored.
pub fn parse_class_ids(value: &str) -> ImagingResult<Vec<i64>> {
    let mut ids: Vec<i64> = Vec::new();
    for part in value.split(',') {
        let part = crate::pyfloat::python_strip(part);
        if part.is_empty() {
            continue;
        }
        let id = crate::pyfloat::parse_python_int(part)?.ok_or_else(|| {
            ImagingError::Argument(format!("invalid literal for int() with base 10: {part:?}"))
        })?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform() -> InputTransform {
        input_transform(200, 100, 64, ResizeMode::Letterbox).unwrap()
    }

    #[test]
    fn letterbox_arithmetic() {
        let t = transform();
        assert_eq!(
            (t.resized_width, t.resized_height, t.offset_x, t.offset_y),
            (64, 32, 0, 16)
        );
        assert_eq!(t.scale_x, 0.32);
        let s = input_transform(200, 100, 64, ResizeMode::Stretch).unwrap();
        assert_eq!((s.scale_x, s.scale_y, s.offset_x), (0.32, 0.64, 0));
        assert!(input_transform(0, 1, 64, ResizeMode::Letterbox).is_err());
    }

    #[test]
    fn converts_pixel_and_normalized_boxes() {
        let t = transform();
        assert_eq!(
            convert_box([32.0, 32.0, 16.0, 8.0], &t, BoxFormat::YoloXywh),
            Ok(Some((75, 38, 125, 62)))
        );
        assert_eq!(
            convert_box([0.5, 0.5, 0.25, 0.125], &t, BoxFormat::YoloXywh),
            Ok(Some((75, 38, 125, 62)))
        );
        assert_eq!(
            convert_box([10.0, 10.0, 10.0, 30.0], &t, BoxFormat::Xyxy),
            Ok(None)
        );
        assert!(convert_box([f32::NAN, 1.0, 2.0, 3.0], &t, BoxFormat::Xyxy).is_err());
    }

    #[test]
    fn rows_and_scores() {
        let data = [1.0_f32, 2.0, 3.0, 4.0, 0.1, 0.7, 0.2];
        assert_eq!(
            score_row(&data, ScoreFormat::ClassScores),
            (f64::from(0.7_f32), 1)
        );
        let (s, c) = score_row(&data, ScoreFormat::Objectness);
        assert_eq!(c, 0);
        assert_eq!(s, f64::from(0.1_f32) * f64::from(0.7_f32));
        let shape = [1, 7, 300];
        let values = vec![0.0_f32; 2100];
        let rows = as_detection_rows(&[OutputTensor {
            shape: &shape,
            data: &values,
        }])
        .unwrap();
        assert_eq!((rows.rows, rows.cols), (300, 7));
        let bad = [2, 3];
        assert!(
            as_detection_rows(&[OutputTensor {
                shape: &bad,
                data: &values
            }])
            .is_err()
        );
    }

    #[test]
    fn nms_matches_opencv_semantics() {
        let boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)];
        assert_eq!(
            nms_boxes(&boxes, &[0.5, 0.9, 0.9], 0.3),
            Ok(vec![(1, 1, 11, 11), (50, 50, 60, 60)])
        );
        assert_eq!(
            nms_boxes(&boxes, &[0.0, 0.0, 0.1], 0.3),
            Ok(vec![(50, 50, 60, 60)])
        );
    }

    #[test]
    fn class_ids() {
        assert_eq!(parse_class_ids(" 2, 0,,2 "), Ok(vec![0, 2]));
        assert!(parse_class_ids("a").is_err());
    }
}

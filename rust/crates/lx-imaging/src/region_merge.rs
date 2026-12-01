//! `anonymization/sensitive_region_cropper.py` geometry: enclosing boxes,
//! recursive gap splitting, nearby-region merging and word-span matching.
//! spaCy/OCR detection and PDF drawing stay in Python.

use crate::pyfloat::python_split;

/// `(x1, y1, x2, y2)` (some helpers treat it as `(x, y, w, h)`, as in Python).
pub type RegionBox = (i64, i64, i64, i64);

/// `_enclosing_box`; `(0, 0, 0, 0)` for no boxes.
pub fn enclosing_box(boxes: &[RegionBox]) -> RegionBox {
    let Some(&first) = boxes.first() else {
        return (0, 0, 0, 0);
    };
    boxes.iter().fold(first, |acc, b| {
        (
            acc.0.min(b.0),
            acc.1.min(b.1),
            acc.2.max(b.2),
            acc.3.max(b.3),
        )
    })
}

/// `_create_bounding_box`: boxes are `(x, y, w, h)`.
pub fn create_bounding_box(boxes: &[RegionBox]) -> RegionBox {
    let corners: Vec<RegionBox> = boxes
        .iter()
        .map(|b| (b.0, b.1, b.0 + b.2, b.1 + b.3))
        .collect();
    enclosing_box(&corners)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitAxis {
    X,
    Y,
}

impl SplitAxis {
    const fn other(self) -> Self {
        match self {
            Self::X => Self::Y,
            Self::Y => Self::X,
        }
    }
}

/// `_create_bounding_boxes_recursive`: split at the largest gap above
/// `gap_threshold` (default `max(8, merge_distance // 2)`), alternating axes.
pub fn create_bounding_boxes_recursive(
    boxes: &[RegionBox],
    axis: SplitAxis,
    gap_threshold: Option<i64>,
    merge_distance: i64,
    depth: u32,
    max_depth: u32,
) -> Vec<RegionBox> {
    if boxes.is_empty() {
        return Vec::new();
    }
    if boxes.len() == 1 || depth >= max_depth {
        return vec![enclosing_box(boxes)];
    }
    let threshold = gap_threshold.unwrap_or_else(|| 8.max(merge_distance.div_euclid(2)));
    let mut sorted = boxes.to_vec();
    match axis {
        SplitAxis::X => sorted.sort_by_key(|b| (b.0, b.1)),
        SplitAxis::Y => sorted.sort_by_key(|b| (b.1, b.0)),
    }
    let mut split_index: Option<usize> = None;
    let mut max_gap = -1_i128;
    for (i, pair) in sorted.windows(2).enumerate() {
        let [a, b] = pair else { continue };
        let gap = match axis {
            SplitAxis::X => i128::from(b.0) - i128::from(a.2),
            SplitAxis::Y => i128::from(b.1) - i128::from(a.3),
        };
        if gap > i128::from(threshold) && gap > max_gap {
            max_gap = gap;
            split_index = Some(i);
        }
    }
    if let Some(i) = split_index {
        let (left, right) = sorted.split_at(i + 1);
        let next = axis.other();
        let mut out = create_bounding_boxes_recursive(
            left,
            next,
            Some(threshold),
            merge_distance,
            depth + 1,
            max_depth,
        );
        out.extend(create_bounding_boxes_recursive(
            right,
            next,
            Some(threshold),
            merge_distance,
            depth + 1,
            max_depth,
        ));
        return out;
    }
    if depth == 0 {
        // The Python code retries the *unsorted* input on the other axis.
        return create_bounding_boxes_recursive(
            boxes,
            axis.other(),
            Some(threshold),
            merge_distance,
            depth + 1,
            max_depth,
        );
    }
    vec![enclosing_box(boxes)]
}

/// `_regions_should_merge`.
pub fn regions_should_merge(a: RegionBox, b: RegionBox, merge_distance: i64) -> bool {
    let horizontal = 0.max(i128::from(a.0.max(b.0)) - i128::from(a.2.min(b.2)));
    let vertical = 0.max(i128::from(a.1.max(b.1)) - i128::from(a.3.min(b.3)));
    horizontal <= i128::from(merge_distance) || vertical <= i128::from(merge_distance)
}

/// `_merge_nearby_regions`: sort lexicographically, then merge runs.
pub fn merge_nearby_regions(regions: &[RegionBox], merge_distance: i64) -> Vec<RegionBox> {
    let mut sorted = regions.to_vec();
    sorted.sort_unstable();
    let Some((&first, rest)) = sorted.split_first() else {
        return Vec::new();
    };
    let mut merged = Vec::new();
    let mut current = first;
    for &next in rest {
        if regions_should_merge(current, next, merge_distance) {
            current = (
                current.0.min(next.0),
                current.1.min(next.1),
                current.2.max(next.2),
                current.3.max(next.3),
            );
        } else {
            merged.push(current);
            current = next;
        }
    }
    merged.push(current);
    merged
}

/// Python `str.lower()` (full Unicode lowercase mapping, including final sigma).
pub fn python_lower(text: &str) -> String {
    text.to_lowercase()
}

/// `_find_word_boxes_for_text_span` (the `start_pos`/`end_pos` parameters are
/// unused in Python too).
pub fn find_word_boxes_for_text_span(
    target_text: &str,
    word_boxes: &[(String, RegionBox)],
) -> Vec<RegionBox> {
    let lowered_target = python_lower(target_text);
    let target_words: Vec<&str> = python_split(&lowered_target).collect();
    let lowered: Vec<String> = word_boxes.iter().map(|(w, _)| python_lower(w)).collect();
    let mut matching: Vec<RegionBox> = Vec::new();
    for (i, ((_, bbox), word)) in word_boxes.iter().zip(&lowered).enumerate() {
        let Some(position) = target_words.iter().position(|t| t == word) else {
            continue;
        };
        matching.push(*bbox);
        let mut j = i + 1;
        let mut word_idx = position + 1;
        while let (Some(next), Some(target)) = (lowered.get(j), target_words.get(word_idx)) {
            if next != target {
                break;
            }
            if let Some((_, next_box)) = word_boxes.get(j) {
                matching.push(*next_box);
            }
            j += 1;
            word_idx += 1;
        }
        // `len(matching) >= len(target_words) / 2` with true division.
        if 2 * matching.len() >= target_words.len() {
            break;
        }
    }
    matching
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enclosing_and_xywh() {
        assert_eq!(enclosing_box(&[]), (0, 0, 0, 0));
        assert_eq!(
            enclosing_box(&[(5, 5, 10, 10), (0, 7, 8, 20)]),
            (0, 5, 10, 20)
        );
        assert_eq!(
            create_bounding_box(&[(5, 5, 10, 10), (0, 7, 8, 20)]),
            (0, 5, 15, 27)
        );
    }

    #[test]
    fn recursive_split_on_gaps() {
        let boxes = [(0, 0, 10, 10), (100, 0, 110, 10), (12, 0, 20, 10)];
        let out = create_bounding_boxes_recursive(&boxes, SplitAxis::X, None, 50, 0, 10);
        assert_eq!(out, vec![(0, 0, 20, 10), (100, 0, 110, 10)]);
        let stacked = [(0, 0, 10, 10), (0, 100, 10, 110)];
        assert_eq!(
            create_bounding_boxes_recursive(&stacked, SplitAxis::X, None, 50, 0, 10),
            vec![(0, 0, 10, 10), (0, 100, 10, 110)]
        );
    }

    #[test]
    fn merges_nearby() {
        let out = merge_nearby_regions(&[(200, 200, 210, 210), (0, 0, 10, 10), (20, 0, 30, 10)], 5);
        assert_eq!(out, vec![(0, 0, 30, 10), (200, 200, 210, 210)]);
        assert!(merge_nearby_regions(&[], 5).is_empty());
    }

    #[test]
    fn word_span_matching() {
        let words = vec![
            ("Patient:".to_owned(), (0, 0, 1, 1)),
            ("MAX".to_owned(), (1, 0, 2, 1)),
            ("Müller".to_owned(), (2, 0, 3, 1)),
            ("x".to_owned(), (3, 0, 4, 1)),
        ];
        assert_eq!(
            find_word_boxes_for_text_span("max MÜLLER", &words),
            vec![(1, 0, 2, 1), (2, 0, 3, 1)]
        );
        assert!(find_word_boxes_for_text_span("", &words).is_empty());
    }
}

//! FFmpeg frame-drop filter expressions
//! (port of `video_processing/ffmpeg_filters.py`).
//!
//! Filters are built only from validated integers and a validated rate, so no
//! caller text reaches the filter graph. Retained frames keep their decoded
//! timestamps; removed spans stay as gaps.

use std::fmt::Write as _;

use crate::error::{VideoError, VideoResult};

/// Default frame rate used by callers when probing fails.
pub const DEFAULT_FRAME_RATE: f64 = 30.0;
/// Above this many indices the video condition is compressed into ranges.
const INDIVIDUAL_INDEX_LIMIT: usize = 64;

/// The `select` and `aselect` expressions for one removal request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameDropFilters {
    /// Video `select` filter.
    pub video_filter: String,
    /// Audio `aselect` filter.
    pub audio_filter: String,
}

/// An inclusive run of consecutive frame indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRange {
    /// First index.
    pub start: u64,
    /// Last index (inclusive).
    pub end: u64,
}

/// Rejects a non-finite or non-positive frame rate.
pub fn validated_frame_rate(frame_rate: f64) -> VideoResult<f64> {
    if !frame_rate.is_finite() || frame_rate <= 0.0 {
        return Err(VideoError::validation(
            "frame_rate",
            format!(
                "frame_rate must be a positive finite value, got {}",
                python_float_repr(frame_rate)
            ),
        ));
    }
    Ok(frame_rate)
}

/// Sorted unique non-negative indices; any negative index is an error.
pub fn validated_frame_indices(indices: &[i64]) -> VideoResult<Vec<u64>> {
    let mut clean: Vec<i64> = indices.to_vec();
    clean.sort_unstable();
    clean.dedup();
    let invalid: Vec<i64> = clean.iter().copied().filter(|index| *index < 0).collect();
    if !invalid.is_empty() {
        return Err(VideoError::validation(
            "frames_to_remove",
            format!("frame indices must be non-negative, got {invalid:?}"),
        ));
    }
    Ok(clean
        .into_iter()
        .filter_map(|index| u64::try_from(index).ok())
        .collect())
}

/// Merges sorted unique indices into inclusive ranges.
fn ranges_of(clean: &[u64]) -> Vec<FrameRange> {
    let mut ranges = Vec::new();
    let mut iter = clean.iter().copied();
    let Some(first) = iter.next() else {
        return ranges;
    };
    let mut current = FrameRange {
        start: first,
        end: first,
    };
    for value in iter {
        if current.end.checked_add(1) == Some(value) {
            current.end = value;
        } else {
            ranges.push(current);
            current = FrameRange {
                start: value,
                end: value,
            };
        }
    }
    ranges.push(current);
    ranges
}

/// Python `frame_ranges`: inclusive runs of the validated indices.
pub fn frame_ranges(indices: &[i64]) -> VideoResult<Vec<FrameRange>> {
    Ok(ranges_of(&validated_frame_indices(indices)?))
}

/// Builds the frame-drop filters for `frames_to_remove` at `frame_rate`.
pub fn build_frame_drop_filters(
    frames_to_remove: &[i64],
    frame_rate: f64,
) -> VideoResult<FrameDropFilters> {
    let clean = validated_frame_indices(frames_to_remove)?;
    let fps = validated_frame_rate(frame_rate)?;
    if clean.is_empty() {
        return Ok(FrameDropFilters {
            video_filter: "select='1'".to_owned(),
            audio_filter: "aselect='1'".to_owned(),
        });
    }
    let ranges = ranges_of(&clean);
    let video_condition = frame_index_condition(&clean, &ranges);
    let audio_condition = frame_time_condition(&ranges, fps);
    Ok(FrameDropFilters {
        video_filter: format!("select='not({video_condition})'"),
        audio_filter: format!("aselect='not({audio_condition})'"),
    })
}

fn frame_index_condition(clean: &[u64], ranges: &[FrameRange]) -> String {
    let mut terms: Vec<String> = Vec::new();
    if clean.len() <= INDIVIDUAL_INDEX_LIMIT {
        terms.extend(clean.iter().map(|index| format!("eq(n\\,{index})")));
    } else {
        for range in ranges {
            if range.start == range.end {
                terms.push(format!("eq(n\\,{})", range.start));
            } else {
                terms.push(format!("between(n\\,{}\\,{})", range.start, range.end));
            }
        }
    }
    terms.join("+")
}

fn frame_time_condition(ranges: &[FrameRange], frame_rate: f64) -> String {
    let mut condition = String::new();
    for (position, range) in ranges.iter().enumerate() {
        if position > 0 {
            condition.push('+');
        }
        // Python divides int by float; u64 -> f64 is exact below 2^53 frames.
        #[allow(clippy::cast_precision_loss)]
        let start_seconds = format_seconds(range.start as f64 / frame_rate);
        #[allow(clippy::cast_precision_loss)]
        let end_seconds = format_seconds(range.end.saturating_add(1) as f64 / frame_rate);
        let _ = write!(condition, "between(t\\,{start_seconds}\\,{end_seconds})");
    }
    condition
}

/// Python `f"{value:.9f}".rstrip("0").rstrip(".")`, or `"0"` when empty.
pub fn format_seconds(value: f64) -> String {
    let formatted = format!("{value:.9}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Python `repr(float)` for the values that can appear in error messages.
fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        "nan".to_owned()
    } else if value.is_infinite() {
        if value > 0.0 { "inf" } else { "-inf" }.to_owned()
    } else if value == value.trunc() && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn empty_request_selects_everything() {
        let filters = build_frame_drop_filters(&[], 30.0).unwrap();
        assert_eq!(filters.video_filter, "select='1'");
        assert_eq!(filters.audio_filter, "aselect='1'");
    }

    #[test]
    fn small_request_lists_every_index_and_time_ranges() {
        let filters = build_frame_drop_filters(&[12, 10, 11, 10, 40], 30.0).unwrap();
        assert_eq!(
            filters.video_filter,
            "select='not(eq(n\\,10)+eq(n\\,11)+eq(n\\,12)+eq(n\\,40))'"
        );
        assert_eq!(
            filters.audio_filter,
            "aselect='not(between(t\\,0.333333333\\,0.433333333)+between(t\\,1.333333333\\,1.366666667))'"
        );
    }

    #[test]
    fn large_request_compresses_to_ranges() {
        let mut frames: Vec<i64> = (0..70).collect();
        frames.push(100);
        let filters = build_frame_drop_filters(&frames, 25.0).unwrap();
        assert_eq!(
            filters.video_filter,
            "select='not(between(n\\,0\\,69)+eq(n\\,100))'"
        );
        assert_eq!(
            filters.audio_filter,
            "aselect='not(between(t\\,0\\,2.8)+between(t\\,4\\,4.04))'"
        );
    }

    #[test]
    fn ntsc_rate_matches_python_formatting() {
        let filters = build_frame_drop_filters(&[0, 1], 30000.0 / 1001.0).unwrap();
        assert_eq!(
            filters.audio_filter,
            "aselect='not(between(t\\,0\\,0.066733333))'"
        );
    }

    #[test]
    fn format_seconds_rounds_ties_like_python() {
        // Python: f"{0.0009765625:.9f}" == "0.000976562" (exact binary tie).
        assert_eq!(format_seconds(0.0009765625), "0.000976562");
        assert_eq!(format_seconds(0.0), "0");
        assert_eq!(format_seconds(2.5e-10), "0");
        assert_eq!(format_seconds(1.0), "1");
        assert_eq!(format_seconds(1.0 / 30.0), "0.033333333");
    }

    #[test]
    fn rejects_invalid_input() {
        assert!(build_frame_drop_filters(&[-1, 2], 30.0).is_err());
        for rate in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(build_frame_drop_filters(&[1], rate).is_err(), "{rate}");
            assert!(build_frame_drop_filters(&[], rate).is_err(), "{rate}");
        }
    }

    #[test]
    fn error_messages_match_python() {
        let error = validated_frame_indices(&[3, -2, -1, -2]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid frames_to_remove: frame indices must be non-negative, got [-2, -1]"
        );
        let error = validated_frame_rate(0.0).unwrap_err();
        assert!(error.to_string().ends_with("got 0.0"), "{error}");
    }

    #[test]
    fn ranges_merge_contiguous_indices() {
        assert_eq!(
            frame_ranges(&[5, 1, 2, 3, 7, 8]).unwrap(),
            vec![
                FrameRange { start: 1, end: 3 },
                FrameRange { start: 5, end: 5 },
                FrameRange { start: 7, end: 8 },
            ]
        );
        assert!(frame_ranges(&[]).unwrap().is_empty());
    }
}

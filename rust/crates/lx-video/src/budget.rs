//! Exhaustive frame-analysis budget arithmetic
//! (port of `video_processing/analysis_budget.py`).
//!
//! The decision is returned as a value; raising `FrameAnalysisBudgetExceeded`
//! and the structured warning log stay in the Python facade.

use std::collections::{BTreeSet, VecDeque};

use crate::error::{VideoError, VideoResult};

/// Default exhaustive-analysis budget in seconds.
pub const DEFAULT_MAX_ANALYSIS_SECONDS: f64 = 3600.0;
/// Minimum inspected frames before throughput is projected.
pub const PROJECTION_MIN_FRAMES: i64 = 32;
/// Minimum elapsed seconds before throughput is projected.
pub const PROJECTION_MIN_SECONDS: f64 = 30.0;
/// Default number of interval-subdivision probes.
pub const DEFAULT_MAXIMUM_PROBES: i64 = 128;

/// Interval-subdivision probe positions in `0..total_frames`.
///
/// The decoder consumes these in source order; the probes cannot prove the
/// absence of an overlay in an uninspected frame.
pub fn metadata_probe_frames(total_frames: i64, maximum_probes: i64) -> VideoResult<BTreeSet<i64>> {
    if total_frames <= 0 || maximum_probes < 2 {
        return Err(VideoError::validation(
            "metadata_probe_frames",
            "Metadata probes require frames and at least two probes",
        ));
    }
    let maximum = usize::try_from(maximum_probes).unwrap_or(usize::MAX);
    let last = total_frames - 1;
    let mut probes = BTreeSet::from([0, last]);
    let mut intervals = VecDeque::from([(0_i64, last)]);
    while probes.len() < maximum {
        let Some((start, end)) = intervals.pop_front() else {
            break;
        };
        // start and end are non-negative and below i64::MAX, so this cannot overflow.
        let middle = start + (end - start) / 2;
        if middle == start || middle == end {
            continue;
        }
        probes.insert(middle);
        intervals.push_back((start, middle));
        intervals.push_back((middle, end));
    }
    Ok(probes)
}

/// Rejects a non-finite or non-positive budget.
pub fn validate_analysis_budget(maximum_seconds: f64) -> VideoResult<()> {
    if !maximum_seconds.is_finite() || maximum_seconds <= 0.0 {
        return Err(VideoError::validation(
            "maximum_seconds",
            "Frame analysis time budget must be finite and positive",
        ));
    }
    Ok(())
}

/// Validated analysis progress.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalysisProgress {
    /// Declared source frame count (> 0).
    pub total_frames: i64,
    /// Frames inspected so far (0..=total_frames).
    pub completed_frames: i64,
    /// Elapsed analysis seconds (finite, >= 0).
    pub elapsed_seconds: f64,
    /// Finite, positive budget in seconds.
    pub maximum_seconds: f64,
}

/// Why the budget was exceeded; the strings are the Python `reason` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetExceededReason {
    /// Elapsed time reached the budget.
    DeadlineExceeded,
    /// Measured throughput projects past the budget.
    ProjectedDeadlineExceeded,
}

impl BudgetExceededReason {
    /// The Python reason string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::ProjectedDeadlineExceeded => "projected_deadline_exceeded",
        }
    }
}

/// Outcome of one budget check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BudgetDecision {
    /// Analysis may continue.
    Continue,
    /// Analysis must stop; the facade raises `FrameAnalysisBudgetExceeded`.
    Exceeded {
        /// The reason string.
        reason: BudgetExceededReason,
        /// Projected total seconds, when at least one frame completed.
        projected_seconds: Option<f64>,
    },
}

/// Checks elapsed time and measured whole-analysis throughput.
pub fn check_analysis_budget(
    progress: AnalysisProgress,
    project_completion: bool,
) -> VideoResult<BudgetDecision> {
    validate_analysis_budget(progress.maximum_seconds)?;
    let AnalysisProgress {
        total_frames,
        completed_frames,
        elapsed_seconds,
        maximum_seconds,
    } = progress;
    if total_frames <= 0
        || !(0..=total_frames).contains(&completed_frames)
        || !elapsed_seconds.is_finite()
        || elapsed_seconds < 0.0
    {
        return Err(VideoError::validation(
            "progress",
            "Invalid frame analysis progress",
        ));
    }

    // Python: elapsed * (total / completed) with true division of ints.
    #[allow(clippy::cast_precision_loss)]
    let projected_seconds = (completed_frames != 0)
        .then(|| elapsed_seconds * (total_frames as f64 / completed_frames as f64));

    let reason = if elapsed_seconds >= maximum_seconds {
        Some(BudgetExceededReason::DeadlineExceeded)
    } else if project_completion
        && completed_frames >= PROJECTION_MIN_FRAMES
        && elapsed_seconds >= PROJECTION_MIN_SECONDS
        && projected_seconds.is_some_and(|projected| projected > maximum_seconds)
    {
        Some(BudgetExceededReason::ProjectedDeadlineExceeded)
    } else {
        None
    };
    Ok(match reason {
        None => BudgetDecision::Continue,
        Some(reason) => BudgetDecision::Exceeded {
            reason,
            projected_seconds,
        },
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn progress(total: i64, completed: i64, elapsed: f64, maximum: f64) -> AnalysisProgress {
        AnalysisProgress {
            total_frames: total,
            completed_frames: completed,
            elapsed_seconds: elapsed,
            maximum_seconds: maximum,
        }
    }

    #[test]
    fn probes_match_python_goldens() {
        let cases: [(i64, i64, &[i64]); 6] = [
            (1, 128, &[0]),
            (2, 2, &[0, 1]),
            (5, 3, &[0, 2, 4]),
            (10, 4, &[0, 2, 4, 9]),
            (10, 128, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            (100, 5, &[0, 24, 49, 74, 99]),
        ];
        for (total, maximum, expected) in cases {
            let probes = metadata_probe_frames(total, maximum).unwrap();
            assert_eq!(
                probes.into_iter().collect::<Vec<_>>(),
                expected,
                "{total} {maximum}"
            );
        }
    }

    #[test]
    fn probes_never_exceed_maximum_and_cover_ends() {
        let probes = metadata_probe_frames(100_000, 128).unwrap();
        assert_eq!(probes.len(), 128);
        assert!(probes.contains(&0) && probes.contains(&99_999));
    }

    #[test]
    fn probes_reject_invalid_input() {
        for (total, maximum) in [(0, 128), (-1, 128), (5, 1), (5, -3)] {
            assert!(matches!(
                metadata_probe_frames(total, maximum),
                Err(VideoError::Validation { .. })
            ));
        }
    }

    #[test]
    fn budget_decisions_match_python() {
        let continue_cases = [
            progress(100, 10, 10.0, 60.0),
            progress(1000, 31, 90.0, 100.0),
            progress(1000, 32, 29.0, 100.0),
            progress(100, 100, 59.9, 60.0),
        ];
        for case in continue_cases {
            assert_eq!(
                check_analysis_budget(case, true).unwrap(),
                BudgetDecision::Continue
            );
        }
        assert_eq!(
            check_analysis_budget(progress(1000, 32, 30.0, 100.0), true).unwrap(),
            BudgetDecision::Exceeded {
                reason: BudgetExceededReason::ProjectedDeadlineExceeded,
                projected_seconds: Some(937.5),
            }
        );
        assert_eq!(
            check_analysis_budget(progress(1000, 32, 30.0, 100.0), false).unwrap(),
            BudgetDecision::Continue
        );
        assert_eq!(
            check_analysis_budget(progress(10, 0, 60.0, 60.0), true).unwrap(),
            BudgetDecision::Exceeded {
                reason: BudgetExceededReason::DeadlineExceeded,
                projected_seconds: None,
            }
        );
    }

    #[test]
    fn budget_rejects_invalid_progress() {
        for case in [
            progress(0, 0, 1.0, 10.0),
            progress(10, 11, 1.0, 10.0),
            progress(10, -1, 1.0, 10.0),
            progress(10, 1, -1.0, 10.0),
            progress(10, 1, f64::NAN, 10.0),
            progress(10, 1, f64::INFINITY, 10.0),
            progress(10, 1, 1.0, 0.0),
            progress(10, 1, 1.0, f64::NAN),
            progress(10, 1, 1.0, f64::INFINITY),
            progress(10, 1, 1.0, -1.0),
        ] {
            assert!(check_analysis_budget(case, true).is_err(), "{case:?}");
        }
    }
}

"""Fail closed when exhaustive analysis cannot meet its bounded time budget.

The arithmetic runs in the native video crate; this facade owns the
structured warning and the exception.
"""

import json
import logging

from lx_anonymizer._native import native

logger = logging.getLogger(__name__)
DEFAULT_MAX_ANALYSIS_SECONDS = 3600.0
PROJECTION_MIN_FRAMES = 32
PROJECTION_MIN_SECONDS = 30.0


class FrameAnalysisBudgetExceeded(TimeoutError):
    """The invocation cannot complete exhaustive coverage within its budget."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Exhaustive frame analysis time budget: {reason}")


def metadata_probe_frames(total_frames: int, maximum_probes: int = 128) -> set[int]:
    """Spread probes through interval subdivision, without assuming monotonic text.

    The decoder consumes these positions in source order. These probes cannot
    prove absence of an overlay in an uninspected frame.
    """
    return set(native.video_metadata_probe_frames(total_frames, maximum_probes))


def validate_analysis_budget(maximum_seconds: float) -> None:
    native.video_validate_analysis_budget(maximum_seconds)


def check_analysis_budget(
    *,
    total_frames: int,
    completed_frames: int,
    elapsed_seconds: float,
    maximum_seconds: float,
    project_completion: bool = True,
) -> None:
    """Check elapsed time and measured whole-analysis throughput, never skip frames.

    The estimate intentionally includes decoding and metadata extraction. It is
    an admission guard, not a claim of future throughput or clinical recall.
    """
    decision = native.video_check_analysis_budget(
        total_frames,
        completed_frames,
        elapsed_seconds,
        maximum_seconds,
        project_completion,
    )
    if decision is None:
        return
    reason, projected_seconds = decision
    logger.warning(
        json.dumps(
            {
                "event": "frame_analysis.budget_exceeded",
                "reason": reason,
                "total_frames": total_frames,
                "completed_frames": completed_frames,
                "elapsed_seconds": elapsed_seconds,
                "maximum_seconds": maximum_seconds,
                "projected_seconds": projected_seconds,
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
    raise FrameAnalysisBudgetExceeded(reason)

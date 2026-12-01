"""FFmpeg frame-drop filter facades over the native video crate.

Retained frames and samples keep their decoded timestamps; removed spans stay
as gaps. Recorded presentation timestamps are matched against external clocks
downstream, so the filters never re-time later frames.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from lx_anonymizer._native import native

DEFAULT_FRAME_RATE = 30.0


@dataclass(frozen=True)
class FrameDropFilters:
    video_filter: str
    audio_filter: str


def build_frame_drop_filters(
    frames_to_remove: Sequence[int],
    frame_rate: float,
) -> FrameDropFilters:
    """Video ``select`` by frame index and audio ``aselect`` by time range."""
    video_filter, audio_filter = native.video_build_frame_drop_filters(
        list(frames_to_remove), frame_rate
    )
    return FrameDropFilters(video_filter=video_filter, audio_filter=audio_filter)


def frame_ranges(indices: Sequence[int]) -> list[tuple[int, int]]:
    return native.video_frame_ranges(list(indices))


def validated_frame_rate(frame_rate: float) -> float:
    return native.video_validated_frame_rate(frame_rate)

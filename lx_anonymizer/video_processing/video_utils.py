"""FFprobe facades (endoreg-db imports this module).

Parsing of the untrusted FFprobe output and the probes themselves run in the
native video crate; see ``media_process`` for process ownership.
"""

import logging
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from lx_dtypes.models.contracts.video_format import VideoFormatInfo

from lx_anonymizer._lx_anonymizer_native import (
    NativeProcessError,
    NativeValidationError,
)
from lx_anonymizer._native import native
from lx_anonymizer.video_processing.media_process import run_media_command

logger = logging.getLogger(__name__)

DEFAULT_FFPROBE_TIMEOUT_SECONDS = 10.0
DEFAULT_VIDEO_FRAME_RATE = 30.0

UNKNOWN_VIDEO_FORMAT = VideoFormatInfo()


def can_use_stream_copy(
    video_stream: Mapping[str, object], audio_streams: Sequence[Mapping[str, object]]
) -> bool:
    """Determine if FFmpeg -c copy is viable based on codecs and pixel formats."""
    return native.video_can_use_stream_copy(
        str(video_stream.get("codec_name", "")),
        str(video_stream.get("pix_fmt", "")),
        [str(stream.get("codec_name", "")) for stream in audio_streams],
    )


def detect_video_format(
    video_path: Path,
    *,
    timeout_seconds: float = DEFAULT_FFPROBE_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Analyze video format using ffprobe.

    A failed probe or malformed output is the named, logged unknown-format
    result (``UNKNOWN_VIDEO_FORMAT``), which callers treat as unprobeable.
    """
    try:
        stdout = run_media_command(
            native.video_ffprobe_argv("format", video_path), timeout_seconds
        )
        codec, pixel_format, width, height, has_audio, container, can_copy = (
            native.video_parse_format(stdout)
        )
    except (NativeProcessError, NativeValidationError) as error:
        logger.warning("Metadata probe failed for %s: %s", video_path, error)
        return UNKNOWN_VIDEO_FORMAT.model_dump()
    return VideoFormatInfo(
        video_codec=codec,
        pixel_format=pixel_format,
        width=width,
        height=height,
        has_audio=has_audio,
        container=container,
        can_stream_copy=can_copy,
    ).model_dump()


def _named_default_rate(default_frame_rate: float) -> float:
    if math.isfinite(default_frame_rate) and default_frame_rate > 0:
        return default_frame_rate
    return DEFAULT_VIDEO_FRAME_RATE


def detect_video_frame_rate(
    video_path: Path,
    *,
    timeout_seconds: float = DEFAULT_FFPROBE_TIMEOUT_SECONDS,
    default_frame_rate: float = DEFAULT_VIDEO_FRAME_RATE,
) -> float:
    """Return the first video stream's frame rate, falling back to 30 fps."""
    fallback = _named_default_rate(default_frame_rate)
    try:
        stdout = run_media_command(
            native.video_ffprobe_argv("frame_rate", video_path), timeout_seconds
        )
        rate = native.video_parse_frame_rate_document(stdout)
    except (NativeProcessError, NativeValidationError) as error:
        logger.warning("Frame-rate probe failed for %s: %s", video_path, error)
        return fallback
    return fallback if rate is None else rate


def detect_video_time_base(
    video_path: Path,
    *,
    timeout_seconds: float = DEFAULT_FFPROBE_TIMEOUT_SECONDS,
) -> Fraction:
    """Return the first video stream's time base; there is no fallback because
    timestamp-preserving encodes cannot guess it."""
    stdout = run_media_command(
        native.video_ffprobe_argv("time_base", video_path), timeout_seconds
    )
    numerator, denominator = native.video_parse_time_base(
        stdout.decode("utf-8", errors="strict")
    )
    return Fraction(numerator, denominator)


def timestamp_preserving_output_args(video_path: Path) -> list[str]:
    """Output options keeping every retained frame's decoded timestamp and the
    source time base; combine with ``-copyts`` before the input.

    When the time base is unavailable or cannot be stored as an MP4 track
    timescale, the timescale is left to the muxer and a warning is logged:
    removal still succeeds, and the host verifies stored timestamps.
    """
    try:
        time_base = detect_video_time_base(video_path)
    except (NativeProcessError, ValueError) as exc:
        logger.warning(
            "Time base unavailable for %s; MP4 timescale not pinned: %s",
            video_path,
            exc,
        )
        return native.video_timestamp_args(False, 0, 1)
    if time_base.numerator != 1:
        logger.warning(
            "Time base %s of %s cannot be stored as an MP4 track timescale; "
            "timestamps may be rounded",
            time_base,
            video_path,
        )
    return native.video_timestamp_args(
        True, time_base.numerator, time_base.denominator
    )


def parse_frame_rate(value: object) -> float | None:
    """Parse ffprobe frame-rate values such as '30000/1001' or '30'."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return native.video_parse_frame_rate_text(value)
    if isinstance(value, int | float):
        try:
            rate = float(value)
        except OverflowError:
            return None
        return rate if math.isfinite(rate) and rate > 0 else None
    return None

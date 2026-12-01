"""FFmpeg operations for masking, frame removal, pixel-format conversion and
stream copying.

Commands are built by the native video crate and run under one
``VideoAttemptResources`` per call (``media_process``). Every method returns
``True`` for a committed, non-empty candidate or raises; a failure never
leaves a partial candidate behind.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

from lx_dtypes.models.contracts.video_processing import VideoMaskConfig

from lx_anonymizer._lx_anonymizer_native import NativeProcessError
from lx_anonymizer._native import native
from lx_anonymizer.video_processing import video_utils
from lx_anonymizer.video_processing.ffmpeg_filters import build_frame_drop_filters
from lx_anonymizer.video_processing.media_process import (
    encode_candidate,
    run_media_command,
    video_attempt,
)
from lx_anonymizer.video_processing.video_encoder import VideoEncoder

logger = logging.getLogger(__name__)

ENCODE_TIMEOUT_SECONDS = 3600.0
EXTRACT_FRAMES_TIMEOUT_SECONDS = 3600.0
_REENCODE_PIXEL_FORMAT_TAGS = ("10le", "422")


class VideoProcessor:
    """Encapsulates FFmpeg operations for masking, frame removal,
    pixel format conversion, and stream copying."""

    def __init__(self, encoder_component: VideoEncoder):
        self.encoder = encoder_component

    def _encode(self, argv: list[str], output_video: Path, purpose: str) -> bool:
        with video_attempt(output_video, purpose) as attempt:
            output = attempt.claim_output(output_video, False)
            encode_candidate(attempt, output, argv, ENCODE_TIMEOUT_SECONDS, None)
        return True

    def stream_copy_video(
        self,
        input_video: Path,
        output_video: Path,
        format_info: Mapping[str, object] | None = None,
    ) -> bool:
        """Determines the fastest way to save the video (Copy vs Fast Re-encode)."""
        if format_info is None:
            format_info = video_utils.detect_video_format(input_video)

        if bool(format_info.get("can_stream_copy", False)):
            logger.info("Performing pure stream copy (ultra-fast)")
            argv = native.video_copy_argv("copy", input_video, output_video)
            return self._encode(argv, output_video, "stream-copy")

        pixel_format = str(format_info.get("pixel_format", "unknown"))
        if any(tag in pixel_format for tag in _REENCODE_PIXEL_FORMAT_TAGS):
            return self._stream_copy_with_pixel_conversion(input_video, output_video)

        logger.info(
            "Re-encoding video using %s", self.encoder.preferred_encoder["type"]
        )
        argv = native.video_reencode_argv(
            input_video, self.encoder.build_encoder_cmd("fast"), output_video
        )
        return self._encode(argv, output_video, "reencode")

    def _stream_copy_with_pixel_conversion(
        self,
        input_video: Path,
        output_video: Path,
        target_pixel_format: str = "yuv420p",
    ) -> bool:
        """Pixel-format normalization; NVENC failure uses the named CPU fallback."""
        argv = native.video_pixel_conversion_argv(
            input_video,
            output_video,
            target_pixel_format,
            self.encoder.build_encoder_cmd("balanced"),
        )
        try:
            return self._encode(argv, output_video, "pixel-convert")
        except NativeProcessError:
            if self.encoder.preferred_encoder["type"] != "nvenc":
                raise
            logger.warning("NVENC conversion failed; named CPU fallback conversion")
        fallback = native.video_pixel_conversion_argv(
            input_video, output_video, target_pixel_format, []
        )
        return self._encode(fallback, output_video, "pixel-convert-cpu")

    def mask_video(
        self,
        input_video: Path,
        mask_config: Mapping[str, object],
        output_video: Path,
    ) -> bool:
        """Apply black mask outside ROI region."""
        mask = VideoMaskConfig.model_validate(mask_config)
        video_filter = native.video_processor_mask_filter(
            (
                mask.x,
                mask.y,
                mask.width,
                mask.height,
                mask.image_width,
                mask.image_height,
            )
        )
        if video_filter is None:
            return self.stream_copy_video(input_video, output_video)
        argv = native.video_processor_mask_argv(
            input_video,
            video_filter,
            self.encoder.build_encoder_cmd("balanced"),
            output_video,
        )
        logger.debug("Masking ffmpeg command: %s", " ".join(argv))
        return self._encode(argv, output_video, "mask")

    def frame_removal(
        self, input_video: Path, frames_to_remove: list[int], output_video: Path
    ) -> bool:
        """Remove specified frames from the video without dumping all frames to disk."""
        return self.remove_frames_streaming(input_video, frames_to_remove, output_video)

    def extract_frames(
        self, video_path: Path, output_dir: Path, fps: int = 1
    ) -> list[Path]:
        """Dumps high-quality PNGs for OCR processing."""
        output_dir.mkdir(parents=True, exist_ok=True)
        run_media_command(
            native.video_extract_frames_argv(video_path, output_dir, fps),
            EXTRACT_FRAMES_TIMEOUT_SECONDS,
        )
        return sorted(output_dir.glob("frame_*.png"))

    def remove_frames_streaming(
        self, input_video: Path, frames: list[int], output_video: Path
    ) -> bool:
        """Remove specific frames in one FFmpeg process."""
        if not frames:
            return self.stream_copy_video(input_video, output_video)

        frame_rate = video_utils.detect_video_frame_rate(input_video)
        filters = build_frame_drop_filters(frames, frame_rate)
        argv = native.video_processor_remove_frames_argv(
            input_video,
            filters.video_filter,
            self.encoder.build_encoder_cmd("balanced"),
            video_utils.timestamp_preserving_output_args(input_video),
            output_video,
        )
        logger.debug("Frame-removal ffmpeg command: %s", " ".join(argv))
        return self._encode(argv, output_video, "remove-frames")

"""Video half of ``FrameCleaner``: decoding for OCR and frame removal.

``_iter_video`` decodes with OpenCV for the analysis loop. Frame removal is a
thin facade: the native video crate builds the commands and one
``VideoAttemptResources`` per call owns the FFmpeg process group, the filter
script and the candidate. With ``VideoExecutionHooks`` the host executes the
library-built command. Failures raise and remove the partial candidate.
"""

import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from subprocess import CalledProcessError
from typing import Optional, Protocol, cast

import cv2
import numpy as np
from lx_dtypes.models.contracts.video_processing import VideoEncoderConfig
from lx_dtypes.models.meta.VideoMeta import FrameRemovalPlan, VideoRoiBox

from lx_anonymizer._lx_anonymizer_native import (
    NativeProcessError,
    VideoAttemptResources,
)
from lx_anonymizer._native import native
from lx_anonymizer.config import settings
from lx_anonymizer.runtime_types import VideoExecutionHooks
from lx_anonymizer.utils.roi_normalization import normalize_roi_keys
from lx_anonymizer.video_processing import video_utils
from lx_anonymizer.video_processing.ffmpeg_filters import (
    build_frame_drop_filters,
)
from lx_anonymizer.video_processing.ffmpeg_filters import (
    frame_ranges as build_frame_ranges,
)
from lx_anonymizer.video_processing.media_process import (
    encode_candidate,
    video_attempt,
)
from lx_anonymizer.video_processing.video_encoder import VideoEncoder
from lx_anonymizer.video_processing.video_processor import VideoProcessor

logger = logging.getLogger(__name__)


class _VideoCaptureProtocol(Protocol):
    def isOpened(self) -> bool: ...

    def set(self, prop_id: int, value: float) -> bool: ...

    def get(self, prop_id: int) -> float: ...

    def read(self) -> tuple[bool, np.ndarray]: ...

    def release(self) -> None: ...


class FrameCleanerVideoMixin:
    execution_hooks: VideoExecutionHooks | None = None
    video_encoder: VideoEncoder
    video_processor: VideoProcessor
    preferred_encoder: VideoEncoderConfig
    build_encoder_cmd: Callable[..., list[str]]

    def _target_sample_count(self, total_frames: int) -> int:
        raise NotImplementedError

    def _analyzes_every_frame(self) -> bool:
        return False

    def remove_frames_from_video_streaming(
        self,
        original_video: Path,
        frames_to_remove: list[int],
        output_video: Path,
        total_frames: Optional[int] = None,
        use_named_pipe: bool = True,
    ) -> bool:
        """Remove frames into an attempt-owned candidate; ``True`` or raise.

        The whole phase is bounded by the plan's FFmpeg timeout. When the
        primary encode fails, the named, logged CPU fallback reruns with the
        same frame-drop filter in the remaining time.
        """
        if self.execution_hooks is not None and not frames_to_remove:
            raise ValueError("Frame removal requires at least one selected frame")
        plan = self._build_frame_removal_plan(
            original_video=original_video,
            frames_to_remove=frames_to_remove,
            output_video=output_video,
            total_frames=total_frames,
            use_named_pipe=use_named_pipe,
        )
        if not plan.frames_to_remove:
            logger.info("No frames to remove, using stream copy")
            return self.video_processor.stream_copy_video(
                plan.original_video, plan.output_video
            )
        if plan.should_use_named_pipe:
            logger.debug("Named-pipe frame removal requested; using one owned encoder")

        logger.info(
            "Removing %d frames using streaming method", len(plan.frames_to_remove)
        )
        started = time.monotonic()
        frame_rate = video_utils.detect_video_frame_rate(plan.original_video)
        video_filter = build_frame_drop_filters(
            plan.frames_to_remove, frame_rate
        ).video_filter
        timestamp_args = video_utils.timestamp_preserving_output_args(
            plan.original_video
        )
        with video_attempt(plan.output_video, "remove-frames") as attempt:
            filter_kind, filter_value = self._filter_argument(attempt, video_filter)
            output = attempt.claim_output(plan.output_video, False)
            primary = native.video_frame_removal_argv(
                filter_kind,
                filter_value,
                plan.original_video,
                self.build_encoder_cmd("balanced"),
                timestamp_args,
                plan.output_video,
                False,
            )
            logger.info(
                "Direct frame removal processing using %s", self.preferred_encoder.type
            )
            try:
                encode_candidate(
                    attempt, output, primary, plan.ffmpeg_timeout, self.execution_hooks
                )
                return True
            except (NativeProcessError, CalledProcessError) as error:
                remaining = plan.ffmpeg_timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise
                logger.warning(
                    "Frame removal failed (%s); named CPU fallback without audio",
                    type(error).__name__,
                )
            attempt.discard_output(output)
            output = attempt.claim_output(plan.output_video, False)
            fallback = native.video_frame_removal_argv(
                filter_kind,
                filter_value,
                plan.original_video,
                self.build_encoder_cmd("fast", fallback=True),
                timestamp_args,
                plan.output_video,
                True,
            )
            encode_candidate(attempt, output, fallback, remaining, self.execution_hooks)
            logger.info("Successfully removed frames without audio using CPU fallback")
        return True

    @staticmethod
    def _filter_argument(
        attempt: VideoAttemptResources, video_filter: str
    ) -> tuple[str, str]:
        if native.video_needs_filter_script(video_filter):
            return "script", attempt.write_filter_script(video_filter)
        return "inline", video_filter

    @staticmethod
    def _build_frame_removal_plan(
        *,
        original_video: Path,
        frames_to_remove: list[int],
        output_video: Path,
        total_frames: Optional[int],
        use_named_pipe: bool,
    ) -> FrameRemovalPlan:
        return FrameRemovalPlan(
            original_video=original_video,
            frames_to_remove=frames_to_remove,
            output_video=output_video,
            total_frames=total_frames,
            use_named_pipe=use_named_pipe,
            ffmpeg_timeout=native.video_frame_removal_timeout_seconds(
                int(settings.LLM_TIMEOUT)
            ),
        )

    def _iter_video(
        self, video_path: Path, total_frames: int
    ) -> Iterator[tuple[int, np.ndarray, int]]:
        cap = cast(_VideoCaptureProtocol, cv2.VideoCapture(str(video_path)))
        try:
            if not cap.isOpened():
                raise RuntimeError("Cannot open video for frame analysis")
            exhaustive = self._analyzes_every_frame()
            if exhaustive and total_frames <= 0:
                raise ValueError(
                    "Exhaustive analysis requires a positive source frame count"
                )
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            target_samples = self._target_sample_count(total_frames) or 1
            calculated_skip = (
                math.ceil(total_frames / target_samples) if total_frames else 1
            )
            skip = 1 if exhaustive else max(5, min(calculated_skip, int(fps * 2)))
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                # Yield decoded BGR: colour drives sticker detection, and exhaustive
                # OCR and duplicate detection need the source pixels.
                if exhaustive:
                    yield idx, bgr, 1
                elif idx % skip == 0:
                    yield idx, bgr, skip
                idx += 1
            if exhaustive and idx != total_frames:
                raise RuntimeError(
                    f"Incomplete video analysis: decoded {idx} of {total_frames} expected frames"
                )
        finally:
            cap.release()

    @staticmethod
    def _frame_ranges(indices: list[int]) -> list[tuple[int, int]]:
        return build_frame_ranges(indices)

    def _validate_roi(self, roi: Mapping[str, object]) -> bool:
        if not isinstance(roi, dict):
            return False

        normalized = normalize_roi_keys(roi)
        if not normalized:
            return False

        try:
            roi_box = VideoRoiBox.model_validate(normalized)
        except (TypeError, ValueError) as error:
            logger.warning("ROI contains invalid values: %s, error: %s", roi, error)
            return False

        validity = native.video_validate_roi_bounds(
            roi_box.x, roi_box.y, roi_box.width, roi_box.height
        )
        if validity != "valid":
            logger.warning("ROI rejected (%s): %s", validity, roi)
            return False
        return True

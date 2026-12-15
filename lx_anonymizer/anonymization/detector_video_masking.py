from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Callable

import cv2
from PIL import Image

from lx_anonymizer.runtime_types import Box as Box
from lx_anonymizer._native import native
from lx_anonymizer.runtime_types import VideoExecutionHooks
from lx_anonymizer.setup.custom_logger import logger
from lx_anonymizer.text_detection.phi_region_detector import (
    detect_phi_regions_from_settings,
)
from lx_anonymizer.video_processing.media_process import (
    encode_candidate,
    video_attempt,
)

FINALIZE_TIMEOUT_SECONDS = 300.0

RegionDetector = Callable[[Image.Image], list[Box]]


@dataclass(frozen=True)
class DetectorVideoMaskingSummary:
    frames_processed: int
    frames_with_redactions: int
    redactions_applied: int
    output_path: str
    strategy: str = "detector_assisted"
    review_required: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class DetectorVideoMasker:
    """Apply configured PHI-detector regions to every decoded video frame."""

    def __init__(
        self,
        detector: RegionDetector | None = None,
        *,
        execution_hooks: VideoExecutionHooks | None = None,
    ) -> None:
        self._detector = detector or detect_phi_regions_from_settings
        self._execution_hooks = execution_hooks

    def mask_video(
        self, input_video: Path, output_video: Path
    ) -> DetectorVideoMaskingSummary:
        input_video = input_video.expanduser().resolve()
        output_video = output_video.expanduser().resolve()
        if not input_video.is_file():
            raise FileNotFoundError(f"Input video not found: {input_video}")

        output_video.parent.mkdir(parents=True, exist_ok=True)
        observation = (
            self._execution_hooks.observe_decoded_frames(input_video, output_video)
            if self._execution_hooks is not None
            else nullcontext(None)
        )
        with (
            observation as observe_frame,
            video_attempt(output_video, "detector-mask") as attempt,
        ):
            # The attempt owns the decoder-written intermediate; the remux into
            # the candidate is owned by `_finalize_video_only`.
            video_only = Path(attempt.temp_path()) / "masked-video.mp4"
            summary = self._mask_frames(input_video, video_only, observe_frame)
            self._finalize_video_only(video_only, output_video)
            if not output_video.is_file() or output_video.stat().st_size <= 0:
                raise RuntimeError("Detector-assisted video output is missing or empty")
        return DetectorVideoMaskingSummary(
            frames_processed=summary.frames_processed,
            frames_with_redactions=summary.frames_with_redactions,
            redactions_applied=summary.redactions_applied,
            output_path=str(output_video),
        )

    def _mask_frames(
        self,
        input_video: Path,
        video_only_output: Path,
        observe_frame: Callable[[int], None] | None = None,
    ) -> DetectorVideoMaskingSummary:
        capture = cv2.VideoCapture(str(input_video))
        if not capture.isOpened():
            raise RuntimeError(f"Could not decode input video: {input_video}")

        expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))  # pyright: ignore[reportUnknownMemberType]
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))  # pyright: ignore[reportUnknownMemberType]
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))  # pyright: ignore[reportUnknownMemberType]
        fps = float(capture.get(cv2.CAP_PROP_FPS))  # pyright: ignore[reportUnknownMemberType]
        if width <= 0 or height <= 0 or fps <= 0:
            capture.release()
            raise RuntimeError("Input video has invalid dimensions or frame rate")

        writer = cv2.VideoWriter(
            str(video_only_output),
            cv2.VideoWriter_fourcc(*"mp4v"),  # pyright: ignore[reportUnknownMemberType]
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Could not initialize detector-assisted video writer")

        frames_processed = 0
        frames_with_redactions = 0
        redactions_applied = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                regions = self._detector(image)
                valid_regions = native.fill_detector_regions_native(
                    frame,
                    [
                        (int(x1), int(y1), int(x2), int(y2))
                        for x1, y1, x2, y2 in regions
                    ],
                )
                if valid_regions:
                    frames_with_redactions += 1
                    redactions_applied += valid_regions
                writer.write(frame)  # pyright: ignore[reportUnknownMemberType]
                if observe_frame is not None:
                    observe_frame(frames_processed)
                frames_processed += 1
        finally:
            capture.release()
            writer.release()

        if frames_processed == 0:
            raise RuntimeError("Input video contained no decodable frames")
        if expected_frames > 0 and frames_processed != expected_frames:
            raise RuntimeError(
                f"Incomplete video decoding ({frames_processed} of {expected_frames} frames)"
            )
        if not video_only_output.is_file() or video_only_output.stat().st_size <= 0:
            raise RuntimeError("Frame masking produced no video output")

        logger.info(
            "Detector-assisted masking processed %d frames and applied %d regions",
            frames_processed,
            redactions_applied,
        )
        return DetectorVideoMaskingSummary(
            frames_processed=frames_processed,
            frames_with_redactions=frames_with_redactions,
            redactions_applied=redactions_applied,
            output_path=str(video_only_output),
        )

    @staticmethod
    def _finalize_video_only(masked_video: Path, output_video: Path) -> None:
        """Remux the decoder-written video into a fast-start MP4 candidate."""
        with video_attempt(output_video, "detector-finalize") as attempt:
            output = attempt.claim_output(output_video, False)
            encode_candidate(
                attempt,
                output,
                native.video_copy_argv("finalize", masked_video, output_video),
                FINALIZE_TIMEOUT_SECONDS,
                None,
            )

"""Endoscope-ROI masking facade (endoreg-db imports ``MaskApplication`` and
``MaskMode``).

Region arithmetic, filters, argv and process ownership run in the native
video crate. With ``VideoExecutionHooks`` the host executes the library-built
encoder command; an unchanged region then encodes ``null`` instead of an
unobserved stream copy.
"""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path

from lx_dtypes.models.contracts.video_processing import (
    VideoMaskConfig,
    VideoMaskRegionCore,
)
from lx_dtypes.models.interface.video_masks import load_video_mask

from lx_anonymizer._lx_anonymizer_native import (
    NativeIntegrityError,
    NativeMaskRegion,
    NativeProcessError,
)
from lx_anonymizer._native import native
from lx_anonymizer.runtime_types import VideoExecutionHooks
from lx_anonymizer.video_processing import video_utils
from lx_anonymizer.video_processing.media_process import (
    encode_candidate,
    video_attempt,
)
from lx_anonymizer.video_processing.video_encoder import VideoEncoder

logger = logging.getLogger(__name__)

MASK_ENCODE_TIMEOUT_SECONDS = 300.0


class MaskMode(str, Enum):
    PRESERVE_DIMENSIONS = "preserve_dimensions"
    CROP = "crop"


@dataclass(frozen=True)
class DimensionBackfillResult:
    status: str
    source_dimensions: tuple[int, int]
    anonymized_dimensions: tuple[int, int]
    repaired: bool = False
    detail: str = ""


def _probed_dimensions(video: Path) -> tuple[int, int]:
    info = video_utils.detect_video_format(video)
    width, height = info.get("width"), info.get("height")
    return (
        width if isinstance(width, int) else 0,
        height if isinstance(height, int) else 0,
    )


def _region_core(region: NativeMaskRegion) -> VideoMaskRegionCore:
    return VideoMaskRegionCore(
        x=region.x,
        y=region.y,
        width=region.width,
        height=region.height,
        image_width=region.image_width,
        image_height=region.image_height,
        configured_x=region.configured_x,
        configured_y=region.configured_y,
        configured_width=region.configured_width,
        configured_height=region.configured_height,
    )


class MaskApplication:
    def __init__(
        self,
        preferred_encoder: Mapping[str, object],
        device_name: str = "olympus_cv_1500",
        *,
        execution_hooks: VideoExecutionHooks | None = None,
    ):
        self.execution_hooks = execution_hooks
        self.preferred_encoder = dict(preferred_encoder)
        self.video_encoder = VideoEncoder()
        self.build_encoder_cmd = self.video_encoder.build_encoder_cmd
        self.device_name = device_name

        # Validated default from the lx-dtypes package data root.
        self.default_mask_config: VideoMaskConfig = self._load_mask()

    def mask_video_streaming(
        self,
        input_video: Path,
        mask_config: Mapping[str, object],
        output_video: Path,
        use_named_pipe: bool = False,
        mode: MaskMode | str = MaskMode.PRESERVE_DIMENSIONS,
        source_frame_rate: Fraction | None = None,
    ) -> bool:
        """Mask everything outside the endoscope ROI with black boxes.

        Returns ``True`` for a committed, dimension-verified candidate and
        ``False`` when no mask region can be derived from the configuration.
        Encoder, integrity and invalid-input failures raise and remove the
        partial candidate. ``use_named_pipe`` is accepted for compatibility.
        """
        if use_named_pipe:
            logger.debug("Named pipe masking requested; using one owned encoder process")

        frame_rate = self._validated_source_frame_rate(source_frame_rate)
        mask_mode = self._coerce_mask_mode(mode)
        if self.execution_hooks is not None and mask_mode == MaskMode.CROP:
            raise ValueError("Canonical masking must preserve image dimensions")
        region = self._plan_region(input_video, mask_config)
        if region is None:
            return False

        self._ensure_output_parent(output_video)
        video_filter = native.video_mask_filter(region, mask_mode.value)
        if video_filter is None:
            if self.execution_hooks is None:
                return self._copy_video_stream(input_video, output_video)
            # An unchanged region still requires an observed encoder receipt.
            video_filter = "null"

        argv = native.video_mask_streaming_argv(
            input_video, video_filter, self.build_encoder_cmd("balanced"), output_video
        )
        logger.info(
            "Mask ROI configured=(x=%d,y=%d,w=%d,h=%d) effective=(x=%d,y=%d,w=%d,h=%d) "
            "input_dimensions=%dx%d mode=%s source_frame_rate=%s",
            region.configured_x,
            region.configured_y,
            region.configured_width,
            region.configured_height,
            region.x,
            region.y,
            region.width,
            region.height,
            region.image_width,
            region.image_height,
            mask_mode.value,
            (
                f"{frame_rate.numerator}/{frame_rate.denominator}"
                if frame_rate is not None
                else "unavailable"
            ),
        )
        logger.info("Using mask filter: %s", video_filter)

        with video_attempt(output_video, "mask") as attempt:
            output = attempt.claim_output(output_video, False)
            encode_candidate(
                attempt,
                output,
                argv,
                MASK_ENCODE_TIMEOUT_SECONDS,
                self.execution_hooks,
                verify=lambda: self._verify_output_dimensions(
                    output_video, region, mask_mode
                ),
            )
        logger.info("Successfully created masked video: %s", output_video)
        return True

    @staticmethod
    def _validated_source_frame_rate(
        source_frame_rate: Fraction | None,
    ) -> Fraction | None:
        if source_frame_rate is None:
            return None
        if source_frame_rate <= 0:
            raise ValueError("source_frame_rate must be a positive rational frame rate")
        return source_frame_rate

    @staticmethod
    def _ensure_output_parent(output_video: Path) -> None:
        output_dir = output_video.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        if not output_dir.is_dir():
            raise OSError(f"Video output parent is not a directory: {output_dir}")

    @staticmethod
    def _coerce_mask_mode(mode: MaskMode | str) -> MaskMode:
        if isinstance(mode, MaskMode):
            return mode
        return MaskMode(str(mode))

    def _plan_region(
        self,
        input_video: Path,
        mask_config: Mapping[str, object] | None,
    ) -> NativeMaskRegion | None:
        default = self.default_mask_config
        region, rejection = native.video_resolve_mask_region(
            (
                default.x,
                default.y,
                default.width,
                default.height,
                default.image_width,
                default.image_height,
            ),
            list((mask_config or {}).items()),
            _probed_dimensions(input_video),
        )
        if region is None:
            logger.error("No usable mask region: %s", rejection)
        return region

    def _resolve_mask_region(
        self,
        input_video: Path,
        mask_config: Mapping[str, object] | None,
    ) -> VideoMaskRegionCore | None:
        region = self._plan_region(input_video, mask_config)
        return None if region is None else _region_core(region)

    @staticmethod
    def _copy_video_stream(input_video: Path, output_video: Path) -> bool:
        MaskApplication._ensure_output_parent(output_video)
        with video_attempt(output_video, "mask-copy") as attempt:
            output = attempt.claim_output(output_video, False)
            encode_candidate(
                attempt,
                output,
                native.video_copy_argv("mask_copy", input_video, output_video),
                MASK_ENCODE_TIMEOUT_SECONDS,
                None,
            )
        return True

    @staticmethod
    def _verify_output_dimensions(
        output_video: Path,
        region: NativeMaskRegion,
        mode: MaskMode,
    ) -> None:
        expected = native.video_expected_output_dimensions(region, mode.value)
        actual = _probed_dimensions(output_video)
        if actual[0] <= 0 or actual[1] <= 0:
            raise NativeIntegrityError("Could not probe masked video dimensions")
        if actual != expected:
            raise NativeIntegrityError(
                f"Masked video dimensions {actual[0]}x{actual[1]} do not match "
                f"expected {expected[0]}x{expected[1]}"
            )

    def backfill_preserved_dimensions(
        self,
        *,
        source_video: Path,
        anonymized_video: Path,
        mask_config: Mapping[str, object],
        dry_run: bool = False,
    ) -> DimensionBackfillResult:
        """Repair a cropped anonymized video by regenerating it from the source
        with dimension-preserving black-box masking."""
        source_dimensions = _probed_dimensions(source_video)
        anonymized_dimensions = _probed_dimensions(anonymized_video)
        status = native.video_plan_dimension_backfill(
            source_dimensions, anonymized_dimensions, dry_run
        )
        if status != "repair":
            detail = {
                "source_unprobeable": str(source_video),
                "anonymized_unprobeable": str(anonymized_video),
            }.get(status, "")
            return DimensionBackfillResult(
                status=status,
                source_dimensions=source_dimensions,
                anonymized_dimensions=anonymized_dimensions,
                detail=detail,
            )

        temp_output = Path(
            native.video_backfill_temp_output(anonymized_video, os.getpid())
        )
        try:
            try:
                ok = self.mask_video_streaming(
                    input_video=source_video,
                    mask_config=mask_config,
                    output_video=temp_output,
                    mode=MaskMode.PRESERVE_DIMENSIONS,
                )
            except (NativeProcessError, NativeIntegrityError) as error:
                return DimensionBackfillResult(
                    status="repair_failed",
                    source_dimensions=source_dimensions,
                    anonymized_dimensions=anonymized_dimensions,
                    detail=f"{type(error).__name__}: {error}",
                )
            if not ok:
                return DimensionBackfillResult(
                    status="repair_failed",
                    source_dimensions=source_dimensions,
                    anonymized_dimensions=anonymized_dimensions,
                    detail="no usable mask region",
                )
            repaired_dimensions = _probed_dimensions(temp_output)
            if repaired_dimensions != source_dimensions:
                return DimensionBackfillResult(
                    status="repair_dimension_mismatch",
                    source_dimensions=source_dimensions,
                    anonymized_dimensions=anonymized_dimensions,
                    detail=f"repaired_dimensions={repaired_dimensions}",
                )
            os.replace(temp_output, anonymized_video)
            return DimensionBackfillResult(
                status="repaired",
                source_dimensions=source_dimensions,
                anonymized_dimensions=anonymized_dimensions,
                repaired=True,
            )
        finally:
            temp_output.unlink(missing_ok=True)

    def create_mask_config_from_roi(
        self, endoscope_image_roi: Mapping[str, object]
    ) -> VideoMaskConfig:
        """Create a mask config from an ROI mapping."""
        return VideoMaskConfig.model_validate(
            {
                "x": endoscope_image_roi["x"],
                "y": endoscope_image_roi["y"],
                "width": endoscope_image_roi["width"],
                "height": endoscope_image_roi["height"],
                "image_width": endoscope_image_roi.get(
                    "image_width", self.default_mask_config.image_width
                ),
                "image_height": endoscope_image_roi.get(
                    "image_height", self.default_mask_config.image_height
                ),
            }
        )

    def _load_mask(self) -> VideoMaskConfig:
        return load_video_mask(self.device_name).mask.model_copy(deep=True)

import logging
import math
import os
import re
import resource
import stat
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import numpy as np
from lx_dtypes.models.contracts.llm_extractor import LLMFrameDataPayload
from lx_dtypes.models.contracts.video_processing import (
    VideoEncoderConfig,
    VideoMaskConfig,
)
from lx_dtypes.models.meta.VideoMeta import (
    FrameAnalysisResult,
    FrameCleanerAccumulatedMeta,
    FrameCollectionItem,
    FrameObservation,
    FrameProcessResult,
    VideoMeta,
)
from PIL import Image

from lx_anonymizer._native import native
from lx_anonymizer.anonymization.detector_video_masking import (
    DetectorVideoMasker,
    DetectorVideoMaskingSummary,
)
from lx_anonymizer.anonymization.masking import MaskApplication
from lx_anonymizer.config import settings
from lx_anonymizer.frame_cleaner.frame_screening import (
    OcrScreenReason,
    ScreenReference,
    emit_screening_disabled,
    screen_frame,
)
from lx_anonymizer.frame_cleaner.sticker_detection import StickerScore, score_sticker
from lx_anonymizer.frame_cleaner.video import FrameCleanerVideoMixin
from lx_anonymizer.huggingface_cache.can_load_model import HF_Cache
from lx_anonymizer.llm.factory import LLMFactory
from lx_anonymizer.llm.llm_extractor import (
    EnrichedMetadataExtractor,
    FrameSamplingOptimizer,
    LLMMetadataExtractor,
)
from lx_anonymizer.metrics_provenance import (
    build_anonymizer_provenance,
    summarize_frame_observations,
)
from lx_anonymizer.model_adapters import (
    BoundedFrameOCR as FrameOCR,
)
from lx_anonymizer.model_adapters import (
    BoundedMetadataExtractor,
)
from lx_anonymizer.model_loading import (
    ModelChainRuntime,
    ModelCleanupError,
    ModelUnavailableError,
)
from lx_anonymizer.ner.frame_metadata_extractor import FrameMetadataExtractor
from lx_anonymizer.ocr.ocr_frame import FlatRoi, RoiInput
from lx_anonymizer.paper_metrics import (
    VideoPaperEvaluationMetrics,
    build_video_paper_evaluation_metrics,
)
from lx_anonymizer.processing_contracts import (
    MetadataAnalysisCoverage,
    ModelExecutionSummary,
    VideoAnonymizationRequest,
    VideoAnonymizationResult,
)
from lx_anonymizer.regex_patterns import MULTISPACE_RE
from lx_anonymizer.runtime_types import VideoExecutionHooks
from lx_anonymizer.sensitive_meta_interface import (
    SensitiveMeta,
    SensitiveMetaResolutionError,
    sensitive_meta_to_dict,
)
from lx_anonymizer.text_detection.phi_region_detector import (
    PhiRegionDetector,
    detect_phi_regions,
)
from lx_anonymizer.text_detection.roi_processor import ROIProcessor
from lx_anonymizer.utils.roi_normalization import NormalizedRoi, normalize_roi_keys
from lx_anonymizer.video_processing import video_encoder, video_processor
from lx_anonymizer.video_processing.analysis_budget import (
    DEFAULT_MAX_ANALYSIS_SECONDS,
    FrameAnalysisBudgetExceeded,
    check_analysis_budget,
    metadata_probe_frames,
    validate_analysis_budget,
)

logger = logging.getLogger(__name__)


class VideoAnonymizationError(RuntimeError):
    """Base error for a video invocation that cannot produce a valid candidate."""


class InvalidVideoInputError(VideoAnonymizationError):
    """The caller-provided source violates the immutable-input contract."""


class VideoOutputCollisionError(VideoAnonymizationError):
    """The caller-provided candidate path is not exclusively owned by this run."""


class FrameCleanerQualityProfile(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"
    EXHAUSTIVE = "exhaustive"
    SCREENED = "screened"


@dataclass(frozen=True)
class FrameCleanerSamplingProfile:
    max_frames_to_sample: int
    high_quality_ocr: bool
    smart_early_stopping: bool
    early_stop_techniques: frozenset[str]
    every_frame: bool = False
    max_retained_observations: int = 100_000
    max_retained_texts: int = 128
    ocr_inference_threads: int = 2
    max_analysis_seconds: float = DEFAULT_MAX_ANALYSIS_SECONDS
    # Screening reuses OCR only for frames positively screened as unchanged.
    ocr_screening: bool = False
    screened_max_reuse_frames: int = 50

    def __post_init__(self) -> None:
        validate_analysis_budget(self.max_analysis_seconds)
        if (
            min(
                self.max_frames_to_sample,
                self.max_retained_observations,
                self.max_retained_texts,
                self.ocr_inference_threads,
                self.screened_max_reuse_frames,
            )
            <= 0
        ):
            raise ValueError("Frame analysis limits must be positive")
        if self.ocr_screening and not self.every_frame:
            raise ValueError("OCR screening requires every decoded frame")
        if self.every_frame and (self.smart_early_stopping or self.high_quality_ocr):
            raise ValueError(
                "Exhaustive analysis requires conventional OCR without early stopping"
            )

    @classmethod
    def from_quality_profile(
        cls, profile: FrameCleanerQualityProfile | str | None
    ) -> "FrameCleanerSamplingProfile":
        resolved_profile = _coerce_quality_profile(
            profile or settings.FRAME_CLEANER_QUALITY_PROFILE
        )
        configured_samples = max(1, settings.MAX_FRAMES_TO_SAMPLE)

        if resolved_profile in (
            FrameCleanerQualityProfile.EXHAUSTIVE,
            FrameCleanerQualityProfile.SCREENED,
        ):
            return cls(
                max_frames_to_sample=configured_samples,
                high_quality_ocr=False,
                smart_early_stopping=False,
                early_stop_techniques=frozenset(),
                every_frame=True,
                ocr_screening=resolved_profile is FrameCleanerQualityProfile.SCREENED,
            )

        if resolved_profile is FrameCleanerQualityProfile.FAST:
            max_frames = min(configured_samples, 12)
            high_quality_ocr = False
        elif resolved_profile is FrameCleanerQualityProfile.QUALITY:
            max_frames = max(configured_samples, 48)
            high_quality_ocr = True
        else:
            max_frames = configured_samples
            high_quality_ocr = True

        return cls(
            max_frames_to_sample=max_frames,
            high_quality_ocr=high_quality_ocr,
            smart_early_stopping=bool(settings.SMART_EARLY_STOPPING),
            early_stop_techniques=frozenset({"extract_only", "mask_overlay"}),
        )


def _coerce_quality_profile(
    profile: FrameCleanerQualityProfile | str,
) -> FrameCleanerQualityProfile:
    if isinstance(profile, FrameCleanerQualityProfile):
        return profile
    try:
        return FrameCleanerQualityProfile(profile.strip().lower())
    except ValueError as exc:
        valid_values = ", ".join(item.value for item in FrameCleanerQualityProfile)
        raise ValueError(
            f"Unknown frame cleaner quality profile {profile!r}. "
            f"Expected one of: {valid_values}."
        ) from exc


def _in_pytest_runtime() -> bool:
    return bool(
        os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("PYTEST_VERSION")
    )


def _current_max_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class FrameCleaner(FrameCleanerVideoMixin):
    """Frame extraction and sensitive data detection for one video attempt."""

    llm_extractor: LLMMetadataExtractor | None = None
    patient_data_extractor: Callable[[str], Mapping[str, object]]
    _state: native.FrameCleanerRunState

    def __init__(
        self,
        use_minicpm: bool = False,
        minicpm_config: Mapping[str, object] | None = None,
        use_llm: bool | None = None,
        quality_profile: FrameCleanerQualityProfile | str | None = None,
        sampling_profile: FrameCleanerSamplingProfile | None = None,
        region_detector: PhiRegionDetector | None = None,
        execution_hooks: VideoExecutionHooks | None = None,
    ):
        self.execution_hooks = execution_hooks
        self.use_minicpm = use_minicpm
        self.minicpm_config: dict[str, object] = dict(minicpm_config or {})
        self.sampling_profile = (
            sampling_profile
            or FrameCleanerSamplingProfile.from_quality_profile(quality_profile)
        )
        self.llm_extractor: LLMMetadataExtractor | None = None
        self.frame_sampling_optimizer: FrameSamplingOptimizer | None = None
        self.enriched_extractor: EnrichedMetadataExtractor | None = None
        self.mask_application: MaskApplication | None = None
        self.default_mask_config: VideoMaskConfig | None = None
        self._mask_video_streaming = None
        self._create_mask_config_from_roi = None
        self._run_lock = threading.Lock()
        self.region_detector = region_detector

        self._init_core_components()
        self._log_hf_cache_status()
        self._init_llm_pipeline(use_llm=use_llm)
        self._init_video_pipeline()
        self._init_masking()

        self._reset_run_state()

        logger.info(
            "Hardware acceleration: NVENC %s",
            "available" if self.nvenc_available else "not available",
        )
        logger.info("Using encoder: %s", self.preferred_encoder)

    def _init_core_components(self) -> None:
        self.frame_ocr = FrameOCR(
            inference_threads=(
                self.sampling_profile.ocr_inference_threads
                if self._analyzes_every_frame()
                else None
            )
        )
        self.frame_metadata_extractor = FrameMetadataExtractor()
        self.patient_data_extractor = BoundedMetadataExtractor(use_llm=False)
        self.roi_processor = ROIProcessor()

        logger.info("Initializing with Enhanced OCR components (OCR_FIX_V1 enabled)")
        self.use_enhanced_ocr = True

    def _log_hf_cache_status(self) -> None:
        logger.info("Huggingface cache status:")
        hf = HF_Cache()
        hf.log_hf_cache_info()

    def _init_llm_pipeline(self, use_llm: bool | None) -> None:
        self.use_llm = settings.LLM_ENABLED if use_llm is None else bool(use_llm)

        self.llm_extractor = None
        self.frame_sampling_optimizer = None
        self.enriched_extractor = None

        if not self.use_llm:
            return

        try:
            self.llm_extractor = LLMFactory.create_metadata_extractor()

            if self.llm_extractor and self.llm_extractor.current_model:
                self.frame_sampling_optimizer = FrameSamplingOptimizer(
                    max_frames=100,
                    skip_similar_threshold=0.85,
                )
                self.enriched_extractor = EnrichedMetadataExtractor(
                    llm_extractor=self.llm_extractor,
                    frame_optimizer=self.frame_sampling_optimizer,
                )
            else:
                logger.warning(
                    "LLM provider %s has no available models, disabling LLM features",
                    settings.LLM_PROVIDER,
                )
                self._disable_llm_pipeline()

        except Exception as exc:
            logger.warning(
                "LLM provider %s unavailable, disabling LLM features: %s",
                settings.LLM_PROVIDER,
                exc,
            )
            self._disable_llm_pipeline()

    def _disable_llm_pipeline(self) -> None:
        self.use_llm = False
        self.llm_extractor = None
        self.frame_sampling_optimizer = None
        self.enriched_extractor = None

    def _init_video_pipeline(self) -> None:
        self.video_encoder = video_encoder.VideoEncoder()
        self.video_processor = video_processor.VideoProcessor(self.video_encoder)

        self.nvenc_available = self.video_encoder.nvenc_available
        self.preferred_encoder = VideoEncoderConfig.model_validate(
            self.video_encoder.preferred_encoder
        )
        self.build_encoder_cmd = self.video_encoder.build_encoder_cmd

    def _init_masking(self) -> None:
        self.mask_application = MaskApplication(
            self.preferred_encoder.model_dump(), execution_hooks=self.execution_hooks
        )
        self.default_mask_config = self.mask_application.default_mask_config
        self._mask_video_streaming = self.mask_application.mask_video_streaming
        self._create_mask_config_from_roi = (
            self.mask_application.create_mask_config_from_roi
        )

    @property
    def frame_collection(self) -> list[FrameCollectionItem]:
        return self._state.frame_collection

    @frame_collection.setter
    def frame_collection(self, value: list[FrameCollectionItem]) -> None:
        self._state.frame_collection = value

    @property
    def frame_observations(self) -> list[FrameObservation]:
        return self._state.frame_observations

    @frame_observations.setter
    def frame_observations(self, value: list[FrameObservation]) -> None:
        self._state.frame_observations = value

    @property
    def ocr_text_collection(self) -> list[str]:
        return self._state.ocr_text_collection

    @ocr_text_collection.setter
    def ocr_text_collection(self, value: list[str]) -> None:
        self._state.ocr_text_collection = value

    @property
    def frame_sticker_pixels(self) -> list[int]:
        return self._state.frame_sticker_pixels

    @frame_sticker_pixels.setter
    def frame_sticker_pixels(self, value: list[int]) -> None:
        self._state.frame_sticker_pixels = value

    @property
    def sensitive_meta(self) -> SensitiveMeta:
        return self._state.sensitive_meta

    @sensitive_meta.setter
    def sensitive_meta(self, value: SensitiveMeta) -> None:
        self._state.sensitive_meta = value

    @property
    def current_video_total_frames(self) -> int:
        return self._state.total_frames

    @current_video_total_frames.setter
    def current_video_total_frames(self, value: int) -> None:
        self._state.total_frames = value

    def _reset_run_state(self) -> None:
        self._state = native.create_frame_cleaner_run_state(
            SensitiveMeta(), self.sampling_profile.max_frames_to_sample
        )
        extractor = getattr(self, "frame_metadata_extractor", None)
        if isinstance(extractor, FrameMetadataExtractor):
            extractor.meta = SensitiveMeta()
        for chain in self._model_chains():
            chain.reset()
        logger.debug("Run state reset for new video")

    def _target_sample_count(self, total_frames: int) -> int:
        if self._analyzes_every_frame():
            return total_frames
        configured = max(1, self.sampling_profile.max_frames_to_sample)
        if total_frames <= 0:
            return 0

        if _in_pytest_runtime():
            pytest_cap = min(configured, 12)
            logger.debug(
                "Pytest runtime detected, capping frame sampling from %d to %d.",
                configured,
                pytest_cap,
            )
            configured = pytest_cap

        return min(configured, total_frames)

    def _analyzes_every_frame(self) -> bool:
        return self.sampling_profile.every_frame

    def clean_video(
        self,
        video_path: Path,
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
        source_frame_rate: Fraction,
        output_path: Path | None = None,
        technique: str = "mask_overlay",
        device: str | None = "olympus_cv_1500",
    ) -> tuple[Path, dict[str, object]]:
        """Run exactly one video on this mutable FrameCleaner instance."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError(
                "FrameCleaner instances are single-run resources and must not be "
                "shared by concurrent video attempts."
            )
        candidate_path: Path | None = None
        try:
            candidate_path = self._validate_video_invocation(
                video_path=video_path,
                output_path=output_path,
                source_frame_rate=source_frame_rate,
                technique=technique,
            )
            try:
                result_path, metadata = self._clean_video_owned(
                    video_path=video_path,
                    endoscope_image_roi=endoscope_image_roi,
                    endoscope_data_roi_nested=endoscope_data_roi_nested,
                    source_frame_rate=source_frame_rate,
                    output_path=output_path,
                    technique=technique,
                    device=device,
                )
                if technique != "extract_only" and (
                    result_path != candidate_path
                    or not candidate_path.is_file()
                    or candidate_path.stat().st_size <= 0
                ):
                    raise VideoAnonymizationError(
                        "Video anonymization did not produce the expected non-empty "
                        f"candidate: {candidate_path}"
                    )
                return result_path, metadata
            except FileExistsError as error:
                # The native owner refused a competing reservation.
                candidate_path = None
                raise VideoOutputCollisionError(
                    "Video candidate is already reserved"
                ) from error
            except BaseException:
                if technique != "extract_only":
                    candidate_path.unlink(missing_ok=True)
                raise
        finally:
            try:
                state = getattr(self, "_state", None)
                if state is not None:
                    state.clear_frame_cache()
                with ExitStack() as cleanup:
                    for chain in self._model_chains():
                        cleanup.callback(chain.close)
            except BaseException:
                if candidate_path is not None and technique != "extract_only":
                    candidate_path.unlink(missing_ok=True)
                raise
            finally:
                self._run_lock.release()

    def process(
        self,
        request: VideoAnonymizationRequest,
    ) -> VideoAnonymizationResult:
        """Process one typed request using the shared processing-strand shape."""
        result_path, raw_metadata = self.clean_video(
            video_path=request.source_path,
            endoscope_image_roi=request.endoscope_image_roi,
            endoscope_data_roi_nested=request.endoscope_data_roi_nested,
            source_frame_rate=request.source_frame_rate,
            output_path=request.output_path,
            technique=request.technique,
            device=request.device,
        )
        coverage_payload = raw_metadata.get("metadata_analysis")
        execution_payload = raw_metadata.get("model_execution")
        return VideoAnonymizationResult(
            source_path=request.source_path,
            artifact_path=(
                None if request.technique == "extract_only" else result_path
            ),
            metadata=VideoMeta.model_validate(raw_metadata),
            metadata_analysis=(
                MetadataAnalysisCoverage.model_validate(coverage_payload)
                if coverage_payload is not None
                else None
            ),
            model_execution=(
                ModelExecutionSummary.model_validate(execution_payload)
                if execution_payload is not None
                else None
            ),
        )

    def _model_chains(self) -> list[ModelChainRuntime]:
        chains: list[ModelChainRuntime] = []
        ocr = getattr(self, "frame_ocr", None)
        if isinstance(ocr, FrameOCR):
            chains.append(ocr.chain)
        patient = getattr(self, "patient_data_extractor", None)
        if isinstance(patient, BoundedMetadataExtractor):
            chains.append(patient.chain)
        extractor = self.llm_extractor
        if (
            isinstance(extractor, LLMMetadataExtractor)
            and extractor.model_chain is not None
        ):
            chains.append(extractor.model_chain)
        return chains

    def _model_execution_summary(self) -> dict[str, object]:
        chains = self._model_chains()
        return ModelExecutionSummary(
            models_used=sorted({name for chain in chains for name in chain.used}),
            failed_models=sorted(
                {name for chain in chains for name in chain.failed_models}
            ),
            configured_mask_fallback=self._state.fallback_mask_applied,
            reprocessing_required=self._state.model_failure_requires_mask,
        ).model_dump()

    @staticmethod
    def _validate_video_invocation(
        *,
        video_path: Path,
        output_path: Path | None,
        source_frame_rate: Fraction,
        technique: str,
    ) -> Path:
        supported_techniques = {"mask_overlay", "remove_frames", "extract_only"}
        if technique not in supported_techniques:
            supported = ", ".join(sorted(supported_techniques))
            raise ValueError(
                f"Unknown video anonymization technique {technique!r}; expected one "
                f"of: {supported}."
            )
        if source_frame_rate <= 0:
            raise ValueError("source_frame_rate must be a positive rational value")

        if video_path.is_symlink():
            raise InvalidVideoInputError(
                f"Video source must not be a symbolic link: {video_path}"
            )
        try:
            source_stat = video_path.stat()
        except FileNotFoundError as exc:
            raise InvalidVideoInputError(
                f"Video source does not exist: {video_path}"
            ) from exc
        except OSError as exc:
            raise InvalidVideoInputError(
                f"Video source cannot be inspected: {video_path}"
            ) from exc

        if not stat.S_ISREG(source_stat.st_mode):
            raise InvalidVideoInputError(
                f"Video source must be a regular file: {video_path}"
            )
        if source_stat.st_size <= 0:
            raise InvalidVideoInputError(f"Video source is empty: {video_path}")

        candidate_path = output_path or video_path.with_stem(f"{video_path.stem}_anony")
        if technique == "extract_only":
            return candidate_path

        if not candidate_path.suffix:
            raise VideoOutputCollisionError(
                "Video candidate path must retain a media suffix so FFmpeg can "
                f"select a container: {candidate_path}"
            )
        if candidate_path.absolute() == video_path.absolute():
            raise VideoOutputCollisionError(
                "Video candidate path must differ from the immutable source path."
            )
        if candidate_path.exists() or candidate_path.is_symlink():
            raise VideoOutputCollisionError(
                f"Video candidate path already exists: {candidate_path}"
            )
        return candidate_path

    def _clean_video_owned(
        self,
        video_path: Path,
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
        source_frame_rate: Fraction,
        output_path: Path | None = None,
        technique: str = "mask_overlay",
        device: str | None = "olympus_cv_1500",
    ) -> tuple[Path, dict[str, object]]:
        """
        Handles the cleaning of a video by removing or masking frames with sensitive information.
        """
        _ = device  # preserved argument for compatibility
        total_started_at = time.perf_counter()
        process_cpu_started_at = time.process_time()
        rss_started_at = _current_max_rss_kib()

        self._reset_run_state()

        staging_started_at = time.perf_counter()
        output_video, accumulated = self._prepare_clean_video_run(
            video_path=video_path,
            output_path=output_path,
        )

        total_frames, max_samples = self._prepare_video_sampling(video_path)
        if self._analyzes_every_frame() and total_frames > 0:
            # Region proposals are an independent sampled diagnostic. Expanding
            # OCR coverage must not multiply this second model's inference budget.
            sample_limit = min(total_frames, self.sampling_profile.max_frames_to_sample)
            self._state.set_phi_sampling(
                sample_limit,
                max(
                    5,
                    min(
                        math.ceil(total_frames / sample_limit),
                        int(source_frame_rate * 2),
                    ),
                ),
            )
        staging_seconds = time.perf_counter() - staging_started_at

        anonymizer_started_at = time.perf_counter()
        analysis = self._run_frame_analysis(
            video_path=video_path,
            total_frames=total_frames,
            max_samples=max_samples,
            endoscope_image_roi=endoscope_image_roi,
            endoscope_data_roi_nested=endoscope_data_roi_nested,
            technique=technique,
            accumulated=accumulated,
        )

        accumulated = analysis.accumulated
        sensitive_idx = analysis.sensitive_idx
        best_ocr_text = analysis.best_ocr_text

        accumulated = self._maybe_enrich_video_metadata(accumulated)

        self._log_sensitive_frame_ratio(sensitive_idx, total_frames)

        output_video = self._apply_cleaning_technique(
            technique=technique,
            video_path=video_path,
            output_video=output_video,
            sensitive_idx=sensitive_idx,
            total_frames=total_frames,
            endoscope_image_roi=endoscope_image_roi,
            source_frame_rate=source_frame_rate,
        )

        accumulated = self._finalize_video_metadata(
            accumulated=accumulated,
            best_ocr_text=best_ocr_text,
        )
        anonymizer_seconds = time.perf_counter() - anonymizer_started_at
        total_seconds = time.perf_counter() - total_started_at
        frame_observation_payloads: list[Mapping[str, object]] = [
            observation.model_dump(mode="json")
            for observation in self._state.frame_observations
        ]
        sensitive_meta_payload = sensitive_meta_to_dict(self._state.sensitive_meta)
        paper_evaluation_metrics = build_video_paper_evaluation_metrics(
            total_seconds=total_seconds,
            staging_seconds=staging_seconds,
            anonymizer_seconds=anonymizer_seconds,
            process_cpu_seconds=time.process_time() - process_cpu_started_at,
            max_rss_kib_delta=max(0, _current_max_rss_kib() - rss_started_at),
            total_frames=total_frames,
            frames_processed=analysis.frames_processed,
            sensitive_frame_count=len(sensitive_idx),
            technique=technique,
            high_quality_ocr=self.sampling_profile.high_quality_ocr,
            early_stopping_enabled=self.sampling_profile.smart_early_stopping,
            frame_observations=frame_observation_payloads,
            sensitive_meta_payload=sensitive_meta_payload,
        )

        return output_video, self._build_final_video_meta(
            frame_observation_payloads=frame_observation_payloads,
            raw_sensitive_payload=sensitive_meta_payload,
            paper_evaluation_metrics=paper_evaluation_metrics,
        )

    def mask_video_with_phi_detector(
        self,
        input_video: Path,
        output_video: Path,
    ) -> DetectorVideoMaskingSummary:
        """Mask configured PHI-detector proposals on every decoded frame.

        This is the correction/review path for detector-assisted masking.  It is
        intentionally separate from sampled metadata accumulation and always
        requires human validation of the resulting artifact.
        """
        return DetectorVideoMasker(
            detector=lambda image: detect_phi_regions(image, self.region_detector),
            execution_hooks=self.execution_hooks,
        ).mask_video(input_video, output_video)

    def _prepare_video_sampling(self, video_path: Path) -> tuple[int, int]:
        total_frames = self._get_total_frames(video_path)
        self._state.total_frames = total_frames
        max_samples = self._target_sample_count(total_frames)
        logger.info(
            "Video detected (%d frames). Sampling ≤%d frames (high_quality_ocr=%s, early_stop=%s).",
            total_frames,
            max_samples,
            self.sampling_profile.high_quality_ocr,
            self.sampling_profile.smart_early_stopping,
        )
        return total_frames, max_samples

    def _run_frame_analysis(
        self,
        *,
        video_path: Path,
        total_frames: int,
        max_samples: int,
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
        technique: str,
        accumulated: FrameCleanerAccumulatedMeta,
    ) -> FrameAnalysisResult:
        return self._analyze_video_frames(
            video_path=video_path,
            total_frames=total_frames,
            max_samples=max_samples,
            endoscope_image_roi=endoscope_image_roi,
            endoscope_data_roi_nested=endoscope_data_roi_nested,
            technique=technique,
            accumulated=accumulated,
        )

    @staticmethod
    def _log_sensitive_frame_ratio(sensitive_idx: list[int], total_frames: int) -> None:
        sensitive_ratio = len(sensitive_idx) / total_frames if total_frames else 0.0
        logger.info(
            "Sensitive frames: %d/%d (%.1f %%)",
            len(sensitive_idx),
            total_frames,
            100 * sensitive_ratio,
        )

    def _build_final_video_meta(
        self,
        *,
        frame_observation_payloads: list[Mapping[str, object]],
        raw_sensitive_payload: Mapping[str, object],
        paper_evaluation_metrics: VideoPaperEvaluationMetrics,
    ) -> dict[str, object]:
        detector_sources, proposal_counts = summarize_frame_observations(
            frame_observation_payloads
        )
        anonymizer_provenance = build_anonymizer_provenance(
            detector_sources=detector_sources,
            proposal_counts=proposal_counts,
        )
        sensitive_payload = {
            key: value
            for key, value in raw_sensitive_payload.items()
            if value is not None
        }
        final_payload: dict[str, object] = {
            **sensitive_payload,
            "anonymizer_provenance": anonymizer_provenance.model_dump(),
        }
        if frame_observation_payloads:
            final_payload["frame_observations"] = frame_observation_payloads
        final_meta = VideoMeta.model_validate(final_payload)
        payload = final_meta.model_dump(mode="json")
        payload["model_execution"] = self._model_execution_summary()
        if self._analyzes_every_frame():
            screen_decisions = self._state.screen_decisions
            payload["frame_analysis"] = {
                "profile": "screened" if self._screening_active() else "exhaustive",
                "ocr_backend": "configured_cascade",
                "ocr_scope": "full_frame",
                "identical_frame_cache_hits": self._state.ocr_cache_hits,
                "ocr_screening": {
                    "requested": self.sampling_profile.ocr_screening,
                    "active": self._screening_active(),
                    "max_reuse_frames": self.sampling_profile.screened_max_reuse_frames,
                    "decisions": {
                        reason.value: screen_decisions.get(reason, 0)
                        for reason in OcrScreenReason
                    },
                },
                "retained_text_limit": self.sampling_profile.max_retained_texts,
                "observation_limit": self.sampling_profile.max_retained_observations,
                "phi_detector_frames_processed": self._state.phi_frames_processed,
                "phi_detector_sample_limit": self._state.phi_sample_limit,
            }
        metadata_analysis = self._state.metadata_analysis
        if metadata_analysis is not None:
            payload["metadata_analysis"] = metadata_analysis.model_dump(mode="json")
        for field_name, value in raw_sensitive_payload.items():
            payload.setdefault(field_name, value)
        payload["paper_evaluation_metrics"] = paper_evaluation_metrics.model_dump(
            mode="json"
        )
        return payload

    def _prepare_clean_video_run(
        self,
        video_path: Path,
        output_path: Path | None,
    ) -> tuple[Path, FrameCleanerAccumulatedMeta]:
        default_center = os.environ.get("DEFAULT_CENTER", "Endoscopy Center")
        output_video = output_path or video_path.with_stem(f"{video_path.stem}_anony")

        accumulated = FrameCleanerAccumulatedMeta(
            file_path=str(video_path),
            center=default_center,
        )
        return output_video, accumulated

    @staticmethod
    def _get_total_frames(video_path: Path) -> int:
        cap = cv2.VideoCapture(str(video_path))  # type: ignore[call-arg]
        try:
            frame_count = cast(float, cast(Any, cap).get(cv2.CAP_PROP_FRAME_COUNT))
            return int(frame_count)
        finally:
            cap.release()

    def _analyze_video_frames(
        self,
        video_path: Path,
        total_frames: int,
        max_samples: int,
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
        technique: str,
        accumulated: FrameCleanerAccumulatedMeta,
    ) -> FrameAnalysisResult:
        sensitive_idx: list[int] = []
        frames_processed = 0
        best_ocr_text = ""
        best_ocr_conf = -1.0
        best_sticker_pixels = -1
        sticker_roi = self._sticker_roi(endoscope_image_roi)
        self._state.screen_roi = sticker_roi
        if self.sampling_profile.ocr_screening and sticker_roi is None:
            emit_screening_disabled(logger)
        sticker_frames = 0
        previous_metadata: dict[str, object] | None = None
        analysis_started_at = time.monotonic()
        inspected_frame_numbers: list[int] = []
        probes: set[int] | None = None
        cap_reason: (
            Literal["projected_deadline_exceeded", "deadline_exceeded"] | None
        ) = None

        def check_budget() -> None:
            if self._analyzes_every_frame():
                check_analysis_budget(
                    # After projection admission fails, enforce the elapsed
                    # ceiling while allowing explicitly bounded metadata probes.
                    total_frames=total_frames,
                    completed_frames=frames_processed,
                    elapsed_seconds=time.monotonic() - analysis_started_at,
                    maximum_seconds=self.sampling_profile.max_analysis_seconds,
                    project_completion=probes is None,
                )

        frames = self._iter_video(video_path, total_frames)
        try:
            for idx, decoded_frame, stride in frames:
                _ = stride
                try:
                    check_budget()
                except FrameAnalysisBudgetExceeded as exc:
                    if (
                        technique == "remove_frames"
                        and not self._state.model_failure_requires_mask
                    ):
                        raise
                    if exc.reason == "deadline_exceeded":
                        cap_reason = "deadline_exceeded"
                        break
                    cap_reason = "projected_deadline_exceeded"
                    probes = metadata_probe_frames(total_frames)
                if probes is not None and idx not in probes:
                    continue
                if not self._analyzes_every_frame() and frames_processed >= max_samples:
                    logger.info(
                        "Reached maximum frame sample limit. Stopping analysis."
                    )
                    break

                sticker = (
                    score_sticker(decoded_frame, sticker_roi)
                    if sticker_roi is not None
                    else None
                )
                sticker_pixels = sticker.ranking_pixels if sticker else 0
                if sticker is not None and sticker.detected:
                    sticker_frames += 1
                frame_result = self._process_frame_result(
                    gray_frame=self._analysis_frame(decoded_frame),
                    endoscope_image_roi=endoscope_image_roi,
                    endoscope_data_roi_nested=endoscope_data_roi_nested,
                    frame_id=idx,
                    collect_for_batch=True,
                    high_quality_ocr=self.sampling_profile.high_quality_ocr,
                    sticker=sticker,
                )

                if (
                    not self._analyzes_every_frame()
                    or frame_result.metadata != previous_metadata
                ):
                    merged_accumulated = self.frame_metadata_extractor.merge_metadata(
                        accumulated.model_dump(), frame_result.metadata
                    )
                    accumulated = FrameCleanerAccumulatedMeta.model_validate(
                        merged_accumulated
                    )
                    previous_metadata = dict(frame_result.metadata)

                if frame_result.ocr_text and frame_result.ocr_text.strip():
                    candidate = frame_result.ocr_text.strip()
                    # Prefer the largest sticker in the endoscope image, then OCR
                    # confidence.
                    if (sticker_pixels, frame_result.ocr_confidence) > (
                        best_sticker_pixels,
                        best_ocr_conf,
                    ) or (
                        sticker_pixels == best_sticker_pixels
                        and abs(frame_result.ocr_confidence - best_ocr_conf) < 1e-6
                        and len(candidate) > len(best_ocr_text)
                    ):
                        best_ocr_text = candidate
                        best_ocr_conf = float(frame_result.ocr_confidence)
                        best_sticker_pixels = sticker_pixels

                if frame_result.is_sensitive:
                    sensitive_idx.append(idx)
                    self._state.sensitive_meta.safe_update(accumulated.model_dump())

                frames_processed += 1
                inspected_frame_numbers.append(idx)
                try:
                    check_budget()
                except FrameAnalysisBudgetExceeded as exc:
                    if (
                        technique == "remove_frames"
                        and not self._state.model_failure_requires_mask
                    ):
                        raise
                    if exc.reason == "deadline_exceeded":
                        cap_reason = "deadline_exceeded"
                        break
                    cap_reason = "projected_deadline_exceeded"
                    probes = metadata_probe_frames(total_frames)

                if self._should_stop_frame_analysis(
                    technique=technique,
                    accumulated=accumulated,
                ):
                    logger.info(
                        "Critical metadata found. Early stopping enabled for %s.",
                        technique,
                    )
                    break

        finally:
            if isinstance(frames, Generator):
                frames.close()

        if sticker_frames:
            logger.info(
                "Detected patient-data sticker candidates in %d of %d analyzed frames.",
                sticker_frames,
                frames_processed,
            )

        if self._analyzes_every_frame():
            self._state.metadata_analysis = MetadataAnalysisCoverage(
                total_frames=total_frames,
                inspected_frame_numbers=inspected_frame_numbers,
                complete=len(inspected_frame_numbers) == total_frames
                and not self._state.model_failure_requires_mask,
                mode="interval_sampled"
                if probes is not None
                else "colour_screened"
                if self._screening_active()
                else "exhaustive",
                cap_reason="model_failure"
                if self._state.model_failure_requires_mask
                else cap_reason,
                elapsed_seconds=time.monotonic() - analysis_started_at,
                maximum_seconds=self.sampling_profile.max_analysis_seconds,
            )

        return FrameAnalysisResult(
            accumulated=accumulated,
            sensitive_idx=sensitive_idx,
            best_ocr_text=best_ocr_text,
            best_ocr_conf=best_ocr_conf,
            frames_processed=frames_processed,
        )

    def _should_stop_frame_analysis(
        self,
        *,
        technique: str,
        accumulated: FrameCleanerAccumulatedMeta,
    ) -> bool:
        return (
            self.sampling_profile.smart_early_stopping
            and technique in self.sampling_profile.early_stop_techniques
            and self.frame_metadata_extractor.is_complete(accumulated.model_dump())
        )

    def _maybe_enrich_video_metadata(
        self, accumulated: FrameCleanerAccumulatedMeta
    ) -> FrameCleanerAccumulatedMeta:
        if (
            self.use_llm
            and self._state.frame_collection
            and not self.frame_metadata_extractor.is_complete(accumulated.model_dump())
            and (
                int(settings.LLM_MAX_CALLS_PER_VIDEO) < 0
                or self._state.llm_calls < int(settings.LLM_MAX_CALLS_PER_VIDEO)
            )
        ):
            batch_enriched = self._extract_enriched_metadata_batch()
            if batch_enriched:
                merged_accumulated = self.frame_metadata_extractor.merge_metadata(
                    accumulated.model_dump(),
                    batch_enriched,
                )
                accumulated = FrameCleanerAccumulatedMeta.model_validate(
                    merged_accumulated
                )
        elif self.use_llm and self._state.frame_collection:
            logger.debug(
                "Skipping batch enrichment because metadata is already complete or LLM budget is exhausted."
            )
        elif self._state.frame_collection:
            logger.debug(
                "Skipping batch enrichment because LLM is disabled (frames=%d).",
                len(self._state.frame_collection),
            )

        return accumulated

    def _apply_cleaning_technique(
        self,
        technique: str,
        video_path: Path,
        output_video: Path,
        sensitive_idx: list[int],
        total_frames: int,
        endoscope_image_roi: Mapping[str, object] | None,
        source_frame_rate: Fraction,
    ) -> Path:
        if self._state.model_failure_requires_mask and technique != "extract_only":
            logger.warning(
                "All OCR blocks failed; applying configured mask for reprocessing"
            )
            result = self._apply_mask_overlay(
                video_path=video_path,
                output_video=output_video,
                endoscope_image_roi=endoscope_image_roi,
                source_frame_rate=source_frame_rate,
            )
            self._state.fallback_mask_applied = True
            return result
        if technique == "remove_frames":
            return self._apply_frame_removal(
                video_path=video_path,
                output_video=output_video,
                sensitive_idx=sensitive_idx,
                total_frames=total_frames,
            )

        if technique == "mask_overlay":
            return self._apply_mask_overlay(
                video_path=video_path,
                output_video=output_video,
                endoscope_image_roi=endoscope_image_roi,
                source_frame_rate=source_frame_rate,
            )

        if technique == "extract_only":
            logger.info("Extraction-only mode: skipping video modification.")
            return video_path

        raise ValueError(f"Unknown video anonymization technique: {technique!r}")

    def _apply_frame_removal(
        self,
        *,
        video_path: Path,
        output_video: Path,
        sensitive_idx: list[int],
        total_frames: int,
    ) -> Path:
        logger.info("Using frame-removal strategy.")
        ok = self.remove_frames_from_video_streaming(
            video_path,
            sensitive_idx,
            output_video,
            total_frames=total_frames,
        )
        if not ok:
            raise VideoAnonymizationError(
                "Frame removal failed before a valid video candidate was produced."
            )
        return output_video

    def _apply_mask_overlay(
        self,
        *,
        video_path: Path,
        output_video: Path,
        endoscope_image_roi: Mapping[str, object] | None,
        source_frame_rate: Fraction,
    ) -> Path:
        logger.info("Using masking strategy.")
        mask_cfg = self._mask_config_for_roi(endoscope_image_roi)
        assert self._mask_video_streaming is not None
        ok = self._mask_video_streaming(
            video_path,
            mask_cfg.model_dump(),
            output_video,
            use_named_pipe=True,
            source_frame_rate=source_frame_rate,
        )
        if not ok:
            raise RuntimeError(
                "Masking failed: ROI/crop configuration does not match input video dimensions."
            )
        return output_video

    def _mask_config_for_roi(self, roi: Mapping[str, object] | None) -> VideoMaskConfig:
        if roi and self._validate_roi(roi):
            assert self._create_mask_config_from_roi is not None
            return self._create_mask_config_from_roi(roi)
        assert self.default_mask_config is not None
        return self.default_mask_config

    def _finalize_video_metadata(
        self,
        accumulated: FrameCleanerAccumulatedMeta,
        best_ocr_text: str,
    ) -> FrameCleanerAccumulatedMeta:
        if best_ocr_text:
            accumulated.text = best_ocr_text
        elif not accumulated.text:
            fallback_text = self._build_representative_text_from_meta(accumulated)
            if fallback_text:
                accumulated.text = fallback_text

        self._state.sensitive_meta.safe_update(accumulated.model_dump())
        return accumulated

    @staticmethod
    def _build_representative_text_from_meta(
        meta: FrameCleanerAccumulatedMeta,
    ) -> str:
        parts: list[str] = []

        first = str(meta.first_name or "").strip()
        last = str(meta.last_name or "").strip()
        if first or last:
            parts.append(" ".join(p for p in [first, last] if p))

        for value, label in (
            (meta.casenumber, "Case"),
            (meta.dob, "DOB"),
            (meta.examination_date, "Date"),
            (meta.examination_time, "Time"),
            (meta.examiner_last_name, "Examiner"),
            (meta.endoscope_type, "Scope"),
            (meta.endoscope_sn, "SN"),
        ):
            if value:
                parts.append(f"{label}: {value}")

        return " | ".join(parts).strip()

    def _unified_metadata_extract(self, text: str) -> dict[str, object]:
        meta: dict[str, object] | None = {}
        try:
            patient_candidate: Mapping[str, object] = self.patient_data_extractor(text)
            normalized_candidate = SensitiveMeta()
            normalized_candidate.safe_update(patient_candidate)
            if self._metadata_has_signal(
                normalized_candidate.model_dump(exclude_unset=True)
            ):
                self._state.sensitive_meta.safe_update(normalized_candidate)
                meta = self._state.sensitive_meta.to_dict()
            else:
                meta = None
        except (SensitiveMetaResolutionError, ModelCleanupError):
            raise
        except Exception:
            meta = None
        if not meta:
            out = self.frame_metadata_extractor.extract_metadata_from_frame_text(text)
            self._state.sensitive_meta.safe_update(out)
            meta = self._state.sensitive_meta.to_dict()

        return meta or {}

    @staticmethod
    def _normalize_text_for_llm(text: str) -> str:
        return MULTISPACE_RE.sub(" ", text).strip().lower()

    def _should_attempt_llm(
        self, text: str, current_meta: Mapping[str, object]
    ) -> bool:
        if not (self.use_llm and self.llm_extractor):
            return False

        normalized_text = self._normalize_text_for_llm(text)
        if len(normalized_text) < max(1, int(settings.LLM_MIN_TEXT_LENGTH)):
            return False

        if self._state.has_seen_llm_text(normalized_text):
            return False

        max_calls = int(settings.LLM_MAX_CALLS_PER_VIDEO)
        if max_calls >= 0 and self._state.llm_calls >= max_calls:
            logger.debug(
                "Skipping LLM extraction because per-video budget was exhausted (%d).",
                max_calls,
            )
            return False

        if self.frame_metadata_extractor.is_complete(current_meta):
            logger.debug(
                "Skipping LLM extraction because local extractors already found complete metadata."
            )
            return False

        return True

    def _remaining_llm_budget(self) -> int | None:
        max_calls = int(settings.LLM_MAX_CALLS_PER_VIDEO)
        if max_calls < 0:
            return None
        return max(0, max_calls - self._state.llm_calls)

    def _select_llm_video_text_candidates(self) -> list[str]:
        frame_collection = self._state.frame_collection
        frame_sticker_pixels = self._state.frame_sticker_pixels
        candidates: list[str] = []
        seen: set[str] = set()

        if self.enriched_extractor:
            llm_frames = [
                LLMFrameDataPayload.model_validate(frame_data.model_dump(mode="json"))
                for frame_data in frame_collection
            ]
            aggregated = self.enriched_extractor.aggregate_ocr_texts(
                llm_frames,
                self._state.ocr_text_collection,
            )
            normalized = self._normalize_text_for_llm(aggregated)
            if normalized and len(normalized) >= max(
                1, int(settings.LLM_MIN_TEXT_LENGTH)
            ):
                candidates.append(aggregated)
                seen.add(normalized)

        if len(frame_sticker_pixels) != len(frame_collection):
            raise VideoAnonymizationError(
                "Frame sticker scores are not aligned with the frame collection"
            )
        ranked_frames = [
            frame_data
            for _, frame_data in sorted(
                zip(frame_sticker_pixels, frame_collection),
                key=lambda pair: (
                    pair[0],
                    float(pair[1].ocr_confidence),
                    len(pair[1].ocr_text),
                ),
                reverse=True,
            )
        ]
        for frame_data in ranked_frames:
            text = frame_data.ocr_text.strip()
            normalized = self._normalize_text_for_llm(text)
            if not normalized or normalized in seen:
                continue
            if len(normalized) < max(1, int(settings.LLM_MIN_TEXT_LENGTH)):
                continue
            candidates.append(text)
            seen.add(normalized)
            if len(candidates) >= 2:
                break

        return candidates

    def _llm_candidate_value_is_valid(
        self, key: str, value: object, source_text: str
    ) -> bool:
        if value is None:
            return True
        if not isinstance(value, str):
            return False

        cleaned = value.strip()
        if not cleaned:
            return False

        if key in {"first_name", "last_name"}:
            if len(cleaned) > 40 or native.has_disqualifying_name_tokens(cleaned):
                return False
            candidate_words = re.findall(r"[^\W_]+", cleaned.lower())
            source_words = set(re.findall(r"[^\W_]+", source_text.lower()))
            return bool(candidate_words) and source_words.issuperset(candidate_words)

        if key == "casenumber":
            compact_value = native.compact_case_identifier(cleaned.lower())
            compact_source = native.compact_case_identifier(source_text.lower())
            return bool(compact_value) and compact_value in compact_source

        return True

    def _validate_llm_metadata_candidate(
        self, candidate: Mapping[str, object], source_text: str
    ) -> bool:
        if not self._metadata_has_signal(candidate):
            return False

        for key in (
            "first_name",
            "last_name",
            "casenumber",
        ):
            if not self._llm_candidate_value_is_valid(
                key, candidate.get(key), source_text
            ):
                logger.debug(
                    "Rejecting LLM candidate because %s failed validation.", key
                )
                return False

        return True

    @staticmethod
    def _metadata_has_signal(meta: object) -> bool:
        if not isinstance(meta, Mapping):
            return False
        typed_meta = cast(Mapping[str, object], meta)

        signal_keys = (
            "first_name",
            "last_name",
            "dob",
            "casenumber",
            "gender",
            "examination_date",
            "examination_time",
            "examiner_first_name",
            "examiner_last_name",
            "endoscope_type",
            "endoscope_sn",
        )
        return any(
            (
                (value := typed_meta.get(key)) is not None
                and (not isinstance(value, str) or bool(value.strip()))
            )
            for key in signal_keys
        )

    @staticmethod
    def _resolve_ocr_roi(
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
    ) -> RoiInput:
        if endoscope_data_roi_nested:
            return endoscope_data_roi_nested

        if not endoscope_image_roi:
            return None

        normalized_image_roi = normalize_roi_keys(endoscope_image_roi)
        if not normalized_image_roi:
            return None

        return {"endoscope_image": cast(FlatRoi, normalized_image_roi)}

    @staticmethod
    def _sticker_roi(
        endoscope_image_roi: Mapping[str, object] | None,
    ) -> NormalizedRoi | None:
        """Endoscope image area searched for stickers; None disables detection."""
        if not endoscope_image_roi:
            return None
        normalized = normalize_roi_keys(endoscope_image_roi)
        if normalized is None or normalized["width"] <= 0 or normalized["height"] <= 0:
            # Ranking preference only: masking and OCR handle the ROI separately.
            logger.warning(
                "Sticker detection disabled: unusable endoscope image ROI %s",
                dict(endoscope_image_roi),
            )
            return None
        return normalized

    def _analysis_frame(self, frame: np.ndarray) -> np.ndarray:
        """Equalized grayscale for sampled OCR; exhaustive OCR keeps source pixels."""
        if self._analyzes_every_frame() or frame.ndim == 2:
            return frame
        return cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    @staticmethod
    def _frame_image_for_phi_detection(gray_frame: np.ndarray) -> Image.Image:
        if gray_frame.ndim == 2:
            return Image.fromarray(gray_frame).convert("RGB")
        return Image.fromarray(gray_frame)

    def _detect_phi_regions_for_frame(
        self, gray_frame: np.ndarray
    ) -> list[dict[str, object]]:
        image = self._frame_image_for_phi_detection(gray_frame)
        regions = detect_phi_regions(
            image,
            getattr(self, "region_detector", None),
        )
        phi_regions: list[dict[str, object]] = []
        for x1, y1, x2, y2 in regions:
            width = max(0, int(x2) - int(x1))
            height = max(0, int(y2) - int(y1))
            if width <= 0 or height <= 0:
                continue
            phi_regions.append(
                {
                    "source": "phi_detector",
                    "x": int(x1),
                    "y": int(y1),
                    "width": width,
                    "height": height,
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "confidence": None,
                    "class_id": None,
                }
            )
        return phi_regions

    @staticmethod
    def _observation_source_tags(
        *,
        ocr_roi: RoiInput,
        ocr_text: str,
        metadata_signal: bool,
        phi_regions: list[dict[str, object]],
    ) -> list[str]:
        tags: list[str] = []
        if ocr_roi:
            tags.append("ocr_roi")
        if ocr_text and ocr_text.strip():
            tags.append("east_ocr")
        if metadata_signal:
            tags.append("metadata_signal")
        if phi_regions:
            tags.append("phi_detector")
        return tags

    def _build_frame_observation(
        self,
        *,
        frame_id: int | None,
        gray_frame: np.ndarray,
        ocr_roi: RoiInput,
        ocr_text: str,
        ocr_conf: float,
        frame_metadata: dict[str, object],
        is_sensitive: bool,
        phi_regions: list[dict[str, object]],
    ) -> FrameObservation:
        image_height, image_width = gray_frame.shape[:2]
        metadata_signal = self._metadata_has_signal(frame_metadata)
        return FrameObservation.model_validate(
            {
                "frame_number": frame_id,
                "frame_id": frame_id,
                "image_width": int(image_width),
                "image_height": int(image_height),
                "ocr_roi": ocr_roi,
                "ocr_text": ocr_text,
                "ocr_confidence": float(ocr_conf),
                "metadata_signal": metadata_signal,
                "is_sensitive": bool(is_sensitive),
                "phi_regions": phi_regions,
                "source_tags": self._observation_source_tags(
                    ocr_roi=ocr_roi,
                    ocr_text=ocr_text,
                    metadata_signal=metadata_signal,
                    phi_regions=phi_regions,
                ),
            }
        )

    def _process_frame_result(
        self,
        gray_frame: np.ndarray,
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
        frame_id: int | None = None,
        collect_for_batch: bool = False,
        high_quality_ocr: bool = True,
        sticker: StickerScore | None = None,
    ) -> FrameProcessResult:
        logger.debug(f"Processing frame_id={frame_id or 'unknown'}")
        ocr_roi = self._resolve_ocr_roi(
            endoscope_image_roi,
            endoscope_data_roi_nested,
        )
        frame_metadata: dict[str, object]
        try:
            if self._analyzes_every_frame():
                ocr_roi = None
                ocr_text, ocr_conf, frame_metadata = self._exhaustive_frame_ocr(
                    gray_frame,
                    sticker_detected=sticker is not None and sticker.detected,
                )
            else:
                ocr_text, ocr_conf, frame_metadata = (
                    self.frame_ocr.extract_text_from_frame(
                        gray_frame, ocr_roi, high_quality=high_quality_ocr
                    )
                )
        except ModelUnavailableError:
            self._state.model_failure_requires_mask = True
            ocr_text, ocr_conf = "", 0.0
            frame_metadata = {"model_failure": True}
        sticker_detected = sticker is not None and sticker.detected
        if (
            sticker_detected
            and endoscope_data_roi_nested
            and not self._analyzes_every_frame()
            and not self._state.model_failure_requires_mask
        ):
            # The data-ROI OCR above never sees the endoscope image, where the
            # sticker is. Exhaustive OCR already reads the full frame.
            ocr_text, ocr_conf = self._merge_sticker_ocr(
                gray_frame,
                endoscope_image_roi,
                ocr_text,
                ocr_conf,
                high_quality=high_quality_ocr,
            )
        phi_regions: list[dict[str, object]] = []
        inspect_regions = not self._analyzes_every_frame() or (
            self._state.phi_frames_processed < self._state.phi_sample_limit
            and (frame_id is None or frame_id % self._state.phi_sample_stride == 0)
        )
        if inspect_regions and not self._state.model_failure_requires_mask:
            detector_frame = (
                cv2.cvtColor(gray_frame, cv2.COLOR_BGR2RGB)
                if self._analyzes_every_frame() and gray_frame.ndim == 3
                else gray_frame
            )
            phi_regions = self._detect_phi_regions_for_frame(detector_frame)
            if self._analyzes_every_frame():
                self._state.phi_frames_processed += 1
        frame_metadata = self._metadata_for_ocr_text(ocr_text, frame_metadata)
        is_sensitive = (
            self._state.model_failure_requires_mask
            or self._frame_is_sensitive(frame_metadata, phi_regions)
        )

        if collect_for_batch:
            self._collect_frame_observation(
                frame_id=frame_id,
                gray_frame=gray_frame,
                ocr_roi=ocr_roi,
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
                frame_metadata=frame_metadata,
                is_sensitive=is_sensitive,
                phi_regions=phi_regions,
            )

        if collect_for_batch and ocr_text:
            self._collect_frame_for_batch(
                frame_id=frame_id,
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
                frame_metadata=frame_metadata,
                is_sensitive=is_sensitive,
                phi_regions=phi_regions,
                sticker_pixels=sticker.ranking_pixels if sticker else 0,
            )
        return FrameProcessResult(
            is_sensitive=is_sensitive,
            metadata=frame_metadata,
            ocr_text=ocr_text,
            ocr_confidence=ocr_conf,
        )

    def _merge_sticker_ocr(
        self,
        gray_frame: np.ndarray,
        endoscope_image_roi: Mapping[str, object] | None,
        ocr_text: str,
        ocr_conf: float,
        *,
        high_quality: bool,
    ) -> tuple[str, float]:
        sticker_roi = self._sticker_roi(endoscope_image_roi)
        if sticker_roi is None:
            raise ValueError("Sticker OCR requires a valid endoscope image ROI")
        try:
            sticker_text, sticker_conf, _ = self.frame_ocr.extract_text_from_frame(
                gray_frame,
                {"endoscope_image": cast(FlatRoi, sticker_roi)},
                high_quality=high_quality,
            )
        except ModelUnavailableError:
            self._state.model_failure_requires_mask = True
            return ocr_text, ocr_conf
        if not sticker_text.strip():
            return ocr_text, ocr_conf
        if not ocr_text.strip():
            return sticker_text, sticker_conf
        return f"{ocr_text}\n{sticker_text}", max(ocr_conf, sticker_conf)

    def _screening_active(self) -> bool:
        return (
            self.sampling_profile.ocr_screening and self._state.screen_roi is not None
        )

    def _exhaustive_frame_ocr(
        self, frame: np.ndarray, *, sticker_detected: bool = False
    ) -> tuple[str, float, dict[str, object]]:
        state = self._state
        previous = state.previous_ocr_frame
        result = state.previous_ocr_result
        if (
            previous is not None
            and result is not None
            and np.array_equal(previous, frame)
        ):
            state.ocr_cache_hits += 1
            return result[0], result[1], dict(result[2])
        decision = None
        screen_roi = state.screen_roi if self.sampling_profile.ocr_screening else None
        if screen_roi is not None:
            reference = state.screen_reference
            decision = screen_frame(
                frame,
                screen_roi,
                sticker_detected=sticker_detected,
                reference=reference,
                max_reuse_frames=self.sampling_profile.screened_max_reuse_frames,
            )
            counts = state.screen_decisions
            counts[decision.reason] = counts.get(decision.reason, 0) + 1
            if (
                not decision.requires_ocr
                and result is not None
                and reference is not None
            ):
                state.screen_reference = replace(
                    reference, frames_since_ocr=reference.frames_since_ocr + 1
                )
                return result[0], result[1], dict(result[2])
        result = self.frame_ocr.extract_text_with_rapidocr(frame)
        state.record_ocr(frame.copy(), result)
        if decision is not None:
            # Only a clean inside-body OCR result may be reused by later frames.
            state.screen_reference = (
                ScreenReference(
                    frame_shape=frame.shape,
                    overlay_pixels=decision.overlay_pixels,
                    frames_since_ocr=0,
                )
                if decision.clean_inside
                else None
            )
        return result[0], result[1], dict(result[2])

    def _metadata_for_ocr_text(
        self,
        ocr_text: str,
        frame_metadata: dict[str, object],
    ) -> dict[str, object]:
        state = self._state
        cache = state.metadata_text_cache if self._analyzes_every_frame() else None
        if cache is not None and ocr_text in cache:
            cache.move_to_end(ocr_text)
        elif ocr_text:
            meta_unified = self._unified_metadata_extract(ocr_text)
            frame_metadata = self.frame_metadata_extractor.merge_metadata(
                frame_metadata, meta_unified
            )
            if cache is not None:
                cache[ocr_text] = None
                if len(cache) > self.sampling_profile.max_retained_texts:
                    cache.popitem(last=False)
        sensitive_meta = state.sensitive_meta
        sensitive_meta.safe_update(frame_metadata)
        return sensitive_meta.to_dict()

    def _frame_is_sensitive(
        self,
        frame_metadata: dict[str, object],
        phi_regions: list[dict[str, object]],
    ) -> bool:
        return self.frame_metadata_extractor.is_sensitive_content(
            frame_metadata
        ) or bool(phi_regions)

    def _collect_frame_observation(
        self,
        *,
        frame_id: int | None,
        gray_frame: np.ndarray,
        ocr_roi: RoiInput,
        ocr_text: str,
        ocr_conf: float,
        frame_metadata: dict[str, object],
        is_sensitive: bool,
        phi_regions: list[dict[str, object]],
    ) -> None:
        frame_observations = self._state.frame_observations
        if (
            self._analyzes_every_frame()
            and len(frame_observations)
            >= self.sampling_profile.max_retained_observations
        ):
            raise VideoAnonymizationError(
                "Frame observation capacity exceeded; analysis is incomplete"
            )
        frame_observations.append(
            self._build_frame_observation(
                frame_id=frame_id,
                gray_frame=gray_frame,
                ocr_roi=ocr_roi,
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
                frame_metadata=frame_metadata,
                is_sensitive=is_sensitive,
                phi_regions=phi_regions,
            )
        )

    def _collect_frame_for_batch(
        self,
        *,
        frame_id: int | None,
        ocr_text: str,
        ocr_conf: float,
        frame_metadata: dict[str, object],
        is_sensitive: bool,
        phi_regions: list[dict[str, object]],
        sticker_pixels: int = 0,
    ) -> None:
        frame_collection = self._state.frame_collection
        frame_sticker_pixels = self._state.frame_sticker_pixels
        ocr_text_collection = self._state.ocr_text_collection
        if sticker_pixels < 0:
            raise ValueError(
                f"Sticker pixels must be non-negative, got {sticker_pixels}"
            )
        if self._analyzes_every_frame():
            if ocr_text in ocr_text_collection:
                return
            if len(frame_collection) >= self.sampling_profile.max_retained_texts:
                # Metadata has already been collected from every text. Retain only
                # the strongest bounded candidates for optional video-level LLM use.
                def strength(i: int) -> tuple[int, float]:
                    return (
                        frame_sticker_pixels[i],
                        frame_collection[i].ocr_confidence,
                    )

                weakest = min(range(len(frame_collection)), key=strength)
                if (sticker_pixels, ocr_conf) <= strength(weakest):
                    return
                del frame_collection[weakest]
                del ocr_text_collection[weakest]
                del frame_sticker_pixels[weakest]
        frame_collection.append(
            FrameCollectionItem.model_validate(
                {
                    "frame_id": frame_id,
                    "frame_number": frame_id,
                    "ocr_text": ocr_text,
                    "ocr_confidence": ocr_conf,
                    "meta": frame_metadata,
                    "is_sensitive": is_sensitive,
                    "phi_regions": phi_regions,
                }
            )
        )
        ocr_text_collection.append(ocr_text)
        frame_sticker_pixels.append(sticker_pixels)

    def _process_frame_single(
        self,
        gray_frame: np.ndarray,
        endoscope_image_roi: Mapping[str, object] | None,
        endoscope_data_roi_nested: dict[str, dict[str, int | None]] | None,
        frame_id: int | None = None,
        collect_for_batch: bool = False,
        high_quality_ocr: bool = True,
    ) -> tuple[bool, dict[str, object], str, float]:
        return self._process_frame_result(
            gray_frame=gray_frame,
            endoscope_image_roi=endoscope_image_roi,
            endoscope_data_roi_nested=endoscope_data_roi_nested,
            frame_id=frame_id,
            collect_for_batch=collect_for_batch,
            high_quality_ocr=high_quality_ocr,
        ).as_legacy_tuple()

    def video_ocr_stream(
        self, frame_paths: list[Path]
    ) -> Generator[tuple[str, float], None, None]:
        for fp in frame_paths:
            img = Image.open(fp).convert("L")
            frame_array = np.array(img)

            ocr_text, avg_conf, _ = self.frame_ocr.extract_text_from_frame(
                frame_array,
                roi=None,
                high_quality=True,
            )

            if not ocr_text.strip():
                continue

            yield ocr_text, avg_conf

    def extract_metadata(self, text: str) -> dict[str, object]:
        if not text or not text.strip():
            return {}

        for backend in settings.METADATA_MODEL_ORDER:
            try:
                if backend == "llm":
                    extractor = self.llm_extractor
                    if not getattr(self, "use_llm", False) or extractor is None:
                        continue
                    result = extractor.extract_metadata(text)
                    meta: dict[str, object] = (
                        result.to_dict() if result is not None else {}
                    )
                else:
                    meta = dict(self.patient_data_extractor(text))
            except (SensitiveMetaResolutionError, ModelCleanupError):
                raise
            except Exception as exc:
                logger.warning(
                    "Metadata block %s failed (%s)", backend, type(exc).__name__
                )
                continue
            if self._metadata_has_signal(meta):
                return meta
        return {}

    def _extract_enriched_metadata_batch(self) -> dict[str, object]:
        if not self.use_llm:
            logger.debug("Batch enrichment disabled because LLM is not enabled.")
            return {}

        if not self._state.frame_collection:
            logger.warning("Keine Frame-Daten für Batch-Extraktion gesammelt")
            return {}

        logger.info(
            f"Extracting enriched metadata from {len(self._state.frame_collection)} collected frames"
        )
        try:
            self._ensure_batch_llm_components()

            remaining_budget = self._remaining_llm_budget()
            if remaining_budget is not None and remaining_budget <= 0:
                logger.debug(
                    "Skipping batch enrichment because LLM budget is exhausted."
                )
                return {}

            text_candidates = self._select_llm_video_text_candidates()
            if not text_candidates:
                logger.debug(
                    "Skipping batch enrichment because no viable text candidate was found."
                )
                return {}

            attempts_allowed = (
                2 if remaining_budget is None else min(remaining_budget, 2)
            )
            validated_meta = self._first_valid_llm_candidate(
                text_candidates=text_candidates,
                attempts_allowed=attempts_allowed,
            )

            if validated_meta:
                logger.info(
                    "✅ Enriched metadata extraction successful: %d fields",
                    len(validated_meta),
                )
                return validated_meta

            logger.info("Video-level LLM extraction produced no validated metadata.")
            return {}
        except (SensitiveMetaResolutionError, ModelCleanupError):
            raise
        except Exception as exc:
            logger.warning(
                "Batch enrichment failed softly (returning empty metadata): %s",
                exc,
            )
            return {}

    def _ensure_batch_llm_components(self) -> None:
        if not self.frame_sampling_optimizer:
            self.frame_sampling_optimizer = FrameSamplingOptimizer()
        if not self.llm_extractor:
            self.llm_extractor = LLMFactory.create_metadata_extractor()
        if not self.enriched_extractor:
            self.enriched_extractor = EnrichedMetadataExtractor(
                llm_extractor=self.llm_extractor,
                frame_optimizer=self.frame_sampling_optimizer,
            )

    def _first_valid_llm_candidate(
        self,
        *,
        text_candidates: list[str],
        attempts_allowed: int,
    ) -> dict[str, object]:
        for idx, text in enumerate(text_candidates[:attempts_allowed], start=1):
            candidate = self._extract_llm_candidate(text, idx, attempts_allowed)
            if not candidate:
                continue
            if self._validate_llm_metadata_candidate(candidate, text):
                return candidate
            logger.info(
                "Discarding video-level LLM result from attempt %d because validation failed.",
                idx,
            )
        return {}

    def _extract_llm_candidate(
        self,
        text: str,
        attempt_idx: int,
        attempts_allowed: int,
    ) -> dict[str, object]:
        normalized = self._normalize_text_for_llm(text)
        self._state.record_llm_call(normalized)
        logger.info(
            "Running video-level LLM extraction attempt %d/%d on aggregated OCR text.",
            attempt_idx,
            attempts_allowed,
        )
        if self.llm_extractor is None:
            return {}
        meta_obj = self.llm_extractor.extract_metadata(text)
        if meta_obj is None:
            return {}
        return meta_obj.to_dict()

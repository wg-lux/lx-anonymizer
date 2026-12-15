import hashlib
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Lock
from typing import Optional, Protocol, cast

import gender_guesser.detector as gender_detector  # type: ignore[import-untyped]
import pymupdf  # type: ignore[import-untyped]
from faker import Faker
from lx_dtypes.models.meta.ReportMeta import (
    ReportAnonymizerProvenance,
    ReportMeta,
    ReportProcessRequest,
    ReportProcessResult,
    ReportReaderFlags,
    ReportRedactionSummary,
)
from PIL import Image

from lx_anonymizer import __version__ as lx_anonymizer_version
from lx_anonymizer._native import native
from lx_anonymizer.anonymization.anonymizer import Anonymizer
from lx_anonymizer.anonymization.sensitive_region_cropper import (
    SensitiveRegionCropper,
)
from lx_anonymizer.config import settings
from lx_anonymizer.image_processing.pdf_operations import convert_pdf_to_images
from lx_anonymizer.llm.factory import LLMFactory
from lx_anonymizer.metrics_provenance import build_anonymizer_provenance
from lx_anonymizer.model_adapters import (
    OCRCorrectionFactory,
    ReportMetadataFactory,
    ReportOCRFactory,
    text_has_signal,
)
from lx_anonymizer.model_loading import ModelBlock, ModelChain, ModelCleanupError
from lx_anonymizer.paper_metrics import build_report_paper_evaluation_metrics
from lx_anonymizer.report_contracts import (
    AnonymizationArtifactError,
    ArtifactAlreadyExistsError,
    OperationDeadlineExceededError,
    ReportAnonymizationPhase,
    ReportAnonymizationError,
    ReportAnonymizationErrorCode,
    ReportExtractionEvidence,
    ProviderUnavailableError,
    ReportAnonymizationProvenance,
    ReportAnonymizationRequest,
    ReportAnonymizationResult,
    ReportArtifactValidation,
    ReportContractError,
    SourceIdentityMismatchError,
)
from lx_anonymizer.report_reader.extraction import (
    LLMExtractorProtocol,
    ReportReaderExtractionMixin,
)
from lx_anonymizer.report_reader.settings import get_report_reader_settings
from lx_anonymizer.sensitive_meta_interface import SensitiveMeta, sensitive_meta_to_dict
from lx_anonymizer.setup.custom_logger import logger
from lx_anonymizer.text_detection.phi_region_detector import PhiRegionDetector


class _PdfValidationPage(Protocol):
    def get_text(self) -> str: ...


class _PdfValidationDocument(Protocol):
    is_pdf: bool
    needs_pass: bool
    page_count: int
    is_repaired: bool

    def load_page(self, page_number: int) -> _PdfValidationPage: ...

    def close(self) -> None: ...


class PatientPseudonymResolver(Protocol):
    """Resolve the application-owned display pseudonym for extracted metadata."""

    def __call__(self, sensitive_meta: SensitiveMeta) -> tuple[str, str]: ...


class ReportReader(ReportReaderExtractionMixin):
    _state: native.ReportReaderRunState

    _SUPPORTED_FLAG_KEYS = {
        "patient_info_line",
        "endoscope_info_line",
        "examiner_info_line",
        "cut_off_below",
        "cut_off_above",
    }

    def __init__(
        self,
        report_root_path: Optional[str] = None,
        locale: Optional[str] = None,
        employee_first_names: Sequence[str] | None = None,
        employee_last_names: Sequence[str] | None = None,
        flags: Mapping[str, object] | None = None,
        text_date_format: Optional[str] = None,
        region_detector: PhiRegionDetector | None = None,
        patient_pseudonym_resolver: PatientPseudonymResolver | None = None,
    ):
        """
        Initialize the report reader.

        Args:
            report_root_path: Optional root path for report files.
            locale: Faker locale used for anonymization replacements.
            employee_first_names: Optional caller-provided employee first names.
            employee_last_names: Optional caller-provided employee last names.
            flags: Optional report parsing/anonymization flags.
                Supported keys (all optional; missing keys fall back to defaults):
                - ``patient_info_line``: str marker for patient info line detection
                - ``endoscope_info_line``: str marker for endoscope info detection
                - ``examiner_info_line``: str marker for examiner info detection
                - ``cut_off_below``: list[str] (or str) markers for lower text cut-off
                - ``cut_off_above``: list[str] (or str) markers for upper text cut-off
                Behavior:
                - If ``flags`` is passed, it is merged with report-reader settings.
                - Unknown keys are preserved for compatibility, but logged.
            text_date_format: Date format string used during text anonymization.
        """
        self.report_root_path = report_root_path
        report_settings = get_report_reader_settings()

        self.locale = locale if locale is not None else report_settings.locale
        self.text_date_format = (
            text_date_format
            if text_date_format is not None
            else report_settings.text_date_format
        )
        self.employee_first_names = employee_first_names
        self.employee_last_names = employee_last_names
        self.flags = self._resolve_flags(flags)
        self.fake = Faker(locale=self.locale)
        self.gender_detector = gender_detector.Detector(case_sensitive=True)
        self.patient_pseudonym_resolver = patient_pseudonym_resolver

        # Initialize sensitive region cropper
        self.sensitive_cropper = SensitiveRegionCropper()

        # Initialize Anonymizer
        self.anonymizer = Anonymizer(region_detector=region_detector)

        # Initialize provider-backed extractor
        self.llm_extractor: LLMExtractorProtocol | None = None
        self.llm_available = False
        self.ollama_available = False

        self._report_run_lock = Lock()
        self._reset_run_state()

        if not settings.LLM_ENABLED:
            logger.info(
                "LLM processing is disabled; ReportReader will use the "
                "SpaCy/regex report metadata backend."
            )
        else:
            self._initialize_llm_extractor()

    @property
    def sensitive_meta(self) -> SensitiveMeta:
        metadata = self._state.sensitive_meta
        if metadata is None:
            raise RuntimeError("Report run state has no sensitive metadata model")
        return metadata

    @sensitive_meta.setter
    def sensitive_meta(self, value: SensitiveMeta) -> None:
        self._state.sensitive_meta = value

    def _reset_run_state(self) -> None:
        self._state = native.create_report_reader_run_state(SensitiveMeta())

    def _initialize_llm_extractor(self) -> None:
        """Initialize the configured provider or retain the local safe fallback."""
        try:
            extractor = LLMFactory.create_metadata_extractor()

            # Check if models are available
            if extractor.current_model:
                self.llm_extractor = extractor
                self.llm_available = True
                self.ollama_available = settings.LLM_PROVIDER == "ollama"
                logger.info(
                    "LLM features enabled for ReportReader via provider %s",
                    settings.LLM_PROVIDER,
                )
            else:
                logger.warning(
                    "Provider %s has no available models, LLM extraction disabled for ReportReader",
                    settings.LLM_PROVIDER,
                )
                self.llm_available = False
                self.ollama_available = False
                self.llm_extractor = None

        except Exception:
            logger.warning("report_provider_unavailable fallback=spacy_regex")
            self.llm_available = False
            self.ollama_available = False
            self.llm_extractor = None

    def extract_report_meta(
        self,
        text: str,
        pdf_path: str | os.PathLike[str] | Path | None,
    ) -> dict[str, object]:
        """Load local report models lazily inside a deadline-owned worker."""
        with ModelChain(
            [
                ModelBlock(
                    f"spacy:{settings.SPACY_MODEL}",
                    ReportMetadataFactory(settings.model_copy(deep=True), self.flags),
                    settings.MODEL_BLOCK_TIMEOUT,
                )
            ]
        ) as chain:
            payload = chain.run(text)
        self.sensitive_meta.safe_update(payload)
        return self._merge_report_meta(
            payload,
            self._partial_report_meta(
                {
                    "pdf_hash": self.pdf_hash_file(pdf_path) if pdf_path else None,
                }
            ),
        )

    @classmethod
    def _resolve_flags(cls, flags: object | None) -> ReportReaderFlags:
        """
        Merge caller-provided flags with defaults and normalize expected types.

        This keeps initialization robust when callers provide only a subset of flags.
        """
        if flags is not None and not isinstance(flags, Mapping):
            raise TypeError("flags must be a mapping")

        typed_flags = cast(Mapping[object, object], flags)
        default_flags = get_report_reader_settings().flags
        merged: dict[str, object] = default_flags.model_dump()
        provided = (
            {str(key): value for key, value in typed_flags.items()}
            if flags is not None
            else {}
        )

        unknown_keys = [k for k in provided.keys() if k not in cls._SUPPORTED_FLAG_KEYS]
        if unknown_keys:
            logger.warning("report_unknown_flags count=%d", len(unknown_keys))

        merged.update(provided)
        resolved = ReportReaderFlags.model_validate(merged)
        return resolved

    @staticmethod
    def _partial_report_meta(data: Mapping[str, object]) -> dict[str, object]:
        """Build a ReportMeta update from fields already validated at the boundary."""
        return dict(data)

    @staticmethod
    def _validated_report_meta(data: Mapping[str, object]) -> dict[str, object]:
        """Validate ReportReader-owned keys while ignoring SensitiveMeta extras."""
        aliases = getattr(ReportMeta, "_LEGACY_FIELD_ALIASES", {})
        report_meta_keys = set(ReportMeta.model_fields) | set(aliases)
        crop_default_marker = "__report_reader_default__"
        payload = {
            str(key): value
            for key, value in data.items()
            if str(key) in report_meta_keys
            and not (str(key) == "cropped_regions" and value is None)
            and str(key) != "sensitive_meta_state"
        }
        if not payload.get("cropped_regions"):
            payload["cropped_regions"] = {crop_default_marker: []}
        report_meta = ReportMeta.model_validate(payload).to_report_reader_dict()
        if report_meta.get("cropped_regions") == {crop_default_marker: []}:
            report_meta["cropped_regions"] = {}
        return report_meta

    @classmethod
    def _merge_report_meta(
        cls,
        report_meta: Mapping[str, object],
        update: ReportMeta | Mapping[str, object],
    ) -> dict[str, object]:
        """Merge a typed report metadata update into an existing metadata dict."""
        merged = dict(report_meta)
        if isinstance(update, ReportMeta):
            update_payload: dict[str, object] = update.model_dump(
                mode="json", exclude_none=True, exclude_unset=True
            )
            explicit_nulls = {
                field_name: None
                for field_name in update.__pydantic_fields_set__
                if getattr(update, field_name) is None
            }
            merged.update(update_payload | explicit_nulls)
        else:
            merged.update(update)
        return cls._validated_report_meta(merged)

    @staticmethod
    def _report_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _report_file_identity(path: Path) -> tuple[int, int, int, int]:
        stat_result = path.stat(follow_symlinks=False)
        return (
            int(stat_result.st_dev),
            int(stat_result.st_ino),
            int(stat_result.st_size),
            int(stat_result.st_mtime_ns),
        )

    @staticmethod
    def _sync_file(path: Path) -> None:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())

    @staticmethod
    def _sync_directory_best_effort(path: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            return
        finally:
            os.close(descriptor)

    @staticmethod
    def _sensitive_meta_from_report_output(
        report_meta: Mapping[str, object],
    ) -> SensitiveMeta:
        """Project clinical fields from report output that also has diagnostics."""
        sensitive_meta = SensitiveMeta()
        sensitive_meta.safe_update(report_meta)
        return sensitive_meta

    def process_report(
        self,
        request: ReportAnonymizationRequest,
    ) -> ReportAnonymizationResult:
        from lx_anonymizer.llm.llm_extractor import LLMMetadataExtractor

        with self._own_report_reader():
            extractor = getattr(self, "llm_extractor", None)
            chain = (
                extractor.model_chain
                if isinstance(extractor, LLMMetadataExtractor)
                else None
            )
            try:
                try:
                    self._reset_run_state()
                    if chain is not None:
                        chain.reset()
                    return self._process_report_owned(request)
                finally:
                    if chain is not None:
                        chain.close()
            except ReportAnonymizationError as exc:
                # The public worker boundary must also suppress third-party causes.
                for error_type in (
                    AnonymizationArtifactError,
                    ArtifactAlreadyExistsError,
                    OperationDeadlineExceededError,
                    ProviderUnavailableError,
                    ReportContractError,
                    SourceIdentityMismatchError,
                ):
                    if type(exc) is error_type:
                        raise error_type(
                            f"report processing failed: {error_type.__name__}"
                        ) from None
                raise ReportAnonymizationError("report processing failed") from None
            except ModelCleanupError:
                raise ModelCleanupError("report model cleanup failed") from None
            except Exception:
                raise AnonymizationArtifactError("report processing failed") from None

    def _process_report_owned(
        self,
        request: ReportAnonymizationRequest,
    ) -> ReportAnonymizationResult:
        """Process one immutable report snapshot into an attempt-local artifact.

        This is the canonical report-anonymization API.
        """
        self._raise_if_report_deadline_expired(
            request,
            phase=ReportAnonymizationPhase.VALIDATE_REQUEST,
        )
        if (
            request.output_directory.is_symlink()
            or not request.output_directory.is_dir()
        ):
            raise AnonymizationArtifactError(
                "attempt output directory is no longer a regular directory"
            )
        source_identity_before = self._report_file_identity(request.source_path)
        if source_identity_before[2] != request.source_size_bytes:
            raise SourceIdentityMismatchError(
                "source size does not match ReportAnonymizationRequest"
            )
        if self._report_file_sha256(request.source_path) != request.source_sha256:
            raise SourceIdentityMismatchError(
                "source hash does not match ReportAnonymizationRequest"
            )

        attempt_name = str(request.attempt_id)
        temporary_path = request.output_directory / f".{attempt_name}.part.pdf"
        artifact_path = request.output_directory / f"{attempt_name}.pdf"
        if (
            temporary_path.exists()
            or temporary_path.is_symlink()
            or artifact_path.exists()
            or artifact_path.is_symlink()
        ):
            raise ArtifactAlreadyExistsError(
                f"attempt output already exists: {attempt_name}"
            )

        state = self._state
        process_request = ReportProcessRequest(
            pdf_path=request.source_path,
            image_path=None,
            use_ensemble=request.options.use_ensemble,
            verbose=request.options.verbose,
            use_llm=request.options.use_llm,
            text=None,
            create_anonymized_pdf=True,
            anonymized_pdf_output_path=temporary_path,
        )
        succeeded = False
        try:
            self._raise_if_report_deadline_expired(
                request,
                phase=ReportAnonymizationPhase.EXTRACT_TEXT,
            )
            process_result = self._process_request_with_state(process_request)
            from lx_anonymizer.llm.llm_extractor import LLMMetadataExtractor

            extractor = getattr(self, "llm_extractor", None)
            if (
                isinstance(extractor, LLMMetadataExtractor)
                and extractor.model_chain is not None
            ):
                # Reap model workers before making the validated candidate visible.
                extractor.model_chain.close()
            self._raise_if_report_deadline_expired(
                request,
                phase=ReportAnonymizationPhase.VALIDATE_ARTIFACT,
            )
            produced_path = process_result.anonymized_pdf_path
            if (
                produced_path is None
                or produced_path.resolve() != temporary_path.resolve()
            ):
                raise AnonymizationArtifactError(
                    "report pipeline did not return the assigned attempt artifact"
                )
            if not temporary_path.is_file() or temporary_path.is_symlink():
                raise AnonymizationArtifactError(
                    "report pipeline did not produce a regular PDF artifact"
                )
            artifact_validation = self._validate_report_pdf_artifact(temporary_path)

            source_identity_after = self._report_file_identity(request.source_path)
            if source_identity_after != source_identity_before:
                raise SourceIdentityMismatchError(
                    "source identity changed during report anonymization"
                )
            if self._report_file_sha256(request.source_path) != request.source_sha256:
                raise SourceIdentityMismatchError(
                    "source content changed during report anonymization"
                )

            evidence = state.extraction_evidence
            if evidence is None:
                raise AnonymizationArtifactError("metadata extraction evidence missing")
            artifact_size = temporary_path.stat().st_size
            artifact_sha256 = self._report_file_sha256(temporary_path)
            self._sync_file(temporary_path)
            self._raise_if_report_deadline_expired(
                request,
                phase=ReportAnonymizationPhase.WRITE_ARTIFACT,
            )
            try:
                os.link(temporary_path, artifact_path)
            except FileExistsError as exc:
                raise ArtifactAlreadyExistsError(
                    f"attempt output already exists: {attempt_name}"
                ) from exc
            temporary_path.unlink()
            self._sync_directory_best_effort(request.output_directory)
            provenance_payload = process_result.report_meta.get("anonymizer_provenance")
            legacy_provenance = ReportAnonymizerProvenance.model_validate(
                provenance_payload if isinstance(provenance_payload, Mapping) else {}
            )
            used_llm = evidence.backend == "configured_llm"
            anonymizer_version = legacy_provenance.anonymizer_version
            if anonymizer_version == "unknown":
                anonymizer_version = lx_anonymizer_version
            result = ReportAnonymizationResult(
                attempt_id=request.attempt_id,
                source_sha256=request.source_sha256,
                original_text=process_result.text,
                anonymized_text=process_result.anonymized_text,
                extracted_metadata=self._sensitive_meta_from_report_output(
                    process_result.report_meta
                ),
                artifact_path=artifact_path,
                artifact_sha256=artifact_sha256,
                artifact_size_bytes=artifact_size,
                artifact_validation=artifact_validation,
                extraction_evidence=evidence,
                provenance=ReportAnonymizationProvenance(
                    anonymizer_version=anonymizer_version,
                    detector_sources=tuple(legacy_provenance.detector_sources),
                    model_names=tuple(legacy_provenance.model_names),
                    model_versions=dict(legacy_provenance.model_versions),
                    proposal_counts=dict(legacy_provenance.proposal_counts),
                    used_llm=used_llm,
                    deterministic=not used_llm,
                ),
            )
            succeeded = True
            return result
        finally:
            if not succeeded:
                temporary_path.unlink(missing_ok=True)

    def process(
        self,
        request: ReportAnonymizationRequest,
    ) -> ReportAnonymizationResult:
        """Process a typed request using the shared processing-strand shape."""
        return self.process_report(request)

    @staticmethod
    def _raise_if_report_deadline_expired(
        request: ReportAnonymizationRequest,
        *,
        phase: ReportAnonymizationPhase,
    ) -> None:
        deadline = request.deadline_monotonic_ns
        if deadline is not None and time.monotonic_ns() >= deadline:
            raise OperationDeadlineExceededError(
                f"report anonymization deadline exceeded before {phase.value}"
            )

    @staticmethod
    def _validate_report_pdf_artifact(path: Path) -> ReportArtifactValidation:
        try:
            document = cast(_PdfValidationDocument, pymupdf.open(str(path)))
            try:
                if not bool(document.is_pdf):
                    raise AnonymizationArtifactError(
                        "report pipeline output is not a PDF document"
                    )
                if bool(document.needs_pass):
                    raise AnonymizationArtifactError(
                        "report pipeline output must not be password protected"
                    )
                page_count = int(document.page_count)
                if page_count <= 0:
                    raise AnonymizationArtifactError(
                        "report pipeline output has no pages"
                    )
                for page_number in range(page_count):
                    document.load_page(page_number).get_text()
                repaired = bool(document.is_repaired)
            finally:
                document.close()
        except AnonymizationArtifactError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise AnonymizationArtifactError(
                "report pipeline produced a structurally invalid PDF artifact"
            ) from exc

        if repaired:
            raise AnonymizationArtifactError(
                "report pipeline produced a PDF requiring structural repair"
            )
        return ReportArtifactValidation(
            page_count=page_count,
            repaired=False,
        )

    def _process_report_request(
        self, request: ReportProcessRequest
    ) -> ReportProcessResult:
        self._reset_run_state()
        return self._process_request_with_state(request)

    def _process_request_with_state(
        self, request: ReportProcessRequest
    ) -> ReportProcessResult:
        source_text = self._load_report_text(request)
        if source_text is None:
            return self._empty_process_result(request)

        text = self._apply_ocr_fallback_if_needed(source_text, request)
        if len(text.strip()) < 10 and not self._is_text_only_request(request):
            logger.error(
                "OCR fallback produced very short/no text, cannot proceed with "
                "metadata extraction."
            )
            original = self.read_pdf(request.pdf_path) if request.pdf_path else text
            return ReportProcessResult(
                text=original,
                anonymized_text=original,
                report_meta={},
                anonymized_pdf_path=request.pdf_path,
            )

        use_provider_llm = self._should_use_provider_llm(request)
        report_meta = self._extract_or_default_report_meta(
            text=text,
            pdf_path=request.pdf_path,
            use_provider_llm=use_provider_llm,
        )

        sensitive_meta = self.sensitive_meta
        patient_pseudonym = (
            self.patient_pseudonym_resolver(sensitive_meta)
            if self.patient_pseudonym_resolver is not None
            else None
        )
        anonymized_text = self.anonymize_report(
            text=text,
            report_meta=report_meta,
            patient_pseudonym=patient_pseudonym,
        )
        anonymized_pdf_path, report_meta = self._maybe_create_anonymized_pdf(
            request=request,
            report_meta=report_meta,
        )
        report_meta = self._finalize_report_meta(
            report_meta=report_meta,
            text=text,
            anonymized_text=anonymized_text,
            pdf_path=request.pdf_path,
            use_provider_llm=use_provider_llm,
        )

        sensitive_meta.safe_update(report_meta)
        return ReportProcessResult(
            text=text,
            anonymized_text=anonymized_text,
            report_meta=self._build_final_report_output_meta(report_meta),
            anonymized_pdf_path=anonymized_pdf_path,
        )

    @staticmethod
    def _is_text_only_request(request: ReportProcessRequest) -> bool:
        return (
            request.text is not None and not request.pdf_path and not request.image_path
        )

    def _build_final_report_output_meta(
        self, report_meta: Mapping[str, object]
    ) -> dict[str, object]:
        payload = sensitive_meta_to_dict(self.sensitive_meta)
        payload.update(report_meta)
        payload["paper_evaluation_metrics"] = build_report_paper_evaluation_metrics(
            report_meta
        ).model_dump(mode="json")
        return payload

    @staticmethod
    def _empty_process_result(
        request: ReportProcessRequest,
    ) -> ReportProcessResult:
        fallback_path = request.pdf_path or request.image_path or Path("")
        return ReportProcessResult(
            text="",
            anonymized_text="",
            report_meta={},
            anonymized_pdf_path=fallback_path,
        )

    def _load_report_text(self, request: ReportProcessRequest) -> str | None:
        if request.text is not None:
            return request.text
        if request.pdf_path:
            if not request.pdf_path.exists():
                logger.error("report_pdf_missing")
                return None
            return self.read_pdf(request.pdf_path)
        if request.image_path:
            if not request.image_path.exists():
                logger.error("report_image_missing")
                return None
            logger.info("report_image_read_started")
            return self._ocr_single_image(request.image_path)
        return None

    def _ocr_single_image(self, image_path: Path) -> str | None:
        try:
            pil_image = Image.open(image_path)
        except OSError:
            logger.error("report_image_read_failed")
            return None
        with pil_image:
            return self._ocr_image(pil_image, page_num=1, use_ensemble=True)

    def _apply_ocr_fallback_if_needed(
        self, text: str, request: ReportProcessRequest
    ) -> str:
        if self._is_text_only_request(request):
            logger.debug(
                "Skipping OCR fallback for text-only input "
                "(no pdf_path/image_path provided)."
            )
            return text
        if len(text.strip()) >= 50:
            return text

        logger.info(
            "Short/No text detected by pdfplumber (%d chars), applying OCR fallback.",
            len(text.strip()),
        )
        images = self._load_images_for_ocr(request)
        if not images:
            return text

        ocr_text = self._ocr_images(images, use_ensemble=request.use_ensemble)
        logger.info("report_ocr_complete chars=%d", len(ocr_text))
        return self._correct_ocr_text_if_enabled(ocr_text)

    def _load_images_for_ocr(self, request: ReportProcessRequest) -> list[Image.Image]:
        if request.pdf_path:
            logger.info("report_pdf_render_started")
            return convert_pdf_to_images(request.pdf_path)
        if request.image_path:
            try:
                return [Image.open(request.image_path)]
            except OSError:
                logger.error("report_image_open_failed")
        return []

    def _ocr_images(self, images: list[Image.Image], *, use_ensemble: bool) -> str:
        parts: list[str] = []
        for idx, pil_image in enumerate(images, start=1):
            logger.info("Processing page %d with OCR...", idx)
            ocr_part = self._ocr_image(
                pil_image, page_num=idx, use_ensemble=use_ensemble
            )
            if ocr_part:
                parts.append(ocr_part)
        return " ".join(parts).strip()

    def _ocr_image(
        self, pil_image: Image.Image, *, page_num: int, use_ensemble: bool
    ) -> str:
        config = settings.model_copy(deep=True)
        blocks = [
            ModelBlock(
                name,
                ReportOCRFactory(name, config),
                config.MODEL_BLOCK_TIMEOUT,
                text_has_signal,
            )
            for name in config.REPORT_OCR_MODEL_ORDER
            if (name != "ensemble" or use_ensemble)
            and (name != "vision" or (config.LLM_ENABLED and config.OLLAMA_OCR_ENABLED))
        ]
        if not blocks:
            raise ValueError("No enabled report OCR blocks")
        with ModelChain(blocks) as chain:
            result = chain.run(pil_image)
            logger.info(
                "Report OCR page=%d models_used=%s", page_num, sorted(chain.used)
            )
            return result

    def _correct_ocr_text_if_enabled(self, text: str) -> str:
        if not text:
            return text
        if len(text.strip()) < int(settings.REPORT_OCR_CORRECTION_MIN_TEXT_LENGTH):
            logger.info(
                "Skipping LLM OCR correction for short OCR text (%d chars).",
                len(text.strip()),
            )
            return text
        if not getattr(self, "llm_available", False):
            logger.info("Skipping LLM correction for OCR text: provider unavailable")
            return text

        logger.info(
            "Applying LLM correction to OCR text via provider %s",
            settings.LLM_PROVIDER,
        )
        try:
            with ModelChain(
                [
                    ModelBlock(
                        "ocr_correction",
                        OCRCorrectionFactory(settings.model_copy(deep=True)),
                        settings.MODEL_BLOCK_TIMEOUT,
                    )
                ]
            ) as chain:
                corrected = chain.run(text)
        except ModelCleanupError:
            raise
        except Exception:
            logger.warning("report_ocr_correction_failed")
            return text

        if corrected and corrected != text and len(corrected) > 0.5 * len(text):
            logger.info("OCR text successfully corrected by LLM.")
            return corrected
        if corrected == text:
            logger.info("LLM correction resulted in the same text.")
        else:
            logger.warning(
                "LLM OCR correction failed or produced poor result, "
                "using original OCR text."
            )
        return text

    def _should_use_provider_llm(self, request: ReportProcessRequest) -> bool:
        requested = settings.LLM_ENABLED if request.use_llm is None else request.use_llm
        if requested and not self.llm_available:
            logger.warning(
                "LLM report processing was requested but the configured provider "
                "is unavailable; using SpaCy/regex metadata extraction."
            )
        return requested and self.llm_available

    def _extract_or_default_report_meta(
        self, *, text: str, pdf_path: Path | None, use_provider_llm: bool
    ) -> dict[str, object]:
        provider_attempted = False
        provider_failure: ReportAnonymizationErrorCode | None = None
        for index, name in enumerate(settings.METADATA_MODEL_ORDER):
            if name == "llm":
                if not use_provider_llm or not self._should_attempt_report_llm(text):
                    continue
                provider_attempted = True
                try:
                    report_meta = self.extract_report_meta_with_llm(text)
                except ProviderUnavailableError:
                    provider_failure = ReportAnonymizationErrorCode.PROVIDER_UNAVAILABLE
                    logger.warning("report_metadata_provider_failed")
                    continue
                count = self._metadata_field_count(report_meta)
                if not count and any(
                    backend != "llm"
                    for backend in settings.METADATA_MODEL_ORDER[index + 1 :]
                ):
                    # An empty provider response is valid evidence, but does not
                    # bypass a configured local opportunity to find identifiers.
                    continue
                self._state.extraction_evidence = ReportExtractionEvidence(
                    outcome="findings" if count else "empty",
                    backend="configured_llm",
                    finding_count=count,
                    provider_attempted=True,
                )
            else:
                # Successful typed local extraction, including an empty result,
                # is evidence; configuration/readiness alone is never evidence.
                report_meta = self._validated_report_meta(
                    self.extract_report_meta(text, pdf_path)
                )
                self._state.extraction_evidence = ReportExtractionEvidence(
                    outcome="fallback",
                    backend="spacy_regex",
                    finding_count=self._metadata_field_count(report_meta),
                    provider_attempted=provider_attempted,
                    provider_failure=provider_failure,
                )
            sensitive_meta = self.sensitive_meta
            sensitive_meta.safe_update(report_meta)
            return sensitive_meta.to_dict()
        if provider_failure is not None:
            raise ProviderUnavailableError(
                "report metadata provider failed without fallback"
            )
        raise RuntimeError("Report metadata chain produced no result")

    def _maybe_create_anonymized_pdf(
        self, *, request: ReportProcessRequest, report_meta: Mapping[str, object]
    ) -> tuple[Path | None, dict[str, object]]:
        if not request.create_anonymized_pdf or not request.pdf_path:
            return None, dict(report_meta)

        logger.info("Creating anonymized PDF with blackened sensitive regions...")
        output_path = self.anonymizer.create_anonymized_pdf(
            pdf_path=str(request.pdf_path),
            output_path=(
                str(request.anonymized_pdf_output_path)
                if request.anonymized_pdf_output_path is not None
                else None
            ),
            report_meta=dict(report_meta),
        )
        if not output_path:
            raise RuntimeError(
                "create_anonymized_pdf=True but no anonymized PDF path was produced."
            )

        update = self._partial_report_meta({"anonymized_pdf_path": output_path})
        redaction_summary = self.anonymizer.last_redaction_summary
        if isinstance(redaction_summary, dict):
            update = self._partial_report_meta(
                update
                | {
                    "redaction_summary": ReportRedactionSummary.model_validate(
                        redaction_summary
                    )
                }
            )
        logger.info("report_artifact_created")
        return Path(str(output_path)), self._merge_report_meta(report_meta, update)

    def _finalize_report_meta(
        self,
        *,
        report_meta: Mapping[str, object],
        text: str,
        anonymized_text: str,
        pdf_path: Path | None,
        use_provider_llm: bool,
    ) -> dict[str, object]:
        meta = self._merge_report_meta(
            report_meta,
            self._partial_report_meta(
                {
                    "file_path": str(pdf_path) if pdf_path else None,
                    "text": text,
                    "anonymized_text": anonymized_text,
                }
            ),
        )
        evidence = self._state.extraction_evidence
        detector_sources = (
            ["llm"]
            if evidence is not None and evidence.backend == "configured_llm"
            else ["regex", "spacy"]
        )
        redaction_summary_value = meta.get("redaction_summary")
        redaction_count = 0
        if isinstance(redaction_summary_value, dict):
            redaction_summary = ReportRedactionSummary.model_validate(
                redaction_summary_value
            )
            redaction_count = redaction_summary.redaction_region_count
            detector_sources.append("pdf_redaction")
        return self._merge_report_meta(
            meta,
            self._partial_report_meta(
                {
                    "anonymizer_provenance": ReportAnonymizerProvenance.model_validate(
                        build_anonymizer_provenance(
                            detector_sources=detector_sources,
                            proposal_counts={
                                "report_metadata_fields": self._metadata_field_count(
                                    meta
                                ),
                                "redaction_regions": redaction_count,
                            },
                        ).model_dump()
                    )
                }
            ),
        )

    @staticmethod
    def _metadata_field_count(meta: Mapping[str, object]) -> int:
        keys = (
            "first_name",
            "last_name",
            "dob",
            "casenumber",
            "gender",
            "examination_date",
            "examination_time",
            "examiner_first_name",
            "examiner_last_name",
            "center",
        )
        # Count extracted metadata fields, excluding shared unknown/default markers.
        normalized = SensitiveMeta()
        normalized.safe_update(meta)
        return sum(
            1
            for key in keys
            if SensitiveMeta._is_nonblank(getattr(normalized, key))  # pyright: ignore[reportPrivateUsage]
        )

    @staticmethod
    def _report_metadata_has_signal(meta: Mapping[str, object]) -> bool:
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
            "center",
        )
        return any(
            (
                (value := meta.get(key)) is not None
                and (not isinstance(value, str) or bool(value.strip()))
            )
            for key in signal_keys
        )

    @staticmethod
    def _should_attempt_report_llm(text: str) -> bool:
        return native.should_attempt_report_llm(
            text, max(0, int(settings.REPORT_LLM_MIN_TEXT_LENGTH))
        )

from collections.abc import Mapping
from typing import cast
from unittest.mock import Mock, patch

import pytest
import requests
from lx_dtypes.models.meta.ReportMeta import ReportProcessRequest, ReportReaderFlags
from lx_dtypes.models.meta.VideoMeta import FrameCleanerAccumulatedMeta

from lx_anonymizer.anonymization.text_anonymizer import anonymize_text
from lx_anonymizer.frame_cleaner import FrameCleaner, FrameCleanerSamplingProfile
from lx_anonymizer.llm.llm_extractor import LLMMetadataExtractor
from lx_anonymizer.ner.frame_metadata_extractor import FrameMetadataExtractor
from lx_anonymizer.ner.spacy_extractor import PatientDataExtractor
from lx_anonymizer.report_contracts import ProviderUnavailableError
from lx_anonymizer.report_reader import ReportReader
from lx_anonymizer.report_reader.extraction import (
    LLMExtractorProtocol,
    _EndoscopeExtractor,  # pyright: ignore[reportPrivateUsage]
    _ExaminationExtractor,  # pyright: ignore[reportPrivateUsage]
    _ExaminerExtractor,  # pyright: ignore[reportPrivateUsage]
    _PatientExtractor,  # pyright: ignore[reportPrivateUsage]
)
from lx_anonymizer.sensitive_meta_interface import SensitiveMeta


class _FrameMetadataExtractorStub:
    def __init__(self) -> None:
        self.extract_metadata_from_frame_text = Mock(return_value={})


class _ExaminerExtractorStub:
    def __init__(self) -> None:
        self.extract_examiner_info = Mock(return_value={})


class _ExaminationExtractorStub:
    def __init__(self) -> None:
        self.extract_examination_info = Mock(return_value={})


class _EndoscopeExtractorStub:
    def __init__(self) -> None:
        self.extract_endoscope_info = Mock(return_value={})


class _ReportLlmExtractorStub:
    current_model: dict[str, object] | None = {"name": "test"}

    def __init__(self) -> None:
        self.extract_metadata = Mock(return_value=SensitiveMeta(first_name="LLM"))


def _frame_cleaner_stub() -> FrameCleaner:
    fc = FrameCleaner.__new__(FrameCleaner)
    fc.use_llm = False
    fc.llm_extractor = None
    fc.patient_data_extractor = cast(PatientDataExtractor, Mock(return_value={}))
    fc.frame_metadata_extractor = cast(
        FrameMetadataExtractor,
        _FrameMetadataExtractorStub(),
    )
    fc.sampling_profile = FrameCleanerSamplingProfile.from_quality_profile("balanced")
    fc._reset_run_state()  # pyright: ignore[reportPrivateUsage]
    return fc


@pytest.mark.parametrize(
    ("key", "value", "source", "expected"),
    [
        ("last_name", "Müller", "Patientin Müller", True),
        ("last_name", "Müller-Schmidt", "Müller Schmidt", True),
        ("last_name", "Müller", "Müllerberg", False),
        ("last_name", "Dr. Müller", "Dr. Müller", False),
        ("first_name", "Befund", "Befund", False),
        ("casenumber", "A 15702/2024", "Fall a15702 / 2024", True),
        ("casenumber", "15703/2024", "Fall a15702 / 2024", False),
    ],
)
def test_llm_metadata_candidate_matches_ocr_source(
    key: str, value: str, source: str, expected: bool
) -> None:
    cleaner = _frame_cleaner_stub()
    assert (
        cleaner._llm_candidate_value_is_valid(  # pyright: ignore[reportPrivateUsage]
            key, value, source
        )
        is expected
    )


def _report_reader_stub() -> ReportReader:
    rr = ReportReader.__new__(ReportReader)
    rr._reset_run_state()  # pyright: ignore[reportPrivateUsage]
    rr.flags = ReportReaderFlags(
        endoscope_info_line="scope",
        cut_off_below=[],
        cut_off_above=[],
    )
    rr.text_date_format = "%d.%m.%Y"
    rr.locale = "de_DE"
    rr.employee_first_names = []
    rr.employee_last_names = []
    rr.sensitive_meta = SensitiveMeta()
    rr.patient_extractor = cast(
        _PatientExtractor,
        Mock(return_value=PatientExtractorStub.blank()),
    )
    rr.examiner_extractor = cast(_ExaminerExtractor, _ExaminerExtractorStub())
    rr.examination_extractor = cast(
        _ExaminationExtractor,
        _ExaminationExtractorStub(),
    )
    rr.endoscope_extractor = cast(_EndoscopeExtractor, _EndoscopeExtractorStub())
    rr.llm_available = False
    rr.llm_extractor = None
    rr.patient_pseudonym_resolver = None
    return rr


class PatientExtractorStub:
    @staticmethod
    def blank():
        return {
            "first_name": None,
            "last_name": None,
            "dob": None,
            "casenumber": None,
            "gender": None,
        }


def test_frame_cleaner_build_representative_text_from_meta_compacts_fields():
    meta = FrameCleanerAccumulatedMeta(
        file_path="video.mp4",
        first_name=" Max ",
        last_name="Muster",
        casenumber="E 123",
        dob="1990-01-02",
        endoscope_sn="SN-9",
    )
    text = FrameCleaner._build_representative_text_from_meta(meta)  # pyright: ignore[reportPrivateUsage]
    assert text.startswith("Max Muster")
    assert "Case: E 123" in text
    assert "DOB: 1990-01-02" in text
    assert "SN: SN-9" in text


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({}, False),
        ({"first_name": " "}, False),
        ({"casenumber": "E1"}, True),
        ({"dob": None, "examiner_last_name": "DrX"}, True),
        ("not-a-dict", False),
    ],
)
def test_frame_cleaner_metadata_has_signal(meta: object, expected: bool) -> None:
    assert (
        FrameCleaner._metadata_has_signal(cast(Mapping[str, object], meta)) is expected
    )  # pyright: ignore[reportPrivateUsage]


def test_frame_cleaner_validate_roi_accepts_alias_keys_and_rejects_bad_values():
    fc = _frame_cleaner_stub()
    assert (
        fc._validate_roi(  # pyright: ignore[reportPrivateUsage]
            {
                "image_width": 1920,
                "image_height": 1080,
                "endoscope_image_x": 10,
                "endoscope_image_y": 5,
                "endoscope_image_width": 100,
                "endoscope_image_height": 50,
            }
        )
        is True
    )
    assert fc._validate_roi({"x": -1, "y": 0, "width": 10, "height": 10}) is False  # pyright: ignore[reportPrivateUsage]
    assert fc._validate_roi({"x": 0, "y": 0, "width": 0, "height": 10}) is False  # pyright: ignore[reportPrivateUsage]
    assert fc._validate_roi({"x": 0, "y": 0, "width": 6000, "height": 10}) is False  # pyright: ignore[reportPrivateUsage]


def test_unified_metadata_extract_falls_back_when_llm_has_no_signal():
    fc = _frame_cleaner_stub()
    fc.use_llm = True
    llm_extractor = Mock(spec=LLMMetadataExtractor)
    llm_extractor.extract_metadata.return_value = None
    fc.llm_extractor = cast(LLMMetadataExtractor, llm_extractor)
    patient_data_extractor = Mock(return_value={"first_name": "SpaCy"})
    fc.patient_data_extractor = patient_data_extractor
    frame_metadata_extractor = cast(
        _FrameMetadataExtractorStub,
        fc.frame_metadata_extractor,
    )
    frame_metadata_extractor.extract_metadata_from_frame_text.return_value = {
        "first_name": "Regex"
    }

    meta = fc._unified_metadata_extract("text")  # pyright: ignore[reportPrivateUsage]

    assert meta["first_name"] == "SpaCy"
    patient_data_extractor.assert_called_once()
    frame_metadata_extractor.extract_metadata_from_frame_text.assert_not_called()


def test_unified_metadata_extract_reaches_regex_fallback_when_extractors_fail():
    fc = _frame_cleaner_stub()
    fc.use_llm = False
    patient_data_extractor = Mock(return_value={})
    fc.patient_data_extractor = patient_data_extractor
    frame_metadata_extractor = cast(
        _FrameMetadataExtractorStub,
        fc.frame_metadata_extractor,
    )
    frame_metadata_extractor.extract_metadata_from_frame_text.return_value = {
        "last_name": "Regex"
    }

    meta = fc._unified_metadata_extract("text")  # pyright: ignore[reportPrivateUsage]

    assert meta["last_name"] == "Regex"
    frame_metadata_extractor.extract_metadata_from_frame_text.assert_called_once_with(
        "text"
    )


def test_report_reader_resolve_flags_rejects_non_mapping():
    with pytest.raises(TypeError):
        ReportReader._resolve_flags(  # pyright: ignore[reportPrivateUsage]
            flags=cast(Mapping[str, object], ["not", "a", "mapping"])
        )


def test_report_reader_pdf_hash_is_deterministic():
    rr = _report_reader_stub()
    payload = b"pdf-bytes"
    assert rr.pdf_hash(payload) == rr.pdf_hash(payload)
    assert rr.pdf_hash(payload) != rr.pdf_hash(b"other")


def test_report_reader_anonymize_report_passes_config():
    rr = _report_reader_stub()
    with patch(
        "lx_anonymizer.anonymization.text_anonymizer.anonymize_text",
        return_value="anon",
    ) as mock_anon:
        result = rr.anonymize_report(
            "raw text",
            {"first_name": "Max"},
            patient_pseudonym=("Klara", "Kanonisch"),
        )

    assert result == "anon"
    kwargs = mock_anon.call_args.kwargs
    assert kwargs["text"] == "raw text"
    assert kwargs["report_meta"]["first_name"] == "Max"
    assert kwargs["text_date_format"] == "%d.%m.%Y"
    assert kwargs["lower_cut_off_flags"] == []
    assert kwargs["upper_cut_off_flags"] == []
    assert kwargs["patient_pseudonym"] == ("Klara", "Kanonisch")


def test_report_reader_uses_resolved_patient_pseudonym_for_anonymized_text():
    rr = _report_reader_stub()
    rr.patient_pseudonym_resolver = Mock(return_value=("Klara", "Kanonisch"))
    rr._load_report_text = Mock(return_value="Max Muster")  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
    rr._extract_or_default_report_meta = Mock(  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
        return_value={"first_name": "Max", "last_name": "Muster"}
    )
    rr._maybe_create_anonymized_pdf = Mock(  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
        return_value=(None, {"first_name": "Max", "last_name": "Muster"})
    )
    rr._finalize_report_meta = Mock(  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
        return_value={"first_name": "Max", "last_name": "Muster"}
    )
    rr._build_final_report_output_meta = Mock(return_value={})  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]

    with patch.object(
        rr, "anonymize_report", return_value="Klara Kanonisch"
    ) as anonymize:
        result = rr._process_report_request(  # pyright: ignore[reportPrivateUsage]
            ReportProcessRequest(text="Max Muster")
        )

    rr.patient_pseudonym_resolver.assert_called_once_with(rr.sensitive_meta)
    assert anonymize.call_args.kwargs["patient_pseudonym"] == (
        "Klara",
        "Kanonisch",
    )
    assert result.anonymized_text == "Klara Kanonisch"


def test_text_anonymizer_uses_one_explicit_patient_pseudonym():
    result = anonymize_text(
        text="Max Muster; Muster, Max",
        report_meta={"first_name": "Max", "last_name": "Muster"},
        patient_pseudonym=("Klara", "Kanonisch"),
        anonymize_dates=False,
    )

    assert result == "Klara Kanonisch; Kanonisch, Klara"


def test_report_reader_shared_llm_wrapper_success_and_failure_paths():
    rr = _report_reader_stub()
    rr.llm_available = True
    llm_extractor = _ReportLlmExtractorStub()
    rr.llm_extractor = cast(LLMExtractorProtocol, llm_extractor)

    ok = rr._extract_report_meta_via_llm("txt", "DeepSeek")  # pyright: ignore[reportPrivateUsage]
    assert ok["first_name"] == "LLM"

    llm_extractor.extract_metadata.return_value = None
    with pytest.raises(ProviderUnavailableError):
        rr._extract_report_meta_via_llm("txt", "DeepSeek")  # pyright: ignore[reportPrivateUsage]


def test_extract_report_meta_uses_line_fallback_parses_dob_and_enriches_fields():
    rr = _report_reader_stub()
    patient_extractor = Mock()
    patient_extractor.side_effect = [
        PatientExtractorStub.blank(),  # full-text attempt fails
        {
            "first_name": "Max",
            "last_name": "Muster",
            "dob": "02.01.1990",
            "casenumber": "E 123",
            "gender": "male",
        },
    ]
    rr.patient_extractor = cast(_PatientExtractor, patient_extractor)
    examiner_extractor = cast(_ExaminerExtractorStub, rr.examiner_extractor)
    examination_extractor = cast(_ExaminationExtractorStub, rr.examination_extractor)
    endoscope_extractor = cast(_EndoscopeExtractorStub, rr.endoscope_extractor)
    examiner_extractor.extract_examiner_info.return_value = {
        "examiner_last_name": "Arzt"
    }
    examination_extractor.extract_examination_info.return_value = {
        "examination_date": "2024-01-01"
    }
    endoscope_extractor.extract_endoscope_info.return_value = {"endoscope_sn": "SN1"}

    text = "\n".join(
        [
            "Intro line",
            "Patient: Max Muster geb. 02.01.1990",
            "Unters. Arzt: Dr Arzt",
            "U-Datum: 01.01.2024",
            "Scope: Olympus SN1",
        ]
    )

    from lx_anonymizer.report_reader.extraction import ReportReaderExtractionMixin

    meta = ReportReaderExtractionMixin.extract_report_meta(rr, text, pdf_path=None)

    assert meta["first_name"] == "Max"
    assert meta["last_name"] == "Muster"
    assert str(meta["dob"]) == "1990-01-02"
    assert meta["casenumber"] == "E 123"
    assert meta["examiner_last_name"] == "Arzt"
    assert meta["examination_date"] == "2024-01-01"
    assert meta["endoscope_sn"] == "SN1"
    assert meta["pdf_hash"] is None


def test_video_does_not_hide_invalid_recognized_metadata() -> None:
    from lx_anonymizer.sensitive_meta_interface import SensitiveMetaResolutionError

    cleaner = _frame_cleaner_stub()
    cleaner.patient_data_extractor = cast(
        PatientDataExtractor, Mock(return_value={"patient_dob": "invalid-date"})
    )
    with pytest.raises(SensitiveMetaResolutionError):
        cleaner._unified_metadata_extract("input")  # pyright: ignore[reportPrivateUsage]
    assert cleaner.sensitive_meta.dob is None


def test_report_does_not_hide_invalid_provider_metadata() -> None:
    from lx_anonymizer.sensitive_meta_interface import SensitiveMetaResolutionError

    reader = _report_reader_stub()
    reader.llm_available = True
    provider = _ReportLlmExtractorStub()
    provider.extract_metadata.side_effect = SensitiveMetaResolutionError(
        "Invalid sensitive metadata update"
    )
    reader.llm_extractor = cast(LLMExtractorProtocol, provider)
    with pytest.raises(SensitiveMetaResolutionError):
        reader._extract_report_meta_via_llm("input", "provider")  # pyright: ignore[reportPrivateUsage]
    assert reader.sensitive_meta.first_name == "unknown"


def test_video_normalizes_legacy_aliases_before_signal_detection() -> None:
    cleaner = _frame_cleaner_stub()
    cleaner.patient_data_extractor = cast(
        PatientDataExtractor,
        Mock(return_value={"patient_first_name": "Alice", "patient_dob": "21.03.1994"}),
    )
    result = cleaner._unified_metadata_extract("input")  # pyright: ignore[reportPrivateUsage]
    assert result["first_name"] == "Alice"
    assert result["dob"] == "1994-03-21"


_LLM_CONNECTION_FAILURES: list[BaseException] = [
    requests.ConnectionError("provider unreachable"),
    requests.Timeout("provider timed out"),
    ConnectionRefusedError("connection refused"),
]


@pytest.mark.parametrize("failure", _LLM_CONNECTION_FAILURES)
def test_report_llm_connection_error_falls_back_to_nlp(
    failure: BaseException,
) -> None:
    from lx_anonymizer.config import settings
    from lx_anonymizer.report_contracts import ReportAnonymizationErrorCode

    rr = _report_reader_stub()
    rr.llm_available = True
    llm_extractor = _ReportLlmExtractorStub()
    llm_extractor.extract_metadata.side_effect = failure
    rr.llm_extractor = cast(LLMExtractorProtocol, llm_extractor)
    with (
        patch.object(settings, "METADATA_MODEL_ORDER", ("llm", "spacy")),
        patch.object(settings, "REPORT_LLM_MIN_TEXT_LENGTH", 1),
        patch.object(
            rr, "extract_report_meta", return_value={"first_name": "Anna"}
        ) as local,
    ):
        meta = rr._extract_or_default_report_meta(  # pyright: ignore[reportPrivateUsage]
            text="Patientin Anna Beispiel, geb. 01.02.1990",
            pdf_path=None,
            use_provider_llm=True,
        )

    llm_extractor.extract_metadata.assert_called_once()
    local.assert_called_once()
    assert meta["first_name"] == "Anna"
    evidence = rr._state.extraction_evidence  # pyright: ignore[reportPrivateUsage]
    assert evidence is not None
    assert evidence.backend == "spacy_regex"
    assert evidence.outcome == "fallback"
    assert evidence.provider_attempted
    assert (
        evidence.provider_failure == ReportAnonymizationErrorCode.PROVIDER_UNAVAILABLE
    )


@pytest.mark.parametrize("failure", _LLM_CONNECTION_FAILURES)
def test_video_llm_connection_error_keeps_nlp_metadata(
    failure: BaseException,
) -> None:
    fc = _frame_cleaner_stub()
    fc.use_llm = True
    llm_extractor = Mock(spec=LLMMetadataExtractor)
    llm_extractor.extract_metadata.side_effect = failure
    fc.llm_extractor = cast(LLMMetadataExtractor, llm_extractor)
    fc.frame_sampling_optimizer = Mock()
    fc.enriched_extractor = Mock()
    fc.frame_collection = [object()]  # pyright: ignore[reportAttributeAccessIssue]
    with (
        patch.object(fc, "_remaining_llm_budget", return_value=None),
        patch.object(
            fc,
            "_select_llm_video_text_candidates",
            return_value=["Patient Anna Beispiel 01.02.1990"],
        ),
    ):
        enriched = fc._extract_enriched_metadata_batch()  # pyright: ignore[reportPrivateUsage]

    llm_extractor.extract_metadata.assert_called_once()
    # The provider failure contributes nothing; the per-frame spaCy/regex
    # metadata accumulated by the caller is merged only with non-empty results.
    assert enriched == {}

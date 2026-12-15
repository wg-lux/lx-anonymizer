# lx-dicom-text Python boundary

Bindings live in `rust/lx-anonymizer-native/src/bind_dicom_text.rs`. Crate
errors convert through `impl From<TextError> for NativeError` and
`impl From<DicomError> for NativeError` (exhaustive `match`):

| Crate error | Native kind |
| --- | --- |
| `TextError::Pattern`, `TextError::EmptyMatchIteration`, `DicomError::Hmac` | `invariant` |
| `TextError::{InvalidInput, DateOutOfRange}` | `validation` |
| `DicomError::{SecretTooShort, EmptyIdentifier, EmptyMappingValue, NotOneToOne, MappingCsv, InvalidPixels}` | `validation` |
| `DicomError::{PseudonymCollision, NoFinitePixels, DateOutOfRange, ForbiddenValuePresent}` | `integrity` |

The DICOM facade re-raises every native error as `DicomAnonymizationError`
(`raise DicomAnonymizationError(str(exc)) from exc`), so the public contract
of `dicom_anonymization` is unchanged. Defaults stay in the Python facades (no
`#[pyo3(signature)]` defaults). Pixel functions hold the GIL over borrowed NumPy views.

The text engine pins CPython 3.12 regex and Unicode semantics across
supported runtimes. Regenerate the parity table with CPython 3.12 when a
pattern changes.

## Capabilities

| name | contract |
| --- | --- |
| `phi_text_engine` | `phi_text_engine_v1` |
| `dicom_deidentify` | `dicom_deidentify_v1` |

## Text engine (phase 2)

| Python function | Rust | Python body it replaces |
| --- | --- | --- |
| `extract_frame_metadata(text: str) -> FrameMetadata` | `frame_metadata::extract_frame_metadata` | `FrameMetadataExtractor._extract_patient_names`, `_resolve_frame_dates`, `_collect_frame_date_candidates`, `_first_candidate_for_role`, `_parse_german_date`, `_extract_case_number`, `_extract_examination_time`, `_extract_examiner`, `_extract_gender` |
| `FrameMetadata` (`#[pyclass(frozen)]`): `first_name`, `last_name`, `casenumber`, `examination_time`, `examiner_first_name`, `examiner_last_name`, `gender: str \| None`, `dob`, `examination_date: datetime.date \| None` | `FrameMetadata` | the `candidate` dict |
| `is_valid_examiner(text: str) -> bool` | `frame_metadata::is_valid_examiner` | `_is_valid_examiner` |
| `frame_metadata_flags(values: list[str \| None \| bool]) -> tuple[bool, bool]` (first_name, last_name, dob, casenumber, examination_date, gender; a `bool` marks "non-string present") | `is_sensitive_frame_metadata`, `is_frame_metadata_complete` | `is_sensitive_content`, `is_complete`, `_is_nonblank` |
| `parse_metadata_date_text(text: str) -> datetime.date \| None` | `dates::parse_metadata_date_text` | `_to_date` string branch (`dateparser`) |
| `clean_date_value(text: str) -> str \| None` | `dates::clean_date_value` | `spacy_extractor._clean_date` / `clean_date_value` |
| `extract_patient_fallback(text: str) -> PatientFallback \| None` | `report::extract_patient_fallback` | `spacy_ner_fallback.extract_patient_info_from_text` body |
| `parse_examination_format_1(line: str, remove_titles: bool) -> tuple[str, str, str \| None, str] \| None` | `report::parse_examination_format_1` | regex part of `ExaminationDataExtractor._extract_format_1` (spaCy fallback stays Python) |
| `parse_report_entry_date(line: str) -> tuple[bool, str \| None]` | `report::parse_report_entry_date` | regex part of `_extract_format_2` |
| `remove_title_words(name: str) -> str` | `report::remove_title_words` | `_remove_title_words`, `TITLE_WORDS` |
| `classify_report_line(line: str, endoscope_marker: str) -> tuple[bool, bool, bool, bool]` | `report::classify_report_line` | the `PATIENT_LINE_RE`/`EXAMINER_LINE_RE`/`EXAMINATION_LINE_RE`/marker tests in `report_reader/extraction.py` |
| `should_attempt_report_llm(text: str, min_length: int) -> bool` | `report::should_attempt_report_llm` | `ReportReader._should_attempt_report_llm` body |
| `replace_umlauts`, `remove_titles`, `cutoff_leading_text`, `cutoff_trailing_text`, `preserve_case_like` | `text_anon::*` | same-named Python bodies |
| `replace_name(text: str, name: str, surrogate: str) -> str` | `text_anon::replace_name` | `_compile_name_patterns`, `_safe_sub_all`, the `\b(...)\b` IGNORECASE regex |
| `shift_date_iso(iso, low, high, seed) -> tuple[int, int, int] \| None` | `text_anon::shift_date_iso` | Deterministic date shifting |
| `has_structured_overlay`, `has_disqualifying_name_tokens`, `compact_case_identifier`, `long_numbers` | `patterns::*` and ASCII filtering | Shared OCR and LLM validation and digit matching |

Stays Python: `SensitiveMeta.safe_update` accumulation and `merge_metadata`
(contract boundary), Faker surrogate generation (`_seeded_faker`,
`replace_employee_names`) and `replace_large_numbers` (seeded `random`), and
spaCy model calls. The report facade formats shifted dates with the caller’s
Python date format.

## DICOM (phase 6)

| Python | Rust | Replaces |
| --- | --- | --- |
| `PseudonymRegistry(secret: bytes, patient_mappings: list[tuple[str, str]], uid_mappings: list[tuple[str, str]])` with `patient_id`, `uid`, `date_shift_days`, `patient_mappings() -> dict`, `uid_mappings() -> dict`, `render_csv(kind) -> str` | `dicom::pseudonym::PseudonymRegistry` | `StablePseudonymRegistry` internals (`_digest`, `_insert_unique`, `_validate_one_to_one`); the Python class keeps its name and signature and wraps the pyclass |
| `secret_from_file_bytes(data: bytes) -> bytes` | `PseudonymRegistry::secret_from_file_bytes` | `read_bytes().strip()` |
| `parse_mapping_csv(text: str) -> dict[str, str]` | `dicom::mapping_csv::parse_mapping_csv` | `_read_mapping_csv` parsing, `_validate_one_to_one` |
| `render_mapping_csv(mappings: dict[str, str]) -> str` | `render_mapping_csv` | `_write_mapping_csv` payload, `_csv_cell` |
| `dicom_element_rule(tag, keyword, vr)` and `shift_dicom_date` / `shift_dicom_datetime` | `dicom::rules` | DICOM tag policy and date arithmetic |
| `normalize_grayscale(values: NDArray[float32]) -> NDArray[uint8]`, `normalize_color(values: NDArray[float32]) -> NDArray[uint8]` (manual `native_stub!`, shape preserved by the facade) | `dicom::pixels` | `_normalize_grayscale`, `_normalize_color` arithmetic |
| `black_pixel_value(bits_stored: int, signed: bool, monochrome1: bool) -> int` | `pixels::black_pixel_value` | `_black_pixel_value` arithmetic |

Stays Python: pydicom dataset traversal and mutation, verification that forbidden values are absent, `_synchronize_file_meta`, `_replace_pixel_data` dataset writes,
`_pixel_frames`, `_frame_to_image` (PIL), `_build_detector` and the detector
call (ai-call), atomic file writes, `build_parser`/`main`.

## Behaviour changes (documented, tested in Rust)

1. `_parse_german_date`: a `00` day or month is rejected. `dateparser`
   substituted the **current month** (e.g. `00.05.2020` -> `2020-12-05` on
   2026-12-01), a wall-clock dependency.
2. Mixed or non-ASCII digits with a two-digit year: `dateparser` produced
   values such as `１.２.６０` -> `1260-12-01`; the explicit fallback now gives
   `1960-02-01`. ASCII input and all-non-ASCII four-digit years are unchanged
   (exhaustively compared for ASCII `D.M.Y`).
3. `_to_date` string branch: only ISO and numeric German dates are accepted;
   month names and relative phrases (`dateparser`) yield `None`. In practice
   `SensitiveMeta.safe_update` already rejects such strings before this point.
4. Mapping CSV rows with a single column raise `DicomAnonymizationError`
   instead of crashing with `AttributeError`; NUL bytes raise
   `DicomAnonymizationError` instead of `csv.Error`.
5. Proposed patient names must be supported by whole words in the OCR
   text. Title, age and narrative checks reject those tokens, including titles
   followed by a period. Ordinary names with accented letters are supported.

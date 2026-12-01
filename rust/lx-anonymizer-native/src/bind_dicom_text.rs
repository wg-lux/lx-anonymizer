//! Python bindings for the dicom/text domain (`rust/crates/lx-dicom-text`):
//! the PHI regex/text engine (phase 2) and DICOM de-identification (phase 6).
//! Python facades: `ner.frame_metadata_extractor`, `ner.spacy_ner_fallback`,
//! `ner.spacy_extractor`, `report_reader.extraction`, `report_reader.reader`,
//! `anonymization.text_anonymizer` and `dicom_anonymization`. Defaults live in
//! those facades, so no binding uses `#[pyo3(signature = ...)]` defaults.

use std::collections::BTreeMap;

use lx_dicom_text::dicom::{mapping_csv, pixels, pseudonym, rules};
use lx_dicom_text::frame_metadata::{self, MetaValue, MetadataPresence};

use lx_dicom_text::{dates, patterns, report, text_anon, DicomError, TextError};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::capabilities::NativeCapability;
use crate::errors::{NativeError, NativeResult};
use crate::stubs::native_stub;

pub const CAPABILITIES: &[NativeCapability] = &[
    NativeCapability {
        name: "phi_text_engine",
        contract: "phi_text_engine_v1",
        legacy_contracts: &[],
    },
    NativeCapability {
        name: "dicom_deidentify",
        contract: "dicom_deidentify_v1",
        legacy_contracts: &[],
    },
];

impl From<TextError> for NativeError {
    fn from(error: TextError) -> Self {
        match error {
            TextError::Pattern { .. } | TextError::EmptyMatchIteration { .. } => {
                NativeError::invariant(error.to_string())
            }
            TextError::DateOutOfRange | TextError::InvalidInput(_) => {
                NativeError::validation(error.to_string())
            }
        }
    }
}

impl From<DicomError> for NativeError {
    fn from(error: DicomError) -> Self {
        match error {
            DicomError::Hmac => NativeError::invariant(error.to_string()),
            DicomError::SecretTooShort
            | DicomError::EmptyIdentifier { .. }
            | DicomError::EmptyMappingValue { .. }
            | DicomError::NotOneToOne { .. }
            | DicomError::MappingCsv(_)
            | DicomError::InvalidPixels(_) => NativeError::validation(error.to_string()),
            DicomError::PseudonymCollision { .. }
            | DicomError::NoFinitePixels
            | DicomError::DateOutOfRange => NativeError::integrity(error.to_string()),
        }
    }
}

type DateTuple = (i32, u32, u32);

use dates::ymd as date_tuple;

// ---------------------------------------------------------- frame metadata

/// `(first_name, last_name, dob, casenumber, examination_date, examination_time,
/// examiner_first_name, examiner_last_name, gender)` of one frame observation.
type FrameTuple = (
    Option<String>,
    Option<String>,
    Option<DateTuple>,
    Option<String>,
    Option<DateTuple>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<&'static str>,
);

/// Regex PHI observation of one OCR'd frame; dates are `(year, month, day)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn extract_frame_metadata(py: Python<'_>, text: String) -> NativeResult<FrameTuple> {
    let meta = py.allow_threads(move || frame_metadata::extract_frame_metadata(&text))?;
    Ok((
        meta.first_name,
        meta.last_name,
        meta.dob.map(date_tuple),
        meta.casenumber,
        meta.examination_date.map(date_tuple),
        meta.examination_time,
        meta.examiner_first_name,
        meta.examiner_last_name,
        meta.gender.map(frame_metadata::Gender::as_str),
    ))
}

fn meta_value(entry: &(bool, Option<String>)) -> MetaValue<'_> {
    match entry {
        (_, Some(text)) => MetaValue::Text(text),
        (true, None) => MetaValue::Other,
        (false, None) => MetaValue::Absent,
    }
}

/// `(is_sensitive, is_complete)` for `(present, text)` pairs of first_name,
/// last_name, dob, casenumber, examination_date and gender. `present` without
/// text marks a non-string value.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn frame_metadata_flags(
    values: Vec<(bool, Option<String>)>,
    is_empty: bool,
) -> NativeResult<(bool, bool)> {
    let [first_name, last_name, dob, casenumber, examination_date, gender] =
        <[(bool, Option<String>); 6]>::try_from(values).map_err(|values| {
            NativeError::validation(format!(
                "frame_metadata_flags expects 6 values, got {}",
                values.len()
            ))
        })?;
    let value = meta_value;
    let presence = MetadataPresence {
        first_name: value(&first_name),
        last_name: value(&last_name),
        dob: value(&dob),
        casenumber: value(&casenumber),
        examination_date: value(&examination_date),
        gender: value(&gender),
    };
    Ok((
        frame_metadata::is_sensitive_frame_metadata(&presence),
        frame_metadata::is_frame_metadata_complete(&presence, is_empty),
    ))
}

/// ISO or numeric German date text as `(year, month, day)` (no dateparser).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn parse_metadata_date_text(text: &str) -> NativeResult<Option<DateTuple>> {
    Ok(dates::parse_metadata_date_text(text)?.map(date_tuple))
}

/// Normalise `dd.mm.yyyy`, `dd mm yyyy`, `ddmmyyyy` or `dd.mm.yy` to ISO.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn clean_date_value(text: &str) -> NativeResult<Option<String>> {
    Ok(dates::clean_date_value(text)?)
}

// ------------------------------------------------------------ report text

type FallbackTuple = (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<&'static str>,
    Option<String>,
);

/// Regex patient fallback `(first_name, last_name, dob, gender, casenumber)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn extract_patient_fallback(text: &str) -> NativeResult<Option<FallbackTuple>> {
    Ok(report::extract_patient_fallback(text)?.map(|info| {
        (
            info.first_name,
            info.last_name,
            info.dob,
            info.gender.map(|gender| match gender {
                report::FallbackGender::Male => "male",
                report::FallbackGender::Female => "female",
            }),
            info.casenumber,
        )
    }))
}

type ExaminationTuple = (String, String, Option<String>, String);

/// `Unters.: Last, First U-datum: dd.mm.yyyy HH:MM` as
/// `(last, first, iso_date_or_None, time)`, or `None` without a regex match.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn parse_examination_format_1(
    line: &str,
    remove_examiner_titles: bool,
) -> NativeResult<Option<ExaminationTuple>> {
    Ok(
        report::parse_examination_format_1(line, remove_examiner_titles)?.map(|parsed| {
            (
                parsed.examiner_last_name,
                parsed.examiner_first_name,
                parsed.examination_date,
                parsed.examination_time,
            )
        }),
    )
}

/// `(matched, iso_date_or_None)` for an `Eingang am: dd.mm.yyyy` line.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn parse_report_entry_date(line: &str) -> NativeResult<(bool, Option<String>)> {
    Ok(match report::parse_report_entry_date(line)? {
        Some(date) => (true, date),
        None => (false, None),
    })
}

/// Drop title words (`Dr.`, `Herr`, `Prof`, ...) compared case-folded.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn remove_title_words(name: &str) -> String {
    report::remove_title_words(name)
}

/// `(patient, examiner, examination, endoscope)` extractor triggers for a line.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn classify_report_line(
    line: &str,
    endoscope_marker: &str,
) -> NativeResult<(bool, bool, bool, bool)> {
    let kinds = report::classify_report_line(line, endoscope_marker)?;
    Ok((
        kinds.patient,
        kinds.examiner,
        kinds.examination,
        kinds.endoscope,
    ))
}

/// True when the stripped text has at least `min_text_length` characters.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn should_attempt_report_llm(text: &str, min_text_length: usize) -> bool {
    report::should_attempt_report_llm(text, min_text_length)
}

// --------------------------------------------------------- text anonymizer

/// Replace ä/ö/ü/Ä/Ö/Ü by ae/oe/ue/AE/OE/UE; `ß` is kept.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn replace_umlauts(text: &str) -> String {
    text_anon::replace_umlauts(text)
}

/// Remove `Dr. med. `, `Dr. ` and `Prof.`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn remove_titles(name: &str) -> NativeResult<String> {
    Ok(text_anon::remove_titles(name)?)
}

/// Keep the text from the first line containing any flag.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn cutoff_leading_text(text: &str, cutoff_flags: Vec<String>) -> String {
    let flags: Vec<&str> = cutoff_flags.iter().map(String::as_str).collect();
    text_anon::cutoff_leading_text(text, &flags)
}

/// Keep the text up to and including the first line containing any flag.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn cutoff_trailing_text(text: &str, cutoff_flags: Vec<String>) -> String {
    let flags: Vec<&str> = cutoff_flags.iter().map(String::as_str).collect();
    text_anon::cutoff_trailing_text(text, &flags)
}

/// Upper/title/lower-case `replacement` like `sample` (Python str semantics).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn preserve_case_like(sample: &str, replacement: &str) -> String {
    text_anon::preserve_case_like(sample, replacement)
}

/// Replace whole-word, case-insensitive occurrences of `name` by `surrogate`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn replace_name(py: Python<'_>, text: String, name: String, surrogate: String) -> String {
    py.allow_threads(move || text_anon::replace_name(&text, &name, &surrogate))
}

/// Deterministic sha256-seeded shift of an ISO date within `[low, high]` days.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn shift_date_iso(iso: &str, low: i64, high: i64, seed: &str) -> NativeResult<Option<DateTuple>> {
    Ok(text_anon::shift_date_iso(iso, (low, high), seed)?.map(date_tuple))
}

/// Identify structured OCR overlays such as dates and device codes.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn has_structured_overlay(text: &str) -> NativeResult<bool> {
    Ok(patterns::has_structured_overlay(text)?)
}

/// Detect titles, ages or narrative words in a proposed patient name.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn has_disqualifying_name_tokens(text: &str) -> NativeResult<bool> {
    Ok(patterns::has_disqualifying_name_tokens(text)?)
}

/// Keep lowercase ASCII letters and digits as case identifier characters.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn compact_case_identifier(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

/// Whole-word runs of at least five decimal digits (`LONG_NUMBER_RE.findall`).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn long_numbers(text: &str) -> NativeResult<Vec<String>> {
    Ok(patterns::long_numbers(text)?)
}

// ------------------------------------------------------------------- DICOM

/// HMAC-SHA256 patient/UID pseudonyms with one-to-one mappings.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "lx_anonymizer._lx_anonymizer_native")]
struct DicomPseudonymRegistry {
    inner: pseudonym::PseudonymRegistry,
}

/// Construct the native registry with the configured mappings.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn create_dicom_pseudonym_registry(
    secret: &Bound<'_, PyBytes>,
    patient_mappings: Vec<(String, String)>,
    uid_mappings: Vec<(String, String)>,
) -> NativeResult<DicomPseudonymRegistry> {
    Ok(DicomPseudonymRegistry {
        inner: pseudonym::PseudonymRegistry::new(
            secret.as_bytes().to_vec(),
            patient_mappings,
            uid_mappings,
        )?,
    })
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl DicomPseudonymRegistry {
    /// `PAT_` + 32 hex digits for a stripped PatientID.
    fn patient_id(&mut self, original: &str) -> NativeResult<String> {
        Ok(self.inner.patient_id(original)?)
    }

    /// `2.25.<int>` for a stripped UID.
    fn uid(&mut self, original: &str) -> NativeResult<String> {
        Ok(self.inner.uid(original)?)
    }

    /// Deterministic +-(1..=3650) day shift for a PatientID.
    fn date_shift_days(&self, patient_id: &str) -> NativeResult<i64> {
        Ok(self.inner.date_shift_days(patient_id)?)
    }

    /// Patient mappings sorted by original.
    fn patient_mappings(&self) -> BTreeMap<String, String> {
        self.inner.mappings(pseudonym::MappingKind::Patient).clone()
    }

    /// UID mappings sorted by original.
    fn uid_mappings(&self) -> BTreeMap<String, String> {
        self.inner.mappings(pseudonym::MappingKind::Uid).clone()
    }
}

/// Parse and validate an `id_old,id_new` mapping CSV (Python csv semantics).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn parse_mapping_csv(text: &str) -> NativeResult<BTreeMap<String, String>> {
    Ok(mapping_csv::parse_mapping_csv(text)?)
}

/// Render mappings as an `id_old,id_new` CSV sorted by original.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn render_mapping_csv(mappings: BTreeMap<String, String>) -> String {
    mapping_csv::render_mapping_csv(&mappings)
}

/// De-identification rule for one element: `delete`, `sequence`,
/// `patient_id`, `patient_name`, `clear_person_name`, `uid`, `date`,
/// `datetime`, `clear`, `free_text` or `keep`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn dicom_element_rule(tag: u32, keyword: &str, vr: &str) -> &'static str {
    rules::element_rule(tag, keyword, vr).as_str()
}

/// Shift a DICOM `DA` value; unparseable dates become `""`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn shift_dicom_date(value: &str, days: i64) -> NativeResult<String> {
    Ok(rules::shift_date_text(value, days)?)
}

/// Shift the date part of a DICOM `DT` value; invalid values become `""`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn shift_dicom_datetime(value: &str, days: i64) -> NativeResult<String> {
    Ok(rules::shift_datetime_text(value, days)?)
}

/// Black pixel value for the stored bit depth and photometric interpretation.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn black_pixel_value(bits_stored: u32, signed: bool, monochrome1: bool) -> NativeResult<i64> {
    Ok(pixels::black_pixel_value(bits_stored, signed, monochrome1)?)
}

fn map_float_pixels<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyUntypedArray>,
    operation: fn(&[f32]) -> Result<Vec<u8>, DicomError>,
) -> NativeResult<Bound<'py, PyArrayDyn<u8>>> {
    let typed = values.downcast::<PyArrayDyn<f32>>().map_err(|_| {
        NativeError::validation(format!(
            "pixels must be a numpy float32 array, got dtype {}",
            values.dtype()
        ))
    })?;
    if !values.is_c_contiguous() {
        return Err(NativeError::validation(
            "pixels must be C-contiguous; pass numpy.ascontiguousarray(pixels) explicitly",
        ));
    }
    let readonly = typed
        .try_readonly()
        .map_err(|err| NativeError::validation(format!("pixels are mutably borrowed: {err}")))?;
    let shape = readonly.shape().to_vec();
    let data = readonly
        .as_slice()
        .map_err(|err| NativeError::invariant(format!("contiguous array has no slice: {err}")))?;
    let out = operation(data)?;
    out.into_pyarray_bound(py)
        .reshape(shape)
        .map_err(|err| NativeError::invariant(format!("pixel reshape failed: {err}")))
}

native_stub! {
    name: "normalize_dicom_grayscale",
    signature: "pixels: numpy.typing.NDArray[numpy.float32]",
    returns: "numpy.typing.NDArray[numpy.uint8]",
    imports: ["numpy", "numpy.typing"],
    doc: "Percentile (0.5/99.5) window to uint8 with NumPy 2 float64 promotion; shape preserved.",
}
#[pyfunction]
fn normalize_dicom_grayscale<'py>(
    py: Python<'py>,
    pixels: &Bound<'py, PyUntypedArray>,
) -> NativeResult<Bound<'py, PyArrayDyn<u8>>> {
    map_float_pixels(py, pixels, pixels::normalize_grayscale)
}

native_stub! {
    name: "normalize_dicom_color",
    signature: "pixels: numpy.typing.NDArray[numpy.float32]",
    returns: "numpy.typing.NDArray[numpy.uint8]",
    imports: ["numpy", "numpy.typing"],
    doc: "Min/max scale to uint8 in float32 like NumPy; shape preserved.",
}
#[pyfunction]
fn normalize_dicom_color<'py>(
    py: Python<'py>,
    pixels: &Bound<'py, PyUntypedArray>,
) -> NativeResult<Bound<'py, PyArrayDyn<u8>>> {
    map_float_pixels(py, pixels, pixels::normalize_color)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(extract_frame_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(frame_metadata_flags, module)?)?;
    module.add_function(wrap_pyfunction!(parse_metadata_date_text, module)?)?;
    module.add_function(wrap_pyfunction!(clean_date_value, module)?)?;
    module.add_function(wrap_pyfunction!(extract_patient_fallback, module)?)?;
    module.add_function(wrap_pyfunction!(parse_examination_format_1, module)?)?;
    module.add_function(wrap_pyfunction!(parse_report_entry_date, module)?)?;
    module.add_function(wrap_pyfunction!(remove_title_words, module)?)?;
    module.add_function(wrap_pyfunction!(classify_report_line, module)?)?;
    module.add_function(wrap_pyfunction!(should_attempt_report_llm, module)?)?;
    module.add_function(wrap_pyfunction!(replace_umlauts, module)?)?;
    module.add_function(wrap_pyfunction!(remove_titles, module)?)?;
    module.add_function(wrap_pyfunction!(cutoff_leading_text, module)?)?;
    module.add_function(wrap_pyfunction!(cutoff_trailing_text, module)?)?;
    module.add_function(wrap_pyfunction!(preserve_case_like, module)?)?;
    module.add_function(wrap_pyfunction!(replace_name, module)?)?;
    module.add_function(wrap_pyfunction!(shift_date_iso, module)?)?;
    module.add_function(wrap_pyfunction!(has_structured_overlay, module)?)?;
    module.add_function(wrap_pyfunction!(has_disqualifying_name_tokens, module)?)?;
    module.add_function(wrap_pyfunction!(compact_case_identifier, module)?)?;
    module.add_function(wrap_pyfunction!(long_numbers, module)?)?;
    module.add_class::<DicomPseudonymRegistry>()?;
    module.add_function(wrap_pyfunction!(create_dicom_pseudonym_registry, module)?)?;
    module.add_function(wrap_pyfunction!(parse_mapping_csv, module)?)?;
    module.add_function(wrap_pyfunction!(render_mapping_csv, module)?)?;
    module.add_function(wrap_pyfunction!(dicom_element_rule, module)?)?;
    module.add_function(wrap_pyfunction!(shift_dicom_date, module)?)?;
    module.add_function(wrap_pyfunction!(shift_dicom_datetime, module)?)?;
    module.add_function(wrap_pyfunction!(black_pixel_value, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_dicom_grayscale, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_dicom_color, module)?)?;
    Ok(())
}

//! Regex-only report helpers: the patient fallback (`ner/spacy_ner_fallback.py`),
//! the examination line parsers of `ner/spacy_extractor.py` and the line
//! classifiers of `report_reader/extraction.py`.

use crate::dates::{StrptimeFormat, clean_date_value, format_iso, strptime};
use crate::error::TextError;
use crate::pyre::py_regex;
use crate::pyunicode::{
    py_casefold, py_find, py_len, py_lower, py_slice, py_split_whitespace, py_strip,
};

/// Gender inferred by the regex patient fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackGender {
    Male,
    Female,
}

/// `PatientFallbackInfo` of `extract_patient_info_from_text`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PatientFallback {
    pub first_name: Option<String>,
    pub last_name: Option<String>,
    /// ISO `YYYY-MM-DD` (year not zero padded, as `strftime` on Linux).
    pub dob: Option<String>,
    pub gender: Option<FallbackGender>,
    pub casenumber: Option<String>,
}

/// `spacy_ner_fallback.extract_patient_info_from_text`.
///
/// # Errors
/// Only extension defects.
pub fn extract_patient_fallback(text: &str) -> Result<Option<PatientFallback>, TextError> {
    if let Some(m) = py_regex!(FALLBACK_PATIENT_FULL_RE)?.search(text) {
        let last = py_strip(m.group(1).unwrap_or_default()).to_owned();
        let first = py_strip(m.group(2).unwrap_or_default()).to_owned();
        let dob =
            strptime(m.group(3).unwrap_or_default(), StrptimeFormat::GermanDotted)?.map(format_iso);
        let casenumber = m
            .group(4)
            .filter(|group| !group.is_empty())
            .map(|group| py_strip(group).to_owned());
        // Python: text.find(first) is -1 only if absent, which cannot happen.
        let index = py_find(text, &first).unwrap_or(0);
        let window = py_slice(
            text,
            index.saturating_sub(30),
            (index + py_len(&first) + 30).min(py_len(text)),
        );
        let gender = if window.contains("Patientin") {
            Some(FallbackGender::Female)
        } else if window.contains("Patient") {
            Some(FallbackGender::Male)
        } else {
            None
        };
        return Ok(Some(PatientFallback {
            first_name: Some(first),
            last_name: Some(last),
            dob,
            gender,
            casenumber,
        }));
    }
    if let Some(m) = py_regex!(FALLBACK_PATIENT_NAME_RE)?.search(text) {
        return Ok(Some(PatientFallback {
            last_name: Some(py_strip(m.group(1).unwrap_or_default()).to_owned()),
            first_name: Some(py_strip(m.group(2).unwrap_or_default()).to_owned()),
            ..PatientFallback::default()
        }));
    }
    if let Some(m) = py_regex!(FALLBACK_PATIENT_TITLED_NAME_RE)?.search(text) {
        let parts = py_split_whitespace(py_strip(m.group(1).unwrap_or_default()));
        if let Some((first, rest)) = parts.split_first()
            && !rest.is_empty()
        {
            return Ok(Some(PatientFallback {
                first_name: Some((*first).to_owned()),
                last_name: Some(rest.join(" ")),
                ..PatientFallback::default()
            }));
        }
    }
    Ok(None)
}

/// Words removed by `ExaminationDataExtractor._remove_title_words` (casefolded).
pub const TITLE_WORDS: [&str; 23] = [
    "herr",
    "herrn",
    "frau",
    "f",
    "fru",
    "fruis",
    "fruharuka",
    "dr.",
    "dr",
    "doctor",
    "prof.",
    "prof",
    "professor",
    "ing.",
    "ing",
    "señor",
    "señorita",
    "monsieur",
    "mr.",
    "mrs.",
    "sir",
    "mag.",
    "baron",
];

/// `ExaminationDataExtractor._remove_title_words`.
#[must_use]
pub fn remove_title_words(name: &str) -> String {
    py_split_whitespace(name)
        .into_iter()
        .filter(|part| !TITLE_WORDS.contains(&py_casefold(part).as_str()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Regex result of `ExaminationDataExtractor._extract_format_1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExaminationLine {
    pub examiner_last_name: String,
    pub examiner_first_name: String,
    /// `None` when the matched date is not a valid calendar date.
    pub examination_date: Option<String>,
    pub examination_time: String,
}

/// Regex part of `_extract_format_1`; `None` means "use the spaCy fallback".
///
/// # Errors
/// Only extension defects.
pub fn parse_examination_format_1(
    line: &str,
    remove_examiner_titles: bool,
) -> Result<Option<ExaminationLine>, TextError> {
    let Some(m) = py_regex!(EXAMINATION_FORMAT_1)?.search(line) else {
        return Ok(None);
    };
    let mut last = py_strip(m.group(1).unwrap_or_default()).to_owned();
    let mut first = py_strip(m.group(2).unwrap_or_default()).to_owned();
    if remove_examiner_titles {
        last = remove_title_words(&last);
        first = remove_title_words(&first);
    }
    let examination_date =
        strptime(m.group(3).unwrap_or_default(), StrptimeFormat::GermanDotted)?.map(format_iso);
    Ok(Some(ExaminationLine {
        examiner_last_name: last,
        examiner_first_name: first,
        examination_date,
        examination_time: m.group(4).unwrap_or_default().to_owned(),
    }))
}

/// `_extract_format_2`: `Some(clean_date_value(..))` when the entry-date label is
/// present (the inner value may still be `None`), `None` otherwise.
///
/// # Errors
/// Only extension defects.
pub fn parse_report_entry_date(line: &str) -> Result<Option<Option<String>>, TextError> {
    match py_regex!(REPORT_ENTRY_DATE_RE)?.search(line) {
        Some(m) => Ok(Some(clean_date_value(m.group(1).unwrap_or_default())?)),
        None => Ok(None),
    }
}

/// Which report-line extractors a line triggers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReportLineKinds {
    pub patient: bool,
    pub examiner: bool,
    pub examination: bool,
    pub endoscope: bool,
}

/// Line classification of `report_reader/extraction.py`
/// (`PATIENT_LINE_RE`, `EXAMINER_LINE_RE`, `EXAMINATION_LINE_RE` and the
/// `endoscope_info_line` marker test).
///
/// # Errors
/// Only extension defects.
pub fn classify_report_line(
    line: &str,
    endoscope_marker: &str,
) -> Result<ReportLineKinds, TextError> {
    let marker = py_lower(py_strip(endoscope_marker));
    Ok(ReportLineKinds {
        patient: py_regex!(PATIENT_LINE_RE)?.is_match(line),
        examiner: py_regex!(EXAMINER_LINE_RE)?.is_match(line),
        examination: py_regex!(EXAMINATION_LINE_RE)?.is_match(line),
        endoscope: !marker.is_empty() && py_lower(line).contains(&marker),
    })
}

/// `ReportReader._should_attempt_report_llm` with the configured minimum length.
#[must_use]
pub fn should_attempt_report_llm(text: &str, min_text_length: usize) -> bool {
    !text.is_empty() && py_len(py_strip(text)) >= min_text_length
}

/// One value of `_report_metadata_has_signal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalValue<'a> {
    Absent,
    Text(&'a str),
    Other,
}

/// `ReportReader._report_metadata_has_signal` over the signal keys' values.
#[must_use]
pub fn report_metadata_has_signal(values: &[SignalValue<'_>]) -> bool {
    values.iter().any(|value| match value {
        SignalValue::Absent => false,
        SignalValue::Other => true,
        SignalValue::Text(text) => !py_strip(text).is_empty(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patient_fallback_full_pattern() -> Result<(), TextError> {
        let info =
            extract_patient_fallback("Patientin: Groß, Änne geb. 01.02.1980 Fallnummer: 4711")?;
        assert_eq!(
            info,
            Some(PatientFallback {
                first_name: Some("Änne".into()),
                last_name: Some("Groß".into()),
                dob: Some("1980-02-01".into()),
                gender: Some(FallbackGender::Female),
                casenumber: Some("4711".into()),
            })
        );
        let invalid_dob = extract_patient_fallback("Pat: Meier, Udo geb. 31.02.1980")?;
        assert_eq!(invalid_dob.and_then(|i| i.dob), None);
        Ok(())
    }

    #[test]
    fn patient_fallback_name_and_titled() -> Result<(), TextError> {
        let name = extract_patient_fallback("Pat. Müller Hans")?;
        assert_eq!(
            name.map(|i| (i.first_name, i.last_name)),
            Some((Some("Hans".into()), Some("Müller".into())))
        );
        assert_eq!(extract_patient_fallback("kein Treffer")?, None);
        Ok(())
    }

    #[test]
    fn title_words_use_casefold() {
        assert_eq!(remove_title_words("Dr. med. Hans"), "med. Hans");
        assert_eq!(remove_title_words("HERRN Meier"), "Meier");
        assert_eq!(remove_title_words("SEÑOR Ruiz"), "Ruiz");
        assert_eq!(remove_title_words("Straße"), "Straße");
    }

    #[test]
    fn examination_lines() -> Result<(), TextError> {
        let parsed = parse_examination_format_1(
            "1. Unters.: Dr. Meier, Hans U-datum: 03.04.2020 10:15",
            true,
        )?;
        assert_eq!(
            parsed,
            Some(ExaminationLine {
                examiner_last_name: "Meier".into(),
                examiner_first_name: "Hans".into(),
                examination_date: Some("2020-04-03".into()),
                examination_time: "10:15".into(),
            })
        );
        assert_eq!(
            parse_report_entry_date("Eingang am: 03.04.2020")?,
            Some(Some("2020-04-03".into()))
        );
        assert_eq!(parse_report_entry_date("nothing")?, None);
        Ok(())
    }

    #[test]
    fn line_classification() -> Result<(), TextError> {
        let kinds = classify_report_line("Patientin: X  Unters.-Arzt Endoskop: Y", "endoskop")?;
        assert!(kinds.patient && kinds.examiner && kinds.endoscope && !kinds.examination);
        assert!(!classify_report_line("abc", "  ")?.endoscope);
        Ok(())
    }

    #[test]
    fn signal_helpers() {
        assert!(should_attempt_report_llm("  abcdef ", 6));
        assert!(!should_attempt_report_llm("\x1cabc\x1f", 4));
        assert!(report_metadata_has_signal(&[
            SignalValue::Absent,
            SignalValue::Text("x")
        ]));
        assert!(!report_metadata_has_signal(&[SignalValue::Text(" \x1c")]));
        assert!(report_metadata_has_signal(&[SignalValue::Other]));
    }
}

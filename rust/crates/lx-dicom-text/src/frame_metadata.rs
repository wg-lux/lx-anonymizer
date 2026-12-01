//! Regex PHI extraction from one OCR'd video frame
//! (`ner/frame_metadata_extractor.py`).
//!
//! The result is an intermediate typed observation. Python converts it into
//! `SensitiveMeta` at the `django-boundary` (`safe_update`), so accumulation and
//! validation of the contract model stay in Python.

use chrono::NaiveDate;

use crate::dates::{parse_german_date, parse_metadata_date_text};
use crate::error::TextError;
use crate::pyre::{PyRegex, py_regex};
use crate::pyunicode::{
    is_py_space, py_decimal_value, py_isalpha, py_len, py_lower, py_split_whitespace, py_strip,
};

/// Gender recognised in overlay text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gender {
    Male,
    Female,
}

impl Gender {
    /// The `lx_dtypes` gender literal.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Male => "male",
            Self::Female => "female",
        }
    }
}

/// One frame observation (the `candidate` dict of `extract_metadata_from_frame_text`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameMetadata {
    pub first_name: Option<String>,
    pub last_name: Option<String>,
    pub dob: Option<NaiveDate>,
    pub casenumber: Option<String>,
    pub examination_date: Option<NaiveDate>,
    pub examination_time: Option<String>,
    pub examiner_first_name: Option<String>,
    pub examiner_last_name: Option<String>,
    pub gender: Option<Gender>,
}

/// Extracts one observation; blank text yields an empty observation.
///
/// # Errors
/// Only extension defects (pattern compilation).
pub fn extract_frame_metadata(text: &str) -> Result<FrameMetadata, TextError> {
    if py_strip(text).is_empty() {
        return Ok(FrameMetadata::default());
    }
    let (first_name, last_name) = extract_patient_names(text)?;
    let (dob, examination_date) = resolve_frame_dates(text)?;
    let (examiner_first_name, examiner_last_name) = extract_examiner(text)?;
    Ok(FrameMetadata {
        first_name,
        last_name,
        dob,
        casenumber: extract_case_number(text)?,
        examination_date,
        examination_time: extract_examination_time(text)?,
        examiner_first_name,
        examiner_last_name,
        gender: extract_gender(text)?,
    })
}

type NamePair = (Option<String>, Option<String>);

fn extract_patient_names(text: &str) -> Result<NamePair, TextError> {
    let two_group: [&PyRegex; 4] = [
        py_regex!(FRAME_PATIENT_0)?,
        py_regex!(FRAME_PATIENT_1)?,
        py_regex!(FRAME_PATIENT_2)?,
        py_regex!(FRAME_PATIENT_3)?,
    ];
    for regex in two_group {
        let Some(m) = regex.search(text) else {
            continue;
        };
        let name1 = py_strip(m.group(1).unwrap_or_default());
        let name2 = py_strip(m.group(2).unwrap_or_default());
        // Heuristic kept from Python: "Last, First" if the first comma precedes
        // the first occurrence of name2 anywhere in the text.
        let comma = text.find(',');
        let second = text.find(name2);
        if let (Some(comma), Some(second)) = (comma, second)
            && comma < second
        {
            return Ok((Some(name2.to_owned()), Some(name1.to_owned())));
        }
        return Ok((Some(name1.to_owned()), Some(name2.to_owned())));
    }
    if let Some(m) = py_regex!(FRAME_PATIENT_4)?.search(text) {
        return Ok((
            Some(py_strip(m.group(1).unwrap_or_default()).to_owned()),
            None,
        ));
    }
    Ok((None, None))
}

fn collapse_spaces(text: &str) -> Result<String, TextError> {
    py_regex!(MULTISPACE_RE)?.sub_literal(text, " ")
}

fn extract_case_number(text: &str) -> Result<Option<String>, TextError> {
    for regex in [
        py_regex!(FRAME_CASE_0)?,
        py_regex!(FRAME_CASE_1)?,
        py_regex!(FRAME_CASE_2)?,
        py_regex!(FRAME_CASE_3)?,
        py_regex!(FRAME_CASE_4)?,
    ] {
        if let Some(m) = regex.search(text) {
            return Ok(Some(collapse_spaces(py_strip(
                m.group(1).unwrap_or_default(),
            ))?));
        }
    }
    Ok(None)
}

fn extract_examination_time(text: &str) -> Result<Option<String>, TextError> {
    let hh_mm = py_regex!(TIME_HH_MM_RE)?;
    for regex in [
        py_regex!(FRAME_TIME_0)?,
        py_regex!(FRAME_TIME_1)?,
        py_regex!(FRAME_TIME_2)?,
    ] {
        if let Some(m) = regex.search(text) {
            let time = py_strip(m.group(1).unwrap_or_default());
            if hh_mm.match_start(time).is_some() {
                return Ok(Some(time.to_owned()));
            }
        }
    }
    Ok(None)
}

fn extract_examiner(text: &str) -> Result<NamePair, TextError> {
    for regex in [
        py_regex!(FRAME_EXAMINER_0)?,
        py_regex!(FRAME_EXAMINER_1)?,
        py_regex!(FRAME_EXAMINER_2)?,
        py_regex!(FRAME_EXAMINER_3)?,
    ] {
        let Some(m) = regex.search(text) else {
            continue;
        };
        let examiner = collapse_spaces(py_strip(m.group(1).unwrap_or_default()))?;
        if is_valid_examiner(&examiner) {
            let parts = py_split_whitespace(&examiner);
            return Ok(match parts.split_first() {
                Some((first, rest)) if !rest.is_empty() => {
                    (Some((*first).to_owned()), Some(rest.join(" ")))
                }
                _ => (Some(examiner.clone()), None),
            });
        }
    }
    Ok((None, None))
}

/// `FrameMetadataExtractor._is_valid_examiner`.
#[must_use]
pub fn is_valid_examiner(examiner: &str) -> bool {
    let length = py_len(examiner);
    if !(3..=50).contains(&length) {
        return false;
    }
    let special = examiner.chars().filter(|c| matches!(c, '.' | '-')).count();
    #[expect(clippy::cast_precision_loss, reason = "lengths are at most 50")]
    if special as f64 / length as f64 > 0.3 {
        return false;
    }
    let words = py_split_whitespace(examiner);
    let valid = words
        .iter()
        .filter(|w| py_len(w) >= 3 && py_isalpha(&w.replace(['-', '.'], "")))
        .count();
    #[expect(clippy::cast_precision_loss, reason = "word counts are small")]
    let half = words.len() as f64 / 2.0;
    #[expect(clippy::cast_precision_loss, reason = "word counts are small")]
    if valid == 0 || (valid as f64) < half {
        return false;
    }
    let single = words.iter().filter(|w| py_len(w) == 1).count();
    #[expect(clippy::cast_precision_loss, reason = "word counts are small")]
    if words.len() > 2 && single as f64 > half {
        return false;
    }
    true
}

fn extract_gender(text: &str) -> Result<Option<Gender>, TextError> {
    let Some(m) = py_regex!(FRAME_GENDER_0)?.search(text) else {
        return Ok(None);
    };
    let lowered = py_lower(m.group(1).unwrap_or_default());
    Ok(match py_strip(&lowered) {
        "männlich" | "male" | "m" => Some(Gender::Male),
        "weiblich" | "female" | "f" | "w" => Some(Gender::Female),
        _ => None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DateRole {
    Dob,
    Examination,
}

#[derive(Debug, Clone, Copy)]
struct DateCandidate {
    value: NaiveDate,
    role: Option<DateRole>,
    followed_by_time: bool,
}

/// Explicit scanner for
/// `(?<!\d)(?:\d{1,2}\s*(?P<sep>[.\-/])\s*\d{1,2}\s*(?P=sep)\s*\d{2,4}|\d{1,2}\s+\d{1,2}\s+\d{2,4})(?!\d)`
/// (Python `\d`/`\s`). Returns `(start, end)` code-point spans like `finditer`.
///
/// Every digit run in the pattern is followed by a non-digit token or `(?!\d)`,
/// so a run must be consumed completely and backtracking never changes a run
/// length; whitespace runs are followed by a non-space token, so they are
/// consumed greedily as well. That makes a deterministic scan exact.
#[must_use]
pub fn scan_frame_date_spans(chars: &[char]) -> Vec<(usize, usize)> {
    let is_digit = |i: usize| chars.get(i).is_some_and(|&c| py_decimal_value(c).is_some());
    let is_space = |i: usize| chars.get(i).is_some_and(|&c| is_py_space(c));
    let digit_run = |i: usize| (i..).take_while(|&j| is_digit(j)).count();
    let space_run = |i: usize| (i..).take_while(|&j| is_space(j)).count();
    let try_at = |start: usize| -> Option<usize> {
        if start > 0 && is_digit(start - 1) {
            return None;
        }
        let d1 = digit_run(start);
        if !(1..=2).contains(&d1) {
            return None;
        }
        let after_d1 = start + d1;
        // Alternative 1: same separator twice.
        let alt1 = || -> Option<usize> {
            let mut i = after_d1 + space_run(after_d1);
            let sep = *chars.get(i).filter(|c| matches!(c, '.' | '-' | '/'))?;
            i += 1;
            i += space_run(i);
            let d2 = digit_run(i);
            if !(1..=2).contains(&d2) {
                return None;
            }
            i += d2;
            i += space_run(i);
            if chars.get(i) != Some(&sep) {
                return None;
            }
            i += 1;
            i += space_run(i);
            let d3 = digit_run(i);
            (2..=4).contains(&d3).then_some(i + d3)
        };
        // Alternative 2: whitespace separated.
        let alt2 = || -> Option<usize> {
            let s1 = space_run(after_d1);
            if s1 == 0 {
                return None;
            }
            let mut i = after_d1 + s1;
            let d2 = digit_run(i);
            if !(1..=2).contains(&d2) {
                return None;
            }
            i += d2;
            let s2 = space_run(i);
            if s2 == 0 {
                return None;
            }
            i += s2;
            let d3 = digit_run(i);
            (2..=4).contains(&d3).then_some(i + d3)
        };
        alt1().or_else(alt2)
    };
    let mut spans = Vec::new();
    let mut position = 0;
    while position < chars.len() {
        if let Some(end) = try_at(position) {
            spans.push((position, end));
            position = end;
        } else {
            position += 1;
        }
    }
    spans
}

fn collect_date_candidates(text: &str) -> Result<Vec<DateCandidate>, TextError> {
    let chars: Vec<char> = text.chars().collect();
    let slice = |from: usize, to: usize| -> String {
        chars
            .get(from.min(chars.len())..to.min(chars.len()))
            .map(|part| part.iter().collect())
            .unwrap_or_default()
    };
    let dob_label = py_regex!(DOB_LABEL_BEFORE_DATE_RE)?;
    let exam_label = py_regex!(EXAM_LABEL_BEFORE_DATE_RE)?;
    let time_after = py_regex!(TIME_AFTER_DATE_RE)?;
    let mut candidates = Vec::new();
    for (start, end) in scan_frame_date_spans(&chars) {
        let Some(value) = parse_german_date(&slice(start, end))? else {
            continue;
        };
        let prefix = slice(start.saturating_sub(32), start);
        let suffix = slice(end, end + 16);
        let role = if dob_label.is_match(&prefix) {
            Some(DateRole::Dob)
        } else if exam_label.is_match(&prefix) {
            Some(DateRole::Examination)
        } else {
            None
        };
        candidates.push(DateCandidate {
            value,
            role,
            followed_by_time: time_after.match_start(&suffix).is_some(),
        });
    }
    Ok(candidates)
}

/// `FrameMetadataExtractor._resolve_frame_dates`: `(dob, examination_date)`.
///
/// # Errors
/// Only extension defects.
pub fn resolve_frame_dates(
    text: &str,
) -> Result<(Option<NaiveDate>, Option<NaiveDate>), TextError> {
    let candidates = collect_date_candidates(text)?;
    if candidates.is_empty() {
        return Ok((None, None));
    }
    let first_with_role = |role: DateRole| candidates.iter().find(|c| c.role == Some(role));
    let mut dob = first_with_role(DateRole::Dob);
    let mut exam = first_with_role(DateRole::Examination)
        .or_else(|| candidates.iter().find(|c| c.followed_by_time));
    let mut distinct: Vec<NaiveDate> = candidates.iter().map(|c| c.value).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let first_with_value = |value: NaiveDate| candidates.iter().find(|c| c.value == value);
    if dob.is_none() {
        dob = distinct
            .iter()
            .find(|&&value| exam.is_none_or(|e| e.value != value))
            .and_then(|&value| first_with_value(value));
    }
    if exam.is_none() {
        exam = distinct
            .iter()
            .rev()
            .find(|&&value| dob.is_none_or(|d| d.value != value))
            .and_then(|&value| first_with_value(value));
    }
    if let (Some(d), Some(e)) = (dob, exam)
        && d.value == e.value
    {
        if d.role == Some(DateRole::Dob) {
            exam = None;
        } else {
            dob = None;
        }
    }
    if let (Some(d), Some(e)) = (dob, exam)
        && d.value > e.value
    {
        std::mem::swap(&mut dob, &mut exam);
    }
    Ok((dob.map(|c| c.value), exam.map(|c| c.value)))
}

/// Presence of one metadata value, as `FrameMetadataExtractor._is_nonblank` sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaValue<'a> {
    /// Key missing or `None`.
    Absent,
    /// A string value.
    Text(&'a str),
    /// Any other object (dates, numbers, containers): always present.
    Other,
}

const SENTINELS: [&str; 7] = [
    "unknown",
    "none",
    "n/a",
    "na",
    "unbekannt",
    "undefined",
    "-",
];

impl MetaValue<'_> {
    /// `FrameMetadataExtractor._is_nonblank`.
    #[must_use]
    pub fn is_nonblank(self) -> bool {
        match self {
            Self::Absent => false,
            Self::Other => true,
            Self::Text(text) => {
                let stripped = py_strip(text);
                !stripped.is_empty() && !SENTINELS.contains(&py_lower(stripped).as_str())
            }
        }
    }
}

/// The fields `is_sensitive_content` / `is_complete` inspect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataPresence<'a> {
    pub first_name: MetaValue<'a>,
    pub last_name: MetaValue<'a>,
    pub dob: MetaValue<'a>,
    pub casenumber: MetaValue<'a>,
    pub examination_date: MetaValue<'a>,
    pub gender: MetaValue<'a>,
}

/// `FrameMetadataExtractor.is_sensitive_content`.
#[must_use]
pub fn is_sensitive_frame_metadata(meta: &MetadataPresence<'_>) -> bool {
    [
        meta.first_name,
        meta.last_name,
        meta.casenumber,
        meta.dob,
        meta.gender,
    ]
    .iter()
    .any(|value| value.is_nonblank())
}

/// `FrameMetadataExtractor.is_complete` (callers pass `is_empty` for an empty mapping).
#[must_use]
pub fn is_frame_metadata_complete(meta: &MetadataPresence<'_>, is_empty: bool) -> bool {
    if is_empty {
        return false;
    }
    let first = meta.first_name.is_nonblank();
    let last = meta.last_name.is_nonblank();
    let dob = meta.dob.is_nonblank();
    let case = meta.casenumber.is_nonblank();
    let exam = meta.examination_date.is_nonblank();
    (first && last && dob) || (first && last && case && exam) || ((first || last) && dob && case)
}

/// Date-role repair of `merge_metadata`: parse both raw values like `_to_date`
/// and return them ordered `(dob, examination_date)`.
///
/// # Errors
/// Only extension defects.
pub fn order_metadata_dates(
    dob: Option<&str>,
    examination: Option<&str>,
) -> Result<(Option<NaiveDate>, Option<NaiveDate>), TextError> {
    let dob = dob.map(parse_metadata_date_text).transpose()?.flatten();
    let exam = examination
        .map(parse_metadata_date_text)
        .transpose()?
        .flatten();
    Ok(match (dob, exam) {
        (Some(d), Some(e)) if e < d => (Some(e), Some(d)),
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn date(y: i32, m: u32, d: u32) -> Option<NaiveDate> {
        NaiveDate::from_ymd_opt(y, m, d)
    }

    fn spans(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        scan_frame_date_spans(&chars)
            .into_iter()
            .map(|(s, e)| {
                chars
                    .get(s..e)
                    .map(|p| p.iter().collect())
                    .unwrap_or_default()
            })
            .collect()
    }

    #[test]
    fn date_scanner_matches_lookaround_regex() {
        assert_eq!(
            spans("geb. 01.02.1980 und 3/4/2020"),
            ["01.02.1980", "3/4/2020"]
        );
        assert_eq!(spans("12 . 03 . 2020"), ["12 . 03 . 2020"]);
        assert_eq!(spans("12 03 2020"), ["12 03 2020"]);
        // Backreference: separators must agree.
        assert!(spans("12.03/2020").is_empty());
        // Lookbehind / lookahead: no digits around the date.
        assert!(spans("112.03.2020").is_empty());
        assert!(spans("12.03.20201").is_empty());
        assert_eq!(spans("x12.03.20y"), ["12.03.20"]);
        // Python \s includes \x1c..\x1f.
        assert_eq!(spans("12\x1c03\x1f2020"), ["12\x1c03\x1f2020"]);
        // Python \d includes other decimal digits.
        assert_eq!(spans("١٢.٠٣.٢٠٢٠"), ["١٢.٠٣.٢٠٢٠"]);
        assert!(spans("12..03.2020").is_empty());
    }

    #[test]
    fn resolves_labelled_and_unlabelled_dates() -> Result<(), TextError> {
        assert_eq!(
            resolve_frame_dates("Geb.: 01.02.1980 Datum: 03.04.2020")?,
            (date(1980, 2, 1), date(2020, 4, 3))
        );
        assert_eq!(
            resolve_frame_dates("03.04.2020 01.02.1980")?,
            (date(1980, 2, 1), date(2020, 4, 3))
        );
        assert_eq!(
            resolve_frame_dates("01.02.1980 03.04.2020 10:15")?,
            (date(1980, 2, 1), date(2020, 4, 3))
        );
        assert_eq!(
            resolve_frame_dates("DOB 01.02.1980")?,
            (date(1980, 2, 1), None)
        );
        // A single unlabelled date becomes the DOB (oldest distinct date first).
        assert_eq!(resolve_frame_dates("05.06.2021")?, (date(2021, 6, 5), None));
        assert_eq!(resolve_frame_dates("no dates")?, (None, None));
        Ok(())
    }

    #[test]
    fn extracts_full_observation() -> Result<(), TextError> {
        let meta = extract_frame_metadata(
            "Patient: Müller, Jörg geb. 01.02.1980 Fall 12345 Datum: 03.04.2020 10:15 männlich",
        )?;
        assert_eq!(meta.first_name.as_deref(), Some("Jörg"));
        assert_eq!(meta.last_name.as_deref(), Some("Müller"));
        assert_eq!(meta.dob, date(1980, 2, 1));
        assert_eq!(meta.examination_date, date(2020, 4, 3));
        // FRAME_TIME_2 first finds "01.02.19" inside the DOB, which is not HH:MM.
        assert_eq!(meta.examination_time, None);
        assert_eq!(meta.casenumber.as_deref(), Some("12345"));
        assert_eq!(meta.gender, Some(Gender::Male));
        assert_eq!(extract_frame_metadata(" \x1c ")?, FrameMetadata::default());
        Ok(())
    }

    #[test]
    fn examiner_validation() {
        assert!(is_valid_examiner("Hans Meier"));
        assert!(!is_valid_examiner("ab"));
        assert!(!is_valid_examiner("a.-.-"));
        assert!(!is_valid_examiner("A B C"));
    }

    #[test]
    fn sentinel_values_are_blank() {
        assert!(!MetaValue::Text(" Unbekannt ").is_nonblank());
        assert!(!MetaValue::Text("N/A").is_nonblank());
        assert!(MetaValue::Text("Ömer").is_nonblank());
        assert!(MetaValue::Other.is_nonblank());
        assert!(!MetaValue::Absent.is_nonblank());
    }

    #[test]
    fn orders_dates() -> Result<(), TextError> {
        assert_eq!(
            order_metadata_dates(Some("2020-01-01"), Some("01.02.1980"))?,
            (date(1980, 2, 1), date(2020, 1, 1))
        );
        assert_eq!(order_metadata_dates(None, Some("x"))?, (None, None));
        Ok(())
    }
}

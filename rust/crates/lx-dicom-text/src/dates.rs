//! Date parsing with explicit German formats (replaces `dateparser`) and the
//! `datetime.strptime` subset the ported modules relied on.

use std::fmt::Write as _;
use std::sync::OnceLock;

use chrono::{Datelike, NaiveDate};
use regex::Regex;

use crate::error::TextError;
use crate::generated::PY_DECIMAL_ZEROS;
use crate::pyre::py_regex;
use crate::pyunicode::{py_decimal_value, py_int_digits, py_strip};

/// Python `datetime.date` range: years 1..=9999.
#[must_use]
pub fn py_date(year: i64, month: u32, day: u32) -> Option<NaiveDate> {
    if !(1..=9999).contains(&year) {
        return None;
    }
    NaiveDate::from_ymd_opt(i32::try_from(year).ok()?, month, day)
}

/// `(year, month, day)` of a date (for bindings without a chrono dependency).
#[must_use]
pub fn ymd(date: NaiveDate) -> (i32, u32, u32) {
    (date.year(), date.month(), date.day())
}

/// `date.strftime("%Y-%m-%d")` on Linux: the year is not zero padded.
#[must_use]
pub fn format_iso(date: NaiveDate) -> String {
    format!("{}-{:02}-{:02}", date.year(), date.month(), date.day())
}

/// The `strptime` formats used by the ported code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrptimeFormat {
    /// `%Y-%m-%d`
    IsoDate,
    /// `%d.%m.%Y`
    GermanDotted,
    /// `%d.%m.%y`
    GermanDottedShortYear,
    /// `%d%m%Y`
    CompactDmy,
}

fn digit_class() -> String {
    let mut class = String::from("[");
    for zero in PY_DECIMAL_ZEROS {
        let _ = write!(class, "\\x{{{:X}}}-\\x{{{:X}}}", zero, zero + 9);
    }
    class.push(']');
    class
}

fn strptime_regex(format: StrptimeFormat) -> Result<&'static Regex, TextError> {
    static CELLS: [OnceLock<Result<Regex, TextError>>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let (index, source) = match format {
        StrptimeFormat::IsoDate => (0, "Y-m-d"),
        StrptimeFormat::GermanDotted => (1, "d\\.m\\.Y"),
        StrptimeFormat::GermanDottedShortYear => (2, "d\\.m\\.y"),
        StrptimeFormat::CompactDmy => (3, "dmY"),
    };
    let cell = CELLS.get(index).ok_or(TextError::Pattern {
        name: "strptime",
        message: "format index".to_owned(),
    })?;
    cell.get_or_init(|| {
        // CPython `_strptime.TimeRE` group definitions.
        let d = digit_class();
        let mut pattern = String::from(r"\A");
        for c in source.chars() {
            match c {
                'Y' => {
                    let _ = write!(pattern, "(?P<Y>{d}{d}{d}{d})");
                }
                'y' => {
                    let _ = write!(pattern, "(?P<y>{d}{d})");
                }
                'm' => pattern.push_str("(?P<m>1[0-2]|0[1-9]|[1-9])"),
                'd' => {
                    let _ = write!(pattern, "(?P<d>3[01]|[12]{d}|0[1-9]|[1-9]| [1-9])");
                }
                other => pattern.push(other),
            }
        }
        Regex::new(&pattern).map_err(|error| TextError::Pattern {
            name: "strptime",
            message: error.to_string(),
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// `datetime.strptime(text, format).date()`, or `None` where Python raised `ValueError`.
///
/// # Errors
/// Only extension defects (pattern compilation).
pub fn strptime(text: &str, format: StrptimeFormat) -> Result<Option<NaiveDate>, TextError> {
    let regex = strptime_regex(format)?;
    let Some(caps) = regex.captures(text) else {
        return Ok(None);
    };
    if caps.get(0).map(|m| m.end()) != Some(text.len()) {
        return Ok(None); // "unconverted data remains"
    }
    let number = |name: &str| {
        caps.name(name)
            .and_then(|m| py_int_digits(py_strip(m.as_str())))
    };
    let year = match (number("Y"), number("y")) {
        (Some(year), _) => i64::try_from(year).ok(),
        (None, Some(short)) => i64::try_from(short)
            .ok()
            .map(|y| if y <= 68 { y + 2000 } else { y + 1900 }),
        (None, None) => None,
    };
    let (Some(year), Some(month), Some(day)) = (year, number("m"), number("d")) else {
        return Ok(None);
    };
    let (Ok(month), Ok(day)) = (u32::try_from(month), u32::try_from(day)) else {
        return Ok(None);
    };
    Ok(py_date(year, month, day))
}

/// `spacy_extractor._clean_date` / `clean_date_value`: normalise to `YYYY-MM-DD`.
///
/// # Errors
/// Only extension defects.
pub fn clean_date_value(date_str: &str) -> Result<Option<String>, TextError> {
    if date_str.is_empty() {
        return Ok(None);
    }
    let stripped = py_strip(date_str);
    let normalized = py_regex!(MULTISPACE_RE)?.sub_literal(stripped, ".")?;
    let eight = py_regex!(DATE_8_DIGIT_RE)?;
    if eight
        .match_start(stripped)
        .is_some_and(|m| m.end() == stripped.len())
        && let Some(date) = strptime(stripped, StrptimeFormat::CompactDmy)?
    {
        return Ok(Some(format_iso(date)));
    }
    for format in [
        StrptimeFormat::GermanDotted,
        StrptimeFormat::GermanDottedShortYear,
    ] {
        if let Some(mut date) = strptime(&normalized, format)? {
            if date.year() < 100 {
                let pivot = if date.year() >= 69 { 1900 } else { 2000 };
                date = py_date(i64::from(date.year() + pivot), date.month(), date.day())
                    .unwrap_or(date);
            }
            return Ok(Some(format_iso(date)));
        }
    }
    Ok(None)
}

/// `frame_metadata_extractor._parse_german_date` without `dateparser`.
///
/// The input is normalised like before (`\s*[.\-/]\s*|\s+` -> `.`). Then:
///
/// 1. ASCII `D.M.Y` with one or two digit day/month and a two or four digit
///    year is parsed exactly as `dateparser` did with `DATE_ORDER=DMY`
///    (exhaustively compared): two-digit years pivot at 69 (`00`-`68` -> 20xx),
///    four-digit years are taken as-is (1..=9999), invalid dates yield nothing.
///    A `00` day or month is rejected; `dateparser` substituted the current
///    month there, which made the result depend on the wall clock.
/// 2. Otherwise the previous fallback applies unchanged: `DATE_DOT_FLEX_RE`
///    with any Unicode decimal digits, years below 100 pivot at 50, and the
///    year must be within 1900..=2100.
///
/// # Errors
/// Only extension defects.
pub fn parse_german_date(date_str: &str) -> Result<Option<NaiveDate>, TextError> {
    let normalized = py_regex!(GERMAN_DATE_SEPARATOR)?.sub_literal(py_strip(date_str), ".")?;
    if let Some(date) = parse_ascii_dmy(&normalized) {
        return Ok(Some(date));
    }
    if py_regex!(DATE_DOT_FLEX_RE)?
        .match_start(&normalized)
        .is_none()
    {
        return Ok(None);
    }
    let mut parts = normalized
        .trim_end_matches('\n')
        .split('.')
        .map(py_int_digits);
    let (Some(Some(day)), Some(Some(month)), Some(Some(mut year))) =
        (parts.next(), parts.next(), parts.next())
    else {
        return Ok(None);
    };
    if year < 100 {
        year += if year < 50 { 2000 } else { 1900 };
    }
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) || !(1900..=2100).contains(&year) {
        return Ok(None);
    }
    let (Ok(day), Ok(month), Ok(year)) = (
        u32::try_from(day),
        u32::try_from(month),
        i64::try_from(year),
    ) else {
        return Ok(None);
    };
    Ok(py_date(year, month, day))
}

fn parse_ascii_dmy(normalized: &str) -> Option<NaiveDate> {
    let mut parts = normalized.split('.');
    let (day, month, year) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let ascii = |s: &str, lengths: &[usize]| {
        lengths.contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
    };
    if !ascii(day, &[1, 2]) || !ascii(month, &[1, 2]) || !ascii(year, &[2, 4]) {
        return None;
    }
    let day: u32 = day.parse().ok()?;
    let month: u32 = month.parse().ok()?;
    let mut year_value: i64 = year.parse().ok()?;
    if year.len() == 2 {
        year_value += if year_value >= 69 { 1900 } else { 2000 };
    }
    py_date(year_value, month, day)
}

/// `FrameMetadataExtractor._to_date` for strings: ISO `%Y-%m-%d`, then the
/// German numeric formats of [`parse_german_date`].
///
/// `dateparser` additionally accepted month names and relative phrases here;
/// those now yield `None` (documented behaviour change).
///
/// # Errors
/// Only extension defects.
pub fn parse_metadata_date_text(text: &str) -> Result<Option<NaiveDate>, TextError> {
    let stripped = py_strip(text);
    if stripped.is_empty() {
        return Ok(None);
    }
    if let Some(date) = strptime(stripped, StrptimeFormat::IsoDate)? {
        return Ok(Some(date));
    }
    parse_german_date(stripped)
}

/// `True` if every character of `text` is a Python decimal digit.
#[must_use]
pub fn is_all_decimal(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| py_decimal_value(c).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(y: i32, m: u32, day: u32) -> Option<NaiveDate> {
        NaiveDate::from_ymd_opt(y, m, day)
    }

    #[test]
    fn german_dates_match_dateparser_rules() -> Result<(), TextError> {
        let cases = [
            ("12.03.1985", d(1985, 3, 12)),
            ("1.2.23", d(2023, 2, 1)),
            ("1.2.68", d(2068, 2, 1)),
            ("1.2.69", d(1969, 2, 1)),
            ("12 . 03 . 2020", d(2020, 3, 12)),
            ("12 03 2020", d(2020, 3, 12)),
            ("12/03/2020", d(2020, 3, 12)),
            ("12-03-2020", d(2020, 3, 12)),
            ("1.2.0999", d(999, 2, 1)),
            ("29.2.2024", d(2024, 2, 29)),
            ("29.2.2023", None),
            ("31.4.2020", None),
            ("13.13.2020", None),
            ("1.2.123", None),
            // dateparser failed here; the unchanged fallback pivots at 50.
            ("1.2.0000", d(2000, 2, 1)),
            ("1.2.020", d(2020, 2, 1)),
            ("１.２.２０２０", d(2020, 2, 1)),
            ("٠١.٠٢.٢٠٢٠", d(2020, 2, 1)),
            ("１.２.６０", d(1960, 2, 1)),
            ("１.２.１８９９", None),
            // Behaviour change: dateparser used the current month for "00".
            ("00.05.2020", None),
            ("5.00.2020", None),
            ("", None),
            ("abc", None),
        ];
        for (input, expected) in cases {
            assert_eq!(parse_german_date(input)?, expected, "{input:?}");
        }
        Ok(())
    }

    #[test]
    fn clean_date_value_matches_strptime() -> Result<(), TextError> {
        let cases = [
            ("01.02.2020", Some("2020-02-01")),
            ("1.2.2020", Some("2020-02-01")),
            ("01 02 2020", Some("2020-02-01")),
            ("01022020", Some("2020-02-01")),
            ("31022020", None),
            ("01.02.85", Some("1985-02-01")),
            ("01.02.68", Some("2068-02-01")),
            ("01.02.0099", Some("1999-02-01")),
            ("01.02.0999", Some("999-02-01")),
            ("01.02.0000", None),
            ("  01.02.2020  ", Some("2020-02-01")),
            ("01.02.2020x", None),
            ("٠١.٠٢.٢٠٢٠", None),
            ("1٠.02.2020", Some("2020-02-10")),
            ("", None),
            ("garbage", None),
        ];
        for (input, expected) in cases {
            assert_eq!(clean_date_value(input)?.as_deref(), expected, "{input:?}");
        }
        Ok(())
    }

    #[test]
    fn iso_strptime_accepts_single_digit_fields() -> Result<(), TextError> {
        assert_eq!(
            strptime("2020-1-5", StrptimeFormat::IsoDate)?,
            d(2020, 1, 5)
        );
        assert_eq!(strptime("2020-01-05 ", StrptimeFormat::IsoDate)?, None);
        assert_eq!(strptime("20-01-05", StrptimeFormat::IsoDate)?, None);
        assert_eq!(parse_metadata_date_text(" 2020-01-05 ")?, d(2020, 1, 5));
        assert_eq!(parse_metadata_date_text("05.01.2020")?, d(2020, 1, 5));
        assert_eq!(parse_metadata_date_text("5. März 2020")?, None);
        Ok(())
    }
}

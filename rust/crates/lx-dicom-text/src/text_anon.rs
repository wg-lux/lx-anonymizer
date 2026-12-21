//! Non-Faker core of `anonymization/text_anonymizer.py`.
//!
//! Surrogate names come from Faker in Python; the random large-number
//! replacement stays in Python as well. This module owns the substitution
//! logic, where a miss leaks identity.

use chrono::{Days, NaiveDate};
use sha2::{Digest, Sha256};

use crate::dates::{StrptimeFormat, strptime};
use crate::error::TextError;
use crate::pyre::py_regex;
use crate::pyunicode::{
    is_py_space, is_py_word, py_ignorecase_eq, py_islower, py_istitle, py_isupper, py_lower,
    py_strip, py_title, py_upper,
};

/// `replace_umlauts`: ä/ö/ü/Ä/Ö/Ü only; `ß` is intentionally kept.
#[must_use]
pub fn replace_umlauts(text: &str) -> String {
    text.replace('ä', "ae")
        .replace('ö', "oe")
        .replace('ü', "ue")
        .replace('Ä', "AE")
        .replace('Ö', "OE")
        .replace('Ü', "UE")
}

/// `remove_titles`: drops `Dr. med. `, `Dr. ` and `Prof.`.
///
/// # Errors
/// Only extension defects.
pub fn remove_titles(name: &str) -> Result<String, TextError> {
    py_regex!(REMOVE_TITLES)?.sub_literal(name, "")
}

/// `cutoff_leading_text`: keep from the first line containing any flag.
#[must_use]
pub fn cutoff_leading_text(text: &str, flags: &[&str]) -> String {
    if flags.is_empty() {
        return text.to_owned();
    }
    let lines: Vec<&str> = text.split('\n').collect();
    lines
        .iter()
        .position(|line| flags.iter().any(|flag| line.contains(flag)))
        .and_then(|index| lines.get(index..))
        .map_or_else(|| text.to_owned(), |kept| kept.join("\n"))
}

/// `cutoff_trailing_text`: keep up to and including the first line with a flag.
#[must_use]
pub fn cutoff_trailing_text(text: &str, flags: &[&str]) -> String {
    if flags.is_empty() {
        return text.to_owned();
    }
    let lines: Vec<&str> = text.split('\n').collect();
    lines
        .iter()
        .position(|line| flags.iter().any(|flag| line.contains(flag)))
        .and_then(|index| lines.get(..=index))
        .map_or_else(|| text.to_owned(), |kept| kept.join("\n"))
}

/// `_preserve_case_like`.
#[must_use]
pub fn preserve_case_like(sample: &str, replacement: &str) -> String {
    if py_isupper(sample) {
        py_upper(replacement)
    } else if py_istitle(sample) {
        py_title(replacement)
    } else if py_islower(sample) {
        py_lower(replacement)
    } else {
        replacement.to_owned()
    }
}

/// Tokens of `_compile_name_patterns`: `re.split(r"[\s\-]+", name.strip())`.
fn name_tokens(name: &str) -> Vec<Vec<char>> {
    py_strip(name)
        .split(|c: char| is_py_space(c) || c == '-')
        .filter(|token| !token.is_empty())
        .map(|token| token.chars().collect())
        .collect()
}

/// Explicit scanner for `\b(tok1[ \-]+tok2...)\b` with `re.IGNORECASE`
/// (`_compile_name_patterns`), returning non-overlapping code-point spans.
///
/// Tokens never contain whitespace or `-`, so the greedy `[ \-]+` never needs
/// to backtrack, and each start position has at most one candidate match.
fn scan_name(chars: &[char], tokens: &[Vec<char>]) -> Vec<(usize, usize)> {
    let word_at = |i: usize| chars.get(i).is_some_and(|&c| is_py_word(c));
    let boundary = |i: usize| (i > 0 && word_at(i - 1)) != word_at(i);
    let try_at = |start: usize| -> Option<usize> {
        if !boundary(start) {
            return None;
        }
        let mut i = start;
        for (index, token) in tokens.iter().enumerate() {
            if index > 0 {
                let run = (i..)
                    .take_while(|&j| chars.get(j).is_some_and(|&c| c == ' ' || c == '-'))
                    .count();
                if run == 0 {
                    return None;
                }
                i += run;
            }
            for &pattern_char in token {
                let candidate = *chars.get(i)?;
                if !py_ignorecase_eq(pattern_char, candidate) {
                    return None;
                }
                i += 1;
            }
        }
        boundary(i).then_some(i)
    };
    let mut spans = Vec::new();
    let mut position = 0;
    while position < chars.len() {
        match try_at(position) {
            Some(end) if end > position => {
                spans.push((position, end));
                position = end;
            }
            _ => position += 1,
        }
    }
    spans
}

/// Replaces every whole-word, case-insensitive occurrence of `name` (with
/// flexible spaces/hyphens between its tokens) by `surrogate`, adapting the
/// surrogate's case to each match (`_safe_sub_all` + `_preserve_case_like`).
/// An empty or whitespace-only name leaves the text unchanged.
#[must_use]
pub fn replace_name(text: &str, name: &str, surrogate: &str) -> String {
    let tokens = name_tokens(name);
    if tokens.is_empty() {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let spans = scan_name(&chars, &tokens);
    if spans.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (start, end) in spans {
        out.extend(chars.get(last..start).unwrap_or_default());
        let matched: String = chars.get(start..end).unwrap_or_default().iter().collect();
        out.push_str(&preserve_case_like(&matched, surrogate));
        last = end;
    }
    out.extend(chars.get(last..).unwrap_or_default());
    out
}

/// `_shift_date_iso`: deterministic shift by `a + sha256(seed + iso) mod (b - a + 1)`.
///
/// Returns `Ok(None)` when `iso` is not `%Y-%m-%d` (Python returned `None`).
///
/// # Errors
/// [`TextError::InvalidInput`] for an empty window (`b < a`, Python raised
/// `ZeroDivisionError` or produced a meaningless offset) and
/// [`TextError::DateOutOfRange`] when the shifted date leaves years 1..=9999.
pub fn shift_date_iso(
    iso: &str,
    window: (i64, i64),
    seed: &str,
) -> Result<Option<NaiveDate>, TextError> {
    let Some(date) = strptime(iso, StrptimeFormat::IsoDate)? else {
        return Ok(None);
    };
    shift(date, window, &format!("{seed}{iso}")).map(Some)
}

fn shift(date: NaiveDate, (low, high): (i64, i64), material: &str) -> Result<NaiveDate, TextError> {
    if high < low {
        return Err(TextError::InvalidInput(format!(
            "date shift window ({low}, {high}) is empty"
        )));
    }
    let low = i128::from(low);
    let span = i128::from(high) - low + 1;
    let digest = Sha256::digest(material.as_bytes());
    let remainder = digest
        .iter()
        .fold(0_i128, |acc, &byte| (acc * 256 + i128::from(byte)) % span);
    let offset = i64::try_from(low + remainder).map_err(|_| TextError::DateOutOfRange)?;
    let shifted = if offset >= 0 {
        date.checked_add_days(Days::new(offset.unsigned_abs()))
    } else {
        date.checked_sub_days(Days::new(offset.unsigned_abs()))
    };
    shifted
        .filter(|d| (1..=9999).contains(&chrono::Datelike::year(d)))
        .ok_or(TextError::DateOutOfRange)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umlauts_keep_sharp_s() {
        assert_eq!(replace_umlauts("Müßig ÄÖÜäö"), "Mueßig AEOEUEaeoe");
    }

    #[test]
    fn titles_and_cutoffs() -> Result<(), TextError> {
        assert_eq!(remove_titles("Dr. med. Hans Prof.Meier")?, "Hans Meier");
        assert_eq!(cutoff_leading_text("a\nb FLAG\nc", &["FLAG"]), "b FLAG\nc");
        assert_eq!(cutoff_trailing_text("a\nb FLAG\nc", &["FLAG"]), "a\nb FLAG");
        assert_eq!(cutoff_leading_text("a\nb", &["x"]), "a\nb");
        assert_eq!(cutoff_leading_text("a\nb", &[]), "a\nb");
        assert_eq!(cutoff_trailing_text("a\nb", &[""]), "a");
        Ok(())
    }

    #[test]
    fn case_preservation() {
        assert_eq!(preserve_case_like("MÜLLER", "schmidt"), "SCHMIDT");
        assert_eq!(preserve_case_like("Müller", "straße"), "Straße");
        assert_eq!(preserve_case_like("müller", "Groß"), "groß");
        assert_eq!(preserve_case_like("mÜller", "Groß"), "Groß");
        assert_eq!(preserve_case_like("GROSS", "straße"), "STRASSE");
    }

    #[test]
    fn name_replacement_is_whole_word_and_case_insensitive() {
        assert_eq!(
            replace_name(
                "Herr MÜLLER und müllerin, Müller-Lüdenscheidt",
                "Müller",
                "Schmidt"
            ),
            "Herr SCHMIDT und müllerin, Schmidt-Lüdenscheidt"
        );
        assert_eq!(
            replace_name("Van  der-Meer kam", "Van der Meer", "Ab Cd"),
            "Ab Cd kam"
        );
        assert_eq!(
            replace_name("STRASSE Straße STRAẞE", "straße", "Weg"),
            "STRASSE Weg WEG"
        );
        assert_eq!(replace_name("abc", "  ", "x"), "abc");
        // Python \b: U+0308 is not a word character.
        assert_eq!(replace_name("Mu\u{308}ller", "ller", "x"), "Mu\u{308}x");
    }

    #[test]
    fn date_shift_is_deterministic() -> Result<(), TextError> {
        let shifted = shift_date_iso("2020-01-15", (-30, 30), "seed")?;
        // Known answer: sha256("seed2020-01-15") mod 61 == 50, offset +20
        // (computed with Python hashlib and with sha2 0.10.9).
        assert_eq!(shifted, NaiveDate::from_ymd_opt(2020, 2, 4));
        assert_eq!(shift_date_iso("2020-01-15", (-30, 30), "seed")?, shifted);
        assert_eq!(shift_date_iso("15.01.2020", (-30, 30), "seed")?, None);
        assert!(shift_date_iso("2020-01-15", (5, 1), "seed").is_err());
        assert_eq!(
            shift_date_iso("2020-01-15", (i64::MIN, i64::MAX), "seed"),
            Err(TextError::DateOutOfRange)
        );
        Ok(())
    }
}

//! OCR text normalization and gibberish scoring for frame overlays.
//!
//! This is the single implementation behind
//! `TesseOCRFrameProcessor._normalize_ocr_text` and friends. It reproduces the
//! removed Python bodies exactly, including Python `str` whitespace and letter
//! semantics (see [`crate::pytext`]) and the `regex_patterns` overlay patterns.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::GeometryError;
use crate::pytext::{cached_regex, is_py_alnum, is_py_alpha, is_py_space, py_split, py_strip};

const EXPECTED_OCR_CHARS: &str =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzÄÖÜäöüß0123456789 .,:;/-()[]";
const OCR_VOWELS: &str = "aeiouäöüAEIOUÄÖÜ";

// `regex_patterns.py` fragments. Python `\s` also matches U+001C..U+001F, so
// every `\s` is spelled `[\s\x1C-\x1F]` here.
const TIME_OVERLAY: &str = r"\d{1,2}:\d{2}(?::\d{2})?";
const DATE_OVERLAY: &str = r"\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{4}";
const CASE_OVERLAY: &str = r"[A-Z][\s\x1C-\x1F]*\d{4,}/\d{4}";
const COMPACT_CODE: &str = r"\b[A-Z][\s\x1C-\x1F]*\d{5,}\b|\b[A-Z]\d{5,}\b";
const DEVICE_ID: &str = r"\d{8,}";
const RATIO: &str = r"\b\d+(?:[.,]\d+)?/\d+(?:[.,]\d+)?\b";
const STANDALONE_NUMBER: &str = r"\b\d{4,}\b";

/// `OCR_ALLOWED_TEXT_RE = [^\w\s.,:;/-ÄÖÜäöüß]` with Python's `\w` (letters,
/// numbers, underscore) and `\s` spelled out. `/-Ä` is the range
/// U+002F..U+00C4, not a literal hyphen; the user confirmed it is intentional.
const OCR_DISALLOWED: &str = r"[^\p{L}\p{N}_\s\x1C-\x1F.,:;/-ÄÖÜäöüß]";

fn alternation(patterns: &[&str]) -> String {
    patterns
        .iter()
        .map(|pattern| format!("(?:{pattern})"))
        .collect::<Vec<_>>()
        .join("|")
}

/// `STRUCTURED_OVERLAY_RE`: used by [`is_gibberish`].
fn structured_overlay_re() -> Result<&'static Regex, GeometryError> {
    static PATTERN: OnceLock<String> = OnceLock::new();
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    let pattern = PATTERN.get_or_init(|| {
        alternation(&[
            TIME_OVERLAY,
            DATE_OVERLAY,
            CASE_OVERLAY,
            COMPACT_CODE,
            DEVICE_ID,
            RATIO,
        ])
    });
    cached_regex(&RE, pattern)
}

/// `STRUCTURED_OVERLAY_LOOSE_RE`: used by [`looks_structured_overlay_text`].
fn structured_overlay_loose_re() -> Result<&'static Regex, GeometryError> {
    static PATTERN: OnceLock<String> = OnceLock::new();
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    let pattern = PATTERN
        .get_or_init(|| alternation(&[TIME_OVERLAY, COMPACT_CODE, RATIO, STANDALONE_NUMBER]));
    cached_regex(&RE, pattern)
}

fn disallowed_re() -> Result<&'static Regex, GeometryError> {
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    cached_regex(&RE, OCR_DISALLOWED)
}

fn char_len(text: &str) -> usize {
    text.chars().count()
}

fn contains_vowel(word: &str) -> bool {
    word.chars().any(|c| OCR_VOWELS.contains(c))
}

fn count_matching(
    text: &str,
    predicate: impl Fn(char) -> Result<bool, GeometryError>,
) -> Result<usize, GeometryError> {
    let mut count = 0_usize;
    for c in text.chars() {
        if predicate(c)? {
            count += 1;
        }
    }
    Ok(count)
}

fn nonstandard_count(text: &str) -> usize {
    text.chars()
        .filter(|c| !EXPECTED_OCR_CHARS.contains(*c))
        .count()
}

/// Lossy `usize -> f64` for ratios over string lengths (exact below 2^53).
fn as_f64(value: usize) -> f64 {
    value as f64
}

/// NFC-compose, drop characters outside the OCR alphabet, collapse
/// punctuation runs to their first character and whitespace runs to one
/// space, then strip.
pub fn normalize_ocr_text(text: &str) -> Result<String, GeometryError> {
    if text.is_empty() {
        return Ok(String::new());
    }
    let composed: String = text.nfc().collect();
    let filtered = disallowed_re()?.replace_all(&composed, "");

    // REPEATED_PUNCT_RE then PUNCT_RUN_RE: any run of [.,:;] keeps its first char.
    let mut punct_collapsed = String::with_capacity(filtered.len());
    let mut in_punct_run = false;
    for c in filtered.chars() {
        let is_punct = matches!(c, '.' | ',' | ':' | ';');
        if !(is_punct && in_punct_run) {
            punct_collapsed.push(c);
        }
        in_punct_run = is_punct;
    }

    // MULTISPACE_2PLUS_RE: runs of two or more whitespace chars become one
    // space; a single whitespace char (including U+001C..U+001F) is kept.
    let mut space_collapsed = String::with_capacity(punct_collapsed.len());
    let mut pending_space: Option<(char, usize)> = None;
    for c in punct_collapsed.chars() {
        if is_py_space(c) {
            pending_space = match pending_space {
                None => Some((c, 1)),
                Some((first, run)) => Some((first, run + 1)),
            };
            continue;
        }
        flush_space_run(&mut space_collapsed, pending_space.take());
        space_collapsed.push(c);
    }
    flush_space_run(&mut space_collapsed, pending_space);

    Ok(py_strip(&space_collapsed).to_owned())
}

fn flush_space_run(out: &mut String, run: Option<(char, usize)>) {
    match run {
        Some((first, 1)) => out.push(first),
        Some(_) => out.push(' '),
        None => {}
    }
}

/// `STRUCTURED_OVERLAY_LOOSE_RE.search(text)`: times, compact codes, ratios and
/// any standalone run of four or more digits.
pub fn looks_structured_overlay_text(text: &str) -> Result<bool, GeometryError> {
    if text.is_empty() {
        return Ok(false);
    }
    Ok(structured_overlay_loose_re()?.is_match(text))
}

/// Gibberish detection for video OCR that never rejects structured overlays
/// (times, dates, case numbers, device IDs, ratios).
pub fn is_gibberish(text: &str) -> Result<bool, GeometryError> {
    let length = char_len(text);
    if length < 3 {
        return Ok(true);
    }
    if structured_overlay_re()?.is_match(text) {
        return Ok(false);
    }

    let length_f = as_f64(length);
    let alpha = count_matching(text, is_py_alpha)?;
    if as_f64(alpha) / length_f < 0.20 {
        return Ok(true);
    }

    if as_f64(nonstandard_count(text)) > 0.4 * length_f {
        return Ok(true);
    }

    let words: Vec<&str> = py_split(text).collect();
    if words.is_empty() {
        return Ok(true);
    }

    let multi_char_words = words.iter().filter(|word| char_len(word) > 1).count();
    let words_with_vowels = words
        .iter()
        .filter(|word| char_len(word) > 1 && contains_vowel(word))
        .count();
    if multi_char_words > 0 && as_f64(words_with_vowels) < 0.15 * as_f64(multi_char_words) {
        return Ok(true);
    }

    // Python: len(set(text.replace(" ", ""))) — only U+0020 is removed.
    let unique_chars = text
        .chars()
        .filter(|c| *c != ' ')
        .collect::<BTreeSet<_>>()
        .len();
    Ok(as_f64(unique_chars) < length_f * 0.1)
}

/// Continuous gibberish score in `[0, 1]`; higher is worse.
pub fn gibberish_score(text: &str) -> Result<f64, GeometryError> {
    if text.is_empty() {
        return Ok(1.0);
    }

    let mut score = 0.0_f64;
    let length = as_f64(char_len(text).max(1));

    let alpha_ratio = as_f64(count_matching(text, is_py_alpha)?) / length;
    if alpha_ratio < 0.2 {
        score += 0.35;
    } else if alpha_ratio < 0.35 {
        score += 0.15;
    }

    let nonstandard_ratio = as_f64(nonstandard_count(text)) / length;
    score += (nonstandard_ratio * 0.8).min(0.4);

    let punct_like = count_matching(text, |c| {
        Ok(!is_py_alnum(c)? && !is_py_space(c) && !".,:;/-".contains(c))
    })?;
    score += ((as_f64(punct_like) / length) * 0.6).min(0.2);

    let words: Vec<&str> = py_split(text).filter(|word| char_len(word) > 1).collect();
    if !words.is_empty() {
        let vowel_words = words.iter().filter(|word| contains_vowel(word)).count();
        let ratio = as_f64(vowel_words) / as_f64(words.len());
        if ratio < 0.15 {
            score += 0.25;
        } else if ratio < 0.3 {
            score += 0.1;
        }
    }

    Ok(score.clamp(0.0, 1.0))
}

/// Sort key for OCR candidates; smaller is better.
/// `(is_empty, is_gibberish, gibberish_score, -confidence, -char_length)`.
pub type CandidateRank = (u8, u8, f64, f64, i64);

/// Rank an OCR candidate. `confidence` must be finite.
pub fn candidate_rank(text: &str, confidence: f64) -> Result<CandidateRank, GeometryError> {
    if !confidence.is_finite() {
        return Err(GeometryError::argument(
            "confidence",
            format!("must be finite, got {confidence}"),
        ));
    }
    let is_empty = u8::from(text.is_empty());
    let is_gib = u8::from(!text.is_empty() && is_gibberish(text)?);
    let length =
        i64::try_from(char_len(text)).map_err(|_| GeometryError::Overflow("text length"))?;
    Ok((
        is_empty,
        is_gib,
        gibberish_score(text)?,
        -confidence,
        -length,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_composes_decomposed_umlauts() {
        assert_eq!(normalize_ocr_text("Mu\u{308}ller").unwrap(), "M\u{fc}ller");
        assert_eq!(
            normalize_ocr_text("A\u{308}O\u{308}U\u{308}").unwrap(),
            "\u{c4}\u{d6}\u{dc}"
        );
    }

    #[test]
    fn normalize_pins_the_slash_to_a_umlaut_range() {
        // Every char from '/' (U+002F) to 'Ä' (U+00C4) passes the filter.
        let disallowed = disallowed_re().unwrap();
        for c in '/'..='\u{c4}' {
            assert!(
                !disallowed.is_match(&c.to_string()),
                "{c:?} must be allowed"
            );
        }
        // Just outside the range: '-' (U+002D) and '×' (U+00D7) are removed;
        // '.' (U+002E) is listed explicitly; 'Å' (U+00C5) is a letter.
        for c in ['-', '\u{d7}', '\u{f7}', '!', '+'] {
            assert!(disallowed.is_match(&c.to_string()), "{c:?} must be removed");
        }
        for c in ['.', '\u{c5}', '\u{d6}', '\u{dc}', '\u{df}', '_'] {
            assert!(
                !disallowed.is_match(&c.to_string()),
                "{c:?} must be allowed"
            );
        }
        // Neighbours outside the range are dropped unless they are \w.
        assert_eq!(normalize_ocr_text("a-b").unwrap(), "ab");
        assert_eq!(normalize_ocr_text("\u{d7}\u{f7}").unwrap(), "");
        assert_eq!(normalize_ocr_text("\u{c5}").unwrap(), "\u{c5}");
    }

    #[test]
    fn normalize_collapses_runs() {
        assert_eq!(
            normalize_ocr_text("Patient:::   Müller").unwrap(),
            "Patient: Müller"
        );
        assert_eq!(normalize_ocr_text("abc.,;:abc").unwrap(), "abc.abc");
        assert_eq!(
            normalize_ocr_text("a\u{1c}b  c\u{1f}").unwrap(),
            "a\u{1c}b c"
        );
        assert_eq!(normalize_ocr_text("").unwrap(), "");
    }

    #[test]
    fn gibberish_and_structure() {
        assert!(!is_gibberish("Patient Müller").unwrap());
        assert!(is_gibberish("zzzx qwrty").unwrap());
        assert!(!is_gibberish("E 15702/2024").unwrap());
        assert!(is_gibberish("2024").unwrap());
        assert!(looks_structured_overlay_text("2024").unwrap());
        assert!(looks_structured_overlay_text("Z\u{1c}123456").unwrap());
        assert!(!looks_structured_overlay_text("").unwrap());
        assert_eq!(gibberish_score("").unwrap(), 1.0);
        assert_eq!(gibberish_score("##@@").unwrap(), 1.0);
    }

    #[test]
    fn candidate_rank_rejects_non_finite_confidence() {
        assert!(candidate_rank("x", f64::NAN).is_err());
        assert_eq!(candidate_rank("", 0.0).unwrap(), (1, 0, 1.0, -0.0, 0));
    }
}

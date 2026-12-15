//! Python `str` predicates and case mappings with CPython semantics.
//!
//! Rust's `char` predicates follow the Unicode properties, which differ from
//! CPython in a few places that matter for OCR text (`\x1c`..`\x1f` are Python
//! whitespace, `²` is a Python word character, combining marks are not). Every
//! table used here is generated from CPython by `tools/gen_python_parity.py`.

use crate::generated::{
    PY_ALPHA, PY_CASEFOLD_EXCEPTIONS, PY_DECIMAL_ZEROS, PY_IGNORECASE_EXTRA, PY_RE_CASED,
    PY_RE_LOWER, PY_SPACE, PY_TITLE_EXCEPTIONS, PY_TITLECASE_LETTERS, PY_WORD,
};

fn in_ranges(ranges: &[(u32, u32)], c: char) -> bool {
    let cp = u32::from(c);
    ranges
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `str.isspace()` for one character (also Python `re` `\s`).
#[must_use]
pub fn is_py_space(c: char) -> bool {
    in_ranges(PY_SPACE, c)
}

/// Python `re` `\w` (`str.isalnum()` or `_`).
#[must_use]
pub fn is_py_word(c: char) -> bool {
    in_ranges(PY_WORD, c)
}

/// `str.isalpha()` for one character.
#[must_use]
pub fn is_py_alpha_char(c: char) -> bool {
    in_ranges(PY_ALPHA, c)
}

/// `str.isalpha()`: non-empty and every character alphabetic.
#[must_use]
pub fn py_isalpha(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_py_alpha_char)
}

/// Value of a Python decimal digit (`re` `\d`, `str.isdecimal`), as `int()` sees it.
#[must_use]
pub fn py_decimal_value(c: char) -> Option<u32> {
    let cp = u32::from(c);
    let index = PY_DECIMAL_ZEROS.partition_point(|&zero| zero <= cp);
    let zero = *PY_DECIMAL_ZEROS.get(index.checked_sub(1)?)?;
    let value = cp - zero;
    (value < 10).then_some(value)
}

/// `int(s)` restricted to a non-empty run of decimal digits (no sign, no `_`).
#[must_use]
pub fn py_int_digits(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    s.chars().try_fold(0_u64, |acc, c| {
        let digit = py_decimal_value(c)?;
        acc.checked_mul(10)?.checked_add(u64::from(digit))
    })
}

/// `str.strip()` with no arguments.
#[must_use]
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

/// `str.split()` with no arguments.
#[must_use]
pub fn py_split_whitespace(s: &str) -> Vec<&str> {
    s.split(is_py_space)
        .filter(|part| !part.is_empty())
        .collect()
}

/// Number of code points, i.e. Python `len(str)`.
#[must_use]
pub fn py_len(s: &str) -> usize {
    s.chars().count()
}

/// `s[start:end]` with Python code-point indices (clamped like slicing).
#[must_use]
pub fn py_slice(s: &str, start: usize, end: usize) -> &str {
    let byte_at = |index: usize| s.char_indices().nth(index).map_or(s.len(), |(b, _)| b);
    let start_byte = byte_at(start);
    let end_byte = byte_at(end).max(start_byte);
    s.get(start_byte..end_byte).unwrap_or_default()
}

/// Code-point index of the first occurrence of `needle` (Python `str.find`).
#[must_use]
pub fn py_find(haystack: &str, needle: &str) -> Option<usize> {
    haystack
        .find(needle)
        .map(|byte| haystack.get(..byte).map_or(0, py_len))
}

fn is_titlecase_letter(c: char) -> bool {
    PY_TITLECASE_LETTERS.binary_search(&u32::from(c)).is_ok()
}

/// CPython `_PyUnicode_IsCased`: Lowercase, Uppercase or titlecase letter.
fn is_cased(c: char) -> bool {
    c.is_lowercase() || c.is_uppercase() || is_titlecase_letter(c)
}

/// `str.isupper()`.
#[must_use]
pub fn py_isupper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_lowercase() || is_titlecase_letter(c) {
            return false;
        }
        if c.is_uppercase() {
            cased = true;
        }
    }
    cased
}

/// `str.islower()`.
#[must_use]
pub fn py_islower(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_uppercase() || is_titlecase_letter(c) {
            return false;
        }
        if c.is_lowercase() {
            cased = true;
        }
    }
    cased
}

/// `str.istitle()`.
#[must_use]
pub fn py_istitle(s: &str) -> bool {
    let mut cased = false;
    let mut previous_is_cased = false;
    for c in s.chars() {
        if c.is_uppercase() || is_titlecase_letter(c) {
            if previous_is_cased {
                return false;
            }
            previous_is_cased = true;
            cased = true;
        } else if c.is_lowercase() {
            if !previous_is_cased {
                return false;
            }
            previous_is_cased = true;
            cased = true;
        } else {
            previous_is_cased = false;
        }
    }
    cased
}

/// `str.upper()`.
#[must_use]
pub fn py_upper(s: &str) -> String {
    s.to_uppercase()
}

/// `str.lower()` (includes the final-sigma rule, like CPython).
#[must_use]
pub fn py_lower(s: &str) -> String {
    s.to_lowercase()
}

fn lookup_str(table: &'static [(u32, &'static str)], c: char) -> Option<&'static str> {
    table
        .binary_search_by_key(&u32::from(c), |&(cp, _)| cp)
        .ok()
        .and_then(|index| table.get(index))
        .map(|&(_, mapped)| mapped)
}

/// `str.title()`, following CPython's `do_title`.
#[must_use]
pub fn py_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut previous_is_cased = false;
    for (byte, c) in s.char_indices() {
        if previous_is_cased {
            if c == '\u{3A3}' {
                // Capital sigma lowercases contextually (final sigma); let the
                // standard library decide with the full string as context.
                let prefix_len = s.get(..byte).map_or(0, |p| p.to_lowercase().len());
                let lowered = s.to_lowercase();
                let sigma = lowered
                    .get(prefix_len..)
                    .and_then(|rest| rest.chars().next())
                    .unwrap_or('\u{3C3}');
                out.push(sigma);
            } else {
                out.extend(c.to_lowercase());
            }
        } else if let Some(mapped) = lookup_str(PY_TITLE_EXCEPTIONS, c) {
            out.push_str(mapped);
        } else {
            out.extend(c.to_uppercase());
        }
        previous_is_cased = is_cased(c);
    }
    out
}

/// `str.casefold()`.
#[must_use]
pub fn py_casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match lookup_str(PY_CASEFOLD_EXCEPTIONS, c) {
            Some(mapped) => out.push_str(mapped),
            None => out.extend(c.to_lowercase()),
        }
    }
    out
}

fn re_lower(c: char) -> u32 {
    let cp = u32::from(c);
    PY_RE_LOWER
        .binary_search_by_key(&cp, |&(from, _)| from)
        .ok()
        .and_then(|index| PY_RE_LOWER.get(index))
        .map_or(cp, |&(_, to)| to)
}

/// Whether `candidate` matches the literal `pattern_char` under `re.IGNORECASE`.
///
/// Mirrors `re._compiler._compile` for Unicode literals: uncased literals match
/// exactly, otherwise the simple lowercase must agree, widened by
/// `re._casefix._EXTRA_CASES`. The generator verifies this model exhaustively.
#[must_use]
pub fn py_ignorecase_eq(pattern_char: char, candidate: char) -> bool {
    if !in_ranges(PY_RE_CASED, pattern_char) {
        return pattern_char == candidate;
    }
    let lo = re_lower(pattern_char);
    let candidate_lo = re_lower(candidate);
    if candidate_lo == lo {
        return true;
    }
    PY_IGNORECASE_EXTRA
        .binary_search_by_key(&lo, |&(key, _)| key)
        .ok()
        .and_then(|index| PY_IGNORECASE_EXTRA.get(index))
        .is_some_and(|&(_, extra)| extra.contains(&candidate_lo))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_whitespace_includes_file_separators() {
        for c in [
            '\x1c', '\x1d', '\x1e', '\x1f', ' ', '\u{a0}', '\u{3000}', '\u{85}',
        ] {
            assert!(is_py_space(c), "{c:?}");
        }
        assert!(!is_py_space('\u{200b}'));
        assert!(!is_py_space('\u{180e}'));
        assert_eq!(py_strip("\x1c Müller \x1f"), "Müller");
        assert_eq!(py_split_whitespace("a\x1db  c"), vec!["a", "b", "c"]);
    }

    #[test]
    fn python_word_differs_from_unicode_word() {
        assert!(is_py_word('²'));
        assert!(!is_py_word('\u{308}'));
        assert!(is_py_word('ß'));
        assert!(is_py_word('_'));
        assert!(!is_py_word('‿'));
    }

    #[test]
    fn decimal_values_cover_non_ascii_digits() {
        assert_eq!(py_decimal_value('7'), Some(7));
        assert_eq!(py_decimal_value('٣'), Some(3));
        assert_eq!(py_decimal_value('９'), Some(9));
        assert_eq!(py_decimal_value('²'), None);
        assert_eq!(py_decimal_value('a'), None);
        assert_eq!(py_int_digits("２０２０"), Some(2020));
        assert_eq!(py_int_digits(""), None);
    }

    #[test]
    fn case_predicates_follow_cpython() {
        assert!(py_isupper("MÜLLER"));
        assert!(py_isupper("ẞ"));
        assert!(!py_isupper("ß"));
        assert!(py_islower("straße"));
        assert!(py_istitle("Müller-Lüdenscheidt"));
        assert!(!py_istitle("McDonald"));
        assert!(!py_istitle("123"));
    }

    #[test]
    fn title_and_casefold_follow_cpython() {
        assert_eq!(py_title("straße"), "Straße");
        assert_eq!(py_title("ßa"), "Ssa");
        assert_eq!(py_title("müller-lüdenscheidt"), "Müller-Lüdenscheidt");
        assert_eq!(py_title("o'neil"), "O'Neil");
        assert_eq!(py_title("ΣΟΦΟΣ"), "Σοφος");
        assert_eq!(py_upper("straße"), "STRASSE");
        assert_eq!(py_casefold("Straße"), "strasse");
        assert_eq!(py_casefold("ẞ"), "ss");
        assert_eq!(py_casefold("Señor"), "señor");
    }

    #[test]
    fn ignorecase_equivalences() {
        assert!(py_ignorecase_eq('ß', 'ẞ'));
        assert!(py_ignorecase_eq('ẞ', 'ß'));
        assert!(py_ignorecase_eq('i', '\u{130}'));
        assert!(py_ignorecase_eq('i', '\u{131}'));
        assert!(py_ignorecase_eq('s', 'ſ'));
        assert!(py_ignorecase_eq('k', '\u{212a}'));
        assert!(py_ignorecase_eq('ü', 'Ü'));
        assert!(!py_ignorecase_eq('u', 'ü'));
        assert!(!py_ignorecase_eq('-', '_'));
    }

    #[test]
    fn slicing_uses_code_points() {
        assert_eq!(py_slice("äöüx", 1, 3), "öü");
        assert_eq!(py_slice("abc", 2, 10), "c");
        assert_eq!(py_slice("abc", 5, 10), "");
        assert_eq!(py_find("äbc Müller", "Müller"), Some(4));
    }
}

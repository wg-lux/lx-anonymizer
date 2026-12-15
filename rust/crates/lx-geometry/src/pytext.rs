//! Python `str` semantics that Rust's standard library does not share.
//!
//! Python `str.isspace`, `str.split()`, `str.strip()` and the `re` class `\s`
//! include U+001C..U+001F (information separators); Rust's `char::is_whitespace`
//! and the `regex` crate's `\s` do not. Python `str.isalpha` is the Unicode
//! general category `L`, while Rust's `char::is_alphabetic` also admits `Nl`
//! and `Other_Alphabetic` marks. The helpers here reproduce Python.

use std::sync::OnceLock;

use regex::Regex;

use crate::GeometryError;

/// Python `str.isspace` for one character.
pub(crate) fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python `str.split()` without arguments: split on runs of Python whitespace.
pub(crate) fn py_split(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_py_space).filter(|word| !word.is_empty())
}

/// Python `str.strip()` without arguments.
pub(crate) fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_space)
}

/// Compile a pattern once; a compile failure is a defect reported as
/// [`GeometryError::Invariant`] instead of a panic.
pub(crate) fn cached_regex(
    cell: &'static OnceLock<Result<Regex, String>>,
    pattern: &str,
) -> Result<&'static Regex, GeometryError> {
    cell.get_or_init(|| Regex::new(pattern).map_err(|err| err.to_string()))
        .as_ref()
        .map_err(|err| GeometryError::Invariant(format!("regex {pattern:?} failed: {err}")))
}

fn char_class_matches(
    cell: &'static OnceLock<Result<Regex, String>>,
    pattern: &str,
    c: char,
) -> Result<bool, GeometryError> {
    let mut buffer = [0_u8; 4];
    Ok(cached_regex(cell, pattern)?.is_match(c.encode_utf8(&mut buffer)))
}

/// Python `str.isalpha` for one character (general category `L`).
pub(crate) fn is_py_alpha(c: char) -> Result<bool, GeometryError> {
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    char_class_matches(&RE, r"\A\p{L}\z", c)
}

/// Python `str.isalnum` for one character (general categories `L` and `N`).
pub(crate) fn is_py_alnum(c: char) -> Result<bool, GeometryError> {
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    char_class_matches(&RE, r"\A[\p{L}\p{N}]\z", c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_whitespace_includes_information_separators() {
        for c in [
            '\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}', ' ', '\t', '\u{a0}', '\u{3000}',
        ] {
            assert!(is_py_space(c), "{c:?}");
        }
        for c in ['a', '_', '\u{200b}', '\u{1b}'] {
            assert!(!is_py_space(c), "{c:?}");
        }
    }

    #[test]
    fn split_and_strip_follow_python() {
        assert_eq!(
            py_split("\u{1c}a\u{1d}b  c\u{1f}").collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        assert_eq!(py_strip("\u{1c} x \u{1f}"), "x");
    }

    #[test]
    fn alpha_is_general_category_letter() {
        assert!(is_py_alpha('ä').unwrap());
        assert!(is_py_alpha('ß').unwrap());
        // Roman numeral (Nl) and combining diaeresis (Mn) are not letters.
        assert!(!is_py_alpha('Ⅻ').unwrap());
        assert!(!is_py_alpha('\u{308}').unwrap());
        assert!(is_py_alnum('Ⅻ').unwrap());
        assert!(is_py_alnum('①').unwrap());
        assert!(!is_py_alnum('_').unwrap());
    }
}

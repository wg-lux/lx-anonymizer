//! Exact reproductions of the Python string and number semantics the original
//! video helpers relied on (`str.strip`, `str.splitlines`, `int(str)`,
//! `round`). Only ASCII digits are accepted where Python would also accept
//! other Unicode decimal digits; that divergence is deliberate and documented
//! in `BINDING_PLAN.md`.

/// Python `str.isspace()` for one character.
///
/// Python treats the information separators U+001C..U+001F as whitespace;
/// Rust's `char::is_whitespace` does not.
pub fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python `str.strip()` without arguments.
pub fn python_strip(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

/// Is `c` a Python `str.splitlines()` boundary?
fn is_line_boundary(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{0b}'
            | '\u{0c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// The first element of Python `text.splitlines()`, or `None` for empty text.
pub fn python_first_line(text: &str) -> Option<&str> {
    if text.is_empty() {
        return None;
    }
    Some(text.split(is_line_boundary).next().unwrap_or(text))
}

/// Parses ASCII digits with single underscores between digit groups
/// (`\d+(_\d+)*` restricted to ASCII), returning `None` on any other shape or
/// on `u64` overflow.
pub fn parse_underscored_digits(text: &str) -> Option<u64> {
    if text.is_empty() || text.starts_with('_') || text.ends_with('_') {
        return None;
    }
    let mut value: u64 = 0;
    let mut previous_underscore = false;
    for c in text.chars() {
        if c == '_' {
            if previous_underscore {
                return None;
            }
            previous_underscore = true;
            continue;
        }
        previous_underscore = false;
        let digit = c.to_digit(10)?;
        if !c.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u64::from(digit))?;
    }
    Some(value)
}

/// Splits one optional leading `+` or `-`.
pub fn split_sign(text: &str) -> (bool, &str) {
    if let Some(rest) = text.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = text.strip_prefix('+') {
        (false, rest)
    } else {
        (false, text)
    }
}

/// Python `int(text)` for base-10 strings, restricted to ASCII digits and
/// the `i64` range. Returns `None` where Python raises `ValueError` (and for
/// out-of-range values Python would still accept).
pub fn python_int_from_str(text: &str) -> Option<i64> {
    let stripped = python_strip(text);
    let (negative, digits) = split_sign(stripped);
    let magnitude = parse_underscored_digits(digits)?;
    if negative {
        if magnitude == 1u64 << 63 {
            return Some(i64::MIN);
        }
        i64::try_from(magnitude).ok().map(|value| -value)
    } else {
        i64::try_from(magnitude).ok()
    }
}

/// Python `int(round(value))` for finite floats: round half to even.
/// Returns `None` for non-finite values or results outside `i64`.
pub fn python_round_to_i64(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let rounded = value.round_ties_even();
    // i64::MAX as f64 rounds up to 2^63, which is out of range.
    if rounded >= -(2f64.powi(63)) && rounded < 2f64.powi(63) {
        // Exact: `rounded` is an integral f64 inside the i64 range.
        #[allow(clippy::cast_possible_truncation)]
        Some(rounded as i64)
    } else {
        None
    }
}

/// Python `int(value)` for a finite float (truncation toward zero).
pub fn python_trunc_to_i64(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    python_round_to_i64(value.trunc())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn strip_matches_python_information_separators() {
        assert_eq!(python_strip("\u{1c} 30 \u{1f}\n"), "30");
        assert_eq!(python_strip("\u{a0}x\u{2003}"), "x");
        assert_eq!(python_strip(""), "");
    }

    #[test]
    fn first_line_uses_python_boundaries() {
        assert_eq!(python_first_line("1/600\n1/30"), Some("1/600"));
        assert_eq!(python_first_line("1/600\u{2028}x"), Some("1/600"));
        assert_eq!(python_first_line("1/600\u{1e}x"), Some("1/600"));
        assert_eq!(python_first_line("abc"), Some("abc"));
        assert_eq!(python_first_line(""), None);
    }

    #[test]
    fn int_parsing_matches_python_for_ascii() {
        for (text, expected) in [
            ("640", Some(640)),
            (" +640 ", Some(640)),
            ("-0", Some(0)),
            ("0640", Some(640)),
            ("1_000", Some(1000)),
            ("1__000", None),
            ("_1", None),
            ("1_", None),
            ("640.0", None),
            ("", None),
            ("-", None),
            ("True", None),
            ("9223372036854775807", Some(i64::MAX)),
            ("-9223372036854775808", Some(i64::MIN)),
            ("9223372036854775808", None),
            ("\u{0966}", None),
        ] {
            assert_eq!(python_int_from_str(text), expected, "{text:?}");
        }
    }

    #[test]
    fn rounding_is_half_to_even() {
        assert_eq!(python_round_to_i64(0.5), Some(0));
        assert_eq!(python_round_to_i64(1.5), Some(2));
        assert_eq!(python_round_to_i64(2.5), Some(2));
        assert_eq!(python_round_to_i64(-2.5), Some(-2));
        assert_eq!(python_round_to_i64(f64::NAN), None);
        assert_eq!(python_round_to_i64(1e300), None);
        assert_eq!(python_trunc_to_i64(-2.9), Some(-2));
        assert_eq!(python_trunc_to_i64(f64::INFINITY), None);
    }
}

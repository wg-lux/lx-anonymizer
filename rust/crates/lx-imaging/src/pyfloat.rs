//! Python numeric and string semantics needed for bit-for-bit parity.

use crate::error::{ImagingError, ImagingResult};

/// `int(round(value))` for a Python float: ties to even, `ValueError` for NaN and
/// `OverflowError` for infinities. Values beyond `i64` saturate is not Python
/// behaviour, so they fail as overflow too; callers clamp before converting when
/// Python would clamp a huge integer.
pub fn round_half_even_to_i64(value: f64) -> ImagingResult<i64> {
    if value.is_nan() {
        return Err(ImagingError::Argument(
            "cannot convert float NaN to integer".to_owned(),
        ));
    }
    let rounded = value.round_ties_even();
    to_i64_exact(rounded)
}

/// `int(value)` for a Python float (truncation toward zero).
pub fn trunc_to_i64(value: f64) -> ImagingResult<i64> {
    if value.is_nan() {
        return Err(ImagingError::Argument(
            "cannot convert float NaN to integer".to_owned(),
        ));
    }
    to_i64_exact(value.trunc())
}

fn to_i64_exact(integral: f64) -> ImagingResult<i64> {
    // 2**63 is exactly representable; every f64 strictly below it fits in i64.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if !(-LIMIT..LIMIT).contains(&integral) {
        return Err(ImagingError::Overflow(format!(
            "float {integral} does not fit a 64-bit integer"
        )));
    }
    // In range and integral: the cast is exact.
    #[allow(clippy::cast_possible_truncation)]
    Ok(integral as i64)
}

/// `round(value)` followed by clamping into `[low, high]`, as Python does with
/// `max(low, min(int(round(value)), high))`. Huge finite values clamp instead
/// of overflowing, because Python integers are unbounded.
pub fn round_clamp(value: f64, low: i64, high: i64) -> ImagingResult<i64> {
    if value.is_nan() {
        return Err(ImagingError::Argument(
            "cannot convert float NaN to integer".to_owned(),
        ));
    }
    if value.is_infinite() {
        return Err(ImagingError::Overflow(
            "cannot convert float infinity to integer".to_owned(),
        ));
    }
    let rounded = value.round_ties_even();
    // `min(int, high)` then `max(low, ...)`, evaluated in the f64 domain first so
    // magnitudes beyond i64 cannot overflow.
    #[allow(clippy::cast_precision_loss)]
    let (low_f, high_f) = (low as f64, high as f64);
    if rounded >= high_f {
        return Ok(high.max(low));
    }
    if rounded <= low_f {
        return Ok(low);
    }
    to_i64_exact(rounded).map(|v| v.clamp(low, high.max(low)))
}

/// Python's `max(iterable)` over floats: keeps the first element and replaces it
/// only when a later one compares strictly greater (so NaN handling is positional).
pub fn python_max(values: &[f64]) -> Option<f64> {
    let (&first, rest) = values.split_first()?;
    Some(rest.iter().fold(
        first,
        |best, &value| if value > best { value } else { best },
    ))
}

/// `numpy.argmax` over f32: the first maximum, where the first NaN wins.
pub fn numpy_argmax(values: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() {
            return Some(index);
        }
        match best {
            Some((_, current)) if value <= current => {}
            _ => best = Some((index, value)),
        }
    }
    best.map(|(index, _)| index)
}

/// `sum(values)` for Python floats (CPython 3.12+ Neumaier compensation).
pub fn python_sum(values: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    let mut compensation = 0.0_f64;
    for &x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            compensation += (total - t) + x;
        } else {
            compensation += (x - t) + total;
        }
        total = t;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

/// `str.isspace()` for one character (CPython `Py_UNICODE_ISSPACE`), which adds
/// U+001C..U+001F to Unicode `White_Space` and omits U+180E.
pub fn python_is_space(c: char) -> bool {
    matches!(
        c,
        '\u{09}'..='\u{0D}'
            | '\u{1C}'..='\u{20}'
            | '\u{85}'
            | '\u{A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

/// `str.strip()` with no arguments.
pub fn python_strip(text: &str) -> &str {
    text.trim_matches(python_is_space)
}

/// `str.split()` with no arguments.
pub fn python_split(text: &str) -> impl Iterator<Item = &str> {
    text.split(python_is_space).filter(|part| !part.is_empty())
}

/// Code points of the digit zero of every Unicode `Nd` block (Unicode 15.0, the
/// table of CPython 3.12). Each block holds the ten digits contiguously.
const DECIMAL_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];

/// Decimal value of a Unicode `Nd` character (`unicodedata.decimal`).
pub fn decimal_value(c: char) -> Option<u32> {
    let code = u32::from(c);
    DECIMAL_ZEROS
        .iter()
        .find(|&&zero| (zero..zero + 10).contains(&code))
        .map(|&zero| code - zero)
}

/// `int(text)` for an already stripped, non-empty string: optional sign, Unicode
/// decimal digits, single underscores between digits. Returns `None` where
/// Python raises `ValueError`, and `Overflow` beyond `i64`.
pub fn parse_python_int(text: &str) -> ImagingResult<Option<i64>> {
    let mut chars = text.chars().peekable();
    let negative = match chars.peek() {
        Some('-') => {
            chars.next();
            true
        }
        Some('+') => {
            chars.next();
            false
        }
        _ => false,
    };
    let mut value: i128 = 0;
    let mut seen_digit = false;
    let mut previous_underscore = false;
    for c in chars {
        if c == '_' {
            if !seen_digit || previous_underscore {
                return Ok(None);
            }
            previous_underscore = true;
            continue;
        }
        let Some(digit) = decimal_value(c) else {
            return Ok(None);
        };
        seen_digit = true;
        previous_underscore = false;
        value = value * 10 + i128::from(digit);
        if value > i128::from(i64::MAX) + 1 {
            return Err(ImagingError::Overflow(format!(
                "integer string {text:?} does not fit a 64-bit integer"
            )));
        }
    }
    if !seen_digit || previous_underscore {
        return Ok(None);
    }
    let signed = if negative { -value } else { value };
    i64::try_from(signed).map(Some).map_err(|_| {
        ImagingError::Overflow(format!(
            "integer string {text:?} does not fit a 64-bit integer"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_half_to_even() {
        let cases = [
            (0.5, 0),
            (1.5, 2),
            (2.5, 2),
            (-0.5, 0),
            (-1.5, -2),
            (2.4999, 2),
        ];
        for (value, expected) in cases {
            assert_eq!(round_half_even_to_i64(value), Ok(expected), "{value}");
        }
        assert!(round_half_even_to_i64(f64::NAN).is_err());
        assert!(matches!(
            round_half_even_to_i64(f64::INFINITY),
            Err(ImagingError::Overflow(_))
        ));
    }

    #[test]
    fn round_clamp_handles_huge_values() {
        assert_eq!(round_clamp(1e300, 0, 10), Ok(10));
        assert_eq!(round_clamp(-1e300, 0, 10), Ok(0));
        assert_eq!(round_clamp(4.5, 0, 10), Ok(4));
        assert!(round_clamp(f64::INFINITY, 0, 10).is_err());
    }

    #[test]
    fn python_max_is_positional_for_nan() {
        assert!(python_max(&[f64::NAN, 3.0]).is_some_and(f64::is_nan));
        assert_eq!(python_max(&[1.0, f64::NAN, 3.0]), Some(3.0));
        assert_eq!(python_max(&[]), None);
    }

    #[test]
    fn numpy_argmax_prefers_first_max_and_first_nan() {
        assert_eq!(numpy_argmax(&[1.0, 3.0, 3.0]), Some(1));
        assert_eq!(numpy_argmax(&[1.0, f32::NAN, 5.0, f32::NAN]), Some(1));
        assert_eq!(numpy_argmax(&[]), None);
    }

    #[test]
    fn parses_python_int_strings() {
        let ok = [
            ("0", 0),
            ("+5", 5),
            ("-12", -12),
            ("1_000", 1000),
            ("\u{0663}", 3),
            ("1\u{ff12}", 12),
        ];
        for (text, expected) in ok {
            assert_eq!(parse_python_int(text), Ok(Some(expected)), "{text}");
        }
        for bad in ["", "-", "_1", "1_", "1__0", "1.0", "0x10", "+-1", "1 2"] {
            assert_eq!(parse_python_int(bad), Ok(None), "{bad}");
        }
        assert!(parse_python_int("99999999999999999999").is_err());
    }

    #[test]
    fn sum_is_compensated() {
        assert_eq!(python_sum(&[0.1, 0.2, 0.3]), 0.6);
        assert_eq!(python_sum(&[1e100, 1.0, -1e100]), 1.0);
        assert_eq!(python_sum(&[]), 0.0);
    }

    #[test]
    fn whitespace_matches_cpython() {
        assert!(python_is_space('\u{1c}'));
        assert!(!python_is_space('\u{180e}'));
        assert_eq!(python_strip("\u{3000} a b\u{85}"), "a b");
        assert_eq!(
            python_split(" a\u{1f}b  c ").collect::<Vec<_>>(),
            vec!["a", "b", "c"]
        );
    }
}

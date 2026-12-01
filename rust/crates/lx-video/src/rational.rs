//! Exact rational numbers parsed with Python `fractions.Fraction(str)` grammar.
//!
//! FFprobe reports frame rates and time bases as strings such as `30000/1001`
//! or `1/90000`. The original Python used `Fraction(text)`, so this module
//! reproduces that grammar exactly for ASCII input:
//!
//! ```text
//! \s* [+-]? (?=\d|\.\d) (\d*|\d+(_\d+)*)
//!   ( \s*/\s* \d+(_\d+)*  |  (\.(\d*|\d+(_\d+)*))? ([eE][+-]?\d+(_\d+)*)? ) \s*
//! ```
//!
//! Values are held as `Ratio<i64>`. Inputs whose reduced value does not fit
//! are rejected with [`FractionError::Overflow`] instead of being rounded.

use num_rational::Ratio;

use crate::pycompat::{is_python_space, parse_underscored_digits, split_sign};

/// Why a string is not an acceptable fraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FractionError {
    /// Python raises `ValueError("Invalid literal for Fraction")`.
    #[error("not a fraction literal")]
    Syntax,
    /// Python raises `ZeroDivisionError`.
    #[error("zero denominator")]
    ZeroDenominator,
    /// The exact value does not fit `Ratio<i64>`.
    #[error("fraction exceeds the supported 64-bit range")]
    Overflow,
}

/// Is `text` a non-empty run of ASCII digits with single inner underscores,
/// or (when `allow_empty`) empty?
fn digit_group(text: &str, allow_empty: bool) -> Result<Option<u64>, FractionError> {
    if text.is_empty() {
        return if allow_empty {
            Ok(None)
        } else {
            Err(FractionError::Syntax)
        };
    }
    if !text.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return Err(FractionError::Syntax);
    }
    // Syntax is valid digits/underscores; distinguish overflow from shape errors.
    let normalized_ok = !text.starts_with('_') && !text.ends_with('_') && !text.contains("__");
    if !normalized_ok {
        return Err(FractionError::Syntax);
    }
    parse_underscored_digits(text)
        .map(Some)
        .ok_or(FractionError::Overflow)
}

fn pow10(exponent: u32) -> Result<u64, FractionError> {
    10u64.checked_pow(exponent).ok_or(FractionError::Overflow)
}

/// Parses `text` exactly as Python `Fraction(text)` would (ASCII digits only).
pub fn parse_fraction(text: &str) -> Result<Ratio<i64>, FractionError> {
    let body = text.trim_matches(is_python_space);
    let (negative, unsigned) = split_sign(body);
    // Lookahead (?=\d|\.\d).
    let mut chars = unsigned.chars();
    let lookahead_ok = match (chars.next(), chars.next()) {
        (Some(first), _) if first.is_ascii_digit() => true,
        (Some('.'), Some(second)) => second.is_ascii_digit(),
        _ => false,
    };
    if !lookahead_ok {
        return Err(FractionError::Syntax);
    }

    let (numerator, denominator) = if let Some((num_text, denom_text)) = unsigned.split_once('/') {
        let num_text = num_text.trim_end_matches(is_python_space);
        let denom_text = denom_text.trim_start_matches(is_python_space);
        let numerator = digit_group(num_text, false)?.unwrap_or(0);
        let denominator = digit_group(denom_text, false)?.unwrap_or(0);
        (numerator, denominator)
    } else {
        parse_decimal(unsigned)?
    };

    if denominator == 0 {
        return Err(FractionError::ZeroDenominator);
    }
    let numerator = i64::try_from(numerator).map_err(|_| FractionError::Overflow)?;
    let denominator = i64::try_from(denominator).map_err(|_| FractionError::Overflow)?;
    let signed = if negative { -numerator } else { numerator };
    Ok(Ratio::new(signed, denominator))
}

/// Parses `int[.frac][e[+-]exp]` into an unreduced numerator/denominator pair.
fn parse_decimal(text: &str) -> Result<(u64, u64), FractionError> {
    let (mantissa, exponent_text) = match text.find(['e', 'E']) {
        Some(position) => (
            text.get(..position).ok_or(FractionError::Syntax)?,
            Some(text.get(position + 1..).ok_or(FractionError::Syntax)?),
        ),
        None => (text, None),
    };
    let (int_text, decimal_text) = match mantissa.split_once('.') {
        Some((int_text, decimal_text)) => (int_text, Some(decimal_text)),
        None => (mantissa, None),
    };
    let mut numerator = digit_group(int_text, true)?.unwrap_or(0);
    let mut denominator: u64 = 1;

    if let Some(decimal_text) = decimal_text {
        // Validate the full group, then drop trailing zeros: they do not change
        // the value and would otherwise overflow the scale needlessly.
        digit_group_shape(decimal_text)?;
        let digits: String = decimal_text.chars().filter(|c| *c != '_').collect();
        let significant = digits.trim_end_matches('0');
        if !significant.is_empty() {
            let scale_digits =
                u32::try_from(significant.len()).map_err(|_| FractionError::Overflow)?;
            let scale = pow10(scale_digits)?;
            let fraction = parse_underscored_digits(significant).ok_or(FractionError::Overflow)?;
            numerator = numerator
                .checked_mul(scale)
                .and_then(|value| value.checked_add(fraction))
                .ok_or(FractionError::Overflow)?;
            denominator = scale;
        }
    }

    if let Some(exponent_text) = exponent_text {
        let (exponent_negative, exponent_digits) = split_sign(exponent_text);
        let exponent = digit_group(exponent_digits, false)?.unwrap_or(0);
        if numerator != 0 {
            let exponent = u32::try_from(exponent).map_err(|_| FractionError::Overflow)?;
            let factor = pow10(exponent)?;
            if exponent_negative {
                denominator = denominator
                    .checked_mul(factor)
                    .ok_or(FractionError::Overflow)?;
            } else {
                numerator = numerator
                    .checked_mul(factor)
                    .ok_or(FractionError::Overflow)?;
            }
        }
    }
    Ok(reduce(numerator, denominator))
}

/// Validates `\d*|\d+(_\d+)*` without computing a value.
fn digit_group_shape(text: &str) -> Result<(), FractionError> {
    if text.is_empty() {
        return Ok(());
    }
    let valid = text.chars().all(|c| c.is_ascii_digit() || c == '_')
        && !text.starts_with('_')
        && !text.ends_with('_')
        && !text.contains("__");
    if valid {
        Ok(())
    } else {
        Err(FractionError::Syntax)
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

fn reduce(numerator: u64, denominator: u64) -> (u64, u64) {
    let divisor = gcd(numerator, denominator);
    if divisor <= 1 {
        (numerator, denominator)
    } else {
        (numerator / divisor, denominator / divisor)
    }
}

/// Largest integer magnitude every value of which is exactly representable in `f64`.
const F64_EXACT_LIMIT: u64 = 1 << 53;

/// Python `float(Fraction)`: the correctly rounded quotient.
///
/// When numerator and denominator are both at most 2^53 the IEEE division is
/// correctly rounded, matching Python. Larger operands are rejected instead of
/// double-rounded.
pub fn ratio_to_f64(value: Ratio<i64>) -> Result<f64, FractionError> {
    let numerator = value.numer().unsigned_abs();
    let denominator = value.denom().unsigned_abs();
    if numerator > F64_EXACT_LIMIT || denominator > F64_EXACT_LIMIT || denominator == 0 {
        return Err(FractionError::Overflow);
    }
    // Both magnitudes are at most 2^53 and therefore exact in f64.
    #[allow(clippy::cast_precision_loss)]
    let quotient = numerator as f64 / denominator as f64;
    Ok(if *value.numer() < 0 {
        -quotient
    } else {
        quotient
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn ratio(n: i64, d: i64) -> Ratio<i64> {
        Ratio::new(n, d)
    }

    #[test]
    fn accepts_python_fraction_literals() {
        for (text, expected) in [
            ("30000/1001", ratio(30000, 1001)),
            ("30", ratio(30, 1)),
            (" 30 ", ratio(30, 1)),
            ("+30", ratio(30, 1)),
            ("-30", ratio(-30, 1)),
            ("1 / 2", ratio(1, 2)),
            ("2/4", ratio(1, 2)),
            ("29.97", ratio(2997, 100)),
            (".5", ratio(1, 2)),
            ("5.", ratio(5, 1)),
            ("1_0", ratio(10, 1)),
            ("3e-2", ratio(3, 100)),
            ("1E3", ratio(1000, 1)),
            ("1.5e+1", ratio(15, 1)),
            ("0/5", ratio(0, 1)),
            ("29.970000000000000000000000", ratio(2997, 100)),
            ("\u{1c}25/1\u{1f}", ratio(25, 1)),
        ] {
            assert_eq!(parse_fraction(text), Ok(expected), "{text:?}");
        }
    }

    #[test]
    fn rejects_what_python_rejects() {
        for text in [
            "", "N/A", "inf", "nan", ".", "/2", "1/", "1/2.5", "1/2e3", "1__0", "_1", "1_", "1/-2",
            "--1", "e3", "1e", "0x10", "1/ 2/3", "\u{0966}",
        ] {
            assert_eq!(parse_fraction(text), Err(FractionError::Syntax), "{text:?}");
        }
        assert_eq!(parse_fraction("0/0"), Err(FractionError::ZeroDenominator));
        assert_eq!(parse_fraction("30/0"), Err(FractionError::ZeroDenominator));
    }

    #[test]
    fn rejects_out_of_range_values() {
        for text in [
            "1e400",
            "1e-400",
            "99999999999999999999/1",
            "1/99999999999999999999",
        ] {
            assert_eq!(
                parse_fraction(text),
                Err(FractionError::Overflow),
                "{text:?}"
            );
        }
    }

    #[test]
    fn zero_with_huge_exponent_is_zero() {
        assert_eq!(parse_fraction("0e400"), Ok(ratio(0, 1)));
    }

    #[test]
    fn float_conversion_matches_python() {
        assert_eq!(ratio_to_f64(ratio(30000, 1001)), Ok(29.97002997002997));
        assert_eq!(ratio_to_f64(ratio(2997, 100)), Ok(29.97));
        assert_eq!(ratio_to_f64(ratio(-1, 2)), Ok(-0.5));
        assert_eq!(
            ratio_to_f64(ratio(i64::MAX, 1)),
            Err(FractionError::Overflow)
        );
    }
}

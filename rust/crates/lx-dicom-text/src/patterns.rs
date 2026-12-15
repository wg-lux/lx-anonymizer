//! Matchers for OCR overlays and LLM metadata validation.

use crate::error::TextError;
use crate::pyre::py_regex;

/// `STRUCTURED_OVERLAY_RE.search(text)`: time, date, case, compact code,
/// device id or ratio overlays.
///
/// # Errors
/// Only extension defects.
pub fn has_structured_overlay(text: &str) -> Result<bool, TextError> {
    Ok(py_regex!(STRUCTURED_OVERLAY_RE)?.is_match(text))
}

/// Whether a title, age or narrative word disqualifies a proposed name.
pub fn has_disqualifying_name_tokens(text: &str) -> Result<bool, TextError> {
    Ok(py_regex!(LLM_TITLE_TOKEN_RE)?.is_match(text)
        || py_regex!(LLM_AGE_TOKEN_RE)?.is_match(text)
        || py_regex!(LLM_NARRATIVE_TOKEN_RE)?.is_match(text))
}

/// `LONG_NUMBER_RE.findall(text)`: whole-word runs of at least five digits.
///
/// # Errors
/// Only extension defects.
pub fn long_numbers(text: &str) -> Result<Vec<String>, TextError> {
    Ok(py_regex!(LONG_NUMBER_RE)?
        .find_iter(text)?
        .iter()
        .filter_map(|m| m.group(0).map(str::to_owned))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_detection() -> Result<(), TextError> {
        for text in [
            "12:30",
            "2020-01-02",
            "A 12345/2020",
            "X123456",
            "12345678",
            "1,5/2",
        ] {
            assert!(has_structured_overlay(text)?, "{text}");
        }
        assert!(!has_structured_overlay("Müller")?);
        Ok(())
    }

    #[test]
    fn llm_token_flags() -> Result<(), TextError> {
        for text in ["Herr Müller", "45 Jahre", "Befund", "Dr. Müller"] {
            assert!(has_disqualifying_name_tokens(text)?, "{text}");
        }
        assert!(!has_disqualifying_name_tokens("Müller")?);
        Ok(())
    }

    #[test]
    fn digit_runs() -> Result<(), TextError> {
        assert_eq!(
            long_numbers("ID 12345 x123456 ٠١٢٣٤٥")?,
            vec!["12345", "٠١٢٣٤٥"]
        );
        Ok(())
    }
}

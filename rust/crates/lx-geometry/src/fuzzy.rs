//! Jaro-Winkler best-candidate selection for OCR snippet correction.

use strsim::jaro_winkler;

use crate::GeometryError;

/// `(best candidate if its ratio >= threshold, best ratio)`; the ratio is 0.0
/// for an empty candidate list.
pub type FuzzyMatch = (Option<String>, f64);

/// Return the candidate with the highest Jaro-Winkler similarity to
/// `snippet`. Ties keep the earliest candidate, so the result is
/// deterministic. `threshold` must lie in `[0, 1]`.
pub fn fuzzy_match_best(
    snippet: &str,
    candidates: Vec<String>,
    threshold: f64,
) -> Result<FuzzyMatch, GeometryError> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(GeometryError::argument(
            "threshold",
            format!("must be within [0.0, 1.0], got {threshold}"),
        ));
    }
    let mut best: Option<(String, f64)> = None;
    for candidate in candidates {
        let ratio = jaro_winkler(snippet, &candidate);
        let better = best
            .as_ref()
            .is_none_or(|(_, best_ratio)| ratio > *best_ratio);
        if better {
            best = Some((candidate, ratio));
        }
    }
    Ok(match best {
        Some((candidate, ratio)) if ratio >= threshold => (Some(candidate), ratio),
        Some((_, ratio)) => (None, ratio),
        None => (None, 0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_first_best_candidate() {
        let (best, ratio) = fuzzy_match_best("ab", vec!["ac".into(), "ad".into()], 0.0).unwrap();
        assert_eq!(best.as_deref(), Some("ac"));
        assert!(ratio > 0.0);
        let (best, ratio) = fuzzy_match_best("ab", vec!["ab".into()], 1.0).unwrap();
        assert_eq!((best.as_deref(), ratio), (Some("ab"), 1.0));
    }

    #[test]
    fn below_threshold_and_empty() {
        let (best, _) = fuzzy_match_best("Müller", vec!["Zzz".into()], 0.7).unwrap();
        assert!(best.is_none());
        assert_eq!(fuzzy_match_best("x", vec![], 0.7).unwrap(), (None, 0.0));
    }

    #[test]
    fn rejects_invalid_threshold() {
        for threshold in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(fuzzy_match_best("x", vec![], threshold).is_err());
        }
    }
}

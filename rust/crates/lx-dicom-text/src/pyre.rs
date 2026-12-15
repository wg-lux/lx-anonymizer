//! Rust regexes with Python `re` semantics.
//!
//! The generator translates each Python pattern into a Rust pattern whose atoms
//! are explicit code-point classes, so `\s`, `\d`, `\w` and IGNORECASE behave
//! exactly as in CPython. Only `\b` still depends on Rust's notion of a word
//! character; for patterns containing `\b` the haystack is mapped first: every
//! character whose Python and Rust word-ness differ is replaced by a sentinel of
//! the Python word-ness (the generator proves the sentinels match every atom of
//! those patterns exactly like the characters they replace). Match offsets are
//! translated back to the original text.

use std::borrow::Cow;

use regex::{Captures, Regex};

use crate::error::TextError;
use crate::generated::{SENTINEL_NON_WORD, SENTINEL_WORD};
use crate::pyunicode::is_py_word;

/// One generated Python pattern.
#[derive(Debug, Clone, Copy)]
pub struct PatternSpec {
    pub name: &'static str,
    pub source: &'static str,
    pub word_boundary: bool,
    pub can_match_empty: bool,
}

/// A compiled pattern with Python `re` search semantics.
#[derive(Debug)]
pub struct PyRegex {
    spec: &'static PatternSpec,
    regex: Regex,
}

/// Haystack prepared for a `\b` pattern.
struct Prepared<'h> {
    text: Cow<'h, str>,
    /// For a mapped haystack: original byte offset of every mapped char boundary.
    offsets: Option<Vec<(usize, usize)>>,
}

impl Prepared<'_> {
    fn original(&self, mapped: usize) -> usize {
        match &self.offsets {
            None => mapped,
            Some(table) => match table.binary_search_by_key(&mapped, |&(m, _)| m) {
                Ok(index) => table.get(index).map_or(mapped, |&(_, original)| original),
                // Regex offsets are always char boundaries; unreachable in practice.
                Err(_) => mapped,
            },
        }
    }
}

/// A match with offsets into the caller's original text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyMatch<'h> {
    text: &'h str,
    groups: Vec<Option<(usize, usize)>>,
}

impl<'h> PyMatch<'h> {
    /// Python `match.group(index)`; `None` for an unmatched or missing group.
    #[must_use]
    pub fn group(&self, index: usize) -> Option<&'h str> {
        let (start, end) = (*self.groups.get(index)?)?;
        self.text.get(start..end)
    }

    /// Byte offset of the match start in the original text.
    #[must_use]
    pub fn start(&self) -> usize {
        self.groups.first().copied().flatten().map_or(0, |(s, _)| s)
    }

    /// Byte offset of the match end in the original text.
    #[must_use]
    pub fn end(&self) -> usize {
        self.groups.first().copied().flatten().map_or(0, |(_, e)| e)
    }
}

impl PyRegex {
    /// Compiles a generated pattern.
    ///
    /// # Errors
    /// [`TextError::Pattern`] when the generated source does not compile (a defect).
    pub fn compile(spec: &'static PatternSpec) -> Result<Self, TextError> {
        let regex = Regex::new(spec.source).map_err(|error| TextError::Pattern {
            name: spec.name,
            message: error.to_string(),
        })?;
        Ok(Self { spec, regex })
    }

    fn prepare<'h>(&self, text: &'h str) -> Prepared<'h> {
        let diverges = |c: char| is_py_word(c) != regex_syntax::is_word_character(c);
        if !self.spec.word_boundary || !text.chars().any(diverges) {
            return Prepared {
                text: Cow::Borrowed(text),
                offsets: None,
            };
        }
        let mut mapped = String::with_capacity(text.len());
        let mut offsets = Vec::with_capacity(text.len() + 1);
        for (byte, c) in text.char_indices() {
            offsets.push((mapped.len(), byte));
            if diverges(c) {
                mapped.push(if is_py_word(c) {
                    SENTINEL_WORD
                } else {
                    SENTINEL_NON_WORD
                });
            } else {
                mapped.push(c);
            }
        }
        offsets.push((mapped.len(), text.len()));
        Prepared {
            text: Cow::Owned(mapped),
            offsets: Some(offsets),
        }
    }

    fn to_match<'h>(text: &'h str, prepared: &Prepared<'_>, caps: &Captures<'_>) -> PyMatch<'h> {
        let groups = caps
            .iter()
            .map(|group| group.map(|m| (prepared.original(m.start()), prepared.original(m.end()))))
            .collect();
        PyMatch { text, groups }
    }

    /// Python `pattern.search(text)` (also `findall(text)[0]` and `finditer` first item).
    #[must_use]
    pub fn search<'h>(&self, text: &'h str) -> Option<PyMatch<'h>> {
        let prepared = self.prepare(text);
        let caps = self.regex.captures(&prepared.text)?;
        Some(Self::to_match(text, &prepared, &caps))
    }

    /// Python `pattern.match(text)`: a match that starts at position 0.
    #[must_use]
    pub fn match_start<'h>(&self, text: &'h str) -> Option<PyMatch<'h>> {
        self.search(text).filter(|m| m.start() == 0)
    }

    /// Python `bool(pattern.search(text))`.
    #[must_use]
    pub fn is_match(&self, text: &str) -> bool {
        let prepared = self.prepare(text);
        self.regex.is_match(&prepared.text)
    }

    /// All non-overlapping matches (Python `finditer`).
    ///
    /// # Errors
    /// [`TextError::EmptyMatchIteration`] for patterns that can match the empty
    /// string, whose iteration rules differ between the engines.
    pub fn find_iter<'h>(&self, text: &'h str) -> Result<Vec<PyMatch<'h>>, TextError> {
        if self.spec.can_match_empty {
            return Err(TextError::EmptyMatchIteration {
                name: self.spec.name,
            });
        }
        let prepared = self.prepare(text);
        Ok(self
            .regex
            .captures_iter(&prepared.text)
            .map(|caps| Self::to_match(text, &prepared, &caps))
            .collect())
    }

    /// Python `pattern.sub(replacement, text)` with a literal replacement.
    ///
    /// # Errors
    /// See [`PyRegex::find_iter`].
    pub fn sub_literal(&self, text: &str, replacement: &str) -> Result<String, TextError> {
        self.sub_with(text, |_| replacement.to_owned())
    }

    /// Python `pattern.sub(function, text)`.
    ///
    /// # Errors
    /// See [`PyRegex::find_iter`].
    pub fn sub_with(
        &self,
        text: &str,
        mut replace: impl FnMut(&PyMatch<'_>) -> String,
    ) -> Result<String, TextError> {
        let matches = self.find_iter(text)?;
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for m in &matches {
            out.push_str(text.get(last..m.start()).unwrap_or_default());
            out.push_str(&replace(m));
            last = m.end();
        }
        out.push_str(text.get(last..).unwrap_or_default());
        Ok(out)
    }
}

/// Lazily compiled generated pattern: `py_regex!(NAME)` -> `Result<&'static PyRegex, TextError>`.
macro_rules! py_regex {
    ($name:ident) => {{
        static CELL: ::std::sync::OnceLock<
            ::std::result::Result<$crate::pyre::PyRegex, $crate::error::TextError>,
        > = ::std::sync::OnceLock::new();
        CELL.get_or_init(|| $crate::pyre::PyRegex::compile(&$crate::generated::$name))
            .as_ref()
            .map_err(::std::clone::Clone::clone)
    }};
}
pub(crate) use py_regex;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinels_have_the_required_word_ness() {
        assert!(regex_syntax::is_word_character(SENTINEL_WORD));
        assert!(is_py_word(SENTINEL_WORD));
        assert!(!regex_syntax::is_word_character(SENTINEL_NON_WORD));
        assert!(!is_py_word(SENTINEL_NON_WORD));
    }

    #[test]
    fn every_generated_pattern_compiles() -> Result<(), TextError> {
        for spec in crate::generated::ALL_PATTERNS {
            PyRegex::compile(spec)?;
        }
        Ok(())
    }

    #[test]
    fn word_boundary_uses_python_word_characters() -> Result<(), TextError> {
        let re = py_regex!(FRAME_PATIENT_4)?;
        // Python: U+0308 is not a word char, so "ller" starts at a boundary.
        let decomposed = "Mu\u{308}ller";
        assert_eq!(re.search(decomposed).and_then(|m| m.group(1)), Some("ller"));
        // Python: "²" is a word char, so "Abc²" has no boundary after "Abc".
        assert_eq!(re.search("Abc² x").and_then(|m| m.group(1)), None);
        Ok(())
    }

    #[test]
    fn empty_matching_patterns_refuse_iteration() -> Result<(), TextError> {
        let re = PyRegex::compile(&PatternSpec {
            name: "empty match fixture",
            source: "a*",
            word_boundary: false,
            can_match_empty: true,
        })?;
        assert!(re.find_iter("Müller").is_err());
        Ok(())
    }
}

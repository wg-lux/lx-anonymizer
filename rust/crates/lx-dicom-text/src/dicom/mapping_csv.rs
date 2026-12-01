//! Untrusted `id_old,id_new` mapping CSVs (`_read_mapping_csv`, `_write_mapping_csv`).
//!
//! The reader reproduces CPython's `csv.reader` state machine for the default
//! `excel` dialect (non-strict) on a file opened with `newline=""`, plus
//! `csv.DictReader` row handling.

use std::collections::BTreeMap;

use crate::dicom::pseudonym::validate_one_to_one;
use crate::error::DicomError;
use crate::pyunicode::py_strip;

/// CPython `csv.field_size_limit()` default.
const FIELD_SIZE_LIMIT: usize = 131_072;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    StartRecord,
    StartField,
    InField,
    InQuotedField,
    QuoteInQuotedField,
    EatCrnl,
}

/// Splits like a text file opened with `newline=""`: lines end after `\n`,
/// `\r\n` or a lone `\r`, and keep their terminators.
fn universal_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while let Some(&byte) = bytes.get(i) {
        let end = match byte {
            b'\n' => Some(i + 1),
            b'\r' if bytes.get(i + 1) == Some(&b'\n') => Some(i + 2),
            b'\r' => Some(i + 1),
            _ => None,
        };
        if let Some(end) = end {
            lines.push(text.get(start..end).unwrap_or_default());
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start < text.len() {
        lines.push(text.get(start..).unwrap_or_default());
    }
    lines
}

/// Parses all records like `list(csv.reader(stream))`.
fn read_records(text: &str) -> Result<Vec<Vec<String>>, DicomError> {
    if text.contains('\0') {
        return Err(DicomError::MappingCsv("contains a NUL character".into()));
    }
    let mut records = Vec::new();
    let mut fields: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut state = State::StartRecord;
    let mut lines = universal_lines(text).into_iter();
    loop {
        let Some(line) = lines.next() else {
            // EOF: a pending field or open quote still yields a record (non-strict).
            if !field.is_empty() || state == State::InQuotedField {
                fields.push(std::mem::take(&mut field));
            }
            if !fields.is_empty() {
                records.push(std::mem::take(&mut fields));
            }
            break;
        };
        // '\0' is CPython's end-of-line marker after the line's characters.
        for c in line.chars().map(Some).chain(std::iter::once(None)) {
            let eol = c.is_none();
            let is_crnl = matches!(c, Some('\n' | '\r'));
            match state {
                State::StartRecord if eol => {}
                State::StartRecord if is_crnl => {
                    state = State::EatCrnl;
                    continue;
                }
                State::StartRecord => state = State::StartField,
                _ => {}
            }
            match state {
                State::StartField => {
                    if eol || is_crnl {
                        fields.push(String::new());
                        state = if eol {
                            State::StartRecord
                        } else {
                            State::EatCrnl
                        };
                    } else if c == Some('"') {
                        state = State::InQuotedField;
                    } else if c == Some(',') {
                        fields.push(String::new());
                    } else if let Some(ch) = c {
                        field.push(ch);
                        state = State::InField;
                    }
                }
                State::InField => {
                    if eol || is_crnl {
                        fields.push(std::mem::take(&mut field));
                        state = if eol {
                            State::StartRecord
                        } else {
                            State::EatCrnl
                        };
                    } else if c == Some(',') {
                        fields.push(std::mem::take(&mut field));
                        state = State::StartField;
                    } else if let Some(ch) = c {
                        field.push(ch);
                    }
                }
                State::InQuotedField => {
                    if c == Some('"') {
                        state = State::QuoteInQuotedField;
                    } else if let Some(ch) = c {
                        field.push(ch);
                    }
                }
                State::QuoteInQuotedField => {
                    if c == Some('"') {
                        field.push('"');
                        state = State::InQuotedField;
                    } else if c == Some(',') {
                        fields.push(std::mem::take(&mut field));
                        state = State::StartField;
                    } else if eol || is_crnl {
                        fields.push(std::mem::take(&mut field));
                        state = if eol {
                            State::StartRecord
                        } else {
                            State::EatCrnl
                        };
                    } else if let Some(ch) = c {
                        field.push(ch);
                        state = State::InField;
                    }
                }
                State::EatCrnl => {
                    if eol {
                        state = State::StartRecord;
                    } else if !is_crnl {
                        return Err(DicomError::MappingCsv(
                            "has a new-line character inside an unquoted field".into(),
                        ));
                    }
                }
                State::StartRecord => {}
            }
            if field.chars().count() > FIELD_SIZE_LIMIT {
                return Err(DicomError::MappingCsv(format!(
                    "field larger than field limit ({FIELD_SIZE_LIMIT})"
                )));
            }
            if state == State::StartRecord && eol {
                records.push(std::mem::take(&mut fields));
            }
        }
    }
    Ok(records)
}

/// `_read_mapping_csv` on already decoded UTF-8 text.
///
/// # Errors
/// Wrong header, malformed CSV, rows without an `id_new` column (Python
/// crashed with `AttributeError` there), empty values, conflicting rows and
/// mappings that are not one-to-one.
pub fn parse_mapping_csv(text: &str) -> Result<BTreeMap<String, String>, DicomError> {
    let mut records = read_records(text)?.into_iter();
    let header = records.next().unwrap_or_default();
    if header != ["id_old", "id_new"] {
        return Err(DicomError::MappingCsv(
            "must have id_old,id_new columns".into(),
        ));
    }
    let mut mappings = BTreeMap::new();
    for record in records.filter(|record| !record.is_empty()) {
        let mut cells = record.iter();
        let (Some(old), Some(new)) = (cells.next(), cells.next()) else {
            return Err(DicomError::MappingCsv(
                "row is missing the id_new column".into(),
            ));
        };
        let (old, new) = (py_strip(old), py_strip(new));
        if old.is_empty() || new.is_empty() {
            return Err(DicomError::MappingCsv("contains an empty value".into()));
        }
        if let Some(previous) = mappings.get(old)
            && previous != new
        {
            return Err(DicomError::MappingCsv(format!(
                "contains conflicting rows for {old:?}"
            )));
        }
        mappings.insert(old.to_owned(), new.to_owned());
    }
    validate_one_to_one(&mappings, "CSV")?;
    Ok(mappings)
}

/// `_csv_cell`: quote when the value contains `,`, `"`, `\n` or `\r`.
#[must_use]
pub fn csv_cell(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

/// `_write_mapping_csv` payload: header plus rows sorted by original.
#[must_use]
pub fn render_mapping_csv(mappings: &BTreeMap<String, String>) -> String {
    let mut out = String::from("id_old,id_new\n");
    for (old, new) in mappings {
        out.push_str(&csv_cell(old));
        out.push(',');
        out.push_str(&csv_cell(new));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Vec<(String, String)>, DicomError> {
        Ok(parse_mapping_csv(text)?.into_iter().collect())
    }

    #[test]
    fn parses_quoted_and_crlf_rows() -> Result<(), DicomError> {
        assert_eq!(
            parse("id_old,id_new\r\n\"a,1\",x\r\n\nb , \"y\"\"z\"\r")?,
            vec![
                ("a,1".to_owned(), "x".to_owned()),
                ("b".to_owned(), "\"y\"\"z\"".to_owned())
            ]
        );
        assert_eq!(parse("id_old,id_new\n\"multi\nline\",x")?.len(), 1);
        assert_eq!(
            parse("id_old,id_new\nq,\"open")?,
            vec![("q".into(), "open".into())]
        );
        assert_eq!(
            parse("id_old,id_new\na,b,extra\n")?,
            vec![("a".into(), "b".into())]
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_csv() {
        for text in [
            "",
            "\nid_old,id_new\n",
            "\u{feff}id_old,id_new\n",
            "old,new\na,b\n",
            "id_old,id_new\na\n",
            "id_old,id_new\n,b\n",
            "id_old,id_new\na,b\na,c\n",
            "id_old,id_new\na,x\nb,x\n",
            "id_old,id_new\na\0,b\n",
        ] {
            assert!(parse(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn renders_sorted_quoted_rows() {
        let mut mappings = BTreeMap::new();
        mappings.insert("b".to_owned(), "2".to_owned());
        mappings.insert("a,\"x\"".to_owned(), "1".to_owned());
        assert_eq!(
            render_mapping_csv(&mappings),
            "id_old,id_new\n\"a,\"\"x\"\"\",1\nb,2\n"
        );
    }

    #[test]
    fn round_trip() -> Result<(), DicomError> {
        let mut mappings = BTreeMap::new();
        mappings.insert("Ä\r1".to_owned(), "PAT_1".to_owned());
        mappings.insert("x".to_owned(), "PAT_2".to_owned());
        assert_eq!(parse_mapping_csv(&render_mapping_csv(&mappings))?, mappings);
        Ok(())
    }
}

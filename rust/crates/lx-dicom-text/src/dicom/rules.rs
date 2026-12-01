//! Tag rules of `_sanitize_dataset`, UID mapping and DA/DT date shifting.
//!
//! pydicom keeps file I/O. Python hands over the elements of a dataset in
//! iteration order and applies the rule Rust returns for each element.

use chrono::{Datelike, Days, NaiveDate};

use crate::error::DicomError;
use crate::pyunicode::{py_len, py_slice, py_strip};

/// Keywords whose value is always cleared.
pub const DIRECT_TEXT_KEYWORDS: [&str; 19] = [
    "AccessionNumber",
    "AdditionalPatientHistory",
    "AdmittingDiagnosesDescription",
    "InstitutionAddress",
    "InstitutionName",
    "InstitutionalDepartmentName",
    "MedicalAlerts",
    "MilitaryRank",
    "Occupation",
    "OtherPatientIDs",
    "OtherPatientNames",
    "PatientAddress",
    "PatientComments",
    "PatientMotherBirthName",
    "PatientTelephoneNumbers",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "RequestingService",
    "StudyID",
];

/// UI keywords that are never remapped.
pub const UID_KEYWORD_EXCLUSIONS: [&str; 8] = [
    "CodingSchemeUID",
    "ContextGroupExtensionCreatorUID",
    "ImplementationClassUID",
    "MediaStorageSOPClassUID",
    "ReferencedSOPClassUID",
    "RelatedGeneralSOPClassUID",
    "SOPClassUID",
    "TransferSyntaxUID",
];

/// Free-text VRs cleared when they contain the original PatientID.
pub const FREE_TEXT_VRS: [&str; 8] = ["AE", "LO", "LT", "SH", "ST", "UC", "UR", "UT"];
/// `_should_map_uid`.
#[must_use]
pub fn should_map_uid(keyword: &str) -> bool {
    !keyword.is_empty()
        && !UID_KEYWORD_EXCLUSIONS.contains(&keyword)
        && !keyword.ends_with("ClassUID")
}

fn shift_date(date: NaiveDate, days: i64) -> Result<NaiveDate, DicomError> {
    let shifted = if days >= 0 {
        date.checked_add_days(Days::new(days.unsigned_abs()))
    } else {
        date.checked_sub_days(Days::new(days.unsigned_abs()))
    };
    shifted
        .filter(|d| (1..=9999).contains(&d.year()))
        .ok_or(DicomError::DateOutOfRange)
}

/// `_shift_date_text`: `YYYYMMDD` shifted by `days`; unparseable dates become `""`.
///
/// # Errors
/// [`DicomError::DateOutOfRange`] when the result leaves years 1..=9999.
pub fn shift_date_text(value: &str, days: i64) -> Result<String, DicomError> {
    let raw = py_strip(value);
    if raw.is_empty() {
        return Ok(String::new());
    }
    // date.fromisoformat(f"{raw[0:4]}-{raw[4:6]}-{raw[6:8]}") accepts only ASCII digits.
    let head = py_slice(raw, 0, 8);
    if py_len(head) != 8 || !head.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(String::new());
    }
    let parse = |from: usize, to: usize| head.get(from..to).and_then(|s| s.parse::<u32>().ok());
    let (Some(year), Some(month), Some(day)) = (parse(0, 4), parse(4, 6), parse(6, 8)) else {
        return Ok(String::new());
    };
    let Some(date) = (year >= 1)
        .then(|| NaiveDate::from_ymd_opt(i32::try_from(year).ok()?, month, day))
        .flatten()
    else {
        return Ok(String::new());
    };
    let shifted = shift_date(date, days)?;
    // strftime("%Y%m%d"): the year is not zero padded on Linux.
    Ok(format!(
        "{}{:02}{:02}",
        shifted.year(),
        shifted.month(),
        shifted.day()
    ))
}

/// `_shift_datetime_text`.
///
/// # Errors
/// See [`shift_date_text`].
pub fn shift_datetime_text(value: &str, days: i64) -> Result<String, DicomError> {
    let raw = py_strip(value);
    if py_len(raw) < 8 {
        return Ok(String::new());
    }
    let shifted = shift_date_text(py_slice(raw, 0, 8), days)?;
    if shifted.is_empty() {
        return Ok(String::new());
    }
    Ok(format!("{shifted}{}", py_slice(raw, 8, usize::MAX)))
}

/// What `_sanitize_dataset` does with one element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementRule {
    /// Private tag: delete the element.
    Delete,
    /// `SQ`: recurse into every item.
    Sequence,
    /// `PatientID`: replace by the registry pseudonym.
    PatientId,
    /// `PatientName` (`PN`): replace by `ANON^PATIENT`.
    PatientName,
    /// Any other `PN`: clear.
    ClearPersonName,
    /// Remappable `UI`: replace every UID by its pseudonym.
    Uid,
    /// `DA`: shift by the patient's date offset.
    Date,
    /// `DT`: shift the date part.
    DateTime,
    /// Direct identifier keyword: clear.
    Clear,
    /// Free-text VR: clear when it contains the original PatientID.
    FreeText,
    /// Keep unchanged.
    Keep,
}

impl ElementRule {
    /// Stable name used by the Python facade.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Delete => "delete",
            Self::Sequence => "sequence",
            Self::PatientId => "patient_id",
            Self::PatientName => "patient_name",
            Self::ClearPersonName => "clear_person_name",
            Self::Uid => "uid",
            Self::Date => "date",
            Self::DateTime => "datetime",
            Self::Clear => "clear",
            Self::FreeText => "free_text",
            Self::Keep => "keep",
        }
    }
}

/// Rule for one element, in the precedence order of `_sanitize_dataset`.
/// `tag` is `(group << 16) | element`; odd groups are private.
#[must_use]
pub fn element_rule(tag: u32, keyword: &str, vr: &str) -> ElementRule {
    if (tag >> 16) & 1 == 1 {
        ElementRule::Delete
    } else if vr == "SQ" {
        ElementRule::Sequence
    } else if keyword == "PatientID" {
        ElementRule::PatientId
    } else if vr == "PN" {
        if keyword == "PatientName" {
            ElementRule::PatientName
        } else {
            ElementRule::ClearPersonName
        }
    } else if vr == "UI" && should_map_uid(keyword) {
        ElementRule::Uid
    } else if vr == "DA" {
        ElementRule::Date
    } else if vr == "DT" {
        ElementRule::DateTime
    } else if DIRECT_TEXT_KEYWORDS.contains(&keyword) {
        ElementRule::Clear
    } else if FREE_TEXT_VRS.contains(&vr) {
        ElementRule::FreeText
    } else {
        ElementRule::Keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uid_keyword_rules() {
        assert!(should_map_uid("StudyInstanceUID"));
        assert!(!should_map_uid("SOPClassUID"));
        assert!(!should_map_uid("SomethingClassUID"));
        assert!(!should_map_uid("TransferSyntaxUID"));
        assert!(!should_map_uid(""));
    }

    #[test]
    fn element_rules_follow_python_precedence() {
        let cases = [
            (0x0009_0010, "", "LO", ElementRule::Delete),
            (0x0009_1001, "PatientID", "SQ", ElementRule::Delete),
            (
                0x0040_0275,
                "RequestAttributesSequence",
                "SQ",
                ElementRule::Sequence,
            ),
            (0x0010_0020, "PatientID", "LO", ElementRule::PatientId),
            (0x0010_0010, "PatientName", "PN", ElementRule::PatientName),
            (
                0x0008_0090,
                "ReferringPhysicianName",
                "PN",
                ElementRule::ClearPersonName,
            ),
            (0x0020_000D, "StudyInstanceUID", "UI", ElementRule::Uid),
            (0x0008_0016, "SOPClassUID", "UI", ElementRule::Keep),
            (0x0010_0030, "PatientBirthDate", "DA", ElementRule::Date),
            (
                0x0008_002A,
                "AcquisitionDateTime",
                "DT",
                ElementRule::DateTime,
            ),
            (0x0008_0080, "InstitutionName", "LO", ElementRule::Clear),
            (0x0020_0010, "StudyID", "SH", ElementRule::Clear),
            (0x0008_1030, "StudyDescription", "LO", ElementRule::FreeText),
            (0x0028_0010, "Rows", "US", ElementRule::Keep),
            (0x7FE0_0010, "PixelData", "OW", ElementRule::Keep),
        ];
        for (tag, keyword, vr, expected) in cases {
            assert_eq!(element_rule(tag, keyword, vr), expected, "{keyword}");
        }
        assert_eq!(ElementRule::DateTime.as_str(), "datetime");
    }

    #[test]
    fn date_shift_rules() -> Result<(), DicomError> {
        assert_eq!(shift_date_text("20200131", 1)?, "20200201");
        assert_eq!(shift_date_text(" 20200301 ", -1)?, "20200229");
        assert_eq!(shift_date_text("20200101trailing", 0)?, "20200101");
        assert_eq!(shift_date_text("2020013", 1)?, "");
        assert_eq!(shift_date_text("20201301", 1)?, "");
        assert_eq!(shift_date_text("00000101", 1)?, "");
        assert_eq!(shift_date_text("٢٠٢٠٠١٠١", 1)?, "");
        assert_eq!(shift_date_text("", 1)?, "");
        assert_eq!(shift_date_text("09990101", 0)?, "9990101");
        assert!(shift_date_text("99991231", 1).is_err());
        assert_eq!(
            shift_datetime_text("20200131235959.123+0100", 1)?,
            "20200201235959.123+0100"
        );
        assert_eq!(shift_datetime_text("2020", 1)?, "");
        assert_eq!(shift_datetime_text("  ", 1)?, "");
        assert_eq!(shift_datetime_text("xxxxxxxxyy", 1)?, "");
        Ok(())
    }
}

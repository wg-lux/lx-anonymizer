//! DICOM de-identification core (`dicom_anonymization.py` port list).
//! pydicom keeps file I/O; this module works on extracted elements and buffers.

pub mod mapping_csv;
pub mod pixels;
pub mod pseudonym;
pub mod rules;

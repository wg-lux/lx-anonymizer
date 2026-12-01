//! Pure-Rust geometry domain for lx-anonymizer: OCR text quality, pixel-corner
//! box operations, ROI expansion, colour sampling and fuzzy matching.
//!
//! No PyO3 here; bindings live in `rust/lx-anonymizer-native/src/bind_geometry.rs`.
//! Every fallible function returns [`GeometryError`]; invalid input never
//! panics and never yields a silent default.

#![forbid(unsafe_code)]

mod boxes;
mod error;
mod fuzzy;
mod image;
mod pytext;
mod text_quality;

pub use boxes::{
    OcrEntry, PixelBox, close_to_box, combine_boxes, expand_roi, filter_empty_boxes,
    find_or_create_close_box, make_box_from_device_list,
};
pub use error::GeometryError;
pub use fuzzy::{FuzzyMatch, fuzzy_match_best};
pub use image::{ColorImageView, Rgb, extend_boxes_if_needed};
pub use text_quality::{
    CandidateRank, candidate_rank, gibberish_score, is_gibberish, looks_structured_overlay_text,
    normalize_ocr_text,
};

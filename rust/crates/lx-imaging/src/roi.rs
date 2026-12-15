//! `utils/roi_normalization.py`: untrusted ROI mappings to one typed ROI.
//!
//! The binding narrows each Python value to a [`RoiScalar`] at the boundary; the
//! alias resolution, int-like coercion and non-negativity rules live here.

use crate::pyfloat::{parse_python_int, python_strip};

/// A validated, non-negative ROI. `width`/`height` may be zero, as in Python;
/// kernels that need a non-empty ROI check that themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NormalizedRoi {
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
}

/// One ROI value as narrowed by the binding.
#[derive(Debug, Clone, PartialEq)]
pub enum RoiScalar {
    /// Python `None` (treated as absent by alias resolution).
    Null,
    Bool(bool),
    /// A Python `int` that fits `i64`.
    Int(i64),
    /// A Python `int` outside `i64`; rejected (see the binding plan).
    HugeInt,
    Float(f64),
    Str(String),
    /// Anything else (lists, dicts, objects); always invalid.
    Other,
}

/// The four ROI fields in alias priority order.
pub const X_KEYS: [&str; 4] = ["x", "endoscope_image_x", "endoscope_type_x", "first_name_x"];
pub const Y_KEYS: [&str; 4] = ["y", "endoscope_image_y", "endoscope_type_y", "first_name_y"];
pub const WIDTH_KEYS: [&str; 4] = [
    "width",
    "endoscope_image_width",
    "endoscope_type_width",
    "first_name_width",
];
pub const HEIGHT_KEYS: [&str; 4] = [
    "height",
    "endoscope_image_height",
    "endoscope_type_height",
    "first_name_height",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoiField {
    X,
    Y,
    Width,
    Height,
}

impl RoiField {
    pub const fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Width => "width",
            Self::Height => "height",
        }
    }
}

/// Why a mapping did not normalize. The facade logs it and returns `None`,
/// exactly like the current Python function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoiRejection {
    /// `None` or an empty mapping (`if not roi`).
    Empty,
    /// At least one of the four fields has no non-null alias.
    MissingKeys(Vec<RoiField>),
    /// A present value is not int-like or is negative.
    Invalid { field: RoiField, reason: String },
}

/// Resolve `keys` in order and return the first present, non-null value.
fn first_present<'a>(entries: &'a [(String, RoiScalar)], keys: &[&str]) -> Option<&'a RoiScalar> {
    keys.iter().find_map(|key| {
        // Python dict keys are unique; the last write would win, so search from
        // the end in case the binding passes duplicates.
        entries
            .iter()
            .rev()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
            .filter(|value| !matches!(value, RoiScalar::Null))
    })
}

fn coerce(field: RoiField, value: &RoiScalar) -> Result<i64, RoiRejection> {
    let invalid = |reason: &str| RoiRejection::Invalid {
        field,
        reason: reason.to_owned(),
    };
    let integer = match value {
        RoiScalar::Bool(_) => return Err(invalid("bool is not a valid ROI integer")),
        RoiScalar::Int(v) => *v,
        RoiScalar::HugeInt => return Err(invalid("integer does not fit 64 bits")),
        RoiScalar::Float(v) => {
            if !(v.is_finite() && v.fract() == 0.0) {
                return Err(invalid("value is not an integer"));
            }
            // Integral and finite; beyond i64 is rejected like HugeInt.
            crate::pyfloat::trunc_to_i64(*v).map_err(|_| invalid("integer does not fit 64 bits"))?
        }
        RoiScalar::Str(text) => {
            let stripped = python_strip(text);
            if stripped.is_empty() {
                return Err(invalid("value is not an integer"));
            }
            match parse_python_int(stripped) {
                Ok(Some(v)) => v,
                Ok(None) => return Err(invalid("string is not an integer")),
                Err(_) => return Err(invalid("integer does not fit 64 bits")),
            }
        }
        RoiScalar::Null | RoiScalar::Other => return Err(invalid("value is not an integer")),
    };
    if integer < 0 {
        return Err(invalid("ROI values must be non-negative"));
    }
    Ok(integer)
}

/// `normalize_roi_keys`: `entries` are the mapping's items in iteration order.
/// `None` input is represented by an empty slice (Python treats both as falsy).
pub fn normalize_roi(entries: &[(String, RoiScalar)]) -> Result<NormalizedRoi, RoiRejection> {
    if entries.is_empty() {
        return Err(RoiRejection::Empty);
    }
    let fields = [
        (RoiField::X, first_present(entries, &X_KEYS)),
        (RoiField::Y, first_present(entries, &Y_KEYS)),
        (RoiField::Width, first_present(entries, &WIDTH_KEYS)),
        (RoiField::Height, first_present(entries, &HEIGHT_KEYS)),
    ];
    let missing: Vec<RoiField> = fields
        .iter()
        .filter(|(_, value)| value.is_none())
        .map(|(field, _)| *field)
        .collect();
    if !missing.is_empty() {
        return Err(RoiRejection::MissingKeys(missing));
    }
    let mut values = [0_i64; 4];
    for (slot, (field, value)) in values.iter_mut().zip(fields.iter()) {
        if let Some(value) = value {
            *slot = coerce(*field, value)?;
        }
    }
    let [x, y, width, height] = values;
    Ok(NormalizedRoi {
        x,
        y,
        width,
        height,
    })
}

/// Clip `roi` to a `height x width` frame the way numpy slicing
/// `frame[y:y+h, x:x+w]` does for non-negative bounds. Returns
/// `(row_start, row_end, col_start, col_end)`; the range may be empty.
pub fn clip_to_frame(
    roi: &NormalizedRoi,
    height: usize,
    width: usize,
) -> (usize, usize, usize, usize) {
    let clip = |start: i64, extent: i64, limit: usize| -> (usize, usize) {
        let limit_i = i64::try_from(limit).unwrap_or(i64::MAX);
        let begin = start.clamp(0, limit_i);
        let end = start.saturating_add(extent).clamp(begin, limit_i);
        // Both clamped into [0, limit], so they fit usize.
        (
            usize::try_from(begin).unwrap_or(limit),
            usize::try_from(end).unwrap_or(limit),
        )
    };
    let (row_start, row_end) = clip(roi.y, roi.height, height);
    let (col_start, col_end) = clip(roi.x, roi.width, width);
    (row_start, row_end, col_start, col_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(items: &[(&str, RoiScalar)]) -> Vec<(String, RoiScalar)> {
        items
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect()
    }

    #[test]
    fn resolves_aliases_and_int_like_values() {
        let roi = entries(&[
            ("endoscope_image_x", RoiScalar::Str("10".into())),
            ("endoscope_image_y", RoiScalar::Float(20.0)),
            ("endoscope_image_width", RoiScalar::Int(300)),
            ("endoscope_image_height", RoiScalar::Str(" 400 ".into())),
        ]);
        assert_eq!(
            normalize_roi(&roi),
            Ok(NormalizedRoi {
                x: 10,
                y: 20,
                width: 300,
                height: 400
            })
        );
    }

    #[test]
    fn null_values_fall_through_to_the_next_alias() {
        let roi = entries(&[
            ("x", RoiScalar::Null),
            ("first_name_x", RoiScalar::Int(3)),
            ("y", RoiScalar::Int(0)),
            ("width", RoiScalar::Int(1)),
            ("height", RoiScalar::Int(2)),
        ]);
        assert_eq!(normalize_roi(&roi).map(|r| r.x), Ok(3));
    }

    #[test]
    fn rejects_invalid_values() {
        let base = |value: RoiScalar| {
            entries(&[
                ("x", value),
                ("y", RoiScalar::Int(0)),
                ("width", RoiScalar::Int(1)),
                ("height", RoiScalar::Int(1)),
            ])
        };
        for bad in [
            RoiScalar::Bool(true),
            RoiScalar::Int(-1),
            RoiScalar::Float(1.5),
            RoiScalar::Float(f64::NAN),
            RoiScalar::Str("".into()),
            RoiScalar::Str("1.0".into()),
            RoiScalar::Other,
            RoiScalar::HugeInt,
        ] {
            assert!(
                matches!(
                    normalize_roi(&base(bad.clone())),
                    Err(RoiRejection::Invalid {
                        field: RoiField::X,
                        ..
                    })
                ),
                "{bad:?}"
            );
        }
        assert_eq!(normalize_roi(&[]), Err(RoiRejection::Empty));
        assert_eq!(
            normalize_roi(&entries(&[("x", RoiScalar::Int(1))])),
            Err(RoiRejection::MissingKeys(vec![
                RoiField::Y,
                RoiField::Width,
                RoiField::Height
            ]))
        );
    }

    #[test]
    fn clips_like_numpy_slicing() {
        let roi = NormalizedRoi {
            x: 100,
            y: 100,
            width: 500,
            height: 500,
        };
        assert_eq!(clip_to_frame(&roi, 140, 140), (100, 140, 100, 140));
        let outside = NormalizedRoi {
            x: 500,
            y: 0,
            width: 4,
            height: 4,
        };
        assert_eq!(clip_to_frame(&outside, 140, 140), (0, 4, 140, 140));
    }
}

//! Pixel helpers of `dicom_anonymization.py` on plain buffers.
//!
//! The arithmetic reproduces NumPy 2 (NEP 50) dtype promotion bit for bit:
//! the percentile bounds are `float64`, so grayscale scaling runs in `float64`;
//! Python-float bounds are weak scalars, so the min/max paths run in `float32`.

use crate::error::DicomError;

/// Truncating `astype(np.uint8)` after `np.clip(x, 0, 255)`; NaN becomes 0.
fn to_u8_f64(value: f64) -> u8 {
    if value.is_nan() {
        return 0;
    }
    // Clipped to [0, 255] first, so the truncating cast is exact.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clipped to 0..=255"
    )]
    let byte = value.clamp(0.0, 255.0) as u8;
    byte
}

fn to_u8_f32(value: f32) -> u8 {
    to_u8_f64(f64::from(value.clamp(0.0, 255.0)))
}

fn finite_values(values: &[f32]) -> Result<Vec<f32>, DicomError> {
    let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return Err(DicomError::NoFinitePixels);
    }
    Ok(finite)
}

/// `np.percentile(sorted, q)` with the default `linear` method, in `float64`.
fn percentile(values: &mut [f32], q: f64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel counts are far below 2^52"
    )]
    let last = (values.len().saturating_sub(1)) as f64;
    let virtual_index = last * (q / 100.0);
    let previous = virtual_index.floor();
    let gamma = virtual_index - previous;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0 <= index <= len - 1"
    )]
    let previous_index = previous as usize;
    let next_index = (previous_index + 1).min(values.len().saturating_sub(1));
    let (_, a, above) = values.select_nth_unstable_by(previous_index, f32::total_cmp);
    let a = *a;
    let b = if next_index == previous_index {
        a
    } else {
        above.iter().copied().min_by(f32::total_cmp).unwrap_or(a)
    };
    // numpy._lerp: diff in the input dtype, interpolation promoted to float64.
    let diff = f64::from(b - a);
    if gamma >= 0.5 {
        f64::from(b) - diff * (1.0 - gamma)
    } else {
        f64::from(a) + diff * gamma
    }
}

/// `_normalize_grayscale` on `pixels.astype(np.float32)` (any shape, flattened).
///
/// # Errors
/// [`DicomError::NoFinitePixels`] when no value is finite.
pub fn normalize_grayscale(values: &[f32]) -> Result<Vec<u8>, DicomError> {
    let mut finite = finite_values(values)?;
    let lower = percentile(&mut finite, 0.5);
    let upper = percentile(&mut finite, 99.5);
    if upper > lower {
        let scale = 255.0 / (upper - lower);
        return Ok(values
            .iter()
            .map(|&v| to_u8_f64((f64::from(v) - lower) * scale))
            .collect());
    }
    scale_to_finite_bounds(values)
}

/// Min/max scaling with Python-float bounds (weak scalars, so `float32` math).
fn scale_f32(values: &[f32], lower: f64, upper: f64) -> Vec<u8> {
    if upper <= lower {
        return vec![0; values.len()];
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "NumPy casts the weak Python float to float32"
    )]
    let (lower32, scale32) = (lower as f32, (255.0 / (upper - lower)) as f32);
    values
        .iter()
        .map(|&v| to_u8_f32((v - lower32) * scale32))
        .collect()
}

/// `_normalize_color` for non-`uint8` input: `pixels[..., :3].astype(np.float32)`.
///
/// # Errors
/// [`DicomError::NoFinitePixels`] when no value is finite.
pub fn normalize_color(values: &[f32]) -> Result<Vec<u8>, DicomError> {
    scale_to_finite_bounds(values)
}

fn scale_to_finite_bounds(values: &[f32]) -> Result<Vec<u8>, DicomError> {
    let (min, max) = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    if min > max {
        return Err(DicomError::NoFinitePixels);
    }
    Ok(scale_f32(values, f64::from(min), f64::from(max)))
}

/// `_black_pixel_value`.
///
/// # Errors
/// [`DicomError::InvalidPixels`] for `bits_stored` outside 1..=32 (Python
/// treated 0 as 8 before calling; that stays in the facade).
pub fn black_pixel_value(
    bits_stored: u32,
    signed: bool,
    monochrome1: bool,
) -> Result<i64, DicomError> {
    if !(1..=32).contains(&bits_stored) {
        return Err(DicomError::InvalidPixels(format!(
            "BitsStored must be within 1..=32, got {bits_stored}"
        )));
    }
    Ok(if monochrome1 {
        (1_i64 << (bits_stored - u32::from(signed))) - 1
    } else if signed {
        -(1_i64 << (bits_stored - 1))
    } else {
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grayscale_uses_float64_percentiles() -> Result<(), DicomError> {
        // Golden values from NumPy 2.4 for [[1, 2], [3, 1000]] uint16.
        assert_eq!(
            normalize_grayscale(&[1.0, 2.0, 3.0, 1000.0])?,
            vec![0, 0, 0, 255]
        );
        let ramp: Vec<f32> = (0..=1000).map(|v| v as f32).collect();
        let out = normalize_grayscale(&ramp)?;
        assert_eq!(out.first(), Some(&0));
        assert_eq!(out.last(), Some(&255));
        assert_eq!(normalize_grayscale(&[5.0, 5.0])?, vec![0, 0]);
        assert_eq!(normalize_grayscale(&[f32::NAN, 1.0, 1.0])?, vec![0, 0, 0]);
        assert!(normalize_grayscale(&[f32::NAN]).is_err());
        Ok(())
    }

    #[test]
    fn color_uses_min_max() -> Result<(), DicomError> {
        assert_eq!(normalize_color(&[0.0, 512.0, 1024.0])?, vec![0, 127, 255]);
        assert!(normalize_color(&[]).is_err());
        Ok(())
    }

    #[test]
    fn black_values() -> Result<(), DicomError> {
        assert_eq!(black_pixel_value(12, false, false)?, 0);
        assert_eq!(black_pixel_value(12, true, false)?, -2048);
        assert_eq!(black_pixel_value(12, false, true)?, 4095);
        assert_eq!(black_pixel_value(12, true, true)?, 2047);
        assert!(black_pixel_value(0, false, false).is_err());
        assert!(black_pixel_value(33, false, false).is_err());
        Ok(())
    }
}

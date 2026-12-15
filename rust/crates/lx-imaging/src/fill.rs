//! Box redaction on pixel buffers.
//!
//! * [`fill_boxes`]: `region_processing/box_operations.fill_boxes` (DICOM and
//!   video redaction across `uint8`, `uint16`, `int16` and `float32`).
//! * [`fill_detector_regions`]: the per-frame zero fill of
//!   `anonymization/detector_video_masking.DetectorVideoMasker._mask_frames`.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMut3, Axis, IxDyn};

use crate::error::{ImagingError, ImagingResult};

/// An `(x1, y1, x2, y2)` box in pixel coordinates (end-exclusive).
pub type PixelBox = (i64, i64, i64, i64);

/// The Python fill value before numpy casts it to the array dtype.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FillValue {
    Int(i128),
    Float(f64),
}

/// Element types `fill_boxes` supports, with numpy's assignment casting.
pub trait FillElement: Copy + Send + Sync + 'static {
    const DTYPE: &'static str;
    /// Cast like `array[...] = value` in numpy 2: Python ints must fit the
    /// dtype (`OverflowError` otherwise); floats truncate toward zero for
    /// integer dtypes and must be finite and in range.
    fn from_fill(value: FillValue) -> ImagingResult<Self>;
}

fn int_fill<T: TryFrom<i128>>(value: FillValue, dtype: &str) -> ImagingResult<T> {
    let integer = match value {
        FillValue::Int(v) => v,
        FillValue::Float(v) => {
            if v.is_nan() {
                return Err(ImagingError::Argument(
                    "cannot convert float NaN to integer".to_owned(),
                ));
            }
            let limit = 2.0_f64.powi(127);
            if !(-limit..limit).contains(&v) {
                return Err(ImagingError::Overflow("invalid integer fill value".into()));
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "integer assignment truncates in range"
            )]
            let integer = v as i128;
            integer
        }
    };
    T::try_from(integer).map_err(|_| {
        ImagingError::Overflow(format!(
            "Python integer {integer} out of bounds for {dtype}"
        ))
    })
}

macro_rules! integer_elements {
    ($($element:ty => $name:literal),+ $(,)?) => {$(
        impl FillElement for $element {
            const DTYPE: &'static str = $name;
            fn from_fill(value: FillValue) -> ImagingResult<Self> {
                int_fill(value, Self::DTYPE)
            }
        }
    )+};
}

integer_elements!(
    u8 => "uint8", i8 => "int8", u16 => "uint16", i16 => "int16",
    u32 => "uint32", i32 => "int32", u64 => "uint64", i64 => "int64",
);

impl FillElement for bool {
    const DTYPE: &'static str = "bool";

    fn from_fill(value: FillValue) -> ImagingResult<Self> {
        Ok(match value {
            FillValue::Int(value) => value != 0,
            FillValue::Float(value) => value != 0.0,
        })
    }
}

impl FillElement for f64 {
    const DTYPE: &'static str = "float64";
    #[allow(clippy::cast_precision_loss)]
    fn from_fill(value: FillValue) -> ImagingResult<Self> {
        Ok(match value {
            FillValue::Int(value) => value as f64,
            FillValue::Float(value) => value,
        })
    }
}

impl FillElement for f32 {
    const DTYPE: &'static str = "float32";
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn from_fill(value: FillValue) -> ImagingResult<Self> {
        // numpy converts through float64, then rounds to float32.
        Ok(match value {
            FillValue::Int(v) => (v as f64) as f32,
            FillValue::Float(v) => v as f32,
        })
    }
}

/// Clip a box to `height x width`; malformed or wholly outside boxes fail.
fn clip_box(
    bbox: PixelBox,
    height: usize,
    width: usize,
) -> ImagingResult<(usize, usize, usize, usize)> {
    let (x1, y1, x2, y2) = bbox;
    if x2 <= x1 || y2 <= y1 {
        return Err(ImagingError::Box(format!("invalid box: {bbox:?}")));
    }
    let to_i64 = |v: usize| i64::try_from(v).unwrap_or(i64::MAX);
    let cx1 = x1.max(0);
    let cy1 = y1.max(0);
    let cx2 = x2.min(to_i64(width));
    let cy2 = y2.min(to_i64(height));
    if cx2 <= cx1 || cy2 <= cy1 {
        return Err(ImagingError::Box(format!(
            "box is outside image bounds: {bbox:?}"
        )));
    }
    let to_usize = |v: i64| usize::try_from(v).unwrap_or(0);
    Ok((to_usize(cx1), to_usize(cy1), to_usize(cx2), to_usize(cy2)))
}

/// Return a copy of a 2-D grayscale or channel-last 3-D image with each box
/// filled. Coordinates are clipped; invalid boxes fail loudly.
pub fn fill_boxes<T: FillElement>(
    image: ArrayViewD<'_, T>,
    boxes: &[PixelBox],
    fill_value: FillValue,
) -> ImagingResult<ArrayD<T>> {
    let shape = image.shape().to_vec();
    if !(shape.len() == 2 || shape.len() == 3) {
        return Err(ImagingError::Shape(format!(
            "image must be 2D or channel-last 3D, got {shape:?}"
        )));
    }
    let (height, width) = match shape.as_slice() {
        [h, w, ..] => (*h, *w),
        _ => (0, 0),
    };
    if height < 1 || width < 1 {
        return Err(ImagingError::Shape(
            "image dimensions must be positive".to_owned(),
        ));
    }
    let mut filled = image.to_owned();
    if boxes.is_empty() {
        return Ok(filled);
    }
    let value = T::from_fill(fill_value)?;
    for &bbox in boxes {
        let (x1, y1, x2, y2) = clip_box(bbox, height, width)?;
        filled
            .slice_axis_mut(Axis(0), (y1..y2).into())
            .slice_axis_mut(Axis(1), (x1..x2).into())
            .fill(value);
    }
    Ok(filled)
}

/// Zero every detector region on a BGR frame in place, clamping coordinates
/// into the frame and skipping empty regions. Returns the number of regions
/// applied (the Python `valid_regions` counter).
pub fn fill_detector_regions(mut frame: ArrayViewMut3<'_, u8>, regions: &[PixelBox]) -> usize {
    let (height, width, _) = frame.dim();
    let clamp = |v: i64, limit: usize| -> usize {
        let limit_i = i64::try_from(limit).unwrap_or(i64::MAX);
        usize::try_from(v.clamp(0, limit_i)).unwrap_or(0)
    };
    let mut applied = 0_usize;
    for &(x1, y1, x2, y2) in regions {
        let (left, top) = (clamp(x1, width), clamp(y1, height));
        let (right, bottom) = (clamp(x2, width), clamp(y2, height));
        if right <= left || bottom <= top {
            continue;
        }
        frame
            .slice_axis_mut(Axis(0), (top..bottom).into())
            .slice_axis_mut(Axis(1), (left..right).into())
            .fill(0);
        applied += 1;
    }
    applied
}

/// Shape helper for callers building dynamic-dimension arrays.
pub fn dyn_shape(shape: &[usize]) -> IxDyn {
    IxDyn(shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};

    #[test]
    fn fills_copy_and_clips() {
        let source = Array2::<u16>::from_elem((10, 10), 7);
        let out = fill_boxes(
            source.view().into_dyn(),
            &[(-2, 2, 4, 8)],
            FillValue::Int(0),
        )
        .unwrap();
        assert!(source.iter().all(|&v| v == 7));
        for y in 0..10 {
            for x in 0..10 {
                let expected = if (2..8).contains(&y) && x < 4 { 0 } else { 7 };
                assert_eq!(out[[y, x]], expected);
            }
        }
    }

    #[test]
    fn fills_all_channels() {
        let source = Array3::<u8>::from_elem((4, 4, 3), 9);
        let out = fill_boxes(
            source.view().into_dyn(),
            &[(1, 1, 3, 2)],
            FillValue::Int(255),
        )
        .unwrap();
        assert_eq!(out.iter().filter(|&&v| v == 255).count(), 6);
    }

    #[test]
    fn rejects_invalid_input() {
        let image = Array2::<u8>::zeros((10, 10));
        for bad in [(1, 1, 1, 2), (20, 20, 30, 30), (-5, -5, 0, 3)] {
            assert!(fill_boxes(image.view().into_dyn(), &[bad], FillValue::Int(0)).is_err());
        }
        assert!(matches!(
            fill_boxes(
                image.view().into_dyn(),
                &[(0, 0, 1, 1)],
                FillValue::Int(300)
            ),
            Err(ImagingError::Overflow(_))
        ));
        assert!(
            fill_boxes(
                image.view().into_dyn(),
                &[(0, 0, 1, 1)],
                FillValue::Float(f64::NAN)
            )
            .is_err()
        );
        assert_eq!(
            fill_boxes(image.view().into_dyn(), &[], FillValue::Int(300)).unwrap(),
            image.into_dyn()
        );
        let flat = ndarray::Array1::<u8>::zeros(4);
        assert!(fill_boxes(flat.view().into_dyn(), &[], FillValue::Int(0)).is_err());
        let empty = Array2::<u8>::zeros((0, 3));
        assert!(fill_boxes(empty.view().into_dyn(), &[], FillValue::Int(0)).is_err());
    }

    #[test]
    fn float_fill_truncates_for_integer_dtypes() {
        assert_eq!(u8::from_fill(FillValue::Float(1.7)), Ok(1));
        assert_eq!(i16::from_fill(FillValue::Float(-1.7)), Ok(-1));
        assert!(u8::from_fill(FillValue::Float(f64::INFINITY)).is_err());
        assert_eq!(f32::from_fill(FillValue::Float(0.5)), Ok(0.5));
    }

    #[test]
    fn detector_fill_clamps_and_skips() {
        let mut frame = Array3::<u8>::from_elem((48, 64, 3), 255);
        let applied = fill_detector_regions(
            frame.view_mut(),
            &[
                (8, 6, 32, 20),
                (10, 10, 10, 20),
                (-5, -5, 2, 2),
                (60, 40, 100, 100),
                (70, 0, 80, 5),
            ],
        );
        assert_eq!(applied, 3);
        assert_eq!(frame[(6, 8, 0)], 0);
        assert_eq!(frame[(20, 8, 0)], 255);
        assert_eq!(frame[(0, 0, 2)], 0);
        assert_eq!(frame[(47, 63, 1)], 0);
    }
}

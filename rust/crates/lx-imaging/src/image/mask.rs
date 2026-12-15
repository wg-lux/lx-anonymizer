//! Owned row-major binary masks (values 0 or 1), the shape OpenCV returns for
//! `uint8` masks.

use crate::error::{ImagingError, ImagingResult};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    height: usize,
    width: usize,
    data: Vec<u8>,
}

impl Mask {
    pub fn zeros(height: usize, width: usize) -> ImagingResult<Self> {
        let len = height
            .checked_mul(width)
            .ok_or_else(|| ImagingError::Shape(format!("{height}x{width} mask overflows")))?;
        Ok(Self {
            height,
            width,
            data: vec![0; len],
        })
    }

    /// Wrap row-major data; every non-zero value becomes 1.
    pub fn from_vec(height: usize, width: usize, mut data: Vec<u8>) -> ImagingResult<Self> {
        if height.checked_mul(width) != Some(data.len()) {
            return Err(ImagingError::Shape(format!(
                "{} values do not form a {height}x{width} mask",
                data.len()
            )));
        }
        for value in &mut data {
            *value = u8::from(*value != 0);
        }
        Ok(Self {
            height,
            width,
            data,
        })
    }

    pub const fn height(&self) -> usize {
        self.height
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    /// Value at `(y, x)`; out-of-range reads are background.
    #[inline]
    pub fn get(&self, y: usize, x: usize) -> bool {
        y < self.height
            && x < self.width
            && self.data.get(y * self.width + x).is_some_and(|&v| v != 0)
    }

    #[inline]
    pub fn set(&mut self, y: usize, x: usize, value: bool) {
        if y < self.height
            && x < self.width
            && let Some(slot) = self.data.get_mut(y * self.width + x)
        {
            *slot = u8::from(value);
        }
    }

    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&v| v != 0).count()
    }
}

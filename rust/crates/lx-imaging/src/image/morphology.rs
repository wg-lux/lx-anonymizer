//! `cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5)))` on binary masks.
//!
//! OpenCV's default morphology border is `BORDER_CONSTANT` with
//! `morphologyDefaultBorderValue()`: +inf for erosion (the outside never erodes)
//! and -inf for dilation (the outside never dilates). With a full rectangular
//! kernel anchored at its centre, erosion and dilation are separable min/max
//! filters over a `2r+1` window clipped to the image.

use super::mask::Mask;
use crate::error::ImagingResult;

/// Sliding window over one line: `out[i] = all/any(line[i-r ..= i+r] ∩ bounds)`.
fn line_filter(line: &[bool], radius: usize, erode: bool, out: &mut Vec<bool>) {
    out.clear();
    let len = line.len();
    // Prefix sums of set pixels make every window O(1).
    let mut prefix = Vec::with_capacity(len + 1);
    prefix.push(0_usize);
    let mut running = 0_usize;
    for &value in line {
        running += usize::from(value);
        prefix.push(running);
    }
    for i in 0..len {
        let start = i.saturating_sub(radius);
        // Saturate: a radius beyond the line clips to it instead of overflowing.
        let end = i.saturating_add(radius).saturating_add(1).min(len);
        let set = prefix.get(end).copied().unwrap_or(0) - prefix.get(start).copied().unwrap_or(0);
        out.push(if erode { set == end - start } else { set > 0 });
    }
}

fn separable(mask: &Mask, radius: usize, erode: bool) -> ImagingResult<Mask> {
    let (height, width) = (mask.height(), mask.width());
    let mut horizontal = Mask::zeros(height, width)?;
    let mut line = Vec::with_capacity(width.max(height));
    let mut out = Vec::with_capacity(width.max(height));
    for y in 0..height {
        line.clear();
        line.extend((0..width).map(|x| mask.get(y, x)));
        line_filter(&line, radius, erode, &mut out);
        for (x, &value) in out.iter().enumerate() {
            horizontal.set(y, x, value);
        }
    }
    let mut result = Mask::zeros(height, width)?;
    for x in 0..width {
        line.clear();
        line.extend((0..height).map(|y| horizontal.get(y, x)));
        line_filter(&line, radius, erode, &mut out);
        for (y, &value) in out.iter().enumerate() {
            result.set(y, x, value);
        }
    }
    Ok(result)
}

/// Binary erosion with a `(2 radius + 1)` square kernel.
pub fn erode(mask: &Mask, radius: usize) -> ImagingResult<Mask> {
    separable(mask, radius, true)
}

/// Binary dilation with a `(2 radius + 1)` square kernel.
pub fn dilate(mask: &Mask, radius: usize) -> ImagingResult<Mask> {
    separable(mask, radius, false)
}

/// Morphological opening with the 5x5 kernel used by sticker detection.
pub fn open_5x5(mask: &Mask) -> ImagingResult<Mask> {
    dilate(&erode(mask, 2)?, 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_specks_and_keeps_large_blocks() {
        let mut data = vec![0_u8; 12 * 12];
        // 2x2 speck at (1,1) and a 6x6 block at (5,5).
        for (y, x) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
            data[y * 12 + x] = 1;
        }
        for y in 5..11 {
            for x in 5..11 {
                data[y * 12 + x] = 1;
            }
        }
        let opened = open_5x5(&Mask::from_vec(12, 12, data).unwrap()).unwrap();
        assert_eq!(opened.count(), 36);
        assert!(!opened.get(1, 1));
        assert!(opened.get(5, 5));
    }

    #[test]
    fn huge_radius_clips_to_the_image() {
        let empty = Mask::from_vec(1, 1, vec![0]).unwrap();
        assert_eq!(erode(&empty, usize::MAX).unwrap().count(), 0);
        assert_eq!(dilate(&empty, usize::MAX).unwrap().count(), 0);
        let mixed = Mask::from_vec(2, 3, vec![0, 1, 0, 0, 0, 0]).unwrap();
        assert_eq!(erode(&mixed, usize::MAX).unwrap().count(), 0);
        assert_eq!(dilate(&mixed, usize::MAX).unwrap().count(), 6);
        let full = Mask::from_vec(2, 3, vec![1; 6]).unwrap();
        assert_eq!(erode(&full, usize::MAX).unwrap().count(), 6);
    }

    #[test]
    fn border_does_not_erode() {
        let full = Mask::from_vec(3, 3, vec![1; 9]).unwrap();
        assert_eq!(open_5x5(&full).unwrap().count(), 9);
    }
}

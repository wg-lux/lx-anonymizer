//! `cv2.connectedComponentsWithStats(mask, connectivity=8)` labels and areas.
//!
//! Label numbering matters because sticker detection breaks area ties with
//! `np.argmax` (first label wins). OpenCV's default 8-connected algorithm
//! (Spaghetti/BBDT, sequential or parallel) scans 2x2 blocks in raster order
//! and keeps the smallest provisional label per component, so the final label
//! order is the order in which each component's first *block* is visited
//! (block row, then block column). All foreground pixels in one 2x2 block are
//! mutually 8-connected, so a block never belongs to two components.

use super::mask::Mask;
use crate::error::{ImagingError, ImagingResult};

/// Labels (0 = background, 1.. = components) and per-label pixel areas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Components {
    height: usize,
    width: usize,
    labels: Vec<u32>,
    /// `areas[k]` is the area of label `k + 1`.
    areas: Vec<usize>,
}

impl Components {
    pub fn labels(&self) -> &[u32] {
        &self.labels
    }

    /// Areas of labels `1..=count`, in label order.
    pub fn areas(&self) -> &[usize] {
        &self.areas
    }

    pub fn count(&self) -> usize {
        self.areas.len()
    }

    /// The label with the largest area, first label on ties (`np.argmax`).
    pub fn largest(&self) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        for (index, &area) in self.areas.iter().enumerate() {
            if best.is_none_or(|(_, current)| area > current) {
                let label = u32::try_from(index + 1).ok()?;
                best = Some((label, area));
            }
        }
        best
    }

    /// Binary mask of one label.
    pub fn select(&self, label: u32) -> ImagingResult<Mask> {
        let data = self.labels.iter().map(|&l| u8::from(l == label)).collect();
        Mask::from_vec(self.height, self.width, data)
    }
}

/// Label 8-connected foreground components in OpenCV order.
pub fn label_8(mask: &Mask) -> ImagingResult<Components> {
    let (height, width) = (mask.height(), mask.width());
    let mut labels = vec![0_u32; mask.as_slice().len()];
    let mut areas: Vec<usize> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for block_y in (0..height).step_by(2) {
        for block_x in (0..width).step_by(2) {
            for (y, x) in [
                (block_y, block_x),
                (block_y, block_x + 1),
                (block_y + 1, block_x),
                (block_y + 1, block_x + 1),
            ] {
                if !mask.get(y, x) || labels.get(y * width + x).is_none_or(|&l| l != 0) {
                    continue;
                }
                let label = u32::try_from(areas.len() + 1)
                    .map_err(|_| ImagingError::Shape("too many components".to_owned()))?;
                let mut area = 0_usize;
                stack.push((y, x));
                if let Some(slot) = labels.get_mut(y * width + x) {
                    *slot = label;
                }
                while let Some((cy, cx)) = stack.pop() {
                    area += 1;
                    for ny in cy.saturating_sub(1)..=(cy + 1).min(height.saturating_sub(1)) {
                        for nx in cx.saturating_sub(1)..=(cx + 1).min(width.saturating_sub(1)) {
                            if !mask.get(ny, nx) {
                                continue;
                            }
                            if let Some(slot) = labels.get_mut(ny * width + nx)
                                && *slot == 0
                            {
                                *slot = label;
                                stack.push((ny, nx));
                            }
                        }
                    }
                }
                areas.push(area);
            }
        }
    }
    Ok(Components {
        height,
        width,
        labels,
        areas,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_order_differs_from_pixel_raster_order() {
        // Component A starts at (1, 0); component B at (0, 3). Pixel raster order
        // would label B first; OpenCV's 2x2 block order labels A first.
        let mut data = vec![0_u8; 2 * 5];
        data[5] = 1; // (1, 0)
        data[3] = 1; // (0, 3)
        let components = label_8(&Mask::from_vec(2, 5, data).unwrap()).unwrap();
        assert_eq!(components.labels()[5], 1);
        assert_eq!(components.labels()[3], 2);
        assert_eq!(components.largest(), Some((1, 1)));
    }

    #[test]
    fn diagonal_pixels_join() {
        let data = vec![1, 0, 0, 1];
        let components = label_8(&Mask::from_vec(2, 2, data).unwrap()).unwrap();
        assert_eq!(components.areas(), &[2]);
    }

    #[test]
    fn empty_mask_has_no_components() {
        let components = label_8(&Mask::zeros(3, 3).unwrap()).unwrap();
        assert_eq!(components.count(), 0);
        assert_eq!(components.largest(), None);
    }
}

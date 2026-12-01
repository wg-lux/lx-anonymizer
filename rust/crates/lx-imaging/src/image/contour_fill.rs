//! Filled external outline of one 8-connected component:
//! `cv2.findContours(paper, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` followed by
//! `cv2.drawContours(..., thickness=cv2.FILLED)`.
//!
//! For a single 8-connected component the filled external contour equals the
//! component plus every background pixel that is not 4-connected to the area
//! outside the image (its holes). Background connectivity is 4 because the
//! foreground is 8-connected: a diagonal foreground step seals the inside.
//! Equivalence with OpenCV is checked on random masks in `tests/cv2_parity.rs`.

use super::mask::Mask;
use crate::error::ImagingResult;

/// Fill `component` and its holes. `component` must hold one 8-connected
/// component; with several components every one is filled the same way.
pub fn fill_external_outline(component: &Mask) -> ImagingResult<Mask> {
    let (height, width) = (component.height(), component.width());
    let mut outside = Mask::zeros(height, width)?;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let seed = |y: usize, x: usize, outside: &mut Mask, stack: &mut Vec<(usize, usize)>| {
        if !component.get(y, x) && !outside.get(y, x) {
            outside.set(y, x, true);
            stack.push((y, x));
        }
    };
    for x in 0..width {
        seed(0, x, &mut outside, &mut stack);
        seed(height.saturating_sub(1), x, &mut outside, &mut stack);
    }
    for y in 0..height {
        seed(y, 0, &mut outside, &mut stack);
        seed(y, width.saturating_sub(1), &mut outside, &mut stack);
    }
    while let Some((y, x)) = stack.pop() {
        let mut neighbours = [None; 4];
        if y > 0 {
            neighbours[0] = Some((y - 1, x));
        }
        if y + 1 < height {
            neighbours[1] = Some((y + 1, x));
        }
        if x > 0 {
            neighbours[2] = Some((y, x - 1));
        }
        if x + 1 < width {
            neighbours[3] = Some((y, x + 1));
        }
        for (ny, nx) in neighbours.into_iter().flatten() {
            seed(ny, nx, &mut outside, &mut stack);
        }
    }
    let filled = outside
        .as_slice()
        .iter()
        .map(|&v| u8::from(v == 0))
        .collect();
    Mask::from_vec(height, width, filled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_enclosed_holes_only() {
        #[rustfmt::skip]
        let ring = vec![
            0, 0, 0, 0, 0, 0,
            0, 1, 1, 1, 1, 0,
            0, 1, 0, 0, 1, 0,
            0, 1, 1, 1, 1, 0,
            0, 0, 0, 0, 0, 0,
        ];
        let filled = fill_external_outline(&Mask::from_vec(5, 6, ring).unwrap()).unwrap();
        assert_eq!(filled.count(), 12);
        assert!(filled.get(2, 2));
        assert!(!filled.get(0, 0));
    }

    #[test]
    fn diagonal_seal_encloses_hole() {
        #[rustfmt::skip]
        let diamond = vec![
            0, 1, 0,
            1, 0, 1,
            0, 1, 0,
        ];
        let filled = fill_external_outline(&Mask::from_vec(3, 3, diamond).unwrap()).unwrap();
        assert!(filled.get(1, 1));
        assert_eq!(filled.count(), 5);
    }
}

//! `cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)` for 8-bit input (hue 0..179).
//!
//! OpenCV's `RGB2HSV_b` uses 12-bit fixed-point reciprocal tables:
//! `sdiv[v] = round((255 << 12) / v)` and `hdiv[d] = round((180 << 12) / (6 d))`
//! (index 0 maps to 0). The scalar formula below is bit-exact against cv2 for
//! all 2**24 colours (`tests/cv2_parity.rs`).

const HSV_SHIFT: u32 = 12;
const HALF: i32 = 1 << (HSV_SHIFT - 1);

#[expect(
    clippy::indexing_slicing,
    reason = "loop index is bounded by the table length"
)]
const fn build_sdiv() -> [i32; 256] {
    let mut table = [0_i32; 256];
    let mut i = 1;
    while i < 256 {
        let numerator = 255 << HSV_SHIFT;
        // round(n / i) for positive integers, ties to even (cvRound / lrint).
        table[i] = div_round_half_even(numerator, i as i32);
        i += 1;
    }
    table
}

#[expect(
    clippy::indexing_slicing,
    reason = "loop index is bounded by the table length"
)]
const fn build_hdiv() -> [i32; 256] {
    let mut table = [0_i32; 256];
    let mut i = 1;
    while i < 256 {
        table[i] = div_round_half_even(180 << HSV_SHIFT, 6 * i as i32);
        i += 1;
    }
    table
}

const fn div_round_half_even(numerator: i32, denominator: i32) -> i32 {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let twice = 2 * remainder;
    if twice > denominator || (twice == denominator && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    }
}

const SDIV: [i32; 256] = build_sdiv();
const HDIV: [i32; 256] = build_hdiv();

fn table(values: &[i32; 256], index: u8) -> i32 {
    values.get(usize::from(index)).copied().unwrap_or(0)
}

/// Convert one BGR pixel to OpenCV 8-bit HSV `(h, s, v)` with `h` in 0..=179.
#[inline]
pub fn bgr_to_hsv(b: u8, g: u8, r: u8) -> (u8, u8, u8) {
    let v = b.max(g).max(r);
    let vmin = b.min(g).min(r);
    let diff = v - vmin;
    let (bi, gi, ri, di) = (i32::from(b), i32::from(g), i32::from(r), i32::from(diff));
    let s = saturation(v, diff);
    let raw = if v == r {
        gi - bi
    } else if v == g {
        bi - ri + 2 * di
    } else {
        ri - gi + 4 * di
    };
    let mut h = (raw * table(&HDIV, diff) + HALF) >> HSV_SHIFT;
    if h < 0 {
        h += 180;
    }
    // s <= 255 and 0 <= h <= 180 by construction of the tables.
    (clamp_u8(h), s, v)
}

#[inline]
pub(crate) fn saturation(value: u8, chroma: u8) -> u8 {
    clamp_u8((i32::from(chroma) * table(&SDIV, value) + HALF) >> HSV_SHIFT)
}

fn clamp_u8(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_match_opencv_rounding() {
        assert_eq!(SDIV[0], 0);
        assert_eq!(SDIV[1], 255 << 12);
        assert_eq!(HDIV[1], 122_880);
        assert_eq!(HDIV[0], 0);
    }

    #[test]
    fn known_colours() {
        assert_eq!(bgr_to_hsv(0, 0, 255), (0, 255, 255));
        assert_eq!(bgr_to_hsv(0, 255, 0), (60, 255, 255));
        assert_eq!(bgr_to_hsv(255, 0, 0), (120, 255, 255));
        assert_eq!(bgr_to_hsv(250, 250, 250), (0, 0, 250));
        assert_eq!(bgr_to_hsv(0, 0, 0), (0, 0, 0));
    }
}

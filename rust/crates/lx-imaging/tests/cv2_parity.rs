//! Bit-exact parity with OpenCV, against `tests/fixtures/cv2_parity.json`.
//!
//! The fixture is produced by `tests/imaging_cv2_fixtures.py` (repo root) from
//! the installed `cv2`; `tests/test_imaging_cv2_fixtures.py` fails when it
//! drifts. Inputs are regenerated here from the same SplitMix64 stream.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "assertive golden fixture setup"
)]

use lx_imaging::frame::FrameView;
use lx_imaging::image::components::label_8;
use lx_imaging::image::contour_fill::fill_external_outline;
use lx_imaging::image::hsv::bgr_to_hsv;
use lx_imaging::image::mask::Mask;
use lx_imaging::image::morphology::open_5x5;
use lx_imaging::phi_rows::nms_boxes_xywh;
use lx_imaging::roi::NormalizedRoi;
use lx_imaging::screening::{mucosa_fraction, overlay_pixels};
use lx_imaging::sticker::{score_sticker, white_mask};
use ndarray::{Array2, Array3};
use serde_json::Value;
use sha2::{Digest, Sha256};

const FIXTURE: &str = include_str!("fixtures/cv2_parity.json");
const MASK_NOISE_OFFSET: u64 = 1 << 32;
const FRAME_COLOUR_OFFSET: u64 = 1 << 33;
const FRAME_NOISE_OFFSET: u64 = 1 << 34;
const STICKER_OFFSET: u64 = 1 << 36;

fn splitmix(seed: u64, index: u64) -> u64 {
    let mut z = seed.wrapping_add(index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `stream(...).astype(np.int64) % m` (numpy modulo takes the divisor's sign).
fn signed_mod(value: u64, modulus: i64) -> i64 {
    (value as i64).rem_euclid(modulus)
}

fn sha(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).unwrap()
}

fn int(v: &Value, key: &str) -> i64 {
    v[key].as_i64().unwrap_or_else(|| panic!("missing {key}"))
}

fn mask_case(
    seed: u64,
    height: usize,
    width: usize,
    block: usize,
    density: u64,
    flip: u64,
) -> Mask {
    let grid_w = width.div_ceil(block);
    let mut data = Vec::with_capacity(height * width);
    for y in 0..height {
        for x in 0..width {
            let cell = ((y / block) * grid_w + x / block) as u64;
            let on = splitmix(seed, cell) % 1000 < density;
            let noise = splitmix(seed, MASK_NOISE_OFFSET + (y * width + x) as u64) % 1000 < flip;
            data.push(u8::from(on ^ noise));
        }
    }
    Mask::from_vec(height, width, data).unwrap()
}

fn frame_case(seed: u64, height: usize, width: usize, block: usize) -> Array3<u8> {
    let grid_w = width.div_ceil(block);
    let noise = |idx: usize| (splitmix(seed, FRAME_NOISE_OFFSET + idx as u64) % 7) as i64 - 3;
    let mut frame = Array3::<i64>::zeros((height, width, 3));
    for y in 0..height {
        for x in 0..width {
            let k = ((y / block) * grid_w + x / block) as u64;
            let kind = splitmix(seed, k) % 4;
            let r = splitmix(seed, FRAME_COLOUR_OFFSET + k);
            for c in 0..3 {
                let byte = ((r >> (8 * c)) & 255) as i64;
                let colour = match kind {
                    0 => byte,
                    1 => 255 - (byte & 31),
                    2 => (r & 255) as i64 & 63,
                    _ => [40, 50, 170][c] + (byte & [31, 31, 63][c]),
                };
                frame[(y, x, c)] = colour + noise((y * width + x) * 3 + c);
            }
        }
    }
    let r: Vec<u64> = (0..5).map(|j| splitmix(seed, STICKER_OFFSET + j)).collect();
    if signed_mod(r[0], 2) == 1 {
        let (h, w) = (height as i64, width as i64);
        let top = signed_mod(r[1], (h / 2).max(1));
        let left = signed_mod(r[2], (w / 2).max(1));
        let bottom = h.min(top + 16 + signed_mod(r[3], (h / 2).max(1)));
        let right = w.min(left + 16 + signed_mod(r[4], (w / 2).max(1)));
        let sw = (right - left) as usize;
        for sy in 0..(bottom - top) as usize {
            for sx in 0..sw {
                let local = sy * sw + sx;
                let dot = splitmix(seed, STICKER_OFFSET + 16 + local as u64).is_multiple_of(50);
                for c in 0..3 {
                    let px = &mut frame[(top as usize + sy, left as usize + sx, c)];
                    *px = if dot { 25 } else { 240 + noise(local * 3 + c) };
                }
            }
        }
        let mut row = top + 6;
        while row < bottom - 6 {
            for y in row..row + 2 {
                for x in (left + 6)..(right - 6) {
                    for c in 0..3 {
                        frame[(y as usize, x as usize, c)] = 25;
                    }
                }
            }
            row += 8;
        }
    }
    frame.mapv(|v| v.clamp(0, 255) as u8)
}

#[test]
fn hsv_matches_cv2_for_every_colour() {
    let mut out = Vec::with_capacity(3 << 24);
    for p in 0_u32..(1 << 24) {
        let (h, s, v) = bgr_to_hsv((p >> 16) as u8, (p >> 8) as u8, p as u8);
        out.extend_from_slice(&[h, s, v]);
    }
    assert_eq!(
        sha(&out),
        fixture()["hsv_exhaustive_sha256"].as_str().unwrap()
    );
}

#[test]
fn morphology_components_and_outline_match_cv2() {
    let fx = fixture();
    let cases = fx["masks"].as_array().unwrap();
    assert!(cases.len() > 400);
    for case in cases {
        let mask = mask_case(
            int(case, "seed") as u64,
            int(case, "height") as usize,
            int(case, "width") as usize,
            int(case, "block") as usize,
            int(case, "density") as u64,
            int(case, "flip") as u64,
        );
        let seed = int(case, "seed");
        let opened = open_5x5(&mask).unwrap();
        assert_eq!(
            sha(opened.as_slice()),
            case["opened_sha256"].as_str().unwrap(),
            "opened {seed}"
        );
        let components = label_8(&mask).unwrap();
        assert_eq!(
            components.count() as i64,
            int(case, "component_count"),
            "count {seed}"
        );
        let areas: Vec<u8> = components
            .areas()
            .iter()
            .flat_map(|&a| (a as u32).to_le_bytes())
            .collect();
        assert_eq!(
            sha(&areas),
            case["areas_sha256"].as_str().unwrap(),
            "areas {seed}"
        );
        let labels: Vec<u8> = components
            .labels()
            .iter()
            .flat_map(|l| l.to_le_bytes())
            .collect();
        assert_eq!(
            sha(&labels),
            case["labels_sha256"].as_str().unwrap(),
            "labels {seed}"
        );
        let largest = components.largest().map_or(0, |(l, _)| i64::from(l));
        assert_eq!(largest, int(case, "largest_label"), "largest {seed}");
        let outline = if largest > 0 {
            fill_external_outline(&components.select(largest as u32).unwrap()).unwrap()
        } else {
            Mask::zeros(mask.height(), mask.width()).unwrap()
        };
        assert_eq!(
            sha(outline.as_slice()),
            case["outline_sha256"].as_str().unwrap(),
            "outline {seed}"
        );
    }
}

#[test]
fn screening_and_sticker_match_cv2() {
    let fx = fixture();
    let cases = fx["frames"].as_array().unwrap();
    let mut printed = 0;
    for case in cases {
        let seed = int(case, "seed");
        let frame = frame_case(
            seed as u64,
            int(case, "height") as usize,
            int(case, "width") as usize,
            int(case, "block") as usize,
        );
        let r = &case["roi"];
        let roi = NormalizedRoi {
            x: int(r, "x"),
            y: int(r, "y"),
            width: int(r, "width"),
            height: int(r, "height"),
        };

        let hsv: Vec<u8> = frame
            .as_slice()
            .unwrap()
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| {
                let (h, s, v) = bgr_to_hsv(p[0], p[1], p[2]);
                [h, s, v]
            })
            .collect();
        assert_eq!(
            sha(&hsv),
            case["hsv_sha256"].as_str().unwrap(),
            "hsv {seed}"
        );

        let bgr = FrameView::bgr(frame.view()).unwrap();
        assert_eq!(
            sha(white_mask(&bgr).unwrap().as_slice()),
            case["white_sha256"].as_str().unwrap(),
            "white {seed}"
        );
        let gray: Array2<u8> = frame.index_axis(ndarray::Axis(2), 0).to_owned();
        let gray_view = FrameView::gray(gray.view());
        assert_eq!(
            sha(white_mask(&gray_view).unwrap().as_slice()),
            case["gray_white_sha256"].as_str().unwrap()
        );

        assert_eq!(
            mucosa_fraction(frame.view(), &roi).unwrap(),
            case["mucosa_fraction"].as_f64().unwrap(),
            "mucosa {seed}"
        );
        let overlay = overlay_pixels(frame.view(), &roi).unwrap();
        assert_eq!(
            sha(overlay.as_slice().unwrap()),
            case["overlay_sha256"].as_str().unwrap(),
            "overlay {seed}"
        );

        let score = score_sticker(&bgr, &roi).unwrap();
        assert_eq!(
            score.largest_region_pixels() as i64,
            int(case, "largest_region_pixels"),
            "paper {seed}"
        );
        assert_eq!(
            score.print_pixels() as i64,
            int(case, "print_pixels"),
            "print {seed}"
        );
        assert_eq!(
            score.roi_pixels() as i64,
            int(case, "roi_pixels"),
            "roi {seed}"
        );
        let gray_score = score_sticker(&gray_view, &roi).unwrap();
        assert_eq!(
            gray_score.largest_region_pixels() as i64,
            int(case, "gray_largest_region_pixels")
        );
        assert_eq!(
            gray_score.print_pixels() as i64,
            int(case, "gray_print_pixels")
        );
        printed += usize::from(score.print_pixels() > 0);
    }
    assert!(printed >= 10, "fixture must exercise enclosed print");
}

#[test]
fn strided_views_give_identical_scores() {
    // A non-contiguous view (every other column) must not need a copy.
    let frame = frame_case(30_003, 96, 192, 6);
    let strided = frame.slice_axis(ndarray::Axis(1), ndarray::Slice::new(0, None, 2));
    let owned = strided.to_owned();
    let roi = NormalizedRoi {
        x: 0,
        y: 0,
        width: 96,
        height: 96,
    };
    let a = score_sticker(&FrameView::bgr(strided).unwrap(), &roi).unwrap();
    let b = score_sticker(&FrameView::bgr(owned.view()).unwrap(), &roi).unwrap();
    assert_eq!(a, b);
    assert_eq!(
        mucosa_fraction(strided, &roi).unwrap(),
        mucosa_fraction(owned.view(), &roi).unwrap()
    );
}

#[test]
fn nms_boxes_match_cv2_dnn() {
    let fx = fixture();
    for case in fx["nms"].as_array().unwrap() {
        let boxes: Vec<(i64, i64, i64, i64)> = case["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                (
                    b[0].as_i64().unwrap(),
                    b[1].as_i64().unwrap(),
                    b[2].as_i64().unwrap(),
                    b[3].as_i64().unwrap(),
                )
            })
            .collect();
        let scores: Vec<f64> = case["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_f64().unwrap())
            .collect();
        let expected: Vec<usize> = case["keep"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_u64().unwrap() as usize)
            .collect();
        let keep =
            nms_boxes_xywh(&boxes, &scores, 0.0, case["threshold"].as_f64().unwrap()).unwrap();
        assert_eq!(keep, expected, "{case}");
    }
}

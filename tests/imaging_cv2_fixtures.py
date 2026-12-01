"""OpenCV ground truth for the pure-Rust ``lx-imaging`` kernels.

The Rust crate cannot call OpenCV, so its parity tests regenerate the same
deterministic inputs from a shared SplitMix64 stream and compare against the
values recorded here from ``cv2``. ``tests/test_imaging_cv2_fixtures.py``
rebuilds this data with the installed ``cv2`` and fails if the committed JSON
drifts, so an OpenCV upgrade that changes a decision is caught loudly.

Regenerate with ``python -m tests.imaging_cv2_fixtures`` from the repo root.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import numpy.typing as npt

from lx_anonymizer.frame_cleaner.frame_screening import mucosa_fraction, overlay_pixels
from lx_anonymizer.frame_cleaner.sticker_detection import score_sticker, white_mask
from lx_anonymizer.utils.roi_normalization import NormalizedRoi

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "rust"
    / "crates"
    / "lx-imaging"
    / "tests"
    / "fixtures"
    / "cv2_parity.json"
)

_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_MUL2 = np.uint64(0x94D049BB133111EB)
MASK_NOISE_OFFSET = 1 << 32
FRAME_COLOUR_OFFSET = 1 << 33
FRAME_NOISE_OFFSET = 1 << 34
ROI_OFFSET = 1 << 35
STICKER_OFFSET = 1 << 36
_KERNEL = np.ones((5, 5), dtype=np.uint8)


def splitmix(seed: int, indices: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """Stateless SplitMix64: value ``i`` is ``mix(seed + (i + 1) * gamma)``."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + (indices + np.uint64(1)) * _GAMMA
        z = (z ^ (z >> np.uint64(30))) * _MUL1
        z = (z ^ (z >> np.uint64(27))) * _MUL2
        return z ^ (z >> np.uint64(31))


def _stream(seed: int, offset: int, count: int) -> npt.NDArray[np.uint64]:
    return splitmix(seed, np.arange(count, dtype=np.uint64) + np.uint64(offset))


def mask_case(
    seed: int, height: int, width: int, block: int, density: int, flip: int
) -> npt.NDArray[np.uint8]:
    """Blocky random binary mask with per-pixel flips (values 0/1)."""
    grid_h = -(-height // block)
    grid_w = -(-width // block)
    cells = (_stream(seed, 0, grid_h * grid_w) % np.uint64(1000)) < np.uint64(density)
    grid = cells.reshape(grid_h, grid_w).astype(np.uint8)
    mask = np.kron(grid, np.ones((block, block), np.uint8))[:height, :width]
    noise = (
        _stream(seed, MASK_NOISE_OFFSET, height * width) % np.uint64(1000)
    ) < np.uint64(flip)
    return (mask ^ noise.reshape(height, width).astype(np.uint8)).astype(np.uint8)


def frame_case(seed: int, height: int, width: int, block: int) -> npt.NDArray[np.uint8]:
    """Blocky BGR frame mixing random, paper-white, dark-print and mucosa cells."""
    grid_h = -(-height // block)
    grid_w = -(-width // block)
    count = grid_h * grid_w
    kinds = (_stream(seed, 0, count) % np.uint64(4)).astype(np.int64)
    r = _stream(seed, FRAME_COLOUR_OFFSET, count)
    byte = [
        ((r >> np.uint64(8 * c)) & np.uint64(255)).astype(np.int64) for c in range(3)
    ]
    colours = np.zeros((count, 3), dtype=np.int64)
    for c in range(3):
        colours[:, c] = np.select(
            [kinds == 0, kinds == 1, kinds == 2],
            [byte[c], 255 - (byte[c] & 31), byte[0] & 63],
            default=[40, 50, 170][c] + (byte[c] & [31, 31, 63][c]),
        )
    grid = colours.reshape(grid_h, grid_w, 3)
    frame = np.repeat(np.repeat(grid, block, axis=0), block, axis=1)[:height, :width]
    noise = (
        _stream(seed, FRAME_NOISE_OFFSET, height * width * 3) % np.uint64(7)
    ).astype(np.int64) - 3
    frame = frame + noise.reshape(height, width, 3)
    r = _stream(seed, STICKER_OFFSET, 5).astype(np.int64)
    if r[0] % 2:
        # A paper sticker (bright, unsaturated) with dark print cells inside.
        top = int(r[1] % max(1, height // 2))
        left = int(r[2] % max(1, width // 2))
        bottom = min(height, top + 16 + int(r[3] % max(1, height // 2)))
        right = min(width, left + 16 + int(r[4] % max(1, width // 2)))
        frame[top:bottom, left:right] = 240 + (
            noise[: (bottom - top) * (right - left) * 3].reshape(
                bottom - top, right - left, 3
            )
        )
        area = (bottom - top) * (right - left)
        dots = (_stream(seed, STICKER_OFFSET + 16, area) % np.uint64(50)) == np.uint64(
            0
        )
        frame[top:bottom, left:right][dots.reshape(bottom - top, right - left)] = 25
        for row in range(top + 6, bottom - 6, 8):
            frame[row : row + 2, left + 6 : right - 6] = 25
    return np.clip(frame, 0, 255).astype(np.uint8)


def roi_case(seed: int, height: int, width: int) -> NormalizedRoi:
    """Random ROI that may overhang the frame; every third seed covers it all."""
    if seed % 3 == 0:
        return {"x": 0, "y": 0, "width": width, "height": height}
    r = _stream(seed, ROI_OFFSET, 4).astype(np.int64)
    return {
        "x": int(r[0] % max(1, width // 2)),
        "y": int(r[1] % max(1, height // 2)),
        "width": int(1 + r[2] % width),
        "height": int(1 + r[3] % height),
    }


def sha256(array: npt.NDArray[np.generic]) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class MaskExpectation(TypedDict):
    seed: int
    height: int
    width: int
    block: int
    density: int
    flip: int
    opened_sha256: str
    component_count: int
    areas_sha256: str
    labels_sha256: str
    largest_label: int
    outline_sha256: str


class FrameExpectation(TypedDict):
    seed: int
    height: int
    width: int
    block: int
    roi: NormalizedRoi
    hsv_sha256: str
    white_sha256: str
    gray_white_sha256: str
    mucosa_fraction: float
    overlay_sha256: str
    largest_region_pixels: int
    print_pixels: int
    roi_pixels: int
    gray_largest_region_pixels: int
    gray_print_pixels: int


class NmsExpectation(TypedDict):
    boxes: list[list[int]]
    scores: list[float]
    threshold: float
    keep: list[int]


def _outline(paper: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = np.zeros_like(paper)
    cv2.drawContours(outline, contours, -1, 1, thickness=cv2.FILLED)
    return outline


def _mask_expectation(
    seed: int, height: int, width: int, block: int, density: int, flip: int
) -> MaskExpectation:
    mask = mask_case(seed, height, width, block, density, flip)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    # Components and the filled outline are checked on the raw mask: it is far
    # more irregular than an opened mask and stresses tie order and holes.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = [int(a) for a in stats[1:, cv2.CC_STAT_AREA]]
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if count > 1 else 0
    outline = (
        _outline((labels == largest).astype(np.uint8))
        if largest
        else np.zeros_like(mask)
    )
    return {
        "seed": seed,
        "height": height,
        "width": width,
        "block": block,
        "density": density,
        "flip": flip,
        "opened_sha256": sha256(opened),
        "component_count": len(areas),
        "areas_sha256": sha256(np.asarray(areas, dtype="<u4")),
        "labels_sha256": sha256(labels.astype("<u4")),
        "largest_label": largest,
        "outline_sha256": sha256(outline),
    }


def _frame_expectation(
    seed: int, height: int, width: int, block: int
) -> FrameExpectation:
    frame = frame_case(seed, height, width, block)
    gray = np.ascontiguousarray(frame[:, :, 0])
    roi = roi_case(seed, height, width)
    score = score_sticker(frame, roi)
    gray_score = score_sticker(gray, roi)
    return {
        "seed": seed,
        "height": height,
        "width": width,
        "block": block,
        "roi": roi,
        "hsv_sha256": sha256(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)),
        "white_sha256": sha256(white_mask(frame)),
        "gray_white_sha256": sha256(white_mask(gray)),
        "mucosa_fraction": mucosa_fraction(frame, roi),
        "overlay_sha256": sha256(overlay_pixels(frame, roi)),
        "largest_region_pixels": score.largest_region_pixels,
        "print_pixels": score.print_pixels,
        "roi_pixels": score.roi_pixels,
        "gray_largest_region_pixels": gray_score.largest_region_pixels,
        "gray_print_pixels": gray_score.print_pixels,
    }


def _nms_expectations() -> list[NmsExpectation]:
    cases: list[NmsExpectation] = []
    thresholds = (0.0, 0.1, 0.3, 0.45, 0.5, 1.0)
    for case in range(200):
        n = 1 + int(_stream(case, 0, 1)[0] % np.uint64(30))
        r = _stream(case, 1, n * 5).astype(np.int64).reshape(n, 5)
        boxes = [
            [int(v[0] % 60), int(v[1] % 60), int(1 + v[2] % 40), int(1 + v[3] % 40)]
            for v in r
        ]
        if case % 2:
            levels = (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
            scores = [levels[int(v[4] % 6)] for v in r]
        else:
            scores = [float(int(v[4] % 1_000_003) / 1_000_003) for v in r]
        threshold = thresholds[case % len(thresholds)]
        keep = np.asarray(
            cv2.dnn.NMSBoxes(boxes, scores, 0.0, threshold)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]
        ).reshape(-1)
        cases.append(
            {
                "boxes": boxes,
                "scores": scores,
                "threshold": threshold,
                "keep": [int(i) for i in keep],
            }
        )
    return cases


def hsv_exhaustive_sha256() -> str:
    """SHA-256 of cv2 BGR2HSV over all 2**24 colours, B-major then G then R."""
    p = np.arange(1 << 24, dtype=np.uint32)
    bgr = np.stack([(p >> 16) & 255, (p >> 8) & 255, p & 255], axis=-1)
    image = bgr.astype(np.uint8).reshape(4096, 4096, 3)
    return sha256(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))


def build_fixtures() -> dict[str, object]:
    masks: list[MaskExpectation] = []
    for case in range(400):
        r = _stream(10_000 + case, 7, 6).astype(np.int64)
        masks.append(
            _mask_expectation(
                seed=10_000 + case,
                height=int(3 + r[0] % 62),
                width=int(3 + r[1] % 62),
                block=int(1 + r[2] % 6),
                density=int(r[3] % 1000),
                flip=int(r[4] % 200),
            )
        )
    # Large masks exercise OpenCV's parallel labelling path.
    for case, (h, w) in enumerate(((480, 640), (720, 1280), (241, 333))):
        masks.append(_mask_expectation(20_000 + case, h, w, 3, 450, 40))

    frames: list[FrameExpectation] = []
    for case in range(120):
        r = _stream(30_000 + case, 7, 3).astype(np.int64)
        frames.append(
            _frame_expectation(
                seed=30_000 + case,
                height=int(8 + r[0] % 120),
                width=int(8 + r[1] % 120),
                block=int(1 + r[2] % 24),
            )
        )
    frames.append(_frame_expectation(40_000, 540, 960, 16))

    return {
        "hsv_exhaustive_sha256": hsv_exhaustive_sha256(),
        "masks": masks,
        "frames": frames,
        "nms": _nms_expectations(),
    }


def render_fixtures() -> str:
    return json.dumps(build_fixtures(), indent=0, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(render_fixtures(), encoding="utf-8")

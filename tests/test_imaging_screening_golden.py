"""Golden tests pinning frame screening and sticker scoring (lx-imaging port).

They exercise only the public Python facade, so they hold for the cv2/numpy
bodies and for the native kernels that replace them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from lx_anonymizer.frame_cleaner.frame_screening import (
    OcrScreenReason,
    ScreenReference,
    is_inside_body,
    mucosa_fraction,
    overlay_changed,
    overlay_pixels,
    screen_frame,
)
from lx_anonymizer.frame_cleaner.sticker_detection import score_sticker, white_mask
from lx_anonymizer.utils.roi_normalization import NormalizedRoi
from tests.imaging_cv2_fixtures import frame_case

ASSETS = Path(__file__).parent / "assets"
IMAGE_ROI: NormalizedRoi = {"x": 550, "y": 0, "width": 1350, "height": 1080}
FULL_ROI: NormalizedRoi = {"x": 0, "y": 0, "width": 1920, "height": 1080}
CORNER_ROI: NormalizedRoi = {"x": 1700, "y": 900, "width": 500, "height": 500}
ROIS = {"image": IMAGE_ROI, "full": FULL_ROI, "corner": CORNER_ROI}


def _sha(array: npt.NDArray[np.generic]) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _real_frame(index: int) -> npt.NDArray[np.uint8]:
    frame = cv2.imread(str(ASSETS / f"frame{index}.jpg"))
    assert frame is not None
    return np.asarray(frame, dtype=np.uint8)


# (frame, roi) -> mucosa fraction, BGR (paper, print, roi px), gray (paper, print),
# overlay sha prefix. Recorded from the cv2 implementation.
REAL_FRAME_GOLDEN = [
    (
        1,
        "image",
        0.582599451303155,
        (465005, 0, 1458000),
        (492501, 0),
        "05f07f2e1bb14234",
    ),
    (
        1,
        "full",
        0.40978298611111114,
        (465005, 0, 2073600),
        (492501, 0),
        "e3b0c44298fc1c14",
    ),
    (1, "corner", 0.3141919191919192, (0, 0, 39600), (1860, 0), "c6bc71ae14d72a85"),
    (
        2,
        "image",
        0.8632174211248286,
        (59984, 0, 1458000),
        (104931, 0),
        "423db3e0328da0ad",
    ),
    (
        2,
        "full",
        0.6071011766975308,
        (59980, 0, 2073600),
        (104931, 0),
        "e3b0c44298fc1c14",
    ),
    (2, "corner", 0.31686868686868686, (0, 0, 39600), (0, 0), "1f599177823b5514"),
    (
        3,
        "image",
        0.05417969821673525,
        (57932, 0, 1458000),
        (64217, 0),
        "1740c7f46dc037dd",
    ),
    (
        3,
        "full",
        0.03821952160493827,
        (57932, 0, 2073600),
        (64217, 0),
        "e3b0c44298fc1c14",
    ),
    (3, "corner", 0.0, (1952, 0, 39600), (1495, 0), "3c219237dd3cee8d"),
    (
        4,
        "image",
        0.9052805212620028,
        (9211, 0, 1458000),
        (10422, 0),
        "be2605196dbc6d9b",
    ),
    (4, "full", 0.6501630015432098, (9211, 0, 2073600), (10422, 0), "e3b0c44298fc1c14"),
    (4, "corner", 0.2975, (44, 0, 39600), (35, 0), "1e37c51148e24cef"),
]
WHITE_MASK_GOLDEN = {
    1: "6e52ccde802fe7d0",
    2: "0e05b01f117e4ebc",
    3: "08e35a21b8cf0c2f",
    4: "0e44f256ae2b4beb",
}


@pytest.mark.parametrize(
    ("index", "roi_name", "fraction", "bgr_score", "gray_score", "overlay_sha"),
    REAL_FRAME_GOLDEN,
)
def test_real_frames_screening_and_sticker_golden(
    index: int,
    roi_name: str,
    fraction: float,
    bgr_score: tuple[int, int, int],
    gray_score: tuple[int, int],
    overlay_sha: str,
) -> None:
    frame = _real_frame(index)
    roi = ROIS[roi_name]
    assert mucosa_fraction(frame, roi) == fraction
    assert is_inside_body(frame, roi) is (fraction >= 0.4)
    assert _sha(overlay_pixels(frame, roi)) == overlay_sha
    score = score_sticker(frame, roi)
    assert (
        score.largest_region_pixels,
        score.print_pixels,
        score.roi_pixels,
    ) == bgr_score
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_result = score_sticker(gray, roi)
    assert (gray_result.largest_region_pixels, gray_result.print_pixels) == gray_score


@pytest.mark.parametrize(("index", "expected"), sorted(WHITE_MASK_GOLDEN.items()))
def test_real_frame_white_mask_golden(index: int, expected: str) -> None:
    mask = white_mask(_real_frame(index))
    assert mask.dtype == np.uint8
    assert _sha(mask) == expected


@pytest.mark.parametrize("seed", [30_001, 30_003, 30_006, 30_010, 30_027, 30_042])
def test_synthetic_frames_match_hsv_definition(seed: int) -> None:
    """Mucosa share equals the HSV rule applied to cv2's 8-bit HSV (hue 0..179)."""
    frame = frame_case(seed, 64, 80, 4)
    roi: NormalizedRoi = {"x": 3, "y": 5, "width": 60, "height": 40}
    hsv = cv2.cvtColor(frame[5:45, 3:63], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    expected = ((h <= 20) | (h >= 150)) & (s >= 70) & (v >= 40)
    assert (
        mucosa_fraction(frame, roi) == float(np.count_nonzero(expected)) / expected.size
    )


def test_non_contiguous_frames_match_contiguous_copies() -> None:
    wide = frame_case(30_003, 96, 192, 6)
    strided = wide[:, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    copy = np.ascontiguousarray(strided)
    roi: NormalizedRoi = {"x": 0, "y": 0, "width": 96, "height": 96}
    assert score_sticker(strided, roi) == score_sticker(copy, roi)
    assert mucosa_fraction(strided, roi) == mucosa_fraction(copy, roi)
    assert np.array_equal(white_mask(strided), white_mask(copy))
    small: NormalizedRoi = {"x": 10, "y": 10, "width": 20, "height": 20}
    assert np.array_equal(overlay_pixels(strided, small), overlay_pixels(copy, small))


def _mucosa(shape: tuple[int, int] = (16, 16)) -> npt.NDArray[np.uint8]:
    frame = np.zeros((*shape, 3), dtype=np.uint8)
    frame[:] = (40, 50, 190)
    return frame


SCREEN_ROI: NormalizedRoi = {"x": 4, "y": 4, "width": 8, "height": 8}


def _reference(frame: npt.NDArray[np.uint8], since: int) -> ScreenReference:
    return ScreenReference(
        frame_shape=frame.shape,
        overlay_pixels=overlay_pixels(frame, SCREEN_ROI),
        frames_since_ocr=since,
    )


def _changed_overlay(count: int) -> npt.NDArray[np.uint8]:
    frame = _mucosa()
    # +65 in red on the first rows, all outside the ROI.
    frame.reshape(-1, 3)[:count] = (40, 50, 255)
    return frame


@pytest.mark.parametrize(
    ("frame", "sticker", "since", "max_reuse", "reason", "clean_inside"),
    [
        (_mucosa(), True, 0, 5, OcrScreenReason.STICKER, False),
        (
            np.zeros((16, 16, 3), np.uint8),
            False,
            0,
            5,
            OcrScreenReason.OUTSIDE_BODY,
            False,
        ),
        (_mucosa(), False, None, 5, OcrScreenReason.NO_REFERENCE, True),
        (_mucosa(), False, 4, 5, OcrScreenReason.ANCHOR_INTERVAL, True),
        (_mucosa(), False, 0, 1, OcrScreenReason.ANCHOR_INTERVAL, True),
        (_changed_overlay(16), False, 0, 5, OcrScreenReason.REUSED, True),
        (_mucosa(), False, 0, 5, OcrScreenReason.REUSED, True),
    ],
)
def test_screen_frame_reasons(
    frame: npt.NDArray[np.uint8],
    sticker: bool,
    since: int | None,
    max_reuse: int,
    reason: OcrScreenReason,
    clean_inside: bool,
) -> None:
    reference = None if since is None else _reference(frame, since)
    decision = screen_frame(
        frame,
        SCREEN_ROI,
        sticker_detected=sticker,
        reference=reference,
        max_reuse_frames=max_reuse,
    )
    assert decision.reason is reason
    assert decision.clean_inside is clean_inside
    assert decision.requires_ocr is (reason is not OcrScreenReason.REUSED)
    assert decision.overlay_pixels.shape == (16 * 16 - 64, 3)
    assert decision.overlay_pixels.dtype == np.uint8


@pytest.mark.parametrize(("changed", "expected"), [(16, False), (17, True)])
def test_overlay_change_against_previous_frame(changed: int, expected: bool) -> None:
    reference = _reference(_mucosa(), 0)
    decision = screen_frame(
        _changed_overlay(changed),
        SCREEN_ROI,
        sticker_detected=False,
        reference=reference,
        max_reuse_frames=5,
    )
    assert (decision.reason is OcrScreenReason.OVERLAY_CHANGED) is expected
    assert (
        overlay_changed(reference.overlay_pixels, decision.overlay_pixels) is expected
    )


def test_overlay_changed_on_shape_mismatch_and_delta_boundary() -> None:
    a = np.zeros((20, 3), np.uint8)
    assert overlay_changed(a, np.zeros((19, 3), np.uint8)) is True
    b = a.copy()
    b[:17, 1] = 40  # delta 40 is not "strongly changed"
    assert overlay_changed(a, b) is False
    b[:17, 1] = 41
    assert overlay_changed(a, b) is True


def test_screen_frame_detects_resolution_change() -> None:
    small = _mucosa((16, 16))
    reference = ScreenReference(
        frame_shape=(16, 17, 3),
        overlay_pixels=overlay_pixels(small, SCREEN_ROI),
        frames_since_ocr=0,
    )
    decision = screen_frame(
        small,
        SCREEN_ROI,
        sticker_detected=False,
        reference=reference,
        max_reuse_frames=5,
    )
    assert decision.reason is OcrScreenReason.OVERLAY_CHANGED


@pytest.mark.parametrize(
    ("frame", "roi"),
    [
        (np.zeros((16, 16, 3), np.float32), SCREEN_ROI),
        (np.zeros((16, 16, 3), np.uint16), SCREEN_ROI),
        (np.zeros((16, 16, 4), np.uint8), SCREEN_ROI),
        (np.zeros((16, 16), np.uint8), SCREEN_ROI),
        (np.zeros((16,), np.uint8), SCREEN_ROI),
        (_mucosa(), {"x": 0, "y": 0, "width": 0, "height": 4}),
        (_mucosa(), {"x": 0, "y": 0, "width": 4, "height": -1}),
        (_mucosa(), {"x": -1, "y": 0, "width": 4, "height": 4}),
        (_mucosa(), {"x": 16, "y": 0, "width": 4, "height": 4}),
        (_mucosa(), {"x": 0, "y": 99, "width": 4, "height": 4}),
    ],
)
def test_screening_rejects_invalid_input(
    frame: npt.NDArray[np.generic], roi: NormalizedRoi
) -> None:
    with pytest.raises(ValueError):
        mucosa_fraction(frame, roi)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError):
        overlay_pixels(frame, roi)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError):
        screen_frame(
            frame,  # pyright: ignore[reportArgumentType]
            roi,
            sticker_detected=False,
            reference=None,
            max_reuse_frames=5,
        )


def test_screen_frame_rejects_non_positive_reuse_window() -> None:
    with pytest.raises(ValueError):
        screen_frame(
            _mucosa(),
            SCREEN_ROI,
            sticker_detected=False,
            reference=None,
            max_reuse_frames=0,
        )
    with pytest.raises(ValueError):
        ScreenReference(
            frame_shape=(16, 16, 3),
            overlay_pixels=np.zeros((1, 3), np.uint8),
            frames_since_ocr=-1,
        )


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((32, 32, 3), np.float32),
        np.zeros((32, 32, 3), np.int16),
        np.zeros((32, 32, 4), np.uint8),
        np.zeros((32, 32, 1), np.uint8),
        np.zeros((32,), np.uint8),
        np.zeros((2, 32, 32, 3), np.uint8),
    ],
)
def test_sticker_rejects_invalid_frames(frame: npt.NDArray[np.generic]) -> None:
    with pytest.raises(ValueError):
        white_mask(frame)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError):
        score_sticker(frame, {"x": 0, "y": 0, "width": 8, "height": 8})  # pyright: ignore[reportArgumentType]

"""Colour screening that decides when a decoded frame needs fresh full-frame OCR.

Every frame is screened; only screening decides whether the previous OCR result
is reused. Reuse requires positive evidence that nothing text-bearing changed:
the endoscope image shows mucosa (inside the body), no patient-data sticker is
visible, the overlay outside the endoscope image is unchanged against the last
OCR'd frame, and the anchor interval has not elapsed. Every uncertain or
unusual frame (outside the body, NBI or dark frames, stickers, overlay changes)
receives OCR. Misclassification therefore costs inference, never coverage.
"""

import json
import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np

from lx_anonymizer._native import native
from lx_anonymizer.utils.roi_normalization import NormalizedRoi

# OpenCV hue spans 0..179; mucosa is red/pink and wraps around 0.
MUCOSA_RED_HUE_MAX = 20
MUCOSA_RED_HUE_MIN_WRAP = 150
MUCOSA_MIN_SATURATION = 70
MUCOSA_MIN_VALUE = 40
INSIDE_MIN_MUCOSA_FRACTION = 0.4
# A changed overlay character spans far more than this many strongly changed
# pixels; compression noise on a static overlay stays well below the delta.
OVERLAY_PIXEL_DELTA = 40
OVERLAY_MAX_CHANGED_PIXELS = 16


class OcrScreenReason(str, Enum):
    """Why a frame received OCR, or that it reused the previous result."""

    STICKER = "sticker"
    OUTSIDE_BODY = "outside_body"
    NO_REFERENCE = "no_reference"
    ANCHOR_INTERVAL = "anchor_interval"
    OVERLAY_CHANGED = "overlay_changed"
    REUSED = "reused"


@dataclass(frozen=True)
class ScreenReference:
    """Overlay pixels of the last OCR'd clean inside-body frame."""

    frame_shape: tuple[int, ...]
    overlay_pixels: np.ndarray
    frames_since_ocr: int

    def __post_init__(self) -> None:
        if self.frames_since_ocr < 0:
            raise ValueError("Frames since OCR must be non-negative")


@dataclass(frozen=True)
class ScreenDecision:
    reason: OcrScreenReason
    clean_inside: bool
    overlay_pixels: np.ndarray

    @property
    def requires_ocr(self) -> bool:
        return self.reason is not OcrScreenReason.REUSED


def _roi_tuple(roi: NormalizedRoi) -> tuple[int, int, int, int]:
    return roi["x"], roi["y"], roi["width"], roi["height"]


def mucosa_fraction(frame: np.ndarray, roi: NormalizedRoi) -> float:
    return native.mucosa_fraction_native(frame, _roi_tuple(roi))


def is_inside_body(frame: np.ndarray, roi: NormalizedRoi) -> bool:
    return mucosa_fraction(frame, roi) >= INSIDE_MIN_MUCOSA_FRACTION


def overlay_pixels(frame: np.ndarray, roi: NormalizedRoi) -> np.ndarray:
    return native.overlay_pixels_native(frame, _roi_tuple(roi))


def overlay_changed(reference: np.ndarray, current: np.ndarray) -> bool:
    if reference.shape != current.shape:
        return True
    return native.overlay_changed_native(reference, current)


def screen_frame(
    frame: np.ndarray,
    roi: NormalizedRoi,
    *,
    sticker_detected: bool,
    reference: ScreenReference | None,
    max_reuse_frames: int,
) -> ScreenDecision:
    previous = (
        (reference.frame_shape, reference.overlay_pixels, reference.frames_since_ocr)
        if reference is not None
        else None
    )
    reason, inside, pixels = native.screen_frame_native(
        frame, _roi_tuple(roi), sticker_detected, previous, max_reuse_frames
    )
    return ScreenDecision(OcrScreenReason(reason), inside, pixels)


def emit_screening_disabled(logger: logging.Logger) -> None:
    """Named fail-closed path: without an endoscope image ROI, OCR every frame."""
    logger.warning(
        json.dumps(
            {
                "event": "frame_analysis.ocr_screening_disabled",
                "reason": "missing_endoscope_image_roi",
                "fallback": "ocr_every_frame",
            }
        )
    )

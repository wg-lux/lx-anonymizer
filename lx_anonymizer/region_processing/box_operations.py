"""
Box Operations

Pixel-corner box geometry ``(x1, y1, x2, y2)``. Everything except
``fill_boxes`` (ported in a later phase) and ``make_box_from_name`` (OpenCV
font metrics) is a thin facade over the native extension, which validates its
input and raises ``NativeValidationError`` (a ``ValueError``) on violations.
"""

from collections.abc import Sequence
from typing import Optional

import cv2

from lx_anonymizer._native import native
from lx_anonymizer.runtime_types import (
    Box as Box,
)
from lx_anonymizer.runtime_types import (
    ImageArray as ImageArray,
)
from lx_anonymizer.runtime_types import (
    OcrResult as OcrResult,
)
from lx_anonymizer.runtime_types import (
    PixelArray as PixelArray,
)
from lx_anonymizer.setup.custom_logger import get_logger

logger = get_logger(__name__)


def fill_boxes(
    image: PixelArray,
    boxes: Sequence[Box],
    *,
    fill_value: int | float = 0,
) -> PixelArray:
    """Return a copy with each ``(x1, y1, x2, y2)`` region filled.

    Two-dimensional grayscale arrays and channel-last color arrays are
    supported. Coordinates are clipped to the image boundary; malformed or
    wholly out-of-bounds boxes fail loudly.
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or channel-last 3D, got {image.shape}")
    height, width = int(image.shape[0]), int(image.shape[1])
    if height < 1 or width < 1:
        raise ValueError("image dimensions must be positive")

    filled = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"invalid box: {box}")
        clipped_x1 = max(0, x1)
        clipped_y1 = max(0, y1)
        clipped_x2 = min(width, x2)
        clipped_y2 = min(height, y2)
        if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
            raise ValueError(f"box is outside image bounds: {box}")
        filled[clipped_y1:clipped_y2, clipped_x1:clipped_x2, ...] = fill_value
    return filled


def filter_empty_boxes(
    ocr_results: list[OcrResult], min_text_len: int = 2
) -> list[OcrResult]:
    """Return entries whose stripped text has at least ``min_text_len`` chars."""
    return native.filter_empty_boxes_native(ocr_results, min_text_len)


def get_dominant_color(
    image: ImageArray, box: Optional[Box] = None
) -> tuple[int, int, int]:
    """Mean colour of ``box`` (clamped to the image) or of the whole image.

    ``image`` must be a C-contiguous uint8 ``H x W x C`` array with ``C >= 3``.
    Other arrays and boxes that select no pixels raise ``NativeValidationError``.
    """
    return native.get_dominant_color_native(image, box)


def make_box_from_name(image: ImageArray, name: str, padding: int = 2) -> Box:
    """
    Create a bounding box around the given name based on font size.
    """
    # Get the text size of the name
    size_result = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
    text_w, text_h = size_result[0]

    start_x = max(0, text_w - padding)
    start_y = max(0, text_h - padding)
    end_x = min(image.shape[1], text_w + padding)
    end_y = min(image.shape[0], text_h + padding)

    logger.debug(
        "Created bounding box for name '%s': (%s, %s, %s, %s)",
        name,
        start_x,
        start_y,
        end_x,
        end_y,
    )
    return (start_x, start_y, end_x, end_y)


def make_box_from_device_list(x: int, y: int, w: int, h: int) -> Box:
    """Convert ``(x, y, w, h)`` into ``(x, y, x + w, y + h)``; ``w, h >= 0``."""
    return native.make_box_from_device_list_native(x, y, w, h)


def extend_boxes_if_needed(
    image: ImageArray,
    boxes: list[Box],
    extension_margin: int = 10,
    color_threshold: int = 30,
) -> list[Box]:
    """Grow boxes towards sides whose neighbouring colour differs significantly."""
    return native.extend_boxes_if_needed_native(
        image, boxes, extension_margin, float(color_threshold)
    )


def find_or_create_close_box(
    phrase_box: Box, boxes: list[Box], image_width: int, min_offset: int = 20
) -> Box:
    """Return a same-line box right of ``phrase_box`` or create one there."""
    return native.find_or_create_close_box_native(
        phrase_box, boxes, image_width, min_offset
    )


def combine_boxes(
    text_with_boxes: list[OcrResult], y_tolerance: int = 10
) -> list[OcrResult]:
    """Merge boxes on the same line that are horizontally close."""
    return native.combine_boxes_native(text_with_boxes, y_tolerance)


def close_to_box(name_box: Box, phrase_box: Box) -> bool:
    """Check whether two boxes' top-left corners are within 10 px."""
    return native.close_to_box_native(name_box, phrase_box)

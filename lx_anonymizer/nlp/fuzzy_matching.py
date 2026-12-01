from collections.abc import Sequence
from os import PathLike
from typing import Optional, cast

import cv2
import numpy as np

from lx_anonymizer._native import native
from lx_anonymizer.runtime_types import Box as Box
from lx_anonymizer.setup.custom_logger import get_logger

logger = get_logger(__name__)


def fuzzy_match_snippet(
    snippet_text: str, candidates: Sequence[str], threshold: float = 0.7
) -> tuple[Optional[str], float]:
    """
    Find the best Jaro-Winkler match for ``snippet_text`` among ``candidates``.

    Returns ``(best_match, best_ratio)``; ``best_match`` is ``None`` when
    ``best_ratio < threshold``. Ties keep the earliest candidate. A threshold
    outside ``[0, 1]`` raises ``NativeValidationError`` (a ``ValueError``).
    """
    logger.debug("Fuzzy matching snippet against %d candidates", len(candidates))
    return native.fuzzy_match_best(snippet_text, list(candidates), threshold)


def correct_box_for_new_text(
    image_path: str | PathLike[str],
    snippet_box: Box,
    old_text: str,
    new_text: str,
    extension_margin: int = 15,
    font_face: int = cv2.FONT_HERSHEY_SIMPLEX,
    font_scale: float = 1.0,
    font_thickness: int = 2,
) -> Box:
    """
    If the new (corrected) text is significantly longer than the old text,
    expand the bounding box accordingly. Uses some of the box_operations helpers.
    """
    image = cast(Optional[np.ndarray], cv2.imread(str(image_path)))
    if image is None:
        raise ValueError(f"Could not read image for box correction: {image_path}")

    # Calculate the text size of the old and new text
    old_size = cv2.getTextSize(old_text, font_face, font_scale, font_thickness)[0]
    new_size = cv2.getTextSize(new_text, font_face, font_scale, font_thickness)[0]

    (startX, startY, endX, endY) = snippet_box
    old_width = old_size[0]
    new_width = new_size[0]

    # If the new text is significantly wider, expand the box horizontally
    delta = new_width - old_width
    if delta > 0:
        # Add margin to the right side of the box
        endX += delta + extension_margin
        if endX > image.shape[1]:  # clamp to image boundaries
            endX = image.shape[1]

    # Optionally, you could adjust height if needed
    # For instance, if new text has more lines, etc.

    # Return the new bounding box
    return (startX, startY, endX, endY)

"""ROI expansion facade; the native extension is the single implementation."""

from lx_anonymizer._native import native
from lx_anonymizer.runtime_types import Box


def expand_roi(
    startX: int,
    startY: int,
    endX: int,
    endY: int,
    expansion: int,
    image_shape: tuple[int, int, int] | tuple[int, int],
) -> Box:
    """
    Expand the ROI by ``expansion`` pixels on every side, clamped to the image.

    ``image_shape`` is a NumPy shape ``(height, width[, channels])``. An inverted
    ROI, a negative expansion or negative image dimensions raise
    ``NativeValidationError`` (a ``ValueError``).
    """
    return native.expand_roi(
        startX, startY, endX, endY, expansion, image_shape[0], image_shape[1]
    )

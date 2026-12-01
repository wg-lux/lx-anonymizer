from typing import TypedDict
from collections.abc import Mapping

from lx_anonymizer._native import native

from lx_anonymizer.setup.custom_logger import get_logger

logger = get_logger(__name__)


class NormalizedRoi(TypedDict):
    x: int
    y: int
    width: int
    height: int


def normalize_roi_keys(roi: Mapping[str, object] | None) -> NormalizedRoi | None:
    """Resolve ROI aliases and coerce coordinates once at the native boundary."""
    normalized = native.normalize_roi_native(list(roi.items()) if roi else [])
    if isinstance(normalized, str):
        match normalized:
            case "empty":
                logger.warning("ROI normalization skipped: input is not a mapping")
            case "missing":
                logger.warning("ROI normalization failed: missing required ROI keys")
            case "invalid":
                logger.warning("ROI normalization failed validation")
        return None
    x, y, width, height = normalized
    return {"x": x, "y": y, "width": width, "height": height}

"""Colour-based detection of paper stickers inside the endoscope image area.

Patient-data stickers held into the endoscope view are bright and nearly
unsaturated, while mucosa is strongly saturated red/pink. Specular highlights
are also white but small and scattered, so the score is the largest connected
white region rather than a raw pixel count.

Overexposure glare and pale NBI tissue can form large white regions too, but
they are smooth. A sticker additionally needs dark print enclosed by the paper.
"""

from dataclasses import dataclass

import numpy as np

from lx_anonymizer._native import native
from lx_anonymizer.utils.roi_normalization import NormalizedRoi

WHITE_MIN_VALUE = 180
WHITE_MAX_SATURATION = 60
STICKER_MIN_ROI_FRACTION = 0.05
# Print is darker than this share of the paper's median brightness.
PRINT_MAX_RELATIVE_VALUE = 0.6
STICKER_MIN_PRINT_FRACTION = 0.01


@dataclass(frozen=True)
class StickerScore:
    largest_region_pixels: int
    print_pixels: int
    roi_pixels: int

    def __post_init__(self) -> None:
        if self.roi_pixels <= 0:
            raise ValueError(f"ROI must contain pixels, got {self.roi_pixels}")
        if self.largest_region_pixels < 0 or self.print_pixels < 0:
            raise ValueError("Region and print pixel counts must be non-negative")
        if self.largest_region_pixels + self.print_pixels > self.roi_pixels:
            raise ValueError(
                f"Region of {self.largest_region_pixels} + {self.print_pixels} "
                f"pixels does not fit a {self.roi_pixels}-pixel ROI"
            )

    @property
    def region_fraction(self) -> float:
        return self.largest_region_pixels / self.roi_pixels

    @property
    def print_fraction(self) -> float:
        """Share of the paper outline covered by enclosed dark print."""
        outline = self.largest_region_pixels + self.print_pixels
        return self.print_pixels / outline if outline else 0.0

    @property
    def detected(self) -> bool:
        return (
            self.region_fraction >= STICKER_MIN_ROI_FRACTION
            and self.print_fraction >= STICKER_MIN_PRINT_FRACTION
        )

    @property
    def ranking_pixels(self) -> int:
        """Paper area of a detected sticker; 0 so glare never outranks a sticker."""
        return self.largest_region_pixels if self.detected else 0


def white_mask(frame: np.ndarray) -> np.ndarray:
    """Bright, low-saturation pixels of a BGR or grayscale uint8 image."""
    return native.white_mask_native(frame)


def score_sticker(frame: np.ndarray, roi: NormalizedRoi) -> StickerScore:
    """Score the largest white region inside the clipped endoscope ROI."""
    return StickerScore(
        *native.score_sticker_native(
            frame, (roi["x"], roi["y"], roi["width"], roi["height"])
        )
    )

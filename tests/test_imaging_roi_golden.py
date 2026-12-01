"""Golden tests pinning ROI normalization (lx-imaging port of roi_normalization)."""

from __future__ import annotations

import numpy as np
import pytest

from lx_anonymizer.utils.roi_normalization import NormalizedRoi, normalize_roi_keys

BASE: dict[str, object] = {"x": 1, "y": 2, "width": 3, "height": 4}


def _with(**overrides: object) -> dict[str, object]:
    return {**BASE, **overrides}


@pytest.mark.parametrize(
    ("roi", "expected"),
    [
        (BASE, {"x": 1, "y": 2, "width": 3, "height": 4}),
        (_with(x=0, y=0), {"x": 0, "y": 0, "width": 3, "height": 4}),
        (_with(width=0, height=0), {"x": 1, "y": 2, "width": 0, "height": 0}),
        (_with(x="10"), {"x": 10, "y": 2, "width": 3, "height": 4}),
        (_with(x=" +7 "), {"x": 7, "y": 2, "width": 3, "height": 4}),
        (_with(x="1_000"), {"x": 1000, "y": 2, "width": 3, "height": 4}),
        (_with(x="　 5\t"), {"x": 5, "y": 2, "width": 3, "height": 4}),
        (_with(x="٣"), {"x": 3, "y": 2, "width": 3, "height": 4}),
        (_with(x="１２"), {"x": 12, "y": 2, "width": 3, "height": 4}),
        (_with(x="-0"), {"x": 0, "y": 2, "width": 3, "height": 4}),
        (_with(x=20.0), {"x": 20, "y": 2, "width": 3, "height": 4}),
        (_with(x=np.float64(6.0)), {"x": 6, "y": 2, "width": 3, "height": 4}),
        (_with(x=2**40), {"x": 2**40, "y": 2, "width": 3, "height": 4}),
        # Aliases, in priority order; None falls through to the next alias.
        (
            {
                "endoscope_image_x": 1,
                "endoscope_type_y": 2,
                "first_name_width": 3,
                "endoscope_image_height": 4,
            },
            {"x": 1, "y": 2, "width": 3, "height": 4},
        ),
        (
            {**BASE, "x": None, "endoscope_image_x": None, "endoscope_type_x": 9},
            {"x": 9, "y": 2, "width": 3, "height": 4},
        ),
        (
            {**BASE, "endoscope_image_x": 99},
            {"x": 1, "y": 2, "width": 3, "height": 4},
        ),
        # Unknown keys are ignored.
        ({**BASE, "extra": "ignored"}, {"x": 1, "y": 2, "width": 3, "height": 4}),
    ],
)
def test_normalize_roi_keys_valid(
    roi: dict[str, object], expected: NormalizedRoi
) -> None:
    result = normalize_roi_keys(roi)
    assert result == expected
    assert result is not None
    assert all(type(value) is int for value in result.values())


@pytest.mark.parametrize(
    "roi",
    [
        None,
        {},
        {"x": 1, "y": 2, "width": 3},
        {"x": None, "y": 2, "width": 3, "height": 4},
        _with(x=True),
        _with(x=False),
        _with(x=-1),
        _with(height=-5),
        _with(x="-1"),
        _with(x=1.5),
        _with(x=float("nan")),
        _with(x=float("inf")),
        _with(x=""),
        _with(x="   "),
        _with(x="1.0"),
        _with(x="0x10"),
        _with(x="_1"),
        _with(x="1__0"),
        _with(x="1_"),
        _with(x="1 2"),
        _with(x=["bad"]),
        _with(x={"v": 1}),
        _with(x=b"1"),
        _with(x=np.int64(3)),
        _with(x=np.uint8(3)),
    ],
)
def test_normalize_roi_keys_invalid_returns_none(roi: dict[str, object] | None) -> None:
    assert normalize_roi_keys(roi) is None

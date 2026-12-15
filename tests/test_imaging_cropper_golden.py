"""Golden tests for SensitiveRegionCropper geometry and the legacy blur."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from lx_anonymizer.anonymization.sensitive_region_cropper import SensitiveRegionCropper
from lx_anonymizer.runtime_types import Box


def _cropper(merge_distance: int = 50) -> SensitiveRegionCropper:
    cropper = SensitiveRegionCropper.__new__(SensitiveRegionCropper)
    cropper.margin = 20
    cropper.min_region_size = (100, 30)
    cropper.merge_distance = merge_distance
    return cropper


@pytest.mark.parametrize(
    ("boxes", "expected"),
    [
        ([], (0, 0, 0, 0)),
        ([(5, 5, 10, 10)], (5, 5, 10, 10)),
        ([(5, 5, 10, 10), (0, 7, 8, 20)], (0, 5, 10, 20)),
        ([(-3, 4, -1, 9), (2, -2, 3, 1)], (-3, -2, 3, 9)),
    ],
)
def test_enclosing_box(boxes: list[Box], expected: Box) -> None:
    assert _cropper()._enclosing_box(boxes) == expected  # pyright: ignore[reportPrivateUsage]
    assert _cropper()._enclosing_box(iter(boxes)) == expected  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("boxes", "expected"),
    [
        ([], (0, 0, 0, 0)),
        ([(5, 5, 10, 10), (0, 7, 8, 20)], (0, 5, 15, 27)),
    ],
)
def test_create_bounding_box_xywh(boxes: list[Box], expected: Box) -> None:
    assert _cropper()._create_bounding_box(boxes) == expected  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("boxes", "axis", "gap", "merge_distance", "max_depth", "expected"),
    [
        ([], "x", None, 50, 10, []),
        ([(1, 2, 3, 4)], "x", None, 50, 10, [(1, 2, 3, 4)]),
        (
            [(0, 0, 10, 10), (100, 0, 110, 10), (12, 0, 20, 10)],
            "x",
            None,
            50,
            10,
            [(0, 0, 20, 10), (100, 0, 110, 10)],
        ),
        (
            [(0, 0, 10, 10), (0, 100, 10, 110)],
            "x",
            None,
            50,
            10,
            [(0, 0, 10, 10), (0, 100, 10, 110)],
        ),
        (
            [(0, 0, 10, 10), (0, 100, 10, 110)],
            "y",
            None,
            50,
            10,
            [(0, 0, 10, 10), (0, 100, 10, 110)],
        ),
        ([(0, 0, 10, 10), (30, 0, 40, 10)], "x", None, 50, 10, [(0, 0, 40, 10)]),
        (
            [(0, 0, 10, 10), (30, 0, 40, 10)],
            "x",
            None,
            10,
            10,
            [(0, 0, 10, 10), (30, 0, 40, 10)],
        ),
        ([(0, 0, 10, 10), (30, 0, 40, 10)], "x", 25, 10, 10, [(0, 0, 40, 10)]),
        ([(0, 0, 10, 10), (30, 0, 40, 10)], "x", None, 10, 0, [(0, 0, 40, 10)]),
        (
            [
                (0, 0, 10, 10),
                (100, 0, 110, 10),
                (0, 100, 10, 110),
                (100, 100, 110, 110),
            ],
            "x",
            None,
            50,
            10,
            [
                (0, 0, 10, 10),
                (0, 100, 10, 110),
                (100, 0, 110, 10),
                (100, 100, 110, 110),
            ],
        ),
        (
            [(5, 0, 9, 4), (5, 0, 9, 4), (60, 60, 70, 70)],
            "y",
            8,
            50,
            10,
            [(5, 0, 9, 4), (60, 60, 70, 70)],
        ),
    ],
)
def test_create_bounding_boxes_recursive(
    boxes: list[Box],
    axis: str,
    gap: int | None,
    merge_distance: int,
    max_depth: int,
    expected: list[Box],
) -> None:
    result = _cropper(merge_distance)._create_bounding_boxes_recursive(  # pyright: ignore[reportPrivateUsage]
        boxes, axis=axis, gap_threshold=gap, max_depth=max_depth
    )
    assert result == expected


@pytest.mark.parametrize(
    ("regions", "distance", "expected"),
    [
        ([], 5, []),
        (
            [(200, 200, 210, 210), (0, 0, 10, 10), (20, 0, 30, 10)],
            5,
            [(0, 0, 30, 10), (200, 200, 210, 210)],
        ),
        (
            [(0, 0, 10, 10), (100, 100, 110, 110)],
            5,
            [(0, 0, 10, 10), (100, 100, 110, 110)],
        ),
        ([(0, 0, 10, 10), (100, 8, 110, 20)], 5, [(0, 0, 110, 20)]),
        ([(0, 0, 10, 10), (16, 100, 20, 110)], 5, [(0, 0, 10, 10), (16, 100, 20, 110)]),
        ([(0, 0, 10, 10), (15, 100, 20, 110)], 5, [(0, 0, 20, 110)]),
    ],
)
def test_merge_nearby_regions(
    regions: list[Box], distance: int, expected: list[Box]
) -> None:
    assert _cropper(distance)._merge_nearby_regions(regions) == expected  # pyright: ignore[reportPrivateUsage]


WORDS: list[tuple[str, Box]] = [
    ("Patient:", (0, 0, 1, 1)),
    ("MAX", (1, 0, 2, 1)),
    ("Müller", (2, 0, 3, 1)),
    ("geb.", (3, 0, 4, 1)),
    ("max", (4, 0, 5, 1)),
    ("ΣΟΦΟΣ", (5, 0, 6, 1)),
]


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("max MÜLLER", [(1, 0, 2, 1), (2, 0, 3, 1)]),
        ("Müller Max", [(1, 0, 2, 1)]),
        ("a b c max", [(1, 0, 2, 1), (4, 0, 5, 1)]),
        ("geb. x y z", [(3, 0, 4, 1)]),
        ("σοφος", [(5, 0, 6, 1)]),
        ("", []),
        ("   ", []),
        ("unknown", []),
        ("max\u001fmüller", [(1, 0, 2, 1), (2, 0, 3, 1)]),
    ],
)
def test_find_word_boxes_for_text_span(target: str, expected: list[Box]) -> None:
    assert _cropper()._find_word_boxes_for_text_span(target, WORDS) == expected  # pyright: ignore[reportPrivateUsage]


def test_blur_function_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the legacy blur; it stays Python (cv2.GaussianBlur is not ported)."""
    from lx_anonymizer.anonymization import blur

    def blur_directory(_base: object) -> str:
        return str(tmp_path)

    monkeypatch.setattr(blur, "create_blur_directory", blur_directory)
    image = (np.arange(80 * 120 * 3) % 251).astype(np.uint8).reshape(80, 120, 3)
    source = tmp_path / "source.png"
    cv2.imwrite(str(source), image)
    out = blur.blur_function(source, (30, 20, 70, 50), background_color=(10, 20, 30))
    result = cv2.imread(str(out))
    assert result is not None
    assert np.array_equal(result[:15], image[:15])
    assert hashlib.sha256(result.tobytes()).hexdigest() == BLUR_SHA256


BLUR_SHA256 = "3323ea05cd441e21a55744bf7bc64c1778a6880ed309eadcffb764b5b4f00b06"

"""Golden and invariant tests for the native box geometry behind box_operations.

Expected values for valid input were captured from the removed pure-Python
fallback bodies in ``region_processing.box_operations`` and the two former
``expand_roi`` implementations. Invalid input now raises
``NativeValidationError`` (a ``ValueError`` subclass) instead of producing a
silent default.
"""

import numpy as np
import numpy.typing as npt
import pytest

from lx_anonymizer import _lx_anonymizer_native as native
from lx_anonymizer.ocr import ocr_preprocessing
from lx_anonymizer.region_processing import box_operations as box_ops
from lx_anonymizer.region_processing import region_detector
from lx_anonymizer.runtime_types import Box, OcrResult

NativeValidationError = native.NativeValidationError


def test_native_validation_error_is_a_value_error() -> None:
    assert issubclass(native.NativeValidationError, ValueError)
    assert issubclass(native.NativeInvariantError, RuntimeError)
    for error in (
        native.NativeIntegrityError,
        native.NativeProcessError,
        native.NativeTimelineError,
    ):
        assert issubclass(error, RuntimeError)
        assert not issubclass(error, ValueError)


# ---------------------------------------------------------------- filter_empty_boxes


@pytest.mark.parametrize(
    ("results", "min_text_len", "expected"),
    [
        (
            [("A", (0, 0, 5, 5)), ("BB", (6, 0, 10, 5)), ("CC", (0, 20, 5, 25))],
            2,
            [("BB", (6, 0, 10, 5)), ("CC", (0, 20, 5, 25))],
        ),
        ([(" A ", (0, 0, 1, 1)), ("ÄÖ", (1, 1, 2, 2))], 2, [("ÄÖ", (1, 1, 2, 2))]),
        # Python str.strip removes U+001C..U+001F.
        ([("\x1cA\x1f", (0, 0, 1, 1))], 2, []),
        ([("", (0, 0, 1, 1))], 0, [("", (0, 0, 1, 1))]),
        ([], 2, []),
    ],
)
def test_filter_empty_boxes(
    results: list[OcrResult], min_text_len: int, expected: list[OcrResult]
) -> None:
    assert box_ops.filter_empty_boxes(results, min_text_len) == expected


def test_filter_empty_boxes_rejects_negative_min_len() -> None:
    with pytest.raises(NativeValidationError):
        box_ops.filter_empty_boxes([("A", (0, 0, 1, 1))], -1)


# --------------------------------------------------------------------- combine_boxes


@pytest.mark.parametrize(
    ("items", "y_tolerance", "expected"),
    [
        (
            [
                ("left", (0, 10, 10, 20)),
                ("right", (15, 10, 25, 20)),
                ("next", (0, 30, 5, 35)),
            ],
            10,
            [("left right", (0, 10, 25, 20)), ("next", (0, 30, 5, 35))],
        ),
        (
            [("one", (0, 10, 10, 20)), ("two", (15, 14, 25, 24))],
            10,
            [("one two", (0, 10, 25, 24))],
        ),
        # Sorted by (y1, x1) before merging; the gap rule is ``c_x1 - l_x2 <= 10``.
        (
            [("b", (40, 0, 50, 5)), ("a", (0, 0, 10, 5))],
            10,
            [("a", (0, 0, 10, 5)), ("b", (40, 0, 50, 5))],
        ),
        (
            [("a", (0, 0, 10, 5)), ("b", (20, 0, 30, 5)), ("c", (40, 0, 50, 5))],
            10,
            [("a b c", (0, 0, 50, 5))],
        ),
        (
            [("a", (0, 0, 10, 5)), ("b", (5, 20, 15, 25))],
            0,
            [
                ("a", (0, 0, 10, 5)),
                ("b", (5, 20, 15, 25)),
            ],
        ),
        ([], 10, []),
    ],
)
def test_combine_boxes(
    items: list[OcrResult], y_tolerance: int, expected: list[OcrResult]
) -> None:
    assert box_ops.combine_boxes(items, y_tolerance) == expected


@pytest.mark.parametrize(
    "items",
    [
        [("bad", (10, 0, 5, 5))],
        [("bad", (0, 10, 5, 5))],
    ],
)
def test_combine_boxes_rejects_inverted_boxes(items: list[OcrResult]) -> None:
    with pytest.raises(NativeValidationError):
        box_ops.combine_boxes(items)


def test_combine_boxes_rejects_negative_tolerance() -> None:
    with pytest.raises(NativeValidationError):
        box_ops.combine_boxes([("a", (0, 0, 1, 1))], -1)


# ---------------------------------------------------------------------- close_to_box


@pytest.mark.parametrize(
    ("name_box", "phrase_box", "expected"),
    [
        ((10, 10, 20, 20), (15, 15, 30, 30), True),
        ((10, 10, 20, 20), (20, 20, 30, 30), True),
        ((10, 10, 20, 20), (21, 10, 30, 30), False),
        ((10, 10, 20, 20), (30, 30, 40, 40), False),
    ],
)
def test_close_to_box(name_box: Box, phrase_box: Box, expected: bool) -> None:
    assert box_ops.close_to_box(name_box, phrase_box) is expected


def test_close_to_box_rejects_inverted_box() -> None:
    with pytest.raises(NativeValidationError):
        box_ops.close_to_box((10, 10, 0, 20), (0, 0, 1, 1))


# --------------------------------------------------------- make_box_from_device_list


@pytest.mark.parametrize(
    ("x", "y", "w", "h", "expected"),
    [
        (1, 2, 3, 4, (1, 2, 4, 6)),
        (0, 0, 0, 0, (0, 0, 0, 0)),
        (-5, -5, 10, 10, (-5, -5, 5, 5)),
    ],
)
def test_make_box_from_device_list(
    x: int, y: int, w: int, h: int, expected: Box
) -> None:
    assert box_ops.make_box_from_device_list(x, y, w, h) == expected


@pytest.mark.parametrize(
    ("x", "y", "w", "h"),
    [(0, 0, -1, 1), (0, 0, 1, -1), (2**31 - 1, 0, 1, 1)],
)
def test_make_box_from_device_list_rejects_invalid_extent(
    x: int, y: int, w: int, h: int
) -> None:
    with pytest.raises(NativeValidationError):
        box_ops.make_box_from_device_list(x, y, w, h)


# ---------------------------------------------------------- find_or_create_close_box


@pytest.mark.parametrize(
    ("phrase_box", "boxes", "image_width", "min_offset", "expected"),
    [
        (
            (10, 10, 20, 20),
            [(50, 12, 60, 22), (80, 12, 90, 22)],
            120,
            20,
            (50, 12, 60, 22),
        ),
        ((90, 10, 100, 20), [], 110, 20, (100, 10, 110, 20)),
        # Same-line boxes that are too close are skipped; off-line boxes ignored.
        (
            (10, 10, 20, 20),
            [(30, 10, 40, 20), (60, 40, 70, 50)],
            200,
            20,
            (50, 10, 60, 20),
        ),
        (
            (10, 10, 20, 20),
            [(80, 12, 90, 22), (50, 12, 60, 22)],
            120,
            20,
            (50, 12, 60, 22),
        ),
    ],
)
def test_find_or_create_close_box(
    phrase_box: Box, boxes: list[Box], image_width: int, min_offset: int, expected: Box
) -> None:
    assert (
        box_ops.find_or_create_close_box(phrase_box, boxes, image_width, min_offset)
        == expected
    )


@pytest.mark.parametrize(
    ("phrase_box", "boxes", "image_width", "min_offset"),
    [
        ((20, 10, 10, 20), [], 100, 20),
        ((10, 10, 20, 20), [(5, 10, 1, 20)], 100, 20),
        ((10, 10, 20, 20), [], -1, 20),
        ((10, 10, 20, 20), [], 100, -1),
    ],
)
def test_find_or_create_close_box_rejects_invalid_input(
    phrase_box: Box, boxes: list[Box], image_width: int, min_offset: int
) -> None:
    with pytest.raises(NativeValidationError):
        box_ops.find_or_create_close_box(phrase_box, boxes, image_width, min_offset)


# ------------------------------------------------------------------ get_dominant_color


def _image(
    height: int, width: int, value: int = 10, channels: int = 3
) -> npt.NDArray[np.uint8]:
    return np.full((height, width, channels), value, dtype=np.uint8)


def test_get_dominant_color_whole_image_and_box_mean() -> None:
    image = _image(20, 20)
    image[0:10, 0:10] = (0, 100, 200)
    assert box_ops.get_dominant_color(image) == (7, 32, 57)
    assert box_ops.get_dominant_color(image, (0, 0, 10, 10)) == (0, 100, 200)
    # Boxes partially outside the image are clamped.
    assert box_ops.get_dominant_color(image, (-5, -5, 10, 10)) == (0, 100, 200)
    # Integer means truncate like the previous native implementation.
    two_pixels = np.array([[[0, 1, 2], [1, 2, 4]]], dtype=np.uint8)
    assert box_ops.get_dominant_color(two_pixels) == (0, 1, 3)


def test_get_dominant_color_uses_first_three_channels_of_rgba() -> None:
    image = _image(4, 4, value=50, channels=4)
    image[..., 3] = 255
    assert box_ops.get_dominant_color(image) == (50, 50, 50)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 1), dtype=np.uint8),
        np.zeros((4, 4, 2), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float32),
        np.zeros((4, 4, 3), dtype=np.uint16),
        np.zeros((4, 4, 3, 1), dtype=np.uint8),
        np.zeros((0, 4, 3), dtype=np.uint8),
        np.zeros((4, 8, 3), dtype=np.uint8)[:, ::2],
    ],
    ids=["2d", "1-channel", "2-channel", "float32", "uint16", "4d", "empty", "strided"],
)
def test_get_dominant_color_rejects_invalid_arrays(
    image: npt.NDArray[np.generic],
) -> None:
    with pytest.raises(NativeValidationError):
        box_ops.get_dominant_color(image)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "box",
    [(100, 100, 101, 101), (5, 5, 5, 9), (9, 5, 5, 9), (5, 9, 9, 5)],
    ids=["outside", "zero-width", "inverted-x", "inverted-y"],
)
def test_get_dominant_color_rejects_empty_or_inverted_region(box: Box) -> None:
    with pytest.raises(NativeValidationError):
        box_ops.get_dominant_color(_image(20, 20), box)


# -------------------------------------------------------------- extend_boxes_if_needed


def test_extend_boxes_if_needed_extends_towards_differing_neighbours() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[10:20, 20:40] = (100, 0, 0)  # above differs
    image[40:50, 20:40] = (100, 0, 0)  # below differs
    image[10:50, 10:20] = (100, 0, 0)  # left differs after the y extension
    # Right strip (40..50) stays black like the box itself.
    extended = box_ops.extend_boxes_if_needed(
        image, [(20, 20, 40, 40)], extension_margin=10, color_threshold=5
    )
    assert extended == [(10, 10, 40, 50)]


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        # Uniform image: nothing differs, nothing grows.
        ((20, 20, 40, 40), (20, 20, 40, 40)),
        # Margins that would reach the border are not applied.
        ((5, 5, 95, 95), (5, 5, 95, 95)),
    ],
)
def test_extend_boxes_if_needed_uniform_image(box: Box, expected: Box) -> None:
    image = _image(100, 100, value=7)
    assert box_ops.extend_boxes_if_needed(image, [box]) == [expected]


@pytest.mark.parametrize(
    ("boxes", "margin", "threshold"),
    [
        ([(40, 20, 20, 40)], 10, 30),
        ([(20, 20, 40, 40)], -1, 30),
        ([(20, 20, 40, 40)], 10, -1),
    ],
)
def test_extend_boxes_if_needed_rejects_invalid_input(
    boxes: list[Box], margin: int, threshold: int
) -> None:
    with pytest.raises(NativeValidationError):
        box_ops.extend_boxes_if_needed(_image(100, 100), boxes, margin, threshold)


def test_extend_boxes_if_needed_rejects_two_channel_image() -> None:
    with pytest.raises(NativeValidationError):
        box_ops.extend_boxes_if_needed(
            np.zeros((10, 10, 2), dtype=np.uint8), [(1, 1, 5, 5)]
        )


# -------------------------------------------------------------------------- expand_roi


@pytest.mark.parametrize(
    ("roi", "expansion", "shape", "expected"),
    [
        ((10, 10, 20, 20), 5, (100, 200, 3), (5, 5, 25, 25)),
        ((2, 3, 20, 20), 5, (100, 200), (0, 0, 25, 25)),
        ((180, 90, 199, 99), 5, (100, 200, 3), (175, 85, 200, 100)),
        ((10, 10, 20, 20), 0, (100, 200), (10, 10, 20, 20)),
        # Shape is (height, width): width bounds x, height bounds y.
        ((0, 0, 50, 50), 10, (30, 40), (0, 0, 40, 30)),
    ],
)
def test_expand_roi_clamps_to_image(
    roi: Box,
    expansion: int,
    shape: tuple[int, int] | tuple[int, int, int],
    expected: Box,
) -> None:
    start_x, start_y, end_x, end_y = roi
    assert (
        region_detector.expand_roi(start_x, start_y, end_x, end_y, expansion, shape)
        == expected
    )
    assert (
        native.expand_roi(start_x, start_y, end_x, end_y, expansion, shape[0], shape[1])
        == expected
    )


def test_ocr_preprocessing_uses_the_single_expand_roi() -> None:
    assert ocr_preprocessing.expand_roi is region_detector.expand_roi


@pytest.mark.parametrize(
    ("roi", "expansion", "shape"),
    [
        ((20, 10, 10, 20), 5, (100, 100)),
        ((10, 20, 20, 10), 5, (100, 100)),
        ((10, 10, 20, 20), -1, (100, 100)),
        ((10, 10, 20, 20), 5, (-1, 100)),
        ((10, 10, 20, 20), 5, (100, -1)),
    ],
)
def test_expand_roi_rejects_invalid_input(
    roi: Box, expansion: int, shape: tuple[int, int]
) -> None:
    start_x, start_y, end_x, end_y = roi
    with pytest.raises(NativeValidationError):
        region_detector.expand_roi(start_x, start_y, end_x, end_y, expansion, shape)


def test_make_box_from_name_native_is_removed() -> None:
    # The 20 px-per-character approximation diverged from cv2.getTextSize.
    assert "make_box_from_name_native" not in dir(native)
    image = _image(200, 400)
    box = box_ops.make_box_from_name(image, "Müller")
    assert box[0] < box[2] and box[1] < box[3]

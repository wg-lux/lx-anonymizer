"""Golden tests for detector post-processing ported to lx-imaging.

Covers EAST decode/NMS/clip/merge/sort, PHI detector rows/scores/boxes/NMS/
letterbox, and the FrameOCR ROI, crop and RapidOCR result parsing. Only the
existing Python entry points are exercised, so the tests hold before and after
the swap to native kernels.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from lx_anonymizer.ocr.ocr_frame import FrameOCR, RapidOCRMetrics
from lx_anonymizer.text_detection import east_text_detection as east
from lx_anonymizer.text_detection import phi_region_detector as phi
from lx_anonymizer.text_detection.east_text_detection import (
    Detection,
    clip_box_to_image,
    merge_close_detections,
    non_max_suppression_with_indices,
    sort_detections,
)

# ---------------------------------------------------------------- EAST helpers


@pytest.mark.parametrize(
    ("boxes", "probs", "thresh", "picked"),
    [
        (
            [[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]],
            [0.9, 0.8, 0.7],
            0.3,
            [0, 2],
        ),
        ([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], None, 0.3, [2, 1]),
        ([[0, 0, 10, 10], [5, 0, 15, 10]], [0.2, 0.6], 0.3, [1]),
        ([[0, 0, 10, 10], [5, 0, 15, 10]], [0.2, 0.6], 0.6, [1, 0]),
        ([[0, 0, 10, 10], [2, 0, 12, 10]], [0.2, 0.6], 0.6, [1]),
        ([[0, 0, 10, 10], [0, 0, 10, 10]], [0.5, 0.1], 0.99, [0]),
        ([[0, 0, 0, 0]], [0.5], 0.3, [0]),
        ([[5, 5, 1, 1], [0, 0, 10, 10]], [0.5, 0.4], 0.0, [0, 1]),
    ],
)
def test_east_nms_golden(
    boxes: list[list[int]], probs: list[float] | None, thresh: float, picked: list[int]
) -> None:
    array = np.array(boxes, dtype=np.int32)
    prob_array = None if probs is None else np.array(probs, dtype=np.float32)
    selected, indices = non_max_suppression_with_indices(array, prob_array, thresh)
    assert indices.tolist() == picked
    assert indices.dtype == np.int32
    assert selected.dtype == np.int32
    assert selected.tolist() == [boxes[i] for i in picked]


def test_east_nms_float_boxes_and_empty_input() -> None:
    boxes = np.array([[0.5, 0.5, 10.5, 10.5], [0.0, 0.0, 10.0, 10.0]], dtype=np.float64)
    selected, indices = non_max_suppression_with_indices(boxes, np.array([0.1, 0.9]))
    assert indices.tolist() == [1]
    assert selected.tolist() == [[0, 0, 10, 10]]
    empty, empty_idx = non_max_suppression_with_indices(np.empty((0, 4), np.int32))
    assert empty.shape == (0, 4) and empty_idx.shape == (0,)


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((-5, -5, 200, 50), (0, 0, 99, 50)),
        ((10, 10, 20, 20), (10, 10, 20, 20)),
        ((150, 0, 200, 50), None),
        ((10, 10, 10, 20), None),
        ((0, 99, 50, 120), None),
    ],
)
def test_clip_box_to_image(box: tuple[int, int, int, int], expected: object) -> None:
    assert clip_box_to_image(box, 100, 100) == expected


def _det(sx: int, sy: int, ex: int, ey: int, c: float = 0.5) -> Detection:
    return Detection(start_x=sx, start_y=sy, end_x=ex, end_y=ey, confidence=c)


def test_merge_and_sort_detections() -> None:
    merged = merge_close_detections(
        [_det(0, 0, 10, 5, 0.5), _det(15, 2, 30, 8, 0.9), _det(100, 50, 120, 60, 0.1)],
        horizontal_threshold=10,
        line_threshold=5,
    )
    assert merged == [_det(0, 0, 30, 8, 0.9), _det(100, 50, 120, 60, 0.1)]
    assert merge_close_detections([]) == []
    ordered = sort_detections(
        [_det(9, 15, 20, 20), _det(5, 5, 9, 9), _det(1, 0, 2, 2), _det(0, 25, 3, 30)],
        vertical_threshold=10,
    )
    # round(0.5) == 0, round(1.5) == 2, round(2.5) == 2 (ties to even).
    assert [d.start_x for d in ordered] == [1, 5, 0, 9]


class _FakeEastNet:
    def __init__(
        self, scores: npt.NDArray[np.float32], geometry: npt.NDArray[np.float32]
    ):
        self._outputs = (scores, geometry)

    def setInput(self, _blob: object) -> None:
        return None

    def forward(
        self, _names: object
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        return self._outputs


def _install_fake_east(
    monkeypatch: pytest.MonkeyPatch,
    model: Path,
    scores: npt.NDArray[np.float32],
    geometry: npt.NDArray[np.float32],
) -> None:
    def ensure(_path: object = None) -> Path:
        return model

    def read_net(_path: str) -> _FakeEastNet:
        return _FakeEastNet(scores, geometry)

    monkeypatch.setattr(east, "_ensure_east_model", ensure)
    monkeypatch.setattr(east.cv2_dnn, "readNet", read_net)


def _east_outputs(seed: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    rng = np.random.default_rng(seed)
    scores = (rng.random((1, 1, 80, 80)) ** 6).astype(np.float32)
    geometry = np.empty((1, 5, 80, 80), dtype=np.float32)
    geometry[0, :4] = rng.uniform(2.0, 30.0, (4, 80, 80)).astype(np.float32)
    geometry[0, 4] = rng.uniform(-0.3, 0.3, (80, 80)).astype(np.float32)
    return scores, geometry


# seed -> (box count, sha256 of json.dumps([boxes, confidences_json])), recorded
# from the numpy implementation (distinct scores, so NMS ties do not occur).
EAST_EXPECTED = {
    1: (47, "fb51ebd4dcece02008263decd0fd3d007aaf4039d4e17264ebcbb86b528352a4"),
    2: (48, "f98f7d212d05a6b0efcc7d832c1fc96f8653382d39d66f05279f817c46b9fd66"),
    3: (43, "8c0fca6e48c2315353b42ed9caea6cebceb8acdc6dd3d23b037718e12c95bd0c"),
}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_east_text_detection_postprocessing_golden(
    seed: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = tmp_path / "east.pb"
    model.write_bytes(b"model")
    scores, geometry = _east_outputs(seed)
    _install_fake_east(monkeypatch, model, scores, geometry)
    image = Image.new("RGB", (640, 480), (255, 255, 255))
    boxes, confidences_json = east.east_text_detection(image, min_confidence=0.6)
    digest = hashlib.sha256(json.dumps([boxes, confidences_json]).encode()).hexdigest()
    assert (len(boxes), digest) == EAST_EXPECTED[seed]


def test_east_text_detection_no_candidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = tmp_path / "east.pb"
    model.write_bytes(b"model")
    scores = np.zeros((1, 1, 80, 80), np.float32)
    geometry = np.ones((1, 5, 80, 80), np.float32)
    _install_fake_east(monkeypatch, model, scores, geometry)
    assert east.east_text_detection(Image.new("RGB", (64, 48))) == ([], "[]")


# ------------------------------------------------------------------ PHI rows


def _transform(w: int = 200, h: int = 100, size: int = 64) -> Any:
    _, transform = phi._prepare_model_input(  # pyright: ignore[reportPrivateUsage]
        np.zeros((h, w, 3), np.uint8), input_size=size, resize_mode="letterbox"
    )
    return transform


@pytest.mark.parametrize(
    ("w", "h", "size", "mode", "expected"),
    [
        (200, 100, 64, "letterbox", (0.32, 0.32, 0, 16, (64, 64))),
        (100, 200, 64, "letterbox", (0.32, 0.32, 16, 0, (64, 64))),
        (640, 480, 640, "letterbox", (1.0, 1.0, 0, 80, (640, 640))),
        (1, 1000, 64, "letterbox", (0.064, 0.064, 31, 0, (64, 64))),
        (333, 111, 100, "letterbox", (100 / 333, 100 / 333, 0, 33, (100, 100))),
        (200, 100, 64, "stretch", (0.32, 0.64, 0, 0, (64, 64))),
    ],
)
def test_prepare_model_input_transform(
    w: int, h: int, size: int, mode: phi.ResizeMode, expected: tuple[Any, ...]
) -> None:
    canvas, transform = phi._prepare_model_input(  # pyright: ignore[reportPrivateUsage]
        np.full((h, w, 3), 7, np.uint8), input_size=size, resize_mode=mode
    )
    assert (
        transform.scale_x,
        transform.scale_y,
        transform.offset_x,
        transform.offset_y,
        canvas.shape[:2],
    ) == expected
    assert (transform.image_width, transform.image_height, transform.input_size) == (
        w,
        h,
        size,
    )


def test_prepare_model_input_rejects_empty_image() -> None:
    with pytest.raises(phi.CustomPhiRegionDetectorError):
        phi._prepare_model_input(
            np.zeros((0, 5, 3), np.uint8), input_size=64, resize_mode="letterbox"
        )  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("coords", "fmt", "expected"),
    [
        ([32.0, 32.0, 16.0, 8.0], "yolo_xywh", (75, 38, 125, 62)),
        ([0.5, 0.5, 0.25, 0.125], "yolo_xywh", (75, 38, 125, 62)),
        ([24.0, 28.0, 40.0, 36.0], "xyxy", (75, 38, 125, 62)),
        ([10.0, 10.0, 10.0, 30.0], "xyxy", None),
        ([-100.0, -100.0, 1000.0, 1000.0], "xyxy", (0, 0, 200, 100)),
        ([1.5, 1.5, 1.5, 1.5], "yolo_xywh", None),
        ([1.0, 1.25, 0.5, 0.5], "yolo_xywh", None),
        ([0.5, 0.75, 1.0, 0.5], "yolo_xywh", (0, 50, 200, 100)),
        ([1.6, 1.0, 1.0, 1.0], "yolo_xywh", None),
        ([1.6, 20.0, 9.0, 30.0], "xyxy", (5, 12, 28, 44)),
    ],
)
def test_convert_box_golden(
    coords: list[float], fmt: phi.BoxFormat, expected: object
) -> None:
    result = phi._convert_box(  # pyright: ignore[reportPrivateUsage]
        np.array(coords, np.float32), transform=_transform(), box_format=fmt
    )
    assert result == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_convert_box_rejects_non_finite(bad: float) -> None:
    with pytest.raises((ValueError, OverflowError)):
        phi._convert_box(  # pyright: ignore[reportPrivateUsage]
            np.array([bad, 1.0, 20.0, 20.0], np.float32),
            transform=_transform(),
            box_format="xyxy",
        )


@pytest.mark.parametrize(
    ("row", "fmt", "expected"),
    [
        ([1, 2, 3, 4, 0.1, 0.7, 0.2], "class_scores", (np.float32(0.7), 1)),
        ([1, 2, 3, 4, 0.5, 0.2, 0.8], "objectness", (0.5 * float(np.float32(0.8)), 1)),
        ([1, 2, 3, 4, 0.5], "objectness", (0.5, 0)),
        ([1, 2, 3, 4, 0.3, 0.3], "class_scores", (np.float32(0.3), 0)),
    ],
)
def test_score_row(
    row: list[float], fmt: phi.ScoreFormat, expected: tuple[float, int]
) -> None:
    score, class_id = phi._score_row(np.array(row, np.float32), fmt)  # pyright: ignore[reportPrivateUsage]
    assert (score, class_id) == (float(expected[0]), expected[1])


@pytest.mark.parametrize(
    ("outputs", "shape"),
    [
        (np.zeros((1, 7, 300), np.float32), (300, 7)),
        (np.zeros((1, 300, 7), np.float32), (300, 7)),
        (np.zeros((7,), np.float32), (1, 7)),
        ([np.zeros((1, 2, 6), np.float32), np.zeros((3, 6), np.float32)], (5, 6)),
        ((np.zeros((0, 6), np.float32),), (0, 0)),
        (np.zeros((2, 3, 4), np.float32), (0, 0)),
        (np.zeros((1, 1, 1, 5, 9), np.float32), (5, 9)),
    ],
)
def test_as_detection_rows_shapes(outputs: object, shape: tuple[int, int]) -> None:
    rows = phi._as_detection_rows(outputs)  # pyright: ignore[reportPrivateUsage]
    assert rows.shape == shape
    assert rows.dtype == np.float32


def test_as_detection_rows_transposes_values() -> None:
    raw = np.arange(7 * 300, dtype=np.float32).reshape(1, 7, 300)
    rows = phi._as_detection_rows(raw)  # pyright: ignore[reportPrivateUsage]
    assert rows[5].tolist() == raw[0, :, 5].tolist()


def test_as_detection_rows_rejects_mismatched_columns() -> None:
    with pytest.raises(ValueError):
        phi._as_detection_rows(
            [np.zeros((2, 6), np.float32), np.zeros((2, 7), np.float32)]
        )  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("boxes", "scores", "threshold", "expected"),
    [
        (
            [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)],
            [0.5, 0.9, 0.9],
            0.3,
            [(1, 1, 11, 11), (50, 50, 60, 60)],
        ),
        (
            [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)],
            [0.0, 0.0, 0.1],
            0.3,
            [(50, 50, 60, 60)],
        ),
        (
            [(0, 0, 10, 10), (5, 0, 15, 10)],
            [0.4, 0.4],
            0.34,
            [(0, 0, 10, 10), (5, 0, 15, 10)],
        ),
        ([(0, 0, 10, 10), (5, 0, 15, 10)], [0.3, 0.4], 0.33, [(5, 0, 15, 10)]),
        ([(0, 0, 10, 10), (4, 0, 14, 10)], [0.4, 0.4], 0.3, [(0, 0, 10, 10)]),
        ([], [], 0.5, []),
    ],
)
def test_nms_boxes_golden(
    boxes: list[tuple[int, int, int, int]],
    scores: list[float],
    threshold: float,
    expected: list[tuple[int, int, int, int]],
) -> None:
    assert phi._nms_boxes(boxes, scores, threshold) == expected  # pyright: ignore[reportPrivateUsage]


def _detector(
    score_format: phi.ScoreFormat = "class_scores",
    box_format: phi.BoxFormat = "yolo_xywh",
    classes: frozenset[int] = frozenset(),
) -> phi.CustomPhiRegionDetector:
    detector = phi.CustomPhiRegionDetector.__new__(phi.CustomPhiRegionDetector)
    detector.config = phi.PhiRegionDetectorConfig(
        model_path=Path("unused.onnx"),
        confidence_threshold=0.5,
        nms_threshold=0.45,
        input_size=64,
        box_format=box_format,
        score_format=score_format,
        allowed_class_ids=classes,
    )
    return detector


def test_rows_to_boxes_filters_scores_classes_and_shapes() -> None:
    rows = np.array(
        [
            [32, 32, 16, 8, 0.9, 0.1],  # kept, class 0
            [32, 32, 16, 8, 0.4, 0.45],  # below threshold
            [10, 40, 8, 8, 0.1, 0.8],  # kept, class 1
            [32, 32, 0, 0, 0.9, 0.1],  # degenerate box
        ],
        np.float32,
    )
    boxes, scores = _detector()._rows_to_boxes(rows, _transform())  # pyright: ignore[reportPrivateUsage]
    assert boxes == [(75, 38, 125, 62), (19, 62, 44, 88)]
    assert scores == [float(np.float32(0.9)), float(np.float32(0.8))]
    only_one, _ = _detector(classes=frozenset({1}))._rows_to_boxes(rows, _transform())  # pyright: ignore[reportPrivateUsage]
    assert only_one == [(19, 62, 44, 88)]
    short, _ = _detector()._rows_to_boxes(np.zeros((2, 4), np.float32), _transform())  # pyright: ignore[reportPrivateUsage]
    assert short == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", []), (" ", []), ("0", [0]), (" 2, 0,,2 ", [0, 2])],
)
def test_parse_class_ids(value: str, expected: list[int]) -> None:
    assert phi._parse_class_ids(value) == frozenset(expected)  # pyright: ignore[reportPrivateUsage]


def test_parse_class_ids_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        phi._parse_class_ids("a,1")  # pyright: ignore[reportPrivateUsage]


# ----------------------------------------------------------- FrameOCR parsing


def _frame_ocr(engine: object | None = None) -> FrameOCR:
    ocr = FrameOCR.__new__(FrameOCR)
    ocr.rapidocr_engine = engine
    ocr._rapidocr_lock = threading.Lock()  # pyright: ignore[reportPrivateUsage]
    ocr._rapidocr_metrics = RapidOCRMetrics()  # pyright: ignore[reportPrivateUsage]
    return ocr


@pytest.mark.parametrize(
    ("roi", "expected"),
    [
        (None, (0, 0, (10, 20))),
        ({}, (0, 0, (10, 20))),
        ({"x": 2, "y": 3, "width": 5, "height": 4}, (2, 3, (4, 5))),
        ({"x": -5, "y": 3, "width": 30, "height": 30}, (0, 3, (7, 20))),
        ({"x": 2.9, "y": 0, "width": 5.9, "height": 4}, (2, 0, (4, 5))),
        ({"x": 25, "y": 0, "width": 5, "height": 4}, (0, 0, (10, 20))),
        ({"x": 0, "y": 0, "width": 0, "height": 4}, (0, 0, (10, 20))),
        ({"x": 0, "y": 0, "width": 5}, (0, 0, (10, 20))),
        ({"x": 0, "y": 0, "width": "5", "height": 4}, (0, 0, (10, 20))),
        ({"x": 18, "y": 8, "width": 5, "height": 5}, (18, 8, (2, 2))),
    ],
)
def test_crop_frame_golden(
    roi: Any, expected: tuple[int, int, tuple[int, int]]
) -> None:
    frame = np.arange(10 * 20 * 3, dtype=np.uint8).reshape(10, 20, 3)
    crop, x, y = _frame_ocr()._crop_frame(frame, roi)  # pyright: ignore[reportPrivateUsage]
    assert (x, y, crop.shape[:2]) == expected
    assert np.array_equal(crop, frame[y : y + crop.shape[0], x : x + crop.shape[1]])


def test_crop_frame_rejects_null_origin() -> None:
    with pytest.raises(TypeError):
        _frame_ocr()._crop_frame(
            np.zeros((4, 4), np.uint8), {"x": None, "y": 0, "width": 2, "height": 2}
        )  # pyright: ignore[reportPrivateUsage]


def test_normalize_roi_input_walks_nested_structures() -> None:
    good: Any = {"x": 0, "y": 0, "width": 2, "height": 2}
    bad = {"x": 0, "y": 0, "width": 0, "height": 2}
    roi: Any = {"a": good, "b": [None, bad, {"c": good}], "d": {}, "e": "text", "f": 0}
    names = [name for name, _ in _frame_ocr()._normalize_roi_input(roi)]  # pyright: ignore[reportPrivateUsage]
    assert names == ["a", "c"]
    assert _frame_ocr()._normalize_roi_input(good) == [("", good)]  # pyright: ignore[reportPrivateUsage]
    assert _frame_ocr()._normalize_roi_input([good, [good]]) == [
        ("0", good),
        ("0", good),
    ]  # pyright: ignore[reportPrivateUsage]
    assert _frame_ocr()._normalize_roi_input(None) == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.5, 0.5),
        (95, 0.95),
        (250, 1.0),
        (-3, 0.0),
        ("0.7", 0.7),
        ("bad", 0.0),
        (None, 0.0),
        (float("nan"), 0.0),
        (float("inf"), 1.0),
    ],
)
def test_normalize_confidence(score: object, expected: float) -> None:
    assert FrameOCR._normalize_confidence(score) == expected  # pyright: ignore[reportPrivateUsage]


def test_parse_rapidocr_result_golden() -> None:
    result = SimpleNamespace(
        elapse="0.25",
        boxes=[
            [[0.5, 1.5], [10.5, 1.5], [10.5, 5.2], [0.5, 5.2]],
            np.array([[1, 1], [2, 2]], np.float32),
            [[3, 4], [5, 6]],
            [],
        ],
        txts=["  Hi ", "   ", None, "lost"],
        scores=[95.0, 0.5, 0.3, 0.9],
    )
    entries, elapsed = _frame_ocr()._parse_rapidocr_result(result, 10, 20)  # pyright: ignore[reportPrivateUsage]
    assert elapsed == 0.25
    assert entries == [
        {
            "text": "Hi",
            "confidence": 0.95,
            "box": [[10, 22], [20, 22], [20, 25], [10, 25]],
            "bbox": [10, 22, 20, 25],
        }
    ]
    no_scores = SimpleNamespace(boxes=[[[0, 0], [2, 2]]], txts=["ok"])
    parsed, no_elapsed = _frame_ocr()._parse_rapidocr_result(no_scores, 0, 0)  # pyright: ignore[reportPrivateUsage]
    assert no_elapsed is None
    assert parsed[0]["confidence"] == 0.0
    assert _frame_ocr()._parse_rapidocr_result(
        SimpleNamespace(boxes=None, txts=["x"]), 0, 0
    ) == ([], None)  # pyright: ignore[reportPrivateUsage]
    assert _frame_ocr()._parse_rapidocr_result(object(), 0, 0) == ([], None)  # pyright: ignore[reportPrivateUsage]


def test_parse_rapidocr_result_rejects_malformed_boxes() -> None:
    with pytest.raises(ValueError):
        _frame_ocr()._parse_rapidocr_result(
            SimpleNamespace(boxes=[[1, 2, 3]], txts=["x"]), 0, 0
        )  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError):
        _frame_ocr()._parse_rapidocr_result(
            SimpleNamespace(boxes=[[float("nan"), 2]], txts=["x"]), 0, 0
        )  # pyright: ignore[reportPrivateUsage]


def test_run_rapidocr_sorts_and_averages() -> None:
    def engine(_img: object) -> object:
        return SimpleNamespace(
            boxes=[[[50, 30], [60, 40]], [[5, 10], [9, 12]], [[1, 30], [3, 33]]],
            txts=["third", "first", "second"],
            scores=[0.1, 0.0, 0.2],
            elapse=0.5,
        )

    frame = np.zeros((100, 100, 3), np.uint8)
    text, conf, entries, elapsed = _frame_ocr(engine)._run_rapidocr(  # pyright: ignore[reportPrivateUsage]
        frame, {"x": 10, "y": 0, "width": 50, "height": 50}
    )
    assert text == "first second third"
    assert conf == (0.1 + 0.2) / 2
    assert [e["bbox"] for e in entries] == [
        [15, 10, 19, 12],
        [11, 30, 13, 33],
        [60, 30, 70, 40],
    ]
    assert elapsed == 0.5

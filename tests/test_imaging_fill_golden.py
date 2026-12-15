"""Golden tests for box redaction: ``fill_boxes`` and the detector frame fill."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from lx_anonymizer.anonymization import detector_video_masking
from lx_anonymizer.anonymization.detector_video_masking import DetectorVideoMasker
from lx_anonymizer.region_processing.box_operations import fill_boxes

DTYPES = [np.uint8, np.uint16, np.int16, np.float32]


def _ramp(shape: tuple[int, ...], dtype: type[np.generic]) -> npt.NDArray[Any]:
    return (np.arange(int(np.prod(shape))) % 97).reshape(shape).astype(dtype)


def _expected(
    image: npt.NDArray[Any],
    regions: list[tuple[int, int, int, int]],
    value: float,
) -> npt.NDArray[Any]:
    out = image.copy()
    for y1, y2, x1, x2 in regions:
        out[y1:y2, x1:x2, ...] = value
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(10, 12), (10, 12, 1), (10, 12, 3), (10, 12, 4)])
@pytest.mark.parametrize(
    ("boxes", "regions"),
    [
        ([], []),
        ([(0, 0, 1, 1)], [(0, 1, 0, 1)]),
        ([(-2, 2, 4, 8)], [(2, 8, 0, 4)]),
        ([(3, -10, 100, 2)], [(0, 2, 3, 12)]),
        ([(0, 0, 100, 100)], [(0, 10, 0, 12)]),
        ([(1, 1, 3, 3), (2, 2, 6, 5)], [(1, 3, 1, 3), (2, 5, 2, 6)]),
    ],
)
def test_fill_boxes_golden(
    dtype: type[np.generic],
    shape: tuple[int, ...],
    boxes: list[tuple[int, int, int, int]],
    regions: list[tuple[int, int, int, int]],
) -> None:
    image = _ramp(shape, dtype)
    original = image.copy()
    expected = _expected(image, regions, 0)
    result = fill_boxes(image, boxes, fill_value=0)
    assert result.dtype == image.dtype
    assert result.shape == image.shape
    assert result is not image
    assert np.array_equal(image, original)
    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    ("dtype", "value", "stored"),
    [
        (np.uint8, 255, 255),
        (np.uint8, 1.7, 1),
        (np.uint16, 65535, 65535),
        (np.int16, -32768, -32768),
        (np.int16, -1.9, -1),
        (np.uint32, 2**32 - 1, 2**32 - 1),
        (np.int32, -(2**31), -(2**31)),
        (np.uint64, 2**64 - 1, 2**64 - 1),
        (np.float64, 0.1, 0.1),
        (np.float32, 0.1, np.float32(0.1)),
        (np.float32, 7, 7.0),
        (np.float32, -1e3, -1000.0),
    ],
)
def test_fill_boxes_value_casting(
    dtype: type[np.generic], value: float, stored: float | np.float32
) -> None:
    result = fill_boxes(np.zeros((4, 4), dtype), [(1, 1, 3, 3)], fill_value=value)
    assert result[1, 1] == stored
    assert result[0, 0] == 0
    assert result.dtype == dtype


@pytest.mark.parametrize("shape", [(1, 1), (1, 5, 3), (3, 1)])
def test_fill_boxes_tiny_images(shape: tuple[int, ...]) -> None:
    result = fill_boxes(np.ones(shape, np.uint8), [(-1, -1, 9, 9)], fill_value=0)
    assert not result.any()


def test_fill_boxes_accepts_non_contiguous_views() -> None:
    base = _ramp((10, 24, 3), np.uint8)
    view = base[:, ::2]
    assert not view.flags["C_CONTIGUOUS"]
    result = fill_boxes(view, [(1, 1, 5, 4)], fill_value=9)
    assert np.array_equal(
        result, _expected(np.ascontiguousarray(view), [(1, 4, 1, 5)], 9)
    )
    assert np.array_equal(base, _ramp((10, 24, 3), np.uint8))


@pytest.mark.parametrize(
    ("image", "boxes"),
    [
        (np.zeros((10, 10), np.uint8), [(1, 1, 1, 2)]),
        (np.zeros((10, 10), np.uint8), [(1, 1, 2, 1)]),
        (np.zeros((10, 10), np.uint8), [(5, 5, 2, 8)]),
        (np.zeros((10, 10), np.uint8), [(20, 20, 30, 30)]),
        (np.zeros((10, 10), np.uint8), [(-5, -5, 0, 3)]),
        (np.zeros((10, 10), np.uint8), [(0, 0, 2, 2), (10, 0, 12, 2)]),
        (np.zeros((10,), np.uint8), [(0, 0, 1, 1)]),
        (np.zeros((2, 2, 2, 2), np.uint8), [(0, 0, 1, 1)]),
        (np.zeros((0, 4), np.uint8), [(0, 0, 1, 1)]),
        (np.zeros((4, 0, 3), np.uint8), []),
    ],
)
def test_fill_boxes_rejects_invalid_input(
    image: npt.NDArray[np.uint8], boxes: list[tuple[int, int, int, int]]
) -> None:
    with pytest.raises(ValueError):
        fill_boxes(image, boxes)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.uint8, 256), (np.uint8, -1), (np.uint16, 70000), (np.int16, 40000)],
)
def test_fill_boxes_rejects_out_of_range_integer_fill(
    dtype: type[np.generic], value: int
) -> None:
    with pytest.raises(OverflowError):
        fill_boxes(np.zeros((4, 4), dtype), [(0, 0, 2, 2)], fill_value=value)


def test_fill_boxes_rejects_nan_fill_for_integer_images() -> None:
    with pytest.raises(ValueError):
        fill_boxes(np.zeros((4, 4), np.uint8), [(0, 0, 2, 2)], fill_value=float("nan"))


class _FakeCapture:
    def __init__(
        self, frames: list[npt.NDArray[np.uint8]], declared_count: int | None = None
    ) -> None:
        self._frames = [f.copy() for f in frames]
        height, width = frames[0].shape[:2]
        self._props = {
            cv2.CAP_PROP_FRAME_WIDTH: float(width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(height),
            cv2.CAP_PROP_FPS: 5.0,
            cv2.CAP_PROP_FRAME_COUNT: float(
                len(frames) if declared_count is None else declared_count
            ),
        }

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        return self._props[prop]

    def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        return None


class _FakeWriter:
    written: ClassVar[list[npt.NDArray[np.uint8]]] = []

    def __init__(self, path: str, *_args: object) -> None:
        self._path = Path(path)

    def isOpened(self) -> bool:
        return True

    def write(self, frame: npt.NDArray[np.uint8]) -> None:
        _FakeWriter.written.append(frame.copy())

    def release(self) -> None:
        self._path.write_bytes(b"video")


@pytest.mark.parametrize(
    ("regions", "expected_regions", "applied"),
    [
        ([(8, 6, 32, 20)], [(6, 20, 8, 32)], 1),
        ([(10, 10, 10, 20)], [], 0),
        ([(-5, -5, 2, 2)], [(0, 2, 0, 2)], 1),
        ([(60, 40, 100, 100)], [(40, 48, 60, 64)], 1),
        ([(70, 0, 80, 5), (0, 50, 5, 60)], [], 0),
        ([(5.9, 1.2, 9.9, 4.8)], [(1, 4, 5, 9)], 1),
        ([(1, 1, 4, 4), (2, 2, 6, 6), (3, 3, 3, 9)], [(1, 4, 1, 4), (2, 6, 2, 6)], 2),
    ],
)
def test_detector_masker_frame_fill_golden(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    regions: list[tuple[float, float, float, float]],
    expected_regions: list[tuple[int, int, int, int]],
    applied: int,
) -> None:
    frames = [_ramp((48, 64, 3), np.uint8) + 1, np.full((48, 64, 3), 200, np.uint8)]

    def capture(_path: str) -> _FakeCapture:
        return _FakeCapture(frames)

    monkeypatch.setattr(detector_video_masking.cv2, "VideoCapture", capture)
    monkeypatch.setattr(detector_video_masking.cv2, "VideoWriter", _FakeWriter)
    _FakeWriter.written = []

    summary = DetectorVideoMasker(lambda _image: list(regions))._mask_frames(  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        tmp_path / "in.mp4", tmp_path / "out.mp4"
    )

    assert summary.frames_processed == 2
    assert summary.redactions_applied == 2 * applied
    assert summary.frames_with_redactions == (2 if applied else 0)
    assert len(_FakeWriter.written) == 2
    for source, written in zip(frames, _FakeWriter.written, strict=True):
        assert np.array_equal(written, _expected(source, expected_regions, 0))


def test_detector_masking_rejects_incomplete_decoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def capture(_path: str) -> _FakeCapture:
        return _FakeCapture([np.zeros((48, 64, 3), np.uint8)], declared_count=2)

    monkeypatch.setattr(detector_video_masking.cv2, "VideoCapture", capture)
    monkeypatch.setattr(detector_video_masking.cv2, "VideoWriter", _FakeWriter)
    masker = DetectorVideoMasker(lambda _image: [])
    source, output = tmp_path / "input.mp4", tmp_path / "out.mp4"
    source.write_bytes(b"immutable source")
    with pytest.raises(RuntimeError, match="Incomplete video decoding"):
        masker.mask_video(source, output)
    assert not output.exists()
    assert source.read_bytes() == b"immutable source"

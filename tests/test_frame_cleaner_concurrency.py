from __future__ import annotations

import gc
import threading
import weakref
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from lx_anonymizer._native import native
from lx_anonymizer.frame_cleaner import FrameCleaner
from lx_anonymizer.sensitive_meta_interface import SensitiveMeta


def test_frame_cleaner_rejects_concurrent_instance_reuse(tmp_path: Path) -> None:
    cleaner = FrameCleaner.__new__(FrameCleaner)
    cleaner._run_lock = threading.Lock()  # pyright: ignore[reportPrivateUsage]
    assert cleaner._run_lock.acquire(blocking=False)  # pyright: ignore[reportPrivateUsage]
    try:
        with pytest.raises(RuntimeError, match="single-run resources"):
            cleaner.clean_video(
                video_path=tmp_path / "input.mp4",
                endoscope_image_roi=None,
                endoscope_data_roi_nested=None,
                source_frame_rate=Fraction(25, 1),
            )
    finally:
        cleaner._run_lock.release()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(("limit", "stride"), [(0, 1), (1, 0)])
def test_native_run_state_rejects_invalid_phi_sampling(limit: int, stride: int) -> None:
    if limit == 0:
        with pytest.raises(native.NativeValidationError, match="positive"):
            native.create_frame_cleaner_run_state(SensitiveMeta(), limit)

    state = native.create_frame_cleaner_run_state(SensitiveMeta(), 3)
    with pytest.raises(native.NativeValidationError, match="positive"):
        state.set_phi_sampling(limit, stride)
    assert (state.phi_sample_limit, state.phi_sample_stride) == (3, 1)


def test_native_run_state_reuses_and_releases_python_ocr_payloads() -> None:
    def cache_frame() -> weakref.ReferenceType[np.ndarray]:
        state = native.create_frame_cleaner_run_state(SensitiveMeta(), 3)
        frame = np.zeros((2, 2), dtype=np.uint8)
        result: tuple[str, float, dict[str, object]] = (
            "",
            0.0,
            {"metadata_owner": state},
        )
        state.record_ocr(frame, result)
        assert state.previous_ocr_frame is frame
        assert state.previous_ocr_result is result
        return weakref.ref(frame)

    frame_ref = cache_frame()
    gc.collect()
    assert frame_ref() is None

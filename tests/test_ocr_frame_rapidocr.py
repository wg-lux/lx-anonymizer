# pyright: reportPrivateUsage=false
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from lx_anonymizer.llm.llm_service import LLMService
from lx_anonymizer.ocr import ocr_frame as ocr_mod
from lx_anonymizer.ocr.ocr_frame import FlatRoi, FrameOCR, NestedRoi
from lx_anonymizer.runtime_types import ImageArray as ImageArray


@dataclass
class FakeRapidOCROutput:
    boxes: NDArray[np.float32] | None
    txts: tuple[str, ...]
    scores: tuple[float, ...]
    elapse: float = 0.01


class FakeRapidOCREngine:
    def __init__(self, outputs: list[FakeRapidOCROutput]):
        self.outputs = outputs
        self.input_shapes: list[tuple[int, ...]] = []

    def __call__(self, image: ImageArray) -> FakeRapidOCROutput:
        self.input_shapes.append(image.shape)
        return self.outputs.pop(0)


@pytest.mark.parametrize("ocr_model", ["", "custom-vision"])
def test_gemma4_refines_conventional_ocr_and_preserves_confidence(
    monkeypatch: pytest.MonkeyPatch,
    ocr_model: str,
) -> None:
    monkeypatch.setattr(ocr_mod.settings, "LLM_OCR_MODEL", ocr_model)
    observed: dict[str, object] = {}

    def recognize_image(
        self: LLMService, image: Image.Image, candidate_text: str = ""
    ) -> str:
        observed["size"] = image.size
        assert self.model_name == (ocr_model or "gemma4:e2b")
        observed["candidate"] = candidate_text
        return "Patient Müller"

    monkeypatch.setattr(LLMService, "recognize_image", recognize_image)
    frame_ocr = FrameOCR.__new__(FrameOCR)
    conventional = (
        "Patient Muller",
        0.82,
        {"backend": "rapidocr", "method": "rapidocr"},
    )

    text, confidence, metadata = frame_ocr._extract_text_ollama(
        np.zeros((100, 200, 3), dtype=np.uint8),
        {"x": 20, "y": 30, "width": 40, "height": 20},
        conventional,
    )

    assert text == "Patient Müller"
    assert confidence == 0.82
    assert observed == {"size": (40, 20), "candidate": "Patient Muller"}
    assert metadata["model"] == (ocr_model or "gemma4:e2b")
    assert metadata["backend"] == "ollama-gemma4"
    assert metadata["candidate_backend"] == "rapidocr"
    assert metadata["confidence_source"] == "conventional_ocr"


def _frame_ocr_with_engine(engine: FakeRapidOCREngine) -> FrameOCR:
    frame_ocr = FrameOCR.__new__(FrameOCR)
    frame_ocr.rapidocr_engine = engine
    frame_ocr._rapidocr_lock = threading.Lock()
    return frame_ocr


def test_rapidocr_full_frame_normalizes_modern_output() -> None:
    engine = FakeRapidOCREngine(
        [
            FakeRapidOCROutput(
                boxes=np.array(
                    [
                        [[5, 20], [60, 20], [60, 30], [5, 30]],
                        [[5, 5], [80, 5], [80, 15], [5, 15]],
                    ],
                    dtype=np.float32,
                ),
                txts=("09:53:32", "Patient Mueller"),
                scores=(0.85, 0.95),
                elapse=0.12,
            )
        ]
    )
    frame_ocr = _frame_ocr_with_engine(engine)

    text, confidence, metadata = frame_ocr._extract_text_rapidocr(
        np.zeros((100, 200), dtype=np.uint8), roi=None
    )

    assert text == "Patient Mueller 09:53:32"
    assert abs(confidence - 0.90) <= 1e-12
    assert metadata["backend"] == "rapidocr"
    assert metadata["method"] == "rapidocr"
    assert metadata["regions"] == 2
    assert metadata["words"] == 3
    assert abs(float(metadata["elapse"]) - 0.12) <= 1e-12
    assert engine.input_shapes == [(100, 200)]


def test_rapidocr_nested_rois_crop_and_offset_boxes() -> None:
    engine = FakeRapidOCREngine(
        [
            FakeRapidOCROutput(
                boxes=np.array(
                    [[[1, 2], [11, 2], [11, 8], [1, 8]]],
                    dtype=np.float32,
                ),
                txts=("Patient Mueller",),
                scores=(0.8,),
            ),
            FakeRapidOCROutput(
                boxes=np.array(
                    [[[3, 4], [23, 4], [23, 10], [3, 10]]],
                    dtype=np.float32,
                ),
                txts=("09:53:32",),
                scores=(0.6,),
            ),
        ]
    )
    frame_ocr = _frame_ocr_with_engine(engine)
    roi: NestedRoi = {
        "patient": {"x": 20, "y": 30, "width": 40, "height": 20},
        "time": {"x": 100, "y": 50, "width": 50, "height": 25},
    }

    text, confidence, metadata = frame_ocr._extract_text_rapidocr(
        np.zeros((100, 200), dtype=np.uint8), roi=roi
    )

    assert text == "Patient Mueller\n09:53:32"
    assert abs(confidence - 0.7) <= 1e-12
    assert metadata["method"] == "rapidocr+roi"
    assert metadata["roi_count"] == 2
    assert metadata["roi_0"] == "Patient Mueller"
    assert metadata["roi_1"] == "09:53:32"
    assert metadata["text_regions"][0]["bbox"] == [21, 32, 31, 38]
    assert metadata["text_regions"][1]["bbox"] == [103, 54, 123, 60]
    assert engine.input_shapes == [(20, 40), (25, 50)]


def test_rapidocr_retries_full_frame_when_rois_detect_no_text() -> None:
    engine = FakeRapidOCREngine(
        [
            FakeRapidOCROutput(
                boxes=None,
                txts=(),
                scores=(),
            ),
            FakeRapidOCROutput(
                boxes=np.array(
                    [[[5, 5], [80, 5], [80, 15], [5, 15]]],
                    dtype=np.float32,
                ),
                txts=("Patient Mueller",),
                scores=(0.95,),
                elapse=0.12,
            ),
        ]
    )
    frame_ocr = _frame_ocr_with_engine(engine)

    text, confidence, metadata = frame_ocr._extract_text_rapidocr(
        np.zeros((100, 200), dtype=np.uint8),
        roi={"x": 20, "y": 30, "width": 40, "height": 20},
    )

    assert text == "Patient Mueller"
    assert confidence == 0.95
    assert metadata["method"] == "rapidocr+full-frame-fallback"
    assert metadata["roi_fallback_reason"] == "no_text_detected"
    assert metadata["status"] == "text_detected"
    assert metadata["text_chars"] == len("Patient Mueller")
    assert metadata["regions"] == 1
    assert engine.input_shapes == [(20, 40), (100, 200)]


def test_public_ocr_result_tracks_no_text_without_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_mod.settings, "OLLAMA_OCR_ENABLED", False)
    engine = FakeRapidOCREngine(
        [
            FakeRapidOCROutput(
                boxes=None,
                txts=(),
                scores=(),
            )
        ]
    )
    frame_ocr = _frame_ocr_with_engine(engine)
    frame_ocr._rapidocr_available = True

    text, confidence, metadata = frame_ocr.extract_text_from_frame(
        np.zeros((100, 200), dtype=np.uint8),
        roi=None,
    )

    assert text == ""
    assert confidence == 0.0
    assert metadata["status"] == "no_text_detected"
    assert metadata["text_chars"] == 0
    assert metadata["regions"] == 0


def test_rapidocr_lazy_initialization_is_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_mod.settings, "OLLAMA_OCR_ENABLED", False)
    init_count = 0
    init_count_lock = threading.Lock()

    class LazyEngine:
        def __init__(self) -> None:
            nonlocal init_count
            time.sleep(0.02)
            with init_count_lock:
                init_count += 1

        def __call__(self, image: ImageArray) -> FakeRapidOCROutput:
            return FakeRapidOCROutput(
                boxes=np.array(
                    [[[0, 0], [10, 0], [10, 5], [0, 5]]],
                    dtype=np.float32,
                ),
                txts=("Patient Mueller",),
                scores=(0.9,),
            )

    monkeypatch.setattr(ocr_mod, "rapidocr_available", True)
    monkeypatch.setattr(ocr_mod, "_RapidOCRClass", LazyEngine)

    frame_ocr = FrameOCR.__new__(FrameOCR)
    frame_ocr.rapidocr_engine = None
    frame_ocr._rapidocr_lock = threading.Lock()
    frame_ocr.tesserocr_processor = None
    frame_ocr._rapidocr_available = True

    barrier = threading.Barrier(4)
    results: list[tuple[str, float]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            roi: FlatRoi | None = None
            text, confidence, _ = frame_ocr.extract_text_from_frame(
                np.zeros((20, 20), dtype=np.uint8), roi=roi
            )
            results.append((text, confidence))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert init_count == 1
    assert results == [("Patient Mueller", 0.9)] * 4


@pytest.fixture
def rapidocr_params_api(monkeypatch: pytest.MonkeyPatch) -> None:
    class ConfigValue(StrEnum):
        ONNXRUNTIME = "onnxruntime"
        EN = "en"
        CH = "ch"
        LATIN = "latin"
        MOBILE = "mobile"
        PPOCRV4 = "PP-OCRv4"

    monkeypatch.setattr(ocr_mod, "rapidocr_available", True)
    monkeypatch.setattr(
        ocr_mod, "EngineType", SimpleNamespace(ONNXRUNTIME=ConfigValue.ONNXRUNTIME)
    )
    monkeypatch.setattr(ocr_mod, "LangDet", SimpleNamespace(EN=ConfigValue.EN))
    monkeypatch.setattr(ocr_mod, "LangCls", SimpleNamespace(CH=ConfigValue.CH))
    monkeypatch.setattr(ocr_mod, "LangRec", SimpleNamespace(LATIN=ConfigValue.LATIN))
    monkeypatch.setattr(
        ocr_mod, "ModelType", SimpleNamespace(MOBILE=ConfigValue.MOBILE)
    )
    monkeypatch.setattr(
        ocr_mod, "OCRVersion", SimpleNamespace(PPOCRV4=ConfigValue.PPOCRV4)
    )


@pytest.mark.usefixtures("rapidocr_params_api")
def test_rapidocr_init_params_request_cuda_when_provider_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def available_providers() -> tuple[str, str]:
        return (
            ocr_mod.CUDA_EXECUTION_PROVIDER,
            ocr_mod.CPU_EXECUTION_PROVIDER,
        )

    monkeypatch.delenv(ocr_mod.RAPIDOCR_ACCELERATION_ENV, raising=False)
    monkeypatch.setattr(
        FrameOCR,
        "_available_onnx_providers",
        staticmethod(available_providers),
    )

    params = FrameOCR._rapidocr_init_params()

    assert params["EngineConfig.onnxruntime.use_cuda"] is True


@pytest.mark.usefixtures("rapidocr_params_api")
def test_rapidocr_cuda_request_raises_without_cuda_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def available_providers() -> tuple[str]:
        return (ocr_mod.CPU_EXECUTION_PROVIDER,)

    monkeypatch.setenv(ocr_mod.RAPIDOCR_ACCELERATION_ENV, "cuda")
    monkeypatch.setattr(
        FrameOCR,
        "_available_onnx_providers",
        staticmethod(available_providers),
    )

    with pytest.raises(RuntimeError, match=ocr_mod.CUDA_EXECUTION_PROVIDER):
        FrameOCR._rapidocr_init_params()


@pytest.mark.usefixtures("rapidocr_params_api")
def test_rapidocr_init_params_use_latin_script_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ocr_mod.RAPIDOCR_ACCELERATION_ENV, "cpu")

    params = FrameOCR._rapidocr_init_params()

    assert params["Det.lang_type"].value == "en"
    assert params["Rec.lang_type"].value == "latin"
    assert params["Rec.model_type"].value == "mobile"
    assert params["EngineConfig.onnxruntime.use_cuda"] is False


def test_pytesseract_fallback_uses_default_config_on_partial_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_image_to_data(
        image: object,
        lang: str,
        config: str,
        output_type: object,
    ) -> dict[str, list[str]]:
        captured["image"] = image
        captured["lang"] = lang
        captured["config"] = config
        captured["output_type"] = output_type
        return {"text": ["Patient", "Mueller"], "conf": ["92", "88"]}

    monkeypatch.setattr(ocr_mod.pytesseract, "image_to_data", fake_image_to_data)

    frame_ocr = FrameOCR.__new__(FrameOCR)
    text, confidence, metadata = frame_ocr._extract_text_pytesseract(
        np.zeros((20, 80), dtype=np.uint8)
    )

    assert text == "Patient Mueller"
    assert abs(confidence - 0.9) <= 1e-12
    assert metadata == {"words": 2, "avg_conf": 0.9}
    assert captured["lang"] == "deu+eng"
    assert captured["config"] == "--oem 3 --psm 6 --dpi 300"


def test_required_rapidocr_propagates_failure_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange.
    frame_ocr = FrameOCR()

    def fail(self: FrameOCR) -> None:
        raise RuntimeError("Required OCR engine failed")

    monkeypatch.setattr(FrameOCR, "_ensure_rapidocr_engine", fail)
    # Act / Assert: exhaustive mode must not replace failure with empty metadata.
    with pytest.raises(RuntimeError, match="Required OCR engine failed"):
        frame_ocr.extract_text_with_rapidocr(np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize("shape", [(0, 8), (8,), (1, 1, 1, 1)])
def test_required_rapidocr_rejects_invalid_images(shape: tuple[int, ...]) -> None:
    # Arrange.
    frame_ocr = FrameOCR.__new__(FrameOCR)
    # Act / Assert: invalid images are rejected before model initialization.
    with pytest.raises(ValueError, match="nonempty image"):
        frame_ocr.extract_text_with_rapidocr(np.zeros(shape, dtype=np.uint8))


def test_required_rapidocr_uses_full_frame_and_normalizes_output() -> None:
    # Arrange.
    engine = FakeRapidOCREngine(
        [
            FakeRapidOCROutput(
                boxes=np.array([[[1, 1], [7, 1], [7, 5], [1, 5]]], dtype=np.float32),
                txts=("Anna Muster",),
                scores=(0.95,),
            )
        ]
    )
    frame_ocr = _frame_ocr_with_engine(engine)
    # Act.
    text, confidence, metadata = frame_ocr.extract_text_with_rapidocr(
        np.zeros((8, 12, 3), dtype=np.uint8)
    )
    # Assert.
    assert text == "Anna Muster"
    assert confidence == 0.95
    assert metadata["backend"] == "rapidocr"
    assert engine.input_shapes == [(8, 12, 3)]


def test_rapidocr_explicit_thread_budget_is_passed_to_engine() -> None:
    # Arrange / Act: initialize configuration without loading models.
    frame_ocr = FrameOCR(inference_threads=2)
    # Assert: bound each inference session and avoid nested inter-operator pools.
    assert (
        frame_ocr.rapidocr_params["EngineConfig.onnxruntime.intra_op_num_threads"] == 2
    )
    assert (
        frame_ocr.rapidocr_params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1
    )


@pytest.mark.parametrize("threads", [0, -1])
def test_rapidocr_rejects_invalid_thread_budget(threads: int) -> None:
    # Arrange / Act / Assert.
    with pytest.raises(ValueError, match="thread count must be positive"):
        FrameOCR(inference_threads=threads)


def test_rapidocr_metrics_report_failure_and_omit_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import json
    import logging
    from types import SimpleNamespace
    from unittest.mock import Mock

    output = FakeRapidOCROutput(boxes=None, txts=("PRIVATE_OCR_TEXT",), scores=(1.0,))
    engine = Mock(side_effect=[output, RuntimeError("PRIVATE_FAILURE")])
    engine.text_det = SimpleNamespace(
        session=SimpleNamespace(
            session=SimpleNamespace(
                get_providers=lambda: ["CPUExecutionProvider"],
            )
        )
    )
    frame_ocr = FrameOCR.__new__(FrameOCR)
    frame_ocr.rapidocr_engine = engine
    frame_ocr._rapidocr_lock = threading.Lock()
    with caplog.at_level(logging.INFO):
        frame_ocr._run_rapidocr(np.zeros((4, 4), dtype=np.uint8), None)
        with pytest.raises(RuntimeError, match="PRIVATE_FAILURE"):
            frame_ocr._run_rapidocr(np.zeros((4, 4), dtype=np.uint8), None)
    metrics = frame_ocr._rapidocr_metrics
    assert metrics.calls == 1
    assert metrics.full_frame_calls == 1
    assert metrics.failures == 1
    records = [
        json.loads(record.message)
        for record in caplog.records
        if '"event": "ocr.progress"' in record.message
    ]
    assert records[-1]["session_providers"]["text_det"] == ["CPUExecutionProvider"]
    assert "PRIVATE" not in caplog.text


def test_rapidocr_stage_timing_aggregation() -> None:
    from types import SimpleNamespace

    from lx_anonymizer.ocr.ocr_frame import RapidOCRMetrics

    metrics = RapidOCRMetrics()
    FrameOCR._record_stage_timings(
        SimpleNamespace(elapse_list=[0.2, None, 0.3]), metrics
    )
    assert metrics.detection_seconds == 0.2
    assert metrics.recognition_seconds == 0.3
    assert metrics.stage_timing_calls == 1
    FrameOCR._record_stage_timings(
        SimpleNamespace(elapse_list=[float("nan"), 0, 0]), metrics
    )
    assert metrics.stage_timing_calls == 1

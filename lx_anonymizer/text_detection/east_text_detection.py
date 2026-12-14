from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import certifi
import cv2
import numpy as np
from lx_dtypes.models.contracts.text_detection import EastDetectionConfidenceCore
from PIL import Image

from lx_anonymizer._native import native
from lx_anonymizer.region_processing.box_operations import extend_boxes_if_needed
from lx_anonymizer.runtime_types import Box, Cv2DnnModule
from lx_anonymizer.setup.custom_logger import get_logger
from lx_anonymizer.setup.directory_setup import create_model_directory
from lx_anonymizer.text_detection.np_wrapper import load_image_into_np

logger = get_logger(__name__)


cv2_dnn = cast(Cv2DnnModule, cv2.dnn)  # type: ignore[attr-defined]

# Official model source you currently use.
MODEL_URL = (
    "https://github.com/ZER-0-NE/EAST-Detector-for-text-detection-using-OpenCV/raw/master/"
    "frozen_east_text_detection.pb"
)
EXPECTED_MODEL_SHA256 = "9b486f3c3eee77b4c8cc91a83892c37026cca7d29b79bf3b93772ccd2db58454"  # needs to be recalculated using sha256sum frozen_east_text_detection.pb

# Lower bound sanity check only. Integrity must come from SHA-256.
MIN_MODEL_SIZE_BYTES = 90_000_000
DOWNLOAD_TIMEOUT_SECONDS = 30

ALLOWED_IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def _expected_model_sha256() -> str:
    return os.environ.get("LX_EAST_MODEL_SHA256", EXPECTED_MODEL_SHA256)


@dataclass(frozen=True)
class Detection:
    start_x: int
    start_y: int
    end_x: int
    end_y: int
    confidence: float

    @property
    def width(self) -> int:
        return self.end_x - self.start_x

    @property
    def height(self) -> int:
        return self.end_y - self.start_y

    def to_box(self) -> Box:
        return (self.start_x, self.start_y, self.end_x, self.end_y)

    def to_confidence(self) -> EastDetectionConfidenceCore:
        return EastDetectionConfidenceCore(
            startX=self.start_x,
            startY=self.start_y,
            endX=self.end_x,
            endY=self.end_y,
            confidence=self.confidence,
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_download(url: str, destination: Path, timeout: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    ssl_context = ssl.create_default_context(cafile=certifi.where())

    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=destination.name + ".tmp-",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "lx-anonymizer/1.0",
            },
            method="GET",
        )

        with urllib.request.urlopen(
            req, context=ssl_context, timeout=timeout
        ) as response:
            if getattr(response, "status", 200) != 200:
                raise RuntimeError(
                    f"Model download failed with HTTP status {response.status}"
                )

            with tmp_path.open("wb") as out_f:
                shutil.copyfileobj(response, out_f)

        tmp_size = tmp_path.stat().st_size
        if tmp_size < MIN_MODEL_SIZE_BYTES:
            raise RuntimeError(
                f"Downloaded model too small ({tmp_size} bytes); refusing to use it."
            )

        expected_sha256 = _expected_model_sha256()
        if expected_sha256 == "REPLACE_WITH_REAL_SHA256":
            raise RuntimeError(
                "EXPECTED_MODEL_SHA256 is not configured. Refusing insecure model download."
            )

        actual_sha256 = sha256_file(tmp_path)
        if actual_sha256.lower() != expected_sha256.lower():
            raise RuntimeError(
                "Downloaded model SHA-256 mismatch. "
                f"Expected {expected_sha256}, got {actual_sha256}."
            )

        tmp_path.replace(destination)
        logger.info("Downloaded and verified EAST model at %s", destination)

    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            logger.warning("Failed to clean up temporary model file: %s", tmp_path)
        raise


def _default_east_model_path() -> Path:
    return Path(create_model_directory()) / "frozen_east_text_detection.pb"


def _validate_model_file(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False

    try:
        if path.stat().st_size < MIN_MODEL_SIZE_BYTES:
            logger.warning(
                "Model exists but is unexpectedly small: %s bytes", path.stat().st_size
            )
            return False

        expected_sha256 = _expected_model_sha256()
        if expected_sha256 == "REPLACE_WITH_REAL_SHA256":
            logger.warning(
                "Skipping existing model integrity check because SHA-256 is not configured."
            )
            return False

        actual_sha256 = sha256_file(path)
        if actual_sha256.lower() != expected_sha256.lower():
            logger.warning("Model SHA-256 mismatch for existing file at %s", path)
            return False

        return True
    except OSError as exc:
        logger.warning("Failed to validate model file %s: %s", path, exc)
        return False


def _ensure_east_model(east_path: str | Path | None = None) -> Path:
    resolved_path = (
        Path(east_path).expanduser().resolve()
        if east_path is not None
        else _default_east_model_path().resolve()
    )

    if _validate_model_file(resolved_path):
        return resolved_path

    if resolved_path.exists():
        logger.warning("Removing invalid or corrupted EAST model: %s", resolved_path)
        resolved_path.unlink(missing_ok=True)

    logger.info("Downloading verified EAST model to %s", resolved_path)
    try:
        atomic_download(MODEL_URL, resolved_path, DOWNLOAD_TIMEOUT_SECONDS)
    except urllib.error.URLError as exc:
        logger.error("Network error while downloading EAST model: %s", exc)
        raise RuntimeError(f"Failed to download EAST model: {exc}") from exc
    except Exception as exc:
        logger.error("Could not prepare EAST model: %s", exc)
        raise

    if not _validate_model_file(resolved_path):
        raise RuntimeError("Downloaded EAST model failed post-download validation.")

    return resolved_path


def validate_image_path(image_path: str | Path) -> Path:
    path = Path(image_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Image path is not a file: {path}")
    if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image type: {path.suffix}")

    return path


def non_max_suppression_with_indices(
    boxes: np.ndarray,
    probs: np.ndarray | None = None,
    overlap_thresh: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        selected_boxes: ndarray shape (N, 4)
        selected_indices: ndarray shape (N,)
    """
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.int32), np.empty((0,), dtype=np.int32)

    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("EAST boxes must have shape (N, 4)")
    use_float32 = boxes.dtype.kind in "iu" or boxes.dtype == np.float32
    coords = [(float(a), float(b), float(c), float(d)) for a, b, c, d in boxes]
    scores = [float(score) for score in probs] if probs is not None else []
    picked = native.east_nms_native(
        coords, scores, probs is not None, use_float32, overlap_thresh
    )
    indices = np.asarray(picked, dtype=np.int32)
    return boxes[indices].astype(np.int32), indices


def clip_box_to_image(
    box: Box,
    image_width: int,
    image_height: int,
) -> Box | None:
    return native.east_clip_box_native(box, image_width, image_height)


def _detection_tuple(detection: Detection) -> tuple[int, int, int, int, float]:
    return (*detection.to_box(), detection.confidence)


def merge_close_detections(
    detections: list[Detection],
    horizontal_threshold: int = 10,
    line_threshold: int = 5,
) -> list[Detection]:
    return [
        Detection(*item)
        for item in native.east_merge_native(
            [_detection_tuple(det) for det in detections],
            horizontal_threshold,
            line_threshold,
        )
    ]


def sort_detections(
    detections: list[Detection],
    vertical_threshold: int = 10,
) -> list[Detection]:
    return [
        Detection(*item)
        for item in native.east_sort_native(
            [_detection_tuple(det) for det in detections], vertical_threshold
        )
    ]


def east_text_detection(
    image_path: str | Path | Image.Image,
    east_path: str | Path | None = None,
    min_confidence: float = 0.6,
    width: int = 320,
    height: int = 320,
) -> tuple[list[Box], str]:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be between 0.0 and 1.0")

    image_source = (
        image_path
        if isinstance(image_path, Image.Image)
        else validate_image_path(image_path)
    )
    east_model_path = _ensure_east_model(east_path)

    logger.debug(
        "Using EAST model at %s (size=%s bytes)",
        east_model_path,
        east_model_path.stat().st_size,
    )

    orig = load_image_into_np(image_source)

    orig_h, orig_w = orig.shape[:2]
    new_w, new_h = width, height

    image = cv2.resize(orig, (new_w, new_h))
    H, W = image.shape[:2]

    layer_names = ["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"]

    logger.debug("Loading EAST text detector")
    net = cv2_dnn.readNet(str(east_model_path))

    blob = cv2_dnn.blobFromImage(
        image,
        scalefactor=1.0,
        size=(W, H),
        mean=(123.68, 116.78, 103.94),
        swapRB=True,
        crop=False,
    )
    net.setInput(blob)
    scores, geometry = net.forward(layer_names)

    detections = [
        Detection(*item)
        for item in native.east_postprocess_native(
            scores, geometry, min_confidence, (orig_w, orig_h, new_w, new_h)
        )
    ]
    if not detections:
        return [], "[]"

    extended_boxes = extend_boxes_if_needed(
        orig,
        [d.to_box() for d in detections],
        extension_margin=2,
    )

    final_detections: list[Detection] = []
    for original_det, extended_box in zip(detections, extended_boxes, strict=False):
        clipped = clip_box_to_image(extended_box, orig_w, orig_h)
        if clipped is None:
            continue
        final_detections.append(
            Detection(
                start_x=clipped[0],
                start_y=clipped[1],
                end_x=clipped[2],
                end_y=clipped[3],
                confidence=original_det.confidence,
            )
        )

    output_boxes = [d.to_box() for d in final_detections]
    output_confidences = [d.to_confidence() for d in final_detections]

    return output_boxes, json.dumps(
        [confidence.model_dump(by_alias=True) for confidence in output_confidences]
    )

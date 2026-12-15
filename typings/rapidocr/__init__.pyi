"""Package surface consumed by the optional frame OCR adapter."""

from enum import Enum

class EngineType(Enum):
    ONNXRUNTIME = "onnxruntime"

class LangCls(Enum):
    CH = "ch"

class LangDet(Enum):
    EN = "en"

class LangRec(Enum):
    LATIN = "latin"

class ModelType(Enum):
    MOBILE = "mobile"

class OCRVersion(Enum):
    PPOCRV4 = "PP-OCRv4"

class RapidOCR:
    def __init__(self, *, params: dict[str, object] | None = None) -> None: ...

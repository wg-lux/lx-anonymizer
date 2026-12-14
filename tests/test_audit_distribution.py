import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType

import pytest


def _load_audit_module() -> ModuleType:
    module_path = Path(__file__).parents[1] / "scripts" / "audit_distribution.py"
    spec = importlib.util.spec_from_file_location("audit_distribution", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NATIVE_STUB = "lx_anonymizer/_lx_anonymizer_native.pyi"


def _write_wheel(
    path: Path,
    members: dict[str, str],
    metadata: str | None = None,
    *,
    include_stub: bool = True,
) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        if include_stub:
            archive.writestr(NATIVE_STUB, "def native_abi_version() -> int: ...\n")
        for name, content in members.items():
            archive.writestr(name, content)
        archive.writestr(
            "lx_anonymizer-0.0.0.dist-info/METADATA",
            metadata or "Metadata-Version: 2.4\nName: lx-anonymizer\nVersion: 0.0.0\n",
        )
        archive.writestr(
            "lx_anonymizer/_lx_anonymizer_native.abi3.so",
            "",
        )


def test_distribution_audit_rejects_unwired_frame_cleaner_video_mixin(
    tmp_path: Path,
) -> None:
    audit_distribution = _load_audit_module()
    wheel = tmp_path / "lx_anonymizer-0.0.0-py3-none-any.whl"
    _write_wheel(
        wheel,
        {
            "lx_anonymizer/frame_cleaner/cleaner.py": """
class FrameCleaner:
    def _analyze_video_frames(self, video_path, total_frames):
        for idx, frame, stride in self._iter_video(video_path, total_frames):
            pass
""",
            "lx_anonymizer/frame_cleaner/video.py": """
class FrameCleanerVideoMixin:
    def _iter_video(self, video_path, total_frames):
        yield from ()
""",
        },
    )

    errors = audit_distribution.audit_artifact(wheel)

    assert any(
        "neither defines it nor inherits FrameCleanerVideoMixin" in e for e in errors
    )


def test_distribution_audit_accepts_wired_frame_cleaner_video_mixin(
    tmp_path: Path,
) -> None:
    audit_distribution = _load_audit_module()
    wheel = tmp_path / "lx_anonymizer-0.0.0-py3-none-any.whl"
    _write_wheel(
        wheel,
        {
            "lx_anonymizer/frame_cleaner/cleaner.py": """
from lx_anonymizer.frame_cleaner.video import FrameCleanerVideoMixin


class FrameCleaner(FrameCleanerVideoMixin):
    def _analyze_video_frames(self, video_path, total_frames):
        for idx, frame, stride in self._iter_video(video_path, total_frames):
            pass
""",
            "lx_anonymizer/frame_cleaner/video.py": """
class FrameCleanerVideoMixin:
    def _iter_video(self, video_path, total_frames):
        yield from ()
""",
        },
    )

    assert audit_distribution.audit_artifact(wheel) == []


@pytest.mark.parametrize("requirement", ["tesserocr>=2.9.1", "pytesseract>=0.3.13"])
def test_distribution_audit_allows_baseline_capabilities(
    tmp_path: Path, requirement: str
) -> None:
    audit_distribution = _load_audit_module()
    wheel = tmp_path / "lx_anonymizer-0.0.0-py3-none-any.whl"
    _write_wheel(
        wheel,
        {
            "lx_anonymizer/frame_cleaner/cleaner.py": """
class FrameCleaner:
    pass
""",
        },
        metadata=(
            "Metadata-Version: 2.4\n"
            "Name: lx-anonymizer\n"
            "Version: 0.0.0\n"
            f"Requires-Dist: {requirement}\n"
        ),
    )

    assert audit_distribution.audit_artifact(wheel) == []


@pytest.mark.parametrize(
    "requirement",
    [
        "ziglang",
        "pre-commit",
        "types-requests",
        "onnxruntime",
        "rapidocr",
        "torch",
        "ultralytics",
        "protobuf",
        "puccinialin",
    ],
)
def test_distribution_audit_rejects_optional_tools_in_baseline(
    tmp_path: Path, requirement: str
) -> None:
    audit_distribution = _load_audit_module()
    wheel = tmp_path / "lx_anonymizer-0.0.0-py3-none-any.whl"
    _write_wheel(
        wheel,
        {"lx_anonymizer/frame_cleaner/cleaner.py": "class FrameCleaner: pass\n"},
        metadata=(
            "Metadata-Version: 2.4\nName: lx-anonymizer\nVersion: 0.0.0\n"
            f"Requires-Dist: {requirement}\n"
        ),
    )
    errors = audit_distribution.audit_artifact(wheel)
    assert len(errors) == 1
    assert f"forbidden base dependency {requirement!r}" in errors[0]


def test_distribution_audit_requires_native_type_stub(tmp_path: Path) -> None:
    audit_distribution = _load_audit_module()
    wheel = tmp_path / "lx_anonymizer-0.0.0-py3-none-any.whl"
    _write_wheel(
        wheel,
        {"lx_anonymizer/frame_cleaner/cleaner.py": "class FrameCleaner: pass\n"},
        include_stub=False,
    )
    errors = audit_distribution.audit_artifact(wheel)
    assert errors == [f"{wheel}: wheel is missing the native type stub {NATIVE_STUB}"]


@pytest.mark.parametrize(
    "member",
    [
        "Cargo.toml",
        "Cargo.lock",
        "rust/lx-anonymizer-native/src/lib.rs",
        "lx_anonymizer/_lx_anonymizer_native.so",
        "other/lx_anonymizer/_lx_anonymizer_native.abi3.so",
    ],
)
def test_wheel_rejects_rust_inputs_and_extra_binaries(
    tmp_path: Path, member: str
) -> None:
    wheel = tmp_path / "bad.whl"
    _write_wheel(wheel, {"lx_anonymizer/frame_cleaner/cleaner.py": "", member: ""})
    errors = _load_audit_module().audit_artifact(wheel)
    assert len(errors) == 1
    assert member in errors[0]

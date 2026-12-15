"""Process-level fault injection for FFmpeg/FFprobe ownership (port phase 5).

Fake tools on ``PATH`` (``tests/media_tool_fakes.py``) are killed, hang past
their deadline, never open a FIFO, or leave partial output. The assertions
are the video import concurrency contract: bounded waits, the whole process
group terminated and reaped, loud failures and no partial candidate left
behind.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from lx_dtypes.models.contracts.video_processing import VideoEncoderConfig

from lx_anonymizer._native import native
from lx_anonymizer.anonymization.masking import MaskApplication
from lx_anonymizer.config import settings
from lx_anonymizer.frame_cleaner.video import FrameCleanerVideoMixin
from lx_anonymizer.video_processing import video_utils
from lx_anonymizer.video_processing.ffmpeg_filters import build_frame_drop_filters
from lx_anonymizer.video_processing.media_process import video_attempt
from lx_anonymizer.video_processing.video_encoder import VideoEncoder
from lx_anonymizer.video_processing.video_processor import VideoProcessor
from tests.media_tool_fakes import (
    FakeMediaTools,
    install_fake_media_tools,
    wait_until_gone,
)

pytestmark = pytest.mark.ffmpeg

REAL_DETECT_VIDEO_FORMAT = video_utils.detect_video_format
UNKNOWN = video_utils.UNKNOWN_VIDEO_FORMAT.model_dump()
FAILURES: tuple[type[BaseException], ...] = (
    RuntimeError,
    ValueError,
    OSError,
    subprocess.SubprocessError,
)


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeMediaTools:
    fakes = install_fake_media_tools(tmp_path, monkeypatch)
    fakes.set("FAKE_NVENC", "0")
    return fakes


class _VideoCleaner(FrameCleanerVideoMixin):
    def __init__(self) -> None:
        self.execution_hooks = None
        self.video_encoder = VideoEncoder()
        self.video_processor = VideoProcessor(self.video_encoder)
        self.preferred_encoder = VideoEncoderConfig.model_validate(
            self.video_encoder.preferred_encoder
        )
        self.build_encoder_cmd = self.video_encoder.build_encoder_cmd


def _mask_application() -> MaskApplication:
    return MaskApplication(preferred_encoder={"type": "cpu"})


Operation = Callable[[Path, Path], object]


def _processor_mask(source: Path, output: Path) -> object:
    return VideoProcessor(VideoEncoder()).mask_video(
        source, {"x": 10, "y": 0, "width": 100, "height": 1080}, output
    )


def _processor_remove(source: Path, output: Path) -> object:
    return VideoProcessor(VideoEncoder()).remove_frames_streaming(
        source, [1, 2], output
    )


def _processor_reencode(source: Path, output: Path) -> object:
    return VideoProcessor(VideoEncoder()).stream_copy_video(
        source, output, {"can_stream_copy": False, "pixel_format": "yuv420p"}
    )


def _streaming_mask(source: Path, output: Path) -> object:
    return _mask_application().mask_video_streaming(source, {}, output)


def _cleaner_remove(source: Path, output: Path) -> object:
    return _VideoCleaner().remove_frames_from_video_streaming(source, [1, 2], output)


OPERATIONS: dict[str, Operation] = {
    "processor_mask": _processor_mask,
    "processor_remove": _processor_remove,
    "processor_reencode": _processor_reencode,
    "streaming_mask": _streaming_mask,
    "cleaner_remove": _cleaner_remove,
}


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    return source, tmp_path / "out.mp4"


def _outcome(operation: Operation, source: Path, output: Path) -> object:
    try:
        return operation(source, output)
    except FAILURES as error:
        return error


# ---------------------------------------------------------------- failure is never success


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        (name, mode)
        for name in sorted(OPERATIONS)
        for mode in ("fail", "kill_self", "empty")
    ],
)
def test_failed_ffmpeg_is_never_reported_as_success(
    tools: FakeMediaTools, tmp_path: Path, name: str, mode: str
) -> None:
    tools.mode(mode)
    source, output = _paths(tmp_path)
    assert _outcome(OPERATIONS[name], source, output) is not True
    assert source.read_bytes() == b"source", "the input is never touched"


@pytest.mark.parametrize("mode", ["fail", "kill_self"])
@pytest.mark.parametrize("name", sorted(OPERATIONS))
def test_failed_ffmpeg_raises_and_removes_partial_output(
    tools: FakeMediaTools, tmp_path: Path, name: str, mode: str
) -> None:
    tools.mode(mode)
    source, output = _paths(tmp_path)
    with pytest.raises(FAILURES):
        OPERATIONS[name](source, output)
    assert not output.exists()


def test_killed_ffmpeg_raises_process_error(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    tools.mode("kill_self")
    source, output = _paths(tmp_path)
    with pytest.raises(RuntimeError):
        _processor_remove(source, output)


# ---------------------------------------------------------------- hung processes


def test_hung_ffprobe_is_bounded_and_reaped(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    tools.set("FAKE_PROBE_MODE", "hang")
    start = time.monotonic()
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4", timeout_seconds=0.5) == UNKNOWN
    assert time.monotonic() - start < 3.0
    assert wait_until_gone(tools.pid("ffprobe.pid"))


def test_hung_ffprobe_process_group_is_terminated(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    tools.set("FAKE_PROBE_MODE", "hang_group")
    start = time.monotonic()
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4", timeout_seconds=0.5) == UNKNOWN
    elapsed = time.monotonic() - start
    grandchild = tools.pid("grandchild.pid")
    assert elapsed < 3.0
    assert wait_until_gone(grandchild)


@pytest.mark.slow
def test_hung_ffmpeg_child_is_reaped_after_deadline(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "LLM_TIMEOUT", 1)  # deadline max(10, 1 * 10) s
    tools.mode("hang")
    source, output = _paths(tmp_path)
    start = time.monotonic()
    assert _outcome(_cleaner_remove, source, output) is not True
    assert time.monotonic() - start < 20.0
    assert wait_until_gone(tools.pid("ffmpeg.pid"))


@pytest.mark.slow
def test_hung_ffmpeg_raises_and_removes_partial_output(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "LLM_TIMEOUT", 1)
    tools.mode("hang")
    source, output = _paths(tmp_path)
    with pytest.raises(FAILURES):
        _cleaner_remove(source, output)
    assert not output.exists()


# ---------------------------------------------------------------- named pipe


def test_fifo_reader_that_never_opens_is_bounded(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    """The reader hangs without opening the FIFO; the writer blocks in open()."""
    tools.mode("hang")
    source, output = _paths(tmp_path)
    start = time.monotonic()
    with video_attempt(output, "fifo-test") as attempt:
        fifo = Path(attempt.create_fifo("stream", ".mkv"))
        handle = attempt.claim_output(output, False)
        writer, reader = native.video_named_pipe_argv(
            "inline", "select=1", source, fifo, output
        )
        with pytest.raises(FAILURES):
            attempt.run_fifo_pipeline(writer, reader, handle, 1)
    assert time.monotonic() - start < 15.0
    assert wait_until_gone(tools.pid("writer.pid"))
    assert wait_until_gone(tools.pid("ffmpeg.pid"))
    assert not fifo.exists() and not fifo.parent.exists()


# ---------------------------------------------------------------- KeyboardInterrupt


def _interrupt_soon(delay: float) -> threading.Timer:
    timer = threading.Timer(delay, os.kill, args=(os.getpid(), signal.SIGINT))
    timer.start()
    return timer


def _interrupted_long_removal(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    temp_root = tmp_path / "system-tmp"
    temp_root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temp_root))
    tools.mode("hang")
    source, output = _paths(tmp_path)
    frames = list(range(0, 2000, 2))
    assert len(build_frame_drop_filters(frames, 30.0).video_filter) >= 8000
    timer = _interrupt_soon(1.0)
    try:
        with pytest.raises(KeyboardInterrupt):
            _VideoCleaner().remove_frames_from_video_streaming(source, frames, output)
    finally:
        timer.cancel()
    return output


def test_keyboard_interrupt_terminates_ffmpeg(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _interrupted_long_removal(tools, tmp_path, monkeypatch)
    assert wait_until_gone(tools.pid("ffmpeg.pid"))


def test_keyboard_interrupt_removes_filter_scripts(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _interrupted_long_removal(tools, tmp_path, monkeypatch)
    assert not list(tmp_path.rglob("*.ffscript"))


def test_keyboard_interrupt_removes_partial_output(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _interrupted_long_removal(tools, tmp_path, monkeypatch)
    assert not output.exists()

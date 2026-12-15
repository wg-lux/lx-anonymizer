"""Fake ``ffmpeg``/``ffprobe`` executables for facade-level video tests.

The fakes are real executables placed first on ``PATH``, so the tests hold for
any implementation that spawns the bare tool names (the Python subprocess
bodies today, the native process owner after the Rust port). Behaviour is
selected through environment variables:

* ``FAKE_MEDIA_LOG``: append ``[tool, *argv]`` as one JSON line per call;
* ``FAKE_MEDIA_MODE``: ``ok`` (write ``fake-output`` to the last argument),
  ``empty``, ``fail`` (partial output, exit 1), ``kill_self`` (partial output,
  SIGKILL), ``hang`` (partial output, sleep) or ``hang_group`` (partial output,
  a grandchild sleeping in the same process group, SIGTERM ignored) or
  ``fail_first`` (fail once, then ``ok``); a Matroska named-pipe writer always
  blocks opening its FIFO until a reader appears;
* ``FAKE_MEDIA_PID_DIR``: where ``hang*`` modes record ``<tool>.pid`` and
  ``grandchild.pid``;
* ``FAKE_NVENC``: ``1`` makes the NVENC probe succeed;
* ``FAKE_PROBE_JSON`` / ``FAKE_RATE_JSON`` / ``FAKE_TIME_BASE`` / ``FAKE_PROBE_EXIT``
  / ``FAKE_PROBE_MODE``: FFprobe output, exit status and ``hang``/``hang_group``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from lx_anonymizer._native import native

DEFAULT_FORMAT_JSON = json.dumps(
    {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "pix_fmt": "yuv420p",
                "width": 1920,
                "height": 1080,
            }
        ],
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
    }
)

_FAKE_PROGRAM = r"""
import json, os, signal, subprocess, sys, time

name = os.path.basename(sys.argv[0])
args = sys.argv[1:]
log = os.environ.get("FAKE_MEDIA_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps([name, *args]) + "\n")
pid_dir = os.environ.get("FAKE_MEDIA_PID_DIR")


def record(filename, pid):
    if pid_dir:
        with open(os.path.join(pid_dir, filename), "w", encoding="utf-8") as handle:
            handle.write(str(pid))


def hang(group):
    record(name + ".pid", os.getpid())
    if group:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child = subprocess.Popen(["sleep", "4"])
        record("grandchild.pid", child.pid)
    time.sleep(60)
    sys.exit(0)


if name == "ffprobe":
    mode = os.environ.get("FAKE_PROBE_MODE", "ok")
    if mode in ("hang", "hang_group"):
        hang(mode == "hang_group")
    if "stream=time_base" in args:
        sys.stdout.write(os.environ.get("FAKE_TIME_BASE", "1/600") + "\n")
    elif "stream=avg_frame_rate,r_frame_rate" in args:
        sys.stdout.write(
            os.environ.get("FAKE_RATE_JSON", '{"streams":[{"avg_frame_rate":"30/1"}]}')
        )
    else:
        path = os.environ.get("FAKE_PROBE_JSON")
        if path:
            with open(path, "rb") as handle:
                sys.stdout.buffer.write(handle.read())
        else:
            sys.stdout.write(os.environ["FAKE_DEFAULT_FORMAT_JSON"])
    sys.stdout.flush()
    sys.exit(int(os.environ.get("FAKE_PROBE_EXIT", "0")))

if "h264_nvenc" in args and args[-1] == "-":
    sys.exit(0 if os.environ.get("FAKE_NVENC") == "1" else 1)

mode = os.environ.get("FAKE_MEDIA_MODE", "ok")
output = args[-1] if args else "-"

if "matroska" in args:
    # Named-pipe writer: block in open() until a reader opens the FIFO.
    record("writer.pid", os.getpid())
    with open(output, "wb") as fifo:
        fifo.write(b"matroska")
    sys.exit(0)

if mode == "fail_first":
    marker = os.path.join(pid_dir or ".", "failed-once")
    if os.path.exists(marker):
        mode = "ok"
    else:
        open(marker, "w").close()
        mode = "fail"


def write(content):
    if output != "-":
        with open(output, "wb") as handle:
            handle.write(content)


if mode == "ok":
    write(b"fake-output")
    sys.exit(0)
if mode == "empty":
    write(b"")
    sys.exit(0)
write(b"partial")
if mode == "fail":
    sys.stderr.write("fake failure\n")
    sys.exit(1)
if mode == "kill_self":
    os.kill(os.getpid(), signal.SIGKILL)
if mode in ("hang", "hang_group"):
    hang(mode == "hang_group")
sys.exit(97)
"""


@dataclass(frozen=True)
class FakeMediaTools:
    """Handles to the installed fakes."""

    bin_dir: Path
    log: Path
    pid_dir: Path
    monkeypatch: pytest.MonkeyPatch

    def calls(self, tool: str | None = None) -> list[list[str]]:
        if not self.log.exists():
            return []
        entries: list[list[str]] = []
        for line in self.log.read_text(encoding="utf-8").splitlines():
            raw: object = json.loads(line)
            assert isinstance(raw, list)
            entry = [str(part) for part in cast(list[object], raw)]
            if tool is None or entry[0] == tool:
                entries.append(entry)
        return entries

    def ffmpeg_calls(self) -> list[list[str]]:
        """FFmpeg argv lists (program name included as ``ffmpeg``)."""
        return [
            call
            for call in self.calls("ffmpeg")
            if not ("h264_nvenc" in call and call[-1] == "-")
        ]

    def set(self, name: str, value: str) -> None:
        self.monkeypatch.setenv(name, value)

    def mode(self, value: str) -> None:
        self.set("FAKE_MEDIA_MODE", value)

    def probe_json(self, payload: str | bytes) -> None:
        path = self.bin_dir / "probe.json"
        path.write_bytes(payload.encode() if isinstance(payload, str) else payload)
        self.set("FAKE_PROBE_JSON", str(path))

    def pid(self, filename: str, timeout: float = 5.0) -> int:
        path = self.pid_dir / filename
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.exists() and path.read_text(encoding="utf-8").strip():
                return int(path.read_text(encoding="utf-8"))
            time.sleep(0.01)
        raise AssertionError(f"{filename} was never written")


def install_fake_media_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> FakeMediaTools:
    bin_dir = tmp_path / "fake-bin"
    pid_dir = tmp_path / "fake-pids"
    bin_dir.mkdir()
    pid_dir.mkdir()
    program = f"#!{sys.executable}\n{_FAKE_PROGRAM}"
    for tool in ("ffmpeg", "ffprobe"):
        path = bin_dir / tool
        path.write_text(program, encoding="utf-8")
        path.chmod(0o755)
    log = tmp_path / "fake-media.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_MEDIA_LOG", str(log))
    monkeypatch.setenv("FAKE_MEDIA_PID_DIR", str(pid_dir))
    monkeypatch.setenv("FAKE_DEFAULT_FORMAT_JSON", DEFAULT_FORMAT_JSON)
    for name in (
        "FAKE_MEDIA_MODE",
        "FAKE_NVENC",
        "FAKE_PROBE_JSON",
        "FAKE_RATE_JSON",
        "FAKE_TIME_BASE",
        "FAKE_PROBE_EXIT",
        "FAKE_PROBE_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    return FakeMediaTools(
        bin_dir=bin_dir, log=log, pid_dir=pid_dir, monkeypatch=monkeypatch
    )


def process_alive(pid: int) -> bool:
    """True while ``pid`` exists and is not a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def wait_until_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process_alive(pid):
            return True
        time.sleep(0.02)
    return False


def patch_owned_encoder(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[list[str]], object]
) -> None:
    def execute(
        _attempt: native.VideoAttemptResources,
        argv: list[str],
        _timeout_seconds: float,
        _stdout_limit: int,
    ) -> tuple[bytes, bytes]:
        run(argv)
        return b"", b""

    monkeypatch.setattr(native.VideoAttemptResources, "run", execute)

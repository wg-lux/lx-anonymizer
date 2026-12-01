"""Owned FFmpeg/FFprobe execution for the video facades.

Every media process runs through the native process owner
(``rust/crates/lx-video``): its own process group, standard input closed, a
deadline, then ``SIGTERM``, ``SIGKILL`` after a grace period and a bounded
reap. Waits release the GIL and deliver ``KeyboardInterrupt``. Candidate
outputs, filter scripts and FIFOs belong to one ``VideoAttemptResources`` per
call, created inside the output's caller-owned directory and closed
deterministically; a failure removes the partial candidate. There is no
registry, persistence, retry or publication here.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from lx_anonymizer._lx_anonymizer_native import (
    NativeProcessError,
    VideoAttemptResources,
)
from lx_anonymizer._native import native
from lx_anonymizer.runtime_types import VideoExecutionHooks

TERMINATION_GRACE_SECONDS = 5.0
REAP_TIMEOUT_SECONDS = 5.0
FFPROBE_STDOUT_LIMIT_BYTES = 16 * 1024 * 1024
ENCODER_STDOUT_LIMIT_BYTES = 64 * 1024


def run_media_command(
    argv: Sequence[str],
    timeout_seconds: float,
    *,
    stdout_limit_bytes: int = FFPROBE_STDOUT_LIMIT_BYTES,
) -> bytes:
    """Run one owned command to a zero exit status and return its stdout.

    Raises ``NativeProcessError`` on spawn failure, non-zero exit, signal,
    deadline or oversized output; the process group is gone when it raises.
    """
    stdout, _stderr_tail = native.video_run_command(
        list(argv), timeout_seconds, stdout_limit_bytes
    )
    return stdout


@contextmanager
def video_attempt(
    output_video: Path, purpose: str
) -> Generator[VideoAttemptResources, None, None]:
    """One resource owner for one candidate, closed on every exit path.

    The private directory lives beside ``output_video`` (the caller's attempt
    directory). On failure the original exception propagates; a cleanup
    failure is attached as a note instead of replacing it.
    """
    resources = native.video_attempt_resources(
        f"{purpose}-{uuid.uuid4().hex[:12]}",
        output_video.parent,
        TERMINATION_GRACE_SECONDS,
        REAP_TIMEOUT_SECONDS,
    )
    try:
        yield resources
    except BaseException as primary:
        try:
            resources.close()
        except NativeProcessError as cleanup:
            primary.add_note(f"video attempt cleanup also failed: {cleanup}")
        raise
    resources.close()


def encode_candidate(
    attempt: VideoAttemptResources,
    output: int,
    argv: Sequence[str],
    timeout_seconds: float,
    hooks: VideoExecutionHooks | None,
    verify: Callable[[], None] | None = None,
) -> int:
    """Run an encoder command into a claimed output, verify and commit it.

    With host hooks the host executes the library-built argv under its own
    process policy; otherwise the attempt owns the process. Returns the
    committed size. Any failure leaves the output pending, so the enclosing
    ``video_attempt`` removes it.
    """
    if hooks is None:
        attempt.run(list(argv), timeout_seconds, ENCODER_STDOUT_LIMIT_BYTES)
    else:
        hooks.run_encoder(list(argv))
    if verify is not None:
        verify()
    return attempt.commit_output(output)

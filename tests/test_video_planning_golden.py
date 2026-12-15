"""Parity goldens for the video planning facades (Rust port phases 4 and 5).

Every test drives a public facade. FFmpeg and FFprobe are replaced by fake
executables on ``PATH`` (``tests/media_tool_fakes.py``), so the goldens hold
for the Python bodies and for the native implementation that replaces them.
The tests pin contract behaviour that the original
Python violated; the port must make them pass.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from lx_dtypes.models.contracts.video_processing import VideoEncoderConfig

from lx_anonymizer.anonymization.detector_video_masking import DetectorVideoMasker
from lx_anonymizer.anonymization.masking import MaskApplication, MaskMode
from lx_anonymizer.config import settings
from lx_anonymizer.frame_cleaner.video import FrameCleanerVideoMixin
from lx_anonymizer.runtime_types import VideoExecutionHooks
from lx_anonymizer.video_processing import video_utils
from lx_anonymizer.video_processing.analysis_budget import (
    FrameAnalysisBudgetExceeded,
    check_analysis_budget,
    metadata_probe_frames,
    validate_analysis_budget,
)
from lx_anonymizer.video_processing.ffmpeg_filters import (
    build_frame_drop_filters,
    frame_ranges,
    validated_frame_rate,
)
from lx_anonymizer.video_processing.video_encoder import VideoEncoder
from lx_anonymizer.video_processing.video_processor import VideoProcessor
from tests.media_tool_fakes import FakeMediaTools, install_fake_media_tools

# Captured at import, before the autouse conftest fixture patches the module
# attribute for the duration of each test.
REAL_DETECT_VIDEO_FORMAT = video_utils.detect_video_format

CPU_BALANCED = [
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "18",
    "-profile:v",
    "high",
]
CPU_FAST = ["-c:v", "libx264", "-preset", "faster", "-crf", "20", "-profile:v", "high"]
CPU_FALLBACK = [
    "-c:v",
    "libx264",
    "-preset",
    "ultrafast",
    "-crf",
    "23",
    "-profile:v",
    "high",
]
TIMESTAMPS_600 = [
    "-fps_mode",
    "passthrough",
    "-enc_time_base",
    "demux",
    "-video_track_timescale",
    "600",
]


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeMediaTools:
    return install_fake_media_tools(tmp_path, monkeypatch)


def _probe_result(mock: MagicMock, width: int = 1920, height: int = 1080) -> None:
    mock.return_value = {
        "video_codec": "h264",
        "pixel_format": "yuv420p",
        "width": width,
        "height": height,
        "has_audio": True,
        "container": "mov,mp4,m4a,3gp,3g2,mj2",
        "can_stream_copy": True,
    }


# ---------------------------------------------------------------- filters


@pytest.mark.parametrize(
    ("frames", "rate", "video", "audio"),
    [
        ([], 30.0, "select='1'", "aselect='1'"),
        (
            [12, 10, 11, 10, 40],
            30.0,
            "select='not(eq(n\\,10)+eq(n\\,11)+eq(n\\,12)+eq(n\\,40))'",
            "aselect='not(between(t\\,0.333333333\\,0.433333333)+between(t\\,1.333333333\\,1.366666667))'",
        ),
        (
            [*range(70), 100],
            25.0,
            "select='not(between(n\\,0\\,69)+eq(n\\,100))'",
            "aselect='not(between(t\\,0\\,2.8)+between(t\\,4\\,4.04))'",
        ),
        (
            [0, 1],
            30000 / 1001,
            "select='not(eq(n\\,0)+eq(n\\,1))'",
            "aselect='not(between(t\\,0\\,0.066733333))'",
        ),
        (
            [0],
            1024.0,
            "select='not(eq(n\\,0))'",
            "aselect='not(between(t\\,0\\,0.000976562))'",
        ),
        (
            [3],
            7,
            "select='not(eq(n\\,3))'",
            "aselect='not(between(t\\,0.428571429\\,0.571428571))'",
        ),
    ],
)
def test_frame_drop_filter_goldens(
    frames: list[int], rate: float, video: str, audio: str
) -> None:
    filters = build_frame_drop_filters(frames, rate)
    assert (filters.video_filter, filters.audio_filter) == (video, audio)


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        ([], []),
        ([5, 1, 2, 3, 7, 8], [(1, 3), (5, 5), (7, 8)]),
        ([4, 4, 4], [(4, 4)]),
    ],
)
def test_frame_range_goldens(
    indices: list[int], expected: list[tuple[int, int]]
) -> None:
    assert frame_ranges(indices) == expected


@pytest.mark.parametrize("frames", [[-1], [3, -2, -1]])
def test_frame_drop_filters_reject_negative_indices(frames: list[int]) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build_frame_drop_filters(frames, 30.0)


@pytest.mark.parametrize("rate", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_frame_drop_filters_reject_invalid_rate(rate: float) -> None:
    with pytest.raises(ValueError, match="positive finite"):
        validated_frame_rate(rate)
    with pytest.raises(ValueError, match="positive finite"):
        build_frame_drop_filters([], rate)


# ---------------------------------------------------------------- budget


@pytest.mark.parametrize(
    ("total", "maximum", "expected"),
    [
        (1, 128, [0]),
        (2, 2, [0, 1]),
        (5, 3, [0, 2, 4]),
        (7, 3, [0, 3, 6]),
        (10, 4, [0, 2, 4, 9]),
        (100, 5, [0, 24, 49, 74, 99]),
        (1000, 9, [0, 124, 249, 374, 499, 624, 749, 874, 999]),
    ],
)
def test_metadata_probe_goldens(total: int, maximum: int, expected: list[int]) -> None:
    assert sorted(metadata_probe_frames(total, maximum)) == expected


def test_metadata_probes_are_bounded() -> None:
    probes = metadata_probe_frames(100_000)
    assert len(probes) == 128 and {0, 99_999} <= probes


@pytest.mark.parametrize(("total", "maximum"), [(0, 128), (-1, 128), (5, 1), (5, -3)])
def test_metadata_probes_reject_invalid_input(total: int, maximum: int) -> None:
    with pytest.raises(ValueError):
        metadata_probe_frames(total, maximum)


@pytest.mark.parametrize(
    ("total", "completed", "elapsed", "maximum", "project", "reason"),
    [
        (100, 10, 10.0, 60.0, True, None),
        (1000, 31, 90.0, 100.0, True, None),
        (1000, 32, 29.0, 100.0, True, None),
        (100, 100, 59.9, 60.0, True, None),
        (1000, 32, 30.0, 100.0, True, "projected_deadline_exceeded"),
        (1000, 32, 30.0, 100.0, False, None),
        (10, 0, 60.0, 60.0, True, "deadline_exceeded"),
        (10, 10, 61.0, 60.0, False, "deadline_exceeded"),
    ],
)
def test_budget_decision_goldens(
    total: int,
    completed: int,
    elapsed: float,
    maximum: float,
    project: bool,
    reason: str | None,
) -> None:
    def check() -> None:
        check_analysis_budget(
            total_frames=total,
            completed_frames=completed,
            elapsed_seconds=elapsed,
            maximum_seconds=maximum,
            project_completion=project,
        )

    if reason is None:
        check()
        return
    with pytest.raises(FrameAnalysisBudgetExceeded) as raised:
        check()
    assert raised.value.reason == reason
    assert isinstance(raised.value, TimeoutError)


@pytest.mark.parametrize(
    ("total", "completed", "elapsed", "maximum"),
    [
        (0, 0, 1.0, 10.0),
        (10, 11, 1.0, 10.0),
        (10, -1, 1.0, 10.0),
        (10, 1, -1.0, 10.0),
        (10, 1, math.nan, 10.0),
        (10, 1, math.inf, 10.0),
        (10, 1, 1.0, 0.0),
        (10, 1, 1.0, math.nan),
        (10, 1, 1.0, math.inf),
    ],
)
def test_budget_rejects_invalid_progress(
    total: int, completed: int, elapsed: float, maximum: float
) -> None:
    with pytest.raises(ValueError):
        check_analysis_budget(
            total_frames=total,
            completed_frames=completed,
            elapsed_seconds=elapsed,
            maximum_seconds=maximum,
        )


@pytest.mark.parametrize("maximum", [0.0, -1.0, math.nan, math.inf])
def test_validate_budget_rejects(maximum: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        validate_analysis_budget(maximum)


# ---------------------------------------------------------------- ffprobe parsing

UNKNOWN = {
    "video_codec": "unknown",
    "pixel_format": "unknown",
    "width": 0,
    "height": 0,
    "has_audio": True,
    "container": "unknown",
    "can_stream_copy": False,
}


def _format(**fields: object) -> dict[str, object]:
    return {**UNKNOWN, **fields}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "pix_fmt": "yuv420p",
                        "width": 1920,
                        "height": 1080,
                    },
                    {"codec_type": "audio", "codec_name": "aac"},
                ],
                "format": {"format_name": "mov,mp4"},
            },
            _format(
                video_codec="h264",
                pixel_format="yuv420p",
                width=1920,
                height=1080,
                container="mov,mp4",
                can_stream_copy=True,
            ),
        ),
        (
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "hevc",
                        "pix_fmt": "yuv420p10le",
                    }
                ]
            },
            _format(video_codec="hevc", pixel_format="yuv420p10le", has_audio=False),
        ),
        (
            {
                "streams": [
                    {"codec_type": "video", "codec_name": "vp9", "pix_fmt": "yuv420p"},
                    {"codec_type": "audio", "codec_name": "opus"},
                    {"codec_type": "audio", "codec_name": "pcm_s16le"},
                ]
            },
            _format(video_codec="vp9", pixel_format="yuv420p"),
        ),
        (
            {"streams": [{"codec_type": "video", "codec_name": "AV1"}]},
            _format(video_codec="AV1", has_audio=False, can_stream_copy=True),
        ),
        (
            {
                "streams": [
                    3,
                    "x",
                    {
                        "codec_type": "video",
                        "codec_name": " HEVC ",
                        "width": "0640",
                        "height": " +48 ",
                    },
                ]
            },
            _format(video_codec="HEVC", width=640, height=48, has_audio=False),
        ),
        ([1, 2], _format(has_audio=False)),
        ({"streams": {"codec_type": "video"}, "format": []}, _format(has_audio=False)),
        ({}, _format(has_audio=False)),
        (
            {"streams": [{"codec_type": "data", "codec_name": "bin_data"}]},
            _format(has_audio=False),
        ),
        ({"streams": [{"codec_type": "video", "width": -1}]}, UNKNOWN),
        ({"streams": [{"codec_type": "video", "width": 640.0}]}, UNKNOWN),
        ({"streams": [{"codec_type": "video", "width": True}]}, UNKNOWN),
        ({"streams": [{"codec_type": "video", "width": None}]}, UNKNOWN),
        ({"streams": [{"codec_type": "video", "width": "6_4_"}]}, UNKNOWN),
    ],
)
def test_detect_video_format_goldens(
    tools: FakeMediaTools, tmp_path: Path, payload: object, expected: dict[str, object]
) -> None:
    tools.probe_json(json.dumps(payload))
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4") == expected


@pytest.mark.parametrize("raw", [b"", b"{", b"not json", b"\xff\xfe{}"])
def test_detect_video_format_malformed_json_is_unknown(
    tools: FakeMediaTools, tmp_path: Path, raw: bytes
) -> None:
    tools.probe_json(raw)
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4") == UNKNOWN


def test_detect_video_format_probe_failure_is_unknown(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    tools.set("FAKE_PROBE_EXIT", "1")
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4") == UNKNOWN


def test_detect_video_format_argv(tools: FakeMediaTools, tmp_path: Path) -> None:
    REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4")
    assert tools.calls("ffprobe") == [
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(tmp_path / "v.mp4"),
        ]
    ]


@pytest.mark.parametrize("codec", [None, 264, True, ["h264"]])
def test_non_text_codec_names_are_rejected(
    tools: FakeMediaTools, tmp_path: Path, codec: object
) -> None:
    tools.probe_json(
        json.dumps({"streams": [{"codec_type": "video", "codec_name": codec}]})
    )
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4") == UNKNOWN


def test_deeply_nested_probe_json_is_unknown(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    tools.probe_json("[" * 200_000 + "]" * 200_000)
    assert REAL_DETECT_VIDEO_FORMAT(tmp_path / "v.mp4") == UNKNOWN


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("30000/1001", 30000 / 1001),
        ("24000/1001", 24000 / 1001),
        ("30", 30.0),
        (" 25 ", 25.0),
        ("29.97", 29.97),
        ("1_0", 10.0),
        ("3e1", 30.0),
        (25, 25.0),
        (29.97, 29.97),
        ("0/0", None),
        ("N/A", None),
        ("n/a", None),
        ("", None),
        ("-30", None),
        ("0", None),
        ("30/0", None),
        ("inf", None),
        ("nan", None),
        (None, None),
        (True, None),
        (False, None),
        (-1, None),
        (0, None),
        (math.inf, None),
        (["30"], None),
    ],
)
def test_parse_frame_rate_goldens(value: object, expected: float | None) -> None:
    assert video_utils.parse_frame_rate(value) == expected


def test_parse_frame_rate_overflow_is_none() -> None:
    assert video_utils.parse_frame_rate("1e400") is None


@pytest.mark.parametrize(
    ("payload", "default", "expected"),
    [
        ('{"streams":[{"avg_frame_rate":"30000/1001"}]}', 30.0, 30000 / 1001),
        ('{"streams":[{"avg_frame_rate":"0/0","r_frame_rate":"25/1"}]}', 30.0, 25.0),
        ('{"streams":[{"avg_frame_rate":"0/0"}]}', 30.0, 30.0),
        ('{"streams":[{"avg_frame_rate":"0/0"}]}', 12.5, 12.5),
        ('{"streams":[{"avg_frame_rate":"0/0"}]}', -1.0, 30.0),
        ('{"streams":[{"avg_frame_rate":"0/0"}]}', math.nan, 30.0),
        ('{"streams":[]}', 30.0, 30.0),
        ('{"streams":[7,{"avg_frame_rate":"50/1"}]}', 30.0, 50.0),
        ("[]", 30.0, 30.0),
        ("not json", 30.0, 30.0),
    ],
)
def test_detect_video_frame_rate_goldens(
    tools: FakeMediaTools, tmp_path: Path, payload: str, default: float, expected: float
) -> None:
    tools.set("FAKE_RATE_JSON", payload)
    assert (
        video_utils.detect_video_frame_rate(
            tmp_path / "v.mp4", default_frame_rate=default
        )
        == expected
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1/600", Fraction(1, 600)),
        ("1/90000", Fraction(1, 90000)),
        ("1001/30000", Fraction(1001, 30000)),
        (" 2/1200 \n1/30", Fraction(1, 600)),
        ("0.001", Fraction(1, 1000)),
    ],
)
def test_detect_video_time_base_is_exact(
    tools: FakeMediaTools, tmp_path: Path, raw: str, expected: Fraction
) -> None:
    tools.set("FAKE_TIME_BASE", raw)
    assert video_utils.detect_video_time_base(tmp_path / "v.mp4") == expected


@pytest.mark.parametrize("raw", ["", "N/A", "0/1", "-1/600", "1/0", "abc"])
def test_detect_video_time_base_never_guesses(
    tools: FakeMediaTools, tmp_path: Path, raw: str
) -> None:
    tools.set("FAKE_TIME_BASE", raw)
    with pytest.raises(ValueError):
        video_utils.detect_video_time_base(tmp_path / "v.mp4")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1/600", TIMESTAMPS_600),
        ("1/90000", [*TIMESTAMPS_600[:4], "-video_track_timescale", "90000"]),
        ("1001/30000", TIMESTAMPS_600[:4]),
        ("N/A", TIMESTAMPS_600[:4]),
    ],
)
def test_timestamp_preserving_output_args_goldens(
    tools: FakeMediaTools, tmp_path: Path, raw: str, expected: list[str]
) -> None:
    tools.set("FAKE_TIME_BASE", raw)
    assert video_utils.timestamp_preserving_output_args(tmp_path / "v.mp4") == expected


@pytest.mark.parametrize(
    ("video", "audio", "expected"),
    [
        ({"codec_name": "H264", "pix_fmt": "yuv420p"}, [{"codec_name": "AAC"}], True),
        ({"codec_name": "av1"}, [], True),
        ({"codec_name": "mpeg4", "pix_fmt": "yuv420p"}, [], False),
        ({"codec_name": "h264"}, [{"codec_name": "pcm_s16le"}], False),
        ({"codec_name": "h264", "pix_fmt": "yuv420p10le"}, [], False),
        ({"codec_name": "h264", "pix_fmt": "yuv422p"}, [], False),
        ({"codec_name": "h264", "pix_fmt": "yuv420p12le"}, [], False),
        ({}, [], False),
    ],
)
def test_can_use_stream_copy_goldens(
    video: dict[str, object], audio: list[dict[str, object]], expected: bool
) -> None:
    assert video_utils.can_use_stream_copy(video, audio) is expected


# ---------------------------------------------------------------- encoder


@pytest.mark.parametrize(
    ("nvenc", "mode", "fallback", "expected"),
    [
        (False, "balanced", False, CPU_BALANCED),
        (False, "fast", False, CPU_FAST),
        (
            False,
            "quality",
            False,
            ["-c:v", "libx264", "-preset", "slow", "-crf", "15", "-profile:v", "high"],
        ),
        (False, "quality", True, CPU_FALLBACK),
        (
            True,
            "balanced",
            False,
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-cq",
                "20",
                "-gpu",
                "0",
                "-rc",
                "vbr",
                "-profile:v",
                "high",
            ],
        ),
        (
            True,
            "fast",
            False,
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p2",
                "-cq",
                "25",
                "-gpu",
                "0",
                "-rc",
                "vbr",
                "-profile:v",
                "high",
            ],
        ),
        (
            True,
            "quality",
            False,
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p6",
                "-cq",
                "18",
                "-gpu",
                "0",
                "-rc",
                "vbr",
                "-profile:v",
                "high",
            ],
        ),
        (
            True,
            "balanced",
            True,
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-cq",
                "28",
                "-gpu",
                "0",
                "-rc",
                "vbr",
                "-profile:v",
                "high",
            ],
        ),
    ],
)
def test_encoder_argv_goldens(
    tools: FakeMediaTools, nvenc: bool, mode: str, fallback: bool, expected: list[str]
) -> None:
    tools.set("FAKE_NVENC", "1" if nvenc else "0")
    encoder = VideoEncoder()
    assert encoder.nvenc_available is nvenc
    assert encoder.build_encoder_cmd(mode, fallback=fallback) == expected
    assert encoder.preferred_encoder["type"] == ("nvenc" if nvenc else "cpu")
    VideoEncoderConfig.model_validate(encoder.preferred_encoder)


def test_nvenc_probe_argv(tools: FakeMediaTools) -> None:
    VideoEncoder()
    assert tools.calls("ffmpeg") == [
        [
            "ffmpeg",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=256x256:rate=1",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p1",
            "-an",
            "-f",
            "null",
            "-",
        ]
    ]


def test_nvenc_probe_is_monkeypatchable_by_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """endoreg-db patches ``VideoEncoder._detect_nvenc_support`` in its tests."""

    def no_nvenc(self: VideoEncoder) -> bool:
        return False

    monkeypatch.setattr(VideoEncoder, "_detect_nvenc_support", no_nvenc)
    assert VideoEncoder().build_encoder_cmd("balanced") == CPU_BALANCED


def test_unknown_quality_mode_is_rejected(tools: FakeMediaTools) -> None:
    with pytest.raises(ValueError):
        VideoEncoder().build_encoder_cmd("best")


# ---------------------------------------------------------------- mask plans


def _mask_app(monkeypatch: pytest.MonkeyPatch) -> MaskApplication:
    def no_nvenc(self: VideoEncoder) -> bool:
        return False

    monkeypatch.setattr(VideoEncoder, "_detect_nvenc_support", no_nvenc)
    return MaskApplication(preferred_encoder={"type": "cpu"})


def _vf(call: list[str]) -> str:
    return call[call.index("-vf") + 1]


PRESERVE_DEFAULT = (
    "drawbox=0:0:550:ih:color=black@1:t=fill,"
    "drawbox=1900:0:iw-1900:ih:color=black@1:t=fill"
)


@pytest.mark.parametrize(
    ("config", "probed", "mode", "expected_vf"),
    [
        (
            {"x": 550, "y": 0, "width": 1350, "height": 1080},
            (1920, 1080),
            MaskMode.PRESERVE_DIMENSIONS,
            PRESERVE_DEFAULT,
        ),
        (
            {
                "endoscope_image_x": 550,
                "endoscope_image_y": 0,
                "endoscope_image_width": 1350,
                "endoscope_image_height": 1080,
                "image_width": 1920,
                "image_height": 1080,
            },
            (960, 540),
            "preserve_dimensions",
            (
                "drawbox=0:0:275:ih:color=black@1:t=fill,"
                "drawbox=950:0:iw-950:ih:color=black@1:t=fill"
            ),
        ),
        (
            {
                "x": 10,
                "y": 20,
                "width": 100,
                "height": 80,
                "image_width": 200,
                "image_height": 160,
            },
            (200, 160),
            MaskMode.PRESERVE_DIMENSIONS,
            (
                "drawbox=0:0:10:ih:color=black@1:t=fill,drawbox=110:0:iw-110:ih:color=black@1:t=fill,"
                "drawbox=0:0:iw:20:color=black@1:t=fill,drawbox=0:100:iw:ih-100:color=black@1:t=fill"
            ),
        ),
        (
            {"x": 551, "y": 1, "width": 1349, "height": 1079},
            (1920, 1080),
            MaskMode.CROP,
            "crop=1348:1078:552:2",
        ),
        (
            {"x": 550, "y": 0, "width": 5000, "height": 1080},
            (1920, 1080),
            MaskMode.PRESERVE_DIMENSIONS,
            "drawbox=0:0:550:ih:color=black@1:t=fill",
        ),
        (
            {
                "x": "10",
                "y": 4.9,
                "width": 100,
                "height": 80,
                "image_width": 200,
                "image_height": 160,
            },
            (200, 160),
            "preserve_dimensions",
            (
                "drawbox=0:0:10:ih:color=black@1:t=fill,drawbox=110:0:iw-110:ih:color=black@1:t=fill,"
                "drawbox=0:0:iw:4:color=black@1:t=fill,drawbox=0:84:iw:ih-84:color=black@1:t=fill"
            ),
        ),
    ],
)
def test_mask_plan_goldens(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    mock_central_video_format: MagicMock,
    tmp_path: Path,
    config: dict[str, object],
    probed: tuple[int, int],
    mode: MaskMode | str,
    expected_vf: str,
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "out.mp4"
    _probe_result(mock_central_video_format, *probed)
    expected_dims = probed
    if MaskMode(mode) is MaskMode.CROP:
        width, height = (int(part) for part in expected_vf.split("=")[1].split(":")[:2])
        expected_dims = (width, height)

    def probe(path: Path, **_: object) -> dict[str, object]:
        dims = expected_dims if path == output else probed
        return {"width": dims[0], "height": dims[1]}

    mock_central_video_format.side_effect = probe
    assert app.mask_video_streaming(source, config, output, mode=mode) is True
    (call,) = tools.ffmpeg_calls()
    assert call == [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-vf",
        expected_vf,
        *CPU_BALANCED,
        "-an",
        "-fps_mode",
        "passthrough",
        "-movflags",
        "+faststart",
        str(output),
    ]


def test_full_frame_mask_copies_without_hooks(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "out.mp4"
    config = {"x": 0, "y": 0, "width": 1920, "height": 1080}
    assert app.mask_video_streaming(source, config, output) is True
    assert tools.ffmpeg_calls() == [
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-c",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(output),
        ]
    ]


def _recording_hooks(commands: list[list[str]]) -> VideoExecutionHooks:
    def run_encoder(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"host-encoded")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    @contextmanager
    def observe(
        _source: Path, _output: Path
    ) -> Generator[Callable[[int], None], None, None]:
        yield lambda _index: None

    def observe_factory(
        source: Path, output: Path
    ) -> AbstractContextManager[Callable[[int], None]]:
        return observe(source, output)

    return VideoExecutionHooks(
        run_encoder=run_encoder, observe_decoded_frames=observe_factory
    )


def test_full_frame_mask_with_hooks_encodes_null_through_host(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app = _mask_app(monkeypatch)
    commands: list[list[str]] = []
    app.execution_hooks = _recording_hooks(commands)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "out.mp4"
    config = {"x": 0, "y": 0, "width": 1920, "height": 1080}
    assert app.mask_video_streaming(source, config, output) is True
    assert tools.ffmpeg_calls() == []
    (command,) = commands
    assert _vf(command) == "null"
    assert command[-1] == str(output)


@pytest.mark.parametrize(
    "config",
    [
        {"width": 0},
        {"x": 1920},
        {"y": 1080},
    ],
)
def test_unusable_mask_region_reports_failure(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: dict[str, object],
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    assert app.mask_video_streaming(source, config, tmp_path / "out.mp4") is False
    assert tools.ffmpeg_calls() == []


def test_mask_mode_must_be_known(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _mask_app(monkeypatch)
    with pytest.raises(ValueError):
        app.mask_video_streaming(
            tmp_path / "in.mp4", {}, tmp_path / "out.mp4", mode="bogus"
        )


def test_hooks_reject_dimension_changing_crop(tmp_path: Path) -> None:
    """endoreg-db builds the facade with ``__new__`` and only ``execution_hooks``."""
    app = MaskApplication.__new__(MaskApplication)
    app.execution_hooks = _recording_hooks([])
    with pytest.raises(ValueError, match="preserve image dimensions"):
        app.mask_video_streaming(
            Path("input.mp4"), {}, Path("output.mp4"), mode=MaskMode.CROP
        )


@pytest.mark.parametrize("rate", [Fraction(0), Fraction(-30, 1)])
def test_non_positive_source_rate_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rate: Fraction
) -> None:
    app = _mask_app(monkeypatch)
    with pytest.raises(ValueError, match="positive rational"):
        app.mask_video_streaming(
            tmp_path / "in.mp4", {}, tmp_path / "out.mp4", source_frame_rate=rate
        )


def test_collapsed_crop_never_returns_an_unmasked_copy(
    tools: FakeMediaTools, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    with pytest.raises(ValueError):
        app.mask_video_streaming(
            source,
            {"x": 0, "y": 0, "width": 1, "height": 1080},
            tmp_path / "out.mp4",
            mode=MaskMode.CROP,
        )
    assert tools.ffmpeg_calls() == []


def test_non_numeric_mask_coordinate_is_rejected(
    tools: FakeMediaTools, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    with pytest.raises(ValueError):
        app.mask_video_streaming(source, {"x": "abc"}, tmp_path / "out.mp4")


def test_masked_output_dimension_mismatch_fails(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    mock_central_video_format: MagicMock,
    tmp_path: Path,
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "out.mp4"

    def probe(path: Path, **_: object) -> dict[str, object]:
        return {"width": 1280 if path == output else 1920, "height": 1080}

    mock_central_video_format.side_effect = probe
    with pytest.raises((ValueError, RuntimeError)):
        app.mask_video_streaming(source, {}, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("source_dims", "anonymized_dims", "dry_run", "status"),
    [
        ((0, 0), (10, 10), False, "source_unprobeable"),
        ((10, 10), (0, 0), False, "anonymized_unprobeable"),
        ((10, 10), (10, 10), False, "already_valid"),
        ((10, 10), (8, 8), True, "would_repair"),
    ],
)
def test_dimension_backfill_decisions(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    mock_central_video_format: MagicMock,
    tmp_path: Path,
    source_dims: tuple[int, int],
    anonymized_dims: tuple[int, int],
    dry_run: bool,
    status: str,
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "raw.mp4"
    anonymized = tmp_path / "anon.mp4"

    def probe(path: Path, **_: object) -> dict[str, object]:
        dims = source_dims if path == source else anonymized_dims
        return {"width": dims[0], "height": dims[1]}

    mock_central_video_format.side_effect = probe
    result = app.backfill_preserved_dimensions(
        source_video=source,
        anonymized_video=anonymized,
        mask_config={},
        dry_run=dry_run,
    )
    assert (result.status, result.source_dimensions, result.anonymized_dimensions) == (
        status,
        source_dims,
        anonymized_dims,
    )
    assert result.repaired is False
    assert tools.ffmpeg_calls() == []


def test_dimension_backfill_repairs_through_owned_temp(
    tools: FakeMediaTools,
    monkeypatch: pytest.MonkeyPatch,
    mock_central_video_format: MagicMock,
    tmp_path: Path,
) -> None:
    app = _mask_app(monkeypatch)
    source = tmp_path / "raw.mp4"
    source.write_bytes(b"raw")
    anonymized = tmp_path / "anon.mp4"
    anonymized.write_bytes(b"cropped")

    def probe(path: Path, **_: object) -> dict[str, object]:
        width = (
            1350
            if path == anonymized and anonymized.read_bytes() == b"cropped"
            else 1920
        )
        return {"width": width, "height": 1080}

    mock_central_video_format.side_effect = probe
    result = app.backfill_preserved_dimensions(
        source_video=source, anonymized_video=anonymized, mask_config={}
    )
    assert (result.status, result.repaired) == ("repaired", True)
    assert anonymized.read_bytes() == b"fake-output"
    assert sorted(
        path.name for path in tmp_path.iterdir() if path.suffix == ".mp4"
    ) == [
        "anon.mp4",
        "raw.mp4",
    ]


# ---------------------------------------------------------------- processor commands


def _processor(tools: FakeMediaTools) -> VideoProcessor:
    tools.set("FAKE_NVENC", "0")
    return VideoProcessor(VideoEncoder())


def test_processor_mask_argv(tools: FakeMediaTools, tmp_path: Path) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    assert _processor(tools).mask_video(
        source,
        {
            "x": 10,
            "y": 20,
            "width": 100,
            "height": 80,
            "image_width": 200,
            "image_height": 160,
        },
        output,
    )
    assert tools.ffmpeg_calls() == [
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vf",
            (
                "drawbox=0:0:10:160:color=black@1:t=fill,drawbox=110:0:90:160:color=black@1:t=fill,"
                "drawbox=10:0:100:20:color=black@1:t=fill,drawbox=10:100:100:60:color=black@1:t=fill"
            ),
            *CPU_BALANCED,
            "-an",
            "-movflags",
            "+faststart",
            str(output),
        ]
    ]


@pytest.mark.parametrize(
    ("format_info", "expected_middle"),
    [
        (
            {"can_stream_copy": True},
            ["-c", "copy", "-an", "-avoid_negative_ts", "make_zero"],
        ),
        ({"can_stream_copy": False, "pixel_format": "yuv420p"}, [*CPU_FAST, "-an"]),
        (
            {"can_stream_copy": False, "pixel_format": "yuv422p10le"},
            [
                "-vf",
                "format=yuv420p",
                *CPU_BALANCED,
                "-an",
                "-avoid_negative_ts",
                "make_zero",
            ],
        ),
    ],
)
def test_stream_copy_argv(
    tools: FakeMediaTools,
    tmp_path: Path,
    format_info: Mapping[str, object],
    expected_middle: list[str],
) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    assert _processor(tools).stream_copy_video(source, output, format_info) is True
    assert tools.ffmpeg_calls() == [
        ["ffmpeg", "-nostdin", "-y", "-i", str(source), *expected_middle, str(output)]
    ]


def test_processor_frame_removal_argv(tools: FakeMediaTools, tmp_path: Path) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    assert (
        _processor(tools).remove_frames_streaming(source, [12, 10, 11], output) is True
    )
    assert tools.ffmpeg_calls() == [
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-copyts",
            "-i",
            str(source),
            "-vf",
            "select='not(eq(n\\,10)+eq(n\\,11)+eq(n\\,12))'",
            *CPU_BALANCED,
            *TIMESTAMPS_600,
            "-an",
            "-movflags",
            "+faststart",
            str(output),
        ]
    ]


def test_extract_frames_argv(tools: FakeMediaTools, tmp_path: Path) -> None:
    source, frames = tmp_path / "in.mp4", tmp_path / "frames"
    _processor(tools).extract_frames(source, frames, fps=2)
    assert frames.is_dir()
    assert tools.ffmpeg_calls() == [
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vf",
            "fps=2",
            "-compression_level",
            "0",
            "-pix_fmt",
            "rgb24",
            "-an",
            str(frames / "frame_%04d.png"),
        ]
    ]


def test_detector_finalize_argv(tools: FakeMediaTools, tmp_path: Path) -> None:
    masked, output = tmp_path / "masked.mp4", tmp_path / "out.mp4"
    DetectorVideoMasker._finalize_video_only(masked, output)  # pyright: ignore[reportPrivateUsage]
    assert tools.ffmpeg_calls() == [
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            str(masked),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(output),
        ]
    ]


# ---------------------------------------------------------------- frame-cleaner removal


class _VideoCleaner(FrameCleanerVideoMixin):
    def __init__(self, hooks: VideoExecutionHooks | None = None) -> None:
        self.execution_hooks = hooks
        self.video_encoder = VideoEncoder()
        self.video_processor = VideoProcessor(self.video_encoder)
        self.preferred_encoder = VideoEncoderConfig.model_validate(
            self.video_encoder.preferred_encoder
        )
        self.build_encoder_cmd = self.video_encoder.build_encoder_cmd


def _cleaner(
    tools: FakeMediaTools, hooks: VideoExecutionHooks | None = None
) -> _VideoCleaner:
    tools.set("FAKE_NVENC", "0")
    return _VideoCleaner(hooks)


def _direct(source: Path, output: Path, filter_args: list[str]) -> list[str]:
    return [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-copyts",
        "-i",
        str(source),
        *filter_args,
        "-an",
        *CPU_BALANCED,
        *TIMESTAMPS_600,
        "-movflags",
        "+faststart",
        str(output),
    ]


def test_frame_cleaner_direct_removal_argv(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    assert _cleaner(tools).remove_frames_from_video_streaming(source, [3, 1, 3], output)
    assert tools.ffmpeg_calls() == [
        _direct(source, output, ["-vf", "select='not(eq(n\\,1)+eq(n\\,3))'"])
    ]


def test_frame_cleaner_long_filter_uses_removed_script(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    frames = list(range(0, 2000, 2))
    expected_filter = build_frame_drop_filters(frames, 30.0).video_filter
    assert len(expected_filter) >= 8000
    assert _cleaner(tools).remove_frames_from_video_streaming(source, frames, output)
    (call,) = tools.ffmpeg_calls()
    script = Path(call[call.index("-filter_script:v") + 1])
    assert call == _direct(source, output, ["-filter_script:v", str(script)])
    assert script.name.endswith(".vf.ffscript")
    assert not script.exists()


def test_frame_cleaner_named_cpu_fallback_argv(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    tools.mode("fail_first")
    assert _cleaner(tools).remove_frames_from_video_streaming(source, [1], output)
    vf = ["-vf", "select='not(eq(n\\,1))'"]
    assert tools.ffmpeg_calls() == [
        _direct(source, output, vf),
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-copyts",
            "-i",
            str(source),
            *vf,
            "-an",
            *CPU_FALLBACK,
            *TIMESTAMPS_600,
            str(output),
        ],
    ]


def test_frame_cleaner_empty_request_copies_stream(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    assert _cleaner(tools).remove_frames_from_video_streaming(source, [], output)
    assert tools.ffmpeg_calls() == [
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-c",
            "copy",
            "-an",
            "-avoid_negative_ts",
            "make_zero",
            str(output),
        ]
    ]


def test_frame_cleaner_hooks_execute_built_command(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    commands: list[list[str]] = []
    assert _cleaner(
        tools, _recording_hooks(commands)
    ).remove_frames_from_video_streaming(source, [2], output)
    assert tools.ffmpeg_calls() == []
    assert commands == [_direct(source, output, ["-vf", "select='not(eq(n\\,2))'"])]


def test_frame_cleaner_hooks_reject_empty_request(
    tools: FakeMediaTools, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="at least one selected frame"):
        _cleaner(tools, _recording_hooks([])).remove_frames_from_video_streaming(
            tmp_path / "in.mp4", [], tmp_path / "out.mp4"
        )


def test_frame_removal_timeout_follows_llm_timeout(
    tools: FakeMediaTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "LLM_TIMEOUT", 1)
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    assert _cleaner(tools).remove_frames_from_video_streaming(source, [1], output)

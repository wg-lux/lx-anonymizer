import json
import math
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lx_anonymizer._native import native
from lx_anonymizer.region_processing import box_operations as box_ops
from lx_anonymizer.setup import device_reader, directory_setup
from lx_anonymizer.video_processing import video_utils
from lx_anonymizer.video_processing.media_process import video_attempt

_REAL_DETECT_VIDEO_FORMAT = video_utils.detect_video_format


@pytest.fixture(autouse=True)
def use_real_video_format(
    monkeypatch: pytest.MonkeyPatch,
    mock_central_video_format: object,
) -> Iterator[None]:
    """
    Let the central autouse mock start, then restore the real probe for this module.
    """
    monkeypatch.setattr(video_utils, "detect_video_format", _REAL_DETECT_VIDEO_FORMAT)
    yield


def test_str_to_path_and_create_directories(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"

    assert directory_setup._str_to_path(str(a)) == a  # pyright: ignore[reportPrivateUsage]
    assert directory_setup._str_to_path(b) == b  # pyright: ignore[reportPrivateUsage]

    created = directory_setup.create_directories([a, b])
    assert created == [a, b]
    assert a.exists()
    assert b.exists()


def test_directory_helpers_create_and_reuse_paths(tmp_path: Path) -> None:
    main_dir = tmp_path / "main"
    temp_root = tmp_path / "temp_root"

    got_main = directory_setup.create_main_directory(main_dir)
    assert got_main == main_dir
    assert main_dir.exists()

    got_results = directory_setup.create_results_directory(main_dir)
    assert got_results == main_dir / "results"
    assert got_results.exists()

    got_models = directory_setup.create_model_directory(main_dir)
    assert got_models == main_dir / "models"
    assert got_models.exists()

    temp_dir, base_dir, csv_dir = directory_setup.create_temp_directory(
        default_temp_directory=temp_root,
        default_main_directory=main_dir,
    )
    assert temp_dir == temp_root / "temp"
    assert base_dir == main_dir
    assert csv_dir == main_dir / "csv_training_data"
    assert temp_dir.exists()
    assert csv_dir.exists()

    blur_dir = directory_setup.create_blur_directory(main_dir)
    assert blur_dir == main_dir / "blurred_results"
    assert blur_dir.exists()

    # Re-running should take existing paths and return the same values.
    assert directory_setup.create_results_directory(main_dir) == got_results
    assert directory_setup.create_model_directory(main_dir) == got_models
    assert directory_setup.create_blur_directory(main_dir) == blur_dir


@pytest.mark.parametrize(
    ("sizes", "scale"),
    [
        ({"font_size": 30, "font_scale": 4}, 4),
        ({"font_scale": 4, "font_size": 30}, 1.5),
    ],
)
def test_device_format_and_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sizes: dict[str, int], scale: float
) -> None:
    from lx_anonymizer.pseudonymization import names_adder

    monkeypatch.setattr(names_adder, "temp_dir", tmp_path)
    monkeypatch.setattr(device_reader, "base_dir", tmp_path)
    (tmp_path / "devices").mkdir()
    fields = {
        **sizes,
        "font_thickness": 4,
        "background_color": "(1, 2, 3)",
        "first_name_x": 7,
        "text_formatting": "first_name\nlast_name",
    }
    (tmp_path / "devices/test.json").write_text(json.dumps({"fields": fields}))
    assert device_reader.read_text_formatting("test")[3:5] == (scale, 4)
    assert device_reader.read_device("/test")[3:7] == (
        1.5,
        2,
        "first_name\nlast_name",
        7,
    )
    output = names_adder.add_device_name_to_image(
        "Synthetic Example", "neutral", "/test"
    )
    with Image.open(output) as image:
        assert image.size == (120, 90)
        assert image.getpixel((0, 0)) == (1, 2, 3)
    assert device_reader.read_background_color("test") == (1, 2, 3)
    assert device_reader.read_name_boxes("test", last_name_width=12) == (
        (7, 0, 107, 20),
        (100, 0, 112, 20),
    )
    assert device_reader.read_name_boxes("absent", parameter=True) == (None, None)
    (tmp_path / "devices/test.json").write_text('{"fields":{"background_color":"bad"}}')
    with pytest.raises(ValueError):
        device_reader.read_device("/test")


@pytest.mark.parametrize(
    ("guess", "prefix"),
    [("mostly_female", "female"), ("male", "male"), ("andy", "neutral")],
)
def test_name_replacement_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guess: str, prefix: str
) -> None:
    from lx_dtypes.models.contracts.text_anonymization import GenderGuess

    from lx_anonymizer.pseudonymization import names_adder, names_generator

    monkeypatch.setattr(names_adder, "temp_dir", tmp_path)

    def detect(_: str) -> GenderGuess:
        return GenderGuess(guess)

    monkeypatch.setattr(names_generator, "random", random.Random(12))
    monkeypatch.setattr(names_generator, "_normalize_gender_guess", detect)
    monkeypatch.setattr(names_generator, f"{prefix}_first_names", ["Example"])
    monkeypatch.setattr(names_generator, f"{prefix}_last_names", ["Synthetic"])
    assert names_generator.get_random_full_name("test") == "Example Synthetic"
    first, last = (2, 2, 52, 12), (55, 2, 110, 22)
    mapping, detected = names_generator.gender_and_handle_separate_names(
        ["test"], first, last, "source", "absent"
    )
    assert detected.value == guess
    path = mapping["2,2,110,22", "source"]
    assert path.parent == tmp_path and path.name.startswith(f"{prefix}_")
    with Image.open(path) as image:
        assert image.size == (110, 20) and image.mode == "RGB"
        assert image.getpixel((52, 5)) == (255, 255, 255)
    with pytest.raises(ValueError, match="at least one"):
        names_generator.gender_and_handle_device_names([], first, "source")


def test_can_use_stream_copy_decisions() -> None:
    assert video_utils.can_use_stream_copy(
        {"codec_name": "h264", "pix_fmt": "yuv420p"},
        [{"codec_name": "aac"}],
    )
    assert not video_utils.can_use_stream_copy(
        {"codec_name": "mpeg2video", "pix_fmt": "yuv420p"},
        [{"codec_name": "aac"}],
    )
    assert not video_utils.can_use_stream_copy(
        {"codec_name": "h264", "pix_fmt": "yuv420p10le"},
        [{"codec_name": "aac"}],
    )
    assert not video_utils.can_use_stream_copy(
        {"codec_name": "h264", "pix_fmt": "yuv420p"},
        [{"codec_name": "pcm_s16le"}],
    )


def test_detect_video_format_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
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
    }

    captured_cmd: list[str] = []
    captured_timeouts: list[float] = []

    def fake_run(argv: list[str], timeout: float) -> bytes:
        captured_cmd.extend(argv)
        captured_timeouts.append(timeout)
        return json.dumps(payload).encode()

    monkeypatch.setattr(video_utils, "run_media_command", fake_run)
    info = video_utils.detect_video_format(Path("x.mp4"))
    assert "-nostdin" not in captured_cmd
    assert captured_timeouts == [video_utils.DEFAULT_FFPROBE_TIMEOUT_SECONDS]
    assert info == {
        "video_codec": "h264",
        "pixel_format": "yuv420p",
        "width": 1920,
        "height": 1080,
        "has_audio": True,
        "container": "mov,mp4,m4a,3gp,3g2,mj2",
        "can_stream_copy": True,
    }

    def fake_run_fail(*args: object, **kwargs: object) -> bytes:
        raise native.NativeProcessError("ffprobe failed")

    monkeypatch.setattr(video_utils, "run_media_command", fake_run_fail)
    fallback = video_utils.detect_video_format(Path("x.mp4"))
    assert fallback == {
        "video_codec": "unknown",
        "pixel_format": "unknown",
        "width": 0,
        "height": 0,
        "has_audio": True,
        "container": "unknown",
        "can_stream_copy": False,
    }

    def fake_run_timeout(*args: object, **kwargs: object) -> bytes:
        raise native.NativeProcessError("ffprobe timed out")

    monkeypatch.setattr(video_utils, "run_media_command", fake_run_timeout)
    timed_out = video_utils.detect_video_format(Path("x.mp4"))
    assert timed_out == {
        "video_codec": "unknown",
        "pixel_format": "unknown",
        "width": 0,
        "height": 0,
        "has_audio": True,
        "container": "unknown",
        "can_stream_copy": False,
    }

    def fake_run_missing_keys(*args: object, **kwargs: object) -> bytes:
        return b"{}"

    monkeypatch.setattr(video_utils, "run_media_command", fake_run_missing_keys)
    missing_keys = video_utils.detect_video_format(Path("x.mp4"))
    assert missing_keys["width"] == 0
    assert missing_keys["height"] == 0
    assert missing_keys["container"] == "unknown"
    assert missing_keys["can_stream_copy"] is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("30000/1001", 29.97002997002997),
        ("25", 25.0),
        (24, 24.0),
        (23.976, 23.976),
    ],
)
def test_parse_frame_rate_accepts_ffprobe_values(
    value: object, expected: float
) -> None:
    frame_rate = video_utils.parse_frame_rate(value)
    assert frame_rate is not None
    assert math.isclose(frame_rate, expected)


@pytest.mark.parametrize("value", ["0/0", "N/A", "", None, False, -1, 0])
def test_parse_frame_rate_rejects_invalid_values(value: object) -> None:
    assert video_utils.parse_frame_rate(value) is None


def test_detect_video_frame_rate_success_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_cmd: list[str] = []
    captured_timeouts: list[float] = []

    def fake_run(argv: list[str], timeout: float) -> bytes:
        captured_cmd.extend(argv)
        captured_timeouts.append(timeout)
        return b'{"streams": [{"avg_frame_rate": "30000/1001"}]}'

    monkeypatch.setattr(video_utils, "run_media_command", fake_run)
    frame_rate = video_utils.detect_video_frame_rate(Path("x.mp4"))

    assert math.isclose(frame_rate, 29.97002997002997)
    assert "-nostdin" not in captured_cmd
    assert captured_timeouts == [video_utils.DEFAULT_FFPROBE_TIMEOUT_SECONDS]

    def fake_run_no_streams(*args: object, **kwargs: object) -> bytes:
        return b'{"streams": []}'

    monkeypatch.setattr(video_utils, "run_media_command", fake_run_no_streams)
    assert math.isclose(
        video_utils.detect_video_frame_rate(Path("x.mp4"), default_frame_rate=24.0),
        24.0,
    )

    def fake_run_fail(*args: object, **kwargs: object) -> bytes:
        raise native.NativeProcessError("ffprobe failed")

    monkeypatch.setattr(video_utils, "run_media_command", fake_run_fail)
    assert math.isclose(
        video_utils.detect_video_frame_rate(Path("x.mp4"), default_frame_rate=0.0),
        video_utils.DEFAULT_VIDEO_FRAME_RATE,
    )


def test_named_pipe_context_cleans_up(tmp_path: Path) -> None:
    with video_attempt(tmp_path / "output.mp4", "test-pipe") as attempt:
        pipe = Path(attempt.create_fifo("stream", ".mkv"))
        assert pipe.is_fifo()
        assert pipe.parent.parent == tmp_path
    assert not pipe.exists()
    assert not pipe.parent.exists()


def test_box_operations_core_behaviors() -> None:
    text_with_boxes = [
        ("A", (0, 0, 5, 5)),
        ("BB", (6, 0, 10, 5)),
        ("CC", (0, 20, 5, 25)),
    ]
    filtered = box_ops.filter_empty_boxes(text_with_boxes, min_text_len=2)
    assert filtered == [("BB", (6, 0, 10, 5)), ("CC", (0, 20, 5, 25))]

    combined = box_ops.combine_boxes(
        [
            ("left", (0, 10, 10, 20)),
            ("right", (15, 10, 25, 20)),
            ("next", (0, 30, 5, 35)),
        ]
    )
    assert combined == [
        ("left right", (0, 10, 25, 20)),
        ("next", (0, 30, 5, 35)),
    ]
    combined_with_y_tolerance = box_ops.combine_boxes(
        [("one", (0, 10, 10, 20)), ("two", (15, 14, 25, 24))]
    )
    assert combined_with_y_tolerance == [("one two", (0, 10, 25, 24))]

    assert box_ops.close_to_box((10, 10, 20, 20), (15, 15, 30, 30))
    assert not box_ops.close_to_box((10, 10, 20, 20), (30, 30, 40, 40))

    assert box_ops.make_box_from_device_list(1, 2, 3, 4) == (1, 2, 4, 6)

    image = np.full((20, 20, 3), 10, dtype=np.uint8)
    assert box_ops.get_dominant_color(image) == (10, 10, 10)
    # A box outside the image selects no pixels: fail loudly instead of white.
    with pytest.raises(ValueError):
        box_ops.get_dominant_color(image, (100, 100, 101, 101))

    new_box = box_ops.find_or_create_close_box(
        phrase_box=(10, 10, 20, 20),
        boxes=[(50, 12, 60, 22), (80, 12, 90, 22)],
        image_width=120,
        min_offset=20,
    )
    assert new_box == (50, 12, 60, 22)

    created_box = box_ops.find_or_create_close_box(
        phrase_box=(90, 10, 100, 20),
        boxes=[],
        image_width=110,
        min_offset=20,
    )
    assert created_box == (100, 10, 110, 20)

    # Real pixels instead of an injected colour function: the box is black,
    # the strips above, below and (after the y extension) left of it differ.
    image2 = np.zeros((100, 100, 3), dtype=np.uint8)
    image2[10:20, 20:40] = (100, 0, 0)
    image2[40:50, 20:40] = (100, 0, 0)
    image2[10:50, 10:20] = (100, 0, 0)
    extended = box_ops.extend_boxes_if_needed(
        image2,
        [(20, 20, 40, 40)],
        extension_margin=10,
        color_threshold=5,
    )
    assert extended == [(10, 10, 40, 50)]

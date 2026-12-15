# tests/conftest.py
import os

import pytest
from unittest.mock import patch

# Git hooks export repository-scoped variables (pre-commit sets an absolute
# GIT_INDEX_FILE inside worktrees). Tests that run `git` in temporary
# repositories must not inherit them, or `git add` rewrites the caller's index.
_GIT_REPOSITORY_ENV_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
)
for _name in _GIT_REPOSITORY_ENV_VARS:
    os.environ.pop(_name, None)


@pytest.fixture(autouse=True)
def mock_central_video_format():
    """
    Centrally mocks detect_video_format to always return a valid 1080p canvas.
    Keeps tests running on dummy/fake video file names independent from ffprobe.
    """
    target = "lx_anonymizer.video_processing.video_utils.detect_video_format"
    with patch(target) as mock_probe:
        mock_probe.return_value = {
            "video_codec": "h264",
            "pixel_format": "yuv420p",
            "width": 1920,
            "height": 1080,
            "has_audio": True,
            "container": "mov,mp4,m4a,3gp,3g2,mj2",
            "can_stream_copy": True,
        }
        yield mock_probe

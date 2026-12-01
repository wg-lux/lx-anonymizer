"""Encoder selection facade (endoreg-db imports ``VideoEncoder``).

The NVENC probe runs as an owned, bounded process; encoder arguments come
from the native video crate as argv fragments.
"""

import logging

from lx_anonymizer._lx_anonymizer_native import NativeProcessError
from lx_anonymizer._native import native
from lx_anonymizer.video_processing.media_process import run_media_command

logger = logging.getLogger(__name__)

NVENC_PROBE_TIMEOUT_SECONDS = 15.0
_PREFERRED_ENCODER_KEYS = (
    "name",
    "preset_param",
    "preset_value",
    "quality_param",
    "quality_value",
    "type",
    "fallback_preset",
)


class VideoEncoder:
    """Select the best available encoder based on the available functions."""

    def __init__(self) -> None:
        self.nvenc_available = self._detect_nvenc_support()
        self.preferred_encoder = self._get_preferred_encoder()

    def _detect_nvenc_support(self) -> bool:
        """Probe NVENC with a one-second lavfi encode; failure means CPU."""
        try:
            run_media_command(
                native.video_nvenc_probe_argv(), NVENC_PROBE_TIMEOUT_SECONDS
            )
        except NativeProcessError as error:
            logger.debug("NVENC detection failed: %s", error)
            return False
        logger.debug("NVENC h264 encoding test successful")
        return True

    def _get_preferred_encoder(self) -> dict[str, str]:
        """The ``VideoEncoderConfig`` fields for the detected hardware."""
        values = native.video_preferred_encoder(
            "nvenc" if self.nvenc_available else "cpu"
        )
        return dict(zip(_PREFERRED_ENCODER_KEYS, values, strict=True))

    def build_encoder_cmd(
        self, quality_mode: str = "balanced", fallback: bool = False
    ) -> list[str]:
        """Encoder argv for ``fast``, ``balanced`` or ``quality``.

        An unknown mode raises ``NativeValidationError`` (a ``ValueError``).
        """
        return native.video_encoder_args(
            self.preferred_encoder["type"], quality_mode, fallback
        )

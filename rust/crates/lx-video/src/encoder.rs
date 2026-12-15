//! Encoder selection and encoder argv
//! (port of `video_processing/video_encoder.py`).
//!
//! The NVENC probe command is built here and executed by the caller's process
//! owner; the encoder arguments are returned as argv fragments, never as a
//! shell string.

use crate::error::{VideoError, VideoResult};

/// Which encoder family the host selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderKind {
    /// NVIDIA `h264_nvenc`.
    Nvenc,
    /// CPU `libx264`.
    Cpu,
}

impl EncoderKind {
    /// The `type` value of the Python `preferred_encoder` mapping.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvenc => "nvenc",
            Self::Cpu => "cpu",
        }
    }

    /// Strictly parses the `type` value.
    pub fn parse(value: &str) -> VideoResult<Self> {
        match value {
            "nvenc" => Ok(Self::Nvenc),
            "cpu" => Ok(Self::Cpu),
            other => Err(VideoError::validation(
                "encoder_type",
                format!("expected 'nvenc' or 'cpu', got {other:?}"),
            )),
        }
    }
}

/// Requested speed/quality trade-off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityMode {
    /// Faster preset.
    Fast,
    /// Default preset.
    Balanced,
    /// Higher quality preset.
    Quality,
}

impl QualityMode {
    /// Strictly parses `fast`, `balanced` or `quality`.
    ///
    /// The Python implementation silently treated any other value as
    /// `balanced`; whether the facade keeps that is an open stage-B decision.
    pub fn parse(value: &str) -> VideoResult<Self> {
        match value {
            "fast" => Ok(Self::Fast),
            "balanced" => Ok(Self::Balanced),
            "quality" => Ok(Self::Quality),
            other => Err(VideoError::validation(
                "quality_mode",
                format!("expected 'fast', 'balanced' or 'quality', got {other:?}"),
            )),
        }
    }
}

/// The fields of the `VideoEncoderConfig` contract (`preferred_encoder`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderProfile {
    /// FFmpeg encoder name.
    pub name: &'static str,
    /// Preset option.
    pub preset_param: &'static str,
    /// Balanced preset.
    pub preset_value: &'static str,
    /// Quality option (`-cq` or `-crf`).
    pub quality_param: &'static str,
    /// Balanced quality value.
    pub quality_value: &'static str,
    /// Encoder family.
    pub kind: EncoderKind,
    /// Preset used for the named fallback.
    pub fallback_preset: &'static str,
}

/// Python `VideoEncoder._get_preferred_encoder`.
pub fn preferred_encoder(kind: EncoderKind) -> EncoderProfile {
    match kind {
        EncoderKind::Nvenc => EncoderProfile {
            name: "h264_nvenc",
            preset_param: "-preset",
            preset_value: "p4",
            quality_param: "-cq",
            quality_value: "20",
            kind,
            fallback_preset: "p1",
        },
        EncoderKind::Cpu => EncoderProfile {
            name: "libx264",
            preset_param: "-preset",
            preset_value: "veryfast",
            quality_param: "-crf",
            quality_value: "18",
            kind,
            fallback_preset: "ultrafast",
        },
    }
}

/// Python `VideoEncoder.build_encoder_cmd` for a validated mode.
pub fn build_encoder_args(kind: EncoderKind, mode: QualityMode, fallback: bool) -> Vec<String> {
    let profile = preferred_encoder(kind);
    let (preset, quality) = match (kind, fallback, mode) {
        (EncoderKind::Nvenc, true, _) => (profile.fallback_preset, "28"),
        (EncoderKind::Nvenc, false, QualityMode::Fast) => ("p2", "25"),
        (EncoderKind::Nvenc, false, QualityMode::Quality) => ("p6", "18"),
        (EncoderKind::Nvenc, false, QualityMode::Balanced) => {
            (profile.preset_value, profile.quality_value)
        }
        (EncoderKind::Cpu, true, _) => (profile.fallback_preset, "23"),
        (EncoderKind::Cpu, false, QualityMode::Fast) => ("faster", "20"),
        (EncoderKind::Cpu, false, QualityMode::Quality) => ("slow", "15"),
        (EncoderKind::Cpu, false, QualityMode::Balanced) => {
            (profile.preset_value, profile.quality_value)
        }
    };
    let mut args = vec![
        "-c:v",
        profile.name,
        profile.preset_param,
        preset,
        profile.quality_param,
        quality,
    ];
    if kind == EncoderKind::Nvenc {
        args.extend(["-gpu", "0", "-rc", "vbr"]);
    }
    args.extend(["-profile:v", "high"]);
    args.into_iter().map(str::to_owned).collect()
}

/// The argv of the NVENC availability probe (a 1 s lavfi encode to `null`).
/// Encoder and preset come from the NVENC profile, so the probe tests what
/// the encode path uses.
pub fn nvenc_probe_argv() -> Vec<String> {
    let profile = preferred_encoder(EncoderKind::Nvenc);
    [
        "ffmpeg",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=1:size=256x256:rate=1",
        "-c:v",
        profile.name,
        profile.preset_param,
        profile.fallback_preset,
        "-an",
        "-f",
        "null",
        "-",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// Seconds the NVENC probe may run before it counts as unavailable.
pub const NVENC_PROBE_TIMEOUT_SECONDS: u64 = 15;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn cpu_argv_goldens() {
        let cases = [
            (QualityMode::Balanced, false, ["veryfast", "18"]),
            (QualityMode::Fast, false, ["faster", "20"]),
            (QualityMode::Quality, false, ["slow", "15"]),
            (QualityMode::Quality, true, ["ultrafast", "23"]),
        ];
        for (mode, fallback, [preset, crf]) in cases {
            assert_eq!(
                build_encoder_args(EncoderKind::Cpu, mode, fallback),
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    preset,
                    "-crf",
                    crf,
                    "-profile:v",
                    "high"
                ]
            );
        }
    }

    #[test]
    fn nvenc_argv_goldens() {
        let cases = [
            (QualityMode::Balanced, false, ["p4", "20"]),
            (QualityMode::Fast, false, ["p2", "25"]),
            (QualityMode::Quality, false, ["p6", "18"]),
            (QualityMode::Fast, true, ["p1", "28"]),
        ];
        for (mode, fallback, [preset, cq]) in cases {
            assert_eq!(
                build_encoder_args(EncoderKind::Nvenc, mode, fallback),
                [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    preset,
                    "-cq",
                    cq,
                    "-gpu",
                    "0",
                    "-rc",
                    "vbr",
                    "-profile:v",
                    "high"
                ]
            );
        }
    }

    #[test]
    fn parsing_is_strict() {
        assert_eq!(QualityMode::parse("fast").unwrap(), QualityMode::Fast);
        for invalid in ["", "Fast", "best", " balanced"] {
            assert!(QualityMode::parse(invalid).is_err(), "{invalid:?}");
        }
        assert_eq!(EncoderKind::parse("nvenc").unwrap(), EncoderKind::Nvenc);
        assert!(EncoderKind::parse("gpu").is_err());
    }

    #[test]
    fn probe_argv_has_no_shell() {
        let argv = nvenc_probe_argv();
        assert_eq!(argv.first().map(String::as_str), Some("ffmpeg"));
        assert_eq!(argv.last().map(String::as_str), Some("-"));
        assert!(argv.iter().any(|arg| arg == "-nostdin"));
    }

    #[test]
    fn probe_tests_the_nvenc_profile() {
        let profile = preferred_encoder(EncoderKind::Nvenc);
        let argv = nvenc_probe_argv();
        let expected = ["-c:v", profile.name, profile.preset_param, profile.fallback_preset];
        assert!(argv.windows(4).any(|window| window == expected));
    }
}

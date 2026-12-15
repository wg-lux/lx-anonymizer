//! FFmpeg and FFprobe argv builders and the frame-removal plan
//! (ports of the `*_cmd` builders in `frame_cleaner/video.py`,
//! `video_processing/video_processor.py`, `anonymization/masking.py`,
//! `anonymization/detector_video_masking.py` and `video_utils.py`).
//!
//! Every builder returns an [`Argv`]: a program name plus arguments, never a
//! shell string. Argument order is byte-for-byte the order of the Python
//! builders, which the golden tests pin.

use std::path::{Path, PathBuf};

use crate::error::{VideoError, VideoResult};

/// An argument vector whose first element is the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Argv(Vec<String>);

impl Argv {
    fn new(program: &str) -> Self {
        Self(vec![program.to_owned()])
    }

    fn arg(mut self, value: impl Into<String>) -> Self {
        self.0.push(value.into());
        self
    }

    fn args<I, S>(mut self, values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.0.extend(values.into_iter().map(Into::into));
        self
    }

    /// Builds an argv from explicit parts (used for host-supplied commands
    /// and tests). The program must be non-empty.
    pub fn from_parts(parts: Vec<String>) -> VideoResult<Self> {
        match parts.first() {
            Some(program) if !program.is_empty() => Ok(Self(parts)),
            _ => Err(VideoError::validation("argv", "argv requires a program")),
        }
    }

    /// The program (argv\[0\]).
    pub fn program(&self) -> &str {
        self.0.first().map_or("", String::as_str)
    }

    /// The arguments after the program.
    pub fn arguments(&self) -> &[String] {
        self.0.get(1..).unwrap_or(&[])
    }

    /// The full vector, program included.
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    /// Consumes the argv into the full vector.
    pub fn into_vec(self) -> Vec<String> {
        self.0
    }
}

const FFMPEG: &str = "ffmpeg";
const FFPROBE: &str = "ffprobe";

/// A media path argument: UTF-8, non-empty and not option-like.
///
/// An output path starting with `-` would be parsed by FFmpeg as an option.
pub fn media_path_arg(path: &Path, field: &'static str) -> VideoResult<String> {
    let text = path
        .to_str()
        .ok_or_else(|| VideoError::validation(field, "path is not valid UTF-8"))?;
    if text.is_empty() {
        return Err(VideoError::validation(field, "path is empty"));
    }
    if text.starts_with('-') {
        return Err(VideoError::validation(
            field,
            "path must not start with '-' (FFmpeg would parse it as an option)",
        ));
    }
    Ok(text.to_owned())
}

/// How the frame-removal `select` filter reaches FFmpeg.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoFilterArg {
    /// `-vf <expression>`.
    Inline(String),
    /// `-filter_script:v <path>`, for expressions too long for argv.
    Script(PathBuf),
}

/// Expressions at least this many characters long go into a filter script.
pub const FILTER_SCRIPT_THRESHOLD: usize = 8000;

/// Whether a filter expression must be written to a filter script.
pub fn needs_filter_script(expression: &str) -> bool {
    expression.chars().count() >= FILTER_SCRIPT_THRESHOLD
}

impl VideoFilterArg {
    fn to_args(&self) -> VideoResult<Vec<String>> {
        Ok(match self {
            Self::Inline(expression) => vec!["-vf".to_owned(), expression.clone()],
            Self::Script(path) => vec![
                "-filter_script:v".to_owned(),
                media_path_arg(path, "filter_script")?,
            ],
        })
    }
}

/// `ffprobe -show_format -show_streams` JSON probe.
pub fn ffprobe_format_argv(video: &Path) -> VideoResult<Argv> {
    Ok(Argv::new(FFPROBE)
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(media_path_arg(video, "video_path")?))
}

/// First video stream `avg_frame_rate,r_frame_rate` JSON probe.
pub fn ffprobe_frame_rate_argv(video: &Path) -> VideoResult<Argv> {
    Ok(Argv::new(FFPROBE)
        .args([
            "-v",
            "quiet",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-print_format",
            "json",
        ])
        .arg(media_path_arg(video, "video_path")?))
}

/// First video stream `time_base` probe (plain value output).
pub fn ffprobe_time_base_argv(video: &Path) -> VideoResult<Argv> {
    Ok(Argv::new(FFPROBE)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=time_base",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(media_path_arg(video, "video_path")?))
}

fn ffmpeg_input(input: &Path) -> VideoResult<Argv> {
    Ok(Argv::new(FFMPEG)
        .args(["-nostdin", "-y", "-i"])
        .arg(media_path_arg(input, "input_video")?))
}

fn ffmpeg_copyts_input(input: &Path) -> VideoResult<Argv> {
    Ok(Argv::new(FFMPEG)
        .args(["-nostdin", "-y", "-copyts", "-i"])
        .arg(media_path_arg(input, "input_video")?))
}

/// `VideoProcessor.stream_copy_video` pure copy.
pub fn stream_copy_argv(input: &Path, output: &Path) -> VideoResult<Argv> {
    Ok(ffmpeg_input(input)?
        .args(["-c", "copy", "-an", "-avoid_negative_ts", "make_zero"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `VideoProcessor.stream_copy_video` fast re-encode.
pub fn reencode_argv(input: &Path, encoder_args: &[String], output: &Path) -> VideoResult<Argv> {
    Ok(ffmpeg_input(input)?
        .args(encoder_args.iter().cloned())
        .arg("-an")
        .arg(media_path_arg(output, "output_video")?))
}

/// `VideoProcessor._stream_copy_with_pixel_conversion`.
pub fn pixel_conversion_argv(
    input: &Path,
    output: &Path,
    target_pixel_format: &str,
    encoder_args: &[String],
) -> VideoResult<Argv> {
    let pixel_format = validated_pixel_format(target_pixel_format)?;
    Ok(ffmpeg_input(input)?
        .arg("-vf")
        .arg(format!("format={pixel_format}"))
        .args(encoder_args.iter().cloned())
        .args(["-an", "-avoid_negative_ts", "make_zero"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `VideoProcessor._pixel_conversion_fallback` (the named CPU fallback).
pub fn pixel_conversion_cpu_fallback_argv(
    input: &Path,
    output: &Path,
    target_pixel_format: &str,
) -> VideoResult<Argv> {
    let pixel_format = validated_pixel_format(target_pixel_format)?;
    Ok(ffmpeg_input(input)?
        .arg("-vf")
        .arg(format!("format={pixel_format}"))
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-an",
            "-avoid_negative_ts",
            "make_zero",
        ])
        .arg(media_path_arg(output, "output_video")?))
}

fn validated_pixel_format(value: &str) -> VideoResult<&str> {
    let valid = !value.is_empty() && value.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(value)
    } else {
        Err(VideoError::validation(
            "target_pixel_format",
            format!("{value:?} is not an FFmpeg pixel format name"),
        ))
    }
}

/// `VideoProcessor.mask_video`.
pub fn processor_mask_argv(
    input: &Path,
    video_filter: &str,
    encoder_args: &[String],
    output: &Path,
) -> VideoResult<Argv> {
    Ok(ffmpeg_input(input)?
        .arg("-vf")
        .arg(video_filter)
        .args(encoder_args.iter().cloned())
        .args(["-an", "-movflags", "+faststart"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `VideoProcessor.extract_frames` (PNG sequence `frame_%04d.png`).
pub fn extract_frames_argv(video: &Path, output_dir: &Path, fps: u32) -> VideoResult<Argv> {
    if fps == 0 {
        return Err(VideoError::validation("fps", "fps must be positive"));
    }
    let pattern = output_dir.join("frame_%04d.png");
    Ok(ffmpeg_input(video)?
        .arg("-vf")
        .arg(format!("fps={fps}"))
        .args(["-compression_level", "0", "-pix_fmt", "rgb24", "-an"])
        .arg(media_path_arg(&pattern, "output_dir")?))
}

/// `VideoProcessor.remove_frames_streaming`.
pub fn processor_remove_frames_argv(
    input: &Path,
    video_filter: &str,
    encoder_args: &[String],
    timestamp_args: &[String],
    output: &Path,
) -> VideoResult<Argv> {
    Ok(ffmpeg_copyts_input(input)?
        .arg("-vf")
        .arg(video_filter)
        .args(encoder_args.iter().cloned())
        .args(timestamp_args.iter().cloned())
        .args(["-an", "-movflags", "+faststart"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `MaskApplication.mask_video_streaming`.
pub fn mask_streaming_argv(
    input: &Path,
    video_filter: &str,
    encoder_args: &[String],
    output: &Path,
) -> VideoResult<Argv> {
    Ok(ffmpeg_input(input)?
        .args([
            "-map",
            "0:v:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
        ])
        .arg(video_filter)
        .args(encoder_args.iter().cloned())
        .args(["-an", "-fps_mode", "passthrough", "-movflags", "+faststart"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `MaskApplication._copy_video_stream`.
pub fn mask_copy_stream_argv(input: &Path, output: &Path) -> VideoResult<Argv> {
    Ok(ffmpeg_input(input)?
        .args(["-c", "copy", "-an", "-movflags", "+faststart"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `DetectorVideoMasker._finalize_video_only`.
pub fn finalize_video_only_argv(masked: &Path, output: &Path) -> VideoResult<Argv> {
    Ok(ffmpeg_input(masked)?
        .args([
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
        ])
        .arg(media_path_arg(output, "output_video")?))
}

/// `FrameCleanerVideoMixin._direct_frame_removal_cmd`.
pub fn direct_frame_removal_argv(
    input: &Path,
    filter: &VideoFilterArg,
    encoder_args: &[String],
    timestamp_args: &[String],
    output: &Path,
) -> VideoResult<Argv> {
    Ok(ffmpeg_copyts_input(input)?
        .args(filter.to_args()?)
        .arg("-an")
        .args(encoder_args.iter().cloned())
        .args(timestamp_args.iter().cloned())
        .args(["-movflags", "+faststart"])
        .arg(media_path_arg(output, "output_video")?))
}

/// `FrameCleanerVideoMixin._cpu_fallback_frame_removal_cmd` (named fallback;
/// `encoder_args` must be the `fast`/`fallback=True` encoder arguments).
pub fn cpu_fallback_frame_removal_argv(
    input: &Path,
    filter: &VideoFilterArg,
    fallback_encoder_args: &[String],
    timestamp_args: &[String],
    output: &Path,
) -> VideoResult<Argv> {
    Ok(ffmpeg_copyts_input(input)?
        .args(filter.to_args()?)
        .arg("-an")
        .args(fallback_encoder_args.iter().cloned())
        .args(timestamp_args.iter().cloned())
        .arg(media_path_arg(output, "output_video")?))
}

/// `FrameCleanerVideoMixin._named_pipe_filter_cmd` (writes Matroska to the FIFO).
pub fn named_pipe_filter_argv(
    input: &Path,
    pipe: &Path,
    filter: &VideoFilterArg,
) -> VideoResult<Argv> {
    Ok(ffmpeg_input(input)?
        .args(filter.to_args()?)
        .args(["-an", "-f", "matroska"])
        .arg(media_path_arg(pipe, "pipe_path")?))
}

/// `FrameCleanerVideoMixin._named_pipe_copy_cmd` (reads the FIFO).
///
/// Deliberate divergence: the Python command passed `-fflags nobuffer`, with
/// which FFmpeg 7 muxes an MP4 *without any stream* from a Matroska FIFO (a
/// non-empty file that passed the old size-only check). The flag is dropped.
pub fn named_pipe_copy_argv(pipe: &Path, output: &Path) -> VideoResult<Argv> {
    Ok(Argv::new(FFMPEG)
        .args(["-nostdin", "-y", "-i"])
        .arg(media_path_arg(pipe, "pipe_path")?)
        .args(["-c", "copy", "-an", "-movflags", "+faststart"])
        .arg(media_path_arg(output, "output_video")?))
}

/// The validated frame-removal plan (`FrameRemovalPlan` contract).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRemovalPlan {
    frames_to_remove: Vec<u64>,
    total_frames: Option<u64>,
    use_named_pipe: bool,
    ffmpeg_timeout_seconds: u64,
}

impl FrameRemovalPlan {
    /// Validates and normalises a plan: frames sorted and unique, none negative,
    /// `total_frames >= 0`, timeout >= 1 second.
    pub fn new(
        frames_to_remove: &[i64],
        total_frames: Option<i64>,
        use_named_pipe: bool,
        ffmpeg_timeout_seconds: i64,
    ) -> VideoResult<Self> {
        if frames_to_remove.iter().any(|frame| *frame < 0) {
            return Err(VideoError::validation(
                "frames_to_remove",
                "Frame indices must be non-negative.",
            ));
        }
        let mut frames: Vec<u64> = frames_to_remove
            .iter()
            .filter_map(|frame| u64::try_from(*frame).ok())
            .collect();
        frames.sort_unstable();
        frames.dedup();
        let total_frames = total_frames
            .map(|total| {
                u64::try_from(total)
                    .map_err(|_| VideoError::validation("total_frames", "must be >= 0"))
            })
            .transpose()?;
        let ffmpeg_timeout_seconds = u64::try_from(ffmpeg_timeout_seconds)
            .ok()
            .filter(|timeout| *timeout >= 1)
            .ok_or_else(|| VideoError::validation("ffmpeg_timeout", "must be >= 1"))?;
        Ok(Self {
            frames_to_remove: frames,
            total_frames,
            use_named_pipe,
            ffmpeg_timeout_seconds,
        })
    }

    /// Sorted unique frames to remove.
    pub fn frames_to_remove(&self) -> &[u64] {
        &self.frames_to_remove
    }

    /// Declared source frame count.
    pub fn total_frames(&self) -> Option<u64> {
        self.total_frames
    }

    /// Requested named-pipe streaming.
    pub fn use_named_pipe(&self) -> bool {
        self.use_named_pipe
    }

    /// FFmpeg deadline in seconds.
    pub fn ffmpeg_timeout_seconds(&self) -> u64 {
        self.ffmpeg_timeout_seconds
    }

    /// `FrameRemovalPlan.should_use_named_pipe`: named pipes only when fewer
    /// than 10 % of the frames (1000 when unknown or zero) are removed.
    pub fn should_use_named_pipe(&self) -> bool {
        let frame_count = self.total_frames.filter(|total| *total > 0).unwrap_or(1000);
        #[allow(clippy::cast_precision_loss)]
        let limit = frame_count as f64 * 0.1;
        #[allow(clippy::cast_precision_loss)]
        let removed = self.frames_to_remove.len() as f64;
        self.use_named_pipe && removed < limit
    }
}

/// `max(10, LLM_TIMEOUT * 10)`: the frame-removal FFmpeg deadline in seconds.
pub fn frame_removal_timeout_seconds(llm_timeout_seconds: i64) -> i64 {
    llm_timeout_seconds.saturating_mul(10).max(10)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn p(path: &str) -> PathBuf {
        PathBuf::from(path)
    }

    #[test]
    fn direct_and_fallback_removal_goldens() {
        let encoder = strings(&[
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-profile:v",
            "high",
        ]);
        let timestamps = strings(&[
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "demux",
            "-video_track_timescale",
            "600",
        ]);
        let filter = VideoFilterArg::Inline("select='not(eq(n\\,1))'".into());
        let argv = direct_frame_removal_argv(
            &p("/in.mp4"),
            &filter,
            &encoder,
            &timestamps,
            &p("/out.mp4"),
        )
        .unwrap();
        assert_eq!(
            argv.as_slice(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-copyts",
                "-i",
                "/in.mp4",
                "-vf",
                "select='not(eq(n\\,1))'",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-profile:v",
                "high",
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "demux",
                "-video_track_timescale",
                "600",
                "-movflags",
                "+faststart",
                "/out.mp4"
            ])
        );
        let script = VideoFilterArg::Script(p("/attempt/filter-0.vf.ffscript"));
        let argv =
            cpu_fallback_frame_removal_argv(&p("/in.mp4"), &script, &encoder, &[], &p("/out.mp4"))
                .unwrap();
        assert_eq!(
            argv.arguments().get(5..7),
            Some(&strings(&["-filter_script:v", "/attempt/filter-0.vf.ffscript"])[..])
        );
        assert_eq!(argv.as_slice().last().map(String::as_str), Some("/out.mp4"));
        assert!(!argv.as_slice().iter().any(|arg| arg == "-movflags"));
    }

    #[test]
    fn named_pipe_goldens() {
        let filter = VideoFilterArg::Inline("select='1'".into());
        assert_eq!(
            named_pipe_filter_argv(&p("/in.mp4"), &p("/t/stream.mkv"), &filter)
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/in.mp4",
                "-vf",
                "select='1'",
                "-an",
                "-f",
                "matroska",
                "/t/stream.mkv"
            ])
        );
        assert_eq!(
            named_pipe_copy_argv(&p("/t/stream.mkv"), &p("/out.mp4"))
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/t/stream.mkv",
                "-c",
                "copy",
                "-an",
                "-movflags",
                "+faststart",
                "/out.mp4"
            ])
        );
    }

    #[test]
    fn probe_goldens() {
        assert_eq!(
            ffprobe_format_argv(&p("/v.mp4")).unwrap().into_vec(),
            strings(&[
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "/v.mp4"
            ])
        );
        assert_eq!(
            ffprobe_frame_rate_argv(&p("/v.mp4")).unwrap().program(),
            "ffprobe"
        );
        assert_eq!(
            ffprobe_time_base_argv(&p("/v.mp4"))
                .unwrap()
                .arguments()
                .last()
                .map(String::as_str),
            Some("/v.mp4")
        );
    }

    #[test]
    fn masking_goldens() {
        let encoder = strings(&["-c:v", "libx264"]);
        assert_eq!(
            mask_streaming_argv(&p("/in.mp4"), "null", &encoder, &p("/out.mp4"))
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/in.mp4",
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-vf",
                "null",
                "-c:v",
                "libx264",
                "-an",
                "-fps_mode",
                "passthrough",
                "-movflags",
                "+faststart",
                "/out.mp4"
            ])
        );
        assert_eq!(
            finalize_video_only_argv(&p("/m.mp4"), &p("/out.mp4"))
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/m.mp4",
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                "-an",
                "-movflags",
                "+faststart",
                "/out.mp4"
            ])
        );
        assert_eq!(
            mask_copy_stream_argv(&p("/in.mp4"), &p("/out.mp4"))
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/in.mp4",
                "-c",
                "copy",
                "-an",
                "-movflags",
                "+faststart",
                "/out.mp4"
            ])
        );
    }

    #[test]
    fn processor_goldens() {
        assert_eq!(
            stream_copy_argv(&p("/in.mp4"), &p("/out.mp4"))
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/in.mp4",
                "-c",
                "copy",
                "-an",
                "-avoid_negative_ts",
                "make_zero",
                "/out.mp4"
            ])
        );
        assert_eq!(
            extract_frames_argv(&p("/in.mp4"), &p("/frames"), 1)
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/in.mp4",
                "-vf",
                "fps=1",
                "-compression_level",
                "0",
                "-pix_fmt",
                "rgb24",
                "-an",
                "/frames/frame_%04d.png"
            ])
        );
        assert!(extract_frames_argv(&p("/in.mp4"), &p("/frames"), 0).is_err());
        assert_eq!(
            pixel_conversion_cpu_fallback_argv(&p("/in.mp4"), &p("/out.mp4"), "yuv420p")
                .unwrap()
                .into_vec(),
            strings(&[
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                "/in.mp4",
                "-vf",
                "format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-an",
                "-avoid_negative_ts",
                "make_zero",
                "/out.mp4"
            ])
        );
        assert!(
            pixel_conversion_argv(&p("/in.mp4"), &p("/out.mp4"), "yuv420p,drawtext", &[]).is_err()
        );
    }

    #[test]
    fn rejects_option_like_and_empty_paths() {
        assert!(stream_copy_argv(&p("/in.mp4"), &p("-evil.mp4")).is_err());
        assert!(stream_copy_argv(&p(""), &p("/out.mp4")).is_err());
        assert!(Argv::from_parts(vec![]).is_err());
        assert!(Argv::from_parts(vec![String::new()]).is_err());
    }

    #[test]
    fn filter_script_threshold() {
        assert!(!needs_filter_script(&"a".repeat(7999)));
        assert!(needs_filter_script(&"a".repeat(8000)));
    }

    #[test]
    fn frame_removal_plan_matches_contract() {
        let plan = FrameRemovalPlan::new(&[5, 1, 5, 3], Some(100), true, 300).unwrap();
        assert_eq!(plan.frames_to_remove(), &[1, 3, 5]);
        assert!(plan.should_use_named_pipe());
        let plan =
            FrameRemovalPlan::new(&(0..10).collect::<Vec<_>>(), Some(100), true, 300).unwrap();
        assert!(!plan.should_use_named_pipe());
        let plan = FrameRemovalPlan::new(&(0..99).collect::<Vec<_>>(), Some(0), true, 300).unwrap();
        assert!(plan.should_use_named_pipe(), "total 0 means 1000");
        let plan = FrameRemovalPlan::new(&[1], None, false, 300).unwrap();
        assert!(!plan.should_use_named_pipe());
        assert!(FrameRemovalPlan::new(&[-1], None, true, 300).is_err());
        assert!(FrameRemovalPlan::new(&[1], Some(-1), true, 300).is_err());
        assert!(FrameRemovalPlan::new(&[1], None, true, 0).is_err());
        assert_eq!(frame_removal_timeout_seconds(30), 300);
        assert_eq!(frame_removal_timeout_seconds(0), 10);
        assert_eq!(frame_removal_timeout_seconds(-5), 10);
        assert_eq!(frame_removal_timeout_seconds(i64::MAX), i64::MAX);
    }
}

//! Typed interpretation of untrusted FFprobe output
//! (port of the parsing half of `video_processing/video_utils.py`).
//!
//! FFprobe output is untrusted: a crafted container can steer codec names and
//! sizes. The JSON is parsed once into [`FfprobeDocument`] (bounded size and
//! nesting depth), and every field the pipeline uses is interpreted with the
//! original Python coercion rules. Text fields must be JSON strings; the old
//! Python accepted any JSON value through `str(value)`, which this port
//! rejects as a validation error (the facade maps that to the existing
//! unknown-format result).

use num_rational::Ratio;
use serde_json::{Map, Number, Value};

use crate::error::{VideoError, VideoResult};
use crate::pycompat::{python_first_line, python_int_from_str, python_strip};
use crate::rational::{parse_fraction, ratio_to_f64};

/// Upper bound on FFprobe JSON accepted for parsing.
pub const MAX_FFPROBE_JSON_BYTES: usize = 16 * 1024 * 1024;

/// One JSON member as FFprobe supplied it.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// The key is not present.
    Absent,
    /// JSON `null`.
    Null,
    /// JSON `true` / `false`.
    Bool(bool),
    /// A JSON number.
    Number(Number),
    /// A JSON string.
    Text(String),
    /// A JSON array or object.
    Composite,
}

impl FieldValue {
    fn from_member(object: &Map<String, Value>, key: &str) -> Self {
        match object.get(key) {
            None => Self::Absent,
            Some(Value::Null) => Self::Null,
            Some(Value::Bool(value)) => Self::Bool(*value),
            Some(Value::Number(value)) => Self::Number(value.clone()),
            Some(Value::String(value)) => Self::Text(value.clone()),
            Some(Value::Array(_) | Value::Object(_)) => Self::Composite,
        }
    }

    fn is_text(&self, expected: &str) -> bool {
        matches!(self, Self::Text(value) if value == expected)
    }

    /// Python `str(stream.get(key, ""))`, restricted to string values.
    fn raw_text(&self, field: &'static str) -> VideoResult<&str> {
        match self {
            Self::Absent => Ok(""),
            Self::Text(value) => Ok(value),
            other => Err(non_text(field, other)),
        }
    }

    /// `VideoFormatInfo.normalize_text`: stripped text, or `"unknown"`.
    fn normalized_text(&self, field: &'static str) -> VideoResult<String> {
        match self {
            Self::Absent => Ok("unknown".to_owned()),
            Self::Text(value) => {
                let stripped = python_strip(value);
                Ok(if stripped.is_empty() {
                    "unknown".to_owned()
                } else {
                    stripped.to_owned()
                })
            }
            other => Err(non_text(field, other)),
        }
    }

    /// `VideoFormatInfo.normalize_size`: `int(str(value))`, non-negative.
    fn dimension(&self, field: &'static str) -> VideoResult<u64> {
        let parsed = match self {
            Self::Absent => Some(0),
            Self::Number(number) => number.as_i64(),
            Self::Text(value) => python_int_from_str(value),
            Self::Null | Self::Bool(_) | Self::Composite => None,
        };
        let value = parsed
            .ok_or_else(|| VideoError::validation(field, "size must be a base-10 integer"))?;
        u64::try_from(value).map_err(|_| VideoError::validation(field, "size values must be >= 0"))
    }
}

fn non_text(field: &'static str, value: &FieldValue) -> VideoError {
    let kind = match value {
        FieldValue::Absent | FieldValue::Text(_) => "text",
        FieldValue::Null => "null",
        FieldValue::Bool(_) => "boolean",
        FieldValue::Number(_) => "number",
        FieldValue::Composite => "array or object",
    };
    VideoError::validation(field, format!("expected a JSON string, got {kind}"))
}

/// The stream members the pipeline reads.
#[derive(Debug, Clone, PartialEq)]
pub struct FfprobeStream {
    /// `codec_type` (`video`, `audio`, ...).
    pub codec_type: FieldValue,
    /// `codec_name`.
    pub codec_name: FieldValue,
    /// `pix_fmt`.
    pub pix_fmt: FieldValue,
    /// `width`.
    pub width: FieldValue,
    /// `height`.
    pub height: FieldValue,
    /// `avg_frame_rate`.
    pub avg_frame_rate: FieldValue,
    /// `r_frame_rate`.
    pub r_frame_rate: FieldValue,
}

impl FfprobeStream {
    fn from_object(object: &Map<String, Value>) -> Self {
        Self {
            codec_type: FieldValue::from_member(object, "codec_type"),
            codec_name: FieldValue::from_member(object, "codec_name"),
            pix_fmt: FieldValue::from_member(object, "pix_fmt"),
            width: FieldValue::from_member(object, "width"),
            height: FieldValue::from_member(object, "height"),
            avg_frame_rate: FieldValue::from_member(object, "avg_frame_rate"),
            r_frame_rate: FieldValue::from_member(object, "r_frame_rate"),
        }
    }

    fn empty() -> Self {
        Self::from_object(&Map::new())
    }
}

/// The FFprobe document shape the pipeline reads.
///
/// Coercion mirrors the Python helpers: a non-object root or `format` is
/// treated as empty, a non-array `streams` as empty, and non-object stream
/// entries are skipped.
#[derive(Debug, Clone, PartialEq)]
pub struct FfprobeDocument {
    /// Object entries of `streams`, in order.
    pub streams: Vec<FfprobeStream>,
    /// `format.format_name`.
    pub format_name: FieldValue,
}

impl FfprobeDocument {
    /// Parses FFprobe JSON output. Malformed, oversized or too deeply nested
    /// JSON is a validation error.
    pub fn from_json(bytes: &[u8]) -> VideoResult<Self> {
        if bytes.len() > MAX_FFPROBE_JSON_BYTES {
            return Err(VideoError::validation(
                "ffprobe_json",
                format!("document exceeds {MAX_FFPROBE_JSON_BYTES} bytes"),
            ));
        }
        // serde_json enforces a nesting limit, so depth bombs fail here.
        let root: Value = serde_json::from_slice(bytes)
            .map_err(|error| VideoError::validation("ffprobe_json", error.to_string()))?;
        let empty = Map::new();
        let root_map = root.as_object().unwrap_or(&empty);
        let streams = match root_map.get("streams") {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_object)
                .map(FfprobeStream::from_object)
                .collect(),
            _ => Vec::new(),
        };
        let format_name = match root_map.get("format") {
            Some(Value::Object(format)) => FieldValue::from_member(format, "format_name"),
            _ => FieldValue::Absent,
        };
        Ok(Self {
            streams,
            format_name,
        })
    }

    fn first_of_type(&self, codec_type: &str) -> Option<&FfprobeStream> {
        self.streams
            .iter()
            .find(|stream| stream.codec_type.is_text(codec_type))
    }

    fn all_of_type<'a>(&'a self, codec_type: &'a str) -> impl Iterator<Item = &'a FfprobeStream> {
        self.streams
            .iter()
            .filter(move |stream| stream.codec_type.is_text(codec_type))
    }
}

/// The `VideoFormatInfo` contract fields, as interpreted from FFprobe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoFormatProbe {
    /// First video stream codec, or `"unknown"`.
    pub video_codec: String,
    /// First video stream pixel format, or `"unknown"`.
    pub pixel_format: String,
    /// First video stream width (0 when absent).
    pub width: u64,
    /// First video stream height (0 when absent).
    pub height: u64,
    /// Whether any audio stream exists.
    pub has_audio: bool,
    /// Container `format_name`, or `"unknown"`.
    pub container: String,
    /// Whether `-c copy` is viable.
    pub can_stream_copy: bool,
}

impl VideoFormatProbe {
    /// The `UNKNOWN_VIDEO_FORMAT` defaults of the `VideoFormatInfo` contract.
    pub fn unknown() -> Self {
        Self {
            video_codec: "unknown".to_owned(),
            pixel_format: "unknown".to_owned(),
            width: 0,
            height: 0,
            has_audio: true,
            container: "unknown".to_owned(),
            can_stream_copy: false,
        }
    }
}

const STREAM_COPY_VIDEO_CODECS: [&str; 6] = ["h264", "h265", "hevc", "vp8", "vp9", "av1"];
const STREAM_COPY_AUDIO_CODECS: [&str; 4] = ["aac", "mp3", "opus", "vorbis"];
const REENCODE_PIXEL_FORMAT_TAGS: [&str; 3] = ["10le", "422", "12le"];

/// Python `can_use_stream_copy` over the raw (`str(...)`) field values.
pub fn can_use_stream_copy(video_codec: &str, pixel_format: &str, audio_codecs: &[&str]) -> bool {
    if !STREAM_COPY_VIDEO_CODECS.contains(&video_codec.to_lowercase().as_str()) {
        return false;
    }
    if audio_codecs
        .iter()
        .any(|codec| !STREAM_COPY_AUDIO_CODECS.contains(&codec.to_lowercase().as_str()))
    {
        return false;
    }
    !REENCODE_PIXEL_FORMAT_TAGS
        .iter()
        .any(|tag| pixel_format.contains(tag))
}

/// Python `detect_video_format` minus the subprocess: interprets
/// `ffprobe -show_format -show_streams -print_format json` output.
pub fn parse_video_format(bytes: &[u8]) -> VideoResult<VideoFormatProbe> {
    let document = FfprobeDocument::from_json(bytes)?;
    let empty = FfprobeStream::empty();
    let video = document.first_of_type("video").unwrap_or(&empty);
    let audio: Vec<&FfprobeStream> = document.all_of_type("audio").collect();

    let audio_codecs = audio
        .iter()
        .map(|stream| stream.codec_name.raw_text("audio.codec_name"))
        .collect::<VideoResult<Vec<&str>>>()?;
    let can_stream_copy = can_use_stream_copy(
        video.codec_name.raw_text("video.codec_name")?,
        video.pix_fmt.raw_text("video.pix_fmt")?,
        &audio_codecs,
    );
    Ok(VideoFormatProbe {
        video_codec: video.codec_name.normalized_text("video.codec_name")?,
        pixel_format: video.pix_fmt.normalized_text("video.pix_fmt")?,
        width: video.width.dimension("video.width")?,
        height: video.height.dimension("video.height")?,
        has_audio: !audio.is_empty(),
        container: document.format_name.normalized_text("format.format_name")?,
        can_stream_copy,
    })
}

/// A positive, finite frame rate, exact when FFprobe reported a rational.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameRate {
    /// Python `float` value (correctly rounded quotient).
    pub value: f64,
    /// The exact rational, when the source was a fraction or integer.
    pub exact: Option<Ratio<i64>>,
}

/// Python `parse_frame_rate`: `None` for anything that is not a positive,
/// finite rate.
pub fn parse_frame_rate(value: &FieldValue) -> Option<FrameRate> {
    match value {
        FieldValue::Number(number) => {
            let rate = number.as_f64()?;
            (rate.is_finite() && rate > 0.0).then(|| FrameRate {
                value: rate,
                exact: number.as_i64().map(Ratio::from_integer),
            })
        }
        FieldValue::Text(text) => parse_frame_rate_text(text),
        FieldValue::Absent | FieldValue::Null | FieldValue::Bool(_) | FieldValue::Composite => None,
    }
}

/// Python `parse_frame_rate` for a string value.
pub fn parse_frame_rate_text(text: &str) -> Option<FrameRate> {
    let stripped = python_strip(text);
    if stripped.is_empty() || stripped == "0/0" || stripped.eq_ignore_ascii_case("n/a") {
        return None;
    }
    let exact = parse_fraction(stripped).ok()?;
    let value = ratio_to_f64(exact).ok()?;
    (value.is_finite() && value > 0.0).then_some(FrameRate {
        value,
        exact: Some(exact),
    })
}

/// Python `detect_video_frame_rate` minus the subprocess and the fallback.
///
/// `Ok(None)` means "no usable rate": the caller applies its named default.
pub fn parse_frame_rate_document(bytes: &[u8]) -> VideoResult<Option<FrameRate>> {
    let document = FfprobeDocument::from_json(bytes)?;
    let Some(stream) = document.streams.first() else {
        return Ok(None);
    };
    Ok(parse_frame_rate(&stream.avg_frame_rate).or_else(|| parse_frame_rate(&stream.r_frame_rate)))
}

/// Python `detect_video_time_base` minus the subprocess. There is no fallback:
/// timestamp-preserving encodes cannot guess a time base.
pub fn parse_time_base_output(stdout: &str) -> VideoResult<Ratio<i64>> {
    let raw = python_first_line(python_strip(stdout))
        .map(python_strip)
        .unwrap_or("");
    let time_base = parse_fraction(raw).map_err(|error| {
        VideoError::validation(
            "time_base",
            format!("Video stream time base is unavailable: {raw:?} ({error})"),
        )
    })?;
    if *time_base.numer() <= 0 {
        return Err(VideoError::validation(
            "time_base",
            "Video stream time base must be positive",
        ));
    }
    Ok(time_base)
}

/// Whether the MP4 track timescale could be pinned to the source time base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimescalePin {
    /// `-video_track_timescale <denominator>` was added.
    Pinned(i64),
    /// The time base could not be probed; the muxer chooses (logged by the facade).
    Unavailable,
    /// The time base has numerator != 1 and cannot be an MP4 timescale.
    NotRepresentable(Ratio<i64>),
}

/// Output options that keep every retained frame's decoded timestamp; combine
/// with `-copyts` before the input.
pub fn timestamp_preserving_output_args(
    time_base: Option<Ratio<i64>>,
) -> (Vec<String>, TimescalePin) {
    let mut args: Vec<String> = ["-fps_mode", "passthrough", "-enc_time_base", "demux"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let pin = match time_base {
        None => TimescalePin::Unavailable,
        Some(base) if *base.numer() != 1 => TimescalePin::NotRepresentable(base),
        Some(base) => {
            args.push("-video_track_timescale".to_owned());
            args.push(base.denom().to_string());
            TimescalePin::Pinned(*base.denom())
        }
    };
    (args, pin)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn probe(json: &str) -> VideoResult<VideoFormatProbe> {
        parse_video_format(json.as_bytes())
    }

    #[test]
    fn parses_regular_document() {
        let parsed = probe(
            r#"{"streams":[{"codec_type":"video","codec_name":"h264","pix_fmt":"yuv420p","width":1920,"height":1080},
                {"codec_type":"audio","codec_name":"aac"}],"format":{"format_name":"mov,mp4"}}"#,
        )
        .unwrap();
        assert_eq!(
            parsed,
            VideoFormatProbe {
                video_codec: "h264".into(),
                pixel_format: "yuv420p".into(),
                width: 1920,
                height: 1080,
                has_audio: true,
                container: "mov,mp4".into(),
                can_stream_copy: true,
            }
        );
    }

    #[test]
    fn lenient_shapes_follow_python_coercion() {
        let parsed = probe("[1,2]").unwrap();
        assert_eq!(parsed.video_codec, "unknown");
        assert!(!parsed.has_audio);
        assert!(!parsed.can_stream_copy);

        let parsed = probe(r#"{"streams":{"codec_type":"video"},"format":[]}"#).unwrap();
        assert_eq!(parsed.width, 0);
        assert_eq!(parsed.container, "unknown");

        let parsed = probe(
            r#"{"streams":[3,"x",{"codec_type":"video","codec_name":" HEVC ","width":"0640","height":" +48 "}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.video_codec, "HEVC");
        assert_eq!((parsed.width, parsed.height), (640, 48));
        // Raw codec " HEVC " lowercases to " hevc ", which is not a copy codec.
        assert!(!parsed.can_stream_copy);
    }

    #[test]
    fn rejects_untrusted_or_malformed_documents() {
        for json in [
            "",
            "{",
            "NaN",
            r#"{"streams":[{"codec_type":"video","width":-1}]}"#,
            r#"{"streams":[{"codec_type":"video","width":640.0}]}"#,
            r#"{"streams":[{"codec_type":"video","width":true}]}"#,
            r#"{"streams":[{"codec_type":"video","width":null}]}"#,
            r#"{"streams":[{"codec_type":"video","width":"6_4_"}]}"#,
            r#"{"streams":[{"codec_type":"video","codec_name":null}]}"#,
            r#"{"streams":[{"codec_type":"video","codec_name":264}]}"#,
            r#"{"streams":[{"codec_type":"audio","codec_name":["aac"]}]}"#,
            r#"{"format":{"format_name":{"a":1}}}"#,
        ] {
            assert!(
                matches!(probe(json), Err(VideoError::Validation { .. })),
                "{json}"
            );
        }
        let deep = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
        assert!(probe(&deep).is_err());
        let huge = vec![b' '; MAX_FFPROBE_JSON_BYTES + 1];
        assert!(parse_video_format(&huge).is_err());
    }

    #[test]
    fn non_text_codec_in_ignored_stream_is_tolerated() {
        let parsed =
            probe(r#"{"streams":[{"codec_type":"data","codec_name":7},{"codec_type":"video","codec_name":"vp9"}]}"#)
                .unwrap();
        assert_eq!(parsed.video_codec, "vp9");
    }

    #[test]
    fn stream_copy_rules() {
        assert!(can_use_stream_copy("H264", "yuv420p", &["AAC"]));
        assert!(can_use_stream_copy("av1", "", &[]));
        assert!(!can_use_stream_copy("mpeg4", "yuv420p", &[]));
        assert!(!can_use_stream_copy("h264", "yuv420p", &["pcm_s16le"]));
        for pix in ["yuv420p10le", "yuv422p", "yuv420p12le"] {
            assert!(!can_use_stream_copy("h264", pix, &[]), "{pix}");
        }
    }

    #[test]
    fn frame_rate_values() {
        let text =
            |value: &str| parse_frame_rate(&FieldValue::Text(value.into())).map(|rate| rate.value);
        assert_eq!(text("30000/1001"), Some(29.97002997002997));
        assert_eq!(text(" 25 "), Some(25.0));
        assert_eq!(text("29.97"), Some(29.97));
        for invalid in [
            "0/0", "N/A", "n/a", "", "-30", "0", "30/0", "inf", "nan", "1e400",
        ] {
            assert_eq!(text(invalid), None, "{invalid}");
        }
        let exact = parse_frame_rate(&FieldValue::Text("60000/1001".into())).unwrap();
        assert_eq!(exact.exact, Some(Ratio::new(60000, 1001)));
        assert_eq!(
            parse_frame_rate(&FieldValue::Number(Number::from(25))).map(|r| r.value),
            Some(25.0)
        );
        assert_eq!(parse_frame_rate(&FieldValue::Bool(true)), None);
        assert_eq!(parse_frame_rate(&FieldValue::Null), None);
        assert_eq!(
            parse_frame_rate(&FieldValue::Number(Number::from(-1))),
            None
        );
    }

    #[test]
    fn frame_rate_document() {
        let rate = |json: &str| {
            parse_frame_rate_document(json.as_bytes())
                .unwrap()
                .map(|r| r.value)
        };
        assert_eq!(
            rate(r#"{"streams":[{"avg_frame_rate":"0/0","r_frame_rate":"25/1"}]}"#),
            Some(25.0)
        );
        assert_eq!(
            rate(r#"{"streams":[{"avg_frame_rate":"24000/1001"}]}"#),
            Some(23.976023976023978)
        );
        assert_eq!(rate(r#"{"streams":[]}"#), None);
        assert_eq!(rate(r#"{"streams":[{"avg_frame_rate":"0/0"}]}"#), None);
        assert!(parse_frame_rate_document(b"not json").is_err());
    }

    #[test]
    fn time_base_is_exact_and_never_guessed() {
        assert_eq!(
            parse_time_base_output("1/600\n").unwrap(),
            Ratio::new(1, 600)
        );
        assert_eq!(
            parse_time_base_output(" 2/1200 \n1/30").unwrap(),
            Ratio::new(1, 600)
        );
        assert_eq!(
            parse_time_base_output("1001/30000").unwrap(),
            Ratio::new(1001, 30000)
        );
        for invalid in ["", "N/A\n", "0/1", "-1/600", "1/0", "abc"] {
            assert!(parse_time_base_output(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn timestamp_args() {
        let (args, pin) = timestamp_preserving_output_args(Some(Ratio::new(1, 90000)));
        assert_eq!(
            args,
            [
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "demux",
                "-video_track_timescale",
                "90000"
            ]
        );
        assert_eq!(pin, TimescalePin::Pinned(90000));
        let (args, pin) = timestamp_preserving_output_args(Some(Ratio::new(1001, 30000)));
        assert_eq!(args.len(), 4);
        assert_eq!(pin, TimescalePin::NotRepresentable(Ratio::new(1001, 30000)));
        let (args, pin) = timestamp_preserving_output_args(None);
        assert_eq!(args.len(), 4);
        assert_eq!(pin, TimescalePin::Unavailable);
    }
}

//! Python bindings for the video domain (`rust/crates/lx-video`).
//!
//! Planning functions are pure. Process ownership goes through
//! [`VideoAttemptResources`] (`unsendable`: one owner per attempt, no
//! registry) or [`video_run_command`] for single probes. Every wait releases
//! the GIL; the cancellation probe re-acquires it each poll interval to
//! deliver pending Python signals (`KeyboardInterrupt`), which terminates the
//! process group, removes partial outputs and re-raises the signal error.
//! With host `VideoExecutionHooks`, Python only asks for argv here and the host
//! callback executes it.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::time::Duration;

use lx_video::attempt::{
    AttemptId, CleanupError, CleanupReport, ExistingOutputPolicy, OutputHandle,
    VideoAttemptResources as AttemptCore,
};
use lx_video::commands::{self, Argv, VideoFilterArg};
use lx_video::mask_plan::{
    self, CanonicalMaskOverrides, ConfigValue, MaskConfig, MaskFilter, MaskMode, MaskRegion,
    ProbedDimensions, RegionResolution,
};
use lx_video::process::{run_command, CommandSpec, FnProbe, ProcessPolicy};
use lx_video::Ratio;
use lx_video::{budget, encoder, filters, probe, ErrorKind as VideoErrorKind, VideoError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyString};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::{
    derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods},
    PyStubType, TypeInfo,
};

use crate::capabilities::NativeCapability;
use crate::errors::{NativeError, NativeResult};

/// Filesystem paths extracted once from Python's path protocol.
struct MediaPath(PathBuf);

impl Deref for MediaPath {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl<'py> FromPyObject<'py> for MediaPath {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        value.extract::<PathBuf>().map(Self)
    }
}

#[cfg(feature = "stub-gen")]
impl PyStubType for MediaPath {
    fn type_output() -> TypeInfo {
        crate::stubs::stub_type("str | os.PathLike[str]", &["os"])
    }
}

pub const CAPABILITIES: &[NativeCapability] = &[
    NativeCapability {
        name: "video_planning",
        contract: "video_planning_v1",
        legacy_contracts: &[],
    },
    NativeCapability {
        name: "video_process_ownership",
        contract: "video_process_ownership_v1",
        legacy_contracts: &[],
    },
];

impl From<VideoError> for NativeError {
    fn from(error: VideoError) -> Self {
        let message = error.to_string();
        match error.kind() {
            VideoErrorKind::Validation => NativeError::validation(message),
            VideoErrorKind::Integrity => NativeError::integrity(message),
            VideoErrorKind::Timeline => NativeError::timeline(message),
            VideoErrorKind::Process => NativeError::process(message),
            VideoErrorKind::Invariant => NativeError::invariant(message),
        }
    }
}

impl From<lx_video::process::ProcessError> for NativeError {
    fn from(error: lx_video::process::ProcessError) -> Self {
        NativeError::process(error.to_string())
    }
}

fn cleanup_error(error: &CleanupError) -> NativeError {
    let details: Vec<String> = error
        .failures
        .iter()
        .map(|failure| format!("{:?}: {}", failure.resource, failure.detail))
        .collect();
    NativeError::process(format!("{error} ({})", details.join("; ")))
}

/// A binding failure: a classified native error, or a Python exception
/// (for example a `KeyboardInterrupt` delivered during a wait) re-raised as is.
pub enum VideoBindError {
    Native(NativeError),
    Python(PyErr),
}

impl From<NativeError> for VideoBindError {
    fn from(error: NativeError) -> Self {
        Self::Native(error)
    }
}

impl From<PyErr> for VideoBindError {
    fn from(error: PyErr) -> Self {
        Self::Python(error)
    }
}

impl From<VideoBindError> for PyErr {
    fn from(error: VideoBindError) -> Self {
        match error {
            VideoBindError::Native(error) => error.into(),
            VideoBindError::Python(error) => error,
        }
    }
}

type BindResult<T> = Result<T, VideoBindError>;

fn timeout(seconds: f64) -> NativeResult<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(NativeError::validation(
            "timeout_seconds must be a positive finite number",
        ));
    }
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| NativeError::validation("timeout_seconds is out of range"))
}

fn argv(parts: Vec<String>) -> NativeResult<Argv> {
    Ok(Argv::from_parts(parts)?)
}

/// Runs `work` with the GIL released; a pending Python signal cancels it.
/// Returns the signal's exception in preference to the cancellation error.
fn with_signal_cancellation<T: Send>(
    py: Python<'_>,
    work: impl Send + FnOnce(&mut dyn lx_video::process::CancellationProbe) -> Result<T, NativeError>,
) -> BindResult<T> {
    let mut interrupt: Option<PyErr> = None;
    let result = py.allow_threads(|| {
        let mut probe = FnProbe(|| {
            Python::with_gil(|py| match py.check_signals() {
                Ok(()) => false,
                Err(error) => {
                    interrupt = Some(error);
                    true
                }
            })
        });
        work(&mut probe)
    });
    if let Some(error) = interrupt {
        return Err(VideoBindError::Python(error));
    }
    Ok(result?)
}

// ------------------------------------------------------------------ budget

/// Interval-subdivision probe positions, sorted.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_metadata_probe_frames(total_frames: i64, maximum_probes: i64) -> NativeResult<Vec<i64>> {
    Ok(budget::metadata_probe_frames(total_frames, maximum_probes)?
        .into_iter()
        .collect())
}

/// Rejects a non-finite or non-positive analysis budget.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_validate_analysis_budget(maximum_seconds: f64) -> NativeResult<()> {
    Ok(budget::validate_analysis_budget(maximum_seconds)?)
}

/// `None` to continue, else `(reason, projected_seconds)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_check_analysis_budget(
    total_frames: i64,
    completed_frames: i64,
    elapsed_seconds: f64,
    maximum_seconds: f64,
    project_completion: bool,
) -> NativeResult<Option<(String, Option<f64>)>> {
    let decision = budget::check_analysis_budget(
        budget::AnalysisProgress {
            total_frames,
            completed_frames,
            elapsed_seconds,
            maximum_seconds,
        },
        project_completion,
    )?;
    Ok(match decision {
        budget::BudgetDecision::Continue => None,
        budget::BudgetDecision::Exceeded {
            reason,
            projected_seconds,
        } => Some((reason.as_str().to_owned(), projected_seconds)),
    })
}

// ------------------------------------------------------------------ filters

/// `(video_filter, audio_filter)` that drop the given frame indices.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_build_frame_drop_filters(
    frames: Vec<i64>,
    frame_rate: f64,
) -> NativeResult<(String, String)> {
    let built = filters::build_frame_drop_filters(&frames, frame_rate)?;
    Ok((built.video_filter, built.audio_filter))
}

/// Inclusive runs of the sorted unique indices.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_frame_ranges(frames: Vec<i64>) -> NativeResult<Vec<(u64, u64)>> {
    Ok(filters::frame_ranges(&frames)?
        .into_iter()
        .map(|range| (range.start, range.end))
        .collect())
}

/// Returns the rate or raises for a non-finite or non-positive value.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_validated_frame_rate(frame_rate: f64) -> NativeResult<f64> {
    Ok(filters::validated_frame_rate(frame_rate)?)
}

/// Whether a filter expression is too long for argv and needs a script.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_needs_filter_script(expression: &str) -> bool {
    commands::needs_filter_script(expression)
}

/// `max(10, llm_timeout_seconds * 10)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_frame_removal_timeout_seconds(llm_timeout_seconds: i64) -> i64 {
    commands::frame_removal_timeout_seconds(llm_timeout_seconds)
}

// ------------------------------------------------------------------ probe parsing

/// `(video_codec, pixel_format, width, height, has_audio, container, can_stream_copy)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_parse_format(
    stdout: &Bound<'_, PyBytes>,
) -> NativeResult<(String, String, u64, u64, bool, String, bool)> {
    let parsed = probe::parse_video_format(stdout.as_bytes())?;
    Ok((
        parsed.video_codec,
        parsed.pixel_format,
        parsed.width,
        parsed.height,
        parsed.has_audio,
        parsed.container,
        parsed.can_stream_copy,
    ))
}

/// The first video stream's frame rate, or `None` when unusable.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_parse_frame_rate_document(stdout: &Bound<'_, PyBytes>) -> NativeResult<Option<f64>> {
    Ok(probe::parse_frame_rate_document(stdout.as_bytes())?.map(|rate| rate.value))
}

/// Parses an FFprobe frame-rate string (`30000/1001`, `25`, ...).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_parse_frame_rate_text(text: &str) -> Option<f64> {
    probe::parse_frame_rate_text(text).map(|rate| rate.value)
}

/// Exact `(numerator, denominator)` of the probed time base; never guessed.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_parse_time_base(stdout: &str) -> NativeResult<(i64, i64)> {
    let base = probe::parse_time_base_output(stdout)?;
    Ok((*base.numer(), *base.denom()))
}

/// Timestamp-preserving output options; `time_base_known=False` leaves the
/// MP4 timescale to the muxer.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_timestamp_args(
    time_base_known: bool,
    numerator: i64,
    denominator: i64,
) -> NativeResult<Vec<String>> {
    let base = if !time_base_known {
        None
    } else if denominator <= 0 || numerator <= 0 {
        return Err(NativeError::validation(
            "time base must be a positive fraction",
        ));
    } else {
        Some(Ratio::new(numerator, denominator))
    };
    Ok(probe::timestamp_preserving_output_args(base).0)
}

/// Whether `-c copy` is viable for these codec and pixel-format names.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_can_use_stream_copy(
    video_codec: &str,
    pixel_format: &str,
    audio_codecs: Vec<String>,
) -> bool {
    let audio: Vec<&str> = audio_codecs.iter().map(String::as_str).collect();
    probe::can_use_stream_copy(video_codec, pixel_format, &audio)
}

// ------------------------------------------------------------------ encoder

/// Encoder argv fragment for `kind` (`nvenc`/`cpu`) and `mode`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_encoder_args(kind: &str, mode: &str, fallback: bool) -> NativeResult<Vec<String>> {
    Ok(encoder::build_encoder_args(
        encoder::EncoderKind::parse(kind)?,
        encoder::QualityMode::parse(mode)?,
        fallback,
    ))
}

/// `(name, preset_param, preset_value, quality_param, quality_value, type, fallback_preset)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_preferred_encoder(
    kind: &str,
) -> NativeResult<(String, String, String, String, String, String, String)> {
    let profile = encoder::preferred_encoder(encoder::EncoderKind::parse(kind)?);
    Ok((
        profile.name.to_owned(),
        profile.preset_param.to_owned(),
        profile.preset_value.to_owned(),
        profile.quality_param.to_owned(),
        profile.quality_value.to_owned(),
        profile.kind.as_str().to_owned(),
        profile.fallback_preset.to_owned(),
    ))
}

/// Argv of the NVENC availability probe.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_nvenc_probe_argv() -> Vec<String> {
    encoder::nvenc_probe_argv()
}

// ------------------------------------------------------------------ mask plans

/// A resolved mask region (`VideoMaskRegionCore` fields).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(frozen, module = "lx_anonymizer._lx_anonymizer_native")]
#[derive(Clone, Copy)]
pub struct NativeMaskRegion {
    #[pyo3(get)]
    x: i64,
    #[pyo3(get)]
    y: i64,
    #[pyo3(get)]
    width: i64,
    #[pyo3(get)]
    height: i64,
    #[pyo3(get)]
    image_width: i64,
    #[pyo3(get)]
    image_height: i64,
    #[pyo3(get)]
    configured_x: i64,
    #[pyo3(get)]
    configured_y: i64,
    #[pyo3(get)]
    configured_width: i64,
    #[pyo3(get)]
    configured_height: i64,
}

impl From<MaskRegion> for NativeMaskRegion {
    fn from(region: MaskRegion) -> Self {
        Self {
            x: region.x,
            y: region.y,
            width: region.width,
            height: region.height,
            image_width: region.image_width,
            image_height: region.image_height,
            configured_x: region.configured_x,
            configured_y: region.configured_y,
            configured_width: region.configured_width,
            configured_height: region.configured_height,
        }
    }
}

impl From<NativeMaskRegion> for MaskRegion {
    fn from(region: NativeMaskRegion) -> Self {
        Self {
            x: region.x,
            y: region.y,
            width: region.width,
            height: region.height,
            image_width: region.image_width,
            image_height: region.image_height,
            configured_x: region.configured_x,
            configured_y: region.configured_y,
            configured_width: region.configured_width,
            configured_height: region.configured_height,
        }
    }
}

fn config_value(value: &Bound<'_, PyAny>) -> PyResult<ConfigValue> {
    if value.is_none() {
        return Ok(ConfigValue::Missing);
    }
    if value.is_instance_of::<PyBool>() || value.is_instance_of::<PyInt>() {
        return value.extract::<i64>().map(ConfigValue::Int).map_err(|_| {
            PyErr::from(NativeError::validation(
                "mask coordinate is out of the 64-bit range",
            ))
        });
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(ConfigValue::Float(value.extract::<f64>()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(ConfigValue::Text(value.extract::<String>()?));
    }
    Ok(ConfigValue::Unsupported(
        value.get_type().name()?.to_string(),
    ))
}

/// Resolves the mask region; `(region, "")` or `(None, rejection_reason)`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_resolve_mask_region(
    default: (i64, i64, i64, i64, i64, i64),
    overrides: Vec<(String, Bound<'_, PyAny>)>,
    probed: (i64, i64),
) -> BindResult<(Option<NativeMaskRegion>, String)> {
    let mut entries: BTreeMap<String, ConfigValue> = BTreeMap::new();
    for (key, value) in overrides {
        entries.insert(key, config_value(&value)?);
    }
    let (x, y, width, height, image_width, image_height) = default;
    let resolution = mask_plan::resolve_mask_region(
        MaskConfig {
            x,
            y,
            width,
            height,
            image_width,
            image_height,
        },
        &CanonicalMaskOverrides::from_entries(&entries),
        ProbedDimensions {
            width: probed.0,
            height: probed.1,
        },
    )
    .map_err(NativeError::from)?;
    Ok(match resolution {
        RegionResolution::Region(region) => (Some(region.into()), String::new()),
        RegionResolution::Rejected(rejection) => (None, format!("{rejection:?}")),
    })
}

/// The `-vf` expression for a region, or `None` when nothing needs masking.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_mask_filter(region: NativeMaskRegion, mode: &str) -> NativeResult<Option<String>> {
    Ok(
        match mask_plan::build_mask_filter(region.into(), MaskMode::parse(mode)?)? {
            MaskFilter::Filter(expression) => Some(expression),
            MaskFilter::Unchanged => None,
        },
    )
}

/// Output `(width, height)` a masked video must have.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_expected_output_dimensions(
    region: NativeMaskRegion,
    mode: &str,
) -> NativeResult<(i64, i64)> {
    Ok(mask_plan::expected_output_dimensions(
        region.into(),
        MaskMode::parse(mode)?,
    )?)
}

/// `VideoProcessor.mask_video` drawbox filter, or `None` when nothing is masked.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_processor_mask_filter(
    config: (i64, i64, i64, i64, i64, i64),
) -> NativeResult<Option<String>> {
    let (x, y, width, height, image_width, image_height) = config;
    Ok(mask_plan::processor_mask_filter(MaskConfig {
        x,
        y,
        width,
        height,
        image_width,
        image_height,
    })?)
}

/// Dimension backfill status for probed source and anonymized dimensions.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_plan_dimension_backfill(
    source: (i64, i64),
    anonymized: (i64, i64),
    dry_run: bool,
) -> String {
    mask_plan::plan_dimension_backfill(source, anonymized, dry_run)
        .status()
        .to_owned()
}

/// Validates the ROI bounds of `_validate_roi`; returns `valid`, `negative`, `empty` or `too_large`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_validate_roi_bounds(x: i64, y: i64, width: i64, height: i64) -> String {
    match mask_plan::validate_roi_bounds(x, y, width, height) {
        mask_plan::RoiValidity::Valid => "valid",
        mask_plan::RoiValidity::Negative => "negative",
        mask_plan::RoiValidity::Empty => "empty",
        mask_plan::RoiValidity::TooLarge => "too_large",
    }
    .to_owned()
}

// ------------------------------------------------------------------ argv builders

/// `filter_kind` is `inline` (`filter` is the expression) or `script`
/// (`filter` is the attempt-owned script path).
fn filter_arg(filter_kind: &str, filter: String) -> NativeResult<VideoFilterArg> {
    match filter_kind {
        "inline" => Ok(VideoFilterArg::Inline(filter)),
        "script" => Ok(VideoFilterArg::Script(PathBuf::from(filter))),
        other => Err(NativeError::validation(format!(
            "filter_kind must be 'inline' or 'script', got {other:?}"
        ))),
    }
}

/// Argv of an FFprobe probe: `kind` is `format`, `frame_rate` or `time_base`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_ffprobe_argv(kind: &str, video: MediaPath) -> NativeResult<Vec<String>> {
    let built = match kind {
        "format" => commands::ffprobe_format_argv(&video)?,
        "frame_rate" => commands::ffprobe_frame_rate_argv(&video)?,
        "time_base" => commands::ffprobe_time_base_argv(&video)?,
        other => {
            return Err(NativeError::validation(format!(
                "unknown ffprobe kind {other:?}"
            )))
        }
    };
    Ok(built.into_vec())
}

/// Stream copy (`kind="copy"`) or mask-path copy (`kind="mask_copy"`) or
/// detector finalisation (`kind="finalize"`).
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_copy_argv(kind: &str, input: MediaPath, output: MediaPath) -> NativeResult<Vec<String>> {
    let built = match kind {
        "copy" => commands::stream_copy_argv(&input, &output)?,
        "mask_copy" => commands::mask_copy_stream_argv(&input, &output)?,
        "finalize" => commands::finalize_video_only_argv(&input, &output)?,
        other => {
            return Err(NativeError::validation(format!(
                "unknown copy kind {other:?}"
            )))
        }
    };
    Ok(built.into_vec())
}

/// Fast re-encode argv.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_reencode_argv(
    input: MediaPath,
    encoder_args: Vec<String>,
    output: MediaPath,
) -> NativeResult<Vec<String>> {
    Ok(commands::reencode_argv(&input, &encoder_args, &output)?.into_vec())
}

/// Pixel-format conversion argv; empty `encoder_args` selects the named CPU fallback.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_pixel_conversion_argv(
    input: MediaPath,
    output: MediaPath,
    target_pixel_format: &str,
    encoder_args: Vec<String>,
) -> NativeResult<Vec<String>> {
    let built = if encoder_args.is_empty() {
        commands::pixel_conversion_cpu_fallback_argv(&input, &output, target_pixel_format)?
    } else {
        commands::pixel_conversion_argv(&input, &output, target_pixel_format, &encoder_args)?
    };
    Ok(built.into_vec())
}

/// `VideoProcessor.mask_video` argv.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_processor_mask_argv(
    input: MediaPath,
    video_filter: &str,
    encoder_args: Vec<String>,
    output: MediaPath,
) -> NativeResult<Vec<String>> {
    Ok(commands::processor_mask_argv(&input, video_filter, &encoder_args, &output)?.into_vec())
}

/// PNG frame extraction argv.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_extract_frames_argv(
    video: MediaPath,
    output_dir: MediaPath,
    fps: u32,
) -> NativeResult<Vec<String>> {
    Ok(commands::extract_frames_argv(&video, &output_dir, fps)?.into_vec())
}

/// `VideoProcessor.remove_frames_streaming` argv.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_processor_remove_frames_argv(
    input: MediaPath,
    video_filter: &str,
    encoder_args: Vec<String>,
    timestamp_args: Vec<String>,
    output: MediaPath,
) -> NativeResult<Vec<String>> {
    Ok(commands::processor_remove_frames_argv(
        &input,
        video_filter,
        &encoder_args,
        &timestamp_args,
        &output,
    )?
    .into_vec())
}

/// `MaskApplication.mask_video_streaming` argv.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_mask_streaming_argv(
    input: MediaPath,
    video_filter: &str,
    encoder_args: Vec<String>,
    output: MediaPath,
) -> NativeResult<Vec<String>> {
    Ok(commands::mask_streaming_argv(&input, video_filter, &encoder_args, &output)?.into_vec())
}

/// Frame-cleaner removal argv; `fallback=True` builds the named CPU fallback.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_frame_removal_argv(
    filter_kind: &str,
    filter: String,
    input: MediaPath,
    encoder_args: Vec<String>,
    timestamp_args: Vec<String>,
    output: MediaPath,
    fallback: bool,
) -> NativeResult<Vec<String>> {
    let filter = filter_arg(filter_kind, filter)?;
    let built = if fallback {
        commands::cpu_fallback_frame_removal_argv(
            &input,
            &filter,
            &encoder_args,
            &timestamp_args,
            &output,
        )?
    } else {
        commands::direct_frame_removal_argv(
            &input,
            &filter,
            &encoder_args,
            &timestamp_args,
            &output,
        )?
    };
    Ok(built.into_vec())
}

/// Named-pipe `(writer, reader)` argv pair.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_named_pipe_argv(
    filter_kind: &str,
    filter: String,
    input: MediaPath,
    pipe: MediaPath,
    output: MediaPath,
) -> NativeResult<(Vec<String>, Vec<String>)> {
    let filter = filter_arg(filter_kind, filter)?;
    Ok((
        commands::named_pipe_filter_argv(&input, &pipe, &filter)?.into_vec(),
        commands::named_pipe_copy_argv(&pipe, &output)?.into_vec(),
    ))
}

/// `{stem}.dimension-backfill.{pid}{suffix}` beside the anonymized video.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_backfill_temp_output(anonymized: MediaPath, pid: u32) -> NativeResult<String> {
    Ok(mask_plan::backfill_temp_output(&anonymized, pid)?
        .to_string_lossy()
        .into_owned())
}

// ------------------------------------------------------------------ processes

fn spec(parts: Vec<String>, capture_stdout_limit: usize) -> NativeResult<CommandSpec> {
    Ok(CommandSpec::capture_stdout(
        argv(parts)?,
        capture_stdout_limit,
    ))
}

fn discard_spec(parts: Vec<String>) -> NativeResult<CommandSpec> {
    Ok(CommandSpec::discard_stdout(argv(parts)?))
}

fn policy(grace_seconds: f64, reap_seconds: f64) -> NativeResult<ProcessPolicy> {
    Ok(ProcessPolicy {
        grace_period: timeout(grace_seconds)?,
        reap_timeout: timeout(reap_seconds)?,
        ..ProcessPolicy::default()
    })
}

/// Runs one owned command (own process group, deadline, SIGTERM/SIGKILL,
/// bounded reap). Returns `(stdout, stderr_tail)`; non-zero exit raises
/// `NativeProcessError`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_run_command(
    py: Python<'_>,
    argv: Vec<String>,
    timeout_seconds: f64,
    capture_stdout_limit: usize,
) -> BindResult<(Py<PyBytes>, Py<PyBytes>)> {
    let command = spec(argv, capture_stdout_limit)?;
    let deadline = timeout(timeout_seconds)?;
    let policy = policy(1.0, 1.0)?;
    let output = with_signal_cancellation(py, |cancel| {
        Ok(run_command(&command, &policy, deadline, cancel)?)
    })?;
    Ok((
        PyBytes::new_bound(py, &output.stdout).unbind(),
        PyBytes::new_bound(py, &output.stderr_tail).unbind(),
    ))
}

/// Cleanup report of a closed attempt.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(frozen, module = "lx_anonymizer._lx_anonymizer_native")]
pub struct VideoCleanupReport {
    #[pyo3(get)]
    children_terminated: usize,
    #[pyo3(get)]
    fifos_removed: usize,
    #[pyo3(get)]
    filter_scripts_removed: usize,
    #[pyo3(get)]
    partial_outputs_removed: Vec<String>,
    #[pyo3(get)]
    committed_outputs: Vec<String>,
    #[pyo3(get)]
    temp_dir_removed: bool,
}

impl From<CleanupReport> for VideoCleanupReport {
    fn from(report: CleanupReport) -> Self {
        let paths = |paths: Vec<PathBuf>| {
            paths
                .into_iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect()
        };
        Self {
            children_terminated: report.children_terminated,
            fifos_removed: report.fifos_removed,
            filter_scripts_removed: report.filter_scripts_removed,
            partial_outputs_removed: paths(report.partial_outputs_removed),
            committed_outputs: paths(report.committed_outputs),
            temp_dir_removed: report.temp_dir_removed,
        }
    }
}

/// The single owner of every FFmpeg process, FIFO, filter script, temporary
/// directory and candidate output of one video attempt. Not shareable across
/// threads; there is no registry. `close()` returns a report; dropping the
/// object without `close()` performs the same cleanup.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(unsendable, module = "lx_anonymizer._lx_anonymizer_native")]
pub struct VideoAttemptResources {
    inner: Option<AttemptCore>,
    outputs: Vec<OutputHandle>,
}

impl VideoAttemptResources {
    fn core(&mut self) -> NativeResult<&mut AttemptCore> {
        self.inner
            .as_mut()
            .ok_or_else(|| NativeError::validation("video attempt resources are closed"))
    }

    fn output(&self, handle: usize) -> NativeResult<OutputHandle> {
        self.outputs
            .get(handle)
            .copied()
            .ok_or_else(|| NativeError::validation("unknown output handle"))
    }
}

/// Creates one attempt's resource owner with its private directory inside
/// `staging_dir` (the caller's attempt directory). There is no Python
/// constructor: this is the only way to obtain one.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
fn video_attempt_resources(
    attempt_id: &str,
    staging_dir: MediaPath,
    grace_seconds: f64,
    reap_seconds: f64,
) -> NativeResult<VideoAttemptResources> {
    let core = AttemptCore::new(
        AttemptId::new(attempt_id)?,
        &staging_dir,
        policy(grace_seconds, reap_seconds)?,
    )?;
    Ok(VideoAttemptResources {
        inner: Some(core),
        outputs: Vec::new(),
    })
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl VideoAttemptResources {
    /// The private temporary directory.
    fn temp_path(&mut self) -> NativeResult<String> {
        Ok(self.core()?.temp_path().to_string_lossy().into_owned())
    }

    /// Writes an attempt-owned FFmpeg filter script and returns its path.
    fn write_filter_script(&mut self, content: &str) -> NativeResult<String> {
        Ok(self
            .core()?
            .write_filter_script(content)?
            .to_string_lossy()
            .into_owned())
    }

    /// Creates an attempt-owned FIFO `<stem>-<n><suffix>` and returns its path.
    fn create_fifo(&mut self, stem: &str, suffix: &str) -> NativeResult<String> {
        Ok(self
            .core()?
            .create_fifo(stem, suffix)?
            .to_string_lossy()
            .into_owned())
    }

    /// Claims a candidate output path; a pre-existing file is a collision
    /// unless `replace_attempt_owned` is true.
    fn claim_output(&mut self, path: MediaPath, replace_attempt_owned: bool) -> BindResult<usize> {
        let policy = if replace_attempt_owned {
            ExistingOutputPolicy::ReplaceAttemptOwned
        } else {
            ExistingOutputPolicy::Refuse
        };
        let handle = self.core()?.claim_output(&path, policy).map_err(|error| {
            if matches!(error, VideoError::OutputCollision) {
                VideoBindError::Python(pyo3::exceptions::PyFileExistsError::new_err(
                    error.to_string(),
                ))
            } else {
                VideoBindError::Native(error.into())
            }
        })?;
        self.outputs.push(handle);
        Ok(self.outputs.len() - 1)
    }

    /// Removes a pending output; returns whether a file was removed.
    fn discard_output(&mut self, handle: usize) -> NativeResult<bool> {
        let output = self.output(handle)?;
        self.core()?
            .discard_output(output)
            .map_err(|error| cleanup_error(&error))
    }

    /// Validates (exists, regular, non-empty) and commits an output; returns
    /// its size. An invalid output is removed and raises `NativeIntegrityError`.
    fn commit_output(&mut self, handle: usize) -> NativeResult<u64> {
        let output = self.output(handle)?;
        Ok(self.core()?.commit_output(output)?.bytes)
    }

    /// Runs a command to a zero exit status; returns `(stdout, stderr_tail)`.
    fn run(
        &mut self,
        py: Python<'_>,
        argv: Vec<String>,
        timeout_seconds: f64,
        capture_stdout_limit: usize,
    ) -> BindResult<(Py<PyBytes>, Py<PyBytes>)> {
        let command = spec(argv, capture_stdout_limit)?;
        let deadline = timeout(timeout_seconds)?;
        let core = self.core()?;
        let output =
            with_signal_cancellation(py, |cancel| Ok(core.run(&command, deadline, cancel)?))?;
        Ok((
            PyBytes::new_bound(py, &output.stdout).unbind(),
            PyBytes::new_bound(py, &output.stderr_tail).unbind(),
        ))
    }

    /// Runs a command writing `output`, then commits it; on any failure
    /// (including an interrupt) the partial output is removed. Returns bytes.
    fn run_into_output(
        &mut self,
        py: Python<'_>,
        argv: Vec<String>,
        output: usize,
        timeout_seconds: f64,
    ) -> BindResult<u64> {
        let command = discard_spec(argv)?;
        let deadline = timeout(timeout_seconds)?;
        let handle = self.output(output)?;
        let core = self.core()?;
        let result = with_signal_cancellation(py, |cancel| {
            Ok(core
                .run_into_output(&command, handle, deadline, cancel)?
                .1
                .bytes)
        });
        if result.is_err() {
            // An interrupt surfaces before run_into_output could clean up.
            let _ = core.discard_output(handle);
        }
        result
    }

    /// Runs a FIFO writer/reader pair into `output` and commits it.
    fn run_fifo_pipeline(
        &mut self,
        py: Python<'_>,
        writer: Vec<String>,
        reader: Vec<String>,
        output: usize,
        timeout_seconds: f64,
    ) -> BindResult<u64> {
        let writer = discard_spec(writer)?;
        let reader = discard_spec(reader)?;
        let deadline = timeout(timeout_seconds)?;
        let handle = self.output(output)?;
        let core = self.core()?;
        let result = with_signal_cancellation(py, |cancel| {
            Ok(core
                .run_fifo_pipeline(&writer, &reader, handle, deadline, cancel)?
                .bytes)
        });
        if result.is_err() {
            let _ = core.discard_output(handle);
        }
        result
    }

    /// Terminates remaining children and removes FIFOs, scripts, pending
    /// outputs and the private directory. Idempotent after the first call.
    fn close(&mut self) -> NativeResult<Option<VideoCleanupReport>> {
        match self.inner.take() {
            None => Ok(None),
            Some(core) => core
                .close()
                .map(|report| Some(report.into()))
                .map_err(|error| cleanup_error(&error)),
        }
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeMaskRegion>()?;
    module.add_class::<VideoCleanupReport>()?;
    module.add_class::<VideoAttemptResources>()?;
    for function in [
        wrap_pyfunction!(video_metadata_probe_frames, module)?,
        wrap_pyfunction!(video_validate_analysis_budget, module)?,
        wrap_pyfunction!(video_check_analysis_budget, module)?,
        wrap_pyfunction!(video_build_frame_drop_filters, module)?,
        wrap_pyfunction!(video_frame_ranges, module)?,
        wrap_pyfunction!(video_validated_frame_rate, module)?,
        wrap_pyfunction!(video_needs_filter_script, module)?,
        wrap_pyfunction!(video_frame_removal_timeout_seconds, module)?,
        wrap_pyfunction!(video_parse_format, module)?,
        wrap_pyfunction!(video_parse_frame_rate_document, module)?,
        wrap_pyfunction!(video_parse_frame_rate_text, module)?,
        wrap_pyfunction!(video_parse_time_base, module)?,
        wrap_pyfunction!(video_timestamp_args, module)?,
        wrap_pyfunction!(video_can_use_stream_copy, module)?,
        wrap_pyfunction!(video_encoder_args, module)?,
        wrap_pyfunction!(video_preferred_encoder, module)?,
        wrap_pyfunction!(video_nvenc_probe_argv, module)?,
        wrap_pyfunction!(video_resolve_mask_region, module)?,
        wrap_pyfunction!(video_mask_filter, module)?,
        wrap_pyfunction!(video_expected_output_dimensions, module)?,
        wrap_pyfunction!(video_processor_mask_filter, module)?,
        wrap_pyfunction!(video_plan_dimension_backfill, module)?,
        wrap_pyfunction!(video_validate_roi_bounds, module)?,
        wrap_pyfunction!(video_ffprobe_argv, module)?,
        wrap_pyfunction!(video_copy_argv, module)?,
        wrap_pyfunction!(video_reencode_argv, module)?,
        wrap_pyfunction!(video_pixel_conversion_argv, module)?,
        wrap_pyfunction!(video_processor_mask_argv, module)?,
        wrap_pyfunction!(video_extract_frames_argv, module)?,
        wrap_pyfunction!(video_processor_remove_frames_argv, module)?,
        wrap_pyfunction!(video_mask_streaming_argv, module)?,
        wrap_pyfunction!(video_frame_removal_argv, module)?,
        wrap_pyfunction!(video_named_pipe_argv, module)?,
        wrap_pyfunction!(video_backfill_temp_output, module)?,
        wrap_pyfunction!(video_run_command, module)?,
        wrap_pyfunction!(video_attempt_resources, module)?,
    ] {
        module.add_function(function)?;
    }
    Ok(())
}

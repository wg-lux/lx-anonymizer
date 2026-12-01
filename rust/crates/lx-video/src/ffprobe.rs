//! FFprobe execution through an owned, bounded process runner.

use std::path::Path;
use std::time::Duration;

use num_rational::Ratio;

use crate::attempt::VideoAttemptResources;
use crate::commands::{ffprobe_format_argv, ffprobe_frame_rate_argv, ffprobe_time_base_argv};
use crate::error::{VideoError, VideoResult};
use crate::probe::{
    FrameRate, MAX_FFPROBE_JSON_BYTES, VideoFormatProbe, parse_frame_rate_document,
    parse_time_base_output, parse_video_format,
};
use crate::process::{CancellationProbe, CommandSpec, ProcessOutput, ProcessPolicy, run_command};

/// Default FFprobe deadline (matches `DEFAULT_FFPROBE_TIMEOUT_SECONDS`).
pub const DEFAULT_FFPROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Something that runs one command with ownership guarantees.
pub trait CommandRunner {
    /// Runs `spec` to a zero exit status within `deadline`.
    fn run_command(
        &mut self,
        spec: &CommandSpec,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<ProcessOutput>;
}

impl CommandRunner for VideoAttemptResources {
    fn run_command(
        &mut self,
        spec: &CommandSpec,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<ProcessOutput> {
        self.run(spec, deadline, cancel)
    }
}

/// Runs commands outside an attempt with the same bounded ownership.
#[derive(Debug, Clone, Default)]
pub struct StandaloneRunner {
    /// Process policy.
    pub policy: ProcessPolicy,
}

impl CommandRunner for StandaloneRunner {
    fn run_command(
        &mut self,
        spec: &CommandSpec,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<ProcessOutput> {
        Ok(run_command(spec, &self.policy, deadline, cancel)?)
    }
}

/// `detect_video_format` with typed errors (no unknown-format fallback here).
pub fn probe_video_format(
    runner: &mut dyn CommandRunner,
    video: &Path,
    deadline: Duration,
    cancel: &mut dyn CancellationProbe,
) -> VideoResult<VideoFormatProbe> {
    let spec = CommandSpec::capture_stdout(ffprobe_format_argv(video)?, MAX_FFPROBE_JSON_BYTES);
    let output = runner.run_command(&spec, deadline, cancel)?;
    parse_video_format(&output.stdout)
}

/// `detect_video_frame_rate` with typed errors; `Ok(None)` means "use the
/// caller's named default".
pub fn probe_frame_rate(
    runner: &mut dyn CommandRunner,
    video: &Path,
    deadline: Duration,
    cancel: &mut dyn CancellationProbe,
) -> VideoResult<Option<FrameRate>> {
    let spec = CommandSpec::capture_stdout(ffprobe_frame_rate_argv(video)?, MAX_FFPROBE_JSON_BYTES);
    let output = runner.run_command(&spec, deadline, cancel)?;
    parse_frame_rate_document(&output.stdout)
}

/// `detect_video_time_base`: exact, never guessed.
pub fn probe_time_base(
    runner: &mut dyn CommandRunner,
    video: &Path,
    deadline: Duration,
    cancel: &mut dyn CancellationProbe,
) -> VideoResult<Ratio<i64>> {
    let spec = CommandSpec::capture_stdout(ffprobe_time_base_argv(video)?, 64 * 1024);
    let output = runner.run_command(&spec, deadline, cancel)?;
    let text = std::str::from_utf8(&output.stdout)
        .map_err(|_| VideoError::validation("time_base", "ffprobe output is not UTF-8"))?;
    parse_time_base_output(text)
}

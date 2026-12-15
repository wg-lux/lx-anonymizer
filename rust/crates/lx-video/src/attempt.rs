//! `VideoAttemptResources`: the single owner of every FFmpeg child process,
//! FIFO, filter script, temporary directory and candidate output of one
//! video attempt.
//!
//! The owner is not `Clone` and there is no global registry. Temporary files
//! live in one private directory created inside the caller's attempt staging
//! directory. On failure a pending output is removed and any cleanup failure
//! is attached to the original error. `close()` returns a typed report;
//! `Drop` performs the same cleanup when `close()` was not called.

use std::fs::OpenOptions;
use std::io::Write as _;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tempfile::TempDir;

use crate::error::{VideoError, VideoResult};
use crate::fifo::{create_fifo, validated_stem};
use crate::process::{
    CancellationProbe, CommandSpec, OwnedChild, ProcessOutput, ProcessPolicy, TerminationReport,
};

/// An opaque attempt identifier: `[A-Za-z0-9_-]{1,64}`, used in temp names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptId(String);

impl AttemptId {
    /// Validates the identifier.
    pub fn new(value: &str) -> VideoResult<Self> {
        validated_stem(value)
            .map(|stem| Self(stem.to_owned()))
            .map_err(|_| {
                VideoError::validation("attempt_id", "attempt id must match [A-Za-z0-9_-]{1,64}")
            })
    }

    /// The identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What to do when a claimed output path already exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExistingOutputPolicy {
    /// A pre-existing file is a collision (the contract default).
    Refuse,
    /// The caller proved the existing file belongs to this attempt; it is
    /// overwritten and removed again if the attempt fails.
    ReplaceAttemptOwned,
}

/// Handle to a child owned by an attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChildHandle(usize);

/// Handle to an output claimed by an attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputHandle(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputState {
    Pending,
    Committed,
    Discarded,
}

#[derive(Debug)]
struct OwnedOutput {
    path: PathBuf,
    state: OutputState,
}

/// A validated, non-empty candidate file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedOutput {
    /// The candidate path.
    pub path: PathBuf,
    /// Its size in bytes (> 0).
    pub bytes: u64,
}

/// What cleanup did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanupReport {
    /// Children still running at cleanup that were terminated and reaped.
    pub children_terminated: usize,
    /// FIFOs removed.
    pub fifos_removed: usize,
    /// Filter scripts removed.
    pub filter_scripts_removed: usize,
    /// Pending (uncommitted) outputs removed.
    pub partial_outputs_removed: Vec<PathBuf>,
    /// Committed outputs left in place.
    pub committed_outputs: Vec<PathBuf>,
    /// The private temporary directory was removed.
    pub temp_dir_removed: bool,
}

/// The kind of resource whose cleanup failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceKind {
    /// A child process.
    Child,
    /// A named pipe.
    Fifo,
    /// A filter script.
    FilterScript,
    /// A pending output.
    PartialOutput,
    /// The private temporary directory.
    TempDir,
}

/// One resource that could not be cleaned up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanupFailure {
    /// Resource kind.
    pub resource: ResourceKind,
    /// Path, for filesystem resources.
    pub path: Option<PathBuf>,
    /// Operating-system detail.
    pub detail: String,
}

/// Cleanup failed for at least one resource; `report` has what succeeded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("cleanup failed for {} attempt resource(s)", failures.len())]
pub struct CleanupError {
    /// Each failure.
    pub failures: Vec<CleanupFailure>,
    /// What did succeed.
    pub report: CleanupReport,
}

impl CleanupError {
    #[cfg(test)]
    pub(crate) fn for_tests() -> Self {
        Self {
            failures: vec![CleanupFailure {
                resource: ResourceKind::TempDir,
                path: None,
                detail: "test".into(),
            }],
            report: CleanupReport::default(),
        }
    }
}

fn remove_path(path: &Path) -> std::io::Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// The resource owner of one video attempt.
#[derive(Debug)]
pub struct VideoAttemptResources {
    attempt_id: AttemptId,
    temp_dir: Option<TempDir>,
    temp_path: PathBuf,
    policy: ProcessPolicy,
    children: Vec<Option<OwnedChild>>,
    fifos: Vec<PathBuf>,
    filter_scripts: Vec<PathBuf>,
    outputs: Vec<OwnedOutput>,
    counter: u64,
    closed: bool,
}

impl VideoAttemptResources {
    /// Creates the private `lx-anonymizer-<attempt>-*` directory (mode 0700)
    /// inside `staging_dir`, which must be an existing, non-symlink directory.
    pub fn new(
        attempt_id: AttemptId,
        staging_dir: &Path,
        policy: ProcessPolicy,
    ) -> VideoResult<Self> {
        let metadata = std::fs::symlink_metadata(staging_dir).map_err(|source| VideoError::Io {
            operation: "stat staging directory",
            path: staging_dir.to_path_buf(),
            source,
        })?;
        if !metadata.is_dir() {
            return Err(VideoError::validation(
                "staging_dir",
                "staging directory must be a directory, not a symlink or file",
            ));
        }
        let temp_dir = tempfile::Builder::new()
            .prefix(&format!("lx-anonymizer-{}-", attempt_id.as_str()))
            .tempdir_in(staging_dir)
            .map_err(|source| VideoError::Io {
                operation: "create attempt temp directory",
                path: staging_dir.to_path_buf(),
                source,
            })?;
        let temp_path = temp_dir.path().to_path_buf();
        Ok(Self {
            attempt_id,
            temp_dir: Some(temp_dir),
            temp_path,
            policy,
            children: Vec::new(),
            fifos: Vec::new(),
            filter_scripts: Vec::new(),
            outputs: Vec::new(),
            counter: 0,
            closed: false,
        })
    }

    /// The attempt identifier.
    pub fn attempt_id(&self) -> &AttemptId {
        &self.attempt_id
    }

    /// The private temporary directory.
    pub fn temp_path(&self) -> &Path {
        &self.temp_path
    }

    /// The process policy.
    pub fn policy(&self) -> &ProcessPolicy {
        &self.policy
    }

    fn next_index(&mut self) -> u64 {
        let index = self.counter;
        self.counter = self.counter.saturating_add(1);
        index
    }

    /// Creates a FIFO `<stem>-<n><suffix>` in the private directory.
    pub fn create_fifo(&mut self, stem: &str, suffix: &str) -> VideoResult<PathBuf> {
        let stem = validated_stem(stem)?;
        if !suffix.is_empty() {
            validated_stem(suffix.trim_start_matches('.'))?;
            if !suffix.starts_with('.') {
                return Err(VideoError::validation(
                    "suffix",
                    "suffix must start with '.'",
                ));
            }
        }
        let index = self.next_index();
        let path = create_fifo(&self.temp_path, &format!("{stem}-{index}{suffix}"))?;
        self.fifos.push(path.clone());
        Ok(path)
    }

    /// Writes a mode-0600 FFmpeg filter script into the private directory.
    pub fn write_filter_script(&mut self, content: &str) -> VideoResult<PathBuf> {
        let index = self.next_index();
        let path = self.temp_path.join(format!("filter-{index}.vf.ffscript"));
        let io_error = |source| VideoError::Io {
            operation: "write filter script",
            path: path.clone(),
            source,
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(io_error)?;
        self.filter_scripts.push(path.clone());
        file.write_all(content.as_bytes()).map_err(io_error)?;
        file.sync_all().map_err(io_error)?;
        Ok(path)
    }

    /// Claims a caller-provided candidate path for this attempt.
    ///
    /// The parent must be an existing directory; the name must keep a media
    /// suffix; a pre-existing file is refused unless the caller proved
    /// ownership, in which case it is removed and re-reserved empty so stale
    /// bytes can never be committed. On failure the pending output is removed.
    pub fn claim_output(
        &mut self,
        path: &Path,
        existing: ExistingOutputPolicy,
    ) -> VideoResult<OutputHandle> {
        crate::commands::media_path_arg(path, "output_video")?;
        let has_suffix = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| !extension.is_empty());
        if !has_suffix {
            return Err(VideoError::validation(
                "output_video",
                "output path must keep a media suffix",
            ));
        }
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(VideoError::validation(
                "output_video",
                "output parent must be an existing directory",
            ));
        }
        // A discarded claim may be re-claimed (the named CPU fallback reruns
        // into the same candidate path after the failed partial was removed).
        if self
            .outputs
            .iter()
            .any(|output| output.path == path && output.state != OutputState::Discarded)
        {
            return Err(VideoError::validation(
                "output_video",
                "output path is already claimed by this attempt",
            ));
        }
        let reserve = || {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)
        };
        let reserve_error = |source: std::io::Error| {
            if source.kind() == std::io::ErrorKind::AlreadyExists {
                VideoError::OutputCollision
            } else {
                VideoError::Io {
                    operation: "reserve output",
                    path: path.to_path_buf(),
                    source,
                }
            }
        };
        if let Err(source) = reserve() {
            if source.kind() != std::io::ErrorKind::AlreadyExists
                || existing == ExistingOutputPolicy::Refuse
                || !std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_file())
            {
                return Err(reserve_error(source));
            }
            // Replace the attempt-owned file instead of reusing it: a child that
            // exits successfully without writing must leave an empty candidate,
            // which commit_output rejects, never the previous run's bytes.
            std::fs::remove_file(path).map_err(|source| VideoError::Io {
                operation: "remove replaced output",
                path: path.to_path_buf(),
                source,
            })?;
            reserve().map_err(reserve_error)?;
        }
        self.outputs.push(OwnedOutput {
            path: path.to_path_buf(),
            state: OutputState::Pending,
        });
        Ok(OutputHandle(self.outputs.len() - 1))
    }

    fn output_mut(&mut self, handle: OutputHandle) -> VideoResult<&mut OwnedOutput> {
        self.outputs
            .get_mut(handle.0)
            .ok_or_else(|| VideoError::Invariant("unknown output handle".into()))
    }

    /// The claimed path of an output.
    pub fn output_path(&self, handle: OutputHandle) -> VideoResult<&Path> {
        self.outputs
            .get(handle.0)
            .map(|output| output.path.as_path())
            .ok_or_else(|| VideoError::Invariant("unknown output handle".into()))
    }

    /// Validates a pending output (existing, regular, non-empty) and marks it
    /// committed, so cleanup leaves it in place. An invalid output is removed
    /// and reported as an integrity failure.
    pub fn commit_output(&mut self, handle: OutputHandle) -> VideoResult<CommittedOutput> {
        let output = self.output_mut(handle)?;
        if output.state != OutputState::Pending {
            return Err(VideoError::Invariant("output is not pending".into()));
        }
        let path = output.path.clone();
        let size = match std::fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() => metadata.len(),
            Ok(_) => {
                return Err(self.fail_output(
                    handle,
                    VideoError::Integrity("candidate output is not a regular file".into()),
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(self.fail_output(
                    handle,
                    VideoError::Integrity("candidate output is missing".into()),
                ));
            }
            Err(source) => {
                let primary = VideoError::Io {
                    operation: "stat output",
                    path: path.clone(),
                    source,
                };
                return Err(self.fail_output(handle, primary));
            }
        };
        if size == 0 {
            return Err(self.fail_output(
                handle,
                VideoError::Integrity("candidate output is empty".into()),
            ));
        }
        self.output_mut(handle)?.state = OutputState::Committed;
        Ok(CommittedOutput { path, bytes: size })
    }

    /// Removes a pending output now. Returns whether a file was removed.
    pub fn discard_output(&mut self, handle: OutputHandle) -> Result<bool, CleanupError> {
        let Ok(output) = self.output_mut(handle) else {
            return Ok(false);
        };
        if output.state != OutputState::Pending {
            return Ok(false);
        }
        let path = output.path.clone();
        match remove_path(&path) {
            Ok(removed) => {
                if let Ok(output) = self.output_mut(handle) {
                    output.state = OutputState::Discarded;
                }
                Ok(removed)
            }
            Err(error) => Err(CleanupError {
                failures: vec![CleanupFailure {
                    resource: ResourceKind::PartialOutput,
                    path: Some(path),
                    detail: error.to_string(),
                }],
                report: CleanupReport::default(),
            }),
        }
    }

    /// Removes the pending output and returns `primary` with any cleanup
    /// failure attached.
    pub fn fail_output(&mut self, handle: OutputHandle, primary: VideoError) -> VideoError {
        primary.with_cleanup(self.discard_output(handle).err())
    }

    /// Spawns a child owned by this attempt.
    pub fn spawn(&mut self, spec: &CommandSpec) -> VideoResult<ChildHandle> {
        let child = OwnedChild::spawn(spec, self.policy.clone())?;
        self.children.push(Some(child));
        Ok(ChildHandle(self.children.len() - 1))
    }

    fn take_child(&mut self, handle: ChildHandle) -> VideoResult<OwnedChild> {
        self.children
            .get_mut(handle.0)
            .and_then(Option::take)
            .ok_or_else(|| VideoError::Invariant("unknown or finished child handle".into()))
    }

    /// Waits for a child (see [`OwnedChild::wait`]); the child is released
    /// from the attempt whatever the outcome.
    pub fn wait(
        &mut self,
        handle: ChildHandle,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<ProcessOutput> {
        let mut child = self.take_child(handle)?;
        Ok(child.wait(deadline, cancel)?)
    }

    /// Terminates a child (`SIGTERM`, grace, `SIGKILL`, bounded reap).
    pub fn terminate(&mut self, handle: ChildHandle) -> VideoResult<TerminationReport> {
        let mut child = self.take_child(handle)?;
        Ok(child.terminate()?)
    }

    /// Spawns and waits for one command.
    pub fn run(
        &mut self,
        spec: &CommandSpec,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<ProcessOutput> {
        let handle = self.spawn(spec)?;
        self.wait(handle, deadline, cancel)
    }

    /// Runs a command that writes `output`, then commits the output. On any
    /// failure the partial output is removed.
    pub fn run_into_output(
        &mut self,
        spec: &CommandSpec,
        output: OutputHandle,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<(ProcessOutput, CommittedOutput)> {
        match self.run(spec, deadline, cancel) {
            Ok(process) => Ok((process, self.commit_output(output)?)),
            Err(error) => Err(self.fail_output(output, error)),
        }
    }

    /// Runs a writer/reader pair connected by a FIFO (the named-pipe frame
    /// removal). The reader runs under `deadline`; the writer must finish in
    /// the remaining time. If the reader fails or never opens the FIFO, the
    /// writer (possibly blocked in `open`) is terminated.
    pub fn run_fifo_pipeline(
        &mut self,
        writer: &CommandSpec,
        reader: &CommandSpec,
        output: OutputHandle,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> VideoResult<CommittedOutput> {
        let start = Instant::now();
        let writer_handle = match self.spawn(writer) {
            Ok(handle) => handle,
            Err(error) => return Err(self.fail_output(output, error)),
        };
        if let Err(error) = self.run(reader, deadline, cancel) {
            let error = match self.terminate(writer_handle) {
                Ok(_) => error,
                Err(termination) => error.with_cleanup(Some(CleanupError {
                    failures: vec![CleanupFailure {
                        resource: ResourceKind::Child,
                        path: None,
                        detail: termination.to_string(),
                    }],
                    report: CleanupReport::default(),
                })),
            };
            return Err(self.fail_output(output, error));
        }
        let remaining = deadline.saturating_sub(start.elapsed());
        if let Err(error) = self.wait(writer_handle, remaining, cancel) {
            return Err(self.fail_output(output, error));
        }
        self.commit_output(output)
    }

    fn cleanup_all(&mut self) -> Result<CleanupReport, CleanupError> {
        let mut report = CleanupReport::default();
        let mut failures = Vec::new();
        for slot in &mut self.children {
            if let Some(mut child) = slot.take() {
                match child.terminate() {
                    Ok(_) => report.children_terminated += 1,
                    Err(error) => failures.push(CleanupFailure {
                        resource: ResourceKind::Child,
                        path: None,
                        detail: error.to_string(),
                    }),
                }
            }
        }
        for (paths, kind) in [
            (std::mem::take(&mut self.fifos), ResourceKind::Fifo),
            (
                std::mem::take(&mut self.filter_scripts),
                ResourceKind::FilterScript,
            ),
        ] {
            for path in paths {
                match remove_path(&path) {
                    Ok(true) => match kind {
                        ResourceKind::Fifo => report.fifos_removed += 1,
                        _ => report.filter_scripts_removed += 1,
                    },
                    Ok(false) => {}
                    Err(error) => failures.push(CleanupFailure {
                        resource: kind,
                        path: Some(path),
                        detail: error.to_string(),
                    }),
                }
            }
        }
        for output in &mut self.outputs {
            match output.state {
                OutputState::Committed => report.committed_outputs.push(output.path.clone()),
                OutputState::Discarded => {}
                OutputState::Pending => match remove_path(&output.path) {
                    Ok(removed) => {
                        output.state = OutputState::Discarded;
                        if removed {
                            report.partial_outputs_removed.push(output.path.clone());
                        }
                    }
                    Err(error) => failures.push(CleanupFailure {
                        resource: ResourceKind::PartialOutput,
                        path: Some(output.path.clone()),
                        detail: error.to_string(),
                    }),
                },
            }
        }
        if let Some(temp_dir) = self.temp_dir.take() {
            match temp_dir.close() {
                Ok(()) => report.temp_dir_removed = true,
                Err(error) => failures.push(CleanupFailure {
                    resource: ResourceKind::TempDir,
                    path: Some(self.temp_path.clone()),
                    detail: error.to_string(),
                }),
            }
        }
        if failures.is_empty() {
            Ok(report)
        } else {
            Err(CleanupError { failures, report })
        }
    }

    /// Terminates remaining children, removes FIFOs, filter scripts, pending
    /// outputs and the private directory, and reports what it did.
    pub fn close(mut self) -> Result<CleanupReport, CleanupError> {
        self.closed = true;
        self.cleanup_all()
    }
}

impl Drop for VideoAttemptResources {
    fn drop(&mut self) {
        if !self.closed {
            self.closed = true;
            // Drop cannot report; `close()` is the reporting path.
            let _ = self.cleanup_all();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn attempt(dir: &Path) -> VideoAttemptResources {
        VideoAttemptResources::new(AttemptId::new("a1").unwrap(), dir, ProcessPolicy::default())
            .unwrap()
    }

    #[test]
    fn attempt_ids_are_validated() {
        assert!(AttemptId::new("job-1_2").is_ok());
        assert!(AttemptId::new("../x").is_err());
        assert!(AttemptId::new("").is_err());
    }

    #[test]
    fn staging_must_be_a_directory() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f");
        std::fs::write(&file, b"x").unwrap();
        assert!(
            VideoAttemptResources::new(
                AttemptId::new("a").unwrap(),
                &file,
                ProcessPolicy::default()
            )
            .is_err()
        );
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(dir.path(), &link).unwrap();
        assert!(
            VideoAttemptResources::new(
                AttemptId::new("a").unwrap(),
                &link,
                ProcessPolicy::default()
            )
            .is_err()
        );
    }

    #[test]
    fn close_removes_temp_resources_and_pending_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let mut resources = attempt(dir.path());
        let temp = resources.temp_path().to_path_buf();
        assert!(
            temp.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("lx-anonymizer-a1-")
        );
        let fifo = resources.create_fifo("stream", ".mkv").unwrap();
        let script = resources.write_filter_script("select='1'").unwrap();
        assert_eq!(std::fs::read_to_string(&script).unwrap(), "select='1'");
        let pending = dir.path().join("pending.mp4");
        let handle = resources
            .claim_output(&pending, ExistingOutputPolicy::Refuse)
            .unwrap();
        std::fs::write(&pending, b"partial").unwrap();
        let committed_path = dir.path().join("done.mp4");
        let committed = resources
            .claim_output(&committed_path, ExistingOutputPolicy::Refuse)
            .unwrap();
        std::fs::write(&committed_path, b"ok").unwrap();
        assert_eq!(resources.commit_output(committed).unwrap().bytes, 2);
        let _ = handle;
        let report = resources.close().unwrap();
        assert_eq!(report.fifos_removed, 1);
        assert_eq!(report.filter_scripts_removed, 1);
        assert_eq!(report.partial_outputs_removed, vec![pending.clone()]);
        assert_eq!(report.committed_outputs, vec![committed_path.clone()]);
        assert!(report.temp_dir_removed);
        assert!(!fifo.exists() && !script.exists() && !temp.exists() && !pending.exists());
        assert!(committed_path.exists());
    }

    #[test]
    fn drop_cleans_up_without_close() {
        let dir = tempfile::tempdir().unwrap();
        let pending = dir.path().join("p.mp4");
        let temp = {
            let mut resources = attempt(dir.path());
            resources
                .claim_output(&pending, ExistingOutputPolicy::Refuse)
                .unwrap();
            std::fs::write(&pending, b"x").unwrap();
            resources.temp_path().to_path_buf()
        };
        assert!(!temp.exists());
        assert!(!pending.exists());
    }

    #[test]
    fn claim_output_invariants() {
        let dir = tempfile::tempdir().unwrap();
        let mut resources = attempt(dir.path());
        let existing = dir.path().join("exists.mp4");
        std::fs::write(&existing, b"x").unwrap();
        assert!(
            resources
                .claim_output(&existing, ExistingOutputPolicy::Refuse)
                .is_err()
        );
        let handle = resources
            .claim_output(&existing, ExistingOutputPolicy::ReplaceAttemptOwned)
            .unwrap();
        assert!(
            resources
                .claim_output(&existing, ExistingOutputPolicy::ReplaceAttemptOwned)
                .is_err()
        );
        assert!(resources.discard_output(handle).unwrap());
        let again = resources
            .claim_output(&existing, ExistingOutputPolicy::Refuse)
            .unwrap();
        assert_ne!(again, handle, "a discarded claim may be re-claimed");
        assert!(
            resources
                .claim_output(&dir.path().join("nosuffix"), ExistingOutputPolicy::Refuse)
                .is_err()
        );
        assert!(
            resources
                .claim_output(
                    &dir.path().join("missing/x.mp4"),
                    ExistingOutputPolicy::Refuse
                )
                .is_err()
        );
        assert!(
            resources
                .claim_output(dir.path(), ExistingOutputPolicy::ReplaceAttemptOwned)
                .is_err()
        );
    }

    #[test]
    fn replaced_output_never_commits_stale_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let mut resources = attempt(dir.path());
        let candidate = dir.path().join("candidate.mp4");
        std::fs::write(&candidate, b"previous attempt").unwrap();
        let handle = resources
            .claim_output(&candidate, ExistingOutputPolicy::ReplaceAttemptOwned)
            .unwrap();
        assert_eq!(std::fs::metadata(&candidate).unwrap().len(), 0);
        // The command "succeeded" but wrote nothing: the stale bytes are gone,
        // so the commit is an integrity failure and the candidate is removed.
        assert!(matches!(
            resources.commit_output(handle),
            Err(VideoError::Integrity(_))
        ));
        assert!(!candidate.exists());
    }

    #[test]
    fn candidate_reservation_excludes_another_attempt() {
        let directory = tempfile::tempdir().unwrap();
        let candidate = directory.path().join("candidate.mp4");
        let mut producer = attempt(directory.path());
        let mut competitor = attempt(directory.path());
        let handle = producer
            .claim_output(&candidate, ExistingOutputPolicy::Refuse)
            .unwrap();
        assert!(matches!(
            competitor.claim_output(&candidate, ExistingOutputPolicy::Refuse),
            Err(VideoError::OutputCollision)
        ));
        competitor.close().unwrap();
        std::fs::write(&candidate, b"producer").unwrap();
        assert_eq!(producer.commit_output(handle).unwrap().bytes, 8);
        producer.close().unwrap();
        assert_eq!(std::fs::read(&candidate).unwrap(), b"producer");
    }

    #[test]
    fn commit_rejects_missing_and_empty_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let mut resources = attempt(dir.path());
        let missing_path = dir.path().join("m.mp4");
        let missing = resources
            .claim_output(&missing_path, ExistingOutputPolicy::Refuse)
            .unwrap();
        std::fs::remove_file(missing_path).unwrap();
        assert!(matches!(
            resources.commit_output(missing),
            Err(VideoError::Integrity(_))
        ));
        let empty_path = dir.path().join("e.mp4");
        let empty = resources
            .claim_output(&empty_path, ExistingOutputPolicy::Refuse)
            .unwrap();
        std::fs::write(&empty_path, b"").unwrap();
        assert!(matches!(
            resources.commit_output(empty),
            Err(VideoError::Integrity(_))
        ));
        assert!(!empty_path.exists());
        assert!(matches!(
            resources.commit_output(empty),
            Err(VideoError::Invariant(_))
        ));
    }
}

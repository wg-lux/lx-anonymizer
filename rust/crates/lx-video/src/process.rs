//! Bounded ownership of one FFmpeg or FFprobe child process.
//!
//! Every child starts in its own process group with standard input closed.
//! Every wait has a deadline. On deadline, cancellation or drop, the whole
//! group receives `SIGTERM`, then `SIGKILL` after a grace period, and the
//! leader is reaped within a bounded time; failing to reap is an error, never
//! a silent skip. Standard error is kept as a bounded tail for diagnostics and
//! is not rendered into error messages. Standard output is either discarded
//! or captured up to a hard limit.
//!
//! The leader's exit is observed with `waitid(WNOWAIT)` first, so the group is
//! signalled while the unreaped leader still pins its process-group id; only
//! then is the leader reaped. A recycled id can therefore never be signalled.

use std::collections::VecDeque;
use std::io::{self, Read};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
use rustix::io::Errno;
use rustix::process::{Pid, Signal, WaitId, WaitIdOptions, kill_process_group, waitid};

use crate::commands::Argv;

/// Timing and buffering policy for owned processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessPolicy {
    /// Time between `SIGTERM` and `SIGKILL`.
    pub grace_period: Duration,
    /// Upper bound for observing the leader's exit after `SIGKILL`, and for
    /// draining pipes after exit.
    pub reap_timeout: Duration,
    /// Upper bound between two cancellation/deadline checks.
    pub poll_interval: Duration,
    /// Bytes of standard error retained (the tail).
    pub stderr_tail_bytes: usize,
}

impl Default for ProcessPolicy {
    fn default() -> Self {
        Self {
            grace_period: Duration::from_secs(5),
            reap_timeout: Duration::from_secs(5),
            poll_interval: Duration::from_millis(20),
            stderr_tail_bytes: 64 * 1024,
        }
    }
}

/// What happens to the child's standard output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StdoutMode {
    /// Connected to `/dev/null`.
    Discard,
    /// Captured; exceeding the limit terminates the child with an error.
    Capture {
        /// Maximum bytes accepted.
        limit_bytes: usize,
    },
}

/// One command to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    /// Program and arguments.
    pub argv: Argv,
    /// Standard output handling.
    pub stdout: StdoutMode,
}

impl CommandSpec {
    /// A command whose standard output is discarded.
    pub fn discard_stdout(argv: Argv) -> Self {
        Self {
            argv,
            stdout: StdoutMode::Discard,
        }
    }

    /// A command whose standard output is captured up to `limit_bytes`.
    pub fn capture_stdout(argv: Argv, limit_bytes: usize) -> Self {
        Self {
            argv,
            stdout: StdoutMode::Capture { limit_bytes },
        }
    }
}

/// Cooperative cancellation, polled at least every `poll_interval`.
pub trait CancellationProbe {
    /// Returns `true` to terminate the running child.
    fn should_cancel(&mut self) -> bool;
}

/// A probe that never cancels.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeverCancel;

impl CancellationProbe for NeverCancel {
    fn should_cancel(&mut self) -> bool {
        false
    }
}

/// A probe backed by a shared flag (for example set by a signal handler).
#[derive(Debug, Clone, Copy)]
pub struct CancelFlag<'a>(pub &'a AtomicBool);

impl CancellationProbe for CancelFlag<'_> {
    fn should_cancel(&mut self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// A probe backed by a closure (the binding polls Python signals this way).
pub struct FnProbe<F: FnMut() -> bool>(pub F);

impl<F: FnMut() -> bool> CancellationProbe for FnProbe<F> {
    fn should_cancel(&mut self) -> bool {
        (self.0)()
    }
}

/// How a process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitOutcome {
    /// Normal exit with this status code.
    Code(i32),
    /// Terminated by this signal number.
    Signal(i32),
}

impl ExitOutcome {
    fn from_status(status: ExitStatus) -> Self {
        match (status.code(), status.signal()) {
            (Some(code), _) => Self::Code(code),
            (None, Some(signal)) => Self::Signal(signal),
            // Neither code nor signal cannot happen for an exited child on Unix.
            (None, None) => Self::Code(-1),
        }
    }
}

/// What a termination did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TerminationReport {
    /// `SIGTERM` was sent to the process group.
    pub sigterm_sent: bool,
    /// The group did not exit within the grace period and got `SIGKILL`.
    pub escalated_to_sigkill: bool,
    /// The leader was reaped.
    pub reaped: bool,
    /// The leader's exit, once reaped.
    pub exit: Option<ExitOutcome>,
}

/// Output of a successful (exit code 0) process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessOutput {
    /// Captured standard output (empty when discarded).
    pub stdout: Vec<u8>,
    /// Bounded tail of standard error.
    pub stderr_tail: Vec<u8>,
    /// Wall time from spawn to reap.
    pub elapsed: Duration,
}

/// Process ownership failures. `Display` never includes standard error.
#[derive(Debug, thiserror::Error)]
pub enum ProcessError {
    /// The program could not be started.
    #[error("could not start {program}: {source}")]
    Spawn {
        /// Program name.
        program: String,
        /// Operating-system error.
        #[source]
        source: io::Error,
    },
    /// The program exited with a non-zero status.
    #[error("{program} exited with status {code}")]
    Exited {
        /// Program name.
        program: String,
        /// Exit status.
        code: i32,
        /// Bounded standard error tail.
        stderr_tail: Vec<u8>,
    },
    /// The program was killed by a signal it did not receive from us.
    #[error("{program} was killed by signal {signal}")]
    Signaled {
        /// Program name.
        program: String,
        /// Signal number.
        signal: i32,
        /// Bounded standard error tail.
        stderr_tail: Vec<u8>,
    },
    /// The deadline passed; the group was terminated and the leader reaped,
    /// unless `termination_error` says otherwise.
    #[error("{program} exceeded its {deadline:?} deadline{}", termination_outcome(.termination_error, " and was terminated"))]
    DeadlineExceeded {
        /// Program name.
        program: String,
        /// The deadline.
        deadline: Duration,
        /// What the termination did (partial if it failed).
        termination: TerminationReport,
        /// Why termination failed, if it did.
        termination_error: Option<Box<ProcessError>>,
        /// Bounded standard error tail.
        stderr_tail: Vec<u8>,
    },
    /// Cancellation was requested; the group was terminated and the leader
    /// reaped, unless `termination_error` says otherwise.
    #[error("{program} was cancelled{}", termination_outcome(.termination_error, " and terminated"))]
    Cancelled {
        /// Program name.
        program: String,
        /// What the termination did (partial if it failed).
        termination: TerminationReport,
        /// Why termination failed, if it did.
        termination_error: Option<Box<ProcessError>>,
        /// Bounded standard error tail.
        stderr_tail: Vec<u8>,
    },
    /// Standard output exceeded its limit; the group was terminated, unless
    /// `termination_error` says otherwise.
    #[error("{program} wrote more than {limit_bytes} bytes to standard output{}", termination_outcome(.termination_error, " and was terminated"))]
    StdoutLimitExceeded {
        /// Program name.
        program: String,
        /// The limit.
        limit_bytes: usize,
        /// What the termination did (partial if it failed).
        termination: TerminationReport,
        /// Why termination failed, if it did.
        termination_error: Option<Box<ProcessError>>,
    },
    /// The leader did not exit even after `SIGKILL` within the reap timeout.
    #[error("{program} (pid {pid}) could not be reaped within {timeout:?}")]
    ReapTimedOut {
        /// Program name.
        program: String,
        /// Leader pid.
        pid: i32,
        /// The reap timeout.
        timeout: Duration,
    },
    /// Waiting, signalling or reading pipes failed.
    #[error("{operation} for {program} failed: {source}")]
    Os {
        /// Program name.
        program: String,
        /// The failed operation.
        operation: &'static str,
        /// Operating-system error.
        #[source]
        source: io::Error,
    },
}

/// Message suffix for an error whose termination may itself have failed.
/// Nested process errors never render standard error, so neither does this.
fn termination_outcome(failure: &Option<Box<ProcessError>>, terminated: &str) -> String {
    match failure {
        None => terminated.to_owned(),
        Some(error) => format!("; terminating it failed: {error}"),
    }
}

impl ProcessError {
    /// The bounded standard-error tail, when the process produced one.
    pub fn stderr_tail(&self) -> Option<&[u8]> {
        match self {
            Self::Exited { stderr_tail, .. }
            | Self::Signaled { stderr_tail, .. }
            | Self::DeadlineExceeded { stderr_tail, .. }
            | Self::Cancelled { stderr_tail, .. } => Some(stderr_tail),
            _ => None,
        }
    }
}

/// Keeps the last `capacity` bytes written.
#[derive(Debug)]
struct TailBuffer {
    bytes: VecDeque<u8>,
    capacity: usize,
}

impl TailBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            bytes: VecDeque::new(),
            capacity,
        }
    }

    fn push(&mut self, data: &[u8]) {
        let data = data
            .get(data.len().saturating_sub(self.capacity)..)
            .unwrap_or(&[]);
        let excess = (self.bytes.len() + data.len()).saturating_sub(self.capacity);
        self.bytes.drain(..excess);
        self.bytes.extend(data);
    }
}

enum PipeRead {
    Open,
    Closed,
}

fn read_available(pipe: &mut impl Read, mut sink: impl FnMut(&[u8])) -> io::Result<PipeRead> {
    let mut chunk = [0_u8; 16 * 1024];
    // A writer that never stops producing must yield to cancellation checks.
    for _ in 0..16 {
        match pipe.read(&mut chunk) {
            Ok(0) => return Ok(PipeRead::Closed),
            Ok(read) => sink(chunk.get(..read).unwrap_or(&[])),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(PipeRead::Open),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(PipeRead::Open)
}

fn set_nonblocking(fd: impl rustix::fd::AsFd) -> io::Result<()> {
    let flags = fcntl_getfl(&fd)?;
    fcntl_setfl(&fd, flags | OFlags::NONBLOCK)?;
    Ok(())
}

fn to_timespec(duration: Duration) -> Timespec {
    Timespec {
        tv_sec: i64::try_from(duration.as_secs()).unwrap_or(i64::MAX),
        tv_nsec: i64::from(duration.subsec_nanos()),
    }
}

/// One owned child process. Not `Clone`; dropping it terminates the group.
#[derive(Debug)]
pub struct OwnedChild {
    child: Child,
    pid: Pid,
    program: String,
    stdout: Option<ChildStdout>,
    stderr: Option<ChildStderr>,
    stdout_buffer: Vec<u8>,
    stdout_limit: Option<usize>,
    stdout_exceeded: bool,
    stderr_tail: TailBuffer,
    started: Instant,
    policy: ProcessPolicy,
    reaped: bool,
}

impl OwnedChild {
    /// Starts `spec` in a new process group with standard input closed.
    pub fn spawn(spec: &CommandSpec, policy: ProcessPolicy) -> Result<Self, ProcessError> {
        let program = spec.argv.program().to_owned();
        let mut command = Command::new(&program);
        command
            .args(spec.argv.arguments())
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .process_group(0);
        let stdout_limit = match spec.stdout {
            StdoutMode::Discard => {
                command.stdout(Stdio::null());
                None
            }
            StdoutMode::Capture { limit_bytes } => {
                command.stdout(Stdio::piped());
                Some(limit_bytes)
            }
        };
        let mut child = command.spawn().map_err(|source| ProcessError::Spawn {
            program: program.clone(),
            source,
        })?;
        let pid = Pid::from_child(&child);
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let owned = Self {
            child,
            pid,
            program,
            stdout,
            stderr,
            stdout_buffer: Vec::new(),
            stdout_limit,
            stdout_exceeded: false,
            stderr_tail: TailBuffer::new(policy.stderr_tail_bytes),
            started: Instant::now(),
            policy,
            reaped: false,
        };
        // From here on, an early return drops `owned`, which terminates the group.
        if let Some(pipe) = &owned.stdout {
            set_nonblocking(pipe).map_err(|source| owned.os_error("configuring stdout", source))?;
        }
        if let Some(pipe) = &owned.stderr {
            set_nonblocking(pipe).map_err(|source| owned.os_error("configuring stderr", source))?;
        }
        Ok(owned)
    }

    /// The leader pid (also the process-group id).
    pub fn pid(&self) -> i32 {
        self.pid.as_raw_nonzero().get()
    }

    /// The program name.
    pub fn program(&self) -> &str {
        &self.program
    }

    fn os_error(&self, operation: &'static str, source: io::Error) -> ProcessError {
        ProcessError::Os {
            program: self.program.clone(),
            operation,
            source,
        }
    }

    /// Reads whatever the pipes hold without blocking.
    fn drain(&mut self) -> Result<(), ProcessError> {
        if let Some(pipe) = self.stdout.as_mut() {
            let limit = self.stdout_limit.unwrap_or(0);
            let buffer = &mut self.stdout_buffer;
            let exceeded = &mut self.stdout_exceeded;
            let state = read_available(pipe, |data| {
                let room = limit.saturating_sub(buffer.len());
                if data.len() > room {
                    *exceeded = true;
                }
                buffer.extend_from_slice(data.get(..room.min(data.len())).unwrap_or(&[]));
            })
            .map_err(|source| ProcessError::Os {
                program: self.program.clone(),
                operation: "reading stdout",
                source,
            })?;
            if matches!(state, PipeRead::Closed) {
                self.stdout = None;
            }
        }
        if let Some(pipe) = self.stderr.as_mut() {
            let tail = &mut self.stderr_tail;
            let state = read_available(pipe, |data| tail.push(data)).map_err(|source| {
                ProcessError::Os {
                    program: self.program.clone(),
                    operation: "reading stderr",
                    source,
                }
            })?;
            if matches!(state, PipeRead::Closed) {
                self.stderr = None;
            }
        }
        Ok(())
    }

    /// Sleeps until a pipe is readable or `timeout` elapses.
    fn pause(&self, timeout: Duration) {
        let timespec = to_timespec(timeout);
        let mut fds: Vec<PollFd<'_>> = Vec::with_capacity(2);
        if let Some(pipe) = &self.stdout {
            fds.push(PollFd::new(pipe, PollFlags::IN));
        }
        if let Some(pipe) = &self.stderr {
            fds.push(PollFd::new(pipe, PollFlags::IN));
        }
        if fds.is_empty() {
            std::thread::sleep(timeout);
        } else {
            // EINTR or readiness both simply end the pause.
            let _ = poll(&mut fds, Some(&timespec));
        }
    }

    /// Has the leader exited? Does not reap (`WNOWAIT`).
    fn leader_exited(&self) -> Result<bool, ProcessError> {
        if self.reaped {
            return Ok(true);
        }
        loop {
            match waitid(
                WaitId::Pid(self.pid),
                WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT,
            ) {
                Ok(status) => return Ok(status.is_some()),
                Err(Errno::INTR) => {}
                Err(errno) => return Err(self.os_error("waitid", errno.into())),
            }
        }
    }

    fn signal_group(&self, signal: Signal) -> Result<(), ProcessError> {
        match kill_process_group(self.pid, signal) {
            Ok(()) | Err(Errno::SRCH) => Ok(()),
            Err(errno) => Err(self.os_error("signalling the process group", errno.into())),
        }
    }

    /// Polls for the leader's exit up to `limit`, draining pipes meanwhile.
    fn await_exit(&mut self, limit: Duration) -> Result<bool, ProcessError> {
        let start = Instant::now();
        loop {
            self.drain()?;
            if self.leader_exited()? {
                return Ok(true);
            }
            let elapsed = start.elapsed();
            if elapsed >= limit {
                return Ok(false);
            }
            self.pause(self.policy.poll_interval.min(limit - elapsed));
        }
    }

    /// After the leader exited: drains until every owned pipe is closed or
    /// `limit` elapses. A zombie leader still answers `kill(-pgid, 0)`, so an
    /// open pipe is the observable sign that a group member is still running;
    /// a member that closed its inherited pipes is not waited for.
    fn await_pipes_closed(&mut self, limit: Duration) -> Result<bool, ProcessError> {
        let start = Instant::now();
        loop {
            self.drain()?;
            if self.stdout.is_none() && self.stderr.is_none() {
                return Ok(true);
            }
            let elapsed = start.elapsed();
            if elapsed >= limit {
                return Ok(false);
            }
            self.pause(self.policy.poll_interval.min(limit - elapsed));
        }
    }

    /// After the leader exited: kill stragglers in its group while the
    /// zombie leader still pins the group id, drain pipes (bounded), reap.
    fn reap_exited(&mut self) -> Result<ExitOutcome, ProcessError> {
        self.signal_group(Signal::KILL)?;
        let start = Instant::now();
        while self.stdout.is_some() || self.stderr.is_some() {
            self.drain()?;
            let elapsed = start.elapsed();
            if elapsed >= self.policy.reap_timeout {
                // A process outside the group kept our pipe open; stop reading.
                self.stdout = None;
                self.stderr = None;
                break;
            }
            self.pause(
                self.policy
                    .poll_interval
                    .min(self.policy.reap_timeout - elapsed),
            );
        }
        let status = loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    // The leader exited per waitid; the reap is immediate.
                    if start.elapsed() >= self.policy.reap_timeout {
                        return Err(ProcessError::ReapTimedOut {
                            program: self.program.clone(),
                            pid: self.pid(),
                            timeout: self.policy.reap_timeout,
                        });
                    }
                    std::thread::sleep(self.policy.poll_interval);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(self.os_error("reaping", error)),
            }
        };
        self.reaped = true;
        Ok(ExitOutcome::from_status(status))
    }

    /// `SIGTERM` the group, `SIGKILL` after the grace period, reap the leader.
    ///
    /// A leader that cannot be reaped is [`ProcessError::ReapTimedOut`].
    pub fn terminate(&mut self) -> Result<TerminationReport, ProcessError> {
        let mut report = TerminationReport::default();
        self.terminate_into(&mut report)?;
        Ok(report)
    }

    /// Terminates for one of `wait`'s error paths. A failed termination is
    /// returned next to the partial report, so it cannot replace the primary
    /// error (deadline, cancellation, stdout limit) and its stderr tail.
    fn terminate_for_error(&mut self) -> (TerminationReport, Option<Box<ProcessError>>) {
        let mut report = TerminationReport::default();
        let failure = self.terminate_into(&mut report).err().map(Box::new);
        (report, failure)
    }

    /// [`Self::terminate`], recording progress in `report` even on failure.
    fn terminate_into(&mut self, report: &mut TerminationReport) -> Result<(), ProcessError> {
        if self.reaped {
            report.reaped = true;
            return Ok(());
        }
        if self.leader_exited()? {
            // Group members can outlive the leader; they are still owed SIGTERM
            // and the grace period before reap_exited's SIGKILL.
            self.signal_group(Signal::TERM)?;
            report.sigterm_sent = true;
            report.escalated_to_sigkill = !self.await_pipes_closed(self.policy.grace_period)?;
        } else {
            self.signal_group(Signal::TERM)?;
            report.sigterm_sent = true;
            if !self.await_exit(self.policy.grace_period)? {
                self.signal_group(Signal::KILL)?;
                report.escalated_to_sigkill = true;
                if !self.await_exit(self.policy.reap_timeout)? {
                    return Err(ProcessError::ReapTimedOut {
                        program: self.program.clone(),
                        pid: self.pid(),
                        timeout: self.policy.reap_timeout,
                    });
                }
            }
        }
        report.exit = Some(self.reap_exited()?);
        report.reaped = true;
        Ok(())
    }

    fn take_stderr(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.stderr_tail.bytes).into()
    }

    /// Waits up to `deadline` for a zero exit status.
    ///
    /// Non-zero exits, signals, deadline expiry, cancellation and oversized
    /// standard output are errors; in every error case the group has been
    /// terminated and the leader reaped before this returns.
    pub fn wait(
        &mut self,
        deadline: Duration,
        cancel: &mut dyn CancellationProbe,
    ) -> Result<ProcessOutput, ProcessError> {
        let start = Instant::now();
        loop {
            self.drain()?;
            if self.stdout_exceeded {
                let (termination, termination_error) = self.terminate_for_error();
                return Err(ProcessError::StdoutLimitExceeded {
                    program: self.program.clone(),
                    limit_bytes: self.stdout_limit.unwrap_or(0),
                    termination,
                    termination_error,
                });
            }
            if self.leader_exited()? {
                let outcome = self.reap_exited()?;
                if self.stdout_exceeded {
                    return Err(ProcessError::StdoutLimitExceeded {
                        program: self.program.clone(),
                        limit_bytes: self.stdout_limit.unwrap_or(0),
                        termination: TerminationReport {
                            reaped: true,
                            exit: Some(outcome),
                            ..TerminationReport::default()
                        },
                        termination_error: None,
                    });
                }
                return self.finish(outcome);
            }
            if cancel.should_cancel() {
                let (termination, termination_error) = self.terminate_for_error();
                return Err(ProcessError::Cancelled {
                    program: self.program.clone(),
                    termination,
                    termination_error,
                    stderr_tail: self.take_stderr(),
                });
            }
            let elapsed = start.elapsed();
            if elapsed >= deadline {
                let (termination, termination_error) = self.terminate_for_error();
                return Err(ProcessError::DeadlineExceeded {
                    program: self.program.clone(),
                    deadline,
                    termination,
                    termination_error,
                    stderr_tail: self.take_stderr(),
                });
            }
            self.pause(self.policy.poll_interval.min(deadline - elapsed));
        }
    }

    fn finish(&mut self, outcome: ExitOutcome) -> Result<ProcessOutput, ProcessError> {
        let stderr_tail = self.take_stderr();
        match outcome {
            ExitOutcome::Code(0) => Ok(ProcessOutput {
                stdout: std::mem::take(&mut self.stdout_buffer),
                stderr_tail,
                elapsed: self.started.elapsed(),
            }),
            ExitOutcome::Code(code) => Err(ProcessError::Exited {
                program: self.program.clone(),
                code,
                stderr_tail,
            }),
            ExitOutcome::Signal(signal) => Err(ProcessError::Signaled {
                program: self.program.clone(),
                signal,
                stderr_tail,
            }),
        }
    }

    /// Whether the leader has been reaped.
    pub fn is_reaped(&self) -> bool {
        self.reaped
    }
}

impl Drop for OwnedChild {
    fn drop(&mut self) {
        if !self.reaped {
            // Drop cannot report; `VideoAttemptResources::close` is the
            // reporting path. A failure here leaves a zombie, never a runner.
            let _ = self.terminate();
        }
    }
}

/// Spawns and waits for one command outside any attempt.
pub fn run_command(
    spec: &CommandSpec,
    policy: &ProcessPolicy,
    deadline: Duration,
    cancel: &mut dyn CancellationProbe,
) -> Result<ProcessOutput, ProcessError> {
    let mut child = OwnedChild::spawn(spec, policy.clone())?;
    child.wait(deadline, cancel)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn tail_buffer_keeps_last_bytes() {
        let mut tail = TailBuffer::new(4);
        tail.push(b"ab");
        tail.push(b"cdef");
        assert_eq!(tail.bytes.make_contiguous(), b"cdef");
        tail.push(b"0123456789");
        assert_eq!(tail.bytes.make_contiguous(), b"6789");
    }

    #[test]
    fn continuously_readable_pipe_yields() {
        let mut bytes = 0;
        let result = read_available(&mut std::io::repeat(0), |data| bytes += data.len());
        assert!(matches!(result, Ok(PipeRead::Open)));
        assert_eq!(bytes, 16 * 16 * 1024);
    }

    #[test]
    fn exit_outcome_maps_codes_and_signals() {
        assert_eq!(
            ExitOutcome::from_status(ExitStatus::from_raw(0)),
            ExitOutcome::Code(0)
        );
        assert_eq!(
            ExitOutcome::from_status(ExitStatus::from_raw(3 << 8)),
            ExitOutcome::Code(3)
        );
        assert_eq!(
            ExitOutcome::from_status(ExitStatus::from_raw(9)),
            ExitOutcome::Signal(9)
        );
    }

    #[test]
    fn failed_termination_keeps_primary_error_and_stderr() {
        let error = ProcessError::DeadlineExceeded {
            program: "ffmpeg".into(),
            deadline: Duration::from_secs(3),
            termination: TerminationReport {
                sigterm_sent: true,
                escalated_to_sigkill: true,
                ..TerminationReport::default()
            },
            termination_error: Some(Box::new(ProcessError::ReapTimedOut {
                program: "ffmpeg".into(),
                pid: 42,
                timeout: Duration::from_secs(5),
            })),
            stderr_tail: b"/patients/secret-name.mp4: stuck".to_vec(),
        };
        let message = error.to_string();
        assert!(message.contains("deadline"), "{message}");
        assert!(message.contains("could not be reaped"), "{message}");
        assert!(!message.contains("was terminated"), "{message}");
        assert!(!message.contains("secret"), "{message}");
        assert_eq!(
            error.stderr_tail(),
            Some(&b"/patients/secret-name.mp4: stuck"[..])
        );
        let cancelled = ProcessError::Cancelled {
            program: "ffmpeg".into(),
            termination: TerminationReport::default(),
            termination_error: None,
            stderr_tail: Vec::new(),
        };
        assert_eq!(cancelled.to_string(), "ffmpeg was cancelled and terminated");
    }

    #[test]
    fn display_never_contains_stderr() {
        let error = ProcessError::Exited {
            program: "ffmpeg".into(),
            code: 1,
            stderr_tail: b"/patients/secret-name.mp4: error".to_vec(),
        };
        assert!(!error.to_string().contains("secret"));
        assert_eq!(
            error.stderr_tail(),
            Some(&b"/patients/secret-name.mp4: error"[..])
        );
    }
}

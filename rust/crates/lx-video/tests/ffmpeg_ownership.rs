//! Integration tests that spawn real FFmpeg/FFprobe on tiny lavfi clips and
//! inject process faults. FFmpeg and FFprobe must be on PATH.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use lx_video::attempt::{AttemptId, ExistingOutputPolicy, VideoAttemptResources};
use lx_video::commands::{
    Argv, VideoFilterArg, direct_frame_removal_argv, named_pipe_copy_argv, named_pipe_filter_argv,
};
use lx_video::encoder::{EncoderKind, QualityMode, build_encoder_args};
use lx_video::error::{ErrorKind, VideoError};
use lx_video::ffprobe::{StandaloneRunner, probe_frame_rate, probe_time_base, probe_video_format};
use lx_video::fifo::create_fifo;
use lx_video::filters::build_frame_drop_filters;
use lx_video::probe::timestamp_preserving_output_args;
use lx_video::process::{
    CancelFlag, CommandSpec, FnProbe, NeverCancel, OwnedChild, ProcessError, ProcessPolicy,
    run_command,
};
use num_rational::Ratio;
use rustix::process::{Pid, Signal, kill_process, test_kill_process};

fn fast_policy() -> ProcessPolicy {
    ProcessPolicy {
        grace_period: Duration::from_millis(300),
        reap_timeout: Duration::from_secs(5),
        poll_interval: Duration::from_millis(10),
        stderr_tail_bytes: 4096,
    }
}

fn argv(parts: &[&str]) -> Argv {
    Argv::from_parts(parts.iter().map(|part| (*part).to_owned()).collect()).unwrap()
}

fn sh(script: &str) -> CommandSpec {
    CommandSpec::discard_stdout(argv(&["sh", "-c", script]))
}

fn make_clip(dir: &Path, frames: u32) -> PathBuf {
    let path = dir.join("source.mp4");
    let output = run_command(
        &CommandSpec::discard_stdout(argv(&[
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=10",
            "-frames:v",
            &frames.to_string(),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "600",
            path.to_str().unwrap(),
        ])),
        &fast_policy(),
        Duration::from_secs(60),
        &mut NeverCancel,
    );
    output.expect("ffmpeg must be on PATH to generate the test clip");
    path
}

fn count_frames(path: &Path) -> u64 {
    let output = run_command(
        &CommandSpec::capture_stdout(
            argv(&[
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path.to_str().unwrap(),
            ]),
            4096,
        ),
        &fast_policy(),
        Duration::from_secs(30),
        &mut NeverCancel,
    )
    .unwrap();
    String::from_utf8(output.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

fn pid_alive(pid: i32) -> bool {
    // A zombie still answers signal 0; check /proc state instead.
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => !stat
            .rsplit_once(')')
            .is_some_and(|(_, rest)| rest.trim_start().starts_with('Z')),
        Err(_) => false,
    }
}

fn wait_until_gone(pid: i32) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if !pid_alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

fn read_pid(path: &Path) -> i32 {
    let start = Instant::now();
    loop {
        if let Some(pid) = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| text.trim().parse().ok())
        {
            return pid;
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "pid file never written"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn probes_real_clip_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let clip = make_clip(dir.path(), 20);
    let mut runner = StandaloneRunner {
        policy: fast_policy(),
    };
    let format = probe_video_format(
        &mut runner,
        &clip,
        Duration::from_secs(10),
        &mut NeverCancel,
    )
    .unwrap();
    assert_eq!((format.width, format.height), (64, 48));
    assert_eq!(format.video_codec, "h264");
    assert!(!format.has_audio);
    assert!(format.can_stream_copy);
    let rate = probe_frame_rate(
        &mut runner,
        &clip,
        Duration::from_secs(10),
        &mut NeverCancel,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rate.exact, Some(Ratio::new(10, 1)));
    let time_base = probe_time_base(
        &mut runner,
        &clip,
        Duration::from_secs(10),
        &mut NeverCancel,
    )
    .unwrap();
    assert_eq!(time_base, Ratio::new(1, 600));
}

#[test]
fn probe_of_missing_file_is_a_process_error() {
    let dir = tempfile::tempdir().unwrap();
    let mut runner = StandaloneRunner {
        policy: fast_policy(),
    };
    let error = probe_video_format(
        &mut runner,
        &dir.path().join("missing.mp4"),
        Duration::from_secs(10),
        &mut NeverCancel,
    )
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Process);
}

#[test]
fn frame_removal_through_attempt_commits_candidate() {
    let dir = tempfile::tempdir().unwrap();
    let clip = make_clip(dir.path(), 20);
    let output_path = dir.path().join("removed.mp4");
    let mut resources =
        VideoAttemptResources::new(AttemptId::new("remove").unwrap(), dir.path(), fast_policy())
            .unwrap();
    let output = resources
        .claim_output(&output_path, ExistingOutputPolicy::Refuse)
        .unwrap();
    let filters = build_frame_drop_filters(&[4, 5, 12], 10.0).unwrap();
    // A long filter goes through an attempt-owned script.
    let script = resources
        .write_filter_script(&filters.video_filter)
        .unwrap();
    let (timestamps, _) = timestamp_preserving_output_args(Some(Ratio::new(1, 600)));
    let command = direct_frame_removal_argv(
        &clip,
        &VideoFilterArg::Script(script.clone()),
        &build_encoder_args(EncoderKind::Cpu, QualityMode::Balanced, false),
        &timestamps,
        &output_path,
    )
    .unwrap();
    let (_, committed) = resources
        .run_into_output(
            &CommandSpec::discard_stdout(command),
            output,
            Duration::from_secs(60),
            &mut NeverCancel,
        )
        .unwrap();
    assert!(committed.bytes > 0);
    let temp = resources.temp_path().to_path_buf();
    let report = resources.close().unwrap();
    assert_eq!(report.filter_scripts_removed, 1);
    assert_eq!(report.committed_outputs, vec![output_path.clone()]);
    assert!(!script.exists() && !temp.exists());
    assert_eq!(count_frames(&output_path), 17);
}

#[test]
fn named_pipe_pipeline_streams_through_fifo() {
    let dir = tempfile::tempdir().unwrap();
    let clip = make_clip(dir.path(), 20);
    let output_path = dir.path().join("piped.mp4");
    let mut resources =
        VideoAttemptResources::new(AttemptId::new("pipe").unwrap(), dir.path(), fast_policy())
            .unwrap();
    let output = resources
        .claim_output(&output_path, ExistingOutputPolicy::Refuse)
        .unwrap();
    let fifo = resources.create_fifo("stream", ".mkv").unwrap();
    let filter = VideoFilterArg::Inline(
        build_frame_drop_filters(&[0, 1], 10.0)
            .unwrap()
            .video_filter,
    );
    let writer =
        CommandSpec::discard_stdout(named_pipe_filter_argv(&clip, &fifo, &filter).unwrap());
    let reader = CommandSpec::discard_stdout(named_pipe_copy_argv(&fifo, &output_path).unwrap());
    resources
        .run_fifo_pipeline(
            &writer,
            &reader,
            output,
            Duration::from_secs(60),
            &mut NeverCancel,
        )
        .unwrap();
    let report = resources.close().unwrap();
    assert_eq!(report.fifos_removed, 1);
    assert!(!fifo.exists());
    assert_eq!(count_frames(&output_path), 18);
}

#[test]
fn fifo_reader_that_never_opens_terminates_writer_and_removes_output() {
    let dir = tempfile::tempdir().unwrap();
    let clip = make_clip(dir.path(), 5);
    let output_path = dir.path().join("never.mp4");
    let mut resources = VideoAttemptResources::new(
        AttemptId::new("noreader").unwrap(),
        dir.path(),
        fast_policy(),
    )
    .unwrap();
    let output = resources
        .claim_output(&output_path, ExistingOutputPolicy::Refuse)
        .unwrap();
    let fifo = resources.create_fifo("stream", ".mkv").unwrap();
    let writer = CommandSpec::discard_stdout(
        named_pipe_filter_argv(&clip, &fifo, &VideoFilterArg::Inline("select='1'".into())).unwrap(),
    );
    // The reader writes a partial output and hangs without opening the FIFO.
    let reader = sh(&format!(
        "printf partial > '{}'; exec sleep 30",
        output_path.display()
    ));
    let start = Instant::now();
    let error = resources
        .run_fifo_pipeline(
            &writer,
            &reader,
            output,
            Duration::from_millis(500),
            &mut NeverCancel,
        )
        .unwrap_err();
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "bounded by the deadline"
    );
    assert!(matches!(
        error,
        VideoError::Process(ProcessError::DeadlineExceeded { .. })
    ));
    assert!(!output_path.exists(), "partial output removed");
    let report = resources.close().unwrap();
    assert_eq!(report.children_terminated, 0, "writer already terminated");
    assert!(!fifo.exists());
}

#[test]
fn hung_process_group_is_terminated_at_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let grandchild_pid = dir.path().join("grandchild.pid");
    // The shell ignores SIGTERM; its grandchild sleeps. Escalation must kill both.
    let script = format!(
        "trap '' TERM; sleep 30 & echo $! > '{}'; wait; sleep 30",
        grandchild_pid.display()
    );
    let start = Instant::now();
    let error = run_command(
        &sh(&script),
        &fast_policy(),
        Duration::from_millis(300),
        &mut NeverCancel,
    )
    .unwrap_err();
    let elapsed = start.elapsed();
    match error {
        ProcessError::DeadlineExceeded { termination, .. } => {
            assert!(termination.sigterm_sent);
            assert!(termination.reaped);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(elapsed < Duration::from_secs(4), "{elapsed:?}");
    assert!(
        wait_until_gone(read_pid(&grandchild_pid)),
        "grandchild in group killed"
    );
}

#[test]
fn sigterm_is_enough_for_cooperative_child() {
    let error = run_command(
        &sh("exec sleep 30"),
        &fast_policy(),
        Duration::from_millis(100),
        &mut NeverCancel,
    )
    .unwrap_err();
    match error {
        ProcessError::DeadlineExceeded { termination, .. } => {
            assert!(termination.sigterm_sent);
            assert!(!termination.escalated_to_sigkill);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn straggler_of_exited_leader_gets_sigterm_and_grace() {
    let dir = tempfile::tempdir().unwrap();
    let straggler_pid = dir.path().join("straggler.pid");
    let marker = dir.path().join("graceful");
    // The leader exits at once; its background subshell keeps the group (and
    // the stderr pipe) alive and exits cleanly on SIGTERM only.
    let script = format!(
        "(trap 'echo ok > \"{}\"; exit 0' TERM; while :; do sleep 0.05; done) & \
         echo $! > '{}'; exit 0",
        marker.display(),
        straggler_pid.display()
    );
    let mut child = OwnedChild::spawn(&sh(&script), fast_policy()).unwrap();
    let straggler = read_pid(&straggler_pid);
    assert!(wait_until_gone(child.pid()), "leader exits (zombie)");
    let report = child.terminate().unwrap();
    assert!(report.sigterm_sent);
    assert!(!report.escalated_to_sigkill);
    assert!(report.reaped);
    assert!(marker.exists(), "straggler handled SIGTERM before any SIGKILL");
    assert!(wait_until_gone(straggler));
}

#[test]
fn externally_killed_ffmpeg_is_reported_as_signal() {
    let dir = tempfile::tempdir().unwrap();
    let fifo = create_fifo(dir.path(), "in.mkv").unwrap();
    // FFmpeg blocks opening the FIFO for reading; kill it from outside.
    let spec = CommandSpec::discard_stdout(argv(&[
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        fifo.to_str().unwrap(),
        "-f",
        "null",
        "-",
    ]));
    let mut child = OwnedChild::spawn(&spec, fast_policy()).unwrap();
    let pid = child.pid();
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        let target = Pid::from_raw(pid).unwrap();
        kill_process(target, Signal::KILL).unwrap();
    });
    let error = child
        .wait(Duration::from_secs(10), &mut NeverCancel)
        .unwrap_err();
    killer.join().unwrap();
    assert!(
        matches!(error, ProcessError::Signaled { signal: 9, .. }),
        "{error:?}"
    );
    assert!(child.is_reaped());
    assert!(
        test_kill_process(Pid::from_raw(pid).unwrap()).is_err(),
        "reaped, no zombie"
    );
}

#[test]
fn nonzero_exit_keeps_bounded_stderr_and_removes_partial_output() {
    let dir = tempfile::tempdir().unwrap();
    let output_path = dir.path().join("partial.mp4");
    let mut resources =
        VideoAttemptResources::new(AttemptId::new("fail").unwrap(), dir.path(), fast_policy())
            .unwrap();
    let output = resources
        .claim_output(&output_path, ExistingOutputPolicy::Refuse)
        .unwrap();
    let script = format!(
        "printf partial > '{}'; head -c 100000 /dev/zero | tr '\\0' x >&2; exit 3",
        output_path.display()
    );
    let error = resources
        .run_into_output(
            &sh(&script),
            output,
            Duration::from_secs(10),
            &mut NeverCancel,
        )
        .unwrap_err();
    match &error {
        VideoError::Process(ProcessError::Exited {
            code: 3,
            stderr_tail,
            ..
        }) => {
            assert_eq!(stderr_tail.len(), 4096);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(!output_path.exists());
    resources.close().unwrap();
}

#[test]
fn empty_output_after_success_is_an_integrity_error() {
    let dir = tempfile::tempdir().unwrap();
    let output_path = dir.path().join("empty.mp4");
    let mut resources =
        VideoAttemptResources::new(AttemptId::new("empty").unwrap(), dir.path(), fast_policy())
            .unwrap();
    let output = resources
        .claim_output(&output_path, ExistingOutputPolicy::Refuse)
        .unwrap();
    let error = resources
        .run_into_output(
            &sh(&format!(": > '{}'", output_path.display())),
            output,
            Duration::from_secs(10),
            &mut NeverCancel,
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Integrity);
    assert!(!output_path.exists());
}

#[test]
fn cancellation_terminates_and_reaps() {
    let flag = AtomicBool::new(false);
    let start = Instant::now();
    let result = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(150));
            flag.store(true, Ordering::Release);
        });
        run_command(
            &sh("exec sleep 30"),
            &fast_policy(),
            Duration::from_secs(30),
            &mut CancelFlag(&flag),
        )
    });
    assert!(
        matches!(result, Err(ProcessError::Cancelled { termination, .. }) if termination.reaped)
    );
    assert!(start.elapsed() < Duration::from_secs(3));

    let mut polls = 0;
    let result = run_command(
        &sh("exec sleep 30"),
        &fast_policy(),
        Duration::from_secs(30),
        &mut FnProbe(|| {
            polls += 1;
            polls > 3
        }),
    );
    assert!(matches!(result, Err(ProcessError::Cancelled { .. })));
}

#[test]
fn stdout_limit_is_enforced() {
    let spec = CommandSpec::capture_stdout(argv(&["sh", "-c", "head -c 1000000 /dev/zero"]), 1000);
    let error = run_command(
        &spec,
        &fast_policy(),
        Duration::from_secs(10),
        &mut NeverCancel,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            ProcessError::StdoutLimitExceeded {
                limit_bytes: 1000,
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn large_stderr_does_not_deadlock() {
    let output = run_command(
        &sh("head -c 2000000 /dev/zero >&2"),
        &fast_policy(),
        Duration::from_secs(10),
        &mut NeverCancel,
    )
    .unwrap();
    assert_eq!(output.stderr_tail.len(), 4096);
}

#[test]
fn spawn_failure_is_typed() {
    let error = run_command(
        &CommandSpec::discard_stdout(argv(&["/nonexistent/ffmpeg"])),
        &fast_policy(),
        Duration::from_secs(1),
        &mut NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(error, ProcessError::Spawn { .. }));
}

#[test]
fn dropping_attempt_terminates_running_children() {
    let dir = tempfile::tempdir().unwrap();
    let pid_file = dir.path().join("child.pid");
    let pid = {
        let mut resources =
            VideoAttemptResources::new(AttemptId::new("drop").unwrap(), dir.path(), fast_policy())
                .unwrap();
        resources
            .spawn(&sh(&format!(
                "echo $$ > '{}'; exec sleep 30",
                pid_file.display()
            )))
            .unwrap();
        read_pid(&pid_file)
    };
    assert!(!pid_alive(pid));
}

#[test]
fn close_reports_terminated_children() {
    let dir = tempfile::tempdir().unwrap();
    let mut resources =
        VideoAttemptResources::new(AttemptId::new("close").unwrap(), dir.path(), fast_policy())
            .unwrap();
    resources.spawn(&sh("exec sleep 30")).unwrap();
    let report = resources.close().unwrap();
    assert_eq!(report.children_terminated, 1);
    assert!(report.temp_dir_removed);
}

#[test]
fn concurrent_attempts_use_distinct_temp_paths() {
    let dir = tempfile::tempdir().unwrap();
    let mut first =
        VideoAttemptResources::new(AttemptId::new("same").unwrap(), dir.path(), fast_policy())
            .unwrap();
    let mut second =
        VideoAttemptResources::new(AttemptId::new("same").unwrap(), dir.path(), fast_policy())
            .unwrap();
    assert_ne!(first.temp_path(), second.temp_path());
    let a = first.create_fifo("stream", ".mkv").unwrap();
    let b = second.create_fifo("stream", ".mkv").unwrap();
    assert_ne!(a, b);
    first.close().unwrap();
    assert!(b.exists(), "closing one attempt never touches another");
    second.close().unwrap();
}

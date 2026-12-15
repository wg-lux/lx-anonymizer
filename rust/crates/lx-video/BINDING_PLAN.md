# lx-video binding plan (stage B)

The Python video facades delegate plan construction and owned process
execution to `rust/lx-anonymizer-native/src/bind_video.rs`. The generated
extension stub is the signature reference. The video planning and fault
injection suites exercise that boundary.

## Error mapping

| `lx_video::ErrorKind` | Python exception (Phase 1 `errors.rs`) |
| --- | --- |
| `Validation` | `NativeValidationError(ValueError)` |
| `Integrity` | `NativeIntegrityError(ValueError)` |
| `Timeline` | `NativeTimelineError(ValueError)` |
| `Process` (incl. `Io`) | `NativeProcessError(RuntimeError)` |
| `Invariant` | `NativeInvariantError(RuntimeError)` |

`WithCleanup` maps by its primary error; the cleanup failure is appended to
the message. FFmpeg standard error is never part of the message; the facade
logs a bounded tail at `DEBUG`.

## Exposed native API (`_lx_anonymizer_native`)

Pure planning (GIL released only where work is non-trivial):

* `video_metadata_probe_frames(total_frames: int, maximum_probes: int) -> list[int]`
* `video_check_analysis_budget(total_frames, completed_frames, elapsed_seconds, maximum_seconds, project_completion: bool) -> tuple[str, float | None] | None`
  (reason string and projected seconds; the facade raises `FrameAnalysisBudgetExceeded`)
* `video_validate_analysis_budget(maximum_seconds: float) -> None`
* `video_build_frame_drop_filters(frames: list[int], frame_rate: float) -> tuple[str, str]`
* `video_frame_ranges(frames: list[int]) -> list[tuple[int, int]]`
* `video_validated_frame_rate(frame_rate: float) -> float`
* `video_parse_format(stdout: bytes) -> VideoFormatProbe` (pyclass; the facade
  converts to the `VideoFormatInfo` contract dict, never constructs the model in Rust)
* `video_parse_frame_rate_text(text: str) -> float | None`
* `video_can_use_stream_copy(video_codec: str, pixel_format: str, audio_codecs: list[str]) -> bool`
* `video_encoder_args(kind: str, mode: str, fallback: bool) -> list[str]`, `video_nvenc_probe_argv() -> list[str]`
* `video_resolve_mask_region(default: tuple[int,...], overrides: dict[str, object], probed: tuple[int, int]) -> MaskRegionPlan | str`
  plus `video_mask_filter(region, mode) -> str | None` (`None` = unchanged),
  `video_expected_output_dimensions`, `video_processor_mask_filter`.
* Argv builders, one per Python `*_cmd`: `video_*_argv(...) -> list[str]`.

Process ownership:

```text
#[pyclass(unsendable)] VideoAttemptResources
    __new__(attempt_id: str, staging_dir: str, grace_seconds: float, reap_seconds: float)
    temp_path -> str
    write_filter_script(content: str) -> str
    create_fifo(stem: str, suffix: str) -> str
    claim_output(path: str, replace_attempt_owned: bool) -> int
    discard_output(handle: int) -> bool
    commit_output(handle: int) -> int            # bytes; NativeIntegrityError if empty/missing
    run(argv: list[str], timeout_seconds: float, capture_stdout_limit: int | None) -> RunOutput
    run_into_output(argv, output: int, timeout_seconds) -> int
    run_fifo_pipeline(writer: list[str], reader: list[str], output: int, timeout_seconds) -> int
    close() -> CleanupReport                     # idempotent; Drop does the same
```

`unsendable` pins the object to the creating thread (one owner per attempt,
consistent with the `FrameCleaner` non-concurrency rule). There is no module
registry; Python creates one object per `clean_video`/masking/removal call and
closes it in `finally`.

`video_run_command(argv, timeout_seconds, capture_stdout_limit)` runs one
command with the same guarantees outside an attempt (FFprobe, NVENC probe).

### GIL and signals

Every wait runs inside `py.allow_threads`. The cancellation probe is an
`FnProbe` that re-acquires the GIL every poll interval and calls
`py.check_signals()`. A pending `KeyboardInterrupt` cancels the wait: the
group is terminated and reaped, the attempt removes partial outputs, and the
original `KeyboardInterrupt` is re-raised (not wrapped).

### Host hook path

When `VideoExecutionHooks` is installed, Rust only **builds** argv; the
facade passes the list to `execution_hooks.run_encoder(argv)` exactly as
before. The host keeps its own process policy and encoder provenance. The
facade still claims/commits the output through the attempt so a failed host
run leaves no partial candidate. The decoder observation context is unchanged.

## Python bodies replaced

| Python | Replacement |
| --- | --- |
| `analysis_budget.metadata_probe_frames`, `validate_analysis_budget`, `check_analysis_budget` arithmetic | budget bindings; logging and the exception stay in the facade |
| `ffmpeg_filters.*` | filter bindings |
| `video_utils.detect_video_format/frame_rate/time_base`, `parse_frame_rate`, `can_use_stream_copy`, `timestamp_preserving_output_args`, `_coerce_*` | probe bindings + `video_run_command` |
| `video_utils.named_pipe` | deleted (FIFOs come from the attempt) |
| `video_encoder._detect_nvenc_support`, `build_encoder_cmd`, `_get_preferred_encoder` | encoder bindings; `VideoEncoder` and `_detect_nvenc_support` stay (endoreg-db monkeypatches it) |
| `video_processor.*` FFmpeg execution | attempt + argv builders |
| `masking._canonicalize_mask_config`, `_coerce_int`, `_resolve_mask_region`, `_align_region_for_crop`, `_build_video_filter`, `_copy_video_stream`, `_verify_output_dimensions`, backfill decisions | mask plan bindings; `MaskApplication`/`MaskMode` stay |
| `frame_cleaner/video.py` all but `_iter_video`, `_validate_roi` normalisation | attempt + argv builders |
| `detector_video_masking._finalize_video_only` | attempt `run_into_output` |

## Behaviour changes (each pinned by a test)

* Failures raise instead of returning `False`; partial candidates are removed.
* The named CPU fallback for frame removal keeps the frame-drop filter.
* A crop that collapses after alignment raises instead of copying unmasked.
* Output dimension mismatch raises `NativeIntegrityError`.
* Non-numeric mask coordinates and unknown quality modes raise.
* FFprobe text fields must be JSON strings; deep JSON is rejected (unknown format).
* Frame-rate strings beyond 64-bit/2^53 exact range parse as "no rate".
* The named-pipe copy command drops `-fflags nobuffer` (it produced an MP4
  without streams from a Matroska FIFO on FFmpeg 7).
* Filter scripts and FIFOs live in the attempt's private directory inside
  the output's parent instead of the system temp directory.

## Grep gate

```sh
! grep -rnE 'subprocess\.(run|Popen|call|check_output|check_call)' lx_anonymizer/ \
    | grep -E 'ffmpeg|ffprobe|video'
```

plus a pytest (`test_no_subprocess_for_media_tools`) that parses every module
under `lx_anonymizer/` and fails if a module importing `subprocess` contains
an `ffmpeg`/`ffprobe` string literal.

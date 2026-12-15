//! Pure-Rust video domain for lx-anonymizer. No PyO3 here; bindings live in
//! `rust/lx-anonymizer-native/src/bind_video.rs`.
//!
//! * Planning (phase 4): [`budget`], [`filters`], [`probe`], [`encoder`],
//!   [`mask_plan`], [`commands`].
//! * Ownership (phase 5): [`process`], [`fifo`], [`attempt`], [`ffprobe`].
//!
//! The crate follows the video import concurrency contract: one
//! [`attempt::VideoAttemptResources`] per attempt, bounded waits, process
//! groups, deterministic cleanup, typed failures, and no persistence, locks,
//! retries or publication.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![warn(missing_docs)]

pub mod attempt;
pub mod budget;
pub mod commands;
pub mod encoder;
pub mod error;
pub mod ffprobe;
pub mod fifo;
pub mod filters;
pub mod mask_plan;
pub mod probe;
pub mod process;
pub mod pycompat;
pub mod rational;

pub use error::{ErrorKind, VideoError, VideoResult};
pub use num_rational::Ratio;

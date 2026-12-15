//! Named pipes inside an attempt-owned directory.

use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};

use nix::{sys::stat::Mode, unistd::mkfifo};

use crate::error::{VideoError, VideoResult};

/// Validates a FIFO or script name component: `[A-Za-z0-9_-]{1,64}`.
pub fn validated_stem(stem: &str) -> VideoResult<&str> {
    let valid = !stem.is_empty()
        && stem.len() <= 64
        && stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if valid {
        Ok(stem)
    } else {
        Err(VideoError::validation(
            "stem",
            format!("{stem:?} must match [A-Za-z0-9_-]{{1,64}}"),
        ))
    }
}

/// Creates a mode-0600 FIFO at `dir/name` and verifies what was created.
pub fn create_fifo(dir: &Path, name: &str) -> VideoResult<PathBuf> {
    let path = dir.join(name);
    mkfifo(&path, Mode::S_IRUSR | Mode::S_IWUSR).map_err(|errno| VideoError::Io {
        operation: "mkfifo",
        path: path.clone(),
        source: errno.into(),
    })?;
    let metadata = std::fs::symlink_metadata(&path).map_err(|source| VideoError::Io {
        operation: "stat fifo",
        path: path.clone(),
        source,
    })?;
    if !metadata.file_type().is_fifo() {
        return Err(VideoError::Invariant(format!(
            "{} is not a FIFO after mkfifo",
            path.display()
        )));
    }
    Ok(path)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn creates_private_fifo_and_refuses_existing() {
        let dir = tempfile::tempdir().unwrap();
        let path = create_fifo(dir.path(), "stream.mkv").unwrap();
        let metadata = std::fs::symlink_metadata(&path).unwrap();
        assert!(metadata.file_type().is_fifo());
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(metadata.permissions().mode() & 0o077, 0);
        assert!(create_fifo(dir.path(), "stream.mkv").is_err());
    }

    #[test]
    fn stems_are_restricted() {
        assert!(validated_stem("stream-1_a").is_ok());
        for bad in ["", "../x", "a b", "a/b", &"x".repeat(65)] {
            assert!(validated_stem(bad).is_err(), "{bad:?}");
        }
    }
}

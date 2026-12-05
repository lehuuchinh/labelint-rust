//! Error type for operations that cannot continue.
//!
//! Problems *inside* a dataset (a malformed label line, a missing image) are
//! not errors: they are reported as [`crate::Issue`]s so that one bad file does
//! not stop the whole run. [`Error`] is reserved for problems that make the
//! dataset unreadable as a whole, such as an unreadable `data.yaml`.

use std::path::{Path, PathBuf};

/// A fatal error while loading or writing a dataset.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An I/O operation failed.
    #[error("{path}: {source}")]
    Io {
        /// The file or directory involved.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A JSON document could not be parsed.
    #[error("{path}: invalid JSON: {source}")]
    Json {
        /// The JSON file.
        path: PathBuf,
        /// The underlying error.
        source: serde_json::Error,
    },
    /// A YAML document could not be parsed.
    #[error("{path}: invalid YAML: {message}")]
    Yaml {
        /// The YAML file.
        path: PathBuf,
        /// What went wrong.
        message: String,
    },
    /// The input does not describe a dataset labelint understands.
    #[error("{0}")]
    Invalid(String),
}

impl Error {
    pub(crate) fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        Error::Io {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }
}

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;

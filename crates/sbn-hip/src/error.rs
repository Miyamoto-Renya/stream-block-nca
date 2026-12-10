use std::fmt;

use sbn_core::ConfigError;

/// Unified error type for `sbn-hip`.
#[derive(Debug)]
pub enum SbnHipError {
    LibraryLoad(String),
    SymbolNotFound(String),
    Hip {
        api: &'static str,
        code: i32,
        message: String,
    },
    UnsupportedArch {
        arch: String,
        available: Vec<String>,
    },
    ManifestNotFound(Vec<String>),
    ManifestParse(String),
    KernelNotFound(String),
    KernelAbiMismatch {
        kernel: String,
        detail: String,
    },
    Config(ConfigError),
    InvalidHandle(usize),
    InvalidArgument(String),
    Io(std::io::Error),
}

impl fmt::Display for SbnHipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SbnHipError::LibraryLoad(msg) => write!(f, "HIP library load error: {msg}"),
            SbnHipError::SymbolNotFound(sym) => write!(f, "HIP symbol not found: {sym}"),
            SbnHipError::Hip { api, code, message } => {
                write!(f, "HIP call `{api}` failed (code {code}): {message}")
            }
            SbnHipError::UnsupportedArch { arch, available } => write!(
                f,
                "GPU architecture `{arch}` not found in kernel manifest (available: {:?})",
                available
            ),
            SbnHipError::ManifestNotFound(searched) => write!(
                f,
                "could not locate triton_kernels/compiled/manifest.json; searched: {:?}",
                searched
            ),
            SbnHipError::ManifestParse(msg) => write!(f, "manifest.json parse error: {msg}"),
            SbnHipError::KernelNotFound(name) => write!(f, "kernel `{name}` missing from manifest"),
            SbnHipError::KernelAbiMismatch { kernel, detail } => {
                write!(f, "kernel `{kernel}` ABI mismatch: {detail}")
            }
            SbnHipError::Config(err) => write!(f, "invalid optimizer config: {err}"),
            SbnHipError::InvalidHandle(slot) => {
                write!(f, "invalid parameter handle slot {slot}")
            }
            SbnHipError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            SbnHipError::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for SbnHipError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SbnHipError::Config(err) => Some(err),
            SbnHipError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ConfigError> for SbnHipError {
    fn from(err: ConfigError) -> Self {
        SbnHipError::Config(err)
    }
}

impl From<std::io::Error> for SbnHipError {
    fn from(err: std::io::Error) -> Self {
        SbnHipError::Io(err)
    }
}

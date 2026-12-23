//! Error type for matrix construction and solver input validation.

use std::fmt;

/// Errors returned by matrix constructors and [`crate::lsmr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LsmrError {
    /// A vector argument has the wrong length.
    DimensionMismatch {
        /// Name of the offending argument (e.g. `"b"`, `"x0"`).
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        found: usize,
    },
    /// Matrix storage arrays are inconsistent (bad `indptr`, out-of-range
    /// index, length mismatch, ...).
    InvalidMatrix(String),
}

impl fmt::Display for LsmrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LsmrError::DimensionMismatch {
                what,
                expected,
                found,
            } => write!(
                f,
                "dimension mismatch: `{what}` has length {found}, expected {expected}"
            ),
            LsmrError::InvalidMatrix(msg) => write!(f, "invalid matrix: {msg}"),
        }
    }
}

impl std::error::Error for LsmrError {}

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T, LsmrError> {
    Err(LsmrError::InvalidMatrix(msg.into()))
}

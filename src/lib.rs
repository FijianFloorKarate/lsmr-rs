//! # lsmr-rs
//!
//! A faithful Rust port of [`scipy.sparse.linalg.lsmr`][scipy], the LSMR
//! iterative solver for sparse least-squares problems by David Chin-lung
//! Fong and Michael Saunders (2010).
//!
//! LSMR solves `A x = b`, the least-squares problem `min ||b - A x||_2`, or
//! the damped problem `min || [b; 0] - [A; damp*I] x ||_2` for any
//! rectangular `A`. It is analytically equivalent to MINRES applied to the
//! normal equations, so `||A^T r||` decreases monotonically.
//!
//! The iteration, the Givens rotation ([`sym_ortho`]), the `x0` warm start,
//! all eight stopping codes and the returned norm/condition estimates follow
//! SciPy operation-for-operation.
//!
//! ```
//! use lsmr_rs::{lsmr, CsrMatrix, LsmrOptions};
//!
//! // Overdetermined, inconsistent 3 x 2 system (SciPy docstring example).
//! let a = CsrMatrix::new(3, 2, vec![0, 1, 3, 4], vec![0, 0, 1, 1], vec![1.0; 4]).unwrap();
//! let b = [1.0, 0.01, -1.0];
//! let res = lsmr(&a, &b, LsmrOptions::default()).unwrap();
//! assert_eq!(res.istop, 2);
//! assert!((res.x[0] - 1.003_333_333).abs() < 1e-8);
//! assert!((res.normr - 0.005_773_502_691_896_255).abs() < 1e-12);
//! ```
//!
//! ## Features
//!
//! * `parallel` (default): rayon-parallel products for large built-in
//!   matrices (bitwise identical to the serial kernels).
//! * `python`: PyO3 bindings (`lsmr_rs.lsmr`, SciPy-compatible signature).
//! * `extension-module`: `python` + `pyo3/extension-module`, used by maturin.
//!
//! [scipy]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsmr.html

#![deny(missing_docs)]

mod alloc;
mod coo;
mod csc;
mod csr;
mod dense;
mod error;
mod fmt;
mod operator;
mod solver;

#[cfg(feature = "python")]
mod python;

pub use coo::CooMatrix;
pub use csc::CscMatrix;
pub use csr::CsrMatrix;
pub use dense::DenseMatrix;
pub use error::LsmrError;
pub use operator::{FnOperator, LinearOperator, Parallelism, DEFAULT_PARALLEL_THRESHOLD};
pub use solver::{lsmr, sym_ortho, LsmrOptions, LsmrResult, MESSAGES};

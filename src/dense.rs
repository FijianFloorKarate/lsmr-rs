//! Row-major dense matrix.

use std::borrow::Cow;

use crate::error::{invalid, LsmrError};
#[cfg(feature = "parallel")]
use crate::operator::want_parallel;
use crate::operator::{LinearOperator, Parallelism, DEFAULT_PARALLEL_THRESHOLD};

/// A real dense matrix stored in row-major order, either owned (`Vec<f64>`)
/// or borrowed (`&[f64]`).
///
/// ```
/// use lsmr_rs::{DenseMatrix, LinearOperator};
/// let a = DenseMatrix::from_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
/// let mut y = [0.0; 2];
/// a.matvec(&[1.0, 1.0], &mut y);
/// assert_eq!(y, [3.0, 7.0]);
/// ```
#[derive(Debug, Clone)]
pub struct DenseMatrix<'a> {
    nrows: usize,
    ncols: usize,
    data: Cow<'a, [f64]>,
    parallelism: Parallelism,
    parallel_threshold: usize,
}

impl DenseMatrix<'static> {
    /// Create an owned dense matrix from row-major `data`
    /// (`data.len() == nrows * ncols`).
    pub fn new(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self, LsmrError> {
        check_len(nrows, ncols, data.len())?;
        Ok(Self::build(nrows, ncols, Cow::Owned(data)))
    }

    /// Create an owned dense matrix from a slice of rows.
    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self, LsmrError> {
        let nrows = rows.len();
        let ncols = rows.first().map_or(0, |r| r.as_ref().len());
        let mut data = Vec::with_capacity(nrows * ncols);
        for (i, r) in rows.iter().enumerate() {
            let r = r.as_ref();
            if r.len() != ncols {
                return invalid(format!("row {i} has length {}, expected {ncols}", r.len()));
            }
            data.extend_from_slice(r);
        }
        Ok(Self::build(nrows, ncols, Cow::Owned(data)))
    }
}

impl<'a> DenseMatrix<'a> {
    /// Borrow row-major `data` as an `nrows x ncols` matrix.
    pub fn from_slice(nrows: usize, ncols: usize, data: &'a [f64]) -> Result<Self, LsmrError> {
        check_len(nrows, ncols, data.len())?;
        Ok(Self::build(nrows, ncols, Cow::Borrowed(data)))
    }

    fn build(nrows: usize, ncols: usize, data: Cow<'a, [f64]>) -> Self {
        Self {
            nrows,
            ncols,
            data,
            parallelism: Parallelism::default(),
            parallel_threshold: DEFAULT_PARALLEL_THRESHOLD,
        }
    }

    /// Set the parallel execution policy (builder style).
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Set the entry-count threshold used by [`Parallelism::Auto`].
    pub fn with_parallel_threshold(mut self, entries: usize) -> Self {
        self.parallel_threshold = entries;
        self
    }

    /// Row-major values.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.ncols..(i + 1) * self.ncols]
    }

    #[cfg(feature = "parallel")]
    fn use_parallel(&self) -> bool {
        want_parallel(
            self.parallelism,
            self.nrows * self.ncols,
            self.parallel_threshold,
        )
    }

    /// `y[c] = sum_i A[i, c] * x[i]` for columns `c0..c0 + y.len()`.
    fn rmatvec_cols(&self, x: &[f64], y: &mut [f64], c0: usize) {
        y.fill(0.0);
        let w = y.len();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.data[i * self.ncols + c0..i * self.ncols + c0 + w];
            for (yc, &a) in y.iter_mut().zip(row) {
                *yc += a * xi;
            }
        }
    }
}

fn check_len(nrows: usize, ncols: usize, len: usize) -> Result<(), LsmrError> {
    match nrows.checked_mul(ncols) {
        Some(n) if n == len => Ok(()),
        _ => invalid(format!(
            "dense data has length {len}, expected {nrows} * {ncols}"
        )),
    }
}

/// Deterministic 4-accumulator dot product.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let ca = a.chunks_exact(4);
    let cb = b.chunks_exact(4);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (p, q) in ca.zip(cb) {
        acc[0] += p[0] * q[0];
        acc[1] += p[1] * q[1];
        acc[2] += p[2] * q[2];
        acc[3] += p[3] * q[3];
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (p, q) in ra.iter().zip(rb) {
        s += p * q;
    }
    s
}

impl LinearOperator for DenseMatrix<'_> {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "matvec: x has wrong length");
        assert_eq!(y.len(), self.nrows, "matvec: y has wrong length");
        if self.ncols == 0 {
            y.fill(0.0);
            return;
        }
        #[cfg(feature = "parallel")]
        if self.use_parallel() {
            use rayon::prelude::*;
            let chunk = crate::operator::chunk_len(self.nrows);
            y.par_chunks_mut(chunk).enumerate().for_each(|(c, ys)| {
                for (r, yi) in ys.iter_mut().enumerate() {
                    *yi = dot(self.row(c * chunk + r), x);
                }
            });
            return;
        }
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = dot(self.row(i), x);
        }
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.nrows, "rmatvec: x has wrong length");
        assert_eq!(y.len(), self.ncols, "rmatvec: y has wrong length");
        #[cfg(feature = "parallel")]
        if self.use_parallel() {
            use rayon::prelude::*;
            let chunk = crate::operator::chunk_len(self.ncols);
            y.par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(c, ys)| self.rmatvec_cols(x, ys, c * chunk));
            return;
        }
        self.rmatvec_cols(x, y, 0);
    }
}

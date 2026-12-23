//! Compressed sparse row matrix.

#[cfg(feature = "parallel")]
use std::sync::OnceLock;

use crate::alloc::vec_filled;
use crate::coo::CooMatrix;
use crate::error::{invalid, LsmrError};
#[cfg(feature = "parallel")]
use crate::operator::want_parallel;
use crate::operator::{LinearOperator, Parallelism, DEFAULT_PARALLEL_THRESHOLD};

/// A real sparse matrix in compressed sparse row (CSR) format.
///
/// The storage layout is identical to `scipy.sparse.csr_matrix`: row `i`
/// owns entries `indptr[i]..indptr[i + 1]` of `indices` (column indices) and
/// `data` (values). Unsorted column indices and duplicate entries are
/// allowed, exactly as in SciPy (duplicates are summed implicitly by the
/// products).
///
/// Products are evaluated in the same order as SciPy's `csr_matvec` /
/// `csc_matvec` kernels. With the `parallel` feature, large matrices split
/// the output across rayon threads; `A^T x` uses a lazily built, cached CSR
/// copy of `A^T`. Parallel results are bitwise identical to serial results.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f64>,
    parallelism: Parallelism,
    parallel_threshold: usize,
    #[cfg(feature = "parallel")]
    transpose: OnceLock<Box<CsrMatrix>>,
}

impl CsrMatrix {
    /// Validated constructor.
    ///
    /// Checks that `indptr.len() == nrows + 1`, `indptr[0] == 0`, `indptr` is
    /// non-decreasing, `indptr[nrows] == indices.len() == data.len()` and all
    /// column indices are `< ncols`.
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self, LsmrError> {
        validate_compressed(nrows, ncols, &indptr, &indices, data.len(), "row", "column")?;
        // SAFETY: validated just above.
        Ok(unsafe { Self::from_raw_parts(nrows, ncols, indptr, indices, data) })
    }

    /// Construct from raw CSR arrays **without** the O(nnz) validation done by
    /// [`CsrMatrix::new`].
    ///
    /// # Safety
    ///
    /// The caller must guarantee every invariant checked by
    /// [`CsrMatrix::new`]: `indptr.len() == nrows + 1`, `indptr[0] == 0`,
    /// `indptr` non-decreasing, `indptr[nrows] == indices.len() == data.len()`
    /// and every column index `< ncols`. The product kernels index `x` / `y`
    /// without bounds checks relying on these invariants.
    pub unsafe fn from_raw_parts(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(indptr.len(), nrows + 1);
        debug_assert_eq!(indices.len(), data.len());
        Self {
            nrows,
            ncols,
            indptr,
            indices,
            data,
            parallelism: Parallelism::default(),
            parallel_threshold: DEFAULT_PARALLEL_THRESHOLD,
            #[cfg(feature = "parallel")]
            transpose: OnceLock::new(),
        }
    }

    /// Build from triplets. Entry order within each row is preserved
    /// (stable counting sort); duplicates are kept (and summed by products).
    pub fn from_coo(coo: &CooMatrix) -> Self {
        let (nrows, ncols) = (coo.nrows(), coo.ncols());
        let (rows, cols, vals) = (coo.row_indices(), coo.col_indices(), coo.values());
        let nnz = vals.len();
        let mut indptr = vec![0usize; nrows + 1];
        for &r in rows {
            indptr[r + 1] += 1;
        }
        for i in 0..nrows {
            indptr[i + 1] += indptr[i];
        }
        let mut next = indptr[..nrows].to_vec();
        let mut indices = vec_filled(0usize, nnz);
        let mut data = vec_filled(0.0f64, nnz);
        for k in 0..nnz {
            let r = rows[k];
            let dst = next[r];
            indices[dst] = cols[k];
            data[dst] = vals[k];
            next[r] += 1;
        }
        // SAFETY: counting sort over validated COO indices yields a valid
        // indptr (prefix sums of row counts) and columns < ncols.
        unsafe { Self::from_raw_parts(nrows, ncols, indptr, indices, data) }
    }

    /// Build a CSR matrix from a row-major dense array, dropping exact zeros.
    pub fn from_dense(nrows: usize, ncols: usize, values: &[f64]) -> Result<Self, LsmrError> {
        if values.len() != nrows * ncols {
            return invalid(format!(
                "dense data has length {}, expected {nrows} * {ncols}",
                values.len()
            ));
        }
        let mut indptr = Vec::with_capacity(nrows + 1);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0);
        for i in 0..nrows {
            for (j, &v) in values[i * ncols..(i + 1) * ncols].iter().enumerate() {
                if v != 0.0 {
                    indices.push(j);
                    data.push(v);
                }
            }
            indptr.push(indices.len());
        }
        // SAFETY: indptr is built from running counts; j < ncols by loop range.
        Ok(unsafe { Self::from_raw_parts(nrows, ncols, indptr, indices, data) })
    }

    /// Set the parallel execution policy (builder style).
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Set the parallel execution policy.
    pub fn set_parallelism(&mut self, parallelism: Parallelism) {
        self.parallelism = parallelism;
    }

    /// Current parallel execution policy.
    pub fn parallelism(&self) -> Parallelism {
        self.parallelism
    }

    /// Set the stored-entry threshold used by [`Parallelism::Auto`].
    pub fn with_parallel_threshold(mut self, nnz: usize) -> Self {
        self.parallel_threshold = nnz;
        self
    }

    /// Number of stored entries (including explicit zeros / duplicates).
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Row pointer array (length `nrows + 1`).
    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    /// Column indices of the stored entries.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Values of the stored entries.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Return `A^T` in CSR format (equivalently, `A` in CSC format). Entries
    /// of each output row appear in increasing input-row order.
    pub fn transpose(&self) -> CsrMatrix {
        let nnz = self.nnz();
        let mut indptr = vec![0usize; self.ncols + 1];
        for &j in &self.indices {
            indptr[j + 1] += 1;
        }
        for j in 0..self.ncols {
            indptr[j + 1] += indptr[j];
        }
        let mut indices = vec_filled(0usize, nnz);
        let mut data = vec_filled(0.0f64, nnz);

        #[cfg(feature = "parallel")]
        let done = self.use_parallel()
            && self.scatter_transpose_parallel(&indptr, &mut indices, &mut data);
        #[cfg(not(feature = "parallel"))]
        let done = false;

        if !done {
            self.scatter_transpose(&indptr, 0, self.ncols, &mut indices, &mut data);
        }
        // SAFETY: indptr is the prefix sum of column counts of a valid
        // matrix and every stored row index i < self.nrows.
        unsafe { Self::from_raw_parts(self.ncols, self.nrows, indptr, indices, data) }
            .with_parallelism(self.parallelism)
            .with_parallel_threshold(self.parallel_threshold)
    }

    /// Scatter the entries whose column lies in `c0..c1` into the transpose
    /// output slices (which start at output position `t_indptr[c0]`), visiting
    /// rows in increasing order so the result is stable.
    fn scatter_transpose(
        &self,
        t_indptr: &[usize],
        c0: usize,
        c1: usize,
        out_idx: &mut [usize],
        out_val: &mut [f64],
    ) {
        let base = t_indptr[c0];
        let mut next: Vec<usize> = t_indptr[c0..c1].iter().map(|&p| p - base).collect();
        let full = c0 == 0 && c1 == self.ncols;
        for i in 0..self.nrows {
            let (lo, hi) = (self.indptr[i], self.indptr[i + 1]);
            for (&j, &v) in self.indices[lo..hi].iter().zip(&self.data[lo..hi]) {
                if full || (c0..c1).contains(&j) {
                    let slot = &mut next[j - c0];
                    out_idx[*slot] = i;
                    out_val[*slot] = v;
                    *slot += 1;
                }
            }
        }
    }

    /// Parallel transpose scatter: the output is split into disjoint column
    /// ranges of roughly equal nnz, one per task; each task scans all rows
    /// in order (so the result is identical to the serial scatter).
    #[cfg(feature = "parallel")]
    fn scatter_transpose_parallel(
        &self,
        t_indptr: &[usize],
        out_idx: &mut [usize],
        out_val: &mut [f64],
    ) -> bool {
        use rayon::prelude::*;
        let tasks = rayon::current_num_threads();
        let nnz = self.nnz();
        if tasks < 2 || self.ncols < 2 * tasks {
            return false;
        }
        // Column boundaries balancing nnz across tasks.
        let mut bounds = vec![0usize];
        for t in 1..tasks {
            let target = nnz / tasks * t;
            let c = t_indptr.partition_point(|&p| p < target).min(self.ncols);
            if c > *bounds.last().unwrap() {
                bounds.push(c);
            }
        }
        if *bounds.last().unwrap() < self.ncols {
            bounds.push(self.ncols);
        }
        // Split the output buffers at the chosen column boundaries.
        let mut pieces = Vec::with_capacity(bounds.len() - 1);
        let (mut rest_i, mut rest_v) = (out_idx, out_val);
        for w in bounds.windows(2) {
            let len = t_indptr[w[1]] - t_indptr[w[0]];
            let (hi, ri) = rest_i.split_at_mut(len);
            let (hv, rv) = rest_v.split_at_mut(len);
            pieces.push((w[0], w[1], hi, hv));
            rest_i = ri;
            rest_v = rv;
        }
        pieces.into_par_iter().for_each(|(c0, c1, pi, pv)| {
            self.scatter_transpose(t_indptr, c0, c1, pi, pv);
        });
        true
    }

    #[inline]
    fn row_dot(&self, i: usize, x: &[f64]) -> f64 {
        let (lo, hi) = (self.indptr[i], self.indptr[i + 1]);
        let mut sum = 0.0;
        for (&j, &v) in self.indices[lo..hi].iter().zip(&self.data[lo..hi]) {
            // SAFETY: j < ncols (type invariant) and x.len() == ncols is
            // asserted by every public caller before the loop.
            sum += v * unsafe { *x.get_unchecked(j) };
        }
        sum
    }

    /// Serial `y <- A x` (SciPy `csr_matvec` order).
    pub fn matvec_serial(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "matvec: x has wrong length");
        assert_eq!(y.len(), self.nrows, "matvec: y has wrong length");
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = self.row_dot(i, x);
        }
    }

    /// Serial `y <- A^T x` (scatter; SciPy `csc_matvec` order on `A^T`).
    pub fn rmatvec_serial(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.nrows, "rmatvec: x has wrong length");
        assert_eq!(y.len(), self.ncols, "rmatvec: y has wrong length");
        y.fill(0.0);
        for (i, &xi) in x.iter().enumerate() {
            let (lo, hi) = (self.indptr[i], self.indptr[i + 1]);
            for (&j, &v) in self.indices[lo..hi].iter().zip(&self.data[lo..hi]) {
                // SAFETY: j < ncols (type invariant), y.len() == ncols asserted.
                unsafe { *y.get_unchecked_mut(j) += v * xi };
            }
        }
    }

    #[cfg(feature = "parallel")]
    fn matvec_parallel(&self, x: &[f64], y: &mut [f64]) {
        use rayon::prelude::*;
        assert_eq!(x.len(), self.ncols, "matvec: x has wrong length");
        assert_eq!(y.len(), self.nrows, "matvec: y has wrong length");
        let chunk = crate::operator::chunk_len(self.nrows);
        y.par_chunks_mut(chunk).enumerate().for_each(|(c, ys)| {
            let start = c * chunk;
            for (r, yi) in ys.iter_mut().enumerate() {
                *yi = self.row_dot(start + r, x);
            }
        });
    }

    #[cfg(feature = "parallel")]
    fn cached_transpose(&self) -> &CsrMatrix {
        self.transpose.get_or_init(|| Box::new(self.transpose()))
    }

    #[cfg(feature = "parallel")]
    fn use_parallel(&self) -> bool {
        want_parallel(self.parallelism, self.nnz(), self.parallel_threshold)
    }
}

impl LinearOperator for CsrMatrix {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        #[cfg(feature = "parallel")]
        if self.use_parallel() {
            return self.matvec_parallel(x, y);
        }
        self.matvec_serial(x, y)
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        #[cfg(feature = "parallel")]
        if self.use_parallel() {
            assert_eq!(x.len(), self.nrows, "rmatvec: x has wrong length");
            return self.cached_transpose().matvec_parallel(x, y);
        }
        self.rmatvec_serial(x, y)
    }
}

/// Shared validation for CSR / CSC compressed storage.
pub(crate) fn validate_compressed(
    nmajor: usize,
    nminor: usize,
    indptr: &[usize],
    indices: &[usize],
    nvals: usize,
    major: &str,
    minor: &str,
) -> Result<(), LsmrError> {
    if indptr.len() != nmajor + 1 {
        return invalid(format!(
            "indptr has length {}, expected {} (number of {major}s + 1)",
            indptr.len(),
            nmajor + 1
        ));
    }
    if indptr[0] != 0 {
        return invalid(format!("indptr[0] = {}, expected 0", indptr[0]));
    }
    if let Some(w) = indptr.windows(2).position(|w| w[1] < w[0]) {
        return invalid(format!("indptr is decreasing at position {}", w + 1));
    }
    if indices.len() != nvals {
        return invalid(format!(
            "indices has length {}, data has length {nvals}",
            indices.len()
        ));
    }
    if indptr[nmajor] != nvals {
        return invalid(format!(
            "indptr[-1] = {}, expected nnz = {nvals}",
            indptr[nmajor]
        ));
    }
    if let Some(&bad) = indices.iter().find(|&&j| j >= nminor) {
        return invalid(format!(
            "{minor} index {bad} out of bounds for {nminor} {minor}s"
        ));
    }
    Ok(())
}

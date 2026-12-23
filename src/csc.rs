//! Compressed sparse column matrix.

use crate::csr::{validate_compressed, CsrMatrix};
use crate::error::LsmrError;
use crate::operator::{LinearOperator, Parallelism};

/// A real sparse matrix in compressed sparse column (CSC) format.
///
/// Column `j` owns entries `indptr[j]..indptr[j + 1]` of `indices` (row
/// indices) and `data`, as in `scipy.sparse.csc_matrix`.
///
/// Internally the CSC arrays of `A` are exactly the CSR arrays of `A^T`, so
/// this type wraps a [`CsrMatrix`] holding `A^T` and swaps the two products.
/// `A x` therefore uses SciPy's `csc_matvec` scatter order, and `A^T x` is a
/// row-parallel gather.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    t: CsrMatrix,
}

impl CscMatrix {
    /// Validated constructor (`indptr.len() == ncols + 1`, row indices
    /// `< nrows`, ...). Unsorted indices and duplicates are allowed.
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self, LsmrError> {
        validate_compressed(ncols, nrows, &indptr, &indices, data.len(), "column", "row")?;
        // SAFETY: validated just above.
        Ok(unsafe { Self::from_raw_parts(nrows, ncols, indptr, indices, data) })
    }

    /// Construct without the O(nnz) validation done by [`CscMatrix::new`].
    ///
    /// # Safety
    ///
    /// The caller must guarantee every invariant checked by
    /// [`CscMatrix::new`] (`indptr.len() == ncols + 1`, `indptr[0] == 0`,
    /// non-decreasing, `indptr[ncols] == nnz`, row indices `< nrows`).
    pub unsafe fn from_raw_parts(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Self {
        Self {
            // SAFETY: forwarded from the caller's contract (CSC of A is CSR of A^T).
            t: unsafe { CsrMatrix::from_raw_parts(ncols, nrows, indptr, indices, data) },
        }
    }

    /// Convert a CSR matrix to CSC.
    pub fn from_csr(a: &CsrMatrix) -> Self {
        Self { t: a.transpose() }
    }

    /// Convert to CSR.
    pub fn to_csr(&self) -> CsrMatrix {
        self.t.transpose()
    }

    /// Set the parallel execution policy (builder style).
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.t.set_parallelism(parallelism);
        self
    }

    /// Set the parallel execution policy.
    pub fn set_parallelism(&mut self, parallelism: Parallelism) {
        self.t.set_parallelism(parallelism);
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.t.nnz()
    }

    /// Column pointer array (length `ncols + 1`).
    pub fn indptr(&self) -> &[usize] {
        self.t.indptr()
    }

    /// Row indices of the stored entries.
    pub fn indices(&self) -> &[usize] {
        self.t.indices()
    }

    /// Values of the stored entries.
    pub fn data(&self) -> &[f64] {
        self.t.data()
    }
}

impl LinearOperator for CscMatrix {
    fn nrows(&self) -> usize {
        self.t.ncols()
    }
    fn ncols(&self) -> usize {
        self.t.nrows()
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        self.t.rmatvec(x, y)
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        self.t.matvec(x, y)
    }
}

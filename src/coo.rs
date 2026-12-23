//! Coordinate (triplet) sparse matrix.

use crate::csr::CsrMatrix;
use crate::error::{invalid, LsmrError};
use crate::operator::LinearOperator;

/// A real sparse matrix in coordinate (COO / triplet) format.
///
/// Entries may appear in any order and duplicates are allowed (they are
/// summed by the products), matching `scipy.sparse.coo_matrix`. Products
/// scatter in entry order, like SciPy's `coo_matvec`. For repeated products
/// on large matrices, convert with [`CooMatrix::to_csr`].
#[derive(Debug, Clone, PartialEq)]
pub struct CooMatrix {
    nrows: usize,
    ncols: usize,
    rows: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl CooMatrix {
    /// Validated constructor: the three arrays must have equal length and all
    /// indices must be in range.
    pub fn new(
        nrows: usize,
        ncols: usize,
        rows: Vec<usize>,
        cols: Vec<usize>,
        vals: Vec<f64>,
    ) -> Result<Self, LsmrError> {
        if rows.len() != vals.len() || cols.len() != vals.len() {
            return invalid(format!(
                "row ({}), col ({}) and data ({}) arrays must have equal length",
                rows.len(),
                cols.len(),
                vals.len()
            ));
        }
        if let Some(&r) = rows.iter().find(|&&r| r >= nrows) {
            return invalid(format!("row index {r} out of bounds for {nrows} rows"));
        }
        if let Some(&c) = cols.iter().find(|&&c| c >= ncols) {
            return invalid(format!(
                "column index {c} out of bounds for {ncols} columns"
            ));
        }
        Ok(Self {
            nrows,
            ncols,
            rows,
            cols,
            vals,
        })
    }

    /// Create an empty `nrows x ncols` matrix.
    pub fn empty(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: Vec::new(),
            cols: Vec::new(),
            vals: Vec::new(),
        }
    }

    /// Append an entry `A[row, col] += val`.
    ///
    /// # Panics
    /// Panics if `row` or `col` is out of bounds.
    pub fn push(&mut self, row: usize, col: usize, val: f64) {
        assert!(
            row < self.nrows && col < self.ncols,
            "COO index out of bounds"
        );
        self.rows.push(row);
        self.cols.push(col);
        self.vals.push(val);
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Row index of each stored entry.
    pub fn row_indices(&self) -> &[usize] {
        &self.rows
    }

    /// Column index of each stored entry.
    pub fn col_indices(&self) -> &[usize] {
        &self.cols
    }

    /// Value of each stored entry.
    pub fn values(&self) -> &[f64] {
        &self.vals
    }

    /// Convert to CSR (stable: preserves entry order within each row,
    /// duplicates are kept).
    pub fn to_csr(&self) -> CsrMatrix {
        CsrMatrix::from_coo(self)
    }
}

impl From<&CooMatrix> for CsrMatrix {
    fn from(coo: &CooMatrix) -> Self {
        CsrMatrix::from_coo(coo)
    }
}

impl LinearOperator for CooMatrix {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "matvec: x has wrong length");
        assert_eq!(y.len(), self.nrows, "matvec: y has wrong length");
        y.fill(0.0);
        for ((&r, &c), &v) in self.rows.iter().zip(&self.cols).zip(&self.vals) {
            y[r] += v * x[c];
        }
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.nrows, "rmatvec: x has wrong length");
        assert_eq!(y.len(), self.ncols, "rmatvec: y has wrong length");
        y.fill(0.0);
        for ((&r, &c), &v) in self.rows.iter().zip(&self.cols).zip(&self.vals) {
            y[c] += v * x[r];
        }
    }
}

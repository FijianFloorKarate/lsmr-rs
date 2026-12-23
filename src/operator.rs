//! The [`LinearOperator`] abstraction and the closure-based [`FnOperator`].

/// An abstract real `m x n` linear operator `A` that can compute `A x` and
/// `A^T x`.
///
/// This mirrors `scipy.sparse.linalg.LinearOperator`: LSMR only ever touches
/// `A` through these two products, so any matrix-free operator works.
///
/// # Contract
///
/// * `matvec(x, y)`: `x.len() == ncols()`, `y.len() == nrows()`; `y` must be
///   **overwritten** with `A x` (its previous contents are arbitrary).
/// * `rmatvec(x, y)`: `x.len() == nrows()`, `y.len() == ncols()`; `y` must be
///   **overwritten** with `A^T x`.
pub trait LinearOperator {
    /// Number of rows `m`.
    fn nrows(&self) -> usize;
    /// Number of columns `n`.
    fn ncols(&self) -> usize;
    /// `y <- A x`.
    fn matvec(&self, x: &[f64], y: &mut [f64]);
    /// `y <- A^T x`.
    fn rmatvec(&self, x: &[f64], y: &mut [f64]);

    /// Cooperative cancellation hook, polled once per LSMR iteration.
    ///
    /// Operators whose products can fail (for example ones that call back
    /// into another runtime) can record the failure and return `true` here;
    /// the solver then stops immediately and returns its current state.
    /// The default never aborts.
    fn should_abort(&self) -> bool {
        false
    }
}

impl<T: LinearOperator + ?Sized> LinearOperator for &T {
    fn nrows(&self) -> usize {
        (**self).nrows()
    }
    fn ncols(&self) -> usize {
        (**self).ncols()
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        (**self).matvec(x, y)
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        (**self).rmatvec(x, y)
    }
    fn should_abort(&self) -> bool {
        (**self).should_abort()
    }
}

impl<T: LinearOperator + ?Sized> LinearOperator for Box<T> {
    fn nrows(&self) -> usize {
        (**self).nrows()
    }
    fn ncols(&self) -> usize {
        (**self).ncols()
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        (**self).matvec(x, y)
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        (**self).rmatvec(x, y)
    }
    fn should_abort(&self) -> bool {
        (**self).should_abort()
    }
}

/// A matrix-free operator built from two closures.
///
/// ```
/// use lsmr_rs::{lsmr, FnOperator, LsmrOptions};
///
/// // A = diag(1, 2, 3)
/// let d = [1.0, 2.0, 3.0];
/// let op = FnOperator::new(
///     3,
///     3,
///     |x: &[f64], y: &mut [f64]| for i in 0..3 { y[i] = d[i] * x[i] },
///     |x: &[f64], y: &mut [f64]| for i in 0..3 { y[i] = d[i] * x[i] },
/// );
/// let res = lsmr(&op, &[1.0, 2.0, 3.0], LsmrOptions::default()).unwrap();
/// assert!(res.x.iter().all(|v| (v - 1.0).abs() < 1e-10));
/// ```
pub struct FnOperator<F, G> {
    nrows: usize,
    ncols: usize,
    matvec: F,
    rmatvec: G,
}

impl<F, G> FnOperator<F, G>
where
    F: Fn(&[f64], &mut [f64]),
    G: Fn(&[f64], &mut [f64]),
{
    /// Create an operator of shape `nrows x ncols` from `matvec` (`y <- A x`)
    /// and `rmatvec` (`y <- A^T x`) closures.
    pub fn new(nrows: usize, ncols: usize, matvec: F, rmatvec: G) -> Self {
        Self {
            nrows,
            ncols,
            matvec,
            rmatvec,
        }
    }
}

impl<F, G> LinearOperator for FnOperator<F, G>
where
    F: Fn(&[f64], &mut [f64]),
    G: Fn(&[f64], &mut [f64]),
{
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        (self.matvec)(x, y)
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        (self.rmatvec)(x, y)
    }
}

/// Controls whether a built-in matrix type uses rayon for its products.
///
/// All parallel kernels in this crate partition the *output* vector and keep
/// the per-entry summation order of the serial kernel, so parallel results
/// are **bitwise identical** to serial results.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Parallelism {
    /// Always run serially (no thread-pool interaction at all).
    Serial,
    /// Run in parallel only when the matrix has at least
    /// `parallel_threshold` stored entries and more than one rayon thread is
    /// available. This is the default.
    #[default]
    Auto,
    /// Always use the rayon thread pool (when the `parallel` feature is on).
    Parallel,
}

/// Default number of stored entries above which [`Parallelism::Auto`]
/// switches to parallel kernels.
pub const DEFAULT_PARALLEL_THRESHOLD: usize = 100_000;

#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn want_parallel(mode: Parallelism, work: usize, threshold: usize) -> bool {
    match mode {
        Parallelism::Serial => false,
        Parallelism::Parallel => true,
        Parallelism::Auto => work >= threshold && rayon::current_num_threads() > 1,
    }
}

/// Chunk length used when splitting `len` outputs across the rayon pool.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn chunk_len(len: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    len.div_ceil(threads * 4).max(64)
}

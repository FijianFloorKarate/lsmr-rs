//! PyO3 bindings: `lsmr_rs.lsmr(A, b, ...)` with SciPy's signature.

use std::cell::RefCell;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::alloc::{vec_from_slice, vec_with_capacity};
use crate::{
    lsmr, CooMatrix, CscMatrix, CsrMatrix, DenseMatrix, LinearOperator, LsmrError, LsmrOptions,
    LsmrResult, Parallelism, DEFAULT_PARALLEL_THRESHOLD,
};

fn to_pyerr(e: LsmrError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn reject_complex(np: &Bound<'_, PyModule>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<()> {
    if np.call_method1("iscomplexobj", (obj,))?.is_truthy()? {
        return Err(PyTypeError::new_err(format!(
            "lsmr_rs only supports real (float64) data; `{what}` is complex"
        )));
    }
    Ok(())
}

/// `np.ascontiguousarray(obj, dtype=float64).ravel()` copied into a `Vec`.
fn f64_vec(np: &Bound<'_, PyModule>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    reject_complex(np, obj, what)?;
    let arr = np
        .call_method1("ascontiguousarray", (obj, "float64"))?
        .call_method0("ravel")?;
    let arr: PyReadonlyArray1<'_, f64> = arr.extract()?;
    Ok(vec_from_slice(arr.as_slice()?))
}

/// Integer index array copied into a `Vec<usize>` (negative values rejected).
fn index_vec(np: &Bound<'_, PyModule>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<usize>> {
    let arr = np
        .call_method1("ascontiguousarray", (obj, "int64"))?
        .call_method0("ravel")?;
    let arr: PyReadonlyArray1<'_, i64> = arr.extract()?;
    let src = arr.as_slice()?;
    if let Some(&bad) = src.iter().find(|&&i| i < 0) {
        return Err(PyValueError::new_err(format!(
            "negative index {bad} in `{what}`"
        )));
    }
    let mut out = vec_with_capacity(src.len());
    out.extend(src.iter().map(|&i| i as usize));
    Ok(out)
}

/// A 1-D vector argument following SciPy: `atleast_1d`, then `squeeze` if
/// it has more than one dimension.
fn vector_arg(np: &Bound<'_, PyModule>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    let mut arr = np.call_method1("atleast_1d", (obj,))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim > 1 {
        arr = arr.call_method0("squeeze")?;
        let ndim: usize = arr.getattr("ndim")?.extract()?;
        if ndim > 1 {
            return Err(PyValueError::new_err(format!(
                "`{what}` must be 1-D (or squeezable to 1-D)"
            )));
        }
    }
    f64_vec(np, &arr, what)
}

fn shape2(obj: &Bound<'_, PyAny>) -> PyResult<(usize, usize)> {
    let shape: Vec<usize> = obj.getattr("shape")?.extract()?;
    match shape[..] {
        [m, n] => Ok((m, n)),
        _ => Err(PyValueError::new_err(format!(
            "{}-dimensional `A` is unsupported, expected 2-D.",
            shape.len()
        ))),
    }
}

/// Python object exposing `.shape`, `.matvec`, `.rmatvec`.
struct PyOperator<'py> {
    obj: Bound<'py, PyAny>,
    np: Bound<'py, PyModule>,
    nrows: usize,
    ncols: usize,
    error: RefCell<Option<PyErr>>,
}

impl PyOperator<'_> {
    fn apply(&self, method: &str, x: &[f64], y: &mut [f64]) {
        if self.error.borrow().is_some() {
            y.fill(0.0);
            return;
        }
        let result = (|| -> PyResult<()> {
            let py = self.obj.py();
            let xin = PyArray1::from_slice(py, x);
            let out = self.obj.call_method1(method, (xin,))?;
            let out = f64_vec(&self.np, &out, method)?;
            if out.len() != y.len() {
                return Err(PyValueError::new_err(format!(
                    "{method} returned {} values, expected {}",
                    out.len(),
                    y.len()
                )));
            }
            y.copy_from_slice(&out);
            Ok(())
        })();
        if let Err(e) = result {
            y.fill(0.0);
            *self.error.borrow_mut() = Some(e);
        }
    }
}

impl LinearOperator for PyOperator<'_> {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        self.apply("matvec", x, y)
    }
    fn rmatvec(&self, x: &[f64], y: &mut [f64]) {
        self.apply("rmatvec", x, y)
    }
    fn should_abort(&self) -> bool {
        self.error.borrow().is_some()
    }
}

/// Matrices that can be solved without the GIL.
enum NativeMatrix {
    Csr(CsrMatrix),
    Csc(CscMatrix),
    Coo(CooMatrix),
    Dense(DenseMatrix<'static>),
}

impl NativeMatrix {
    fn solve(&self, b: &[f64], opts: LsmrOptions<'_>) -> Result<LsmrResult, LsmrError> {
        match self {
            NativeMatrix::Csr(a) => lsmr(a, b, opts),
            NativeMatrix::Csc(a) => lsmr(a, b, opts),
            NativeMatrix::Coo(a) => lsmr(a, b, opts),
            NativeMatrix::Dense(a) => lsmr(a, b, opts),
        }
    }
}

enum Operand<'py> {
    Native(NativeMatrix),
    Py(PyOperator<'py>),
}

fn sparse_operand(
    np: &Bound<'_, PyModule>,
    a: &Bound<'_, PyAny>,
    mode: Parallelism,
) -> PyResult<NativeMatrix> {
    let (m, n) = shape2(a)?;
    let format: String = a.getattr("format")?.extract()?;
    let a = match format.as_str() {
        "csr" | "csc" | "coo" => a.clone(),
        _ => a.call_method0("tocsr")?,
    };
    let format: String = a.getattr("format")?.extract()?;
    let data = f64_vec(np, &a.getattr("data")?, "A.data")?;
    let mat = match format.as_str() {
        "csc" => {
            let indptr = index_vec(np, &a.getattr("indptr")?, "A.indptr")?;
            let indices = index_vec(np, &a.getattr("indices")?, "A.indices")?;
            NativeMatrix::Csc(
                CscMatrix::new(m, n, indptr, indices, data)
                    .map_err(to_pyerr)?
                    .with_parallelism(mode),
            )
        }
        "coo" => {
            let rows = index_vec(np, &a.getattr("row")?, "A.row")?;
            let cols = index_vec(np, &a.getattr("col")?, "A.col")?;
            let coo = CooMatrix::new(m, n, rows, cols, data).map_err(to_pyerr)?;
            let big = coo.nnz() >= DEFAULT_PARALLEL_THRESHOLD;
            if mode == Parallelism::Parallel || (mode == Parallelism::Auto && big) {
                NativeMatrix::Csr(coo.to_csr().with_parallelism(mode))
            } else {
                NativeMatrix::Coo(coo)
            }
        }
        _ => {
            let indptr = index_vec(np, &a.getattr("indptr")?, "A.indptr")?;
            let indices = index_vec(np, &a.getattr("indices")?, "A.indices")?;
            NativeMatrix::Csr(
                CsrMatrix::new(m, n, indptr, indices, data)
                    .map_err(to_pyerr)?
                    .with_parallelism(mode),
            )
        }
    };
    Ok(mat)
}

fn dense_operand(
    np: &Bound<'_, PyModule>,
    arr: &Bound<'_, PyAny>,
    mode: Parallelism,
) -> PyResult<NativeMatrix> {
    let (m, n) = shape2(arr)?;
    let data = f64_vec(np, arr, "A")?;
    Ok(NativeMatrix::Dense(
        DenseMatrix::new(m, n, data)
            .map_err(to_pyerr)?
            .with_parallelism(mode),
    ))
}

fn classify<'py>(
    np: &Bound<'py, PyModule>,
    a: &Bound<'py, PyAny>,
    mode: Parallelism,
) -> PyResult<Operand<'py>> {
    let ndarray = np.getattr("ndarray")?;
    if a.is_instance(&ndarray)? {
        return Ok(Operand::Native(dense_operand(np, a, mode)?));
    }
    if a.hasattr("format")? && a.hasattr("tocsr")? && a.hasattr("shape")? {
        return Ok(Operand::Native(sparse_operand(np, a, mode)?));
    }
    if a.hasattr("shape")? && a.hasattr("matvec")? {
        let (nrows, ncols) = shape2(a)?;
        return Ok(Operand::Py(PyOperator {
            obj: a.clone(),
            np: np.clone(),
            nrows,
            ncols,
            error: RefCell::new(None),
        }));
    }
    // Fall back to array_like (nested lists, ...).
    let arr = np.call_method1("asarray", (a,)).map_err(|_| {
        PyTypeError::new_err(format!(
            "type not understood: {}",
            a.get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_default()
        ))
    })?;
    Ok(Operand::Native(dense_operand(np, &arr, mode)?))
}

#[cfg(feature = "parallel")]
fn pool(threads: usize) -> PyResult<std::sync::Arc<rayon::ThreadPool>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| PyValueError::new_err("thread-pool cache poisoned"))?;
    if let Some(p) = pools.get(&threads) {
        return Ok(p.clone());
    }
    let p = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    );
    pools.insert(threads, p.clone());
    Ok(p)
}

/// Run `f` on the requested thread pool (or the global one).
#[allow(unused_variables)]
fn run_with_threads<T: Send>(threads: Option<usize>, f: impl FnOnce() -> T + Send) -> PyResult<T> {
    #[cfg(feature = "parallel")]
    if let Some(t) = threads {
        // threads == 1 also gets its own (single-thread) pool so that no
        // rayon parallelism at all is used.
        return Ok(pool(t)?.install(f));
    }
    Ok(f())
}

/// Iterative solver for least-squares problems (Rust port of
/// `scipy.sparse.linalg.lsmr`).
///
/// Returns `(x, istop, itn, normr, normar, norma, conda, normx)` exactly like
/// SciPy. `threads` (keyword-only, lsmr_rs extension): `None` = automatic
/// (parallel only for large matrices), `1` = serial, `k > 1` = parallel on
/// a dedicated pool of `k` threads.
#[pyfunction]
#[pyo3(
    name = "lsmr",
    signature = (A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, maxiter=None, show=false, x0=None, *, threads=None)
)]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn py_lsmr<'py>(
    py: Python<'py>,
    A: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    damp: Option<f64>,
    atol: Option<f64>,
    btol: Option<f64>,
    conlim: Option<f64>,
    maxiter: Option<i64>,
    show: bool,
    x0: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyTuple>> {
    let np = py.import("numpy")?;
    if threads == Some(0) {
        return Err(PyValueError::new_err("`threads` must be >= 1 or None"));
    }
    let mode = match threads {
        None => Parallelism::Auto,
        Some(1) => Parallelism::Serial,
        Some(_) => Parallelism::Parallel,
    };

    let operand = classify(&np, A, mode)?;
    let b = vector_arg(&np, b, "b")?;
    let x0 = x0
        .filter(|o| !o.is_none())
        .map(|o| vector_arg(&np, o, "x0"))
        .transpose()?;

    let opts = LsmrOptions {
        damp: damp.unwrap_or(0.0),
        atol: atol.unwrap_or(1e-6),
        btol: btol.unwrap_or(1e-6),
        conlim: conlim.unwrap_or(1e8),
        maxiter: maxiter.map(|k| usize::try_from(k).unwrap_or(0)),
        show,
        x0: x0.as_deref(),
    };

    let res = match operand {
        Operand::Native(mat) => {
            let b = &b;
            py.detach(|| run_with_threads(threads, || mat.solve(b, opts)))?
        }
        Operand::Py(op) => {
            let res = lsmr(&op, &b, opts);
            if let Some(err) = op.error.into_inner() {
                return Err(err);
            }
            res
        }
    }
    .map_err(to_pyerr)?;

    let x = PyArray1::from_vec(py, res.x);
    (
        x, res.istop, res.itn, res.normr, res.normar, res.norma, res.conda, res.normx,
    )
        .into_pyobject(py)
}

/// Rust port of scipy.sparse.linalg.lsmr.
#[pymodule]
fn lsmr_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_lsmr, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("DEFAULT_PARALLEL_THRESHOLD", DEFAULT_PARALLEL_THRESHOLD)?;
    Ok(())
}

# lsmr-rs

[![Crates.io](https://img.shields.io/crates/v/lsmr-rs.svg)](https://crates.io/crates/lsmr-rs)
[![docs.rs](https://img.shields.io/docsrs/lsmr-rs)](https://docs.rs/lsmr-rs)
[![CI](https://github.com/FijianFloorKarate/lsmr-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/FijianFloorKarate/lsmr-rs/actions/workflows/ci.yml)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

A faithful Rust port of [`scipy.sparse.linalg.lsmr`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsmr.html):
the **LSMR** iterative solver for sparse least-squares problems by David
Chin-lung Fong and Michael Saunders (2010). Optional PyO3/maturin bindings
make it a drop-in replacement for SciPy's function.

LSMR solves `A x = b`, `min ‖b − A x‖₂`, or the damped problem
`min ‖[b; 0] − [A; damp·I] x‖₂` for any rectangular `A` (m > n, m = n,
m < n). It's analytically equivalent to MINRES on the normal equations, so
`‖Aᵀr‖` decreases monotonically.

* **Exact port.** Same operations in the same order as SciPy: `sym_ortho`
  Givens rotations, the `x0` warm start, all eight `istop` codes, and the
  `normr`, `normar`, `norma`, `conda`, `normx` estimates. With SciPy's
  `norm` given the same summation order, output is **bitwise identical**
  (see [Parity](#parity-with-scipy)).
* **Matrix-free.** Anything that implements the `LinearOperator` trait
  (`matvec` / `rmatvec`), including closures via `FnOperator`.
* **Built-in matrices.** `CsrMatrix`, `CscMatrix`, `CooMatrix` and
  `DenseMatrix` (row-major, owned or borrowed).
* **Parallel and deterministic.** With the `parallel` feature, rayon
  kernels split the *output* and keep the serial per-entry summation order,
  so parallel results equal serial results bit for bit. Small problems
  never touch the thread pool.
* **Python.** `lsmr_rs.lsmr(A, b, ...)` takes SciPy's signature and returns
  SciPy's 8-tuple. CSR, CSC, COO and dense inputs are solved entirely in
  Rust with the GIL released.

## Installation

Rust:

```toml
[dependencies]
lsmr-rs = "0.1"                                             # parallel by default
# lsmr-rs = { version = "0.1", default-features = false }   # serial only, no rayon
```

Python (build from source with [maturin](https://www.maturin.rs)):

```bash
pip install maturin
maturin develop --release        # or: maturin build --release && pip install target/wheels/*.whl
```

## Quick start (Rust)

```rust
use lsmr_rs::{lsmr, CsrMatrix, LsmrOptions};

// A = [[1, 0], [1, 1], [0, 1]]   (3 x 2, overdetermined)
let a = CsrMatrix::new(3, 2, vec![0, 1, 3, 4], vec![0, 0, 1, 1], vec![1.0; 4])?;
let b = [1.0, 0.01, -1.0];

let res = lsmr(&a, &b, LsmrOptions::default().atol(1e-10).btol(1e-10))?;
println!("x = {:?}, istop = {} ({}), itn = {}", res.x, res.istop, res.message(), res.itn);
println!("normr = {:e}, normar = {:e}, norma = {}, conda = {}, normx = {}",
         res.normr, res.normar, res.norma, res.conda, res.normx);
# Ok::<(), lsmr_rs::LsmrError>(())
```

Matrix-free operator, damping and warm start:

```rust
use lsmr_rs::{lsmr, FnOperator, LsmrOptions};

let d = [1.0, 2.0, 3.0];
let op = FnOperator::new(
    3, 3,
    |x: &[f64], y: &mut [f64]| for i in 0..3 { y[i] = d[i] * x[i] },   // y = A x
    |x: &[f64], y: &mut [f64]| for i in 0..3 { y[i] = d[i] * x[i] },   // y = Aᵀ x
);
let x0 = [0.9, 0.9, 0.9];
let res = lsmr(&op, &[1.0, 2.0, 3.0], LsmrOptions::new().damp(1e-3).x0(&x0).maxiter(100))?;
# Ok::<(), lsmr_rs::LsmrError>(())
```

## Quick start (Python)

```python
import numpy as np
import scipy.sparse as sp
import lsmr_rs

A = sp.random(50_000, 10_000, density=8e-4, format="csr", random_state=0) + sp.eye(50_000, 10_000)
b = np.random.default_rng(0).standard_normal(50_000)

x, istop, itn, normr, normar, norma, conda, normx = lsmr_rs.lsmr(A, b, atol=1e-8, btol=1e-8)

# Same call works with csc/coo matrices and arrays, dense ndarrays, any
# scipy.sparse.linalg.LinearOperator or duck-typed object with .shape/.matvec/.rmatvec.
x = lsmr_rs.lsmr(A, b, damp=1e-3, x0=np.zeros(10_000), threads=8)[0]
```

Signature:
`lsmr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, maxiter=None, show=False, x0=None, *, threads=None)`

| `A` input | Path | GIL |
|---|---|---|
| `csr_matrix` / `csr_array` | `data`/`indices`/`indptr` copied once into `CsrMatrix` | released for the whole solve |
| `csc_matrix` / `csc_array` | `CscMatrix` | released |
| `coo_matrix` / `coo_array` | `CooMatrix` (or `CsrMatrix` if large / parallel) | released |
| other sparse formats (`lil`, `bsr`, `dia`, ...) | `.tocsr()` then CSR | released |
| 2-D `numpy.ndarray` (C or Fortran order), array-likes | `DenseMatrix` (row-major copy) | released |
| `LinearOperator` / duck-typed `.shape`+`.matvec`+`.rmatvec` | Python callbacks via PyO3 | held |

`threads` is an lsmr_rs extension that doesn't change results: `None` lets the
built-in matrices go parallel automatically above 100,000 stored entries;
`1` runs strictly serial; `k > 1` uses a cached dedicated pool of `k`
threads. Exceptions raised inside Python `matvec`/`rmatvec` stop the
solver and propagate.

## Option coverage

| SciPy parameter / output | Rust | Python | Notes |
|---|---|---|---|
| `A` | `&impl LinearOperator` (CSR/CSC/COO/dense/closures/`dyn`) | all of the above | |
| `b` | `&[f64]` | array-like, squeezed like SciPy | length validated, `LsmrError::DimensionMismatch` / `ValueError` |
| `damp` (0.0) | `damp` | `damp` | `None` accepted as 0 |
| `atol`, `btol` (1e-6) | `atol`, `btol`, `tol()` | `atol`, `btol` | `None` accepted as 1e-6 |
| `conlim` (1e8) | `conlim` | `conlim` | `0` disables (≙ 1/eps), as in SciPy |
| `maxiter` (`min(m, n)`) | `Option<usize>` | `int` or `None` | `0` or negative: no iterations |
| `show` (False) | `show` | `show` | same log text as SciPy, printed by Rust to stdout |
| `x0` (None) | `Option<&[f64]>` | array-like | SciPy's `x0` semantics, including `b = 0` → `x = 0` |
| `istop` 0..7 | `LsmrResult::istop`, `message()` | `int` | |
| `itn`, `normr`, `normar`, `norma`, `conda`, `normx` | `LsmrResult` fields | `int` / `float` | |
| complex `A` / `b` | not supported | `TypeError` | real `float64` only |

## Parity with SciPy

`tests/test_parity.py` runs **98 generated cases**. They cover square
(120×120), overdetermined (300×80, 400×100, 3000×800, 5000×2000) and
underdetermined (60×200) shapes. Inputs come as CSR, CSC and COO (matrix
and array classes), C/Fortran dense arrays, `lil` (CSR fallback),
`aslinearoperator` and a duck-typed operator. Conditioning ranges from
cond ≈ 1e1 to 1e6. Other variations: `damp` ∈ {0, 1e-3, 1}; `x0` set to
zeros, near the solution, or random; tolerances 1e-8, 1e-10 and 1e-12, plus
`atol = btol = conlim = 0`; `maxiter` ∈ {0, 1, 2, 5, 10} (`istop = 7`);
`b = 0` (`istop = 0`, with and without `x0`); consistent and inconsistent
systems; `conlim` stops (`istop = 3`); and `threads` ∈ {1, 2, 4}. Each case
runs at two tiers:

1. **Exact tier**: SciPy with `numpy.linalg.norm` monkeypatched to use
   lsmr_rs's summation order. The only other difference between the two
   implementations is BLAS `ddot`'s summation order.
2. **Stock tier**: unmodified SciPy 1.18.1 (OpenBLAS `ddot` inside `norm`).

The 15 additional targeted tests check the SciPy docstring examples
bitwise, identical `show=True` logs, return types, array-like inputs,
unsorted and duplicate CSR entries, int32 and int64 indices,
thread-count invariance on large vectors, and error propagation.

| Tier | Cases | `istop` match | `itn` match | Bitwise identical (`x`, `istop`, `itn`, all 5 norms) |
|---|---|---|---|---|
| Exact: sparse and operator inputs | 90 | 90/90 | 90/90 | **90/90** |
| Exact: dense inputs (NumPy uses BLAS `dgemv`) | 8 | 8/8 | 6–7/8 (multithreaded OpenBLAS varies between runs) | 1/8 |
| Stock SciPy | 98 | **98/98** | 76/98 (93/98 within 1%, max Δ = 15) | 3/98 |

Stock-tier solution differences, measured as `max|Δx| / max|x|`:

* Median 1.5e-7. 58/98 cases are ≤ 1e-6 and 85/98 are ≤ 1e-4.
* Runs of ≤ 10 iterations agree to about 1e-15.
* The largest gaps come from long, ill-conditioned runs: up to 5.6e-2 at
  cond 1e4–1e6 (1,000–2,000 iterations), and 0.57 in one `istop = 3` case
  that stops early on the `conlim` estimate.

In every stock case, the Rust solution meets SciPy's own stopping test,
recomputed from the true residual, at least as well as SciPy's solution
(within 10×). LSMR is a Krylov method, so last-bit differences in a dot
product grow during long runs. SciPy itself moves `itn` by up to 13 when only
its `norm` summation order changes.

## Benchmarks

`benchmarks/bench.py` uses synthetic CSR least-squares problems with 8
random nonzeros per row plus a diagonal, an inconsistent `b`,
`atol = btol = 1e-8` and the default `maxiter`. Times are the best of 2–5
runs, from the Python API including input conversion. The second group
scales columns (cond ≈ 1e3) so that per-iteration speed dominates.

Hardware: Intel Xeon (Sapphire/Emerald Rapids class) VM with 8 vCPUs, Linux
6.12, Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, rustc 1.85.1.

| Problem | nnz | itn (SciPy / Rust) | SciPy | Rust 1 thread | Rust 8 threads | Speedup 1T | Speedup 8T |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5,000 × 2,000 | 41,935 | 32 / 32 | 0.003 s | 0.002 s | 0.004 s | 1.49× | 0.90× |
| 50,000 × 10,000 | 409,842 | 22 / 22 | 0.021 s | 0.022 s | 0.021 s | 0.96× | 1.04× |
| 200,000 × 50,000 | 1,649,892 | 25 / 25 | 0.115 s | 0.118 s | 0.080 s | 0.97× | 1.44× |
| 5,000 × 2,000, cond ≈ 1e3 | 41,935 | 2000 / 2000 | 0.196 s | 0.130 s | 0.083 s | 1.51× | 2.35× |
| 50,000 × 10,000, cond ≈ 1e3 | 409,842 | 4985 / 4992 | 4.689 s | 4.010 s | 1.285 s | 1.17× | **3.65×** |
| 200,000 × 50,000, cond ≈ 1e3 | 1,649,892 | 5578 / 5589 | 27.08 s | 22.39 s | 6.19 s | 1.21× | **4.38×** |

What the numbers show:

* **Serial.** The Rust CSR kernels run at the same speed as SciPy's C++
  `sparsetools` (about 1.4 ms per `A·x` and 2.0 ms per `Aᵀ·y` at
  200k × 50k). The serial gain of 1.2–1.5× comes from avoiding NumPy
  temporaries and Python overhead in the vector updates.
* **Parallel.** Rayon splits the outputs of `A·x`, of `Aᵀ·y` (through a
  cached transpose that's built in parallel) and of the element-wise updates.
* **Short solves.** For well-conditioned problems that converge in about 25
  iterations, the one-time input copy and transpose (≈ 10–20 ms at 1.6M
  nnz) dominate.
* **Same answer.** Parallel results were bitwise identical to serial in
  every run (the benchmark asserts this).

Run it yourself: `python benchmarks/bench.py [--quick] [--json out.json]`.

## Parallelism and determinism

* `Parallelism::{Serial, Auto, Parallel}` is set per matrix
  (`with_parallelism`, `with_parallel_threshold`). The default is `Auto`
  with `DEFAULT_PARALLEL_THRESHOLD = 100_000` stored entries.
* The kernels partition output rows (or columns) across threads.
  `CsrMatrix::rmatvec` in parallel mode lazily builds and caches `Aᵀ` (one
  extra copy of the matrix) and gathers from it. That gather accumulates in
  the same order as SciPy's serial scatter.
* Element-wise solver updates run in parallel for vectors with ≥ 32,768
  entries when the current rayon pool has more than one thread. The three
  norms per iteration always run serially, so the summation order is fixed.
* Run inside a 1-thread `rayon::ThreadPool`, or build with
  `--no-default-features`, to avoid threads entirely.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test                         # with rayon
cargo test --no-default-features   # serial build
maturin develop --release && pytest -v
python benchmarks/bench.py
```

## Credits

* **Algorithm:** D. C.-L. Fong and M. A. Saunders, *LSMR: An iterative
  algorithm for sparse least-squares problems*, SIAM J. Sci. Comput. 33(5),
  2950–2971 (2011), [arXiv:1006.0758](https://arxiv.org/abs/1006.0758).
  Reference software: <https://web.stanford.edu/group/SOL/software/lsmr/>.
* **Python implementation ported here:** `scipy.sparse.linalg.lsmr` by
  David Fong and Michael Saunders and the SciPy Developers, with `_sym_ortho`
  following S.-C. Choi's thesis.
* **Rust port:** Preston Cook.

## License

BSD-3-Clause, the same license as SciPy. See [LICENSE](LICENSE):

```
Copyright (c) 2001-2002 Enthought, Inc. 2003-2026, SciPy Developers.
Copyright (C) 2010 David Fong and Michael Saunders (Stanford University)
Copyright (c) 2026 Preston Cook (Rust port)
```

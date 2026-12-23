# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-23

Initial release.

### Added

- `lsmr()`: operation-for-operation port of `scipy.sparse.linalg.lsmr`
  (SciPy 1.18.1), covering `damp`, `atol`, `btol`, `conlim`, `maxiter`,
  `show` (SciPy-formatted log) and `x0` warm start. It returns all eight
  `istop` codes and the `normr`, `normar`, `norma`, `conda` and `normx`
  estimates.
- `sym_ortho()`: SciPy's stable Givens rotation (`_sym_ortho`).
- `LinearOperator` trait, blanket impls for `&T` and `Box<T>` (including
  `dyn`), and the closure-based `FnOperator`.
- `CsrMatrix` (validated `new`, `unsafe from_raw_parts`, `from_coo`,
  `from_dense`, `transpose`), `CscMatrix`, `CooMatrix` and `DenseMatrix`
  (owned or borrowed, row-major).
- `parallel` feature (default): rayon kernels whose results are bitwise
  identical to serial, a cached parallel-built transpose for `Aᵀx`, and
  parallel element-wise solver updates for large vectors. Controlled with
  `Parallelism::{Serial, Auto, Parallel}`.
- Huge-page hint (`madvise`) for large internal buffers on Linux.
- `python` / `extension-module` features: PyO3 0.30 bindings exposing
  `lsmr_rs.lsmr(A, b, damp, atol, btol, conlim, maxiter, show, x0, *, threads)`
  with SciPy's 8-tuple result. CSR, CSC, COO, other sparse and dense inputs
  are solved with the GIL released. Python `LinearOperator`s and duck-typed
  operators work through callbacks, and their exceptions propagate.
- Rust test suite, a two-tier Python parity suite against SciPy (98
  generated cases plus targeted tests), a benchmark script and CI for
  Ubuntu and Windows.

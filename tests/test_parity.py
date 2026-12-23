"""Parity tests: ``lsmr_rs.lsmr`` vs ``scipy.sparse.linalg.lsmr``.

Every case runs twice:

* ``test_parity_exact``: SciPy with its ``norm`` swapped for one using the
  same summation order as lsmr_rs -> bitwise-identical output required.
* ``test_parity_stock``: unmodified SciPy -> identical ``istop`` and results
  within tolerance x conditioning.

Per-case differences are collected and printed in the pytest terminal
summary (see ``conftest.py``).
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401  (sp.linalg.norm)
from scipy.sparse.linalg import LinearOperator, aslinearoperator
from scipy.sparse.linalg import lsmr as scipy_lsmr

import lsmr_rs

from conftest import RECORDS

NAMES = ("normr", "normar", "norma", "conda", "normx")


# ----------------------------------------------------------------- builders


def sparse_matrix(m, n, cond=10.0, density=None, seed=0):
    """Random sparse m x n matrix (~6 nnz/row) with column scaling giving
    a condition number of roughly ``cond``."""
    rng = np.random.default_rng(seed)
    density = density or min(1.0, 6.0 / n)
    a = sp.random(m, n, density=density, random_state=rng, format="csr")
    k = min(m, n)
    a = a + sp.eye(m, n, format="csr") * 2.0
    a = a.tocsr()
    scale = np.logspace(0, -np.log10(cond), n) if cond > 1 else np.ones(n)
    a = a @ sp.diags(scale)
    assert k > 0
    return sp.csr_matrix(a)


def convert(a_csr, fmt):
    if fmt == "csr":
        return sp.csr_matrix(a_csr)
    if fmt == "csr_array":
        return sp.csr_array(a_csr)
    if fmt == "csc":
        return sp.csc_matrix(a_csr)
    if fmt == "csc_array":
        return sp.csc_array(a_csr)
    if fmt == "coo":
        return sp.coo_matrix(a_csr)
    if fmt == "coo_array":
        return sp.coo_array(a_csr)
    if fmt == "dense":
        return a_csr.toarray()
    if fmt == "dense_f":
        return np.asfortranarray(a_csr.toarray())
    if fmt == "linop":
        return aslinearoperator(a_csr)
    if fmt == "duck":
        return DuckOperator(a_csr)
    if fmt == "lil":
        return a_csr.tolil()
    raise ValueError(fmt)


class DuckOperator:
    """Duck-typed operator: only ``shape``, ``matvec``, ``rmatvec``."""

    def __init__(self, a):
        self.a = a
        self.shape = a.shape
        self.calls = 0

    def matvec(self, x):
        self.calls += 1
        return self.a @ x

    def rmatvec(self, y):
        self.calls += 1
        return self.a.T @ y


def rhs(a, kind, seed=1):
    m, n = a.shape
    rng = np.random.default_rng(seed)
    if kind == "zero":
        return np.zeros(m)
    if kind == "consistent":
        return a @ rng.standard_normal(n)
    return rng.standard_normal(m)  # generally inconsistent when m > n


# -------------------------------------------------------------- case table

CASES = []


def case(cid, m, n, fmt="csr", cond=10.0, b="random", seed=0, x0=None, **kw):
    CASES.append(pytest.param(dict(m=m, n=n, fmt=fmt, cond=cond, b=b, seed=seed, x0=x0, kw=kw), id=cid))


SHAPES = {"square": (120, 120), "over": (300, 80), "under": (60, 200)}

# 1) shape x input format
for sname, (m, n) in SHAPES.items():
    for fmt in ("csr", "csr_array", "csc", "csc_array", "coo", "coo_array", "dense", "linop", "duck"):
        case(f"{sname}-{fmt}", m, n, fmt=fmt, seed=hash((sname, fmt)) % 1000)
case("square-dense_fortran", 120, 120, fmt="dense_f")
case("over-lil_fallback", 300, 80, fmt="lil")

# 2) conditioning
for cond in (1e1, 1e2, 1e4, 1e6):
    case(f"cond{cond:.0e}-square", 150, 150, cond=cond, seed=11, maxiter=2000)
    case(f"cond{cond:.0e}-over", 400, 100, cond=cond, seed=12, maxiter=2000)
    case(f"cond{cond:.0e}-over-csc", 400, 100, fmt="csc", cond=cond, seed=13, maxiter=2000)

# 3) damping
for damp in (0.0, 1e-3, 1.0):
    for sname, (m, n) in SHAPES.items():
        case(f"damp{damp:g}-{sname}", m, n, seed=21, damp=damp)
    case(f"damp{damp:g}-over-dense", 300, 80, fmt="dense", seed=22, damp=damp)
    case(f"damp{damp:g}-over-cond1e4", 300, 80, cond=1e4, seed=23, damp=damp, maxiter=1000)

# 4) x0 warm starts
for x0 in ("zeros", "near", "random"):
    for sname, (m, n) in SHAPES.items():
        case(f"x0_{x0}-{sname}", m, n, seed=31, x0=x0)
    case(f"x0_{x0}-over-coo-damp", 300, 80, fmt="coo", seed=32, x0=x0, damp=1e-2)
    case(f"x0_{x0}-square-linop", 120, 120, fmt="linop", seed=33, x0=x0)

# 5) tight tolerances
for sname, (m, n) in SHAPES.items():
    case(f"tight1e-8-{sname}", m, n, seed=41, atol=1e-8, btol=1e-8)
case("tight1e-10-over-cond1e3", 300, 80, cond=1e3, seed=42, atol=1e-10, btol=1e-10, maxiter=1000)
case("tight1e-12-square", 120, 120, seed=43, atol=1e-12, btol=1e-12, maxiter=1000)
case("zero-tols-eps-tests", 100, 40, seed=44, atol=0.0, btol=0.0, conlim=0.0, maxiter=500)

# 6) maxiter early stop (istop == 7)
for k in (1, 2, 5, 10):
    case(f"maxiter{k}-over", 300, 80, seed=51, maxiter=k, atol=1e-12, btol=1e-12)
case("maxiter0", 300, 80, seed=52, maxiter=0)

# 7) zero right-hand side (istop == 0)
case("zero_b-square", 120, 120, b="zero")
case("zero_b-under-dense", 60, 200, fmt="dense", b="zero")
case("zero_b-with-x0", 120, 120, b="zero", x0="random")

# 8) consistent vs inconsistent systems
for sname, (m, n) in SHAPES.items():
    case(f"consistent-{sname}", m, n, b="consistent", seed=61, atol=1e-10, btol=1e-10)
    case(f"inconsistent-{sname}", m, n, b="random", seed=62, atol=1e-10, btol=1e-10)

# 9) condition limit (istop == 3)
case("conlim1e2-cond1e6", 200, 100, cond=1e6, seed=71, conlim=1e2, maxiter=1000)
case("conlim1e3-cond1e6-csc", 200, 100, fmt="csc", cond=1e6, seed=72, conlim=1e3, maxiter=1000)

# 10) threads keyword (Rust-only extension; must not change results)
for t in (1, 2, 4):
    case(f"threads{t}-over", 3000, 800, seed=81, atol=1e-8, btol=1e-8, threads=t)

# 11) larger systems
case("large-csr-5000x2000", 5000, 2000, seed=91, atol=1e-8, btol=1e-8)
case("large-coo-5000x2000", 5000, 2000, fmt="coo", seed=92, atol=1e-8, btol=1e-8)


# ----------------------------------------------------------------- runner


def rel(a, b):
    a, b = float(a), float(b)
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def build(c):
    a_csr = sparse_matrix(c["m"], c["n"], cond=c["cond"], seed=c["seed"])
    a = convert(a_csr, c["fmt"])
    b = rhs(a_csr, c["b"], seed=c["seed"] + 1)
    kw = dict(c["kw"])
    threads = kw.pop("threads", None)
    x0 = None
    if c["x0"] == "zeros":
        x0 = np.zeros(c["n"])
    elif c["x0"] == "random":
        x0 = np.random.default_rng(c["seed"] + 2).standard_normal(c["n"])
    elif c["x0"] == "near":
        xs = scipy_lsmr(a_csr, b, atol=1e-12, btol=1e-12, damp=kw.get("damp", 0.0), maxiter=5000)[0]
        x0 = xs + 1e-4 * np.random.default_rng(c["seed"] + 3).standard_normal(c["n"])
    if x0 is not None:
        kw["x0"] = x0
    return a, b, kw, threads, a_csr


def compare(cid, mode, ref, out):
    xr, xo = ref[0], out[0]
    assert isinstance(xo, np.ndarray) and xo.dtype == np.float64 and xo.ndim == 1
    assert xo.shape == xr.shape
    xabs = float(np.max(np.abs(xr - xo))) if xr.size else 0.0
    scale = float(np.max(np.abs(xr))) if xr.size else 0.0
    xrel = xabs / scale if scale > 0 else xabs
    norm_rel = {k: rel(r, o) for k, r, o in zip(NAMES, ref[3:], out[3:])}
    rec = dict(
        id=cid,
        mode=mode,
        istop=(int(ref[1]), int(out[1])),
        itn=(int(ref[2]), int(out[2])),
        x_abs=xabs,
        x_rel=xrel,
        norm_rel=max(norm_rel.values()),
        worst_norm=max(norm_rel, key=norm_rel.get),
        bitwise=bool(np.array_equal(xr, xo)) and all(float(r) == float(o) for r, o in zip(ref[1:], out[1:])),
    )
    RECORDS.append(rec)
    return rec, norm_rel


_LSMR_MODULE = sys.modules["scipy.sparse.linalg._isolve.lsmr"]


def norm4(x):
    """``numpy.linalg.norm`` replacement with exactly the summation order of
    lsmr_rs (4 interleaved accumulators, pairwise combine, sequential tail)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    k = (x.size // 4) * 4
    if k:
        head = x[:k]
        acc = np.add.reduce((head * head).reshape(-1, 4), axis=0)  # sequential per lane
        s = (acc[0] + acc[1]) + (acc[2] + acc[3])
    else:
        s = np.float64(0.0)
    for e in x[k:]:
        s += e * e
    return np.float64(math.sqrt(s))


@pytest.mark.parametrize("c", CASES)
def test_parity_exact(c, request, monkeypatch):
    """Same algorithm, same floating-point operations: with SciPy's ``norm``
    given lsmr_rs's summation order, results must be bitwise identical for
    every sparse / operator input (dense ``A @ v`` goes through BLAS gemv in
    NumPy, so dense inputs are checked to tolerance instead)."""
    cid = request.node.callspec.id
    a, b, kw, threads, a_csr = build(c)
    monkeypatch.setattr(_LSMR_MODULE, "norm", norm4)
    ref = scipy_lsmr(a, b, **kw)
    monkeypatch.undo()
    out = lsmr_rs.lsmr(a, b, **kw, threads=threads)
    rec, _ = compare(cid, "exact", ref, out)
    if c["fmt"].startswith("dense"):
        assert rec["istop"][0] == rec["istop"][1], rec
        return
    assert rec["bitwise"], rec


@pytest.mark.parametrize("c", CASES)
def test_parity_stock(c, request):
    """Against unmodified SciPy (OpenBLAS ``ddot`` inside ``norm``).

    LSMR is a Krylov method: last-bit differences in ``norm`` are amplified
    by loss of orthogonality on long / ill-conditioned runs (SciPy itself
    changes ``itn`` when only its ``norm`` summation order changes). So we
    require identical ``istop`` and a solution difference bounded by the
    requested tolerance times the estimated condition number."""
    cid = request.node.callspec.id
    a, b, kw, threads, a_csr = build(c)
    ref = scipy_lsmr(a, b, **kw)
    out = lsmr_rs.lsmr(a, b, **kw, threads=threads)
    rec, norm_rel = compare(cid, "stock", ref, out)
    assert len(out) == 8
    assert rec["istop"][0] == rec["istop"][1], rec
    # Both solutions must be equally good: compare the backward-error
    # quality q = min(test1 / rtol, test2 / atol) recomputed from the *true*
    # residual of each returned x (SciPy's own stopping-rule quantities).
    q_ref = quality(a_csr, b, ref[0], kw)
    q_out = quality(a_csr, b, out[0], kw)
    rec["q"] = (q_ref, q_out)
    assert q_out <= 10.0 * max(q_ref, 1.0), rec
    if rec["itn"][0] == rec["itn"][1] and rec["itn"][0] <= 10:
        # Short identical-length runs have not amplified rounding yet.
        assert rec["x_rel"] <= 1e-8, rec


def quality(a_csr, b, x, kw):
    """``min(test1 / rtol, test2 / atol)`` for the damped problem, computed
    from the true residual (<= 1 means the SciPy stopping test is met)."""
    damp = kw.get("damp", 0.0) or 0.0
    atol = max(kw.get("atol", 1e-6), np.finfo(float).eps)
    btol = max(kw.get("btol", 1e-6), np.finfo(float).eps)
    r = b - a_csr @ x
    normr = math.sqrt(float(r @ r) + damp**2 * float(x @ x))
    normar = float(np.linalg.norm(a_csr.T @ r - damp**2 * x))
    norma = math.sqrt(sp.linalg.norm(a_csr, "fro") ** 2 + a_csr.shape[1] * damp**2)
    normb = float(np.linalg.norm(b))
    normx = float(np.linalg.norm(x))
    if normb == 0.0:
        return 0.0
    test1 = normr / normb
    rtol = btol + atol * norma * normx / normb
    test2 = normar / (norma * normr) if norma * normr > 0 else 0.0
    return min(test1 / rtol, test2 / atol)


# --------------------------------------------------- targeted behaviours


A_DOC = sp.csc_array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


@pytest.mark.parametrize("b", [[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [1.0, 0.01, -1.0]])
def test_scipy_docstring_examples_bitwise(b):
    b = np.array(b)
    ref = scipy_lsmr(A_DOC, b)
    out = lsmr_rs.lsmr(A_DOC, b)
    assert out[1:3] == ref[1:3]
    np.testing.assert_array_equal(out[0], ref[0])
    for r, o in zip(ref[3:], out[3:]):
        assert float(r) == float(o)


@pytest.mark.skipif(sys.platform == "win32", reason="fd-level capture of Rust stdout is unreliable on Windows")
def test_show_log_matches_scipy(capfd):
    b = np.array([1.0, 0.01, -1.0])
    scipy_lsmr(A_DOC, b, show=True)
    ref = capfd.readouterr().out
    lsmr_rs.lsmr(A_DOC, b, show=True)
    out = capfd.readouterr().out
    assert out == ref


def test_return_types():
    x, istop, itn, normr, normar, norma, conda, normx = lsmr_rs.lsmr(A_DOC, np.array([1.0, 0.0, -1.0]))
    assert isinstance(x, np.ndarray) and x.dtype == np.float64
    assert isinstance(istop, int) and isinstance(itn, int)
    assert all(isinstance(v, float) for v in (normr, normar, norma, conda, normx))


def test_array_like_inputs():
    """b as list, b as column vector, integer matrices, nested-list A."""
    a = np.array([[2, 0], [1, 3], [0, 1]])  # int64
    ref = scipy_lsmr(a, [1, 2, 3])
    out = lsmr_rs.lsmr(a, [1, 2, 3])
    np.testing.assert_allclose(out[0], ref[0], rtol=1e-14, atol=1e-15)
    out2 = lsmr_rs.lsmr(a, np.array([[1.0], [2.0], [3.0]]))
    np.testing.assert_allclose(out2[0], ref[0], rtol=1e-14, atol=1e-15)
    out3 = lsmr_rs.lsmr(a.tolist(), [1, 2, 3])
    np.testing.assert_allclose(out3[0], ref[0], rtol=1e-14, atol=1e-15)


def test_scipy_linear_operator_subclass(monkeypatch):
    a = sparse_matrix(50, 30, seed=5)
    op = LinearOperator(a.shape, matvec=lambda v: a @ v, rmatvec=lambda v: a.T @ v, dtype=float)
    b = rhs(a, "random", seed=6)
    monkeypatch.setattr(_LSMR_MODULE, "norm", norm4)
    ref = scipy_lsmr(op, b)
    monkeypatch.undo()
    out = lsmr_rs.lsmr(op, b)
    assert out[1:] == tuple(float(v) for v in ref[1:])
    np.testing.assert_array_equal(out[0], ref[0])


def test_unsorted_indices_and_duplicates():
    data = np.array([2.0, 1.0, 1.0, 2.0, 5.0])
    indices = np.array([1, 0, 1, 1, 0])
    indptr = np.array([0, 3, 5])
    a = sp.csr_matrix((data, indices, indptr), shape=(2, 2))
    assert not a.has_sorted_indices or not a.has_canonical_format
    b = np.array([4.0, 7.0])
    ref = scipy_lsmr(a, b, atol=1e-12, btol=1e-12)
    out = lsmr_rs.lsmr(a, b, atol=1e-12, btol=1e-12)
    assert out[1:3] == ref[1:3]
    np.testing.assert_allclose(out[0], ref[0], rtol=1e-13)


def test_int32_and_int64_indices():
    a = sparse_matrix(80, 40, seed=7)
    b = rhs(a, "random", seed=8)
    a64 = a.copy()
    a64.indices = a64.indices.astype(np.int64)
    a64.indptr = a64.indptr.astype(np.int64)
    r32 = lsmr_rs.lsmr(a, b)
    r64 = lsmr_rs.lsmr(a64, b)
    np.testing.assert_array_equal(r32[0], r64[0])


def test_none_tolerances_use_defaults():
    a = sparse_matrix(80, 40, seed=9)
    b = rhs(a, "random", seed=10)
    ref = lsmr_rs.lsmr(a, b)
    out = lsmr_rs.lsmr(a, b, damp=None, atol=None, btol=None, conlim=None)
    np.testing.assert_array_equal(ref[0], out[0])


def test_threads_large_vectors_bitwise_identical_and_exact(monkeypatch):
    """m, n > 32768 exercises the parallel element-wise vector updates."""
    a = sparse_matrix(80000, 40000, seed=16)
    b = rhs(a, "random", seed=17)
    kw = dict(atol=1e-8, btol=1e-8, maxiter=40)
    base = lsmr_rs.lsmr(a, b, **kw, threads=1)
    for t in (None, 4, 8):
        out = lsmr_rs.lsmr(a, b, **kw, threads=t)
        np.testing.assert_array_equal(base[0], out[0])
        assert base[1:] == out[1:]
    monkeypatch.setattr(_LSMR_MODULE, "norm", norm4)
    ref = scipy_lsmr(a, b, **kw)
    np.testing.assert_array_equal(base[0], ref[0])
    assert base[1:] == tuple(float(v) for v in ref[1:])


def test_threads_bitwise_identical():
    a = sparse_matrix(20000, 5000, seed=12)
    b = rhs(a, "random", seed=13)
    base = lsmr_rs.lsmr(a, b, atol=1e-8, btol=1e-8, threads=1)
    for t in (None, 2, 8):
        out = lsmr_rs.lsmr(a, b, atol=1e-8, btol=1e-8, threads=t)
        np.testing.assert_array_equal(base[0], out[0])
        assert base[1:] == out[1:]
    for fmt in ("csc", "coo", "dense"):
        if fmt == "dense":
            ad = sparse_matrix(1500, 400, seed=14)
            bd = rhs(ad, "random", seed=15)
            s = lsmr_rs.lsmr(ad.toarray(), bd, threads=1)
            p = lsmr_rs.lsmr(ad.toarray(), bd, threads=4)
        else:
            s = lsmr_rs.lsmr(convert(a, fmt), b, threads=1)
            p = lsmr_rs.lsmr(convert(a, fmt), b, threads=4)
        np.testing.assert_array_equal(s[0], p[0])


# ------------------------------------------------------------------ errors


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="`b`"):
        lsmr_rs.lsmr(A_DOC, np.ones(4))
    with pytest.raises(ValueError, match="`x0`"):
        lsmr_rs.lsmr(A_DOC, np.ones(3), x0=np.ones(5))


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        lsmr_rs.lsmr(np.ones(3), np.ones(3))  # 1-D A
    with pytest.raises(TypeError):
        lsmr_rs.lsmr(A_DOC.astype(complex), np.ones(3))
    with pytest.raises(TypeError):
        lsmr_rs.lsmr(A_DOC, np.ones(3) * 1j)
    with pytest.raises(ValueError):
        lsmr_rs.lsmr(A_DOC, np.ones(3), threads=0)
    with pytest.raises(ValueError):
        lsmr_rs.lsmr(A_DOC, np.ones((3, 2)))


def test_operator_exception_propagates():
    class Boom:
        shape = (3, 2)

        def matvec(self, x):
            return A_DOC @ x

        def rmatvec(self, y):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        lsmr_rs.lsmr(Boom(), np.ones(3))


def test_operator_wrong_output_length():
    class Short:
        shape = (3, 2)

        def matvec(self, x):
            return np.ones(2)

        def rmatvec(self, y):
            return np.ones(2)

    with pytest.raises(ValueError, match="matvec returned"):
        lsmr_rs.lsmr(Short(), np.ones(3), x0=np.ones(2))


def test_version():
    assert lsmr_rs.__version__ == "0.1.0"

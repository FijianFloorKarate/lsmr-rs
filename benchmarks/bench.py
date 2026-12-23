"""Benchmark lsmr_rs.lsmr against scipy.sparse.linalg.lsmr.

Synthetic sparse CSR least-squares problems (m > n, ~8 nonzeros per row plus
a diagonal so A has full column rank), inconsistent right-hand side,
``atol = btol = 1e-8``. Two families: unscaled (fast convergence, so setup
cost matters) and column-scaled with cond ~ 1e3 (hundreds of iterations, so
per-iteration speed dominates).

Usage:  python benchmarks/bench.py [--quick] [--json results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr as scipy_lsmr

import lsmr_rs

SIZES = [(5_000, 2_000), (50_000, 10_000), (200_000, 50_000)]
NNZ_PER_ROW = 8
TOL = dict(atol=1e-8, btol=1e-8)


def make_problem(m, n, cond=1.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(m), NNZ_PER_ROW)
    cols = rng.integers(0, n, size=m * NNZ_PER_ROW)
    vals = rng.standard_normal(m * NNZ_PER_ROW)
    diag = np.arange(n)
    rows = np.concatenate([rows, diag])
    cols = np.concatenate([cols, diag])
    vals = np.concatenate([vals, np.full(n, 4.0)])
    if cond > 1.0:
        # Column scaling spanning `cond` -> many more LSMR iterations.
        vals = vals * np.logspace(0.0, -np.log10(cond), n)[cols]
    a = sp.csr_matrix((vals, (rows, cols)), shape=(m, n))
    a.sum_duplicates()
    b = rng.standard_normal(m)
    return a, b


def best_of(fn, repeats):
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only the smallest size")
    ap.add_argument("--json", help="write results to this JSON file")
    args = ap.parse_args()

    ncpu = os.cpu_count() or 1
    print(f"CPU: {cpu_name()} ({ncpu} logical CPUs), {platform.system()} {platform.release()}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"lsmr_rs {lsmr_rs.__version__}")
    print(f"Problem: CSR, {NNZ_PER_ROW} nnz/row + diagonal, atol=btol=1e-8, default maxiter\n")

    header = (f"{'problem':>26} {'nnz':>10} {'itn sp/rs':>11} {'scipy [s]':>10} "
              f"{'rs 1T [s]':>10} {'rs {}T [s]'.format(ncpu):>10} {'1T speedup':>10} "
              f"{'{}T speedup'.format(ncpu):>11} {'rel dx':>8}")
    print(header)
    print("-" * len(header))
    results = []
    sizes = SIZES[:1] if args.quick else SIZES
    for cond in (1.0, 1e3):
        for m, n in sizes:
            a, b = make_problem(m, n, cond=cond)
            repeats = 5 if m <= 10_000 else (3 if m <= 50_000 else 2)
            t_sp, ref = best_of(lambda: scipy_lsmr(a, b, **TOL), repeats)
            t_r1, o1 = best_of(lambda: lsmr_rs.lsmr(a, b, **TOL, threads=1), repeats)
            t_rp, op = best_of(lambda: lsmr_rs.lsmr(a, b, **TOL, threads=ncpu), repeats)
            assert np.array_equal(o1[0], op[0]), "parallel result must equal serial bitwise"
            assert ref[1] == o1[1], (ref[1], o1[1])
            dx = float(np.max(np.abs(ref[0] - o1[0])) / np.max(np.abs(ref[0])))
            label = f"{m:,} x {n:,}" + ("" if cond == 1.0 else f" cond~{cond:.0e}")
            row = dict(problem=label, m=m, n=n, cond=cond, nnz=int(a.nnz),
                       itn_scipy=int(ref[2]), itn_rs=int(o1[2]), istop=int(ref[1]),
                       scipy_s=t_sp, rs_serial_s=t_r1, rs_parallel_s=t_rp, threads=ncpu,
                       speedup_serial=t_sp / t_r1, speedup_parallel=t_sp / t_rp, max_rel_dx=dx)
            results.append(row)
            print(f"{label:>26} {a.nnz:>10,} {f'{ref[2]}/{o1[2]}':>11} {t_sp:>10.3f} "
                  f"{t_r1:>10.3f} {t_rp:>10.3f} {t_sp / t_r1:>9.2f}x {t_sp / t_rp:>10.2f}x {dx:>8.1e}")

    if args.json:
        meta = dict(cpu=cpu_name(), ncpu=ncpu, os=f"{platform.system()} {platform.release()}",
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
        with open(args.json, "w") as f:
            json.dump(dict(meta=meta, results=results), f, indent=2)


if __name__ == "__main__":
    main()

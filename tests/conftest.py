"""Collects per-case parity statistics and prints a summary table."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

RECORDS: list = []


def pytest_terminal_summary(terminalreporter):
    import conftest  # the module instance that test_parity.py appended to

    recs = conftest.RECORDS
    if not recs:
        return
    tr = terminalreporter
    tr.section("lsmr_rs vs scipy.sparse.linalg.lsmr parity")
    for mode, title in (("exact", "SciPy with lsmr_rs norm summation order"), ("stock", "stock SciPy")):
        group = [r for r in recs if r["mode"] == mode]
        if not group:
            continue
        tr.write_line(f"--- {title} ---")
        tr.write_line(f"{'case':<34} {'istop':>9} {'itn':>11} {'max|dx|':>10} {'rel dx':>10} {'max rel norm':>12}")
        for r in group:
            tr.write_line(
                f"{r['id']:<34} {r['istop'][0]:>4}/{r['istop'][1]:<4} {r['itn'][0]:>5}/{r['itn'][1]:<5} "
                f"{r['x_abs']:10.2e} {r['x_rel']:10.2e} {r['norm_rel']:10.2e} ({r['worst_norm']})"
            )
        n = len(group)
        istop_ok = sum(r["istop"][0] == r["istop"][1] for r in group)
        itn_ok = sum(r["itn"][0] == r["itn"][1] for r in group)
        bitwise = sum(r["bitwise"] for r in group)
        tr.write_line(
            f"[{mode}] cases: {n}   istop match: {istop_ok}/{n}   itn match: {itn_ok}/{n}   "
            f"bitwise-identical: {bitwise}/{n}"
        )
        tr.write_line(
            f"[{mode}] max |dx|: {max(r['x_abs'] for r in group):.3e}   "
            f"max |dx|/|x|_inf: {max(r['x_rel'] for r in group):.3e}   "
            f"max rel norm diff: {max(r['norm_rel'] for r in group):.3e}"
        )
        if mode == "exact":
            sparse = [r for r in group if "dense" not in r["id"]]
            tr.write_line(
                f"[exact, sparse/operator inputs only] cases: {len(sparse)}   "
                f"bitwise-identical (x, istop, itn, all norms): {sum(r['bitwise'] for r in sparse)}/{len(sparse)}"
            )
        tr.write_line("")

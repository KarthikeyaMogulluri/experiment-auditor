"""Measure the auditor on thousands of simulated experiments where the truth is known.

For every flaw: run N experiments in which the change does NOTHING, and count how often
(a) the analysis as it was done says "ship", and (b) the auditor says "ship". Every one of
those ships is a false win. Then run N clean experiments where the change really helps,
to show the auditor still ships real improvements (it is not just a machine that says no).
Also records how often each check fires on healthy experiments (its false alarm rate).

    python scripts/calibrate.py --runs 2000 --workers 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abaudit.audit import audit  # noqa: E402
from abaudit.sim import FLAWS, WHAT_GOES_WRONG, simulate  # noqa: E402


def one(job: tuple[str, float, int, int]) -> dict:
    flaw, lift, seed, n = job
    exp, plan = simulate(flaw, lift=lift, seed=seed, n=n)
    rep = audit(exp, plan)
    return {"flaw": flaw, "lift": lift, "naive_ship": rep.naive["says_ship"],
            "audit_ship": rep.verdict == "SHIP", "verdict": rep.verdict,
            "fired": [c.name for c in rep.checks if c.status != "PASS"]}


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval for a rate, so small differences are not over-read."""
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    ap.add_argument("--units", type=int, default=50_000)
    ap.add_argument("--lift", type=float, default=0.06, help="true lift for the 'real improvement' runs")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    jobs = [(f, 0.0, s, a.units) for f in FLAWS for s in range(a.runs)]
    jobs += [("clean", a.lift, 10_000_000 + s, a.units) for s in range(a.runs)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(one, jobs, chunksize=20))
    secs = time.time() - t0

    rows = []
    for flaw in FLAWS:
        r = [x for x in results if x["flaw"] == flaw and x["lift"] == 0.0]
        n = len(r)
        k_naive = sum(x["naive_ship"] for x in r)
        k_audit = sum(x["audit_ship"] for x in r)
        rows.append({"flaw": flaw, "what_goes_wrong": WHAT_GOES_WRONG[flaw], "runs": n,
                     "naive_false_ship": k_naive / n, "naive_ci": wilson(k_naive, n),
                     "audit_false_ship": k_audit / n, "audit_ci": wilson(k_audit, n),
                     "verdicts": dict(Counter(x["verdict"] for x in r)),
                     "checks_fired": dict(Counter(c for x in r for c in x["fired"]))})
    real = [x for x in results if x["lift"] > 0]
    power = {"true_lift": a.lift, "runs": len(real),
             "naive_ship": sum(x["naive_ship"] for x in real) / len(real),
             "audit_ship": sum(x["audit_ship"] for x in real) / len(real),
             "naive_ci": wilson(sum(x["naive_ship"] for x in real), len(real)),
             "audit_ci": wilson(sum(x["audit_ship"] for x in real), len(real))}
    clean = next(r for r in rows if r["flaw"] == "clean")
    false_alarms = {c: k / clean["runs"] for c, k in clean["checks_fired"].items()}

    out = {"experiments": len(results), "units_per_experiment": a.units, "seconds": round(secs, 1),
           "null_runs": rows, "real_improvement": power, "false_alarms_on_healthy_tests": false_alarms}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "calibration.json").write_text(json.dumps(out, indent=2))

    lines = ["# Calibration", "",
             f"{len(results):,} simulated experiments, {a.units:,} users each, run in {secs / 60:.1f} minutes.",
             "", "## When the change does nothing: how often is it shipped anyway?", "",
             "| Flaw | What goes wrong | Analysis as done ships | Auditor ships |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['flaw']} | {r['what_goes_wrong']} | {r['naive_false_ship']:.1%} "
                     f"({r['naive_ci'][0]:.1%}-{r['naive_ci'][1]:.1%}) | {r['audit_false_ship']:.1%} "
                     f"({r['audit_ci'][0]:.1%}-{r['audit_ci'][1]:.1%}) |")
    lines += ["", f"## When the change really helps (+{a.lift:.0%}): is it still shipped?", "",
              f"Analysis as done: {power['naive_ship']:.1%}; auditor: {power['audit_ship']:.1%} "
              f"(over {power['runs']:,} experiments).", "",
              "## False alarms on healthy experiments", ""]
    lines += [f"- {c}: {v:.2%}" for c, v in sorted(false_alarms.items())] or ["- none fired"]
    lines += ["", "Numbers in brackets are 95% intervals."]
    (ROOT / "docs" / "CALIBRATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

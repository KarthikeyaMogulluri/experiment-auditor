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


def one(job: tuple[str, float, int, int, bool]) -> dict:
    flaw, lift, seed, n, with_pre = job
    exp, plan = simulate(flaw, lift=lift, seed=seed, n=n, with_pre=with_pre)
    rep = audit(exp, plan)
    return {"flaw": flaw, "lift": lift, "pre": with_pre, "naive_ship": rep.naive["says_ship"],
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

    # every flaw gets its own seeds, so no two rows share simulated data; every row is run
    # with and without a pre-test column, because that column also helps the auditor
    jobs = [(f, 0.0, (i + 1) * 1_000_000 + s, a.units, pre) for i, f in enumerate(FLAWS)
            for s in range(a.runs) for pre in (True, False)]
    jobs += [("clean", a.lift, 90_000_000 + s, a.units, pre) for s in range(a.runs) for pre in (True, False)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(one, jobs, chunksize=20))
    secs = time.time() - t0

    def rates(rs: list[dict]) -> dict:
        n = len(rs)
        kn, ka = sum(x["naive_ship"] for x in rs), sum(x["audit_ship"] for x in rs)
        return {"runs": n, "naive": kn / n, "naive_ci": wilson(kn, n), "audit": ka / n,
                "audit_ci": wilson(ka, n), "verdicts": dict(Counter(x["verdict"] for x in rs)),
                "checks_fired": dict(Counter(c for x in rs for c in x["fired"]))}

    rows = []
    for flaw in FLAWS:
        rows.append({"flaw": flaw, "what_goes_wrong": WHAT_GOES_WRONG[flaw],
                     "with_pre": rates([x for x in results if x["flaw"] == flaw and x["lift"] == 0 and x["pre"]]),
                     "without_pre": rates([x for x in results if x["flaw"] == flaw and x["lift"] == 0 and not x["pre"]])})
    power = {"true_lift": a.lift,
             "with_pre": rates([x for x in results if x["lift"] > 0 and x["pre"]]),
             "without_pre": rates([x for x in results if x["lift"] > 0 and not x["pre"]])}
    clean = next(r for r in rows if r["flaw"] == "clean")
    false_alarms = {k: {c: v / clean[k]["runs"] for c, v in clean[k]["checks_fired"].items()}
                    for k in ("with_pre", "without_pre")}

    out = {"experiments": len(results), "units_per_experiment": a.units, "seconds": round(secs, 1),
           "null_runs": rows, "real_improvement": power, "false_alarms_on_healthy_tests": false_alarms}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "calibration.json").write_text(json.dumps(out, indent=2))

    def cell(r: dict, key: str) -> str:
        lo, hi = r[key + "_ci"]
        return f"{r[key]:.1%} ({lo:.1%}-{hi:.1%})"

    lines = ["# Calibration", "",
             f"{len(results):,} simulated experiments, {a.units:,} users each, run in {secs / 60:.1f} minutes. "
             f"Every row has its own random seeds and {a.runs:,} experiments with a pre-test column plus "
             f"{a.runs:,} without one (the pre-test column also helps the auditor, so both are shown).",
             "", "## When the change does nothing: how often is it shipped anyway?", "",
             "One-sided, a fair test ships about 2.5% of changes that do nothing.", "",
             "| Flaw | What goes wrong | Analysis as done ships | Auditor ships (pre-test data) | Auditor ships (no pre-test data) |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['flaw']} | {r['what_goes_wrong']} | {cell(r['without_pre'], 'naive')} | "
                     f"{cell(r['with_pre'], 'audit')} | {cell(r['without_pre'], 'audit')} |")
    lines += ["",
              "Notes. 'Analysis as done' never uses the pre-test column, so its rate is shown once. For "
              "many_metrics and both row_analysis rows the data are healthy and the mistake is in the analysis, "
              "so the auditor (which redoes the analysis) is expected to match the clean row. In the crossover "
              "row users in both groups are simulated as harmless: it is a data-quality alarm, not a false-win "
              "generator, and the auditor's low rate comes from marking those experiments invalid (more than 1% "
              "crossed).",
              "", f"## When the change really helps (+{a.lift:.0%}): is it still shipped?", "",
              f"Analysis as done: {power['without_pre']['naive']:.1%}. Auditor: {power['with_pre']['audit']:.1%} "
              f"with pre-test data, {power['without_pre']['audit']:.1%} without "
              f"({power['with_pre']['runs']:,} experiments each).", "",
              "## How often each check fires on healthy experiments (no flaw, no effect)", ""]
    for k, label in (("with_pre", "with pre-test data"), ("without_pre", "without pre-test data")):
        fa = false_alarms[k]
        lines.append(f"- {label}: " + (", ".join(f"{c} {v:.2%}" for c, v in sorted(fa.items())) or "none fired"))
    lines += ["", "Numbers in brackets are 95% intervals."]
    (ROOT / "docs" / "CALIBRATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

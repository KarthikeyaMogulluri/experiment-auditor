# experiment-auditor

"The A/B test says the change won. Can we believe it?"

This tool takes an experiment's raw data and the plan written before it started, checks it for the classic ways A/B results lie, re-does the analysis the right way, and gives a verdict in plain English. Its claims are measured on thousands of simulated experiments where the true answer is known.

## What it catches

| Mistake | What goes wrong | How it is caught |
|---|---|---|
| Groups not the planned size | A bug, filter or redirect removed users from one group, so the groups are no longer comparable | Chi-square against the plan, including a planned ramp schedule |
| Groups differed before the test | Assignment steered heavy users to one side, even though the split looks 50/50 | Test on a pre-experiment value |
| Users in both groups | Cleared cookies; assignment not sticky | Counted and excluded |
| Split changed over time | A ramp-up mixes days with different shares, which can invent an effect (Simpson's paradox) | Compare day by day, then combine |
| Peeking | Checking every day and stopping at the first "win" | Always-valid p-value (mSPRT) |
| Many metrics | Testing 20 metrics and reporting the best | Holm correction; only the pre-registered metric decides |
| Wrong level of analysis | Users randomised, but each session treated as independent | Cluster (per-user) standard error |
| A few extreme users | Test accounts or bulk buyers make the result | Cap at the 99.9th percentile and re-test |
| Too small to tell | "Not significant" read as "no effect" | Minimum detectable effect against the plan's smallest interesting change |

Checks on the setup fire at p < 0.001, so they rarely cry wolf. The final analysis is per user, with CUPED (adjusting for each user's pre-test behaviour) when a pre-test value exists, and day-by-day comparison and always-valid p-values when needed. Every choice is printed in the report.

**Verdicts:** SHIP · HARMFUL · DO_NOT_SHIP (driven by a few extreme users) · INCONCLUSIVE (too small to tell) · NO_MEANINGFUL_EFFECT · INVALID (the experiment itself is broken).

## Does it work? Measured on simulated experiments

CALIBRATION_PENDING

## Try it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m abaudit simulate --flaw whales --out out/whales      # a test with a hidden flaw
.venv/Scripts/python -m abaudit audit --assignments out/whales/assignments.parquet \
    --observations out/whales/observations.parquet --plan out/whales/plan.json --out out/whales/report.md
.venv/Scripts/python -m pytest -q                                            # 19 tests
.venv/Scripts/python scripts/calibrate.py --runs 2000 --workers 6           # the measurement above
```

**Your own data:** `assignments` (CSV or Parquet: `unit_id`, `variant` as control/treatment, `day`, optional `pre_value`) and `observations` (`unit_id`, `day`, one column per metric). The plan is a small JSON file; see `examples/plan.json`. Record honestly how many times results were viewed (`looks`) and which metrics were examined (`metrics_examined`), because the auditor can only check what it is told.

File paths are passed to DuckDB as parameters, never pasted into SQL. There is a test with a file named `obs'); DROP TABLE x; --.parquet`.

## Layout

```
abaudit/stats.py     Welch, stratified difference, CUPED, SRM, mSPRT, Holm, MDE: small and checked against scipy
abaudit/audit.py     the checks, the verdict, the markdown report
abaudit/sim.py       simulated experiments with one injected flaw each, and what a naive analyst would do
abaudit/data.py      plan and data loading
scripts/calibrate.py thousands of simulated experiments; writes docs/CALIBRATION.md and calibration.json
docs/DESIGN.md       every check, its threshold and why
```

## Limits

- Two groups only (one control, one treatment).
- Compares means of per-user totals. Ratio metrics are used only in the level-of-analysis check.
- It can only audit what the plan records. If nobody wrote down how often results were viewed, peeking cannot be detected.
- The calibration proves the checks behave as designed **on the flaws simulated**. Real experiments can fail in ways not listed here.
- The always-valid p-value is tuned by the plan's smallest interesting effect. A badly chosen value costs power, not validity.

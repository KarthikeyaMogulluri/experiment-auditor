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
| A few extreme users | Test accounts or bulk buyers make the result, in either group | Leave out units far above the rest, cap the rest, re-test both ways |
| Missing data | Logging broke in one group, so blanks would become 0s | Blanks stay missing; uneven missing rates mark the test invalid |
| Too small to tell | "Not significant" read as "no effect" | "No effect" only when the interval rules out the plan's smallest interesting change |

Checks on the setup fire at p < 0.001, so they rarely cry wolf (measured below: 0.1-0.15% each on healthy experiments; the extreme-units check 0.7-0.8%). The final analysis is per user, with CUPED (adjusting for each user's pre-test behaviour) when a pre-test value exists, and day-by-day comparison and always-valid p-values when needed. Every choice is printed in the report.

**Verdicts:** SHIP · HARMFUL · DO_NOT_SHIP (the conclusion depends on a few extreme users) · INCONCLUSIVE (too small to tell) · NO_MEANINGFUL_EFFECT (the interval rules out a meaningful change) · INVALID (the experiment itself is broken) · INSUFFICIENT_DATA (empty groups, no measurable spread).

## Does it work? Measured on simulated experiments

Every number below is from `docs/CALIBRATION.md`: **48,000 simulated experiments**, 50,000 users each, where the truth is known. Each row has its own random seeds, and 2,000 experiments with a pre-test column plus 2,000 without one.

**When the change does nothing, how often is it shipped anyway?** (a fair one-sided test: about 2.5%)

| Flaw | Analysis as done | Auditor, with pre-test data | Auditor, without |
|---|---|---|---|
| none (healthy test) | 2.6% | 2.6% | 2.4% |
| a bug drops users from one group | 74.5% | **0.0%** | **0.0%** |
| the same bug, milder | 15.4% | 1.1% | 6.5% |
| checking daily, stopping at the first win | 10.1% | 1.5% | 1.9% |
| reporting the best of 20 metrics | 15.7% | 2.7% | 2.7% |
| per-session analysis (typical users) | 3.2% | 2.2% | 2.5% |
| per-session analysis (heavy users, ~7 visits) | 7.9% | 2.4% | 2.4% |
| 6 test accounts with huge purchases | 100% | **2.7%** | 3.2% |
| heavy users steered to treatment, split still 50/50 | 99.3% | **0.0%** | 99.2% |
| ramp-up 10% then 50% | 100% | 1.9% | 1.5% |
| users in both groups (harmless here; marked invalid) | 1.2% | 0.0% | 0.0% |

**When the change really helps (+6%):** analysis as done ships 87.1%; the auditor ships 89.4% with pre-test data and 86.7% without. It is not a machine that says no.

**What this does not show:**
- Without pre-test data, a biased assignment that keeps the 50/50 split is invisible (99.2%). Record a pre-test value.
- A mild traffic bug stays under the strict sample-ratio threshold 6.5% of the time without pre-test data.
- Per-session analysis only matters when users differ a lot; with typical simulated users it barely changes anything.
- These are the flaws simulated. Real experiments can fail in other ways.

**How it was checked:** an outside review (a separate AI reviewer with no access to the build reasoning) found 7 problems in an earlier version, including blank cells silently read as 0 (a false SHIP) and a whale cap that stopped working once outliers passed 0.1% of users. All are fixed with tests; 11 of the 12 new tests fail on the earlier code (the twelfth is a reference check against scipy).

## Try it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m abaudit simulate --flaw whales --out out/whales      # a test with a hidden flaw
.venv/Scripts/python -m abaudit audit --assignments out/whales/assignments.parquet \
    --observations out/whales/observations.parquet --plan out/whales/plan.json --out out/whales/report.md
.venv/Scripts/python -m pytest -q                                            # 32 tests
.venv/Scripts/python scripts/calibrate.py --runs 2000 --workers 6           # the measurement above
```

**Your own data:** `assignments` (CSV or Parquet: `unit_id`, `variant` as control/treatment, `day`, optional `pre_value`) and `observations` (`unit_id`, `day`, one column per metric). The plan is a small JSON file; see `examples/plan.json`. Record honestly how many times results were viewed (`looks`) and which metrics were examined (`metrics_examined`), because the auditor can only check what it is told.

File paths are passed to DuckDB as parameters, never pasted into SQL. There is a test with a file named `obs'); DROP TABLE x; --.parquet`.

## Layout

```
abaudit/stats.py     Welch, stratified difference, CUPED, SRM, mSPRT and its confidence interval, Holm, MDE (Welch and SRM checked against scipy, Holm against its definition, the interval against the p-value)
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

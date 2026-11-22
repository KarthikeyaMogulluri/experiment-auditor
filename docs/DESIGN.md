# Design: what the auditor checks and why

## The question it answers

"This A/B test says the change won. Can we believe it?" Most false wins in practice come from a short list of mistakes, none of which a plain t-test notices. The auditor takes the raw data and the plan, checks each mistake, re-does the analysis the right way, and says one of:

| Verdict | Meaning |
|---|---|
| SHIP | Significant improvement on the pre-registered metric, analysed correctly, and it survives every check |
| HARMFUL | Significant drop |
| DO_NOT_SHIP | Significant only because of a few extreme units |
| INCONCLUSIVE | Not significant, and the test was too small to see an effect the plan cares about |
| NO_MEANINGFUL_EFFECT | Not significant, and the test was big enough that a meaningful effect is unlikely |
| INVALID | The experiment itself is broken; no conclusion can be drawn |

## The checks

| Check | The mistake | How it is tested | When it fires |
|---|---|---|---|
| Sample ratio | Groups are not the size the plan said (a bug, filter or redirect removed units unevenly) | Chi-square of the arm counts against the plan, including a planned ramp schedule | p < 0.001 → INVALID |
| Groups alike before the test | Assignment was not random (heavy users steered to one arm) even though the split looks 50/50 | Welch test on a pre-experiment value | p < 0.001 → INVALID |
| Units in both groups | Assignment not sticky (cookies cleared) | Count units with both variants; they are excluded | > 1% → INVALID; any → WARN |
| Events with no assignment | Logging join broken | Count rows whose unit was never assigned | > 0.1% → WARN |
| Split stayed the same | The treatment share changed over time (ramp-up). A pooled average then mixes days with different shares and can invent an effect (Simpson's paradox) | Chi-square of variant × day | p < 0.001 → compare day by day, then combine |
| Looked at repeatedly | Checking every day and stopping at the first "win" multiplies false wins (in this tool's calibration, 13 daily looks took the false-ship rate from about 2% to 10.8%) | Always-valid p-value (mSPRT) over every look | WARN; FAIL if the plain p says win and the valid one does not |
| Many metrics | Looking at 20 metrics and reporting the best one | Holm-Bonferroni across all examined metrics; only the pre-registered primary decides | FAIL if a non-primary "win" does not survive the correction |
| Level of analysis | Users were randomised but the test treats each session as independent, overstating the evidence | Same per-session average with a cluster (per-user) standard error, delta method | FAIL if the conclusion only holds under the naive error |
| Extreme units | A few test accounts or bulk buyers make the result | Cap each unit at the 99.9th percentile and re-test | FAIL if significance or sign flips; WARN if the effect halves |
| Power | "Not significant" read as "no effect" | Minimum detectable effect from the observed error | INCONCLUSIVE when it is above the plan's smallest interesting effect |

Setup checks use p < 0.001 rather than 0.05 because they run on every experiment, and a check that cries wolf 5% of the time stops being read.

## The analysis it trusts

Per randomised unit; CUPED (pre-period adjustment) when a pre-experiment value exists and the groups were alike before the test; compared day by day when the split changed; always-valid p when results were viewed more than once. Every choice is printed in the report's "Method" line.

## How it is proven

`scripts/calibrate.py` simulates thousands of experiments where the change does nothing, each with one flaw injected, plus thousands where the change truly helps. For each it records whether the analysis as it was done shipped, and whether the auditor shipped. Results are in `docs/CALIBRATION.md` and `docs/calibration.json`, with 95% intervals.

The simulated users differ a lot from each other (log-normal activity), visit several times, and have a pre-test history that partly predicts them. That is what makes per-session analysis and outliers dangerous, and what makes CUPED useful.

## Known limits

- Two arms only (one control, one treatment).
- Means of per-unit sums. Ratio metrics (revenue per session as the primary) are only used in the level-of-analysis check.
- The always-valid p-value is tuned by the plan's smallest interesting effect; a badly chosen value costs power, not validity.
- It can only audit what it is told. If the plan does not record how many times results were viewed or which metrics were examined, those checks cannot fire.
- Simulated data proves the checks behave as designed on the flaws simulated. Real experiments can fail in ways not listed here.

# Calibration

48,000 simulated experiments, 50,000 users each, run in 82.6 minutes. Every row has its own random seeds and 2,000 experiments with a pre-test column plus 2,000 without one (the pre-test column also helps the auditor, so both are shown).

## When the change does nothing: how often is it shipped anyway?

One-sided, a fair test ships about 2.5% of changes that do nothing.

| Flaw | What goes wrong | Analysis as done ships | Auditor ships (pre-test data) | Auditor ships (no pre-test data) |
|---|---|---|---|---|
| clean | nothing: a healthy experiment, analysed per user at the planned end | 2.6% (2.0%-3.4%) | 2.6% (2.0%-3.4%) | 2.4% (1.8%-3.2%) |
| srm | a bug drops a quarter of the low-activity users from treatment only | 74.5% (72.5%-76.4%) | 0.0% (0.0%-0.2%) | 0.0% (0.0%-0.2%) |
| srm_mild | the same bug, milder: a tenth of the low-activity users dropped from treatment | 15.4% (13.9%-17.0%) | 1.1% (0.8%-1.7%) | 6.5% (5.5%-7.6%) |
| peeking | the analyst checks every day and stops at the first significant win | 10.1% (8.9%-11.5%) | 1.5% (1.0%-2.1%) | 1.9% (1.4%-2.7%) |
| many_metrics | 20 metrics are examined and whichever looks best is reported | 15.7% (14.2%-17.4%) | 2.7% (2.1%-3.5%) | 2.7% (2.1%-3.5%) |
| row_analysis | users are randomised but the test is run per session | 3.2% (2.5%-4.1%) | 2.2% (1.7%-3.0%) | 2.5% (1.9%-3.3%) |
| row_analysis_heavy | the same, on a site where users differ a lot and visit often (about 7 sessions each) | 7.9% (6.8%-9.2%) | 2.4% (1.8%-3.1%) | 2.4% (1.8%-3.1%) |
| whales | 6 test accounts with huge purchases land in treatment | 100.0% (99.8%-100.0%) | 2.7% (2.1%-3.5%) | 3.2% (2.5%-4.1%) |
| pre_imbalance | assignment leans heavy users towards treatment (split still looks 50/50) | 99.3% (98.8%-99.6%) | 0.0% (0.0%-0.2%) | 99.2% (98.7%-99.5%) |
| ramp | treatment gets 10% of traffic for 3 quiet launch days, then 50% | 100.0% (99.8%-100.0%) | 1.9% (1.4%-2.7%) | 1.5% (1.0%-2.1%) |
| crossover | 8% of users clear cookies and are logged in both groups | 1.2% (0.8%-1.8%) | 0.0% (0.0%-0.2%) | 0.0% (0.0%-0.2%) |

Notes. 'Analysis as done' never uses the pre-test column, so its rate is shown once. For many_metrics and both row_analysis rows the data are healthy and the mistake is in the analysis, so the auditor (which redoes the analysis) is expected to match the clean row. In the crossover row users in both groups are simulated as harmless: it is a data-quality alarm, not a false-win generator, and the auditor's low rate comes from marking those experiments invalid (more than 1% crossed).

## When the change really helps (+6%): is it still shipped?

Analysis as done: 87.1%. Auditor: 89.4% with pre-test data, 86.7% without (2,000 experiments each).

## How often each check fires on healthy experiments (no flaw, no effect)

- with pre-test data: groups were alike before the test 0.15%, result not driven by a few extreme units 0.70%, split stayed the same over time 0.10%
- without pre-test data: result not driven by a few extreme units 0.80%, split stayed the same over time 0.10%

Numbers in brackets are 95% intervals.

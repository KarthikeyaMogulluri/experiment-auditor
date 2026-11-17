# Calibration

100 simulated experiments, 20,000 users each, run in 0.1 minutes.

## When the change does nothing: how often is it shipped anyway?

| Flaw | What goes wrong | Analysis as done ships | Auditor ships |
|---|---|---|---|
| clean | nothing: a healthy experiment, analysed per user at the planned end | 0.0% (0.0%-27.8%) | 0.0% (0.0%-27.8%) |
| srm | a bug drops a quarter of the low-activity users from treatment only | 40.0% (16.8%-68.7%) | 0.0% (0.0%-27.8%) |
| peeking | the analyst checks every day and stops at the first significant win | 20.0% (5.7%-51.0%) | 10.0% (1.8%-40.4%) |
| many_metrics | 20 metrics are examined and whichever looks best is reported | 10.0% (1.8%-40.4%) | 0.0% (0.0%-27.8%) |
| row_analysis | users are randomised but the test is run per session | 0.0% (0.0%-27.8%) | 0.0% (0.0%-27.8%) |
| whales | 6 test accounts with huge purchases land in treatment | 100.0% (72.2%-100.0%) | 0.0% (0.0%-27.8%) |
| pre_imbalance | assignment leans heavy users towards treatment (split still looks 50/50) | 60.0% (31.3%-83.2%) | 0.0% (0.0%-27.8%) |
| ramp | treatment gets 10% of traffic for 3 quiet launch days, then 50% | 90.0% (59.6%-98.2%) | 0.0% (0.0%-27.8%) |
| crossover | 8% of users clear cookies and are logged in both groups | 10.0% (1.8%-40.4%) | 0.0% (0.0%-27.8%) |

## When the change really helps (+6%): is it still shipped?

Analysis as done: 60.0%; auditor: 70.0% (over 10 experiments).

## False alarms on healthy experiments

- none fired

Numbers in brackets are 95% intervals.

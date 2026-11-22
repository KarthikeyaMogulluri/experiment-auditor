"""Simulated experiments where the true effect is known, each with one classic flaw.

Every simulated experiment also records what a typical analyst would have done with it
(looked every day and stopped at the first win, picked the best of 20 metrics, ...), so
the calibration can count how often that analysis ships a change that does nothing.

The users differ from each other (some buy far more than others), visit several times,
and have a pre-test spending history that partly predicts how they behave, as real
users do. That is what makes per-session analysis and outliers dangerous, and what makes
CUPED useful.
"""
from __future__ import annotations

import numpy as np

from . import stats as st
from .data import Experiment, Plan

FLAWS = ["clean", "srm", "srm_mild", "peeking", "many_metrics", "row_analysis", "row_analysis_heavy", "whales", "pre_imbalance",
         "ramp", "crossover"]

WHAT_GOES_WRONG = {
    "clean": "nothing: a healthy experiment, analysed per user at the planned end",
    "srm": "a bug drops a quarter of the low-activity users from treatment only",
    "srm_mild": "the same bug, milder: a tenth of the low-activity users dropped from treatment",
    "peeking": "the analyst checks every day and stops at the first significant win",
    "many_metrics": "20 metrics are examined and whichever looks best is reported",
    "row_analysis": "users are randomised but the test is run per session",
    "row_analysis_heavy": "the same, on a site where users differ a lot and visit often (about 7 sessions each)",
    "whales": "6 test accounts with huge purchases land in treatment",
    "pre_imbalance": "assignment leans heavy users towards treatment (split still looks 50/50)",
    "ramp": "treatment gets 10% of traffic for 3 quiet launch days, then 50%",
    "crossover": "8% of users clear cookies and are logged in both groups",
}


def simulate(flaw: str = "clean", lift: float = 0.0, n: int = 50_000, days: int = 14,
             seed: int = 0, base_rate: float = 0.08, extra_metrics: int = 19, with_pre: bool = True) -> tuple[Experiment, Plan]:
    if flaw not in FLAWS:
        raise ValueError(f"unknown flaw {flaw!r}; choose from {FLAWS}")
    rng = np.random.default_rng(seed)
    heavy = flaw == "row_analysis_heavy"  # users differ more and visit more: rows from one user move together
    activity = rng.lognormal(0.0, 1.0 if heavy else 0.7, n)
    activity /= activity.mean()
    pre = rng.gamma(8.0, 5.0 * activity)                  # last month's spend, partly predictive
    day = rng.integers(0, days, n)

    p_treat = np.full(n, 0.5)
    if flaw == "pre_imbalance":
        z = (np.log(activity) - np.log(activity).mean()) / np.log(activity).std()
        p_treat = 0.5 + 0.05 * np.tanh(z)
    if flaw == "ramp":
        p_treat = np.where(day < 3, 0.1, 0.5)
    treat = rng.random(n) < p_treat

    keep = np.ones(n, bool)
    if flaw in ("srm", "srm_mild"):
        low = activity < np.quantile(activity, 0.3)
        keep &= ~(treat & low & (rng.random(n) < (0.25 if flaw == "srm" else 0.10)))
    day_effect = np.where(day < 3, 0.6, 1.0) if flaw == "ramp" else np.ones(n)

    # sessions: 1 + Poisson(2), each within 3 days of assignment
    k = 1 + rng.poisson(6.0 if heavy else 2.0, n)
    row_unit = np.repeat(np.arange(n), k)
    row_day = np.minimum(day[row_unit] + rng.integers(0, 3, len(row_unit)), days - 1)
    q = np.clip(base_rate * activity * day_effect * (1 + lift * treat), 0, 0.9)
    converted = (rng.random(len(row_unit)) < q[row_unit]).astype(float)
    revenue = converted * rng.lognormal(np.log(30.0), 0.8, len(row_unit)) * np.sqrt(activity[row_unit])
    metrics = {"conversions": converted, "revenue": revenue}
    for j in range(extra_metrics):  # other things people look at; the change affects none of them
        metrics[f"metric_{j + 1:02d}"] = rng.normal(activity[row_unit], 1.0)

    unit_id = np.arange(n, dtype=np.int64) + 1
    a_unit, a_var, a_day, a_pre = unit_id, treat.astype(np.int8), day, pre
    if flaw == "whales":
        idx = rng.choice(np.flatnonzero(treat & keep), size=6, replace=False)
        row_unit = np.r_[row_unit, idx]
        row_day = np.r_[row_day, day[idx]]
        for m in metrics:
            metrics[m] = np.r_[metrics[m], np.zeros(6)]
        metrics["revenue"][-6:] = 60_000.0
        metrics["conversions"][-6:] = 1.0
    if flaw == "crossover":
        both = rng.random(n) < 0.08
        a_unit = np.r_[unit_id, unit_id[both]]
        a_var = np.r_[a_var, 1 - a_var[both]]
        a_day = np.r_[day, day[both]]
        a_pre = np.r_[pre, pre[both]]

    keep_rows = keep[row_unit]
    a_keep = np.r_[keep, np.ones(len(a_unit) - n, bool)]  # extra crossover rows are never dropped
    exp = Experiment(
        unit_id=a_unit[a_keep], variant=a_var[a_keep], day=a_day[a_keep],
        pre=a_pre[a_keep] if with_pre else None,
        obs_unit=unit_id[row_unit][keep_rows], obs_day=row_day[keep_rows],
        metrics={m: v[keep_rows] for m, v in metrics.items()})

    primary = "revenue" if flaw == "whales" else "conversions"
    plan = Plan(primary_metric=primary, planned_days=days, looks=[days - 1],
                min_effect_rel=0.05, metrics_examined=[primary])

    if flaw == "ramp":  # the ramp was planned and written down; the split change itself is not the bug
        plan.planned_treat_share = {"0": 0.1, "3": 0.5}
    if flaw in ("row_analysis", "row_analysis_heavy"):
        plan.analysis_unit = "row"
    if flaw == "peeking":
        plan.looks = _first_win_day(exp, primary, days)
    if flaw == "many_metrics":
        plan.metrics_examined = list(metrics)
        plan.reported_metric = _best_metric(exp, list(metrics), primary)
    return exp, plan


def _per_unit(exp: Experiment, metric: str, upto: int):
    ids, inv = np.unique(exp.unit_id, return_inverse=True)
    var = np.zeros(len(ids), np.int8)
    var[inv] = exp.variant
    dayu = np.zeros(len(ids), np.int64)
    dayu[inv] = exp.day
    pos = np.searchsorted(ids, exp.obs_unit)
    rows = exp.obs_day <= upto
    sums = np.bincount(pos[rows], weights=exp.metrics[metric][rows], minlength=len(ids))
    inc = dayu <= upto
    return sums[inc], var[inc]


def _first_win_day(exp: Experiment, metric: str, days: int) -> list[int]:
    """The analyst checks once a day from day 1 and stops at the first significant win."""
    looks = []
    for d in range(1, days):
        looks.append(d)
        v, var = _per_unit(exp, metric, d)
        r = st.welch(v[var == 0], v[var == 1])
        if r.p < 0.05 and r.diff > 0:
            break
    return looks


def _best_metric(exp: Experiment, names: list[str], primary: str) -> str:
    """The analyst reports whichever metric shows the strongest win, if any does."""
    best, best_p = primary, 1.0
    for m in names:
        v, var = _per_unit(exp, m, 10**9)
        r = st.welch(v[var == 0], v[var == 1])
        if r.diff > 0 and r.p < best_p:
            best, best_p = m, r.p
    return best if best_p < 0.05 else primary

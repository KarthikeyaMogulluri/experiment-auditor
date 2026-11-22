"""Small, well-known statistical tools, written out so each one can be checked.

Everything works on plain numpy arrays of per-unit values (one number per user).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass(frozen=True)
class Diff:
    """Treatment minus control, with its standard error and a two-sided p-value."""
    control_mean: float
    treat_mean: float
    diff: float
    se: float
    p: float
    n_control: int
    n_treat: int

    @property
    def rel(self) -> float:
        return self.diff / self.control_mean if self.control_mean else float("nan")

    def ci(self, alpha: float) -> tuple[float, float]:
        z = sps.norm.ppf(1 - alpha / 2)
        return self.diff - z * self.se, self.diff + z * self.se


def welch(control: np.ndarray, treat: np.ndarray) -> Diff:
    """Welch's unequal-variance comparison of two means (normal approximation;
    with thousands of units per arm the t and normal answers are the same)."""
    n0, n1 = len(control), len(treat)
    if n0 < 2 or n1 < 2:  # no spread can be measured; the verdict says INSUFFICIENT_DATA
        nan = float("nan")
        return Diff(float(control.mean()) if n0 else nan, float(treat.mean()) if n1 else nan,
                    nan, nan, 1.0, n0, n1)
    m0, m1 = float(control.mean()), float(treat.mean())
    v = control.var(ddof=1) / n0 + treat.var(ddof=1) / n1
    se = float(np.sqrt(v)) if v > 0 else float("nan")
    d = m1 - m0
    p = float(2 * sps.norm.sf(abs(d) / se)) if se == se and se > 0 else 1.0
    return Diff(m0, m1, d, se, p, n0, n1)


def stratified(values: np.ndarray, variant: np.ndarray, stratum: np.ndarray) -> Diff:
    """Difference of means computed inside each stratum (for example each day), then
    combined with weights equal to the stratum's share of units. This removes the bias
    that appears when the treatment share changes between strata (Simpson's paradox)."""
    diffs, ses, weights, m0s, m1s = [], [], [], [], []
    n0 = n1 = 0
    for s in np.unique(stratum):
        k = stratum == s
        c, t = values[k & (variant == 0)], values[k & (variant == 1)]
        if len(c) < 2 or len(t) < 2:
            continue
        r = welch(c, t)
        diffs.append(r.diff)
        ses.append(r.se if r.se == r.se else 0.0)
        weights.append(k.sum())
        m0s.append(r.control_mean)
        m1s.append(r.treat_mean)
        n0 += len(c)
        n1 += len(t)
    w = np.asarray(weights, float)
    w /= w.sum()
    d = float(np.dot(w, diffs))
    se = float(np.sqrt(np.dot(w**2, np.square(ses))))
    p = float(2 * sps.norm.sf(abs(d) / se)) if se > 0 else 1.0
    return Diff(float(np.dot(w, m0s)), float(np.dot(w, m1s)), d, se, p, n0, n1)


def cuped(values: np.ndarray, pre: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED: subtract the part of each unit's value that its pre-experiment value
    predicts. The averages are unchanged in expectation; the noise usually drops a lot.
    Returns the adjusted values and the share of variance removed."""
    # a missing pre-test value is set to the average (x = 0): that unit is simply not
    # adjusted. Still unbiased, because the pre-test value cannot depend on the treatment.
    ok = np.isfinite(pre)
    if not ok.any():
        return values, 0.0
    x = np.where(ok, pre - pre[ok].mean(), 0.0)
    vx = float(np.dot(x, x))
    if vx == 0:
        return values, 0.0
    theta = float(np.dot(x, values - values.mean())) / vx
    adj = values - theta * x
    v_before = values.var()
    reduction = 1 - adj.var() / v_before if v_before > 0 else 0.0
    return adj, float(reduction)


def srm(n_control: int, n_treat: int, expected_treat: float) -> float:
    """Sample-ratio mismatch: chi-square test of the arm counts against the plan.
    ``expected_treat`` is how many treatment units the plan implies."""
    n = n_control + n_treat
    exp = np.array([n - expected_treat, expected_treat])
    obs = np.array([n_control, n_treat], float)
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    return float(sps.chi2.sf(chi2, df=1))


def independence(table: np.ndarray) -> float:
    """Chi-square test that the rows of a count table share one column split
    (used for: did the treatment share change from day to day?)."""
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] < 2:
        return 1.0
    return float(sps.chi2_contingency(table, correction=False)[1])


def msprt_p_values(diffs: list[float], ses: list[float], tau: float) -> list[float]:
    """Always-valid p-values (mixture sequential probability ratio test, normal case).

    Each look's p-value stays valid however many times the results were looked at and
    whenever the test was stopped, which a plain p-value does not. ``tau`` is the
    size of effect the test is tuned for (the mixing standard deviation)."""
    out, best = [], 1.0
    t2 = tau * tau
    for d, se in zip(diffs, ses):
        v = se * se
        if not (v > 0):
            out.append(best)
            continue
        log_lr = 0.5 * np.log(v / (v + t2)) + t2 * d * d / (2 * v * (v + t2))
        best = min(best, float(np.exp(-log_lr)) if log_lr > -700 else 1.0)
        best = min(best, 1.0)
        out.append(best)
    return out


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values: controls the chance of any false win across
    all the metrics that were looked at."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def mde(se: float, alpha: float, power: float = 0.8) -> float:
    """Smallest true difference this test would detect with the given power."""
    return float((sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)) * se)


def winsorize(values: np.ndarray, upper_quantile: float) -> tuple[np.ndarray, float]:
    cap = float(np.quantile(values, upper_quantile))
    return np.minimum(values, cap), cap


def confidence_sequence(diffs: list[float], ses: list[float], tau: float, alpha: float) -> tuple[float, float]:
    """Interval that stays valid however many times results were viewed: the normal-mixture
    confidence sequence matching ``msprt_p_values`` (it excludes 0 exactly when the always-
    valid p is below alpha). Intersected over every look."""
    lo, hi = -np.inf, np.inf
    t2 = tau * tau
    for d, se in zip(diffs, ses):
        v = se * se
        if not (v > 0) or not np.isfinite(d):
            continue
        half = float(np.sqrt(v * (v + t2) / t2 * (np.log((v + t2) / v) + 2 * np.log(1 / alpha))))
        lo, hi = max(lo, d - half), min(hi, d + half)
    return float(lo), float(hi)

"""Audit one experiment: run every check, then decide what can honestly be said.

Thresholds are chosen so that on a healthy experiment each alarm fires rarely and at a
known rate (SRM, allocation change, pre-period balance and uneven missing data use
p < 0.001, the usual industry level for "the setup is broken"). ``scripts/calibrate.py``
measures those rates on thousands of simulated experiments where the truth is known.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm

from . import stats as st
from .data import Experiment, Plan

SETUP_P = 0.001  # p-value below which a setup check says the experiment itself is broken
FAR = 20         # a unit above 20x the 99th percentile of non-zero units is "far above the rest"

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
HARD = ("sample ratio", "groups were alike before the test", "units in both groups",
        "missing data")


@dataclass
class Check:
    name: str
    status: str
    finding: str
    advice: str = ""
    numbers: dict = field(default_factory=dict)


@dataclass
class Report:
    verdict: str   # SHIP / HARMFUL / DO_NOT_SHIP / INCONCLUSIVE / NO_MEANINGFUL_EFFECT / INVALID / INSUFFICIENT_DATA
    summary: str
    checks: list[Check]
    primary: dict
    naive: dict    # what the analysis as it was done would have said

    def to_dict(self) -> dict:
        return asdict(self)


class Prepared:
    """Clean units (crossovers removed) and fast per-unit sums of any metric."""

    def __init__(self, exp: Experiment):
        self.exp = exp
        uid, var = exp.unit_id, exp.variant
        order = np.lexsort((var, uid))
        uid_s, var_s = uid[order], var[order]
        first = np.r_[True, uid_s[1:] != uid_s[:-1]] if len(uid_s) else np.zeros(0, bool)
        units = uid_s[first]
        starts = np.flatnonzero(first)
        vmin = np.minimum.reduceat(var_s, starts) if len(starts) else np.zeros(0, np.int8)
        vmax = np.maximum.reduceat(var_s, starts) if len(starts) else np.zeros(0, np.int8)
        crossed = vmin != vmax  # a unit whose rows carry more than one variant
        self.n_assigned_units = len(units)
        self.n_crossed = int(crossed.sum())
        first_rows = order[first]
        keep = ~crossed
        self.unit_id = units[keep]
        self.variant = vmin[keep].astype(np.int8)
        self.day = exp.day[first_rows][keep]
        self.pre = exp.pre[first_rows][keep] if exp.pre is not None else None
        if len(self.unit_id):
            pos = np.clip(np.searchsorted(self.unit_id, exp.obs_unit), 0, len(self.unit_id) - 1)
            found = self.unit_id[pos] == exp.obs_unit
        else:
            pos = np.zeros(len(exp.obs_unit), np.int64)
            found = np.zeros(len(exp.obs_unit), bool)
        crossed_ids = units[crossed]
        self.n_rows = len(exp.obs_unit)
        self.n_rows_of_crossed = int(np.isin(exp.obs_unit, crossed_ids).sum())
        self.n_orphan_rows = int((~found).sum()) - self.n_rows_of_crossed
        self.row_unit = np.where(found, pos, -1)
        self.row_day = exp.obs_day
        self.metrics = exp.metrics

    def unit_values(self, metric: str, upto_day: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(mask of units included, per-unit sum of the metric) as of ``upto_day``.
        Rows whose value is missing are left out; the missing-data check judges whether
        that is safe."""
        vals = self.metrics[metric]
        rows = (self.row_unit >= 0) & np.isfinite(vals)
        units = np.ones(len(self.unit_id), bool)
        if upto_day is not None:
            rows &= self.row_day <= upto_day
            units = self.day <= upto_day
        sums = np.bincount(self.row_unit[rows], weights=vals[rows], minlength=len(self.unit_id))
        return units, sums


def _usable(d: st.Diff) -> bool:
    return d.n_control >= 2 and d.n_treat >= 2 and np.isfinite(d.se) and d.se > 0 and np.isfinite(d.diff)


def _estimate(prep: Prepared, metric: str, upto_day: int | None, use_pre: bool, by_day: bool,
              cap: float | None = None, drop: np.ndarray | None = None) -> tuple[st.Diff, float]:
    units, vals = prep.unit_values(metric, upto_day)
    if drop is not None:
        units = units & ~drop
    v, var, day = vals[units], prep.variant[units], prep.day[units]
    if cap is not None:
        v = np.minimum(v, cap)
    reduction = 0.0
    if use_pre and prep.pre is not None:
        v, reduction = st.cuped(v, prep.pre[units])
    if by_day:
        return st.stratified(v, var, day), reduction
    return st.welch(v[var == 0], v[var == 1]), reduction


def _decide(prep: Prepared, plan: Plan, metric: str, use_pre: bool, by_day: bool,
            cap: float | None = None, drop: np.ndarray | None = None) -> dict:
    """The estimate, the p-value to decide with, and the matching interval. When results
    were viewed more than once, both the p-value and the interval are the always-valid kind."""
    a = plan.alpha
    last = plan.looks[-1] if plan.looks else None
    est, reduction = _estimate(prep, metric, last, use_pre, by_day, cap, drop)
    out = {"est": est, "p": est.p, "ci": est.ci(a), "reduction": reduction, "naive_p_last": est.p,
           "sequential": False}
    if len(plan.looks) > 1 and _usable(est):
        tau = max(plan.min_effect_rel * abs(est.control_mean), 1e-12)
        diffs, ses = [], []
        for d in plan.looks:
            e, _ = _estimate(prep, metric, d, use_pre, by_day, cap, drop)
            diffs.append(e.diff)
            ses.append(e.se)
        out["p"] = st.msprt_p_values(diffs, ses, tau)[-1]
        out["ci"] = st.confidence_sequence(diffs, ses, tau, a)
        out["sequential"] = True
    return out


def _row_level(prep: Prepared, metric: str, upto_day: int | None) -> st.Diff:
    """The analysis done per logged row instead of per randomised unit."""
    vals = prep.metrics[metric]
    rows = (prep.row_unit >= 0) & np.isfinite(vals)
    if upto_day is not None:
        rows &= prep.row_day <= upto_day
    arm = prep.variant[prep.row_unit[rows]]
    return st.welch(vals[rows][arm == 0], vals[rows][arm == 1])


def _clustered_row_level(prep: Prepared, metric: str, upto_day: int | None) -> st.Diff:
    """The same per-row average, but with an honest standard error: rows from one unit
    are not independent, so the error is computed from unit totals (delta method)."""
    vals = prep.metrics[metric]
    rows = (prep.row_unit >= 0) & np.isfinite(vals)
    if upto_day is not None:
        rows &= prep.row_day <= upto_day
    n_units = len(prep.unit_id)
    y = np.bincount(prep.row_unit[rows], weights=vals[rows], minlength=n_units)
    k = np.bincount(prep.row_unit[rows], minlength=n_units).astype(float)
    out = []
    for arm in (0, 1):
        m = (prep.variant == arm) & (k > 0)
        ys, ks = y[m], k[m]
        n = int(m.sum())
        if n < 2:
            out.append((float("nan"), float("nan"), n))
            continue
        r = ys.sum() / ks.sum()
        kbar = ks.mean()
        out.append((r, np.var(ys - r * ks, ddof=1) / (n * kbar * kbar), n))
    d = out[1][0] - out[0][0]
    se = float(np.sqrt(out[0][1] + out[1][1]))
    p = float(2 * norm.sf(abs(d) / se)) if np.isfinite(se) and se > 0 else 1.0
    return st.Diff(out[0][0], out[1][0], d, se, p, out[0][2], out[1][2])


def _says(p: float, diff: float, a: float) -> int:
    """+1 a significant rise, -1 a significant fall, 0 no conclusion."""
    return 0 if not (p < a) else (1 if diff > 0 else -1)


def audit(exp: Experiment, plan: Plan) -> Report:
    prep = Prepared(exp)
    a = plan.alpha
    checks: list[Check] = []
    last = plan.looks[-1] if plan.looks else None
    primary = plan.primary_metric
    if primary not in prep.metrics:
        raise ValueError(f"primary metric {primary!r} is not a numeric column of observations "
                         f"(found: {sorted(prep.metrics)})")
    reported = plan.reported_metric or primary
    if reported not in prep.metrics:
        raise ValueError(f"reported metric {reported!r} is not a numeric column of observations")

    # --- data problems --------------------------------------------------------------
    share = prep.n_crossed / max(prep.n_assigned_units, 1)
    checks.append(Check(
        "units in both groups", FAIL if share > 0.01 else (WARN if prep.n_crossed else PASS),
        f"{prep.n_crossed:,} of {prep.n_assigned_units:,} units ({share:.2%}) were assigned to both groups",
        "They are left out of every number below. More than 1% means assignment is not sticky "
        "(cookies cleared, logged-out users); fix that before trusting any result." if prep.n_crossed else "",
        {"crossed_units": prep.n_crossed, "share": share}))
    orphan_share = prep.n_orphan_rows / max(prep.n_rows, 1)
    checks.append(Check(
        "events with no assignment", WARN if orphan_share > 0.001 else PASS,
        f"{prep.n_orphan_rows:,} of {prep.n_rows:,} logged rows ({orphan_share:.2%}) belong to no assigned unit",
        "Usually a logging join problem. These rows are left out." if orphan_share > 0.001 else "",
        {"orphan_rows": prep.n_orphan_rows}))

    # missing values: blanks are never read as 0; they are counted, and if they are
    # missing more in one group than the other the experiment cannot be trusted
    pv = prep.metrics[primary]
    assigned_rows = prep.row_unit >= 0
    arm_rows = prep.variant[prep.row_unit[assigned_rows]]
    miss_rows = ~np.isfinite(pv[assigned_rows])
    miss = [int((miss_rows & (arm_rows == g)).sum()) for g in (0, 1)]
    have = [int((~miss_rows & (arm_rows == g)).sum()) for g in (0, 1)]
    p_miss = st.independence(np.array([[have[0], miss[0]], [have[1], miss[1]]])) if sum(miss) else 1.0
    n_pre_missing = int((~np.isfinite(prep.pre)).sum()) if prep.pre is not None else 0
    dropped = exp.dropped_assignment_rows + exp.dropped_observation_rows
    uneven = sum(miss) > 0 and p_miss < SETUP_P
    problems = sum(miss) + n_pre_missing + dropped
    checks.append(Check(
        "missing data", FAIL if uneven else (WARN if problems else PASS),
        f"'{primary}' is missing on {miss[0]:,} control and {miss[1]:,} treatment rows"
        + (f" (p = {p_miss:.2g} that this is even)" if sum(miss) else "")
        + (f"; {n_pre_missing:,} units have no pre-test value" if n_pre_missing else "")
        + (f"; {dropped:,} rows had no id, variant or day and were dropped" if dropped else "")
        + (f"; non-numeric columns ignored: {', '.join(exp.skipped_columns)}" if exp.skipped_columns else ""),
        ("Values are missing far more in one group, so logging broke unevenly: the groups are "
         "no longer comparable. Find the cause." if uneven else
         "Missing values are left out (never read as 0); units without a pre-test value are "
         "not adjusted by CUPED." if problems else ""),
        {"missing_control": miss[0], "missing_treatment": miss[1], "p": p_miss,
         "pre_missing": n_pre_missing, "dropped_rows": dropped}))

    # --- setup checks ---------------------------------------------------------------
    n0, n1 = int((prep.variant == 0).sum()), int((prep.variant == 1).sum())
    expected_treat = float(plan.share_on(prep.day).sum())
    p_srm = st.srm(n0, n1, expected_treat) if 0 < expected_treat < n0 + n1 else 1.0
    checks.append(Check(
        "sample ratio", FAIL if p_srm < SETUP_P else PASS,
        f"control {n0:,}, treatment {n1:,}: treatment share {n1 / max(n0 + n1, 1):.2%} vs planned "
        f"{expected_treat / max(n0 + n1, 1):.2%} (p = {p_srm:.2g})",
        "The groups are not the size the plan said. Something removed or added units unevenly "
        "(a bug, a filter, a redirect), so the groups are no longer comparable. Find the cause; "
        "do not use this result." if p_srm < SETUP_P else "",
        {"n_control": n0, "n_treatment": n1, "p": p_srm}))

    days, day_idx = np.unique(prep.day, return_inverse=True)
    table = np.stack([np.bincount(day_idx[prep.variant == g], minlength=len(days)) for g in (0, 1)], axis=1) \
        if len(days) else np.zeros((0, 2), int)
    p_alloc = st.independence(table) if len(days) > 1 else 1.0
    alloc_changed = p_alloc < SETUP_P
    shares = table[:, 1] / np.maximum(table.sum(1), 1) if len(days) else np.zeros(0)
    checks.append(Check(
        "split stayed the same over time", WARN if alloc_changed else PASS,
        f"treatment share by day ranged {shares.min():.0%} to {shares.max():.0%} (p = {p_alloc:.2g})"
        if len(days) > 1 else "one day only",
        "The split changed during the test (a ramp-up?). Days with more treatment traffic weigh "
        "more in a pooled average, which can create or hide an effect. Results below compare "
        "the groups day by day and then combine." if alloc_changed else "",
        {"p": p_alloc}))

    pre_ok = True
    if prep.pre is not None:
        ok = np.isfinite(prep.pre)
        b = st.welch(prep.pre[ok & (prep.variant == 0)], prep.pre[ok & (prep.variant == 1)])
        pre_ok = b.p >= SETUP_P
        checks.append(Check(
            "groups were alike before the test", PASS if pre_ok else FAIL,
            f"pre-test average: control {b.control_mean:.4g}, treatment {b.treat_mean:.4g} "
            f"({b.rel:+.2%}, p = {b.p:.2g})",
            "" if pre_ok else "The groups already differed before the change was shown, so "
            "assignment was not random. Any difference afterwards could come from that.",
            {"p": b.p, "rel": b.rel}))

    # --- the primary metric, analysed the right way ----------------------------------
    use_pre = prep.pre is not None and pre_ok
    dec = _decide(prep, plan, primary, use_pre, alloc_changed)
    est, p_decision = dec["est"], dec["p"]
    method = ["per unit"] + (["CUPED (pre-test adjustment)"] if use_pre else []) + \
             (["compared day by day"] if alloc_changed else [])

    if len(plan.looks) > 1:
        early = plan.planned_days is not None and plan.looks[-1] < plan.planned_days
        broken = _says(dec["naive_p_last"], est.diff, a) == 1 and _says(p_decision, est.diff, a) != 1
        checks.append(Check(
            "looked at results repeatedly", FAIL if broken else WARN,
            f"results were viewed {len(plan.looks)} times" + (f" and the test stopped on day {plan.looks[-1]} "
            f"of {plan.planned_days}" if early else "") + f". Plain p at the last look {dec['naive_p_last']:.3g}; "
            f"p that stays valid under repeated looks {p_decision:.3g}",
            "Each look is another chance for noise to cross the line. In this tool's own "
            "simulations, checking daily for two weeks and stopping at the first win shipped "
            "about 11% of changes that did nothing, against about 2% when checked once. "
            "The valid p-value and interval are used below." +
            (" The 'win' does not survive them." if broken else ""),
            {"looks": len(plan.looks), "naive_p": dec["naive_p_last"], "always_valid_p": p_decision}))
        method.append("always-valid p and interval (results viewed repeatedly)")

    examined = [m for m in (plan.metrics_examined or [primary]) if m in prep.metrics]
    if len(examined) > 1 or reported != primary:
        res = {m: _estimate(prep, m, last, use_pre, alloc_changed)[0] for m in set(examined) | {reported, primary}}
        ps = {m: r.p for m, r in res.items()}
        adj = st.holm(ps)
        switched = reported != primary
        broken = switched and _says(ps[reported], res[reported].diff, a) == 1 and adj[reported] >= a
        checks.append(Check(
            "many metrics examined", FAIL if broken else (WARN if switched else PASS),
            f"{len(ps)} metrics examined; reported metric '{reported}'"
            + (f" is not the pre-registered primary '{primary}'" if switched else " is the pre-registered primary")
            + f"; its p {ps[reported]:.3g}, adjusted for the {len(ps)} looks {adj[reported]:.3g}",
            "With 20 metrics and no real effect, about one will look significant by chance. Only the "
            "pre-registered primary decides; others are leads for the next test." if switched else "",
            {"examined": len(ps), "reported": reported, "p": ps[reported], "holm_p": adj[reported]}))

    rows_per_unit = prep.n_rows / max(len(prep.unit_id), 1)
    if plan.analysis_unit == "row" or rows_per_unit > 1.05:
        naive_row = _row_level(prep, primary, last)
        honest_row = _clustered_row_level(prep, primary, last)
        ratio = honest_row.se / naive_row.se if naive_row.se > 0 else float("nan")
        used_rows = plan.analysis_unit == "row"
        broken = used_rows and _says(naive_row.p, naive_row.diff, a) == 1 and honest_row.p >= a
        checks.append(Check(
            "analysed at the level it was randomised", FAIL if broken else (WARN if used_rows else PASS),
            f"{rows_per_unit:.2f} logged rows per unit. Treating rows as independent gives p "
            f"{naive_row.p:.3g}; counting each unit once gives p {honest_row.p:.3g} "
            f"(the real error is {ratio:.2f}x the naive one)",
            "Units were randomised, not rows. Rows from the same unit move together, so a per-row "
            "test thinks it has more evidence than it does." if used_rows else "",
            {"rows_per_unit": rows_per_unit, "naive_row_p": naive_row.p, "clustered_p": honest_row.p,
             "se_ratio": ratio}))

    # Extreme units. "Far above the rest" is judged against the 99th percentile of units with a
    # non-zero value: a crowd of test accounts cannot drag that reference up the way it drags up
    # the 99.9th percentile of everyone. Far units are left out, the rest capped at their 99.9th
    # percentile, and the conclusion compared in BOTH directions (a whale in control can turn a
    # real win into an apparent loss).
    units, vals = prep.unit_values(primary, last)
    pos = vals[units & (vals > 0)]
    ref = float(np.quantile(pos, 0.99)) if len(pos) >= 100 else float("inf")
    far = units & (vals > FAR * ref)
    rest = units & ~far
    cap = float(np.quantile(vals[rest], 0.999)) if rest.any() else None
    rob = _decide(prep, plan, primary, use_pre, alloc_changed, cap=cap, drop=far)
    robust = rob["est"]
    raw_says, robust_says = _says(p_decision, est.diff, a), _says(rob["p"], robust.diff, a)
    flips = _usable(est) and raw_says != robust_says
    shrink = raw_says != 0 and not flips and abs(robust.diff) < 0.5 * abs(est.diff)
    n_far, far_t = int(far.sum()), int((far & (prep.variant == 1)).sum())
    top = np.sort(vals[units])[::-1][:5] if units.any() else []
    checks.append(Check(
        "result not driven by a few extreme units", FAIL if flips else (WARN if shrink or n_far else PASS),
        (f"{n_far} unit(s) are more than {FAR}x the 99th percentile of non-zero units ({ref:,.4g}), "
         f"{far_t} of them in treatment. " if n_far else "No unit is far above the rest. ")
        + f"Leaving those out and capping the rest at {cap if cap is not None else float('nan'):,.4g} changes the "
        f"difference from {est.diff:+.4g} to {robust.diff:+.4g} (p {rob['p']:.3g}); largest units: "
        + ", ".join(f"{x:,.4g}" for x in top),
        "The conclusion depends on a handful of units (often test accounts, bulk buyers or bots). "
        "Find out who they are before acting." if flips else
        ("A few units far above the rest were found; they are left out of the numbers below. "
         "Check who they are." if n_far else ""),
        {"cap": cap, "far_units": n_far, "far_in_treatment": far_t,
         "robust_diff": robust.diff, "robust_p": rob["p"]}))

    # the numbers the verdict speaks about: without far units, if there are any
    use, use_p, use_ci = (robust, rob["p"], rob["ci"]) if n_far else (est, p_decision, dec["ci"])

    # --- verdict -----------------------------------------------------------------
    hard = [c for c in checks if c.status == FAIL and c.name in HARD]
    sig = use_p < a
    mde_abs = st.mde(use.se, a) if _usable(use) else float("nan")
    mde_rel = mde_abs / abs(use.control_mean) if use.control_mean else float("nan")
    min_abs = plan.min_effect_rel * abs(use.control_mean)
    if hard:
        verdict = "INVALID"
        summary = "The experiment itself is broken (" + "; ".join(c.name for c in hard) + \
                  "). No conclusion about the change can be drawn from it."
    elif not _usable(use):
        verdict = "INSUFFICIENT_DATA"
        summary = (f"Not enough usable data to test: control {use.n_control} and treatment {use.n_treat} "
                   f"units with values, and the groups' spread could not be measured (standard error "
                   f"{use.se}). No conclusion either way.")
    elif flips:
        verdict = "DO_NOT_SHIP"
        summary = (f"The conclusion changes when {n_far or 'a few'} extreme unit(s) are left out or capped "
                   f"({est.rel:+.2%}, p {p_decision:.3g} with them; {robust.rel:+.2%}, p {rob['p']:.3g} "
                   f"without). Investigate those units before deciding.")
    elif sig and use.diff > 0:
        verdict = "SHIP"
        summary = (f"{primary} rose {use.rel:+.2%} (p {use_p:.3g}, {', '.join(method)})"
                   + (f", after leaving out {n_far} extreme unit(s) that should be checked" if n_far else
                      ", and the result survives every check") + ".")
    elif sig:
        verdict = "HARMFUL"
        summary = (f"{primary} fell {use.rel:+.2%} (p {use_p:.3g}, {', '.join(method)})"
                   + (f", after leaving out {n_far} extreme unit(s)" if n_far else "") + ". Do not ship.")
    elif use_ci[0] > -min_abs and use_ci[1] < min_abs:
        verdict = "NO_MEANINGFUL_EFFECT"
        summary = (f"No significant change (p {use_p:.3g}), and the interval "
                   f"({use_ci[0]:+.4g} to {use_ci[1]:+.4g}) rules out a change as large as "
                   f"{plan.min_effect_rel:.1%} ({min_abs:.4g}) in either direction.")
    else:
        verdict = "INCONCLUSIVE"
        summary = (f"No significant change (p {use_p:.3g}), but the interval ({use_ci[0]:+.4g} to "
                   f"{use_ci[1]:+.4g}) still includes changes of {plan.min_effect_rel:.1%} ({min_abs:.4g}) "
                   f"or more. 'No effect' is not shown; the test could not tell.")

    naive = _naive(prep, plan)
    return Report(verdict, summary, checks,
                  {"metric": primary, "control_mean": use.control_mean, "treat_mean": use.treat_mean,
                   "diff": use.diff, "rel": use.rel, "p": use_p, "ci": list(use_ci),
                   "interval_kind": "always-valid (repeated looks)" if dec["sequential"] else "95%",
                   "mde_rel": mde_rel, "method": method + (["extreme units left out"] if n_far else []),
                   "cuped_variance_removed": dec["reduction"]},
                  naive)


def _naive(prep: Prepared, plan: Plan) -> dict:
    """What the analysis as it was actually done said: the reported metric, at the level
    it was analysed, at the last look, with a plain p-value, and every assignment row taken
    as it came (a unit logged in both groups is counted in both, as a naive query would)."""
    m = plan.reported_metric or plan.primary_metric
    last = plan.looks[-1] if plan.looks else None
    if plan.analysis_unit == "row":
        r = _row_level(prep, m, last)
    elif prep.n_crossed:
        exp = prep.exp
        vals = exp.metrics[m]
        rows = np.isfinite(vals) & (exp.obs_day <= last if last is not None else True)
        ids, inv = np.unique(np.concatenate([exp.unit_id, exp.obs_unit]), return_inverse=True)
        a_idx, o_idx = inv[:len(exp.unit_id)], inv[len(exp.unit_id):]
        sums = np.bincount(o_idx[rows], weights=vals[rows], minlength=len(ids))
        inc = exp.day <= last if last is not None else np.ones(len(exp.unit_id), bool)
        v, var = sums[a_idx][inc], exp.variant[inc]
        r = st.welch(v[var == 0], v[var == 1])
    else:
        units, vals = prep.unit_values(m, last)
        v, var = vals[units], prep.variant[units]
        r = st.welch(v[var == 0], v[var == 1])
    ship = r.p < plan.alpha and r.diff > 0
    return {"metric": m, "rel": r.rel, "p": r.p, "says_ship": bool(ship)}


def to_markdown(rep: Report, title: str = "Experiment audit") -> str:
    icon = {PASS: "PASS", WARN: "WARN", FAIL: "**FAIL**"}
    lines = [f"# {title}", "", f"## Verdict: {rep.verdict}", "", rep.summary, ""]
    p = rep.primary
    lines += ["| | |", "|---|---|",
              f"| Primary metric | {p['metric']} |",
              f"| Control / treatment average | {p['control_mean']:.5g} / {p['treat_mean']:.5g} |",
              f"| Change | {p['rel']:+.2%} ({p['interval_kind']} interval {p['ci'][0]:+.4g} to {p['ci'][1]:+.4g}) |",
              f"| p-value used | {p['p']:.3g} |",
              f"| Smallest change one look at this data could reliably detect | {p['mde_rel']:.2%} |",
              f"| Method | {', '.join(p['method'])} |"]
    if p["cuped_variance_removed"]:
        lines.append(f"| Noise removed by CUPED | {p['cuped_variance_removed']:.0%} |")
    n = rep.naive
    lines += ["", f"The analysis as it was done ('{n['metric']}', plain p) said "
              f"{n['rel']:+.2%}, p {n['p']:.3g}: " + ("**ship**." if n["says_ship"] else "do not ship."), "",
              "## Checks", "", "| Check | Result | What was found |", "|---|---|---|"]
    for c in rep.checks:
        lines.append(f"| {c.name} | {icon[c.status]} | {c.finding} |")
    advice = [c for c in rep.checks if c.advice]
    if advice:
        lines += ["", "## What to do", ""]
        lines += [f"- **{c.name}:** {c.advice}" for c in advice]
    return "\n".join(lines) + "\n"

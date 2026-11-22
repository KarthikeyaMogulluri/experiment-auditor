"""Audit one experiment: run every check, then decide what can honestly be said.

Thresholds are chosen so that on a healthy experiment each alarm fires rarely and at a
known rate (SRM, allocation change and pre-period balance use p < 0.001, the usual
industry level for "the setup is broken"). ``scripts/calibrate.py`` measures those rates
on thousands of simulated experiments where the truth is known.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import stats as st
from .data import Experiment, Plan

SETUP_P = 0.001  # p-value below which a setup check says the experiment itself is broken

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    name: str
    status: str
    finding: str
    advice: str = ""
    numbers: dict = field(default_factory=dict)


@dataclass
class Report:
    verdict: str            # SHIP / DO_NOT_SHIP / HARMFUL / INCONCLUSIVE / NO_MEANINGFUL_EFFECT / INVALID
    summary: str
    checks: list[Check]
    primary: dict
    naive: dict             # what the analysis as it was done would have said

    def to_dict(self) -> dict:
        return asdict(self)


class Prepared:
    """Clean units (crossovers removed) and fast per-unit sums of any metric."""

    def __init__(self, exp: Experiment):
        uid, var = exp.unit_id, exp.variant
        order = np.lexsort((var, uid))
        uid_s, var_s = uid[order], var[order]
        first = np.r_[True, uid_s[1:] != uid_s[:-1]]
        units = uid_s[first]
        # a unit is crossed if its rows carry more than one variant
        vmin = np.minimum.reduceat(var_s, np.flatnonzero(first))
        vmax = np.maximum.reduceat(var_s, np.flatnonzero(first))
        crossed = vmin != vmax
        self.n_assigned_units = len(units)
        self.n_crossed = int(crossed.sum())
        first_rows = order[first]
        keep = ~crossed
        self.unit_id = units[keep]
        self.variant = vmin[keep].astype(np.int8)
        self.day = exp.day[first_rows][keep]
        self.pre = exp.pre[first_rows][keep] if exp.pre is not None else None
        # map each logged row to its unit index (or -1)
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
        self.metric_names = list(exp.metrics)

    def unit_values(self, metric: str, upto_day: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(mask of units included, per-unit sum of the metric) as of ``upto_day``."""
        rows = self.row_unit >= 0
        units = np.ones(len(self.unit_id), bool)
        if upto_day is not None:
            rows &= self.row_day <= upto_day
            units = self.day <= upto_day
        sums = np.bincount(self.row_unit[rows], weights=self.metrics[metric][rows],
                           minlength=len(self.unit_id))
        return units, sums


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


def _row_level(prep: Prepared, metric: str, upto_day: int | None) -> st.Diff:
    """The analysis done per logged row instead of per randomised unit."""
    rows = prep.row_unit >= 0
    if upto_day is not None:
        rows &= prep.row_day <= upto_day
    vals = prep.metrics[metric][rows]
    arm = prep.variant[prep.row_unit[rows]]
    return st.welch(vals[arm == 0], vals[arm == 1])


def _clustered_row_level(prep: Prepared, metric: str, upto_day: int | None) -> st.Diff:
    """The same per-row average, but with an honest standard error: rows from one unit
    are not independent, so the error is computed from unit totals (delta method)."""
    rows = prep.row_unit >= 0
    if upto_day is not None:
        rows &= prep.row_day <= upto_day
    n_units = len(prep.unit_id)
    y = np.bincount(prep.row_unit[rows], weights=prep.metrics[metric][rows], minlength=n_units)
    k = np.bincount(prep.row_unit[rows], minlength=n_units).astype(float)
    out = []
    for a in (0, 1):
        m = (prep.variant == a) & (k > 0)
        ys, ks = y[m], k[m]
        n = m.sum()
        r = ys.sum() / ks.sum()
        kbar = ks.mean()
        var = np.var(ys - r * ks, ddof=1) / (n * kbar * kbar)
        out.append((r, var, int(n)))
    d = out[1][0] - out[0][0]
    se = float(np.sqrt(out[0][1] + out[1][1]))
    from scipy.stats import norm
    return st.Diff(out[0][0], out[1][0], d, se, float(2 * norm.sf(abs(d) / se)), out[0][2], out[1][2])


def audit(exp: Experiment, plan: Plan) -> Report:
    prep = Prepared(exp)
    a = plan.alpha
    checks: list[Check] = []
    last = plan.looks[-1] if plan.looks else None
    primary = plan.primary_metric
    if primary not in prep.metrics:
        raise ValueError(f"primary metric {primary!r} is not a column of observations")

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

    # --- setup checks ---------------------------------------------------------------
    n0, n1 = int((prep.variant == 0).sum()), int((prep.variant == 1).sum())
    expected_treat = float(plan.share_on(prep.day).sum())
    p_srm = st.srm(n0, n1, expected_treat)
    checks.append(Check(
        "sample ratio", FAIL if p_srm < SETUP_P else PASS,
        f"control {n0:,}, treatment {n1:,}: treatment share {n1 / (n0 + n1):.2%} vs planned "
        f"{expected_treat / (n0 + n1):.2%} (p = {p_srm:.2g})",
        "The groups are not the size the plan said. Something removed or added units unevenly "
        "(a bug, a filter, a redirect), so the groups are no longer comparable. Find the cause; "
        "do not use this result." if p_srm < SETUP_P else "",
        {"n_control": n0, "n_treatment": n1, "p": p_srm}))

    days = np.unique(prep.day)
    table = np.array([[((prep.day == d) & (prep.variant == v)).sum() for v in (0, 1)] for d in days])
    p_alloc = st.independence(table)
    alloc_changed = p_alloc < SETUP_P
    checks.append(Check(
        "split stayed the same over time", WARN if alloc_changed else PASS,
        f"treatment share by day ranged {(table[:, 1] / np.maximum(table.sum(1), 1)).min():.0%}"
        f" to {(table[:, 1] / np.maximum(table.sum(1), 1)).max():.0%} (p = {p_alloc:.2g})"
        if len(days) > 1 else "one day only",
        "The split changed during the test (a ramp-up?). Days with more treatment traffic weigh "
        "more in a pooled average, which can create or hide an effect. Results below compare "
        "the groups day by day and then combine." if alloc_changed else "",
        {"p": p_alloc}))

    pre_ok = True
    if prep.pre is not None:
        b = st.welch(prep.pre[prep.variant == 0], prep.pre[prep.variant == 1])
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
    est, reduction = _estimate(prep, primary, last, use_pre, alloc_changed)
    p_decision = est.p
    method = ["per unit"] + (["CUPED (pre-test adjustment)"] if use_pre else []) + \
             (["compared day by day"] if alloc_changed else [])

    # peeking
    if len(plan.looks) > 1:
        tau = max(plan.min_effect_rel * abs(est.control_mean), 1e-12)
        diffs, ses, naive_ps = [], [], []
        for d in plan.looks:
            e, _ = _estimate(prep, primary, d, use_pre, alloc_changed)
            diffs.append(e.diff)
            ses.append(e.se)
            naive_ps.append(e.p)
        av = st.msprt_p_values(diffs, ses, tau)
        p_decision = av[-1]
        early = plan.planned_days is not None and plan.looks[-1] < plan.planned_days
        broken = naive_ps[-1] < a <= av[-1]
        checks.append(Check(
            "looked at results repeatedly", FAIL if broken else WARN,
            f"results were viewed {len(plan.looks)} times" + (f" and the test stopped on day {plan.looks[-1]} "
            f"of {plan.planned_days}" if early else "") + f". Plain p at the last look {naive_ps[-1]:.3g}; "
            f"p that stays valid under repeated looks {av[-1]:.3g}",
            "Each look is another chance for noise to cross the line. In this tool's own "
            "simulations, checking daily for two weeks and stopping at the first win shipped "
            "about 11% of changes that did nothing, against about 2% when checked once. "
            "The valid p-value is used below." +
            (" The 'win' does not survive it." if broken else ""),
            {"looks": len(plan.looks), "naive_p": naive_ps[-1], "always_valid_p": av[-1]}))
        method.append("always-valid p (results viewed repeatedly)")

    # many metrics
    examined = [m for m in (plan.metrics_examined or [primary]) if m in prep.metrics]
    reported = plan.reported_metric or primary
    if len(examined) > 1 or reported != primary:
        ps = {}
        for m in set(examined) | {reported, primary}:
            ps[m] = _estimate(prep, m, last, use_pre, alloc_changed)[0].p
        adj = st.holm(ps)
        switched = reported != primary
        broken = switched and ps[reported] < a <= adj[reported]
        checks.append(Check(
            "many metrics examined", FAIL if broken else (WARN if switched else PASS),
            f"{len(ps)} metrics examined; reported metric '{reported}'"
            + (f" is not the pre-registered primary '{primary}'" if switched else " is the pre-registered primary")
            + f"; its p {ps[reported]:.3g}, adjusted for the {len(ps)} looks {adj[reported]:.3g}",
            "With 20 metrics and no real effect, about one will look significant by chance. Only the "
            "pre-registered primary decides; others are leads for the next test." if switched else "",
            {"examined": len(ps), "reported": reported, "p": ps[reported], "holm_p": adj[reported]}))

    # unit of analysis
    rows_per_unit = prep.n_rows / max(len(prep.unit_id), 1)
    if plan.analysis_unit == "row" or rows_per_unit > 1.05:
        naive_row = _row_level(prep, primary, last)
        honest_row = _clustered_row_level(prep, primary, last)
        ratio = honest_row.se / naive_row.se if naive_row.se > 0 else float("nan")
        used_rows = plan.analysis_unit == "row"
        broken = used_rows and naive_row.p < a <= honest_row.p
        checks.append(Check(
            "analysed at the level it was randomised", FAIL if broken else (WARN if used_rows else PASS),
            f"{rows_per_unit:.2f} logged rows per unit. Treating rows as independent gives p "
            f"{naive_row.p:.3g}; counting each unit once gives p {honest_row.p:.3g} "
            f"(the real error is {ratio:.2f}x the naive one)",
            "Units were randomised, not rows. Rows from the same unit move together, so a per-row "
            "test thinks it has far more evidence than it does." if used_rows else "",
            {"rows_per_unit": rows_per_unit, "naive_row_p": naive_row.p, "clustered_p": honest_row.p,
             "se_ratio": ratio}))

    # outliers. Two steps: units far above everyone else (more than 3x the 99.9th percentile:
    # typically test accounts or bulk buyers) are left out, and the rest are capped at the
    # 99.9th percentile. Capping alone is not enough: six test accounts capped to the cap
    # still push one group up. The check only matters when the result is significant.
    units, vals = prep.unit_values(primary, last)
    q999 = float(np.quantile(vals[units], 0.999)) if units.any() else 0.0
    far = units & (vals > 3 * q999) if q999 > 0 else np.zeros(len(vals), bool)
    rest = units & ~far
    cap = float(np.quantile(vals[rest], 0.999)) if rest.any() else None
    robust, _ = _estimate(prep, primary, last, use_pre, alloc_changed, cap=cap, drop=far)
    sig_now = p_decision < a
    flips = sig_now and (robust.p >= a or np.sign(robust.diff) != np.sign(est.diff))
    shrink = sig_now and bool(est.diff) and abs(robust.diff) < 0.5 * abs(est.diff)
    top = np.sort(vals[units])[::-1][:5] if units.any() else []
    n_far, far_t = int(far.sum()), int((far & (prep.variant == 1)).sum())
    checks.append(Check(
        "result not driven by a few extreme units", FAIL if flips else (WARN if shrink else PASS),
        f"{n_far} unit(s) are more than 3x the 99.9th percentile ({q999:,.4g})"
        + (f", {far_t} of them in treatment" if n_far else "")
        + f". Leaving them out and capping the rest at {cap:,.4g} changes the difference from "
        f"{est.diff:+.4g} to {robust.diff:+.4g} (p {robust.p:.3g}); largest units: "
        + ", ".join(f"{x:,.4g}" for x in top),
        "A handful of units (often test accounts, bulk buyers or bots) make the result. "
        "Find out who they are before acting." if (flips or shrink) else "",
        {"cap": cap, "far_units": n_far, "far_in_treatment": far_t,
         "robust_diff": robust.diff, "robust_p": robust.p}))

    # --- verdict -----------------------------------------------------------------
    hard = [c for c in checks if c.status == FAIL and c.name in
            ("sample ratio", "groups were alike before the test", "units in both groups")]
    sig = p_decision < a
    mde_abs = st.mde(est.se, a)
    mde_rel = mde_abs / abs(est.control_mean) if est.control_mean else float("nan")
    if hard:
        verdict = "INVALID"
        summary = "The experiment itself is broken (" + "; ".join(c.name for c in hard) + \
                  "). No conclusion about the change can be drawn from it."
    elif sig and est.diff > 0 and not flips:
        verdict = "SHIP"
        if n_far:  # quote the result without the extreme units, never the inflated one
            summary = (f"{primary} rose {robust.rel:+.2%} (p {robust.p:.3g}) after leaving out {n_far} "
                       f"extreme unit(s) and capping the rest; with them the lift looks like {est.rel:+.2%}. "
                       f"Check who those units are before shipping.")
        else:
            summary = (f"{primary} rose {est.rel:+.2%} (p {p_decision:.3g}, {', '.join(method)}), and the "
                       f"result survives every check.")
    elif sig and est.diff < 0:
        verdict = "HARMFUL"
        summary = f"{primary} fell {est.rel:+.2%} (p {p_decision:.3g}). Do not ship."
    elif sig and flips:
        verdict = "DO_NOT_SHIP"
        summary = (f"The {est.rel:+.2%} lift disappears when a few extreme units are capped "
                   f"(p {robust.p:.3g}). Investigate those units first.")
    elif mde_rel > plan.min_effect_rel:
        verdict = "INCONCLUSIVE"
        summary = (f"No significant change (p {p_decision:.3g}), but this test could only reliably "
                   f"detect a change of {mde_rel:.1%} or more, and the plan cares about "
                   f"{plan.min_effect_rel:.1%}. 'No effect' is not shown; it was too small to tell.")
    else:
        verdict = "NO_MEANINGFUL_EFFECT"
        summary = (f"No significant change (p {p_decision:.3g}), and the test was large enough to "
                   f"detect a {mde_rel:.1%} change, so an effect of {plan.min_effect_rel:.1%} or more is unlikely.")

    naive = _naive(prep, plan)
    return Report(verdict, summary, checks,
                  {"metric": primary, "control_mean": est.control_mean, "treat_mean": est.treat_mean,
                   "diff": est.diff, "rel": est.rel, "p": p_decision, "ci": list(est.ci(a)),
                   "mde_rel": mde_rel, "method": method, "cuped_variance_removed": reduction},
                  naive)


def _naive(prep: Prepared, plan: Plan) -> dict:
    """What the analysis as it was actually done said: the reported metric, at the level
    it was analysed, at the last look, with a plain p-value and nothing else."""
    m = plan.reported_metric or plan.primary_metric
    last = plan.looks[-1] if plan.looks else None
    if plan.analysis_unit == "row":
        r = _row_level(prep, m, last)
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
              f"| Change | {p['rel']:+.2%} (95% interval {p['ci'][0]:+.4g} to {p['ci'][1]:+.4g}) |",
              f"| p-value used | {p['p']:.3g} |",
              f"| Smallest change this test could reliably detect | {p['mde_rel']:.2%} |",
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

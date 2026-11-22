from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abaudit import stats as st  # noqa: E402
from abaudit.audit import FAIL, PASS, WARN, audit, to_markdown  # noqa: E402
from abaudit.data import Experiment, Plan, load  # noqa: E402
from abaudit.sim import FLAWS, simulate  # noqa: E402


# ------------------------------------------------------------------- statistics
def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 5000), rng.normal(0.05, 2, 7000)
    ours = st.welch(a, b)
    ref = sps.ttest_ind(b, a, equal_var=False)
    assert abs(ours.p - ref.pvalue) < 1e-3
    assert abs(ours.diff - (b.mean() - a.mean())) < 1e-12


def test_holm_known_example():
    adj = st.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_stratified_removes_simpsons_paradox():
    # day 0: low values, mostly control; day 1: high values, mostly treatment; no real effect
    rng = np.random.default_rng(2)
    day = np.r_[np.zeros(10000, int), np.ones(10000, int)]
    var = np.r_[rng.random(10000) < 0.1, rng.random(10000) < 0.9].astype(int)
    val = np.where(day == 0, 1.0, 5.0) + rng.normal(0, 1, 20000)
    pooled = st.welch(val[var == 0], val[var == 1])
    fair = st.stratified(val, var, day)
    assert pooled.p < 1e-10 and pooled.diff > 2      # pooled: a huge fake "win"
    assert fair.p > 0.01 and abs(fair.diff) < 0.1    # day by day: nothing


def test_cuped_keeps_the_average_and_removes_noise():
    rng = np.random.default_rng(3)
    pre = rng.normal(10, 3, 20000)
    y = pre + rng.normal(0, 1, 20000)
    adj, removed = st.cuped(y, pre)
    assert abs(adj.mean() - y.mean()) < 1e-9
    assert removed > 0.85


def test_always_valid_p_survives_daily_peeking():
    # 400 null experiments, each looked at 20 times; the plain p "wins" far more than 5%
    rng = np.random.default_rng(4)
    plain_wins = valid_wins = 0
    for _ in range(400):
        a, b = rng.normal(0, 1, 20000), rng.normal(0, 1, 20000)
        diffs, ses, plain = [], [], []
        for k in np.linspace(1000, 20000, 20).astype(int):
            r = st.welch(a[:k], b[:k])
            diffs.append(r.diff)
            ses.append(r.se)
            plain.append(r.p)
        plain_wins += min(plain) < 0.05
        valid_wins += st.msprt_p_values(diffs, ses, tau=0.05)[-1] < 0.05
    assert plain_wins / 400 > 0.15
    assert valid_wins / 400 <= 0.05


def test_planned_ramp_schedule():
    plan = Plan("x", planned_treat_share={"0": 0.1, "3": 0.5})
    assert list(plan.share_on(np.array([0, 2, 3, 9]))) == [0.1, 0.1, 0.5, 0.5]


# ------------------------------------------------------------- whole audits
TARGET = {
    "srm": "sample ratio",
    "peeking": "looked at results repeatedly",
    "many_metrics": "many metrics examined",
    "row_analysis": "analysed at the level it was randomised",
    "row_analysis_heavy": "analysed at the level it was randomised",
    "whales": "result not driven by a few extreme units",
    "pre_imbalance": "groups were alike before the test",
    "ramp": "split stayed the same over time",
    "crossover": "units in both groups",
}


# srm_mild is left out on purpose: a mild bug can stay under the sample-ratio threshold and
# slip through. That is a real limit, measured and reported by scripts/calibrate.py.
@pytest.mark.parametrize("flaw", [f for f in FLAWS if f not in ("clean", "srm_mild")])
def test_each_flaw_is_named_and_never_shipped_when_nothing_works(flaw):
    for seed in range(3):
        exp, plan = simulate(flaw, seed=seed, n=20_000)
        rep = audit(exp, plan)
        assert rep.verdict != "SHIP", (flaw, seed, rep.summary)
        if flaw in ("peeking", "many_metrics"):
            # these only show up when the analyst actually looked more than once / picked another metric
            if flaw == "many_metrics" and plan.reported_metric == plan.primary_metric:
                continue
        status = {c.name: c.status for c in rep.checks}
        assert status.get(TARGET[flaw]) in (WARN, FAIL), (flaw, seed, status)


def test_a_clean_null_experiment_raises_no_setup_alarms():
    for seed in range(5):
        rep = audit(*simulate("clean", seed=seed, n=20_000))
        assert all(c.status == PASS for c in rep.checks), [(c.name, c.status) for c in rep.checks]
        assert rep.verdict in ("INCONCLUSIVE", "NO_MEANINGFUL_EFFECT")


def test_a_real_improvement_is_still_shipped():
    shipped = sum(audit(*simulate("clean", lift=0.10, seed=s)).verdict == "SHIP" for s in range(6))
    assert shipped >= 5


def test_crossed_units_are_left_out():
    exp, plan = simulate("crossover", seed=1, n=10_000)
    rep = audit(exp, plan)
    c = next(c for c in rep.checks if c.name == "units in both groups")
    assert 0.06 < c.numbers["share"] < 0.10
    assert rep.verdict == "INVALID"


def test_markdown_report_mentions_every_check():
    rep = audit(*simulate("whales", seed=2, n=10_000))
    md = to_markdown(rep)
    assert "## Verdict: DO_NOT_SHIP" in md
    assert all(c.name in md for c in rep.checks)


# --------------------------------------------------------------- loading files
def test_files_with_awkward_names_load_and_give_the_same_audit(tmp_path):
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq
    exp, plan = simulate("clean", seed=7, n=5_000, extra_metrics=0)
    a = tmp_path / "o'brien assignments.csv"
    o = tmp_path / "obs'); DROP TABLE x; --.parquet"
    pacsv.write_csv(pa.table({"unit_id": exp.unit_id,
                              "variant": np.where(exp.variant == 1, "treatment", "control"),
                              "day": exp.day, "pre_value": exp.pre}), a)
    pq.write_table(pa.table({"unit_id": exp.obs_unit, "day": exp.obs_day, **exp.metrics}), o)
    from_files = audit(load(a, o), plan)
    in_memory = audit(exp, plan)
    assert from_files.verdict == in_memory.verdict
    assert from_files.primary["p"] == pytest.approx(in_memory.primary["p"], rel=1e-9)
    assert from_files.primary["diff"] == pytest.approx(in_memory.primary["diff"], rel=1e-9)


# ------------------------------------------------- outside review, 2026-11-22
def _write(tmp_path, a: dict, o: dict):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa_, po = tmp_path / "a.parquet", tmp_path / "o.parquet"
    pq.write_table(pa.table(a), pa_)
    pq.write_table(pa.table(o), po)
    return load(pa_, po)


def test_blank_metric_cells_are_missing_not_zero_and_uneven_blanks_invalidate(tmp_path):
    rng = np.random.default_rng(5)
    n = 6000
    var = np.where(rng.random(n) < 0.5, "control", "treatment")
    rev = rng.gamma(2.0, 10.0, n)
    blank = (var == "control") & (rng.random(n) < 0.15)  # logging failed for some control rows
    exp = _write(tmp_path, {"unit_id": np.arange(n), "variant": var, "day": np.zeros(n, int)},
                 {"unit_id": np.arange(n), "day": np.zeros(n, int),
                  "revenue": pa_masked(rev, blank)})
    assert np.isnan(exp.metrics["revenue"]).sum() == blank.sum()
    rep = audit(exp, Plan("revenue"))
    assert rep.verdict == "INVALID"
    assert {c.name: c.status for c in rep.checks}["missing data"] == FAIL


def pa_masked(values, mask):
    import pyarrow as pa
    return pa.array(values, mask=mask)


def test_text_ids_and_leading_zeros_and_text_columns_and_dates_load(tmp_path):
    import datetime as dt
    ids = ["u1", "u2", "007", "7"]
    exp = _write(tmp_path,
                 {"unit_id": ids, "variant": ["control", "treatment", "control", "treatment"],
                  "day": [dt.date(2026, 1, 1), dt.date(2026, 1, 1), dt.date(2026, 1, 2), dt.date(2026, 1, 3)]},
                 {"unit_id": ids, "day": [dt.date(2026, 1, 1)] * 4, "revenue": [1.0, 2.0, 3.0, 4.0],
                  "country": ["IN", "IN", "US", "US"]})
    assert len(np.unique(exp.unit_id)) == 4          # '007' and '7' stay different units
    assert list(exp.day) == [0, 0, 1, 2]              # dates become day numbers
    assert exp.skipped_columns == ["country"]


def test_many_whales_cannot_hide_behind_the_cap():
    exp, plan = simulate("clean", seed=3, n=20_000)
    # 30 test accounts (0.15% of units) with huge revenue, all in treatment
    t_units = exp.unit_id[exp.variant == 1][:30]
    exp.obs_unit = np.r_[exp.obs_unit, t_units]
    exp.obs_day = np.r_[exp.obs_day, np.zeros(30, int)]
    for m in exp.metrics:
        exp.metrics[m] = np.r_[exp.metrics[m], np.zeros(30)]
    exp.metrics["revenue"][-30:] = 60_000.0
    plan.primary_metric = "revenue"
    plan.metrics_examined = ["revenue"]
    rep = audit(exp, plan)
    assert rep.verdict != "SHIP", rep.summary
    c = next(c for c in rep.checks if c.name == "result not driven by a few extreme units")
    assert c.numbers["far_units"] == 30


def test_whales_in_control_do_not_turn_a_real_win_into_harmful():
    harmful = 0
    for s in range(10):
        exp, plan = simulate("clean", lift=0.10, seed=s, n=20_000)
        c_units = exp.unit_id[exp.variant == 0][:6]
        exp.obs_unit = np.r_[exp.obs_unit, c_units]
        exp.obs_day = np.r_[exp.obs_day, np.zeros(6, int)]
        for m in exp.metrics:
            exp.metrics[m] = np.r_[exp.metrics[m], np.zeros(6)]
        exp.metrics["revenue"][-6:] = 60_000.0
        plan.primary_metric = "revenue"
        plan.metrics_examined = ["revenue"]
        harmful += audit(exp, plan).verdict == "HARMFUL"
    assert harmful == 0


@pytest.mark.parametrize("case", ["one_per_arm", "zero_variance", "empty_arm", "nan_pre"])
def test_degenerate_data_never_claims_no_effect(case):
    if case == "nan_pre":
        exp, plan = simulate("clean", lift=0.3, seed=1, n=5_000)
        exp.pre = exp.pre.copy()
        exp.pre[0] = np.nan
        rep = audit(exp, plan)
        assert rep.verdict == "SHIP"   # one missing pre value must not break the analysis
        return
    if case == "one_per_arm":
        uid, var, vals = np.array([1, 2]), np.array([0, 1]), np.array([1.0, 5.0])
    elif case == "zero_variance":
        uid = np.arange(20)
        var = (uid % 2).astype(np.int8)
        vals = var.astype(float)
    else:
        uid, var, vals = np.arange(10), np.zeros(10, np.int8), np.ones(10)
    exp = Experiment(uid, var.astype(np.int8), np.zeros(len(uid), int), None, uid,
                     np.zeros(len(uid), int), {"m": vals})
    rep = audit(exp, Plan("m"))
    assert rep.verdict in ("INSUFFICIENT_DATA", "INVALID"), rep.summary
    assert rep.verdict != "NO_MEANINGFUL_EFFECT"


def test_no_meaningful_effect_is_not_claimed_when_the_interval_includes_the_target():
    # true lift equals the plan's target, results viewed daily: 'no effect of that size' must be rare
    claimed = 0
    for s in range(30):
        exp, plan = simulate("clean", lift=0.10, seed=90_000 + s, n=20_000)
        plan.min_effect_rel = 0.10
        plan.looks = list(range(1, 14))
        rep = audit(exp, plan)
        claimed += rep.verdict == "NO_MEANINGFUL_EFFECT"
        if rep.verdict == "NO_MEANINGFUL_EFFECT":
            assert rep.primary["ci"][1] < 0.10 * rep.primary["control_mean"]
    assert claimed <= 2


def test_clear_errors_for_bad_plans():
    exp, plan = simulate("clean", seed=1, n=2_000)
    plan.reported_metric = "revnue"
    with pytest.raises(ValueError, match="reported metric"):
        audit(exp, plan)
    with pytest.raises(ValueError, match="day numbers"):
        Plan("x", planned_treat_share={"day0": 0.5}).share_on(np.array([0]))


def test_srm_matches_scipy_and_holm_matches_its_definition():
    obs = (5100, 4900)
    assert st.srm(*obs, 5000) == pytest.approx(sps.chisquare(obs, [5000, 5000]).pvalue)
    p = {"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.3}
    m = len(p)
    srt = sorted(p.items(), key=lambda kv: kv[1])
    want, run = {}, 0.0
    for i, (k, v) in enumerate(srt):
        run = max(run, min(1.0, (m - i) * v))
        want[k] = run
    assert st.holm(p) == pytest.approx(want)


def test_confidence_sequence_agrees_with_the_always_valid_p():
    rng = np.random.default_rng(9)
    for _ in range(200):
        d = list(rng.normal(0, 0.03, 5).cumsum() / 5)
        se = list(np.linspace(0.03, 0.01, 5))
        p = st.msprt_p_values(d, se, 0.02)[-1]
        lo, hi = st.confidence_sequence(d, se, 0.02, 0.05)
        assert (p < 0.05) == (lo > 0 or hi < 0)

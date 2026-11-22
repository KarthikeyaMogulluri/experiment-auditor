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


@pytest.mark.parametrize("flaw", [f for f in FLAWS if f != "clean"])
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

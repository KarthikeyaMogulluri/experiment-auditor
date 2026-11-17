"""The experiment as the auditor sees it, and how to load it from files.

Two tables and a plan:

assignments  one row per (unit, variant) assignment: unit_id, variant, day[, pre_value]
             A unit that shows up in both variants is a data problem the auditor reports.
observations one row per logged event (a session, an order, ...): unit_id, day, and one
             numeric column per metric
plan         what was decided before the test: primary metric, alpha, planned split,
             the smallest effect worth detecting, and what was actually done (how many
             times results were looked at, which metrics were examined, which one is
             being reported, at what level it was analysed)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np


@dataclass
class Plan:
    primary_metric: str
    alpha: float = 0.05
    # one share for the whole test, or a schedule {first_day: share, ...} for a planned ramp-up
    planned_treat_share: float | dict = 0.5
    min_effect_rel: float = 0.02           # smallest relative lift worth shipping
    planned_days: int | None = None
    looks: list[int] = field(default_factory=list)  # days results were viewed; last = decision
    metrics_examined: list[str] = field(default_factory=list)
    reported_metric: str | None = None
    analysis_unit: str = "unit"             # "unit" (as randomised) or "row" (per logged event)

    def share_on(self, day: np.ndarray) -> np.ndarray:
        """Planned treatment share for each given day."""
        if not isinstance(self.planned_treat_share, dict):
            return np.full(len(day), float(self.planned_treat_share))
        steps = sorted((int(k), float(v)) for k, v in self.planned_treat_share.items())
        starts = np.array([d for d, _ in steps])
        shares = np.array([v for _, v in steps])
        return shares[np.clip(np.searchsorted(starts, day, side="right") - 1, 0, len(steps) - 1)]

    @classmethod
    def load(cls, path: Path) -> "Plan":
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class Experiment:
    unit_id: np.ndarray        # (n,) one entry per assignment row
    variant: np.ndarray        # (n,) 0 control, 1 treatment
    day: np.ndarray            # (n,) day the unit was assigned
    pre: np.ndarray | None     # (n,) a pre-experiment value, if known
    obs_unit: np.ndarray       # (m,) unit_id of each logged row
    obs_day: np.ndarray        # (m,)
    metrics: dict[str, np.ndarray]  # name -> (m,) values


VARIANTS = {"control": 0, "a": 0, "0": 0, "treatment": 1, "b": 1, "1": 1}


def load(assignments: Path, observations: Path) -> Experiment:
    """Read CSV or Parquet with DuckDB. Paths are passed as parameters, never pasted into SQL."""
    con = duckdb.connect()

    def reader(p: Path) -> str:
        return "read_parquet(?)" if str(p).lower().endswith(".parquet") else "read_csv(?, header=true)"

    a = con.execute(f"SELECT * FROM {reader(assignments)}", [str(assignments)]).fetchnumpy()
    o = con.execute(f"SELECT * FROM {reader(observations)}", [str(observations)]).fetchnumpy()
    con.close()
    for need in ("unit_id", "variant", "day"):
        if need not in a:
            raise ValueError(f"assignments needs a column called {need!r}")
    for need in ("unit_id", "day"):
        if need not in o:
            raise ValueError(f"observations needs a column called {need!r}")
    raw_v = np.asarray(a["variant"]).astype(str)
    mapped = np.array([VARIANTS.get(v.strip().lower(), -1) for v in raw_v])
    if (mapped < 0).any():
        bad = sorted(set(raw_v[mapped < 0]))[:5]
        raise ValueError(f"unknown variant labels {bad}; use control/treatment")
    metrics = {k: np.asarray(v, float) for k, v in o.items() if k not in ("unit_id", "day")}
    return Experiment(
        unit_id=np.asarray(a["unit_id"]).astype(np.int64), variant=mapped.astype(np.int8),
        day=np.asarray(a["day"]).astype(np.int64),
        pre=np.asarray(a["pre_value"], float) if "pre_value" in a else None,
        obs_unit=np.asarray(o["unit_id"]).astype(np.int64), obs_day=np.asarray(o["day"]).astype(np.int64),
        metrics=metrics)

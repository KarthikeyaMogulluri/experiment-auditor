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
        try:
            steps = sorted((int(k), float(v)) for k, v in self.planned_treat_share.items())
        except ValueError as e:
            raise ValueError("planned_treat_share schedule keys must be day numbers, e.g. "
                             '{"0": 0.1, "3": 0.5}') from e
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
    metrics: dict[str, np.ndarray]  # name -> (m,) values; NaN = missing
    dropped_assignment_rows: int = 0   # rows with a blank unit_id, variant or day
    dropped_observation_rows: int = 0  # rows with a blank unit_id or day
    skipped_columns: list = field(default_factory=list)  # non-numeric observation columns


VARIANTS = {"control": 0, "a": 0, "0": 0, "treatment": 1, "b": 1, "1": 1}


def _column(table: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(values, missing) for one column. DuckDB hands back masked arrays for columns that
    allow NULL; reading them with np.asarray would keep the 0 hidden under each blank."""
    v = table[name]
    if isinstance(v, np.ma.MaskedArray):
        missing = np.ma.getmaskarray(v).copy()
        data = v.data
    else:
        data = np.asarray(v)
        missing = np.zeros(len(data), bool)
    if data.dtype.kind == "O":
        missing |= np.array([x is None for x in data], bool)
    elif data.dtype.kind == "f":
        missing |= np.isnan(data)
    return data, missing


def _ids(data: np.ndarray) -> np.ndarray:
    """IDs are compared as text, so 'u1' works and '007' is not the same unit as '7'."""
    if data.dtype.kind == "f":  # ints that came back as floats because of blanks
        return np.array([str(int(x)) if float(x).is_integer() else str(x) for x in data])
    return data.astype(str)


def _days(data: np.ndarray, origin=None) -> tuple[np.ndarray, object]:
    """Day numbers. Dates and timestamps become days since the first assignment date."""
    if data.dtype.kind == "M":
        d = data.astype("datetime64[D]")
        origin = d.min() if origin is None else origin
        return (d - origin).astype(np.int64), origin
    if data.dtype.kind in "iuf":
        return data.astype(np.int64), origin
    try:
        d = data.astype("datetime64[D]")
    except ValueError as e:
        raise ValueError("'day' must be a day number or a date") from e
    origin = d.min() if origin is None else origin
    return (d - origin).astype(np.int64), origin


def load(assignments: Path, observations: Path) -> Experiment:
    """Read CSV or Parquet with DuckDB. Paths are passed as parameters, never pasted into SQL.
    Blank cells stay missing (never 0); rows without an id, variant or day are dropped and counted."""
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

    a_id, a_id_miss = _column(a, "unit_id")
    a_var, a_var_miss = _column(a, "variant")
    a_day, a_day_miss = _column(a, "day")
    keep_a = ~(a_id_miss | a_var_miss | a_day_miss)
    raw_v = a_var[keep_a].astype(str)
    mapped = np.array([VARIANTS.get(v.strip().lower(), -1) for v in raw_v], dtype=np.int64)
    if (mapped < 0).any():
        bad = sorted(set(raw_v[mapped < 0]))[:5]
        raise ValueError(f"unknown variant labels {bad}; use control/treatment")
    day_a, origin = _days(a_day[keep_a])

    o_id, o_id_miss = _column(o, "unit_id")
    o_day, o_day_miss = _column(o, "day")
    keep_o = ~(o_id_miss | o_day_miss)
    day_o, _ = _days(o_day[keep_o], origin)

    ids_a, ids_o = _ids(a_id[keep_a]), _ids(o_id[keep_o])
    _, codes = np.unique(np.concatenate([ids_a, ids_o]), return_inverse=True)
    codes = codes.astype(np.int64)

    pre = None
    if "pre_value" in a:
        pv, pv_miss = _column(a, "pre_value")
        pre = np.where(pv_miss, np.nan, pv.astype(float, copy=False) if pv.dtype.kind != "O" else
                       np.array([np.nan if x is None else float(x) for x in pv]))[keep_a]

    metrics, skipped = {}, []
    for k in o:
        if k in ("unit_id", "day"):
            continue
        v, miss = _column(o, k)
        if v.dtype.kind not in "biuf":
            skipped.append(k)  # text columns such as 'country' are not metrics
            continue
        metrics[k] = np.where(miss, np.nan, v.astype(float))[keep_o]
    return Experiment(
        unit_id=codes[:len(ids_a)], variant=mapped.astype(np.int8), day=day_a, pre=pre,
        obs_unit=codes[len(ids_a):], obs_day=day_o, metrics=metrics,
        dropped_assignment_rows=int((~keep_a).sum()), dropped_observation_rows=int((~keep_o).sum()),
        skipped_columns=skipped)

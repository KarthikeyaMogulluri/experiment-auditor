"""Command line: python -m abaudit <command> ...

  audit     audit one experiment from files and write a report
  simulate  write a simulated experiment (with one chosen flaw) to files, to try the tool
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m abaudit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--assignments", type=Path, required=True, help="CSV or Parquet: unit_id, variant, day[, pre_value]")
    a.add_argument("--observations", type=Path, required=True, help="CSV or Parquet: unit_id, day, one column per metric")
    a.add_argument("--plan", type=Path, required=True, help="JSON plan (see examples/)")
    a.add_argument("--out", type=Path, help="write the report here (.md, plus a .json next to it)")
    s = sub.add_parser("simulate")
    s.add_argument("--flaw", default="clean")
    s.add_argument("--lift", type=float, default=0.0)
    s.add_argument("--units", type=int, default=50_000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True, help="folder to write assignments, observations and plan")
    args = ap.parse_args(argv)

    if args.cmd == "simulate":
        import dataclasses

        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        from .sim import simulate
        exp, plan = simulate(args.flaw, lift=args.lift, n=args.units, seed=args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"unit_id": exp.unit_id, "day": exp.day, "pre_value": exp.pre,
                                 "variant": np.where(exp.variant == 1, "treatment", "control")}),
                       args.out / "assignments.parquet")
        pq.write_table(pa.table({"unit_id": exp.obs_unit, "day": exp.obs_day, **exp.metrics}),
                       args.out / "observations.parquet")
        (args.out / "plan.json").write_text(json.dumps(dataclasses.asdict(plan), indent=2))
        print(f"wrote {args.out}/assignments.parquet, observations.parquet, plan.json")
        return 0

    from .audit import audit, to_markdown
    from .data import Plan, load
    rep = audit(load(args.assignments, args.observations), Plan.load(args.plan))
    md = to_markdown(rep)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(rep.to_dict(), indent=2, default=float))
    print(md)
    return 0 if rep.verdict != "INVALID" else 2


if __name__ == "__main__":
    sys.exit(main())

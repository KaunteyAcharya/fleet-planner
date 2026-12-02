"""Command line entry point: `python -m fleet_sim [--n-macs 20 ...]`.

UNOFFICIAL. Estimated, not measured.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields

from .sim import Config, monte_carlo, run_once


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fleet_sim",
        description="Simulate a Stoa-style disaggregated RL fleet. UNOFFICIAL; estimates only.",
    )
    defaults = Config()
    for f in fields(Config):
        ap.add_argument(
            "--" + f.name.replace("_", "-"),
            type=type(getattr(defaults, f.name)),
            default=getattr(defaults, f.name),
            help=f"default: {getattr(defaults, f.name)}",
        )
    ap.add_argument("--runs", type=int, default=1, help="Monte Carlo runs (default 1)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    names = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in vars(args).items() if k in names})

    if args.runs > 1:
        mc = monte_carlo(cfg, n_runs=args.runs)
        if args.json:
            print(json.dumps({k: {x: v[x] for x in ("mean", "lo", "hi")}
                              for k, v in mc.items()}, indent=2))
            return 0
        print(f"Stoa Fleet Planner - {args.runs} runs. UNOFFICIAL: estimated, not measured.\n")
        print(f"{'metric':32s}{'mean':>12s}{'90% low':>12s}{'90% high':>12s}")
        for k, v in mc.items():
            print(f"{k:32s}{v['mean']:12.4f}{v['lo']:12.4f}{v['hi']:12.4f}")
        return 0

    res = run_once(cfg)
    if args.json:
        print(json.dumps({"config": asdict(cfg), "metrics": res.metrics}, indent=2))
        return 0
    print("Stoa Fleet Planner - single run. UNOFFICIAL: estimated, not measured.\n")
    for k, v in res.metrics.items():
        print(f"{k:32s}{v:12.4f}")
    if res.violations:
        print("\nWARNING: cap violations (this is a bug):", res.violations[:3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

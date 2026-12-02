#!/usr/bin/env python3
"""Assert the JavaScript port in web/sim.js matches the Python core in fleet_sim/.

The web UI runs its own copy of the model so the site can stay static and free to host.
That copy is only trustworthy if it cannot drift, so this runs both over a spread of
configurations and compares every metric. CI runs it on every push.

Needs node on PATH. Exits non-zero on any mismatch.

Tolerance: the two sides share a bit-exact integer RNG, but `log`, `cos` and `sin` come
from two different libm implementations, so the last bits of a lognormal draw can differ.
A tiny difference there can flip a comparison and change a whole run, so the comparison
is on aggregate metrics with a relative tolerance, not on bit equality.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fleet_sim import Config, run_once  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

CASES = [
    {},
    {"seed": 3, "n_macs": 4},
    {"seed": 4, "n_macs": 30, "horizon_seconds": 4 * 3600},
    {"seed": 5, "staleness_cap": 1, "reuse_passes": 2},
    {"seed": 6, "staleness_cap": 8, "reuse_passes": 6},
    {"seed": 7, "publish_every_steps": 1},
    {"seed": 8, "buffer_capacity": 64},
    {"seed": 9, "downtime_prob": 0.25, "downtime_seconds": 600},
    {"seed": 10, "bandwidth_mbps": 10.0, "delta_mb": 200.0},
    {"seed": 11, "adoption_lag_seconds": 350.0},
    {"seed": 12, "sweep_cv": 0.0, "step_cv": 0.0, "downtime_prob": 0.0},
    {"seed": 13, "sweep_seconds": 892.6, "gpu_usd_per_hour": 5.5, "mac_usd_per_hour": 0.1},
]

RTOL = 1e-6
ATOL = 1e-9

NODE_DRIVER = """
import { runOnce } from '%s';
const cases = JSON.parse(process.argv[2]);
const out = cases.map((c) => runOnce(c).metrics);
process.stdout.write(JSON.stringify(out));
"""


def js_metrics(cases: list[dict]) -> list[dict]:
    sim_url = (ROOT / "web" / "sim.js").as_uri()
    driver = ROOT / "tools" / "_crosscheck_driver.mjs"
    driver.write_text(NODE_DRIVER % sim_url, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["node", str(driver), json.dumps(cases)],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        driver.unlink(missing_ok=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit("node failed")
    return json.loads(proc.stdout)


def main() -> int:
    full_cases = [asdict(Config(**c)) for c in CASES]
    js = js_metrics(full_cases)

    bad = 0
    for case, over, jm in zip(full_cases, CASES, js):
        pm = run_once(Config(**{k: v for k, v in case.items()})).metrics
        diffs = []
        for k in pm:
            a, b = pm[k], jm.get(k)
            if b is None:
                diffs.append(f"{k}: missing in JS")
                continue
            if abs(a - b) > ATOL + RTOL * max(abs(a), abs(b)):
                diffs.append(f"{k}: py={a!r} js={b!r}")
        label = json.dumps(over, sort_keys=True) or "{defaults}"
        if diffs:
            bad += 1
            print(f"MISMATCH {label}")
            for d in diffs[:8]:
                print(f"    {d}")
        else:
            print(f"ok       {label}  ({int(pm['steps'])} steps)")

    if bad:
        print(f"\n{bad}/{len(CASES)} cases disagree. The ports have drifted.")
        return 1
    print(f"\nAll {len(CASES)} cases agree within rtol={RTOL}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

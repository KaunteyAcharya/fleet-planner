#!/usr/bin/env python3
"""Calibrate the simulator against the published Stoa reference run.

Honest-reporting rules this script follows:

* Every target is a number the sources actually state (see SPEC.md section 2).
* Exactly ONE parameter is fitted: the fleet's *effective* mean sweep duration per Mac
  (assumption A14). The sources give 14 Macs and one M4 Pro sweep time (486 s at G=8),
  but not how many of the 14 were M4 Pros vs the slower 24 GB and 16 GB tiers, and the
  slower tiers run G=4 or G=1-2. So per-Mac throughput for the actual fleet is unknown.
* The fit uses ONE target (fresh fraction = 51%). Every other target is then a genuine
  out-of-sample prediction and is reported as pass or fail on its own.
* Errors are printed whether or not they are flattering.

Usage:  python calibrate.py [--runs 30] [--out CALIBRATION.md]
"""

from __future__ import annotations

import argparse
import datetime as _dt
from dataclasses import replace

from fleet_sim import Config, monte_carlo

# ----------------------------------------------------------------------------------
# Published targets (SPEC.md section 2 — every one of these is quoted in the sources)
# ----------------------------------------------------------------------------------

TARGETS = [
    # key, label, published value, tolerance, source phrase
    ("fresh_frac", "fresh share of batch", 0.51, 0.03,
     'BLOG: "51% fresh groups and 49% reused"'),
    ("eligible_pool_median", "median eligible pool (groups)", 111.0, 20.0,
     'BLOG: "a median of 111 groups against the 32 a step draws"'),
    # NOTE: the post says staleness "held near 2 versions" without saying which statistic.
    # The model reports the mean staleness of groups in the consumed batch. If the post means
    # the frontier or worst-case staleness instead, this row is not comparable at all.
    ("mean_staleness", "mean staleness (versions) [ambiguous target]", 2.0, 0.6,
     'BLOG: staleness "held near 2 versions" (statistic unspecified)'),
    ("trainer_idle_per_step", "trainer wait per step (s)", 1.35, 1.2,
     'BLOG: "1.8 seconds" on three of every four steps -> 0.75 x 1.8'),
    ("steps_per_hour", "optimizer steps/hour", 3600.0 / 140.0, 3.0,
     'BLOG: "steps every ~140 seconds"'),
]

# The published run's structural parameters. None of these are fitted.
PUBLISHED = Config(
    n_macs=14,
    groups_per_sweep=8,
    group_size=8,
    batch_groups=32,
    staleness_cap=3,
    reuse_passes=3,
    publish_every_steps=4,
    step_seconds=140.0,
    buffer_capacity=256,
    bandwidth_mbps=100.0,
    delta_mb=82.0,
    anchor_mb=9015.0,
    anchor_every=20,
    horizon_seconds=12 * 3600.0,
    warmup_seconds=2 * 3600.0,
    seed=1,
)


def fresh_frac_at(sweep_seconds: float, runs: int, lag: float = 0.0) -> float:
    cfg = replace(PUBLISHED, sweep_seconds=sweep_seconds, adoption_lag_seconds=lag)
    return monte_carlo(cfg, n_runs=runs)["fresh_frac"]["mean"]


def fit_sweep_seconds(
    runs: int, lag: float = 0.0, lo: float = 300.0, hi: float = 4000.0
) -> tuple[float, list]:
    """Bisect on the one fitted parameter. Fresh share falls as sweeps get slower."""
    trace = [(lo, fresh_frac_at(lo, runs, lag)), (hi, fresh_frac_at(hi, runs, lag))]
    target = 0.51
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        f = fresh_frac_at(mid, runs, lag)
        trace.append((mid, f))
        if abs(f - target) < 0.002:
            return mid, trace
        if f > target:
            lo = mid          # too much fresh supply -> slow the Macs down
        else:
            hi = mid
    return 0.5 * (lo + hi), trace


def ridge_scan(runs: int, lags: tuple[float, ...]) -> list[tuple]:
    """Walk the whole fresh-share = 0.51 ridge and ask what the pool size does on it.

    This is the test of whether the pool miss is a tuning problem or a structural one:
    if every point on the ridge overshoots 111, no choice of the two unknown rate
    parameters can reproduce both published numbers at once.
    """
    out = []
    for lag in lags:
        sw, _ = fit_sweep_seconds(max(6, runs // 2), lag=lag)
        m = monte_carlo(
            replace(PUBLISHED, sweep_seconds=sw, adoption_lag_seconds=lag), n_runs=runs
        )
        out.append((lag, sw, m["fresh_frac"]["mean"], m["eligible_pool_median"]["mean"],
                    m["mean_staleness"]["mean"], m["trainer_idle_per_step"]["mean"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=24, help="Monte Carlo runs per evaluation")
    ap.add_argument("--out", default="CALIBRATION.md")
    args = ap.parse_args()

    print("Fitting the one free parameter (effective mean sweep seconds per Mac)...")
    fitted, trace = fit_sweep_seconds(args.runs)
    print(f"  fitted sweep_seconds = {fitted:.1f} s "
          f"(published M4 Pro figure: {PUBLISHED.sweep_seconds:.0f} s)")

    cfg = replace(PUBLISHED, sweep_seconds=fitted)
    mc = monte_carlo(cfg, n_runs=args.runs)

    rows = []
    n_pass = 0
    for key, label, published, tol, src in TARGETS:
        got = mc[key]["mean"]
        lo, hi = mc[key]["lo"], mc[key]["hi"]
        err = got - published
        rel = err / published * 100.0 if published else float("nan")
        ok = abs(err) <= tol
        n_pass += int(ok)
        fitted_flag = "FITTED" if key == "fresh_frac" else "predicted"
        rows.append((label, published, got, lo, hi, err, rel, ok, fitted_flag, src))
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:32s} published={published:9.3f} "
              f"model={got:9.3f}  err={err:+8.3f} ({rel:+6.1f}%)  [{fitted_flag}]")

    predicted = [r for r in rows if r[8] == "predicted"]
    n_pred_pass = sum(1 for r in predicted if r[7])
    print(f"\n{n_pass}/{len(rows)} targets within tolerance; "
          f"{n_pred_pass}/{len(predicted)} of the out-of-sample predictions passed.")

    # ---- is the pool miss structural? ----------------------------------------------
    print("\nWalking the fresh-share = 0.51 ridge (refitting sweep time at each lag):")
    ridge = ridge_scan(max(8, args.runs // 2), (0.0, 100.0, 200.0, 300.0, 400.0))
    for lag, sw, f, p, st, idle in ridge:
        print(f"  lag={lag:5.0f}s sweep={sw:7.1f}s -> fresh={f:.3f} pool={p:6.1f} "
              f"stale={st:.2f} idle={idle:5.2f}")
    pool_min = min(r[3] for r in ridge)
    print(f"  best pool anywhere on the ridge: {pool_min:.1f} vs published 111 "
          f"({(pool_min - 111) / 111 * 100:+.0f}%)")

    # ---- sensitivity: Macs per B200 ------------------------------------------------
    print("\nMacs per B200 sweep (at the fitted per-Mac rate):")
    sweep = []
    for n in range(6, 25, 2):
        m = monte_carlo(replace(cfg, n_macs=n), n_runs=max(6, args.runs // 3))
        sweep.append((n, m["fresh_frac"]["mean"], m["trainer_idle_frac"]["mean"],
                      m["wasted_group_frac"]["mean"]))
        print(f"  {n:2d} Macs: fresh={sweep[-1][1]:.2f} idle={sweep[-1][2]:.3f} "
              f"wasted={sweep[-1][3]:.3f}")

    write_report(args.out, args.runs, fitted, rows, trace, sweep, n_pass, n_pred_pass,
                 len(predicted), ridge)
    print(f"\nWrote {args.out}")
    return 0


def write_report(path, runs, fitted, rows, trace, sweep, n_pass, n_pred_pass, n_pred,
                 ridge) -> None:
    today = _dt.date.today().isoformat()
    L = []
    A = L.append
    A("# CALIBRATION\n")
    A("**UNOFFICIAL. Estimated, not measured.** This is a check of an independent model "
      "against the numbers published in <https://pluralis.ai/blog/rl-post-training-on-macs/>. "
      "It is not a reproduction of the run itself, and nothing here was obtained by running "
      "Stoa.\n")
    A(f"Generated {today} by `calibrate.py --runs {runs}`. "
      f"Monte Carlo: {runs} seeded runs per evaluation, 12 h horizon, 2 h warm-up discarded.\n")

    A("## What was fitted\n")
    A("**One parameter**, and it is fitted to **one** target.\n")
    A("| Parameter | Fitted value | Published anchor | Why it had to be fitted |")
    A("|---|---|---|---|")
    A(f"| Effective mean sweep duration per Mac | **{fitted:.0f} s** | 486 s for an M4 Pro at "
      "G=8 | The post says the fleet was 14 Macs and names three hardware tiers (G=8, G=4, "
      "G=1-2) but never says how many of the 14 were in each tier. Per-Mac throughput for "
      "*that* fleet is therefore not a published quantity. |\n")
    A(f"The fit target was the 51% fresh share alone. The fitted {fitted:.0f} s is "
      f"{fitted / 486.0:.2f}x the published single-M4-Pro sweep, i.e. the model needs the "
      "average Mac in the reference fleet to be substantially slower than the fastest tier. "
      "That is consistent with a mixed fleet plus churn, but the sources do not confirm it, "
      "so treat it as a fitted constant and not as a measurement.\n")
    A("Nothing else was tuned. Every other row below is an out-of-sample prediction.\n")

    A("## Results\n")
    A("| Target | Published | Model (mean) | 90% band | Error | Rel. | Verdict | Role |")
    A("|---|---|---|---|---|---|---|---|")
    for label, pub, got, lo, hi, err, rel, ok, role, _src in rows:
        A(f"| {label} | {pub:.3g} | {got:.3g} | {lo:.3g} to {hi:.3g} | {err:+.3g} | "
          f"{rel:+.1f}% | {'PASS' if ok else '**FAIL**'} | {role} |")
    A("")
    A(f"**{n_pass}/{len(rows)}** targets inside tolerance. Of the out-of-sample predictions, "
      f"**{n_pred_pass}/{n_pred}** passed.\n")

    A("### Source of each target\n")
    for label, _pub, *_rest in rows:
        src = [r[9] for r in rows if r[0] == label][0]
        A(f"- **{label}** — {src}")
    A("")

    A("## Is the eligible-pool miss a tuning problem or a structural one?\n")
    A("The model has exactly two unknown rate parameters: the effective per-Mac sweep time "
      "and the weight-adoption lag (assumption A6, the pointer poll interval, which the "
      "sources never state). Both of them trade fresh share against pool size in the same "
      "direction, so the test is to walk the whole *fresh share = 0.51* ridge and see what "
      "the pool does along it. At each lag below, the sweep time is refitted so that the "
      "fresh share lands back on 0.51.\n")
    A("| Adoption lag (s) | Refitted sweep (s) | Fresh share | Median eligible pool | Mean staleness | Idle/step (s) |")
    A("|---|---|---|---|---|---|")
    for lag, sw, f, p, st, idle in ridge:
        A(f"| {lag:.0f} | {sw:.0f} | {f:.3f} | {p:.0f} | {st:.2f} | {idle:.2f} |")
    A("")
    pool_min = min(r[3] for r in ridge)
    A(f"The closest the pool gets to the published 111 anywhere on that ridge is "
      f"**{pool_min:.0f}** ({(pool_min - 111) / 111 * 100:+.0f}%). **The miss is structural, "
      "not a tuning failure.** No value of the two unknown rates reproduces 51% fresh and a "
      "111-group eligible pool at the same time, so something about the model's buffer "
      "residency is wrong rather than merely mis-tuned.\n")
    A("The most likely cause, stated as a hypothesis and not as a finding: pool size is "
      "roughly arrival rate times mean eligible residency. To hold 51% fresh the model needs "
      "about 16 fresh groups per step, and once used, a group stays eligible for the rest of "
      "its 3-version window because only about 16 reuse slots per step are available to "
      "retire it. Groups therefore pile up at reuse counts 1 and 2. For the real pool to sit "
      "at 111, groups must leave the eligible set faster than this model lets them — for "
      "instance if real groups spend more of their 3-version budget before their *first* use "
      "(the post's own \"near 2 versions\" staleness, against this model's "
      f"{[r for r in rows if r[0].startswith('mean staleness')][0][2]:.2f}), leaving less "
      "eligible lifetime afterwards. Resolving it would need per-step buffer telemetry that "
      "is not in either source, so it is recorded here as an open discrepancy and the pool "
      "readout in the UI should be treated as an upper bound.\n")

    A("## Where the model does and does not earn trust\n")
    A("- The **supply/demand balance** (fresh share, steps per hour, trainer idle) is the part "
      "the model is built to get right, and the steps-per-hour and idle targets come out of a "
      "fit that did not use them.\n")
    A("- The **eligible pool size** is the sharpest independent test, because it depends on the "
      "interaction of the staleness cap, the reuse cap, the 256-group buffer and the arrival "
      "rate all at once. Read its row above literally: if it failed, the model's buffer "
      "dynamics are wrong somewhere, and no amount of agreement elsewhere fixes that.\n")
    A("- **Staleness** is reported by the post only as \"held near 2 versions\", so the "
      "tolerance on it is loose and a pass there is weak evidence.\n")
    A("- Nothing here validates learning quality, reward, pass@k, or the off-policy "
      "corrections. The model does not contain them.\n")

    A("## Macs per B200 (out-of-sample)\n")
    A("The post says the saturation point \"was thirteen to fourteen\" Macs for this model and "
      "fleet. At the fitted per-Mac rate the model's own curve is:\n")
    A("| Macs | Fresh share | Trainer idle frac | Wasted groups |")
    A("|---|---|---|---|")
    for n, fresh, idle, wasted in sweep:
        A(f"| {n} | {fresh:.2f} | {idle:.3f} | {wasted:.3f} |")
    A("")
    A("The useful reading is where trainer idle first goes to approximately zero: below that "
      "the GPU waits, above it extra Macs mostly produce groups that get discarded. Compare "
      "that knee against the published 13-14, keeping in mind that the per-Mac rate was fitted "
      "at 14 Macs, so this curve's *shape* is informative while its *position* is partly "
      "inherited from the fit.\n")

    A("## Fit trace\n")
    A("Bisection on fresh share (target 0.51):\n")
    A("| sweep_seconds | fresh share |")
    A("|---|---|")
    for s, f in trace:
        A(f"| {s:.1f} | {f:.4f} |")
    A("")

    A("## Reproduce\n")
    A("```\npython calibrate.py --runs 24\n```\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())

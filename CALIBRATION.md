# CALIBRATION

**UNOFFICIAL. Estimated, not measured.** This is a check of an independent model against the numbers published in <https://pluralis.ai/blog/rl-post-training-on-macs/>. It is not a reproduction of the run itself, and nothing here was obtained by running Stoa.

Generated 2026-12-02 by `calibrate.py --runs 24`. Monte Carlo: 24 seeded runs per evaluation, 12 h horizon, 2 h warm-up discarded.

## What was fitted

**One parameter**, and it is fitted to **one** target.

| Parameter | Fitted value | Published anchor | Why it had to be fitted |
|---|---|---|---|
| Effective mean sweep duration per Mac | **893 s** | 486 s for an M4 Pro at G=8 | The post says the fleet was 14 Macs and names three hardware tiers (G=8, G=4, G=1-2) but never says how many of the 14 were in each tier. Per-Mac throughput for *that* fleet is therefore not a published quantity. |

The fit target was the 51% fresh share alone. The fitted 893 s is 1.84x the published single-M4-Pro sweep, i.e. the model needs the average Mac in the reference fleet to be substantially slower than the fastest tier. That is consistent with a mixed fleet plus churn, but the sources do not confirm it, so treat it as a fitted constant and not as a measurement.

Nothing else was tuned. Every other row below is an out-of-sample prediction.

## Results

| Target | Published | Model (mean) | 90% band | Error | Rel. | Verdict | Role |
|---|---|---|---|---|---|---|---|
| fresh share of batch | 0.51 | 0.509 | 0.505 to 0.514 | -0.000512 | -0.1% | PASS | FITTED |
| median eligible pool (groups) | 111 | 159 | 155 to 163 | +47.9 | +43.1% | **FAIL** | predicted |
| mean staleness (versions) [ambiguous target] | 2 | 1.34 | 1.32 to 1.36 | -0.658 | -32.9% | **FAIL** | predicted |
| trainer wait per step (s) | 1.35 | 1.02 | 0.195 to 1.79 | -0.329 | -24.4% | PASS | predicted |
| optimizer steps/hour | 25.7 | 25.5 | 25.4 to 25.7 | -0.167 | -0.6% | PASS | predicted |

**3/5** targets inside tolerance. Of the out-of-sample predictions, **2/4** passed.

### Source of each target

- **fresh share of batch** — BLOG: "51% fresh groups and 49% reused"
- **median eligible pool (groups)** — BLOG: "a median of 111 groups against the 32 a step draws"
- **mean staleness (versions) [ambiguous target]** — BLOG: staleness "held near 2 versions" (statistic unspecified)
- **trainer wait per step (s)** — BLOG: "1.8 seconds" on three of every four steps -> 0.75 x 1.8
- **optimizer steps/hour** — BLOG: "steps every ~140 seconds"

## Is the eligible-pool miss a tuning problem or a structural one?

The model has exactly two unknown rate parameters: the effective per-Mac sweep time and the weight-adoption lag (assumption A6, the pointer poll interval, which the sources never state). Both of them trade fresh share against pool size in the same direction, so the test is to walk the whole *fresh share = 0.51* ridge and see what the pool does along it. At each lag below, the sweep time is refitted so that the fresh share lands back on 0.51.

| Adoption lag (s) | Refitted sweep (s) | Fresh share | Median eligible pool | Mean staleness | Idle/step (s) |
|---|---|---|---|---|---|
| 0 | 893 | 0.509 | 159 | 1.34 | 0.97 |
| 100 | 791 | 0.508 | 165 | 1.28 | 1.87 |
| 200 | 672 | 0.508 | 172 | 1.23 | 2.35 |
| 300 | 549 | 0.509 | 179 | 1.19 | 3.27 |
| 400 | 417 | 0.511 | 184 | 1.17 | 3.49 |

The closest the pool gets to the published 111 anywhere on that ridge is **159** (+43%). **The miss is structural, not a tuning failure.** No value of the two unknown rates reproduces 51% fresh and a 111-group eligible pool at the same time, so something about the model's buffer residency is wrong rather than merely mis-tuned.

The most likely cause, stated as a hypothesis and not as a finding: pool size is roughly arrival rate times mean eligible residency. To hold 51% fresh the model needs about 16 fresh groups per step, and once used, a group stays eligible for the rest of its 3-version window because only about 16 reuse slots per step are available to retire it. Groups therefore pile up at reuse counts 1 and 2. For the real pool to sit at 111, groups must leave the eligible set faster than this model lets them — for instance if real groups spend more of their 3-version budget before their *first* use (the post's own "near 2 versions" staleness, against this model's 1.34), leaving less eligible lifetime afterwards. Resolving it would need per-step buffer telemetry that is not in either source, so it is recorded here as an open discrepancy and the pool readout in the UI should be treated as an upper bound.

## Where the model does and does not earn trust

- The **supply/demand balance** (fresh share, steps per hour, trainer idle) is the part the model is built to get right, and the steps-per-hour and idle targets come out of a fit that did not use them.

- The **eligible pool size** is the sharpest independent test, because it depends on the interaction of the staleness cap, the reuse cap, the 256-group buffer and the arrival rate all at once. Read its row above literally: if it failed, the model's buffer dynamics are wrong somewhere, and no amount of agreement elsewhere fixes that.

- **Staleness** is reported by the post only as "held near 2 versions", so the tolerance on it is loose and a pass there is weak evidence.

- Nothing here validates learning quality, reward, pass@k, or the off-policy corrections. The model does not contain them.

## Macs per B200 (out-of-sample)

The post says the saturation point "was thirteen to fourteen" Macs for this model and fleet. At the fitted per-Mac rate the model's own curve is:

| Macs | Fresh share | Trainer idle frac | Wasted groups |
|---|---|---|---|
| 6 | 0.33 | 0.325 | 0.000 |
| 8 | 0.33 | 0.124 | 0.000 |
| 10 | 0.38 | 0.043 | 0.000 |
| 12 | 0.45 | 0.028 | 0.000 |
| 14 | 0.51 | 0.008 | 0.000 |
| 16 | 0.58 | 0.000 | 0.000 |
| 18 | 0.65 | 0.000 | 0.000 |
| 20 | 0.72 | 0.000 | 0.000 |
| 22 | 0.80 | 0.000 | 0.000 |
| 24 | 0.88 | 0.000 | 0.000 |

The useful reading is where trainer idle first goes to approximately zero: below that the GPU waits, above it extra Macs mostly produce groups that get discarded. Compare that knee against the published 13-14, keeping in mind that the per-Mac rate was fitted at 14 Macs, so this curve's *shape* is informative while its *position* is partly inherited from the fit.

## Fit trace

Bisection on fresh share (target 0.51):

| sweep_seconds | fresh share |
|---|---|
| 300.0 | 0.9798 |
| 4000.0 | 0.3380 |
| 2150.0 | 0.3381 |
| 1225.0 | 0.3836 |
| 762.5 | 0.5916 |
| 993.8 | 0.4642 |
| 878.1 | 0.5188 |
| 935.9 | 0.4893 |
| 907.0 | 0.5033 |
| 892.6 | 0.5095 |

## Reproduce

```
python calibrate.py --runs 24
```

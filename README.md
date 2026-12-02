# Stoa Fleet Planner

**Live demo: <https://kaunteyacharya.github.io/fleet-planner/>**

A discrete-event simulator and static calculator for sizing a **Stoa-style disaggregated RL
post-training fleet**: many Apple-silicon rollout workers streaming whole GRPO groups to shared object
storage, one GPU trainer consuming a batch per optimizer step under a staleness cap and a reuse cap.

> ### ⚠️ Unofficial, and not a measurement
>
> **Not affiliated with, produced by, or endorsed by Pluralis Research.** This is an independent model of
> the mechanics described in their public [blog post](https://pluralis.ai/blog/rl-post-training-on-macs/)
> and [repository](https://github.com/PluralisResearch/stoa). No part of Stoa was executed to produce any
> figure here and no Pluralis infrastructure was accessed. Every output is a simulation.

## Key result: how well it matches the published run

`calibrate.py` fits **one** parameter against **one** published target (the 51% fresh share), then treats
every other published number as an out-of-sample prediction:

| Target | Published | Model | |
|---|---|---|---|
| Fresh share of batch | 51% | 50.9% | **fitted**, so not evidence |
| Optimizer steps/hour | 25.7 | 25.5 | **pass** (−0.6%) |
| Trainer wait per step | ~1.35 s *(derived, see below)* | 1.02 s | **pass** |
| Median eligible pool | 111 groups | 159 groups | **FAIL (+43%)** |
| Mean staleness | "near 2" versions | 1.34 | **FAIL (−33%)**, ambiguous target |

**The eligible-pool miss is structural, not mis-tuning.** Walking the entire fresh-share = 51% ridge
while refitting, the pool never drops below ~159. No value of the model's unknown rate parameters
reproduces 51% fresh *and* a 111-group pool at once, so the model's buffer residency is wrong somewhere
rather than merely untuned. **Treat the pool readout as an upper bound.** Full reasoning, ridge scan and
the Macs-per-B200 curve: [`CALIBRATION.md`](CALIBRATION.md).

What the model gets right without being fitted to it: the **trainer-saturation knee lands at 14–16 Macs**,
against the post's "thirteen to fourteen".

The 1.35 s wait target is *derived*, not published: the post reports a 1.8 s wait on three of every four
steps, so 0.75 × 1.8. That derivation is stated in `calibrate.py` and printed in `CALIBRATION.md`.

## Limitations, up front

- The eligible-pool (+43%) and staleness (−33%) misses above are **unresolved**.
- Per-Mac throughput for the published fleet is **fitted, not measured**: the sources give 14 Macs and one
  M4 Pro sweep time (486 s), but never how many of the 14 were in each hardware tier. The fit needs ~893 s
  as a fleet average, 1.84× the fastest tier.
- Mixed Mac hardware is modelled only as a fleet average, not as per-tier workers.
- **Contains no RL mathematics.** No reward, no GRPO advantages, no DPPO gate, no importance ratios, no
  pass@k. It cannot tell you whether a configuration *learns* — only whether the fleet around it is shaped
  sensibly. A setting that looks efficient here can still train badly.
- Not modelled at all: rollout upload time, R2 request costs and egress, link contention, the replay
  buffer's assembly latch, publish/export time on the trainer's critical path.
- 14 quantities the model needs are **not stated in any source**. All are inputs, badged `assumed` in the
  UI and listed with justifications in [`SPEC.md`](SPEC.md) §4.
- The blog post was truncated by the fetcher after Figure 13, so its Figure 13 caption, citation and
  references were not read.

## What it answers

- How many Mac workers does one GPU trainer need before it stops waiting?
- What happens to the fresh/reused mix if I add workers, widen the staleness cap, or raise the batch size?
- How much worker output is discarded as too stale, or pushed out of the replay buffer, before it is ever
  trained on?
- What does an hour cost at my GPU price, and what is that per thousand episodes?

## Quick start

```bash
git clone https://github.com/KaunteyAcharya/fleet-planner.git
cd fleet-planner
python -m pip install -r requirements.txt -r requirements-dev.txt

python -m fleet_sim --runs 10            # one fleet at the published settings
python calibrate.py --runs 24            # regenerate CALIBRATION.md
python -m pytest tests -q                # invariants
python tools/crosscheck.py               # assert the JS port matches Python (needs node 22+)
```

The site is static files with no build step:

```bash
python -m http.server 8777 --directory web   # open http://localhost:8777
```

No backend, no analytics, no cookies, no storage, no network request of any kind — the simulation runs in
the page. Hosted free on GitHub Pages from `web/`.

## Using the Python core

```python
from fleet_sim import Config, run_once, monte_carlo

cfg = Config(n_macs=20, staleness_cap=4, gpu_usd_per_hour=5.50)
print(run_once(cfg).metrics["fresh_frac"])

mc = monte_carlo(cfg, n_runs=30)
print(mc["trainer_utilization"]["mean"], mc["trainer_utilization"]["lo"], mc["trainer_utilization"]["hi"])
```

Every field of `Config` is documented inline and marked PUBLISHED or ASSUMPTION. A run is deterministic
given its seed.

## How the model works

Workers latch one weight version, generate a sweep of groups against it, and ship each group as it
finishes. The trainer's replay buffer follows the semantics in
[`trainer/replay_buffer.py`](https://github.com/PluralisResearch/stoa/blob/main/trainer/replay_buffer.py):

- **eligible** while `current_v − behavior_v ≤ s_max` **and** the group has passes left,
- **all-or-nothing** batches — if a whole batch is not eligible right now, the trainer waits,
- **fresh-unused first**, newest version first, with reuse only filling the shortfall,
- **eviction** of everything ineligible, because a reuse-exhausted group holding capacity would eventually
  deadlock the trainer,
- **capacity** overflow drops the oldest and therefore stalest groups.

[`SPEC.md`](SPEC.md) documents every published number with its source link, and every assumption with why
it had to be one. It also records two naming footnotes worth knowing: the blog's "reuse cap of three
passes" is the shipped config's `DRL_MAX_REUSE=2` (the gate is `reuse_count <= max_reuse`, so counts 0, 1
and 2 are admitted), and the published "every four optimizer steps" publish interval came out at a
measured 4.44 in the reference run.

## Repository layout

```
fleet_sim/       simulation core (stdlib + numpy)
  rng.py         bit-exact RNG shared with the JS port
  sim.py         the discrete-event model and all metrics
calibrate.py     fit against the published run -> CALIBRATION.md
tests/           invariants: caps, determinism, conservation
tools/           crosscheck.py: asserts web/sim.js == fleet_sim
web/             the static site (no build step, no dependencies)
SPEC.md          every published number with a source link; every assumption
CALIBRATION.md   generated: how well the model matches, including where it does not
```

`web/sim.js` is a hand port of `fleet_sim/sim.py` so the site can stay static. It cannot silently drift:
both share a bit-exact RNG, and `tools/crosscheck.py` runs them over a dozen configurations and fails CI
on any disagreement.

## Contributing

Most valuable first: a mechanism in the sources the model gets wrong; a resolution to the eligible-pool
discrepancy; per-tier heterogeneous workers; any published number checked and found misquoted in
`SPEC.md`.

Please do not add numbers that are not in the sources without marking them as assumptions.

## Licence

MIT — see [`LICENSE`](LICENSE). Stoa is a separate project under its own licence; nothing from it is
vendored here.

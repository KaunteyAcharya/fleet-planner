# SPEC: mechanics of a Stoa-style disaggregated RL fleet

**This document is an unofficial summary.** It is not produced or endorsed by Pluralis Research.
Everything below is either (a) quoted/paraphrased from the sources listed, with a link, or
(b) explicitly marked `ASSUMPTION` and exposed as a user-adjustable input in the simulator.

## Sources read

| ID | Source | What was read |
|----|--------|---------------|
| `BLOG` | <https://pluralis.ai/blog/rl-post-training-on-macs/> | Full post. The page truncates after the Figure 13 caption, so the Figure 13 caption, Citation and References were **not** read. |
| `README` | <https://github.com/PluralisResearch/stoa/blob/main/README.md> | Full |
| `ARCH` | <https://github.com/PluralisResearch/stoa/blob/main/docs/architecture.md> | Full |
| `ASYNC` | <https://github.com/PluralisResearch/stoa/blob/main/docs/async-learner-design.md> | Full. **Self-labelled "historical / aspirational design proposal, not current operational docs."** Used only where it agrees with shipped code and config. |
| `BUF` | <https://github.com/PluralisResearch/stoa/blob/main/trainer/replay_buffer.py> | Full (eligibility, selection, eviction) |
| `TRAINER_ENV` | <https://github.com/PluralisResearch/stoa/blob/main/envs/psqa_search/launch_fleet.env.example> | Full |
| `WORKER_ENV` | <https://github.com/PluralisResearch/stoa/blob/main/ops/run.env.fleet.example> | Full |
| `REPRO` | <https://github.com/PluralisResearch/stoa/blob/main/runs/psqa-decoupled/REPRODUCE.md> | Full |

Repo state as read: `main`, 2026-12-01.

## 1. Verification of the claims in the brief

All ten were checked against the sources. **All ten are supported.** Two need a footnote.

| # | Claim | Verdict | Evidence |
|---|-------|---------|----------|
| 1 | Staleness cap = 3 weight versions | **Confirmed** | `BLOG`: "a group older than three versions is rejected"; "the trainer rejects any group past three." `TRAINER_ENV`: `DRL_MAX_STALENESS=3`. |
| 2 | Reuse cap = 3 | **Confirmed, with a naming footnote** | `BLOG`: "a group is trained on at most three times"; "a reuse cap of three training passes per group." The shipped config says `DRL_MAX_REUSE=2` (`TRAINER_ENV`). These agree: `BUF` defines `reuse_count` as "times emitted into a batch (0 == fresh-unused)" and the gate is `reuse_count <= max_reuse`, so `max_reuse=2` admits emits at counts 0, 1 and 2 — **three passes**. The planner therefore exposes *passes* (3) and converts internally. |
| 3 | Weights published every 4 trainer steps | **Confirmed, with a measured slip** | `BLOG`: "the trainer publishes a version every four optimizer steps." The realised spacing was **4.44** steps: version 100 "landed at step 444, not 400." |
| 4 | ~140 s per trainer step | **Confirmed** | `BLOG` Fig. 4 caption: "The trainer (bottom) steps every ~140 seconds." Trainer wait was "1.8 seconds" on three of every four steps. |
| 5 | ~13-14 Macs per B200 | **Confirmed** | `BLOG`: "For this model and fleet that was thirteen to fourteen"; "we ran 14 Macs only because that saturated one B200." |
| 6 | 51% fresh / 49% reused | **Confirmed** | `BLOG`: "Each training batch came out 51% fresh groups and 49% reused." |
| 7 | Median eligible pool 111 vs 32 consumed | **Confirmed** | `BLOG`: "The eligible pool sat at a median of 111 groups against the 32 a step draws." |
| 8 | int8 weights ~9 GB | **Confirmed** | `BLOG`: "the int8 weights are 9 GB"; Fig. 12 "9,015 MB checkpoint". The in-memory footprint is quoted separately as "about 8.4 GB". |
| 9 | Sparse lossless deltas ~110x smaller | **Confirmed as a measured median** | `BLOG`: "Each weight update ships about 110x smaller than a full checkpoint"; Fig. 12 "median 82 MB ~ 110x smaller", compression-ratio IQR "95x to 141x". A separate *design* estimate in the post is "a hundredfold", giving "about 90 MB". |
| 10 | Shared storage is a Cloudflare R2 bucket | **Confirmed** | `BLOG`: "For storage we chose Cloudflare R2"; "The hub is a storage bucket: plain S3-style object storage." |

Nothing in the sources contradicted the brief.

## 2. The published reference run

| Thing | Value | Source |
|---|---|---|
| Model | LFM2.5-8B-A1B, "an 8.3B-parameter MoE" | `BLOG` |
| Trainer | one B200, bf16, slime + Megatron, every parallelism size 1 | `BLOG`, `ARCH`, `REPRO` |
| Workers | 14 Macs (Paris 2, Zurich 7, Dublin 4, Toronto 1), int8 decode on MLX | `BLOG` |
| Task | PaperSearchQA over a 16 M-abstract PubMed BM25 index; reward = cover-EM | `BLOG`, `REPRO` |
| Algorithm | GRPO, Dr.GRPO constant denominator, dual-clip PPO (`eps-clip-c 20`), DPPO token gate (`delta = 0.2`), ref-model KL `1e-3` | `BLOG`, `ARCH`, `TRAINER_ENV` |
| Group size `n` | 8 rollouts per group | `TRAINER_ENV` `DRL_N_SAMPLES=8` |
| Batch | "Each optimizer step consumes 32 groups, all or nothing" = 256 episodes/step | `BLOG`, `TRAINER_ENV` `DRL_ROLLOUT_BATCH=32` |
| Buffer capacity | 256 groups | `TRAINER_ENV` `DRL_BUFFER_CAPACITY=256` |
| Publish interval | every 4 optimizer steps (`save_interval`) | `BLOG`, `TRAINER_ENV` |
| Staleness cap `s_max` | 3 versions | `TRAINER_ENV`, `WORKER_ENV` |
| Reuse | 3 passes per group (`DRL_MAX_REUSE=2`) | `BLOG`, `TRAINER_ENV` |
| Anchor interval | full int8 checkpoint every 20th version (`DRL_PULSE_H=20`) | `BLOG`, `TRAINER_ENV` |
| Per-Mac sweep | M4 Pro: 8 groups x n=8 = 64 decode streams, one sweep = **486 s** | `BLOG`, `WORKER_ENV` |
| Hardware tiers | 44 GB+ gives G=8 (64 streams); 24-43 GB gives G=4 (32 streams); 15-23 GB gives G=1 or 2 | `WORKER_ENV`, `REPRO` |
| Full checkpoint | 9 GB int8 (9,015 MB) | `BLOG` |
| Delta | median 82 MB; compression IQR 95x-141x; the median version moved 0.55% of the weights | `BLOG` |
| Anchor download | 16.9 GB in bf16 vs 9 GB in int8 | `BLOG` |
| Network | "at the global median speed, roughly 100 Mbps"; 9 GB takes "about ten minutes"; 90 MB takes "about seven seconds" | `BLOG` |
| Total weight traffic | "about 230 GB of weight pulls over this run" | `BLOG` |
| Cold join | 124 s | `BLOG` |
| Measured outcome | batch 51% fresh / 49% reused; eligible pool median 111; staleness "held near 2 versions"; trainer wait 1.8 s on 3 of 4 steps | `BLOG` |

## 3. Mechanics the simulator reproduces

### 3.1 Worker loop (`ARCH`, `BLOG`, `WORKER_ENV`)

1. A worker reads a "single small pointer file" (`current.json`) naming the newest version, and downloads
   only when the version advances (`ARCH`), over outbound HTTPS only — "No machine ever has to accept an
   inbound connection" (`BLOG`).
2. It **latches one `(model, version)` snapshot** and generates a whole sweep of `G` groups against it.
   "A rollout group never spans two weight versions" (`ARCH`).
3. "A group ships the moment its last episode finishes" (`BLOG`) — groups stream up during the sweep
   rather than all at the end.
4. Each group is stamped with its `behavior_v` and uploaded to the worker's own `rollouts/<worker-id>/`
   prefix. Workers never coordinate with each other (`ARCH`).
5. Workers are disposable; a crash-restart just re-syncs from `current.json` (`ARCH`).

Weight transfer: each version is a sparse lossless delta against the previous one, with a full anchor
every `DRL_PULSE_H`-th version as a chain restart point (`ARCH`). A cold-joining worker pulls the newest
anchor and composes the deltas up to HEAD (`ARCH`).

### 3.2 Trainer loop (`BUF`, verbatim semantics)

- **Eligibility** (`BUF:171`): `staleness_ref - behavior_v <= s_max` **AND** `reuse_count <= max_reuse`,
  re-checked at sample time.
- **All-or-nothing**: `sample_batch` returns `None` unless `batch` whole groups are eligible right now;
  the trainer then waits. Whole-group reuse only — never a partial group, which protects the GRPO
  per-group advantage baseline (`BUF`).
- **Selection priority** (`BUF:284`): fresh-unused (`reuse_count == 0`) first, **preferring the higher
  weight_version** (newest first); then reuse fills the shortfall, cheapest first by
  `(staleness * reuse_count, reuse_count, -version, seq)`. Round-robin across workers within each tier.
- **"Fresh" is counted at emit time**: "A group counts as fresh only on that first use, and there is no
  minimum share of fresh data per batch" (`BLOG`).
- **Eviction** (`BUF:248`): every ineligible group is dropped — too stale (`current_v - v > s_max`) **or**
  reuse-exhausted (`reuse_count > max_reuse`). Reuse-exhausted groups must be freed too, or the buffer
  fills with dead groups and the trainer deadlocks.
- **Capacity** (`BUF:212`): over capacity, the oldest and therefore stalest groups are dropped first.
- **Publishing**: a version is published every `save_interval` optimizer steps, off the critical path, and
  publishing "evicts the oldest groups past the staleness cap" (`BLOG`).

### 3.3 What the simulator deliberately does not model

GRPO/PPO mathematics, reward, the DPPO gate, ESS and clip fractions, learning quality, pass@k, the BM25
retriever, KV-cache paging, R2 request costs, rollout upload bandwidth, and the assembly-latch race
(`BUF:117`) that freezes the staleness reference mid-assembly. This tool answers *fleet-shape* questions
(supply vs demand, batch mix, idle time, cost), not *learning-quality* questions.

## 4. ASSUMPTIONS — every one is a user-adjustable input

None of these are stated by the sources. All are exposed in the UI and the Python API, and the defaults
are flagged as estimates in both.

| # | Assumption | Default | Why this default |
|---|---|---|---|
| A1 | Per-Mac sweep duration is lognormal around a mean | CV = 0.15 | The sources give one M4 Pro figure (486 s) and no distribution. Episode length varies with how many search turns a question needs, so some spread is certain; the shape is a guess. |
| A2 | Trainer step duration is lognormal around a mean | 140 s, CV = 0.05 | The mean is published; the spread is not. |
| A3 | Each worker has an independent per-sweep chance of going offline | 2% per sweep, 300 s mean outage | The post describes workers joining and leaving but gives no churn rate for the reference run. |
| A4 | Download bandwidth is a fixed per-worker rate with no contention or variance | 100 Mbps | The post's "roughly 100 Mbps" is the *global median speed*, not a measured fleet mean. |
| A5 | A worker behind by `k` versions pulls `k` deltas serially | — | `ARCH` says deltas compose; it does not say whether pulls are batched or pipelined. |
| A6 | Pointer polling is free and instantaneous | — | `ARCH` calls it "the cheap pointer"; no poll interval is given. |
| A7 | Delta size is constant per version | 82 MB | Published as a *median*, with an IQR; constant is a simplification. |
| A8 | Anchor pulls happen when a worker's delta chain would cross an anchor version, or on cold join | 9,015 MB every 20 versions | The mechanism is from `ARCH`; the exact trigger in shipped code was not read. |
| A9 | Rollout upload time is negligible relative to the sweep | — | Rollouts are ~14.9 KB/record (`ASYNC`) against ~82 MB weight deltas, but this was not verified for the fleet run. |
| A10 | The published 486 s sweep applies to a **G=8 / 44 GB+** Mac; mixed fleets are modelled by scaling groups-per-sweep per tier | — | The tiers are documented (`WORKER_ENV`) but per-tier sweep times are not. |
| A11 | Trainer publish, checkpoint export (16.5 s) and R2 commit are fully overlapped with the next step | — | `ASYNC` and `BUF` describe a background publisher thread, so overlap is the design intent; the residual on the critical path is not published. |
| A12 | Mac hourly cost | $0.00 (owned hardware) | Not a published figure, and highly deployment-specific. |
| A13 | GPU hourly cost | user-supplied | Not published. |
| A14 | The reference fleet's **effective** mean groups-per-hour per Mac | **fitted** — see `CALIBRATION.md` | The post gives 14 Macs and one M4 Pro sweep time, but not the per-tier composition of those 14. This is the one parameter the calibration fits, and the fit is reported honestly. |

## 5. Outputs the simulator reports

Per run, over a post-warmup window: fresh/reused mix per batch, eligible-pool size at sample time
(median and IQR), the fraction of produced groups discarded as too-stale or reuse-exhausted-unused,
trainer idle seconds per step and idle fraction, optimizer steps/hour, episodes/hour, mean staleness of
consumed groups, mean reuse passes per consumed group, weight bytes pulled per worker-hour, and cost per
optimizer step from a user-supplied GPU $/hr and Mac $/hr.

Randomness is seeded and a run is deterministic given its seed. Monte Carlo over many seeds reports the
mean and a percentile interval for every metric.

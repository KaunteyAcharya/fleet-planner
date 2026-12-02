"""Discrete-event simulation of a Stoa-style disaggregated RL post-training fleet.

Many Apple-silicon rollout workers generate whole GRPO groups against a latched weight
version and stream them to shared object storage. One GPU trainer consumes a fixed
batch of whole groups per optimizer step under a staleness cap and a reuse cap, and
publishes a new weight version every N steps.

The trainer-side semantics (eligibility, selection priority, eviction, all-or-nothing
batching) follow `trainer/replay_buffer.py` in PluralisResearch/stoa. See SPEC.md for
the source of every published number and for every assumption, each of which is a
field of `Config`.

UNOFFICIAL. Estimated, not measured.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace

from .rng import Rng

# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Every knob. Values marked PUBLISHED come from the sources; the rest are
    assumptions (SPEC.md section 4) and are meant to be overridden."""

    # --- fleet ---
    n_macs: int = 14                      # PUBLISHED: the reference run used 14
    groups_per_sweep: int = 8             # PUBLISHED: G=8 on a 44GB+ Mac
    group_size: int = 8                   # PUBLISHED: n=8 rollouts per group
    sweep_seconds: float = 486.0          # PUBLISHED: one M4 Pro sweep at 64 streams
    sweep_cv: float = 0.15                # ASSUMPTION A1
    downtime_prob: float = 0.02           # ASSUMPTION A3: chance per sweep
    downtime_seconds: float = 300.0       # ASSUMPTION A3: mean outage

    # --- trainer ---
    batch_groups: int = 32                # PUBLISHED: 32 groups per step, all or nothing
    staleness_cap: int = 3                # PUBLISHED: s_max = 3 versions
    reuse_passes: int = 3                 # PUBLISHED: at most 3 training passes per group
    publish_every_steps: int = 4          # PUBLISHED: a version every 4 optimizer steps
    step_seconds: float = 140.0           # PUBLISHED: ~140 s per step
    step_cv: float = 0.05                 # ASSUMPTION A2
    buffer_capacity: int = 256            # PUBLISHED: DRL_BUFFER_CAPACITY=256

    # --- weight transfer ---
    bandwidth_mbps: float = 100.0         # ASSUMPTION A4 (published as a global median)
    delta_mb: float = 82.0                # PUBLISHED: median delta
    anchor_mb: float = 9015.0             # PUBLISHED: 9,015 MB int8 checkpoint
    anchor_every: int = 20                # PUBLISHED: DRL_PULSE_H=20
    adoption_lag_seconds: float = 0.0     # ASSUMPTION A6: pointer poll interval and
                                          # publish-visibility delay are not published.
                                          # A worker waits up to this long before it
                                          # notices a new version.

    # --- cost ---
    gpu_usd_per_hour: float = 0.0         # ASSUMPTION A13: user-supplied
    mac_usd_per_hour: float = 0.0         # ASSUMPTION A12: user-supplied

    # --- run control (not Stoa quantities: how long to simulate, and the seed) ---
    horizon_seconds: float = 6 * 3600.0
    warmup_seconds: float = 3600.0
    seed: int = 0

    @property
    def max_reuse(self) -> int:
        """The `DRL_MAX_REUSE` form of the cap: eligible while reuse_count <= max_reuse.

        `reuse_passes` counts total emits, so 3 passes is max_reuse=2 (counts 0, 1, 2).
        """
        return max(0, self.reuse_passes - 1)


# ----------------------------------------------------------------------------------
# Internal state
# ----------------------------------------------------------------------------------


@dataclass
class _Group:
    version: int      # behavior_v: the weight version this group was generated against
    worker: int
    seq: int          # per-worker monotonic sequence number
    reuse: int = 0    # times emitted into a batch; 0 == fresh-unused


@dataclass
class _Worker:
    wid: int
    local_v: int = 0
    seq: int = 0
    busy_seconds: float = 0.0
    pull_seconds: float = 0.0
    down_seconds: float = 0.0
    mb_pulled: float = 0.0
    polled: bool = False


@dataclass
class StepRecord:
    t: float
    step: int
    version: int
    fresh: int
    reused: int
    eligible_pool: int
    pool_total: int
    idle_before: float
    mean_staleness: float


@dataclass
class RunResult:
    config: Config
    steps: list[StepRecord] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    # any batch that breached a cap; always empty unless the model has a bug
    violations: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------------
# The simulation
# ----------------------------------------------------------------------------------

# event kinds, ordered so that ties at the same timestamp resolve deterministically
_ARRIVE, _WORKER, _TRAINER = 0, 1, 2


class Sim:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rng = Rng(cfg.seed)
        self.t = 0.0
        self.current_v = 0
        self.step = 0

        self.pool: list[_Group] = []
        self.workers = [_Worker(i) for i in range(cfg.n_macs)]

        self.steps: list[StepRecord] = []
        self.groups_made = 0
        self.dropped_stale_unused = 0     # evicted as too stale, never trained on
        self.dropped_stale_used = 0       # evicted as too stale after >=1 pass
        self.retired_exhausted = 0        # evicted having used all its passes
        self.dropped_capacity = 0         # evicted by the capacity cap
        self.dropped_capacity_unused = 0  # ...of those, never trained on
        self.emits = 0
        self.reuse_emits = 0
        self.trainer_idle = 0.0
        self.trainer_busy = 0.0
        self.measure_from = cfg.warmup_seconds

        self._heap: list[tuple[float, int, int, int]] = []
        self._tick = 0
        self._trainer_free = True
        self._idle_since = 0.0
        # any group emitted into a batch in breach of a cap lands here; the tests assert
        # this list stays empty, which is the whole point of mirroring replay_buffer.py
        self.violations: list[str] = []
        self._in_flight: dict[int, _Group] = {}
        self._next_gid = 0

    # -- event plumbing ------------------------------------------------------------

    def _push(self, t: float, kind: int, payload: int = 0) -> None:
        self._tick += 1
        heapq.heappush(self._heap, (t, kind, self._tick, payload))

    def _measuring(self) -> bool:
        return self.t >= self.measure_from

    # -- buffer: eligibility, selection, eviction (mirrors trainer/replay_buffer.py) --

    def _eligible(self, g: _Group) -> bool:
        return (self.current_v - g.version <= self.cfg.staleness_cap) and (
            g.reuse <= self.cfg.max_reuse
        )

    def _evict(self) -> None:
        """Drop every ineligible group: too stale, or reuse-exhausted."""
        keep: list[_Group] = []
        for g in self.pool:
            too_stale = self.current_v - g.version > self.cfg.staleness_cap
            exhausted = g.reuse > self.cfg.max_reuse
            if too_stale:
                if self._measuring():
                    if g.reuse == 0:
                        self.dropped_stale_unused += 1
                    else:
                        self.dropped_stale_used += 1
            elif exhausted:
                if self._measuring():
                    self.retired_exhausted += 1
            else:
                keep.append(g)
        self.pool = keep

    def _enforce_capacity(self) -> None:
        """Over capacity, drop the oldest (lowest version, then lowest seq) first."""
        over = len(self.pool) - self.cfg.buffer_capacity
        if over <= 0:
            return
        self.pool.sort(key=lambda g: (g.version, g.worker, g.seq))
        dropped, self.pool = self.pool[:over], self.pool[over:]
        if self._measuring():
            self.dropped_capacity += len(dropped)
            self.dropped_capacity_unused += sum(1 for g in dropped if g.reuse == 0)

    @staticmethod
    def _round_robin(groups: list[_Group], want: int, key) -> list[_Group]:
        """Take up to `want` groups, one worker at a time, each worker's ordered by `key`."""
        if want <= 0 or not groups:
            return []
        per: dict[int, list[_Group]] = {}
        for g in groups:
            per.setdefault(g.worker, []).append(g)
        for lst in per.values():
            lst.sort(key=key)
        order = sorted(per.keys())
        out: list[_Group] = []
        idx = 0
        while len(out) < want:
            took = False
            for w in order:
                lst = per[w]
                if idx < len(lst):
                    out.append(lst[idx])
                    took = True
                    if len(out) == want:
                        return out
            if not took:
                break
            idx += 1
        return out

    def _select(self) -> list[_Group] | None:
        """Fresh-unused first (newest version first), then reuse to fill the shortfall.

        Returns None unless a whole batch is eligible right now (all-or-nothing).
        """
        n = self.cfg.batch_groups
        eligible = [g for g in self.pool if self._eligible(g)]
        if len(eligible) < n:
            return None
        fresh = [g for g in eligible if g.reuse == 0]
        chosen = self._round_robin(fresh, n, key=lambda g: (-g.version, g.seq))
        if len(chosen) < n:
            reusable = [g for g in eligible if g.reuse > 0]
            chosen += self._round_robin(
                reusable,
                n - len(chosen),
                key=lambda g: (
                    max(0, self.current_v - g.version) * g.reuse,
                    g.reuse,
                    -g.version,
                    g.seq,
                ),
            )
        return chosen if len(chosen) == n else None

    # -- workers -------------------------------------------------------------------

    def _pull_mb(self, w: _Worker) -> float:
        """Bytes a worker must pull to reach `current_v` (ASSUMPTIONS A5, A7, A8)."""
        cfg = self.cfg
        behind = self.current_v - w.local_v
        if behind <= 0:
            return 0.0
        crossed_anchor = (
            cfg.anchor_every > 0
            and self.current_v // cfg.anchor_every > w.local_v // cfg.anchor_every
        )
        if crossed_anchor:
            # restart the chain from the newest anchor, then compose forward
            since_anchor = self.current_v % cfg.anchor_every
            return cfg.anchor_mb + since_anchor * cfg.delta_mb
        return behind * cfg.delta_mb

    def _worker_event(self, wid: int) -> None:
        """A worker has finished whatever it was doing: pull if behind, else sweep."""
        cfg = self.cfg
        w = self.workers[wid]

        if cfg.adoption_lag_seconds > 0.0 and not w.polled:
            # the worker has not looked at the pointer yet this cycle
            w.polled = True
            self._push(self.t + self.rng.random() * cfg.adoption_lag_seconds, _WORKER, wid)
            return
        w.polled = False

        mb = self._pull_mb(w)
        if mb > 0.0:
            secs = mb * 8.0 / cfg.bandwidth_mbps
            w.local_v = self.current_v
            if self._measuring():
                w.mb_pulled += mb
                w.pull_seconds += secs
            self._push(self.t + secs, _WORKER, wid)
            return

        if cfg.downtime_prob > 0.0 and self.rng.random() < cfg.downtime_prob:
            secs = self.rng.exponential(cfg.downtime_seconds)
            if self._measuring():
                w.down_seconds += secs
            # a returning worker re-syncs from the pointer, so it will pull next
            self._push(self.t + secs, _WORKER, wid)
            return

        # a sweep: G groups against one latched version, each shipping as it finishes
        dur = self.rng.lognormal(cfg.sweep_seconds, cfg.sweep_cv)
        latched = w.local_v
        if self._measuring():
            w.busy_seconds += dur
        per = dur / cfg.groups_per_sweep if cfg.groups_per_sweep > 0 else dur
        for i in range(cfg.groups_per_sweep):
            w.seq += 1
            gid = self._next_gid
            self._next_gid += 1
            self._in_flight[gid] = _Group(version=latched, worker=wid, seq=w.seq)
            self._push(self.t + per * (i + 1), _ARRIVE, gid)
        self._push(self.t + dur, _WORKER, wid)

    def _arrive(self, gid: int) -> None:
        g = self._in_flight.pop(gid)
        if self._measuring():
            self.groups_made += 1
        # the fetcher never admits a record already past the staleness cap
        if self.current_v - g.version > self.cfg.staleness_cap:
            if self._measuring():
                self.dropped_stale_unused += 1
            return
        self.pool.append(g)
        self._enforce_capacity()
        if self._trainer_free:
            self._try_step()

    # -- trainer -------------------------------------------------------------------

    def _try_step(self) -> None:
        cfg = self.cfg
        chosen = self._select()
        if chosen is None:
            self._trainer_free = True
            return

        # only the part of the wait that falls inside the measurement window counts
        idle = max(0.0, self.t - max(self._idle_since, self.measure_from))

        for g in chosen:
            if self.current_v - g.version > cfg.staleness_cap:
                self.violations.append(
                    f"staleness {self.current_v - g.version} > {cfg.staleness_cap} at t={self.t}"
                )
            if g.reuse + 1 > cfg.reuse_passes:
                self.violations.append(
                    f"pass {g.reuse + 1} > {cfg.reuse_passes} at t={self.t}"
                )
        if len(set(id(g) for g in chosen)) != len(chosen):
            self.violations.append(f"duplicate group in one batch at t={self.t}")

        eligible_now = sum(1 for g in self.pool if self._eligible(g))
        fresh = sum(1 for g in chosen if g.reuse == 0)
        stal = sum(max(0, self.current_v - g.version) for g in chosen) / len(chosen)
        for g in chosen:
            g.reuse += 1

        dur = self.rng.lognormal(cfg.step_seconds, cfg.step_cv)
        self.step += 1
        self._trainer_free = False

        if self._measuring():
            self.trainer_idle += idle
            self.trainer_busy += dur
            self.emits += len(chosen)
            self.reuse_emits += len(chosen) - fresh
            self.steps.append(
                StepRecord(
                    t=self.t,
                    step=self.step,
                    version=self.current_v,
                    fresh=fresh,
                    reused=len(chosen) - fresh,
                    eligible_pool=eligible_now,
                    pool_total=len(self.pool),
                    idle_before=idle,
                    mean_staleness=stal,
                )
            )
        self._push(self.t + dur, _TRAINER, 0)

    def _trainer_done(self) -> None:
        cfg = self.cfg
        if cfg.publish_every_steps > 0 and self.step % cfg.publish_every_steps == 0:
            self.current_v += 1
            self._evict()          # publishing evicts everything past the staleness cap
            self._enforce_capacity()
        self._evict()              # reuse-exhausted groups never hold capacity
        self._idle_since = self.t
        self._try_step()

    # -- driver --------------------------------------------------------------------

    def run(self) -> RunResult:
        for w in self.workers:
            self._push(0.0, _WORKER, w.wid)
        self._idle_since = 0.0
        self._try_step()

        horizon = self.cfg.horizon_seconds
        while self._heap:
            t, kind, _, payload = self._heap[0]
            if t > horizon:
                break
            heapq.heappop(self._heap)
            self.t = t
            if kind == _ARRIVE:
                self._arrive(payload)
            elif kind == _WORKER:
                self._worker_event(payload)
            else:
                self._trainer_done()

        self.t = min(self.t, horizon)
        return RunResult(
            config=self.cfg,
            steps=self.steps,
            metrics=self._metrics(),
            violations=self.violations,
        )

    # -- metrics -------------------------------------------------------------------

    def _metrics(self) -> dict:
        cfg = self.cfg
        window = max(1e-9, self.t - self.measure_from)
        n = len(self.steps)

        def pct(values: list[float], q: float) -> float:
            if not values:
                return 0.0
            s = sorted(values)
            if len(s) == 1:
                return s[0]
            pos = q / 100.0 * (len(s) - 1)
            lo = int(pos)
            hi = min(lo + 1, len(s) - 1)
            return s[lo] + (s[hi] - s[lo]) * (pos - lo)

        pools = [float(r.eligible_pool) for r in self.steps]
        idles = [r.idle_before for r in self.steps]
        fresh_total = sum(r.fresh for r in self.steps)
        reuse_total = sum(r.reused for r in self.steps)
        consumed = max(1, fresh_total + reuse_total)

        steps_per_hour = n / window * 3600.0
        mb = sum(w.mb_pulled for w in self.workers)
        worker_hours = cfg.n_macs * window / 3600.0
        gpu_hours = window / 3600.0
        cost = gpu_hours * cfg.gpu_usd_per_hour + worker_hours * cfg.mac_usd_per_hour

        made = max(1, self.groups_made)
        return {
            "steps": float(n),
            "steps_per_hour": steps_per_hour,
            "episodes_per_hour": steps_per_hour * cfg.batch_groups * cfg.group_size,
            "fresh_frac": fresh_total / consumed,
            "reused_frac": reuse_total / consumed,
            "mean_reuse_passes": self.emits / max(1, self.emits - self.reuse_emits),
            "eligible_pool_median": pct(pools, 50),
            "eligible_pool_p25": pct(pools, 25),
            "eligible_pool_p75": pct(pools, 75),
            "mean_staleness": (
                sum(r.mean_staleness for r in self.steps) / n if n else 0.0
            ),
            "trainer_idle_per_step": (self.trainer_idle / n if n else 0.0),
            "trainer_idle_frac": self.trainer_idle / max(1e-9, self.trainer_idle + self.trainer_busy),
            "trainer_utilization": self.trainer_busy / max(1e-9, self.trainer_idle + self.trainer_busy),
            "idle_p90_per_step": pct(idles, 90),
            "groups_made_per_hour": made / window * 3600.0,
            # the honest "wasted work" number: groups that were never trained on at all
            "wasted_group_frac": (self.dropped_stale_unused + self.dropped_capacity_unused) / made,
            "discard_stale_frac": self.dropped_stale_unused / made,
            "discard_capacity_frac": self.dropped_capacity / made,
            "discard_capacity_unused_frac": self.dropped_capacity_unused / made,
            "retired_exhausted_frac": self.retired_exhausted / made,
            "weight_mb_per_worker_hour": mb / max(1e-9, worker_hours),
            "weight_gb_total": mb / 1024.0,
            "usd_per_hour": cost / max(1e-9, gpu_hours),
            "usd_per_step": cost / max(1, n),
            "usd_per_1k_episodes": cost / max(1.0, n * cfg.batch_groups * cfg.group_size) * 1000.0,
            "worker_busy_frac": (
                sum(w.busy_seconds for w in self.workers) / max(1e-9, cfg.n_macs * window)
            ),
            "worker_pull_frac": (
                sum(w.pull_seconds for w in self.workers) / max(1e-9, cfg.n_macs * window)
            ),
            "worker_down_frac": (
                sum(w.down_seconds for w in self.workers) / max(1e-9, cfg.n_macs * window)
            ),
        }


# ----------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------


def run_once(cfg: Config) -> RunResult:
    """One deterministic run. Same config and seed gives the same numbers."""
    return Sim(cfg).run()


def monte_carlo(cfg: Config, n_runs: int = 20, ci: float = 90.0) -> dict:
    """`n_runs` runs at seeds cfg.seed .. cfg.seed+n_runs-1.

    Returns {metric: {"mean", "lo", "hi", "values"}} where lo/hi are the central
    `ci` percentile band across runs.
    """
    import numpy as np

    runs = [run_once(replace(cfg, seed=cfg.seed + i)) for i in range(max(1, n_runs))]
    keys = runs[0].metrics.keys()
    half = (100.0 - ci) / 2.0
    out = {}
    for k in keys:
        vals = np.array([r.metrics[k] for r in runs], dtype=float)
        out[k] = {
            "mean": float(vals.mean()),
            "lo": float(np.percentile(vals, half)),
            "hi": float(np.percentile(vals, 100.0 - half)),
            "values": [float(v) for v in vals],
        }
    return out

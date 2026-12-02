// Stoa Fleet Planner - simulation core, JavaScript port.
//
// This is a line-for-line port of fleet_sim/sim.py. The Python version is canonical:
// tools/crosscheck.py runs both and asserts they agree, and CI fails if they drift.
// Keep any change to one in step with the other.
//
// UNOFFICIAL. Estimated, not measured.

// ---------------------------------------------------------------- rng (mulberry32)

export class Rng {
  constructor(seed) {
    this._s = seed >>> 0;
    this._spare = null;
  }
  random() {
    this._s = (this._s + 0x6d2b79f5) >>> 0;
    let t = this._s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  normal() {
    if (this._spare !== null) {
      const z = this._spare;
      this._spare = null;
      return z;
    }
    const u1 = this.random() || 1e-12;
    const u2 = this.random();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    this._spare = r * Math.sin(2.0 * Math.PI * u2);
    return r * Math.cos(2.0 * Math.PI * u2);
  }
  lognormal(mean, cv) {
    if (mean <= 0) return 0;
    if (cv <= 0) return mean;
    const s2 = Math.log(1 + cv * cv);
    const s = Math.sqrt(s2);
    const mu = Math.log(mean) - 0.5 * s2;
    return Math.exp(mu + s * this.normal());
  }
  exponential(mean) {
    if (mean <= 0) return 0;
    return -mean * Math.log(this.random() || 1e-12);
  }
}

// ---------------------------------------------------------------- config

// PUBLISHED values come from the sources (see SPEC.md s2); the rest are assumptions.
export const DEFAULTS = {
  n_macs: 14,
  groups_per_sweep: 8,
  group_size: 8,
  sweep_seconds: 486.0,
  sweep_cv: 0.15,
  downtime_prob: 0.02,
  downtime_seconds: 300.0,

  batch_groups: 32,
  staleness_cap: 3,
  reuse_passes: 3,
  publish_every_steps: 4,
  step_seconds: 140.0,
  step_cv: 0.05,
  buffer_capacity: 256,

  bandwidth_mbps: 100.0,
  delta_mb: 82.0,
  anchor_mb: 9015.0,
  anchor_every: 20,
  adoption_lag_seconds: 0.0,

  gpu_usd_per_hour: 0.0,
  mac_usd_per_hour: 0.0,

  horizon_seconds: 6 * 3600,
  warmup_seconds: 3600,
  seed: 0,
};

export function makeConfig(over = {}) {
  return { ...DEFAULTS, ...over };
}

const maxReuse = (cfg) => Math.max(0, cfg.reuse_passes - 1);

// ---------------------------------------------------------------- min-heap

// ordered by (t, kind, tick) exactly as Python's heapq orders the same tuples
class Heap {
  constructor() {
    this.a = [];
  }
  get size() {
    return this.a.length;
  }
  static _lt(x, y) {
    if (x[0] !== y[0]) return x[0] < y[0];
    if (x[1] !== y[1]) return x[1] < y[1];
    return x[2] < y[2];
  }
  push(item) {
    const a = this.a;
    a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (Heap._lt(a[i], a[p])) {
        [a[i], a[p]] = [a[p], a[i]];
        i = p;
      } else break;
    }
  }
  peek() {
    return this.a[0];
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < a.length && Heap._lt(a[l], a[m])) m = l;
        if (r < a.length && Heap._lt(a[r], a[m])) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]];
        i = m;
      }
    }
    return top;
  }
}

const ARRIVE = 0,
  WORKER = 1,
  TRAINER = 2;

// ---------------------------------------------------------------- the simulation

export function runOnce(cfg) {
  cfg = makeConfig(cfg);
  const rng = new Rng(cfg.seed);
  const heap = new Heap();
  let tick = 0;
  const push = (t, kind, payload) => heap.push([t, kind, ++tick, payload]);

  let t = 0.0;
  let currentV = 0;
  let step = 0;
  let pool = [];
  let trainerFree = true;
  let idleSince = 0.0;
  const inFlight = new Map();
  let nextGid = 0;

  const workers = [];
  for (let i = 0; i < cfg.n_macs; i++) {
    workers.push({
      wid: i,
      localV: 0,
      seq: 0,
      polled: false,
      busy: 0,
      pull: 0,
      down: 0,
      mb: 0,
    });
  }

  const steps = [];
  const violations = [];
  let groupsMade = 0,
    droppedStaleUnused = 0,
    droppedStaleUsed = 0,
    retiredExhausted = 0,
    droppedCapacity = 0,
    droppedCapacityUnused = 0,
    emits = 0,
    reuseEmits = 0,
    trainerIdle = 0,
    trainerBusy = 0;

  const measureFrom = cfg.warmup_seconds;
  const measuring = () => t >= measureFrom;

  const eligible = (g) =>
    currentV - g.version <= cfg.staleness_cap && g.reuse <= maxReuse(cfg);

  function evict() {
    const keep = [];
    for (const g of pool) {
      const tooStale = currentV - g.version > cfg.staleness_cap;
      const exhausted = g.reuse > maxReuse(cfg);
      if (tooStale) {
        if (measuring()) {
          if (g.reuse === 0) droppedStaleUnused++;
          else droppedStaleUsed++;
        }
      } else if (exhausted) {
        if (measuring()) retiredExhausted++;
      } else keep.push(g);
    }
    pool = keep;
  }

  function enforceCapacity() {
    const over = pool.length - cfg.buffer_capacity;
    if (over <= 0) return;
    pool.sort(
      (a, b) => a.version - b.version || a.worker - b.worker || a.seq - b.seq
    );
    const dropped = pool.slice(0, over);
    pool = pool.slice(over);
    if (measuring()) {
      droppedCapacity += dropped.length;
      for (const g of dropped) if (g.reuse === 0) droppedCapacityUnused++;
    }
  }

  function roundRobin(groups, want, cmp) {
    if (want <= 0 || groups.length === 0) return [];
    const per = new Map();
    for (const g of groups) {
      if (!per.has(g.worker)) per.set(g.worker, []);
      per.get(g.worker).push(g);
    }
    for (const lst of per.values()) lst.sort(cmp);
    const order = [...per.keys()].sort((a, b) => a - b);
    const out = [];
    let idx = 0;
    for (;;) {
      let took = false;
      for (const w of order) {
        const lst = per.get(w);
        if (idx < lst.length) {
          out.push(lst[idx]);
          took = true;
          if (out.length === want) return out;
        }
      }
      if (!took) break;
      idx++;
    }
    return out;
  }

  function select() {
    const n = cfg.batch_groups;
    const elig = pool.filter(eligible);
    if (elig.length < n) return null;
    const fresh = elig.filter((g) => g.reuse === 0);
    let chosen = roundRobin(
      fresh,
      n,
      (a, b) => b.version - a.version || a.seq - b.seq
    );
    if (chosen.length < n) {
      const reusable = elig.filter((g) => g.reuse > 0);
      const cost = (g) => Math.max(0, currentV - g.version) * g.reuse;
      chosen = chosen.concat(
        roundRobin(
          reusable,
          n - chosen.length,
          (a, b) =>
            cost(a) - cost(b) ||
            a.reuse - b.reuse ||
            b.version - a.version ||
            a.seq - b.seq
        )
      );
    }
    return chosen.length === n ? chosen : null;
  }

  function pullMb(w) {
    const behind = currentV - w.localV;
    if (behind <= 0) return 0;
    const crossed =
      cfg.anchor_every > 0 &&
      Math.floor(currentV / cfg.anchor_every) >
        Math.floor(w.localV / cfg.anchor_every);
    if (crossed) return cfg.anchor_mb + (currentV % cfg.anchor_every) * cfg.delta_mb;
    return behind * cfg.delta_mb;
  }

  function workerEvent(wid) {
    const w = workers[wid];

    if (cfg.adoption_lag_seconds > 0 && !w.polled) {
      w.polled = true;
      push(t + rng.random() * cfg.adoption_lag_seconds, WORKER, wid);
      return;
    }
    w.polled = false;

    const mb = pullMb(w);
    if (mb > 0) {
      const secs = (mb * 8.0) / cfg.bandwidth_mbps;
      w.localV = currentV;
      if (measuring()) {
        w.mb += mb;
        w.pull += secs;
      }
      push(t + secs, WORKER, wid);
      return;
    }

    if (cfg.downtime_prob > 0 && rng.random() < cfg.downtime_prob) {
      const secs = rng.exponential(cfg.downtime_seconds);
      if (measuring()) w.down += secs;
      push(t + secs, WORKER, wid);
      return;
    }

    const dur = rng.lognormal(cfg.sweep_seconds, cfg.sweep_cv);
    const latched = w.localV;
    if (measuring()) w.busy += dur;
    const per = cfg.groups_per_sweep > 0 ? dur / cfg.groups_per_sweep : dur;
    for (let i = 0; i < cfg.groups_per_sweep; i++) {
      w.seq += 1;
      const gid = nextGid++;
      inFlight.set(gid, { version: latched, worker: wid, seq: w.seq, reuse: 0 });
      push(t + per * (i + 1), ARRIVE, gid);
    }
    push(t + dur, WORKER, wid);
  }

  function arrive(gid) {
    const g = inFlight.get(gid);
    inFlight.delete(gid);
    if (measuring()) groupsMade++;
    if (currentV - g.version > cfg.staleness_cap) {
      if (measuring()) droppedStaleUnused++;
      return;
    }
    pool.push(g);
    enforceCapacity();
    if (trainerFree) tryStep();
  }

  function tryStep() {
    const chosen = select();
    if (chosen === null) {
      trainerFree = true;
      return;
    }

    const idle = Math.max(0, t - Math.max(idleSince, measureFrom));

    for (const g of chosen) {
      if (currentV - g.version > cfg.staleness_cap)
        violations.push(`staleness ${currentV - g.version} > ${cfg.staleness_cap}`);
      if (g.reuse + 1 > cfg.reuse_passes)
        violations.push(`pass ${g.reuse + 1} > ${cfg.reuse_passes}`);
    }
    if (new Set(chosen).size !== chosen.length) violations.push("duplicate group");

    const eligibleNow = pool.filter(eligible).length;
    const fresh = chosen.filter((g) => g.reuse === 0).length;
    let stal = 0;
    for (const g of chosen) stal += Math.max(0, currentV - g.version);
    stal /= chosen.length;
    for (const g of chosen) g.reuse += 1;

    const dur = rng.lognormal(cfg.step_seconds, cfg.step_cv);
    step += 1;
    trainerFree = false;

    if (measuring()) {
      trainerIdle += idle;
      trainerBusy += dur;
      emits += chosen.length;
      reuseEmits += chosen.length - fresh;
      steps.push({
        t,
        step,
        version: currentV,
        fresh,
        reused: chosen.length - fresh,
        eligible_pool: eligibleNow,
        pool_total: pool.length,
        idle_before: idle,
        mean_staleness: stal,
      });
    }
    push(t + dur, TRAINER, 0);
  }

  function trainerDone() {
    if (cfg.publish_every_steps > 0 && step % cfg.publish_every_steps === 0) {
      currentV += 1;
      evict();
      enforceCapacity();
    }
    evict();
    idleSince = t;
    tryStep();
  }

  // ---- driver
  for (const w of workers) push(0.0, WORKER, w.wid);
  tryStep();

  const horizon = cfg.horizon_seconds;
  while (heap.size) {
    const top = heap.peek();
    if (top[0] > horizon) break;
    const [tt, kind, , payload] = heap.pop();
    t = tt;
    if (kind === ARRIVE) arrive(payload);
    else if (kind === WORKER) workerEvent(payload);
    else trainerDone();
  }
  t = Math.min(t, horizon);

  // ---- metrics
  const window = Math.max(1e-9, t - measureFrom);
  const n = steps.length;
  const pct = (vals, q) => {
    if (!vals.length) return 0;
    const s = [...vals].sort((a, b) => a - b);
    if (s.length === 1) return s[0];
    const pos = (q / 100) * (s.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, s.length - 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };

  const pools = steps.map((r) => r.eligible_pool);
  const idles = steps.map((r) => r.idle_before);
  const freshTotal = steps.reduce((a, r) => a + r.fresh, 0);
  const reuseTotal = steps.reduce((a, r) => a + r.reused, 0);
  const consumed = Math.max(1, freshTotal + reuseTotal);

  const stepsPerHour = (n / window) * 3600;
  const mb = workers.reduce((a, w) => a + w.mb, 0);
  const workerHours = (cfg.n_macs * window) / 3600;
  const gpuHours = window / 3600;
  const cost = gpuHours * cfg.gpu_usd_per_hour + workerHours * cfg.mac_usd_per_hour;
  const made = Math.max(1, groupsMade);

  const metrics = {
    steps: n,
    steps_per_hour: stepsPerHour,
    episodes_per_hour: stepsPerHour * cfg.batch_groups * cfg.group_size,
    fresh_frac: freshTotal / consumed,
    reused_frac: reuseTotal / consumed,
    mean_reuse_passes: emits / Math.max(1, emits - reuseEmits),
    eligible_pool_median: pct(pools, 50),
    eligible_pool_p25: pct(pools, 25),
    eligible_pool_p75: pct(pools, 75),
    mean_staleness: n ? steps.reduce((a, r) => a + r.mean_staleness, 0) / n : 0,
    trainer_idle_per_step: n ? trainerIdle / n : 0,
    trainer_idle_frac: trainerIdle / Math.max(1e-9, trainerIdle + trainerBusy),
    trainer_utilization: trainerBusy / Math.max(1e-9, trainerIdle + trainerBusy),
    idle_p90_per_step: pct(idles, 90),
    groups_made_per_hour: (made / window) * 3600,
    wasted_group_frac: (droppedStaleUnused + droppedCapacityUnused) / made,
    discard_stale_frac: droppedStaleUnused / made,
    discard_capacity_frac: droppedCapacity / made,
    discard_capacity_unused_frac: droppedCapacityUnused / made,
    retired_exhausted_frac: retiredExhausted / made,
    weight_mb_per_worker_hour: mb / Math.max(1e-9, workerHours),
    weight_gb_total: mb / 1024,
    usd_per_hour: cost / Math.max(1e-9, gpuHours),
    usd_per_step: cost / Math.max(1, n),
    usd_per_1k_episodes:
      (cost / Math.max(1, n * cfg.batch_groups * cfg.group_size)) * 1000,
    worker_busy_frac:
      workers.reduce((a, w) => a + w.busy, 0) / Math.max(1e-9, cfg.n_macs * window),
    worker_pull_frac:
      workers.reduce((a, w) => a + w.pull, 0) / Math.max(1e-9, cfg.n_macs * window),
    worker_down_frac:
      workers.reduce((a, w) => a + w.down, 0) / Math.max(1e-9, cfg.n_macs * window),
  };

  return { config: cfg, steps, metrics, violations };
}

export function monteCarlo(cfg, nRuns = 12, ci = 90) {
  cfg = makeConfig(cfg);
  const runs = [];
  for (let i = 0; i < Math.max(1, nRuns); i++)
    runs.push(runOnce({ ...cfg, seed: cfg.seed + i }));
  const half = (100 - ci) / 2;
  const pctOf = (vals, q) => {
    const s = [...vals].sort((a, b) => a - b);
    if (s.length === 1) return s[0];
    const pos = (q / 100) * (s.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, s.length - 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  const out = {};
  for (const k of Object.keys(runs[0].metrics)) {
    const vals = runs.map((r) => r.metrics[k]);
    out[k] = {
      mean: vals.reduce((a, b) => a + b, 0) / vals.length,
      lo: pctOf(vals, half),
      hi: pctOf(vals, 100 - half),
      values: vals,
    };
  }
  out.__lastRun = runs[0];
  return out;
}

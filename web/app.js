// Stoa Fleet Planner - UI. No dependencies, no network, no storage.
// UNOFFICIAL. Estimated, not measured.

import { DEFAULTS, makeConfig, monteCarlo, runOnce } from "./sim.js";

// ----------------------------------------------------------------- control spec
// kind: "published" = the sources state this number; "assumed" = they do not (SPEC.md s4)

const GROUPS = [
  {
    legend: "Fleet",
    controls: [
      { key: "n_macs", label: "Mac workers", min: 1, max: 64, step: 1, kind: "published",
        note: "The published run used 14." },
      { key: "sweep_seconds", label: "Mean sweep time per Mac", min: 120, max: 2400, step: 10,
        unit: "s", kind: "published",
        note: "486 s for one M4 Pro at 64 streams. The fit needs ~893 s as a fleet average." },
      { key: "groups_per_sweep", label: "Groups per sweep", min: 1, max: 16, step: 1,
        kind: "published", note: "G=8 on a 44 GB+ Mac; G=4 or 1-2 on smaller tiers." },
      { key: "group_size", label: "Rollouts per group (n)", min: 1, max: 32, step: 1,
        kind: "published" },
      { key: "downtime_prob", label: "Chance a Mac drops out per sweep", min: 0, max: 0.3,
        step: 0.005, fmt: "pct", kind: "assumed" },
      { key: "adoption_lag_seconds", label: "Weight adoption lag", min: 0, max: 900, step: 10,
        unit: "s", kind: "assumed",
        note: "How long a worker can run before it notices a new version." },
    ],
  },
  {
    legend: "Trainer",
    controls: [
      { key: "batch_groups", label: "Groups per optimizer step", min: 4, max: 128, step: 1,
        kind: "published", note: "32, all or nothing." },
      { key: "staleness_cap", label: "Staleness cap", min: 0, max: 16, step: 1,
        unit: " versions", kind: "published" },
      { key: "reuse_passes", label: "Training passes per group", min: 1, max: 8, step: 1,
        kind: "published", note: "3 published passes = DRL_MAX_REUSE 2." },
      { key: "publish_every_steps", label: "Publish weights every", min: 1, max: 16, step: 1,
        unit: " steps", kind: "published" },
      { key: "step_seconds", label: "Trainer step time", min: 20, max: 400, step: 5,
        unit: "s", kind: "published" },
      { key: "buffer_capacity", label: "Replay buffer capacity", min: 32, max: 1024, step: 8,
        unit: " groups", kind: "published" },
    ],
  },
  {
    legend: "Weight transfer",
    controls: [
      { key: "bandwidth_mbps", label: "Per-worker download", min: 5, max: 1000, step: 5,
        unit: " Mbps", kind: "assumed", note: '"Roughly 100 Mbps" is a global median, not a fleet mean.' },
      { key: "delta_mb", label: "Delta size", min: 1, max: 600, step: 1, unit: " MB",
        kind: "published", note: "Median 82 MB, ~110x smaller than a full checkpoint." },
      { key: "anchor_mb", label: "Full anchor size", min: 500, max: 20000, step: 100,
        unit: " MB", kind: "published", note: "9,015 MB in int8." },
      { key: "anchor_every", label: "Anchor every", min: 1, max: 60, step: 1,
        unit: " versions", kind: "published" },
    ],
  },
  {
    legend: "Cost",
    controls: [
      { key: "gpu_usd_per_hour", label: "GPU price", min: 0, max: 30, step: 0.1, fmt: "usd",
        kind: "assumed", note: "Your number. Nothing is published." },
      { key: "mac_usd_per_hour", label: "Price per Mac", min: 0, max: 3, step: 0.01, fmt: "usd",
        kind: "assumed", note: "Zero if you already own them." },
    ],
  },
];

const PRESET_PUBLISHED = {
  n_macs: 14, groups_per_sweep: 8, group_size: 8, sweep_seconds: 486,
  batch_groups: 32, staleness_cap: 3, reuse_passes: 3, publish_every_steps: 4,
  step_seconds: 140, buffer_capacity: 256,
  bandwidth_mbps: 100, delta_mb: 82, anchor_mb: 9015, anchor_every: 20,
  adoption_lag_seconds: 0, downtime_prob: 0.02,
};

// the one value calibrate.py fits, so the page can show the configuration that
// actually reproduces the published 51% fresh share
const PRESET_CALIBRATED = { ...PRESET_PUBLISHED, sweep_seconds: 893 };

const state = makeConfig({ ...PRESET_PUBLISHED, horizon_seconds: 6 * 3600, warmup_seconds: 3600 });
let mcRuns = 10;

// ----------------------------------------------------------------- formatting

const fmtVal = (c, v) => {
  if (c.fmt === "pct") return (v * 100).toFixed(1) + "%";
  if (c.fmt === "usd") return "$" + v.toFixed(2);
  const s = Number.isInteger(v) ? String(v) : v.toFixed(v < 10 ? 2 : 0);
  return s + (c.unit || "");
};
const pct = (x) => (x * 100).toFixed(x < 0.1 ? 1 : 0) + "%";
const num = (x, d = 0) => x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

// ----------------------------------------------------------------- build controls

const controlsEl = document.getElementById("controls");
for (const g of GROUPS) {
  const fs = document.createElement("fieldset");
  const lg = document.createElement("legend");
  lg.textContent = g.legend;
  fs.appendChild(lg);
  for (const c of g.controls) {
    const d = document.createElement("div");
    d.className = "ctl";
    const badge = c.kind === "published"
      ? '<span class="pub" title="A number the sources state">published</span>'
      : '<span class="asm" title="Not stated in any source - a guess you should change">assumed</span>';
    d.innerHTML =
      `<div class="row"><label for="i-${c.key}">${c.label}${badge}</label>` +
      `<span class="val" id="v-${c.key}"></span></div>` +
      `<input type="range" id="i-${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" />` +
      (c.note ? `<div class="note">${c.note}</div>` : "");
    fs.appendChild(d);
    const input = d.querySelector("input");
    input.value = state[c.key];
    d.querySelector(".val").textContent = fmtVal(c, state[c.key]);
    input.addEventListener("input", () => {
      state[c.key] = parseFloat(input.value);
      d.querySelector(".val").textContent = fmtVal(c, state[c.key]);
      schedule();
    });
    c._input = input;
    c._val = d.querySelector(".val");
  }
  controlsEl.appendChild(fs);
}

const allControls = GROUPS.flatMap((g) => g.controls);
function syncControls() {
  for (const c of allControls) {
    c._input.value = state[c.key];
    c._val.textContent = fmtVal(c, state[c.key]);
  }
}
function applyPreset(p) {
  Object.assign(state, p);
  syncControls();
  schedule();
}
document.getElementById("preset").onclick = () => applyPreset(PRESET_PUBLISHED);
document.getElementById("calibrated").onclick = () => applyPreset(PRESET_CALIBRATED);
document.getElementById("reset").onclick = () => applyPreset(DEFAULTS);

const runsInput = document.getElementById("runs");
runsInput.addEventListener("input", () => {
  mcRuns = parseInt(runsInput.value, 10);
  document.getElementById("runs-v").textContent = String(mcRuns);
  schedule();
});

// ----------------------------------------------------------------- compute

let timer = null;
function schedule() {
  document.getElementById("kpis").classList.add("busy");
  clearTimeout(timer);
  timer = setTimeout(compute, 90);
}

function compute() {
  const mc = monteCarlo(state, mcRuns);
  renderKpis(mc);
  renderVerdict(mc);
  drawTrace(mc.__lastRun);

  // sweep over fleet size, at a shorter horizon so the page stays responsive
  const maxN = Math.max(16, Math.ceil(state.n_macs * 1.6));
  const pts = [];
  const stride = Math.max(1, Math.round(maxN / 16));
  for (let n = stride; n <= maxN; n += stride) {
    const m = monteCarlo(
      { ...state, n_macs: n, horizon_seconds: 4 * 3600, warmup_seconds: 1800 },
      Math.min(4, mcRuns)
    );
    pts.push({
      n,
      fresh: m.fresh_frac.mean,
      util: m.trainer_utilization.mean,
      wasted: m.wasted_group_frac.mean,
      stale: m.discard_stale_frac.mean,
    });
  }
  drawMix(pts);
  drawUtil(pts);
  document.getElementById("kpis").classList.remove("busy");
}

// ----------------------------------------------------------------- KPIs

function renderKpis(mc) {
  const cards = [
    ["Fresh share of batch", pct(mc.fresh_frac.mean), pct(mc.fresh_frac.lo) + "-" + pct(mc.fresh_frac.hi)],
    ["Reused share", pct(mc.reused_frac.mean), "mean " + mc.mean_reuse_passes.mean.toFixed(2) + " passes/group"],
    ["Trainer utilization", pct(mc.trainer_utilization.mean),
      mc.trainer_idle_per_step.mean.toFixed(1) + " s wait per step"],
    ["Optimizer steps/hour", num(mc.steps_per_hour.mean, 1),
      num(mc.steps_per_hour.lo, 1) + "-" + num(mc.steps_per_hour.hi, 1)],
    ["Episodes/hour", num(mc.episodes_per_hour.mean), state.batch_groups * state.group_size + " per step"],
    ["Median eligible pool", num(mc.eligible_pool_median.mean),
      "draws " + state.batch_groups + " - model runs high"],
    ["Groups never trained on", pct(mc.wasted_group_frac.mean),
      pct(mc.discard_stale_frac.mean) + " of it too stale", mc.wasted_group_frac.mean > 0.25],
    ["Mean staleness", mc.mean_staleness.mean.toFixed(2) + " ver",
      "cap " + state.staleness_cap],
    ["Weight pull per Mac", num(mc.weight_mb_per_worker_hour.mean) + " MB/h",
      pct(mc.worker_pull_frac.mean) + " of worker time"],
    ["Cost per hour", "$" + mc.usd_per_hour.mean.toFixed(2),
      "$" + mc.usd_per_step.mean.toFixed(3) + " per step"],
    ["Cost per 1k episodes", "$" + mc.usd_per_1k_episodes.mean.toFixed(2), ""],
    ["Mac busy time", pct(mc.worker_busy_frac.mean), "generating rollouts"],
  ];
  document.getElementById("kpis").innerHTML = cards
    .map(([k, v, ci, flag]) =>
      `<div class="kpi${flag ? " flag" : ""}"><div class="k">${k}</div>` +
      `<div class="v">${v}</div><div class="ci">${ci || "&nbsp;"}</div></div>`)
    .join("");
}

function renderVerdict(mc) {
  const util = mc.trainer_utilization.mean;
  const wasted = mc.wasted_group_frac.mean;
  const fresh = mc.fresh_frac.mean;
  let msg;
  if (util < 0.9) {
    const need = Math.ceil(state.n_macs / Math.max(0.05, util)) - state.n_macs;
    msg = `<b>The GPU is starved.</b> It sits idle ${pct(1 - util)} of the time waiting for
      rollouts, so you are paying for a trainer that is not training. Roughly ${need} more Macs at
      this per-Mac rate would close the gap, or lower the batch size, or widen the caps so more of
      the pool stays usable.`;
  } else if (wasted > 0.2) {
    msg = `<b>The fleet is over-provisioned.</b> The trainer is saturated at ${pct(util)}, but
      ${pct(wasted)} of generated groups are thrown away before they are ever trained on. Those Macs
      are doing work nobody consumes — shrink the fleet, raise the batch size, or grow the buffer.`;
  } else {
    msg = `<b>Roughly balanced.</b> The trainer runs ${pct(util)} of the time and ${pct(wasted)} of
      generated groups go unused, with ${pct(fresh)} of each batch fresh. This is the region the
      published run sat in.`;
  }
  document.getElementById("verdict").innerHTML =
    msg + ` <span style="color:var(--ink-faint)">Simulated, not measured; ${mcRuns} seeded run${mcRuns > 1 ? "s" : ""}.</span>`;
}

// ----------------------------------------------------------------- charts

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function setup(id) {
  const cv = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 900;
  const h = 290;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  cv.style.height = h + "px";
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}

function axes(g, w, h, pad, xlab, ylab) {
  g.strokeStyle = css("--line");
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(pad.l, pad.t);
  g.lineTo(pad.l, h - pad.b);
  g.lineTo(w - pad.r, h - pad.b);
  g.stroke();
  g.fillStyle = css("--ink-faint");
  g.font = "11px ui-sans-serif, system-ui, sans-serif";
  g.textAlign = "center";
  g.fillText(xlab, pad.l + (w - pad.l - pad.r) / 2, h - 6);
  g.save();
  g.translate(11, pad.t + (h - pad.t - pad.b) / 2);
  g.rotate(-Math.PI / 2);
  g.fillText(ylab, 0, 0);
  g.restore();
}

function gridY(g, w, pad, h, ticks, fmt) {
  g.font = "10.5px ui-monospace, monospace";
  g.textAlign = "right";
  for (const t of ticks) {
    const y = pad.t + (1 - t) * (h - pad.t - pad.b);
    g.strokeStyle = css("--line");
    g.globalAlpha = 0.55;
    g.beginPath();
    g.moveTo(pad.l, y);
    g.lineTo(w - pad.r, y);
    g.stroke();
    g.globalAlpha = 1;
    g.fillStyle = css("--ink-faint");
    g.fillText(fmt(t), pad.l - 6, y + 3.5);
  }
}

function drawMix(pts) {
  const { g, w, h } = setup("c-mix");
  const pad = { l: 46, r: 14, t: 12, b: 34 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  gridY(g, w, pad, h, [0, 0.25, 0.5, 0.75, 1], (t) => Math.round(t * 100) + "%");

  const bw = Math.max(3, (iw / pts.length) * 0.66);
  pts.forEach((p, i) => {
    const x = pad.l + (iw / pts.length) * (i + 0.5) - bw / 2;
    const fh = p.fresh * ih;
    g.fillStyle = css("--reused");
    g.fillRect(x, pad.t, bw, ih);
    g.fillStyle = css("--fresh");
    g.fillRect(x, pad.t + ih - fh, bw, fh);
    if (Math.abs(p.n - state.n_macs) <= 0.5 || (i > 0 && pts[i - 1].n < state.n_macs && p.n >= state.n_macs)) {
      g.strokeStyle = css("--ink-faint");
      g.lineWidth = 2;
      g.strokeRect(x - 1.5, pad.t - 1.5, bw + 3, ih + 3);
      g.lineWidth = 1;
    }
    if (pts.length <= 18 || i % 2 === 0) {
      g.fillStyle = css("--ink-faint");
      g.font = "10.5px ui-monospace, monospace";
      g.textAlign = "center";
      g.fillText(String(p.n), x + bw / 2, h - pad.b + 14);
    }
  });
  axes(g, w, h, pad, "Mac workers", "share of batch");
}

function drawUtil(pts) {
  const { g, w, h } = setup("c-util");
  const pad = { l: 46, r: 14, t: 12, b: 34 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  gridY(g, w, pad, h, [0, 0.25, 0.5, 0.75, 1], (t) => Math.round(t * 100) + "%");

  const X = (i) => pad.l + (iw / Math.max(1, pts.length - 1)) * i;
  const Y = (v) => pad.t + (1 - Math.min(1, Math.max(0, v))) * ih;

  const line = (field, color, dash) => {
    g.strokeStyle = color;
    g.lineWidth = 2;
    g.setLineDash(dash || []);
    g.beginPath();
    pts.forEach((p, i) => (i ? g.lineTo(X(i), Y(p[field])) : g.moveTo(X(i), Y(p[field]))));
    g.stroke();
    g.setLineDash([]);
  };
  line("util", css("--accent"));
  line("wasted", css("--idle"));
  line("stale", css("--reused"), [4, 3]);

  // marker for the current fleet size
  const idx = pts.reduce((best, p, i) =>
    Math.abs(p.n - state.n_macs) < Math.abs(pts[best].n - state.n_macs) ? i : best, 0);
  g.strokeStyle = css("--ink-faint");
  g.setLineDash([3, 3]);
  g.beginPath();
  g.moveTo(X(idx), pad.t);
  g.lineTo(X(idx), h - pad.b);
  g.stroke();
  g.setLineDash([]);

  g.fillStyle = css("--ink-faint");
  g.font = "10.5px ui-monospace, monospace";
  g.textAlign = "center";
  pts.forEach((p, i) => {
    if (pts.length <= 18 || i % 2 === 0) g.fillText(String(p.n), X(i), h - pad.b + 14);
  });
  axes(g, w, h, pad, "Mac workers", "fraction");
}

function drawTrace(run) {
  const { g, w, h } = setup("c-trace");
  const pad = { l: 46, r: 46, t: 12, b: 34 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  const steps = run.steps;
  if (!steps.length) {
    g.fillStyle = css("--ink-faint");
    g.font = "13px ui-sans-serif, system-ui, sans-serif";
    g.textAlign = "center";
    g.fillText("No optimizer step completed in the measured window — the trainer never filled a batch.",
      w / 2, h / 2);
    return;
  }
  const poolMax = Math.max(state.buffer_capacity, ...steps.map((s) => s.eligible_pool), 1);
  gridY(g, w, pad, h, [0, 0.25, 0.5, 0.75, 1], (t) => Math.round(t * state.batch_groups) + "");

  const X = (i) => pad.l + (iw / Math.max(1, steps.length - 1)) * i;

  // eligible pool, on its own scale (dashed so it reads apart from the fresh line)
  g.strokeStyle = css("--ink-faint");
  g.setLineDash([5, 4]);
  g.lineWidth = 1.5;
  g.beginPath();
  steps.forEach((s, i) => {
    const y = pad.t + (1 - s.eligible_pool / poolMax) * ih;
    i ? g.lineTo(X(i), y) : g.moveTo(X(i), y);
  });
  g.stroke();
  g.setLineDash([]);

  // fresh groups per batch
  g.strokeStyle = css("--fresh");
  g.lineWidth = 2;
  g.beginPath();
  steps.forEach((s, i) => {
    const y = pad.t + (1 - s.fresh / state.batch_groups) * ih;
    i ? g.lineTo(X(i), y) : g.moveTo(X(i), y);
  });
  g.stroke();

  // trainer waits, as spikes from the baseline
  const idleMax = Math.max(1, ...steps.map((s) => s.idle_before));
  g.strokeStyle = css("--idle");
  g.lineWidth = 1.5;
  g.beginPath();
  steps.forEach((s, i) => {
    if (s.idle_before <= 0) return;
    const y = h - pad.b - (s.idle_before / idleMax) * ih * 0.45;
    g.moveTo(X(i), h - pad.b);
    g.lineTo(X(i), y);
  });
  g.stroke();

  g.fillStyle = css("--ink-faint");
  g.font = "10.5px ui-monospace, monospace";
  g.textAlign = "left";
  g.fillText("pool max " + Math.round(poolMax), pad.l + 4, pad.t + 11);
  g.textAlign = "right";
  g.fillText("wait peak " + idleMax.toFixed(0) + "s", w - pad.r - 4, h - pad.b - 5);
  axes(g, w, h, pad, "optimizer step (after warm-up)", "groups in batch");
}

// ----------------------------------------------------------------- go

window.addEventListener("resize", () => schedule());
compute();

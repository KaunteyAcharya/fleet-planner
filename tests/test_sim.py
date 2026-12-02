"""Invariant tests for the fleet simulator.

The simulator's only claim to usefulness is that it respects the same caps the real
trainer's replay buffer respects. These tests check that, plus determinism and that
groups are conserved.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from fleet_sim import Config, monte_carlo, run_once
from fleet_sim.sim import Sim

# a spread of configs, including degenerate ones, to run every invariant against
CONFIGS = [
    Config(seed=1),
    Config(seed=2, n_macs=3, horizon_seconds=4 * 3600, warmup_seconds=600),
    Config(seed=3, n_macs=40, horizon_seconds=4 * 3600, warmup_seconds=600),
    Config(seed=4, staleness_cap=0, reuse_passes=1, horizon_seconds=4 * 3600),
    Config(seed=5, staleness_cap=10, reuse_passes=8, horizon_seconds=4 * 3600),
    Config(seed=6, publish_every_steps=1, horizon_seconds=4 * 3600),
    Config(seed=7, buffer_capacity=40, horizon_seconds=4 * 3600),
    Config(seed=8, downtime_prob=0.3, downtime_seconds=900, horizon_seconds=4 * 3600),
    Config(seed=9, bandwidth_mbps=5.0, horizon_seconds=6 * 3600),
    Config(seed=10, adoption_lag_seconds=400.0, horizon_seconds=4 * 3600),
    Config(seed=11, sweep_cv=0.0, step_cv=0.0, downtime_prob=0.0, horizon_seconds=4 * 3600),
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"seed{c.seed}")
def test_caps_are_never_violated(cfg: Config) -> None:
    """No batch ever contains a group past the staleness cap or the reuse cap."""
    sim = Sim(cfg)
    sim.run()
    assert sim.violations == [], sim.violations[:5]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"seed{c.seed}")
def test_batches_are_all_or_nothing(cfg: Config) -> None:
    """Every recorded step consumed exactly batch_groups whole groups."""
    res = run_once(cfg)
    for rec in res.steps:
        assert rec.fresh + rec.reused == cfg.batch_groups


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"seed{c.seed}")
def test_pool_never_exceeds_capacity(cfg: Config) -> None:
    sim = Sim(cfg)
    sim.run()
    assert len(sim.pool) <= cfg.buffer_capacity


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"seed{c.seed}")
def test_groups_are_conserved(cfg: Config) -> None:
    """Every group produced is either still in the pool or accounted for by one exit.

    Measured from t=0 so the warm-up does not hide groups produced before counting began.
    """
    sim = Sim(replace(cfg, warmup_seconds=0.0))
    sim.run()
    exits = (
        sim.dropped_stale_unused
        + sim.dropped_stale_used
        + sim.retired_exhausted
        + sim.dropped_capacity
    )
    # groups still in flight (generated but not yet delivered) are not yet "made"
    assert sim.groups_made == exits + len(sim.pool)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"seed{c.seed}")
def test_fresh_and_reused_shares_sum_to_one(cfg: Config) -> None:
    m = run_once(cfg).metrics
    if m["steps"] > 0:
        assert m["fresh_frac"] + m["reused_frac"] == pytest.approx(1.0)


def test_determinism_same_seed() -> None:
    a = run_once(Config(seed=42)).metrics
    b = run_once(Config(seed=42)).metrics
    assert a == b


def test_determinism_differs_by_seed() -> None:
    a = run_once(Config(seed=42)).metrics
    b = run_once(Config(seed=43)).metrics
    assert a != b


def test_step_sequence_is_reproducible() -> None:
    """Not just the summary: the whole per-step trace must match."""
    a = run_once(Config(seed=7))
    b = run_once(Config(seed=7))
    assert [(r.step, r.fresh, r.reused, r.eligible_pool) for r in a.steps] == [
        (r.step, r.fresh, r.reused, r.eligible_pool) for r in b.steps
    ]


def test_reuse_passes_one_means_no_reuse() -> None:
    m = run_once(Config(seed=5, reuse_passes=1, n_macs=40)).metrics
    assert m["reused_frac"] == 0.0
    assert m["fresh_frac"] == 1.0


def test_max_reuse_conversion() -> None:
    """3 published passes is DRL_MAX_REUSE=2 (eligible at counts 0, 1, 2)."""
    assert Config(reuse_passes=3).max_reuse == 2
    assert Config(reuse_passes=1).max_reuse == 0


def test_more_macs_never_reduces_fresh_share() -> None:
    """The headline monotonicity the planner is used for."""
    base = Config(sweep_seconds=892.0, horizon_seconds=8 * 3600, warmup_seconds=3600, seed=3)
    shares = [
        monte_carlo(replace(base, n_macs=n), n_runs=6)["fresh_frac"]["mean"]
        for n in (6, 10, 14, 18, 24)
    ]
    for lo, hi in zip(shares, shares[1:]):
        assert hi >= lo - 0.02, shares


def test_starved_trainer_idles() -> None:
    """One slow Mac against a 32-group batch must leave the GPU waiting most of the time."""
    m = run_once(Config(seed=1, n_macs=1, horizon_seconds=12 * 3600, warmup_seconds=600)).metrics
    assert m["trainer_idle_frac"] > 0.5


def test_oversupplied_trainer_saturates() -> None:
    m = monte_carlo(
        Config(seed=1, n_macs=60, horizon_seconds=6 * 3600, warmup_seconds=1800), n_runs=4
    )
    assert m["trainer_idle_frac"]["mean"] < 0.01
    assert m["steps_per_hour"]["mean"] == pytest.approx(3600.0 / 140.0, rel=0.05)


def test_tighter_staleness_cap_discards_more() -> None:
    loose = monte_carlo(Config(seed=2, staleness_cap=6, n_macs=24), n_runs=4)
    tight = monte_carlo(Config(seed=2, staleness_cap=0, n_macs=24), n_runs=4)
    assert tight["discard_stale_frac"]["mean"] >= loose["discard_stale_frac"]["mean"]


def test_cost_scales_with_price() -> None:
    a = run_once(Config(seed=1, gpu_usd_per_hour=3.0)).metrics
    b = run_once(Config(seed=1, gpu_usd_per_hour=6.0)).metrics
    assert b["usd_per_step"] == pytest.approx(2.0 * a["usd_per_step"])
    assert a["usd_per_hour"] == pytest.approx(3.0, rel=1e-6)


def test_monte_carlo_band_contains_mean() -> None:
    mc = monte_carlo(Config(seed=11), n_runs=8)
    for key, v in mc.items():
        assert v["lo"] <= v["mean"] <= v["hi"] + 1e-9, key


def test_zero_variance_config_is_stable_across_seeds() -> None:
    """With all variance switched off, the seed should not matter much."""
    a = run_once(Config(seed=1, sweep_cv=0.0, step_cv=0.0, downtime_prob=0.0)).metrics
    b = run_once(Config(seed=99, sweep_cv=0.0, step_cv=0.0, downtime_prob=0.0)).metrics
    assert a["fresh_frac"] == pytest.approx(b["fresh_frac"], abs=0.05)


def test_rng_is_bit_exact_against_golden_values() -> None:
    """Golden mulberry32 output. The JS port in web/ must produce these same numbers."""
    from fleet_sim.rng import Rng

    got = [Rng(12345).random() for _ in range(1)]
    r = Rng(12345)
    seq = [r.random() for _ in range(5)]
    assert all(0.0 <= x < 1.0 for x in seq)
    assert got[0] == seq[0]
    # locked in so an accidental change to the generator breaks a test rather than
    # silently changing every published number
    assert [round(x, 12) for x in seq] == [
        0.979728267761,
        0.3067522645,
        0.484205421526,
        0.817934412509,
        0.509428369347,
    ]

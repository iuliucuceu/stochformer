"""warmup -> constant -> (1-sqrt) cooldown, and its plateau trigger.

Why this schedule replaces the cosine: a cosine run whose EMA-val minimum lands at the
very end of the budget may be CAP-BOUND rather than converged, and under a cosine you
cannot tell those apart, because val falls BECAUSE the LR falls. At constant LR the
plateau test means what it says.

These tests pin: the shape, that the legacy cosine is untouched, that the
plateau BEGINS a cooldown rather than ending the run, and that a resume does not
forget an in-progress cooldown (which would anneal the model twice).
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.training.config import TrainConfig
from simreturn.training.loop import WsdController, _make_lr_schedule, resolve_cooldown


def _cfg(**kw):
    base = dict(lr_schedule_kind="wsd", learning_rate=1.5e-4, min_learning_rate=0.0,
                warmup_steps=2000, num_steps=400000)
    base.update(kw)
    return TrainConfig(**base)


# --- shape -----------------------------------------------------------------

def test_warmup_is_linear_and_reaches_the_peak():
    w = WsdController(_cfg())
    assert w.lr(0) == pytest.approx(0.0)
    assert w.lr(1000) == pytest.approx(0.75e-4, rel=1e-9)
    assert w.lr(2000) == pytest.approx(1.5e-4, rel=1e-9)


def test_constant_phase_is_flat_until_the_trigger():
    w = WsdController(_cfg())
    for s in (2000, 50_000, 399_999):
        assert w.lr(s) == pytest.approx(1.5e-4, rel=1e-12)
        assert w.phase(s) == "constant"


def test_cooldown_is_one_minus_sqrt_not_linear():
    w = WsdController(_cfg(cooldown_start_step=100_000, cooldown_steps=40_000))
    peak = 1.5e-4
    # At the MIDPOINT a linear decay would read 0.5; (1-sqrt) reads 1-sqrt(.5).
    assert w.lr(120_000) / peak == pytest.approx(1.0 - 0.5 ** 0.5, abs=1e-9)
    assert w.lr(110_000) / peak == pytest.approx(1.0 - 0.25 ** 0.5, abs=1e-9)
    assert w.lr(140_000) == pytest.approx(0.0, abs=1e-15)
    xs = np.arange(100_000, 140_001, 137)
    ys = np.array([w.lr(int(x)) for x in xs])
    assert np.all(np.diff(ys) <= 1e-15), "cooldown must be monotone non-increasing"


def test_lr_is_clamped_past_the_end_of_the_cooldown():
    w = WsdController(_cfg(cooldown_start_step=1000, cooldown_steps=500))
    assert w.lr(10_000) == pytest.approx(0.0, abs=1e-15)


def test_derived_cooldown_is_at_least_three_ema_time_constants():
    """param_ema_decay 0.9999 has a 10k time constant and the shipped model IS
    the EMA, so a shorter cooldown would be averaged away."""
    start, steps = resolve_cooldown(_cfg(cooldown_steps=0, cooldown_start_step=50_000))
    assert steps >= 30_000
    start, steps = resolve_cooldown(_cfg(cooldown_steps=0, cooldown_start_step=400_000))
    assert steps == pytest.approx(0.15 * 400_000)


# --- the state machine -----------------------------------------------------

def test_plateau_trigger_begins_a_cooldown_and_only_fires_once():
    w = WsdController(_cfg())
    assert not w.triggered
    assert w.phase(50_000) == "constant"
    assert w.trigger(50_000) is True
    assert w.triggered and w.cooldown_start == 50_000
    assert w.trigger(60_000) is False, "a second plateau must not move the cooldown"
    assert w.cooldown_start == 50_000
    assert w.phase(55_000) == "cooldown"
    assert not w.finished(55_000)
    assert w.finished(50_000 + w.cooldown_steps)
    assert w.phase(50_000 + w.cooldown_steps) == "done"


def test_static_cooldown_start_makes_the_trigger_a_no_op():
    """The LR-probe configuration: pin the start, measure the constant phase."""
    w = WsdController(_cfg(cooldown_start_step=25_000, num_steps=25_000))
    assert w.triggered and w.static
    assert w.trigger(10_000) is False
    assert w.phase(24_999) == "constant"
    assert w.lr(24_999) == pytest.approx(1.5e-4, rel=1e-12)


def test_probe_config_never_decays_within_its_own_run():
    """`cooldown_start_step: null` + num_steps N parks the start AT N."""
    w = WsdController(_cfg(num_steps=25_000))
    assert w.cooldown_start is None
    for s in (2000, 12_500, 24_999):
        assert w.lr(s) == pytest.approx(1.5e-4, rel=1e-12)


# --- resume ----------------------------------------------------------------

def test_resume_restores_an_in_progress_cooldown():
    """Without this a requeue re-anneals from a second, later trigger."""
    a = WsdController(_cfg())
    a.trigger(120_000)
    b = WsdController(_cfg())
    b.load_state_dict(a.state_dict())
    assert b.triggered and b.cooldown_start == 120_000
    assert b.cooldown_steps == a.cooldown_steps
    assert b.lr(130_000) == pytest.approx(a.lr(130_000), rel=1e-12)


def test_resume_does_not_override_a_static_start_from_the_config():
    w = WsdController(_cfg(cooldown_start_step=25_000, num_steps=25_000))
    w.load_state_dict({"cooldown_start": 999, "cooldown_steps": 7})
    assert w.cooldown_start == 25_000, "config-pinned start must win over a sidecar"


def test_resume_does_not_override_a_static_LENGTH_from_the_config():
    """A static config wins for the LENGTH too, not just the start.

    Guarding only the start means a run resumed from another run's checkpoint
    silently inherits that run's cooldown length (an explicit 30000-step cooldown
    would pick up the sidecar's 60000 and be truncated).
    """
    w = WsdController(_cfg(cooldown_start_step=400_000, cooldown_steps=30_000,
                           num_steps=430_000))
    w.load_state_dict({"cooldown_start": 390_000, "cooldown_steps": 60_000})
    assert w.cooldown_start == 400_000
    assert w.cooldown_steps == 30_000
    assert w.finished(430_000)


# --- the backstop: the cooldown is RESERVED out of the budget --------------
#
# The case these pin: a plateau at 390000 of num_steps=400000 with a 60000-step
# cooldown runs only 10000 of them and ships at 60% of the peak LR, with
# `stopped_early: false` and no warning anywhere. A plateau that never fires is
# the worse silent mode: no anneal at all.

def test_latest_start_reserves_the_cooldown_out_of_the_budget():
    w = WsdController(_cfg(num_steps=400_000))          # derived cooldown 60000
    assert w.cooldown_steps == 60_000
    assert w.latest_start == 340_000
    assert w.latest_start + w.cooldown_steps == w.num_steps


def test_a_cooldown_forced_at_latest_start_completes_inside_num_steps():
    w = WsdController(_cfg(num_steps=400_000))
    w.trigger(w.latest_start)                            # what the loop backstop does
    assert not w.finished(399_999)
    assert w.finished(400_000)
    assert w.lr(400_000) == pytest.approx(0.0, abs=1e-12)


def test_a_plateau_later_than_latest_start_cannot_happen_under_the_backstop():
    """The loop triggers at `latest_start`, so a later plateau finds it already
    triggered and `trigger()` is a no-op: a truncated cooldown is unreachable."""
    w = WsdController(_cfg(num_steps=400_000))
    assert w.trigger(340_000) is True
    assert w.trigger(390_000) is False, "a late plateau must not move the cooldown"
    assert w.cooldown_start == 340_000
    assert w.finished(400_000)


def test_latest_start_is_clamped_when_the_cooldown_exceeds_the_budget():
    w = WsdController(_cfg(num_steps=20_000))            # derived cooldown 30000
    assert w.cooldown_steps == 30_000
    assert w.latest_start == 0, "clamped, and the preflight refuses this config"


def test_an_explicit_cooldown_length_is_reserved_too():
    w = WsdController(_cfg(num_steps=100_000, cooldown_steps=15_000))
    assert w.latest_start == 85_000
    w.trigger(w.latest_start)
    assert w.finished(100_000)
    assert w.lr(100_000) == pytest.approx(0.0, abs=1e-12)


def test_empty_state_dict_is_a_no_op():
    w = WsdController(_cfg())
    w.load_state_dict({})
    assert not w.triggered


# --- the legacy path must not move ----------------------------------------

def test_cosine_path_is_untouched():
    c = TrainConfig(learning_rate=1.5e-4, min_learning_rate=1e-5,
                    warmup_steps=2048, num_steps=200_000)
    s = _make_lr_schedule(c)
    assert float(s(2048)) == pytest.approx(1.5e-4, rel=1e-5)
    assert float(s(199_999)) == pytest.approx(1e-5, rel=1e-3)
    mid = float(s(100_000))
    assert 1e-5 < mid < 1.5e-4


def test_unknown_schedule_kind_is_refused():
    with pytest.raises(ValueError, match="lr_schedule_kind"):
        _make_lr_schedule(TrainConfig(lr_schedule_kind="triangular"))


# --- end to end: the backstop through the REAL training loop ---------------

def test_the_backstop_fires_and_the_cooldown_completes_in_a_real_run(tmp_path):
    """20 steps of actual training on the smoke-test fixture, `wsd` with a
    cooldown that must be forced.

    The controller tests above exercise the state machine in isolation; this one
    pins that the loop calls it, that the LR really lands on the floor, and that
    `.training_done`-style bookkeeping sees a completed cooldown. Without it the
    backstop could sit in an unreachable branch (its guard reads `best_tracker`
    and `boot_t0`, both bound far from where it runs) and every unit test would
    still pass.
    """
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from simreturn.core import (
        DatasetShard,
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
        sample_prior,
        write_metadata_sidecar,
    )
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=64)
    md = SimulationMetadata(
        schema=schema, freq=freq, channels="X", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    root = tmp_path / "run"
    write_metadata_sidecar(root, md)
    rng = np.random.default_rng(0)
    for i in range(3):
        DatasetShard(
            theta=sample_prior(schema, 64, rng).astype(np.float32),
            x=(-30 + rng.standard_normal((64, 64))).astype(np.float32),
            seed=i, channel="X", p_glitch_applied=0.0, split="train",
        ).save(root / "shards" / "train" / f"{i:06d}.npz")
    ref = np.linspace(-41, -40, 64).astype(np.float32)
    np.save(root / "ref_log_psd.npy", ref)
    td = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(td + 1, dtype=np.float32),
        std=np.ones(td + 1, dtype=np.float32),
        min_std=np.float32(1e-2),
        node_id=np.concatenate([np.arange(td, dtype=np.int64),
                                np.full(64, td, dtype=np.int64)]),
    )

    cfg = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"),
        num_steps=20, batch_size=16,
        lr_schedule_kind="wsd", learning_rate=1e-4, min_learning_rate=0.0,
        warmup_steps=2, cooldown_start_step=None, cooldown_steps=8,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        n_bootstrap=32, log_every=2, checkpoint_every=20,
    )
    # No val stream and no plateau detector here, so the ONLY thing that can
    # start the cooldown is the backstop.
    train(cfg, OfflineShardReader(root, split="train", shuffle=True, repeat=True),
          md, ref_log_psd=ref)

    import json
    rows = [json.loads(l) for l in
            open(root / "ckpt" / "training_history.jsonl") if l.strip()]
    phases = {r["step"]: r.get("lr_phase") for r in rows}
    lrs = {r["step"]: r["lr"] for r in rows}
    assert phases.get(10) == "constant", phases      # latest_start = 20 - 8 = 12
    assert phases.get(14) == "cooldown", phases
    assert lrs[14] < lrs[10], (lrs[10], lrs[14])
    assert lrs[max(lrs)] < 0.45 * cfg.learning_rate, lrs

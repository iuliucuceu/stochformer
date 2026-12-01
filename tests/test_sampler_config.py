"""SamplerConfig + TrainConfig round-trip + sample_posterior override wiring."""

from __future__ import annotations

import pickle

from simreturn.training import SamplerConfig, TrainConfig, as_dict, sampler_config_from_dict


def test_sampler_config_pickles():
    sc = SamplerConfig(method="ode", num_steps=123, resampling_steps=7, batch_size=64,
                       extras={"constraint_name": "hard", "foo": 1.5})
    sc2 = pickle.loads(pickle.dumps(sc))
    assert sc2.method == "ode"
    assert sc2.num_steps == 123
    assert sc2.resampling_steps == 7
    assert sc2.batch_size == 64
    assert sc2.extras == {"constraint_name": "hard", "foo": 1.5}


def test_train_config_sampler_round_trip():
    sc = SamplerConfig(method="repaint", num_steps=50, resampling_steps=12, batch_size=32)
    tc = TrainConfig(sampler=sc, rebalance_loss=False, attention_mask_mode="block_theta_data")
    d = as_dict(tc)
    # Nested sampler block survives serialisation.
    assert d["sampler"]["method"] == "repaint"
    assert d["sampler"]["resampling_steps"] == 12
    assert d["rebalance_loss"] is False
    assert d["attention_mask_mode"] == "block_theta_data"
    # And re-materialises.
    sc2 = sampler_config_from_dict(d["sampler"])
    assert sc2.method == "repaint" and sc2.num_steps == 50


def test_sampler_config_from_dict_defaults():
    sc = sampler_config_from_dict(None)
    assert sc.method == "sde"
    assert sc.num_steps == 200
    sc2 = sampler_config_from_dict({"method": "ode"})
    assert sc2.method == "ode" and sc2.num_steps == 200


# --- sampler family + eps(t) knobs + dual balance round-trip ---------------

def test_stage_m_sampler_fields_round_trip():
    sc = SamplerConfig(kind="epsilon_interpolant", epsilon_level=0.5,
                       epsilon_taper="const", stop_delta=1e-3, gamma_min=1e-4)
    tc = TrainConfig(sampler=sc, objective="dual", path_kind="stochastic_interpolant",
                     dual_loss_balance="ema_norm", dual_loss_ema_decay=0.95)
    d = as_dict(tc)
    assert d["sampler"]["kind"] == "epsilon_interpolant"
    assert d["sampler"]["epsilon_level"] == 0.5
    assert d["sampler"]["epsilon_taper"] == "const"
    assert d["sampler"]["stop_delta"] == 1e-3
    assert d["sampler"]["gamma_min"] == 1e-4
    assert d["dual_loss_balance"] == "ema_norm" and d["dual_loss_ema_decay"] == 0.95
    sc2 = sampler_config_from_dict(d["sampler"])
    assert sc2.kind == "epsilon_interpolant" and sc2.epsilon_level == 0.5
    assert sc2.epsilon_taper == "const" and sc2.stop_delta == 1e-3 and sc2.gamma_min == 1e-4


def test_stage_m_defaults_and_legacy_back_compat():
    # New defaults.
    sc = SamplerConfig()
    assert sc.kind is None and sc.epsilon_level == 1.0 and sc.epsilon_taper == "gamma2"
    assert sc.stop_delta == 0.0 and sc.gamma_min is None
    assert TrainConfig().dual_loss_balance == "ema_norm"
    # A sampler block without kind / eps knobs rebuilds at the defaults.
    sc2 = sampler_config_from_dict({"method": "sde", "num_steps": 200})
    assert sc2.kind is None and sc2.epsilon_level == 1.0 and sc2.gamma_min is None


def test_legacy_top_level_sampler_kind_resolves():
    """A pre-refactor checkpoint stored the family at top-level `sampler_kind`
    (no `sampler.kind`); the sampler-kind resolver must still honour it and
    `sampler.kind` must take precedence when both are present."""
    from types import SimpleNamespace

    from simreturn.inference.sampling import (
        _effective_sampler_kind, _resolve_objective_config,
    )

    def ckpt(tcfg):
        return SimpleNamespace(training_config=tcfg)

    # legacy: top-level sampler_kind, no sampler block.
    legacy = ckpt({"objective": "dual", "path_kind": "vp_equiv",
                   "sampler_kind": "velocity_ode"})
    assert _resolve_objective_config(legacy)["sampler_kind"] == "velocity_ode"
    assert _effective_sampler_kind(legacy) == "velocity_ode"

    # precedence: sampler.kind wins over the legacy top-level sampler_kind.
    both = ckpt({"objective": "dual", "path_kind": "vp_equiv",
                 "sampler_kind": "velocity_ode", "sampler": {"kind": "score_sde"}})
    assert _effective_sampler_kind(both) == "score_sde"

    # dual with neither set -> the objective class-attr default (eps(t)).
    default = ckpt({"objective": "dual", "path_kind": "vp_equiv"})
    assert _effective_sampler_kind(default) == "epsilon_interpolant"

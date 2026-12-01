"""Every inference entry point evaluates the SAME weights (the EMA when sampled from).

If `sample_posterior` swaps `params <- ema_params` inline and
`log_prob.log_prob_posterior` does not, every IS weight divides EMA draws by a
raw-weight density. So the swap lives in ONE function,
`sampling.inference_checkpoint`; these pin its semantics and that each entry point
routes through it (a patched resolver that raises must be hit BEFORE any work).
CPU-only: no model is built.
"""
from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@dataclasses.dataclass
class _Ckpt:
    params: object
    ema_params: object
    training_config: dict


def test_resolver_semantics():
    from simreturn.inference.sampling import inference_checkpoint

    raw, ema = {"w": 1.0}, {"w": 2.0}
    on = _Ckpt(raw, ema, {"use_ema_for_sampling": True})
    got = inference_checkpoint(on)
    assert got.params is ema and got.ema_params is ema
    assert inference_checkpoint(got).params is ema               # idempotent
    for off in (_Ckpt(raw, ema, {"use_ema_for_sampling": False}),
                _Ckpt(raw, ema, {}),
                _Ckpt(raw, None, {"use_ema_for_sampling": True})):   # no EMA kept
        assert inference_checkpoint(off) is off


class _Hit(Exception):
    pass


@pytest.fixture
def boom(monkeypatch):
    import simreturn.inference.sampling as smp

    def _raise(ckpt):
        raise _Hit

    monkeypatch.setattr(smp, "inference_checkpoint", _raise)


def test_log_prob_posterior_resolves_weights(boom):
    from simreturn.inference.log_prob import log_prob_posterior

    with pytest.raises(_Hit):
        log_prob_posterior(object(), np.zeros((1, 3)), np.zeros(4))


def test_sample_posterior_resolves_weights(boom):
    from simreturn.inference.sampling import sample_posterior

    with pytest.raises(_Hit):
        sample_posterior(object(), np.zeros(4), 1, rng=0)


def test_sample_posterior_batched_resolves_weights(boom):
    from simreturn.inference.sampling import sample_posterior_batched

    with pytest.raises(_Hit):
        sample_posterior_batched(object(), [np.zeros(4)], 1, rng=0)


def test_guided_sampler_resolves_weights(boom):
    from simreturn.inference.guided_flow import GuidedSampler

    with pytest.raises(_Hit):
        GuidedSampler(object(), np.zeros(4))

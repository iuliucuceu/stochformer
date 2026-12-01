"""`test_shards.theta_file` / `obs_seed_offset` (additive, for tilted SBC).

The defaults must be byte-identical to the writers without these keys: the prior-draw
block is `prior_draw_obs_thetas`, the seed is `obs_seed(i)`, the preset name
`prior_draw_{j}`. The file path must hand back exactly the file's theta (as the float32
the obs files store) and refuse a wrong shape or a truth outside the prior support.

`offline_writer` flips jax x64 at import, so this module is `backgrounds`-marked and imports
it lazily inside each test.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds


def _schema():
    from simreturn.core.parameters import ParameterSchema, ParameterSpec, normal_spec
    return ParameterSchema(specs=(
        ParameterSpec(name="a", group="g", low=-5.0, high=5.0),
        normal_spec("c", "n", loc=0.0, scale=1.0, truncate_sigma=4.0),
    ))


def test_defaults_are_the_old_behaviour():
    from simreturn.core.reference_obs import obs_seed, prior_draw_obs_thetas
    from simreturn.simulator.offline_writer import (
        TestShardsConfig, _obs_bundle_prior_name, _obs_bundle_prior_thetas, _obs_bundle_seed,
    )
    cfg = TestShardsConfig()
    assert cfg.theta_file is None and cfg.obs_seed_offset == 0
    sch = _schema()
    got = _obs_bundle_prior_thetas(cfg, sch, 7, seed=3)
    want = prior_draw_obs_thetas(sch, 7, master_seed=3)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)
    assert _obs_bundle_prior_thetas(cfg, sch, 0, seed=3) is None
    assert [_obs_bundle_seed(cfg, i) for i in range(5)] == [obs_seed(i) for i in range(5)]
    assert _obs_bundle_prior_name(cfg, 4) == "prior_draw_4"


def test_theta_file_and_seed_offset(tmp_path):
    from simreturn.core.reference_obs import obs_seed
    from simreturn.simulator.offline_writer import (
        TestShardsConfig, _obs_bundle_prior_name, _obs_bundle_prior_thetas, _obs_bundle_seed,
    )
    th = np.array([[0.5, -1.0], [-4.9, 3.9], [2.0, 0.0]])
    f = tmp_path / "theta.npz"
    np.savez(f, theta=th)
    cfg = TestShardsConfig(theta_file=str(f), obs_seed_offset=10_000_000)
    got = _obs_bundle_prior_thetas(cfg, _schema(), 3, seed=0)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, th.astype(np.float32))
    assert _obs_bundle_seed(cfg, 2) == obs_seed(2) + 10_000_000
    assert _obs_bundle_prior_name(cfg, 1) == "theta_file_1"


def test_theta_file_is_validated(tmp_path):
    from simreturn.simulator.offline_writer import TestShardsConfig, _obs_bundle_prior_thetas
    f = tmp_path / "bad.npz"
    np.savez(f, theta=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        _obs_bundle_prior_thetas(TestShardsConfig(theta_file=str(f)), _schema(), 3, seed=0)
    np.savez(f, theta=np.array([[0.0, 0.0], [0.0, 4.5]]))          # c outside its truncation
    with pytest.raises(ValueError, match="outside the prior support"):
        _obs_bundle_prior_thetas(TestShardsConfig(theta_file=str(f)), _schema(), 2, seed=0)

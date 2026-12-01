"""The deterministic anchor val monitor must convert theta AND x.

TWO CONVENTIONS LIVE IN `shards/`, both deliberately:

  `shards/{train,val}/`  `zs(normalize(theta))`: the network's input space
  `shards/test/`         RAW PHYSICAL theta: a (theta_true, x) pairs file for
                         the SBC/TARP probes and `cli/diagnostics`, which rank it
                         against RAW posterior draws. `_load_test_pairs` ASSERTS
                         it is raw, because a normalised form there makes
                         mini-SBC rank raw draws against a z-scored truth (every
                         p-value -> 0).

The anchor monitor (`val_anchor_split: test`, the default) reads the test split.
Handed straight to `_build_batch`, it evaluates the network on theta tokens wrong by
tens in magnitude, and `val_loss_anchor` RISES monotonically while `val_loss` FALLS.
No checkpoint or stopping rule reads the column while `val_decision_source` keeps
its "online" default, but the column exists to decide exactly whether to switch.

THE X HALF is the same error. `shards/test/` stores `x` UN-z-scored
(`_write_test_shards_and_obs_bundle_xyz` saves the banded 9-channel decomposition
directly) while a train/val shard stores `zs(...)` of it (`pack_normalized_shard`
z-scores the joint `[theta || x_flat]` in one call). On real sidecars the cross
channels would arrive ~2.5-5x too large: their writer-band robust std is ~0.2
against ~0.86 on the autos.

The tell that it is a CONVENTION error and not a generalisation gap: the two
columns agree to within the val noise at step 0 and diverge only once the network
has fitted the training convention.

This file pins both conversions against the shard writer's own expressions.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from simreturn.core.parameters import ParameterSchema, ParameterSpec, normal_spec  # noqa: E402
from simreturn.data.stats import ZScore  # noqa: E402
from simreturn.data.whitening import WRITER_BAND_GROUPS  # noqa: E402
from simreturn.training.loop import (  # noqa: E402
    to_training_theta_convention,
    to_training_x_convention,
)


def _schema():
    # Bounds of LISA magnitude on purpose: the failure was invisible on a toy
    # schema in [-1, 1] and enormous on log_Agal ~ -42.
    return ParameterSchema([
        ParameterSpec(name="log_Agal", group="galactic", low=-44.0, high=-41.0),
        ParameterSpec(name="log10_omega", group="cosmo", low=-13.0, high=-8.0),
        normal_spec("a_oms_12", "perlink_oms", loc=15.0, scale=3.0),
    ])


def _zscore(theta_dim: int, n_cg: int) -> tuple[ZScore, np.ndarray]:
    total = theta_dim + n_cg
    return ZScore(mean=np.zeros(total, dtype=np.float32),
                  std=np.ones(total, dtype=np.float32), min_std=1e-2), \
        np.arange(total, dtype=np.int64)


def test_conversion_equals_the_shard_writers_expression():
    """`zs(normalize(theta))`, exactly as offline_writer / online_producer write it."""
    schema = _schema()
    zs, node_id = _zscore(schema.theta_dim, 8)
    raw = np.array([[-42.5, -10.5, 15.0], [-41.2, -9.0, 18.0]], dtype=np.float32)

    got = to_training_theta_convention(
        raw, schema=schema, normalize_params=True, z_score_data=True,
        z_score=zs, node_id=node_id)
    want = np.asarray(zs(np.asarray(schema.normalize(raw), dtype=np.float32),
                         node_id[: schema.theta_dim]), dtype=np.float32)
    assert np.array_equal(got, want)


def test_converted_theta_is_in_the_networks_range_and_raw_is_not():
    """The size of the bug, in one assertion."""
    schema = _schema()
    zs, node_id = _zscore(schema.theta_dim, 8)
    raw = np.array([[-44.0, -13.0, 3.0], [-41.0, -8.0, 27.0],
                    [-42.5, -10.5, 15.0]], dtype=np.float32)
    conv = to_training_theta_convention(
        raw, schema=schema, normalize_params=True, z_score_data=True,
        z_score=zs, node_id=node_id)
    assert np.abs(conv).max() <= 1.0 + 1e-5
    assert np.abs(raw).max() > 40.0, (
        "the raw table must be far outside the network's input range, or this "
        "test cannot see the defect it exists for")


@pytest.mark.parametrize("normalize,zscore", [(False, False), (True, False),
                                             (False, True), (True, True)])
def test_switches_are_honoured(normalize, zscore):
    """A run with `normalize_params: false` must NOT be silently normalised."""
    schema = _schema()
    zs, node_id = _zscore(schema.theta_dim, 8)
    raw = np.array([[-42.5, -10.5, 15.0]], dtype=np.float32)
    got = to_training_theta_convention(
        raw, schema=schema, normalize_params=normalize, z_score_data=zscore,
        z_score=zs, node_id=node_id)
    if not normalize and not zscore:
        assert np.array_equal(got, raw)
    elif normalize:
        assert np.abs(got).max() <= 1.0 + 1e-5
    else:
        # z-score only, with unit mean/std stats here, so it must be a no-op in
        # value while still having gone through the code path.
        assert np.allclose(got, raw)


def test_a_zscore_with_real_stats_is_actually_applied():
    """Guard on the guard: unit stats above would hide a dropped z-score call."""
    schema = _schema()
    total = schema.theta_dim + 4
    zs = ZScore(mean=np.full(total, 0.3, dtype=np.float32),
                std=np.full(total, 2.0, dtype=np.float32), min_std=1e-2)
    node_id = np.arange(total, dtype=np.int64)
    raw = np.array([[-42.5, -10.5, 15.0]], dtype=np.float32)
    norm_only = to_training_theta_convention(
        raw, schema=schema, normalize_params=True, z_score_data=False,
        z_score=zs, node_id=node_id)
    both = to_training_theta_convention(
        raw, schema=schema, normalize_params=True, z_score_data=True,
        z_score=zs, node_id=node_id)
    assert not np.allclose(norm_only, both)
    assert np.allclose(both, (norm_only - 0.3) / 2.0, atol=1e-6)


# ---------------------------------------------------------------------------
# The x half
# ---------------------------------------------------------------------------

def _xyz_zscore(theta_dim: int) -> ZScore:
    """A z-score sidecar shaped like a real one: theta nodes + 6 WRITER bands."""
    n = theta_dim + len(WRITER_BAND_GROUPS)
    mean = np.zeros(n, dtype=np.float32)
    std = np.ones(n, dtype=np.float32)
    # The real thing: autos ~0.86, cross bands ~0.2. That 4x is the whole defect.
    for b in range(len(WRITER_BAND_GROUPS)):
        mean[theta_dim + b] = 0.1 * (b + 1)
        std[theta_dim + b] = 0.86 if b < 3 else 0.2
    return ZScore(mean=mean, std=std, min_std=1e-2, kind="robust")


def test_x_conversion_equals_the_shard_writers_expression():
    """`pack_normalized_shard` z-scores the joint; per channel that is (x-mu)/sd."""
    theta_dim, n_cg = 24, 16
    zs = _xyz_zscore(theta_dim)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 9, n_cg)).astype(np.float32)

    got = to_training_x_convention(
        x, theta_dim=theta_dim, z_score_data=True, z_score=zs,
        data_layout="matrix9_xyz")

    # Independent reconstruction: expand the 6 writer bands back to 9 channels
    # and apply the affine map channel by channel.
    want = np.empty_like(x)
    for b, group in enumerate(WRITER_BAND_GROUPS):
        for ch in group:
            want[:, ch, :] = (x[:, ch, :] - zs.mean[theta_dim + b]) / zs.std[theta_dim + b]
    assert np.allclose(got, want, atol=1e-6)


def test_x_conversion_puts_the_cross_channels_on_the_autos_scale():
    """The size of the bug: un-converted cross channels are ~4x too large."""
    theta_dim, n_cg = 24, 512
    zs = _xyz_zscore(theta_dim)
    rng = np.random.default_rng(1)
    x = np.empty((64, 9, n_cg), dtype=np.float32)
    x[:, 0:3, :] = rng.normal(scale=0.86, size=(64, 3, n_cg))
    x[:, 3:9, :] = rng.normal(scale=0.20, size=(64, 6, n_cg))

    before = x.std(axis=(0, 2))
    after = to_training_x_convention(
        x, theta_dim=theta_dim, z_score_data=True, z_score=zs,
        data_layout="matrix9_xyz").std(axis=(0, 2))
    assert before[3:].max() / before[:3].min() < 0.4, "the fixture is not the real shape"
    assert np.allclose(after, 1.0, atol=0.1), (
        "after conversion every channel must sit at unit scale, which is what the "
        "trainer's batches carry")


def test_x_conversion_is_a_no_op_without_zscoring_and_on_segmented():
    theta_dim = 24
    zs = _xyz_zscore(theta_dim)
    x = np.random.default_rng(2).normal(size=(3, 9, 8)).astype(np.float32)
    off = to_training_x_convention(x, theta_dim=theta_dim, z_score_data=False,
                                   z_score=zs, data_layout="matrix9_xyz")
    assert np.array_equal(off, x)
    # The segmented packers z-score on the device, so the shard is already
    # converted and touching it again would double-apply.
    seg = to_training_x_convention(x, theta_dim=theta_dim, z_score_data=True,
                                   z_score=zs, data_layout="amplitude6_xyz_seg")
    assert np.array_equal(seg, x)


def test_x_conversion_refuses_an_unknown_layout_rather_than_guessing():
    """Getting the node map wrong is silent, so an unknown layout must raise."""
    zs = _xyz_zscore(24)
    x = np.zeros((2, 9, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="node map"):
        to_training_x_convention(x, theta_dim=24, z_score_data=True,
                                 z_score=zs, data_layout="something_new")

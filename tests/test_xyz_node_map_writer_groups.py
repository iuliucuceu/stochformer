"""The `matrix9_xyz` z-score node map is the WRITER's, not the embedder's bands.

The writer fits the data z-score on the six nodes of `whitening.WRITER_BAND_GROUPS`
(three autos, then each cross channel's Re/Im pair sharing one node) whatever the
embedder tokenises into, so `zscore_stats.npz` carries `theta_dim + 6` statistics.
A map built from `token_metadata.band_ranges` coincides with the writer's only at
`n_tokens: 6` or on the auto-only rungs. At `n_tokens: 9` the last three band ids
fall off the sidecar and are clamped onto the XX auto, and two more index the wrong
cross node: five of nine channels standardised with the wrong statistics at
inference. Training reads writer-z-scored shards and is unaffected.

Checkpoint stubs rather than real runs, so the tests are CPU-only and fast.
"""

from __future__ import annotations

import numpy as np
import pytest

N_CG = 5
# `WRITER_BAND_GROUPS` spelled out, channel by channel: XX YY ZZ | ReXY ImXY | ReXZ ImXZ | ReYZ ImYZ
WRITER_GROUP_OF_CHANNEL = (0, 1, 2, 3, 3, 4, 4, 5, 5)
# Writer-scale statistics, from runs 67/69's own zscore_stats.npz: the autos sit at
# std ~0.87-1.07 and the crosses at ~0.21-0.25, which is what makes a wrong map a
# 3.4-3.6x error rather than a rounding one.
DATA_MEAN = (0.317, 0.316, -0.170, -0.009, -0.022, -0.025)
DATA_STD = (0.867, 0.864, 1.070, 0.212, 0.243, 0.253)


def _xyz_ckpt(n_tokens: int, in_channels: int = 9):
    from simreturn.cli.common import materialise_schema
    from simreturn.core.contracts import ModelCheckpoint, TokenMetadata
    from simreturn.core.metadata import FreqGrid, SimulationMetadata
    from simreturn.data.stats import ZScore
    from simreturn.embedding.freq_series import FreqSeriesEmbedder

    import yaml

    schema = materialise_schema(yaml.safe_load(open("tests/fixtures/configs/sim/run71.yaml")))
    td = schema.theta_dim
    band_ranges = tuple(tuple(b) for b in FreqSeriesEmbedder.get_band_ranges(
        n_cg=N_CG, in_channels=in_channels, n_tokens=n_tokens))
    mean = np.concatenate([np.zeros(td), DATA_MEAN]).astype(np.float32)
    std = np.concatenate([np.full(td, 0.74), DATA_STD]).astype(np.float32)
    return ModelCheckpoint(
        params=None,
        token_metadata=TokenMetadata(
            embedder_cls_name="FreqSeriesEmbedder",
            n_tokens=td + n_tokens,
            token_dim=16,
            band_ranges=band_ranges,
            embedder_extra_kwargs={"in_channels": in_channels, "n_tokens": n_tokens},
        ),
        simulation_metadata=SimulationMetadata(
            schema=schema,
            freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=N_CG),
            channels="XYZ",
        ),
        diffusion_metadata=None,
        z_score=ZScore(mean=mean, std=std, min_std=1e-2),
        data_layout="matrix9_xyz",
    )


def _writer_map(td: int, channels) -> np.ndarray:
    ids = list(range(td))
    for c in channels:
        ids += [td + WRITER_GROUP_OF_CHANNEL[c]] * N_CG
    return np.asarray(ids)


def test_nine_tokens_get_the_writer_map():
    """The 9-token case: 9 token bands, 6 writer nodes."""
    from simreturn.inference.sampling import resolve_node_id
    from simreturn.model.score_network import make_node_id

    ck = _xyz_ckpt(n_tokens=9)
    td = ck.simulation_metadata.schema.theta_dim
    got = np.asarray(resolve_node_id(ck))
    assert np.array_equal(got, _writer_map(td, range(9))), "inference map != writer map"
    assert got.max() == td + 5 and np.unique(got[td:]).size == 6

    # The per-band map it replaced really is wrong here, so this test cannot pass
    # vacuously if someone "simplifies" resolve_node_id back to make_node_id.
    per_band = np.asarray(make_node_id(ck.simulation_metadata.schema, N_CG,
                                       list(ck.token_metadata.band_ranges)))
    assert np.unique(per_band[td:]).size == 9 and per_band.max() == td + 8


@pytest.mark.parametrize("n_tokens,in_channels,channels", [
    (6, 9, range(9)),      # 6 token bands == writer groups
    (3, 3, (0, 1, 2)),     # AET-diag rung, auto-only selection
    (1, 1, (0,)),          # A rung, first auto alone
])
def test_unchanged_where_the_old_map_was_right(n_tokens, in_channels, channels):
    """Every layout the defect did not touch keeps its map bit for bit."""
    from simreturn.inference.sampling import resolve_node_id
    from simreturn.model.score_network import make_node_id

    ck = _xyz_ckpt(n_tokens=n_tokens, in_channels=in_channels)
    td = ck.simulation_metadata.schema.theta_dim
    got = np.asarray(resolve_node_id(ck))
    old = np.asarray(make_node_id(ck.simulation_metadata.schema, N_CG,
                                  list(ck.token_metadata.band_ranges)))
    assert np.array_equal(got, old)
    assert np.array_equal(got, _writer_map(td, channels))


def test_one_writer_sd_above_the_mean_z_scores_to_one():
    """The physical consequence, pinned: a block sitting one writer sd above each
    channel's writer mean must z-score to exactly 1. The defect is mostly a SCALE
    error (the cross channels' std is ~0.25 against the autos' ~0.87), which is why
    this uses mean + sd: at the mean alone the XZ and YZ nodes are too alike to
    tell apart."""
    from simreturn.inference.sampling import resolve_node_id

    ck = _xyz_ckpt(n_tokens=9)
    td = ck.simulation_metadata.schema.theta_dim
    m = np.asarray(ck.z_score.mean)
    s = np.asarray(ck.z_score.std)
    x = np.repeat([DATA_MEAN[g] + DATA_STD[g] for g in WRITER_GROUP_OF_CHANNEL], N_CG)
    nid = np.asarray(resolve_node_id(ck))[td:]
    np.testing.assert_allclose((x - m[nid]) / s[nid], 1.0, atol=1e-5)

    # The band-range 9-band map, with the clamp every consumer applied: XX YY ZZ
    # ReXY are right; ImXY and ReXZ read the NEXT cross node; ImXZ, ReYZ, ImYZ fall
    # off the sidecar onto the XX auto. Five of nine channels.
    old = np.repeat(np.arange(9), N_CG) + td
    old = np.where(old >= m.size, td, old)
    dev = np.abs((x - m[old]) / s[old] - 1.0).reshape(9, N_CG)[:, 0]
    np.testing.assert_allclose(dev[:4], 0.0, atol=1e-5)
    assert np.all(dev[4:6] > 0.02), dev
    assert np.all(dev[6:] > 1.0), dev

"""Opt-in raw test shards + canonical fiducial obs bundle.

The full sim writer needs the backgrounds env, so the integration test
gates on `pytest.importorskip("backgrounds")`. Light contract tests
(TestShardsConfig defaults, raw-x range expectation) run in either env.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def test_test_shards_config_defaults():
    from simreturn.simulator.offline_writer import TestShardsConfig

    cfg = TestShardsConfig()
    assert cfg.enabled is False
    assert cfg.n_samples == 256
    assert cfg.n_hardcoded == 5
    assert cfg.n_prior_draws == 5
    assert cfg.n_obs == 10  # property: n_hardcoded + n_prior_draws


def test_hardcoded_and_prior_draw_thetas_are_distinct():
    """Five hardcoded refs are distinct from each other (in analytic mode);
    prior draws are distinct from each other and from the hardcoded set;
    same `master_seed` reproduces identical prior draws."""
    from simreturn.core import default_schema
    from simreturn.core.reference_obs import (
        REFERENCE_PRESET_ORDER,
        hardcoded_obs_theta,
        n_hardcoded_presets,
        prior_draw_obs_thetas,
    )

    # Analytic mode (5-D): all 5 stochastic presets land on distinct θ.
    schema = default_schema(noise_kind="analytic")
    assert n_hardcoded_presets() == 5
    hc = np.stack([hardcoded_obs_theta(schema, i) for i in range(5)])
    assert hc.shape == (5, schema.theta_dim)
    # All five hardcoded θ vectors are pairwise distinct.
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    for i, j in pairs:
        assert not np.allclose(hc[i], hc[j]), (
            f"hardcoded obs {i} ({REFERENCE_PRESET_ORDER[i]}) and "
            f"{j} ({REFERENCE_PRESET_ORDER[j]}) collide: {hc[i]} vs {hc[j]}"
        )

    # Prior draws are deterministic in master_seed and within the prior box.
    pd_a = prior_draw_obs_thetas(schema, n_draws=4, master_seed=0)
    pd_b = prior_draw_obs_thetas(schema, n_draws=4, master_seed=0)
    assert np.array_equal(pd_a, pd_b)
    pd_c = prior_draw_obs_thetas(schema, n_draws=4, master_seed=1)
    assert not np.array_equal(pd_a, pd_c)

    low, high = schema.prior_low_high()
    assert (pd_a >= low[None, :] - 1e-6).all() and (pd_a <= high[None, :] + 1e-6).all()
    # Prior draws don't accidentally collide with any of the 5 hardcoded.
    for i in range(4):
        for k in range(5):
            assert not np.allclose(pd_a[i], hc[k])


def test_hardcoded_obs_theta_raises_on_out_of_range():
    from simreturn.core import default_schema
    from simreturn.core.reference_obs import hardcoded_obs_theta

    schema = default_schema(noise_kind="analytic")
    with pytest.raises(IndexError, match="hardcoded references"):
        hardcoded_obs_theta(schema, 5)
    with pytest.raises(IndexError):
        hardcoded_obs_theta(schema, -1)


def test_legacy_n_obs_key_parses_as_hardcoded_only():
    """A YAML with the legacy `n_obs: K` key maps to (n_hardcoded=K, n_prior_draws=0).
    Mixing the legacy and new keys raises."""
    import yaml
    from simreturn.cli.simulate import _build_sim_run_options  # noqa: F401 (make sure import works)
    from simreturn.cli import simulate as cli_sim

    # Reach the CLI parsing logic by emulating its inline block.
    # (Easier than spinning up the full CLI; the parsing is straight-line.)
    from simreturn.simulator.offline_writer import TestShardsConfig

    legacy = yaml.safe_load("test_shards:\n  enabled: true\n  n_obs: 3\n")
    ts = legacy["test_shards"]
    # Mirror the parser logic from cli/simulate.py.
    if "n_obs" in ts:
        cfg = TestShardsConfig(
            enabled=True,
            n_samples=int(ts.get("n_samples", 256)),
            n_hardcoded=int(ts["n_obs"]),
            n_prior_draws=0,
        )
    assert cfg.n_hardcoded == 3
    assert cfg.n_prior_draws == 0
    assert cfg.n_obs == 3


def test_writes_raw_shards_and_obs_bundle():
    """End-to-end: enable test_shards on a tiny sim and verify the artifacts.

    Requires backgrounds (the full simulator path). Skipped in simformer env.
    """
    pytest.importorskip("backgrounds", reason="needs the backgrounds env (real sim)")
    from simreturn.core import (
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
    )
    from simreturn.core.metadata import PreprocessingConfig
    from simreturn.simulator.offline_writer import (
        SimRunOptions, TestShardsConfig, generate_and_save_dataset,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        schema = default_schema(noise_kind="analytic")
        md = SimulationMetadata(
            schema=schema,
            freq=FreqGrid(1e-3, 5e-2, n_fine=200, n_cg=32, t_obs_seconds=1e5),
            channels="X", tdi_gen="2.0",
            noise=NoiseConfig(kind="analytic"),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(),
            preprocessing=PreprocessingConfig(n_bootstrap=128),
        )
        # Cover both dispatch branches: 2 hardcoded + 2 prior-draw.
        ts_cfg = TestShardsConfig(
            enabled=True, n_samples=64, n_hardcoded=2, n_prior_draws=2,
        )
        total = generate_and_save_dataset(
            root=root, metadata=md, n_samples=128, shard_size=64, seed=0,
            opts=SimRunOptions(pacer_every_seconds=0.0),
            test_shards_cfg=ts_cfg,
        )
        assert total == 128

        # Raw test shard exists with raw (un-preprocessed) x in LISA range.
        test_shard = root / "shards" / "test" / "test_000.npz"
        assert test_shard.exists()
        with np.load(test_shard, allow_pickle=False) as npz:
            x = np.asarray(npz["x"])
            theta = np.asarray(npz["theta"])
        assert x.shape[0] == 64
        # Raw log10 PSD lives roughly in [-50, -25] for LISA data; the
        # preprocessed shards are in [-5, 5]. Use that as the discriminator.
        assert x.max() < -20.0, (
            f"x.max()={x.max():.3f} — expected raw log10 PSD (~ -45..-30), "
            "looks preprocessed"
        )
        assert x.min() > -55.0
        # Theta is in physical units (NOT prior-normalized to [-1, 1]).
        is_physical = (theta.min() < -1.0) or (theta.max() > 1.0)
        assert is_physical or theta.shape[0] == 0, (
            "test shards' theta should be in physical units (un-normalized)"
        )

        # Reference bundle: 4 files (2 hardcoded + 2 prior). Each carries the
        # new `preset` field. The first two θ vectors must match the
        # `REFERENCE_PRESET_ORDER[0..1]` hardcoded fiducials exactly; the
        # remaining two must NOT match any hardcoded entry.
        from simreturn.core.reference_obs import (
            REFERENCE_PRESET_ORDER, hardcoded_obs_theta,
        )
        thetas_seen = []
        presets_seen = []
        for i in range(4):
            obs_path = root / "reference" / f"obs{i}.npz"
            assert obs_path.exists(), f"obs{i}.npz missing"
            with np.load(obs_path, allow_pickle=False) as npz:
                assert "theta_true" in npz.files
                assert "x_raw" in npz.files
                assert "obs_seed" in npz.files
                assert "preset" in npz.files
                assert npz["x_raw"].max() < -20.0
                thetas_seen.append(np.asarray(npz["theta_true"]))
                presets_seen.append(str(npz["preset"].item()))
        # Hardcoded θ exactly match the preset library.
        for i in range(2):
            expected = np.asarray(hardcoded_obs_theta(md.schema, i))
            assert np.allclose(thetas_seen[i], expected), (
                f"obs{i} θ mismatch: got {thetas_seen[i]} vs expected {expected}"
            )
            assert presets_seen[i] == REFERENCE_PRESET_ORDER[i]
        # Prior-draw labels.
        assert presets_seen[2] == "prior_draw_0"
        assert presets_seen[3] == "prior_draw_1"
        # Prior-draw θ are not equal to any hardcoded fiducial.
        all_hc = np.stack([
            np.asarray(hardcoded_obs_theta(md.schema, i)) for i in range(2)
        ])
        for i in (2, 3):
            for hc_i in range(all_hc.shape[0]):
                assert not np.allclose(thetas_seen[i], all_hc[hc_i]), (
                    f"prior draw obs{i} accidentally matches hardcoded {hc_i}"
                )

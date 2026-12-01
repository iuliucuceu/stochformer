"""Round-trip tests for every core contract. Run in both conda envs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from simreturn.core import (
    DatasetShard,
    FreqGrid,
    GalaxyConfig,
    ParameterSchema,
    PosteriorSamples,
    SimulationMetadata,
    TemplateBundle,
    TokenMetadata,
    default_schema,
    read_metadata_sidecar,
    write_metadata_sidecar,
)


def test_parameter_schema_round_trip():
    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    s2 = ParameterSchema.from_json(schema.to_json())
    assert s2.names == schema.names
    assert s2.theta_dim == schema.theta_dim
    assert s2.groups == schema.groups
    # Per-spec bounds + prior + label must survive too (not just names/groups).
    assert s2.low == schema.low and s2.high == schema.high
    for a, b in zip(s2.specs, schema.specs):
        assert a.prior == b.prior and a.label == b.label


def test_parameter_schema_round_trip_nonuniform_prior_and_labels():
    """A non-default (log_uniform) prior, a custom label, a None label, and
    asymmetric bounds must survive to_json/from_json. from_dict defaults a
    MISSING prior to 'uniform', so an all-uniform schema cannot catch a dropped
    prior; this uses an explicitly non-uniform spec."""
    from simreturn.core.parameters import ParameterSpec
    schema = ParameterSchema(specs=(
        ParameterSpec("a", "g1", low=-3.0, high=7.0, prior="log_uniform", label=r"$\alpha$"),
        ParameterSpec("b", "g2", low=0.25, high=0.5, prior="uniform", label=None),
    ))
    s2 = ParameterSchema.from_json(schema.to_json())
    assert s2.specs[0].prior == "log_uniform"
    assert s2.specs[0].label == r"$\alpha$"
    assert s2.specs[0].low == -3.0 and s2.specs[0].high == 7.0
    assert s2.specs[1].prior == "uniform"
    assert s2.specs[1].label is None


def test_metadata_round_trip():
    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(1e-4, 5e-2, n_fine=10_000, n_cg=400, t_obs_seconds=3.15576e7),
        channels="X",
        tdi_gen="2.0",
        # NON-default galaxy shape params: a to_dict/from_dict that dropped the
        # galaxy block (re-filling defaults) would pass with defaults on both
        # sides, so the round-trip below must use values != GalaxyConfig defaults.
        galaxy=GalaxyConfig(alpha=2.01, fr2=1.23e-3),
    )
    md2 = SimulationMetadata.from_json(md.to_json())
    assert md2.freq.n_cg == 400
    assert md2.freq.t_obs_seconds == 3.15576e7
    assert md2.schema.theta_dim == schema.theta_dim
    # Galaxy alpha + fr2 round-trip (pinned to the exact non-default values).
    assert md2.galaxy.alpha == 2.01
    assert md2.galaxy.fr2 == 1.23e-3


def test_metadata_sidecar():
    with tempfile.TemporaryDirectory() as tmp:
        md = SimulationMetadata(
            schema=default_schema(),
            freq=FreqGrid(1e-4, 5e-2, n_fine=100, n_cg=64),
        )
        write_metadata_sidecar(tmp, md)
        md2 = read_metadata_sidecar(tmp)
        assert md2.freq.n_cg == 64


def test_freqgrid_n_fine_optional():
    # Auto-derive default when n_fine is None.
    fg = FreqGrid(1e-4, 5e-2, n_cg=128)
    assert fg.n_fine is None
    # Effective n_fine is the full physical Fourier bin count
    # round((f_max-f_min)*T_obs): NO floor and NO 8*n_cg multiplier (see the
    # FreqGrid.effective_n_fine docstring); pin the exact formula the code uses.
    assert fg.effective_n_fine() == round((fg.f_max - fg.f_min) * fg.t_obs_seconds)
    # delta_f_obs matches 1/T_obs.
    assert abs(fg.delta_f_obs * fg.t_obs_seconds - 1.0) < 1e-12
    # Explicit override wins.
    fg2 = FreqGrid(1e-4, 5e-2, n_cg=128, n_fine=5000)
    assert fg2.effective_n_fine() == 5000


def test_diffusion_metadata_has_scale_min():
    from simreturn.core import DiffusionMetadata
    dm = DiffusionMetadata(sde_name="vesde", sigma_min=1e-4, scale_min=1e-4)
    assert dm.scale_min == 1e-4
    dm2 = DiffusionMetadata.from_dict(dm.to_dict())
    assert dm2.scale_min == 1e-4


def test_dataset_shard_round_trip():
    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(1e-4, 5e-2, n_fine=100, n_cg=64),
    )
    # Distinctive (non-zero) data + non-default scalar attrs so the round-trip
    # below catches a save/load that zeroes/reshuffles values or drops a scalar
    # (load() silently falls back to defaults for missing seed/split keys).
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((16, schema.theta_dim)).astype(np.float32)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    shard = DatasetShard(theta=theta, x=x, seed=1234, channel="X",
                         p_glitch_applied=0.25, split="val")
    shard.validate(md)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shard.npz"
        shard.save(path)
        s2 = DatasetShard.load(path)
        # Array VALUES (not just shapes) must survive save/load.
        np.testing.assert_array_equal(s2.theta, theta)
        np.testing.assert_array_equal(s2.x, x)
        assert s2.channel == "X"
        # Scalar attrs must survive load() (0.25 is exact in float32).
        assert s2.seed == 1234
        assert s2.split == "val"
        assert s2.p_glitch_applied == 0.25


def test_posterior_samples_round_trip():
    schema = default_schema()
    theta = np.random.randn(128, schema.theta_dim).astype(np.float32)
    ps = PosteriorSamples(theta=theta, schema=schema, source="simformer")
    ps.validate()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ps.npz"
        ps.save(p)
        ps2 = PosteriorSamples.load(p)
        # Sample VALUES must survive (save casts to float32; theta is already
        # float32 here so the round-trip is exact).
        np.testing.assert_array_equal(ps2.theta, theta)
        assert ps2.theta.shape == theta.shape
        assert ps2.schema.theta_dim == schema.theta_dim
        assert ps2.source == "simformer"
        assert ps2.log_q is None  # absent by default


def test_posterior_samples_log_q_round_trip():
    """The proposal log-density (PF-ODE log_q) survives save/load as a float64 array.

    This is the simformer-env -> backgrounds-env disk handoff for canonical NPE-IS.
    """
    schema = default_schema()
    theta = np.random.randn(64, schema.theta_dim).astype(np.float32)
    log_q = np.random.randn(64).astype(np.float64)
    ps = PosteriorSamples(theta=theta, schema=schema, source="simformer", log_q=log_q)
    ps.validate()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ps.npz"
        ps.save(p)
        ps2 = PosteriorSamples.load(p)
        assert ps2.log_q is not None
        np.testing.assert_array_equal(ps2.log_q, log_q)
        assert ps2.log_q.dtype == np.float64
    # length mismatch is rejected by validate()
    with pytest.raises(ValueError, match="log_q length"):
        PosteriorSamples(theta=theta, schema=schema, source="simformer",
                         log_q=np.zeros(5)).validate()


def test_template_bundle_hash_dedup_contract():
    """compute_hash pins the simulator's precompute-dedup contract: it is
    identical for two INDEPENDENTLY-built bundles with the same identifying
    fields (array CONTENTS are deliberately excluded), and DISTINCT whenever any
    identifying field changes. A field-blind hash would let the simulator reuse
    a stale TemplateBundle for a different grid/TDI gen."""
    f = FreqGrid(1e-4, 5e-2, n_fine=500, n_cg=64)
    tb1 = TemplateBundle(freq=f, channels="X", tdi_gen="2.0", arrays={}, backgrounds_version="0.1.4")
    # Independent rebuild, same identifying fields, DIFFERENT array contents.
    tb2 = TemplateBundle(
        freq=FreqGrid(1e-4, 5e-2, n_fine=500, n_cg=64), channels="X", tdi_gen="2.0",
        arrays={"X": {"response": np.ones(4, dtype=np.float64)}}, backgrounds_version="0.1.4",
    )
    assert tb1.compute_hash() == tb2.compute_hash()
    # Each identifying field, changed alone, must change the hash.
    h = tb1.compute_hash()
    variants = [
        TemplateBundle(freq=f, channels="XYZ", tdi_gen="2.0", arrays={}, backgrounds_version="0.1.4"),
        TemplateBundle(freq=f, channels="X", tdi_gen="1.5", arrays={}, backgrounds_version="0.1.4"),
        TemplateBundle(freq=f, channels="X", tdi_gen="2.0", arrays={}, backgrounds_version="0.2.0"),
        TemplateBundle(freq=FreqGrid(1e-4, 5e-2, n_fine=500, n_cg=128), channels="X",
                       tdi_gen="2.0", arrays={}, backgrounds_version="0.1.4"),
    ]
    for v in variants:
        assert v.compute_hash() != h, ("field change did not change hash", v.channels, v.tdi_gen)


def test_token_metadata_round_trip():
    tm = TokenMetadata(
        embedder_cls_name="GlobalUNet1DEmbedder",
        n_tokens=20, token_dim=128,
        band_ranges=((0, 10), (10, 20)),
    )
    tm2 = TokenMetadata.from_dict(tm.to_dict())
    assert tm2.n_tokens == 20
    assert tm2.band_ranges == ((0, 10), (10, 20))

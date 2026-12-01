"""Exactness of the data-embedder cache (`cache_data_embedding`).

The cache computes the 6 data tokens ONCE per x_obs and threads them into
every solver step via `precomputed_data_tokens` (the embedder is ~82% of
forward FLOPs and its input is pinned constant in posterior mode). This must
be numerically EXACT, not an approximation: same tokens, same transformer
inputs. Locked in here on a tiny XYZ model trained for a few steps (CPU):

  - `sample_posterior(..., cache_data_embedding=True)` matches the uncached
    call with the same PRNGKey to float32 fusion noise (the per-step network
    outputs differ only by XLA fusion reassociation; a wrong cache would
    produce O(1) differences in the sampled theta);
  - the guard refuses the cache for repaint (resampling_steps > 0), which
    re-noises conditioned tokens per step.

Tolerance rationale. The parity check compares theta in
PRIOR-WIDTH units, not raw absolute units. Raw theta mixes scales by more than
an order of magnitude (`log_Agal` ~ -42 with width 3, spline coeffs ~ 0 with
width 4.6), so a single `atol` means a different effective precision per
parameter and gives no honest headroom statement. On this fixture the deviation
is ~1e-5 prior-width units, while feeding the cached path a MISMATCHED x_obs moves
theta by several prior-width units. The threshold below therefore sits ~2 orders
above the float32 floor and ~3 orders below a genuine cache bug, and the failure
message reports the measured value so a regression is diagnosable rather than
just red. `test_cache_parity_discriminates_a_wrong_cache` pins the negative
control so the tolerance can never be loosened into vacuity.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import tempfile
from pathlib import Path

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="module")
def tiny_xyz_ckpt():
    from simreturn.core import (
        DatasetShard, FreqGrid, GalaxyConfig, GlitchConfig, NoiseConfig,
        SimulationMetadata, default_schema, sample_prior, write_metadata_sidecar,
    )
    from simreturn.data import OfflineShardReader
    from simreturn.training import SamplerConfig, TrainConfig, load_checkpoint, train

    tmp = tempfile.TemporaryDirectory()
    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    n_cg = 16
    freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg)
    md = SimulationMetadata(
        schema=schema, freq=freq, channels="XYZ", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
        simulator_draw_method="direct_coarse_wishart",
    )
    root = Path(tmp.name) / "run"
    write_metadata_sidecar(root, md)

    rng = np.random.default_rng(0)
    for i in range(2):
        theta = sample_prior(schema, 16, rng).astype(np.float32)
        x = rng.standard_normal((16, 9, n_cg)).astype(np.float32) * 0.5
        DatasetShard(
            theta=theta, x=x, seed=i, channel="XYZ",
            p_glitch_applied=0.0, split="train", data_layout="matrix9_xyz",
        ).save(root / "shards" / "train" / f"{i:06d}.npz")

    L_ref = np.broadcast_to(np.eye(3, dtype=np.complex128), (n_cg, 3, 3)).copy()
    np.savez(
        root / "matrix_whitening.npz",
        L_ref=L_ref, cg_freqs=freq.coarse_freqs(),
        theta_noise_ref=np.zeros(10, dtype=np.float64),
        regularization_eps=np.array(1e-6, dtype=np.float64),
    )
    td = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(td + 6, dtype=np.float32),
        std=np.ones(td + 6, dtype=np.float32),
        min_std=np.float32(1e-2),
        node_id=np.concatenate([
            np.arange(td, dtype=np.int64),
            np.full(n_cg, td + 0, dtype=np.int64),
            np.full(n_cg, td + 1, dtype=np.int64),
            np.full(n_cg, td + 2, dtype=np.int64),
            np.full(2 * n_cg, td + 3, dtype=np.int64),
            np.full(2 * n_cg, td + 4, dtype=np.int64),
            np.full(2 * n_cg, td + 5, dtype=np.int64),
        ]),
    )

    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    cfg = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"),
        num_steps=4, batch_size=8,
        embedder_cls_name="XYZGlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16), "n_freq_subbands": 2},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        n_bootstrap=16, log_every=2, checkpoint_every=4,
        sampler=SamplerConfig(method="sde", num_steps=6, batch_size=8),
        posterior_check_every=0,
    )
    train(cfg, reader, md)
    ckpt = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")

    rng_obs = np.random.default_rng(7)
    A = (rng_obs.standard_normal((n_cg, 3, 3))
         + 1j * rng_obs.standard_normal((n_cg, 3, 3))) / np.sqrt(2.0)
    x_obs = np.einsum("nij,nkj->nik", A, np.conjugate(A)).astype(np.complex64)
    yield ckpt, x_obs
    tmp.cleanup()
    # Drop this module's compiled executables + trained-model buffers rather than
    # carrying them for the rest of the session: the shared box runs the sweep
    # inside an 8 GiB memory cgroup and a single-process full run sits right at
    # the cap, where allocation pressure has knocked this very test over.
    jax.clear_caches()


#: Max |Delta theta| in PRIOR-WIDTH units accepted between the cached and
#: uncached samplers. The fixture's deviation is ~1e-5; a wrong cache gives ~6.
PARITY_TOL_PRIOR_WIDTHS: float = 1e-3


def _prior_width_deviation(ckpt, theta_a, theta_b):
    """max_i |theta_a - theta_b|_i / (high_i - low_i), plus the worst param name.

    Scale-free by construction, so one threshold means the same thing for
    `log_Agal` (width 3) and a spline coefficient (width 4.6). float64 promotion
    matters: theta is float32 and these are ~1e-5 differences of ~40-magnitude
    numbers.
    """
    schema = ckpt.simulation_metadata.schema
    low, high = schema.prior_low_high()
    width = np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)
    d = np.abs(np.asarray(theta_a, dtype=np.float64)
               - np.asarray(theta_b, dtype=np.float64)) / width[None, :]
    worst_col = int(np.argmax(d.max(axis=0)))
    return float(d.max()), schema.names[worst_col]


def _sample_pair(ckpt, x_obs_off, x_obs_on):
    """(uncached on x_obs_off, cached on x_obs_on) with identical PRNG + XLA state.

    Clearing caches between the two calls makes the comparison reproducible: both
    compile from the same state, so the residual is pure float32 fusion
    reassociation rather than whatever executables happened to be resident.
    """
    from simreturn.inference.sampling import sample_posterior

    kw = dict(n_samples=8, num_steps=6, sampling_batch_size=8)
    jax.clear_caches()
    ps_off = sample_posterior(ckpt, x_obs_off, rng=jax.random.PRNGKey(3), **kw)
    jax.clear_caches()
    ps_on = sample_posterior(ckpt, x_obs_on, rng=jax.random.PRNGKey(3),
                             cache_data_embedding=True, **kw)
    return ps_off, ps_on


def test_gated_checkpoint_dropped_its_data_heads(tiny_xyz_ckpt):
    """The fixture trains with the default conditioning_mode="posterior", so the
    AUTO gate must have dropped the data heads and recorded the resolved
    bool in the training_config snapshot. Split out of the parity test: it checks
    the train -> checkpoint -> rebuild chain, not the cache, and a failure here
    means something entirely different."""
    ckpt, _ = tiny_xyz_ckpt
    assert ckpt.training_config.get("emit_data_score_heads") is False
    assert not any("score_band" in k for k in ckpt.params)


def test_cache_data_embedding_sampling_parity(tiny_xyz_ckpt):
    """Cached == uncached to float32 fusion noise, in prior-width units."""
    ckpt, x_obs = tiny_xyz_ckpt
    ps_off, ps_on = _sample_pair(ckpt, x_obs, x_obs)
    dev, worst = _prior_width_deviation(ckpt, ps_on.theta, ps_off.theta)
    assert dev < PARITY_TOL_PRIOR_WIDTHS, (
        f"data-embedder cache is not exact: max deviation {dev:.3e} prior widths "
        f"(worst param {worst}), tolerance {PARITY_TOL_PRIOR_WIDTHS:.0e}. "
        f"Reference measurement on this fixture is 1.2e-5; a wrong cache gives "
        f"~6. A value near the reference but above tolerance means numerics "
        f"drifted; a value >= 0.1 means the cache is genuinely broken."
    )


def test_cache_parity_discriminates_a_wrong_cache(tiny_xyz_ckpt):
    """Negative control: the tolerance must be nowhere near a real cache bug.

    Feeding the cached path a DIFFERENT x_obs is exactly the failure mode the
    parity test exists to catch (stale / mismatched tokens). It must land orders
    of magnitude above `PARITY_TOL_PRIOR_WIDTHS`, otherwise that constant could
    be loosened until the test proves nothing.
    """
    ckpt, x_obs = tiny_xyz_ckpt
    rng = np.random.default_rng(99)
    A = (rng.standard_normal(x_obs.shape) + 1j * rng.standard_normal(x_obs.shape))
    A /= np.sqrt(2.0)
    x_mismatched = np.einsum("nij,nkj->nik", A, np.conjugate(A)).astype(x_obs.dtype)

    ps_off, ps_bad = _sample_pair(ckpt, x_obs, x_mismatched)
    dev, _ = _prior_width_deviation(ckpt, ps_bad.theta, ps_off.theta)
    assert dev > 100.0 * PARITY_TOL_PRIOR_WIDTHS, (
        f"a mismatched cache moved theta by only {dev:.3e} prior widths, which is "
        f"within 100x of the parity tolerance {PARITY_TOL_PRIOR_WIDTHS:.0e}: the "
        "parity test has lost its discriminating power."
    )


def test_cache_refused_for_repaint(tiny_xyz_ckpt):
    from simreturn.inference.sampling import sample_posterior

    ckpt, x_obs = tiny_xyz_ckpt
    with pytest.raises(ValueError, match="cache_data_embedding"):
        sample_posterior(
            ckpt, x_obs, n_samples=4, num_steps=4, sampling_batch_size=4,
            resampling_steps=2, sampling_method="repaint",
            cache_data_embedding=True, rng=jax.random.PRNGKey(0),
        )

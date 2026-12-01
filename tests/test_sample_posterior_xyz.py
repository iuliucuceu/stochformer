"""End-to-end XYZ posterior sampling: `sample_posterior` on an XYZ checkpoint.

Locks in the XYZ-aware inference path:

  - `_data_dim_from_layout(ckpt)` returns 9·n_cg for `matrix9_xyz`
    checkpoints, n_cg for `periodogram_1ch`.
  - `_preprocess_x_obs_xyz` accepts both (n_cg, 3, 3) complex raw S_cg
    AND (9, n_cg) float32 un-z-scored banded; produces a (9·n_cg,) flat
    float32 ready for scoresbibm.
  - `sample_posterior(ckpt, x_obs)` dispatches on `ckpt.data_layout`:
    XYZ checkpoints route to the new XYZ branch.

Backward compat: an X-channel checkpoint with no `data_layout` set still
runs through `_sample_posterior_x_channel` unchanged.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# _preprocess_x_obs_xyz: input shape dispatch
# ---------------------------------------------------------------------------

def _make_xyz_ckpt_stub(n_cg: int = 16, theta_dim: int = 13):
    """Minimal ckpt-like object exercising _preprocess_x_obs_xyz / _data_dim_from_layout."""
    from simreturn.data import MatrixWhitening

    class _Schema:
        pass
    schema = _Schema()
    schema.theta_dim = theta_dim

    class _Freq:
        def __init__(self, ncg): self.n_cg = ncg

    class _Md:
        def __init__(self, ncg, sch):
            self.schema = sch
            self.freq = _Freq(ncg)

    class _Stub:
        pass

    class _TokenMeta:
        # Full 9-channel embedder -> shard_channel_selection() is None, so
        # _data_dim_from_layout returns 9*n_cg. Mirrors ModelCheckpoint.token_metadata,
        # which _resolve_xyz_channel_selection reads for the channel-select hook.
        embedder_cls_name = "XYZGlobalUNet1DEmbedder"
        embedder_extra_kwargs: dict = {}

    stub = _Stub()
    stub.simulation_metadata = _Md(n_cg, schema)
    stub.data_layout = "matrix9_xyz"
    stub.token_metadata = _TokenMeta()
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n_cg, 3, 3)) + 1j * rng.standard_normal((n_cg, 3, 3))
    C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 1e-3 * np.eye(3)[None]
    stub.matrix_whitening = MatrixWhitening.from_C_noise_ref(
        C, cg_freqs, np.zeros(2),
    )
    return stub


def test_data_dim_from_layout_dispatches_correctly():
    from simreturn.inference.sampling import _data_dim_from_layout

    ckpt = _make_xyz_ckpt_stub(n_cg=16)
    assert _data_dim_from_layout(ckpt) == 9 * 16

    ckpt.data_layout = "periodogram_1ch"
    assert _data_dim_from_layout(ckpt) == 16

    # Legacy: data_layout missing entirely → default to periodogram_1ch.
    delattr(ckpt, "data_layout")
    assert _data_dim_from_layout(ckpt) == 16


def test_preprocess_x_obs_xyz_accepts_complex_raw_S_cg():
    """Raw `(n_cg, 3, 3)` complex64 sample covariance gets prewhitened +
    9-channel decomposed + band-aligned + flattened to (9·n_cg,) float32."""
    from simreturn.inference.sampling import _preprocess_x_obs_xyz

    n_cg = 16
    ckpt = _make_xyz_ckpt_stub(n_cg=n_cg)

    # Build a synthetic Hermitian PSD sample covariance.
    rng = np.random.default_rng(1)
    A = rng.standard_normal((n_cg, 3, 3)) + 1j * rng.standard_normal((n_cg, 3, 3))
    S_cg = np.einsum("nij,nkj->nik", A, np.conjugate(A)).astype(np.complex64)

    out = _preprocess_x_obs_xyz(S_cg, ckpt)
    assert out.shape == (9 * n_cg,)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_preprocess_x_obs_xyz_accepts_9channel_passthrough():
    """`(9, n_cg)` float32 un-z-scored banded passes through (already
    decomposed); only flatten is applied."""
    from simreturn.inference.sampling import _preprocess_x_obs_xyz

    n_cg = 16
    ckpt = _make_xyz_ckpt_stub(n_cg=n_cg)
    x = np.random.default_rng(2).standard_normal((9, n_cg)).astype(np.float32)

    out = _preprocess_x_obs_xyz(x, ckpt)
    assert out.shape == (9 * n_cg,)
    assert out.dtype == np.float32
    # Pass-through: row-major flatten matches reshape(-1).
    assert np.allclose(out, x.reshape(-1))


def test_preprocess_x_obs_xyz_rejects_unsupported_shape():
    from simreturn.inference.sampling import _preprocess_x_obs_xyz

    ckpt = _make_xyz_ckpt_stub(n_cg=16)
    with pytest.raises(ValueError, match="unsupported x_obs shape"):
        _preprocess_x_obs_xyz(np.zeros((16,)), ckpt)


def test_preprocess_x_obs_xyz_rejects_nonfinite():
    from simreturn.inference.sampling import _preprocess_x_obs_xyz

    ckpt = _make_xyz_ckpt_stub(n_cg=16)
    bad = np.zeros((9, 16), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        _preprocess_x_obs_xyz(bad, ckpt)


def test_preprocess_x_obs_xyz_requires_matrix_whitening_for_complex_input():
    """Complex (n_cg, 3, 3) input requires a matrix_whitening attached;
    a checkpoint without one raises a clear error pointing at the writer."""
    from simreturn.inference.sampling import _preprocess_x_obs_xyz

    ckpt = _make_xyz_ckpt_stub(n_cg=16)
    ckpt.matrix_whitening = None
    rng = np.random.default_rng(3)
    A = rng.standard_normal((16, 3, 3)) + 1j * rng.standard_normal((16, 3, 3))
    S_cg = np.einsum("nij,nkj->nik", A, np.conjugate(A)).astype(np.complex64)

    with pytest.raises(ValueError, match="matrix_whitening"):
        _preprocess_x_obs_xyz(S_cg, ckpt)


# ---------------------------------------------------------------------------
# End-to-end smoke: train tiny XYZ → sample_posterior on monitor obs format
# ---------------------------------------------------------------------------

@pytest.mark.gpu  # trains a model + multiple sample calls; the rest of this file
# is light preprocessing unit tests (CPU).
def test_sample_posterior_xyz_end_to_end_smoke():
    """Train a tiny XYZ model for a few steps, then call `sample_posterior`
    with a fabricated `(n_cg, 3, 3)` complex obs. Verifies the dispatch
    works end-to-end + the returned PosteriorSamples has the right schema.
    """
    from simreturn.core import (
        DatasetShard, FreqGrid, GalaxyConfig, GlitchConfig, NoiseConfig,
        SimulationMetadata, default_schema, sample_prior, write_metadata_sidecar,
    )
    from simreturn.data import MatrixWhitening, OfflineShardReader
    from simreturn.inference.sampling import sample_posterior
    from simreturn.training import SamplerConfig, TrainConfig, train

    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        n_cg = 16
        freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg)
        md = SimulationMetadata(
            schema=schema, freq=freq, channels="XYZ", tdi_gen="2.0",
            noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
            simulator_draw_method="direct_coarse_wishart",
        )
        root = Path(tmp) / "run"
        write_metadata_sidecar(root, md)

        rng = np.random.default_rng(0)
        for i in range(3):
            theta = sample_prior(schema, 32, rng).astype(np.float32)
            x = rng.standard_normal((32, 9, n_cg)).astype(np.float32) * 0.5
            DatasetShard(
                theta=theta, x=x, seed=i, channel="XYZ",
                p_glitch_applied=0.0, split="train",
                data_layout="matrix9_xyz",
            ).save(root / "shards" / "train" / f"{i:06d}.npz")

        # Synthetic (identity-ish) MatrixWhitening + 6-band z-score sidecar.
        L_ref = np.broadcast_to(
            np.eye(3, dtype=np.complex128), (n_cg, 3, 3),
        ).copy()
        np.savez(
            root / "matrix_whitening.npz",
            L_ref=L_ref,
            cg_freqs=freq.coarse_freqs(),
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
            data_root=str(root),
            save_dir=str(root / "ckpt"),
            num_steps=8, batch_size=8,
            embedder_cls_name="XYZGlobalUNet1DEmbedder",
            # n_cg=16 → use K=2 freq sub-bands (16 % 2 == 0). Default K=5
            # would fail divisibility; tests pin K explicitly for smoke speed.
            embedder_kwargs={"channels": (8, 16, 32), "n_freq_subbands": 2},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=16, log_every=4, checkpoint_every=4,
            sampler=SamplerConfig(method="sde", num_steps=8, batch_size=4),
            posterior_check_every=0,  # disable monitor in this smoke
        )
        ckpt = train(cfg, reader, md)
        assert ckpt.data_layout == "matrix9_xyz"
        assert ckpt.matrix_whitening is not None

        # Build a fake "obs" S_cg in the same shape the writer would produce.
        rng2 = np.random.default_rng(123)
        A = rng2.standard_normal((n_cg, 3, 3)) + 1j * rng2.standard_normal((n_cg, 3, 3))
        S_cg_obs = (np.einsum("nij,nkj->nik", A, np.conjugate(A))
                    + 1e-3 * np.eye(3)[None]).astype(np.complex64)

        ps = sample_posterior(
            ckpt, x_obs=S_cg_obs, n_samples=8,
            num_steps=4, sampling_batch_size=4,
        )
        assert ps.theta.shape == (8, schema.theta_dim)
        assert ps.theta.dtype == np.float32
        assert np.all(np.isfinite(ps.theta))
        # Complex raw S_cg is not float32: sample_posterior stores shape/dtype
        # in extras instead of x_obs.
        assert ps.x_obs is None
        assert ps.extras["x_obs_raw_shape"] == [n_cg, 3, 3]

        # Same checkpoint also accepts the (9, n_cg) un-z-scored format.
        x_alt = rng2.standard_normal((9, n_cg)).astype(np.float32)
        ps2 = sample_posterior(
            ckpt, x_obs=x_alt, n_samples=4,
            num_steps=4, sampling_batch_size=4,
        )
        assert ps2.theta.shape == (4, schema.theta_dim)


# ---------------------------------------------------------------------------
# The SEGMENTED layouts. Without its own dispatch a `matrix9_xyz_seg` checkpoint
# would fall through to the SINGLE-CHANNEL branch without a word.
# ---------------------------------------------------------------------------


def _make_seg_ckpt_stub(n_seg=4, n_cg=9, n_fine=20, theta_dim=27, amp=False):
    class _Seg:
        def __init__(self, ns): self.n_seg = ns

    stub = _make_xyz_ckpt_stub(n_cg=n_cg, theta_dim=theta_dim)
    stub.data_layout = "amplitude6_xyz_seg" if amp else "matrix9_xyz_seg"
    stub.simulation_metadata.segments = _Seg(n_seg)
    stub.simulation_metadata.freq.effective_n_fine = lambda: n_fine
    return stub


def test_segmented_layouts_are_not_routed_to_the_single_channel_branch():
    from simreturn.inference.sampling import SEGMENTED_LAYOUTS, _data_dim_from_layout

    assert SEGMENTED_LAYOUTS == {"matrix9_xyz_seg", "amplitude6_xyz_seg"}
    ck = _make_seg_ckpt_stub()
    # 4 * 22 * 9 = 792, NOT n_cg = 9 (which is what the fall-through gave)
    assert _data_dim_from_layout(ck) == 4 * 22 * 9
    ck_amp = _make_seg_ckpt_stub(amp=True)
    assert _data_dim_from_layout(ck_amp) == 4 * 22 * 9 + 4 * 6 * 20


def test_preprocess_segmented_accepts_the_packed_forms():
    from simreturn.inference.sampling import _preprocess_x_obs_segmented

    ck = _make_seg_ckpt_stub()
    packed = np.random.default_rng(0).normal(size=(4, 22, 9)).astype(np.float32)
    flat = _preprocess_x_obs_segmented(packed, ck)
    assert flat.shape == (4 * 22 * 9,) and flat.dtype == np.float32
    assert np.array_equal(flat, _preprocess_x_obs_segmented(flat, ck))


def test_preprocess_segmented_REFUSES_the_raw_covariance():
    """`x_raw` is the reference likelihood's copy. Packing it here would be a
    second implementation of the device packer, free to drift from the writer's;
    the obs file stores the packed `x` for exactly this reason."""
    from simreturn.inference.sampling import _preprocess_x_obs_segmented

    ck = _make_seg_ckpt_stub()
    raw = np.zeros((4, 9, 3, 3), dtype=np.complex128)
    with pytest.raises(TypeError, match="PACKED"):
        _preprocess_x_obs_segmented(raw, ck)


def test_preprocess_segmented_refuses_a_wrong_size_rather_than_reshaping():
    from simreturn.inference.sampling import _preprocess_x_obs_segmented

    ck = _make_seg_ckpt_stub()
    with pytest.raises(ValueError, match="wants"):
        _preprocess_x_obs_segmented(np.zeros((4, 22, 8), dtype=np.float32), ck)

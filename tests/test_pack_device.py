"""Device packer parity against the numpy reference (gate G8).

CPU-fast: jax on CPU with synthetic bases, no `backgrounds`. The numpy versions in
`data/` stay the readable definition; this file is what makes the jitted mirror
trustworthy, so every channel is compared elementwise rather than in aggregate.

Also covers the two things G7 names explicitly:

* the z-score node ids are **shared across the 35 segments**: 770 nodes instead
  of 22 would silently divide every per-node statistic by 35;
* a dropped segment must read as exactly zero AFTER the z-score, not as whatever
  the z-score maps zero to.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from simreturn.data.amplitude_channels import to_amplitude6  # noqa: E402
from simreturn.data.physics_channels import (  # noqa: E402
    PhysicsChannelBasis,
    null_direction_from_C_noise,
    to_22channel,
)
from simreturn.data.whitening import SEGMENTED_DIAG_FLOOR, MatrixWhitening  # noqa: E402
from simreturn.simulator.pack_device import (  # noqa: E402
    N_POOLED_CHANNELS,
    build_device_pack_context,
    pack_amplitude_jax,
    pack_pooled_jax,
    pack_segmented_jax,
    segmented_node_id,
)

N_CG = 20
N_FINE = 48
N_SEG = 6
THETA_DIM = 27


@pytest.fixture(scope="module")
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def _max_abs(got, want):
    """Max ABSOLUTE difference between the two implementations.

    Absolute is the right metric here precisely because all 22 channels are
    SCALE-FREE and O(1) by construction (the widest is `log10 tr` at about
    +-7). A per-element RELATIVE metric is actively misleading: `det/tr^3` and
    `I2/tr^2` are exactly zero at `N_j < 3`, so numpy's and jax's different
    determinant routines differ by ~1e-16 there and any relative measure explodes
    while telling you nothing.
    """
    return float(np.abs(np.asarray(got) - np.asarray(want)).max())


def _hpd(rng, n, dof=8, scale=None):
    S = np.zeros((n, 3, 3), dtype=np.complex128)
    for j in range(n):
        s = 1.0 if scale is None else float(scale[j])
        z = (rng.normal(size=(dof, 3)) + 1j * rng.normal(size=(dof, 3))) / np.sqrt(2.0)
        S[j] = (z.conj().T @ z) / dof * s
    return S


def _whitener(rng, n):
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 2.0 * np.eye(3)
    C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
    return MatrixWhitening.from_C_noise_ref(
        C, np.geomspace(7e-5, 2.9e-2, n), np.zeros(12),
        diag_floor=SEGMENTED_DIAG_FLOOR,
    ), C


def _basis(rng, C, w):
    n = C.shape[0]
    Li = w.L_ref_inv
    B_raw = np.stack([
        np.einsum("nij,nkj->nik",
                  rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3)),
                  np.conjugate(rng.normal(size=(n, 3, 3))
                               + 1j * rng.normal(size=(n, 3, 3))))
        + 2.0 * np.eye(3)
        for _ in range(3)
    ]).astype(np.complex128)
    B_raw = 0.5 * (B_raw + np.conjugate(np.swapaxes(B_raw, -1, -2)))
    B_t = np.einsum("nij,knjl,nml->knim", Li, B_raw, np.conjugate(Li))
    t_raw = (rng.normal(size=(6, n, 3)) + 1j * rng.normal(size=(6, n, 3))).astype(np.complex128)
    t_t = np.einsum("nij,mnj->mni", Li, t_raw)
    nd, nn2, lr = null_direction_from_C_noise(C, w.L_ref)
    return PhysicsChannelBasis(
        freqs=np.geomspace(7e-5, 2.9e-2, n), B_tilde=B_t,
        B_norm=np.linalg.norm(B_t.reshape(3, n, 9), axis=-1),
        t_tilde=t_t,
        t_norm2=np.real(np.einsum("mni,mni->mn", np.conjugate(t_t), t_t)),
        mosa_ids=np.asarray([12, 23, 31, 13, 21, 32]),
        null_dir_whitened=nd, null_norm2=nn2, lam_ratio=lr,
        whitener_theta_noise_ref=np.zeros(12),
    )


@pytest.fixture(scope="module")
def setup(x64):
    rng = np.random.default_rng(0)
    wc, Cc = _whitener(rng, N_CG)
    bc = _basis(rng, Cc, wc)
    wf, _ = _whitener(rng, N_FINE)
    ctx = build_device_pack_context(wc, bc, whitening_fine=wf)
    return dict(wc=wc, bc=bc, wf=wf, ctx=ctx, rng=rng)


# ---------------------------------------------------------------------------


class TestPooledParity:
    def test_matches_numpy_channel_by_channel(self, setup):
        rng = np.random.default_rng(1)
        S = np.stack([_hpd(rng, N_CG, dof=8) for _ in range(N_SEG)])
        want = to_22channel(setup["wc"].whiten(S), setup["wc"], setup["bc"])
        got = np.asarray(pack_pooled_jax(jnp.asarray(S), setup["ctx"]))
        assert got.shape == want.shape == (N_SEG, N_POOLED_CHANNELS, N_CG)
        for c in range(N_POOLED_CHANNELS):
            err = float(np.abs(got[:, c] - want[:, c]).max())
            assert err < 1e-10, f"channel {c} differs by {err:.3e}"

    def test_parity_across_15_decades_of_scale(self, setup):
        """The regime the two implementations could plausibly diverge in."""
        rng = np.random.default_rng(2)
        S = np.stack([
            _hpd(rng, N_CG, dof=8, scale=np.logspace(-7, 8, N_CG))
            for _ in range(3)
        ])
        want = to_22channel(setup["wc"].whiten(S), setup["wc"], setup["bc"])
        got = np.asarray(pack_pooled_jax(jnp.asarray(S), setup["ctx"]))
        assert _max_abs(got, want) < 1e-9

    def test_parity_at_low_dof(self, setup):
        """`N_j = 1` and 2: exactly rank-deficient, where the guards bite."""
        rng = np.random.default_rng(3)
        for dof in (1, 2):
            S = _hpd(rng, N_CG, dof=dof)
            want = to_22channel(setup["wc"].whiten(S), setup["wc"], setup["bc"])
            got = np.asarray(pack_pooled_jax(jnp.asarray(S), setup["ctx"]))
            assert np.isfinite(got).all()
            assert _max_abs(got, want) < 1e-9, f"dof={dof}"

    def test_parity_on_an_all_zero_segment(self, setup):
        """A dropped segment: both paths must give exactly zero, not NaN."""
        S = np.zeros((N_CG, 3, 3), dtype=np.complex128)
        want = to_22channel(setup["wc"].whiten(S), setup["wc"], setup["bc"])
        got = np.asarray(pack_pooled_jax(jnp.asarray(S), setup["ctx"]))
        assert np.isfinite(got).all()
        # channels 0-2 are log10(floor); 9-21 are exactly 0 by the presence mask
        assert np.allclose(got, want, atol=0.0, rtol=1e-12)
        assert np.all(got[9:] == 0.0)

    def test_jit_compiles_and_agrees(self, setup):
        rng = np.random.default_rng(4)
        S = jnp.asarray(_hpd(rng, N_CG, dof=8))
        f = jax.jit(lambda s: pack_pooled_jax(s, setup["ctx"]))
        assert np.allclose(np.asarray(f(S)), np.asarray(pack_pooled_jax(S, setup["ctx"])))

    def test_whitening_uses_the_inverse_not_a_solve(self, setup):
        """The point: no triangular solve in the jaxpr."""
        rng = np.random.default_rng(5)
        S = jnp.asarray(_hpd(rng, N_CG))
        txt = str(jax.make_jaxpr(lambda s: pack_pooled_jax(s, setup["ctx"]))(S))
        assert "triangular_solve" not in txt
        assert "cholesky" not in txt


class TestAmplitudeParity:
    def test_matches_numpy(self, setup):
        rng = np.random.default_rng(6)
        z = (rng.normal(size=(N_SEG, N_FINE, 3))
             + 1j * rng.normal(size=(N_SEG, N_FINE, 3))) / np.sqrt(2.0)
        want = to_amplitude6(setup["wf"].whiten_amplitude(z))
        got = np.asarray(pack_amplitude_jax(jnp.asarray(z), setup["ctx"]))
        assert got.shape == want.shape == (N_SEG, 6, N_FINE)
        assert np.abs(got - want).max() < 1e-11

    def test_parity_over_a_wide_scale_range(self, setup):
        rng = np.random.default_rng(7)
        scale = np.sqrt(np.logspace(-6, 6, N_FINE))[:, None]
        z = ((rng.normal(size=(N_FINE, 3)) + 1j * rng.normal(size=(N_FINE, 3)))
             / np.sqrt(2.0) * scale)
        want = to_amplitude6(setup["wf"].whiten_amplitude(z))
        got = np.asarray(pack_amplitude_jax(jnp.asarray(z), setup["ctx"]))
        assert np.abs(got - want).max() < 1e-10

    def test_missing_fine_whitener_is_refused(self, setup):
        ctx = build_device_pack_context(setup["wc"], setup["bc"])   # no fine
        rng = np.random.default_rng(8)
        z = jnp.asarray(rng.normal(size=(N_FINE, 3)) + 0j)
        with pytest.raises(ValueError, match="needs the FINE whitener"):
            pack_amplitude_jax(z, ctx)


class TestNodeIds:
    def test_22_data_nodes_shared_across_segments(self):
        """G7: 770 nodes instead of 22 divides every statistic by 35."""
        ids = segmented_node_id(THETA_DIM, N_SEG, N_CG)
        assert ids.shape[0] == THETA_DIM + N_SEG * N_POOLED_CHANNELS * N_CG
        assert np.array_equal(ids[:THETA_DIM], np.arange(THETA_DIM))
        data = ids[THETA_DIM:]
        assert len(np.unique(data)) == N_POOLED_CHANNELS
        assert data.min() == THETA_DIM
        assert data.max() == THETA_DIM + N_POOLED_CHANNELS - 1

    def test_channel_c_of_every_segment_shares_one_node(self):
        ids = segmented_node_id(THETA_DIM, N_SEG, N_CG)
        data = ids[THETA_DIM:].reshape(N_SEG, N_POOLED_CHANNELS, N_CG)
        for c in range(N_POOLED_CHANNELS):
            assert len(np.unique(data[:, c, :])) == 1
            assert data[0, c, 0] == THETA_DIM + c
        # and different channels are different nodes
        assert len(np.unique(data[0, :, 0])) == N_POOLED_CHANNELS


class TestEndToEnd:
    def _inputs(self, rng, n=3):
        S = np.stack([
            np.stack([_hpd(rng, N_CG, dof=8) for _ in range(N_SEG)])
            for _ in range(n)
        ])
        z = ((rng.normal(size=(n, N_SEG, N_FINE, 3))
              + 1j * rng.normal(size=(n, N_SEG, N_FINE, 3))) / np.sqrt(2.0))
        return S, z

    def test_shapes_and_dtypes(self, setup):
        rng = np.random.default_rng(9)
        S, z = self._inputs(rng)
        x, za = pack_segmented_jax(
            jnp.asarray(S), setup["ctx"], jnp.asarray(z), apply_zscore=False
        )
        assert x.shape == (3, N_SEG, N_POOLED_CHANNELS, N_CG)
        assert x.dtype == jnp.float32
        assert za.shape == (3, N_SEG, 6, N_FINE)
        assert za.dtype == jnp.float16

    def test_pooled_only_layout_returns_none(self, setup):
        rng = np.random.default_rng(10)
        S, _ = self._inputs(rng)
        x, za = pack_segmented_jax(jnp.asarray(S), setup["ctx"], apply_zscore=False)
        assert za is None
        assert x.shape[1:] == (N_SEG, N_POOLED_CHANNELS, N_CG)

    def test_presence_zeroes_both_blocks(self, setup):
        rng = np.random.default_rng(11)
        S, z = self._inputs(rng)
        pres = np.ones((3, N_SEG), dtype=bool)
        pres[1, 2] = False
        pres[0, 5] = False
        x, za = pack_segmented_jax(
            jnp.asarray(S), setup["ctx"], jnp.asarray(z),
            presence=jnp.asarray(pres), apply_zscore=False,
        )
        x, za = np.asarray(x), np.asarray(za)
        assert np.all(x[1, 2] == 0.0) and np.all(za[1, 2] == 0.0)
        assert np.all(x[0, 5] == 0.0) and np.all(za[0, 5] == 0.0)
        assert np.abs(x[0, 0]).max() > 0

    def test_absent_segment_is_zero_AFTER_the_zscore(self, setup):
        """Not "whatever the z-score maps zero to", which would be a big offset."""
        from simreturn.data.stats import ZScore

        rng = np.random.default_rng(12)
        S, z = self._inputs(rng)
        n_nodes = THETA_DIM + N_POOLED_CHANNELS
        zs = ZScore(
            mean=np.full(n_nodes, 3.0, dtype=np.float32),
            std=np.full(n_nodes, 2.0, dtype=np.float32),
        )
        ctx = build_device_pack_context(
            setup["wc"], setup["bc"], whitening_fine=setup["wf"],
            z_score=zs, theta_dim=THETA_DIM,
        )
        pres = np.ones((3, N_SEG), dtype=bool)
        pres[0, 1] = False
        x, _ = pack_segmented_jax(
            jnp.asarray(S), ctx, jnp.asarray(z),
            presence=jnp.asarray(pres), apply_zscore=True,
        )
        x = np.asarray(x)
        assert np.all(x[0, 1] == 0.0)
        # a present segment really was z-scored (mean 3, std 2 shifts everything)
        no_zs, _ = pack_segmented_jax(
            jnp.asarray(S), ctx, jnp.asarray(z), apply_zscore=False
        )
        assert np.allclose(x[0, 0], (np.asarray(no_zs)[0, 0] - 3.0) / 2.0, atol=1e-5)

    def test_zscore_is_per_channel_not_per_bin(self, setup):
        """One (mean, std) per CHANNEL, broadcast over bins and segments."""
        from simreturn.data.stats import ZScore

        rng = np.random.default_rng(13)
        S, _ = self._inputs(rng, n=2)
        n_nodes = THETA_DIM + N_POOLED_CHANNELS
        mean = np.arange(n_nodes, dtype=np.float32)
        zs = ZScore(mean=mean, std=np.ones(n_nodes, dtype=np.float32))
        ctx = build_device_pack_context(
            setup["wc"], setup["bc"], z_score=zs, theta_dim=THETA_DIM,
        )
        raw, _ = pack_segmented_jax(jnp.asarray(S), ctx, apply_zscore=False)
        got, _ = pack_segmented_jax(jnp.asarray(S), ctx, apply_zscore=True)
        raw, got = np.asarray(raw), np.asarray(got)
        for c in range(N_POOLED_CHANNELS):
            assert np.allclose(got[..., c, :], raw[..., c, :] - (THETA_DIM + c), atol=1e-4)

    def test_jit_end_to_end(self, setup):
        rng = np.random.default_rng(14)
        S, z = self._inputs(rng, n=2)
        f = jax.jit(
            lambda s, zz: pack_segmented_jax(s, setup["ctx"], zz, apply_zscore=False)
        )
        x, za = f(jnp.asarray(S), jnp.asarray(z))
        assert np.isfinite(np.asarray(x)).all()
        assert np.isfinite(np.asarray(za).astype(np.float64)).all()

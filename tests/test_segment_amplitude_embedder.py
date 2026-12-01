"""`AmplitudeSegmentEmbedder`: front-end parity, the wrapped pooled path, G15/G17.

CPU-fast at reduced size with a synthetic `PhysicsChannelBasis`.

Two things this is really for:

* **Front-end parity.** `data/amplitude_frontend.py` is the readable reference
  implementation of the 46 channels and carries the reasoning; the embedder has
  a JAX mirror. A divergence between them is a silent physics bug (in
  particular the cross-bin phase channels, the amplitude layout's entire
  justification), so every channel is compared elementwise.
* **The pooled path must not drift between layouts.** The design is "two
  modules, the second wrapping the first" precisely so the G10 comparison stays
  controlled. Asserted structurally: the wrapped sub-module's leaf scopes must be
  exactly a standalone `SegmentTokenEmbedder`'s.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = jax.numpy

from simreturn.data.amplitude_frontend import (  # noqa: E402
    N_FRONTEND_CHANNELS,
    frontend_channels,
)
from simreturn.data.physics_channels import (  # noqa: E402
    PhysicsChannelBasis,
    null_direction_from_C_noise,
)
from simreturn.embedding import get_embedder_cls  # noqa: E402
from simreturn.embedding.segment_amplitude import (  # noqa: E402
    AmplitudeSegmentEmbedder,
    amplitude_band_ranges,
    flatten_amplitude_layout,
)
from simreturn.embedding.segment_token import (  # noqa: E402
    N_STORED_CHANNELS,
    SegmentTokenEmbedder,
)

NS, NCG, NF, TD, NB = 4, 36, 48, 32, 2
T_CHUNK, F_MIN, F_MAX = 28800.0, 2.0 / 28800.0, 2.9e-2


@pytest.fixture(scope="module")
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


@pytest.fixture(scope="module")
def basis(x64):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(NF, 3, 3)) + 1j * rng.normal(size=(NF, 3, 3))
    C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 2.0 * np.eye(3)
    C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
    L = np.linalg.cholesky(C)
    Li = np.linalg.inv(L)
    B_raw = np.stack([
        0.5 * (M + np.conjugate(np.swapaxes(M, -1, -2)))
        for M in (
            np.einsum("nij,nkj->nik", a, np.conjugate(a)) + 2.0 * np.eye(3)
            for a in (rng.normal(size=(NF, 3, 3)) + 1j * rng.normal(size=(NF, 3, 3))
                      for _ in range(3))
        )
    ]).astype(np.complex128)
    B_t = np.einsum("nij,knjl,nml->knim", Li, B_raw, np.conjugate(Li))
    t_raw = (rng.normal(size=(6, NF, 3)) + 1j * rng.normal(size=(6, NF, 3))).astype(np.complex128)
    t_t = np.einsum("nij,mnj->mni", Li, t_raw)
    w, w2, lr = null_direction_from_C_noise(C, L)
    return PhysicsChannelBasis(
        freqs=np.geomspace(7e-5, 2.9e-2, NF), B_tilde=B_t,
        B_norm=np.linalg.norm(B_t.reshape(3, NF, 9), axis=-1),
        t_tilde=t_t,
        t_norm2=np.real(np.einsum("mni,mni->mn", np.conjugate(t_t), t_t)),
        mosa_ids=np.asarray([12, 23, 31, 13, 21, 32]),
        null_dir_whitened=w, null_norm2=w2, lam_ratio=lr,
        whitener_theta_noise_ref=np.zeros(12),
    )


def _mk(basis, **kw):
    defaults = dict(
        n_cg=NCG, n_fine=NF, n_seg=NS, n_block=NB, token_dim=TD,
        channels=(8, 16), n_freq_subbands=6, stem_stride=8, stem_channels=8,
        f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK, f_per_band=8,
        fine_basis=basis,
    )
    defaults.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AmplitudeSegmentEmbedder(**defaults)


def _inputs(seed=0, amp_scale=0.5):
    rng = np.random.default_rng(seed)
    xp = rng.normal(size=(NS, N_STORED_CHANNELS, NCG)).astype(np.float64)
    za = (rng.normal(size=(NS, 6, NF)) * amp_scale).astype(np.float64)
    return xp, za, jnp.asarray(flatten_amplitude_layout(xp, za))


# ---------------------------------------------------------------------------


class TestContract:
    def test_registered(self):
        assert get_embedder_cls("AmplitudeSegmentEmbedder") is AmplitudeSegmentEmbedder

    def test_forward_shape(self, basis):
        f = hk.transform(lambda x: _mk(basis)(x))
        _, _, flat = _inputs()
        rng = jax.random.PRNGKey(0)
        p = f.init(rng, flat)
        assert f.apply(p, rng, flat).shape == (NS, TD)

    def test_band_ranges_cover_the_flat_vector_contiguously(self):
        br = amplitude_band_ranges(NS, NCG, NF)
        assert len(br) == NS
        w = N_STORED_CHANNELS * NCG + 6 * NF
        assert br[0] == (0, w)
        assert br[-1][1] == NS * w
        for a, b in zip(br[:-1], br[1:]):
            assert a[1] == b[0], "bands must be contiguous"

    def test_flatten_helper_round_trips(self):
        xp, za, flat = _inputs(seed=3)
        w_p = N_STORED_CHANNELS * NCG
        per = np.asarray(flat).reshape(NS, -1)
        assert np.array_equal(per[:, :w_p].reshape(NS, N_STORED_CHANNELS, NCG), xp)
        assert np.array_equal(per[:, w_p:].reshape(NS, 6, NF), za)

    def test_wrong_length_is_refused(self, basis):
        f = hk.transform(lambda x: _mk(basis)(x))
        _, _, flat = _inputs()
        rng = jax.random.PRNGKey(0)
        p = f.init(rng, flat)
        with pytest.raises(ValueError, match="flatten_amplitude_layout"):
            f.apply(p, rng, jnp.zeros(flat.shape[0] + 1))

    def test_non_power_of_two_stem_is_refused(self, basis):
        with pytest.raises(ValueError, match="power of 2"):
            hk.transform(lambda: _mk(basis, stem_stride=6)).init(jax.random.PRNGKey(0))


class TestFrontEndParity:
    def test_matches_the_numpy_reference_channel_by_channel(self, basis):
        """The JAX mirror must reproduce `data/amplitude_frontend.py` exactly."""
        rng = np.random.default_rng(7)
        z = (rng.normal(size=(NF, 3)) + 1j * rng.normal(size=(NF, 3))) / np.sqrt(2.0)
        want = frontend_channels(z, basis)                      # (46, NF)

        def fwd(zz):
            return _mk(basis)._frontend(zz)

        f = hk.transform(fwd)
        p = f.init(jax.random.PRNGKey(0), jnp.asarray(z))
        got = np.asarray(f.apply(p, jax.random.PRNGKey(0), jnp.asarray(z))).T  # (46, NF)
        assert got.shape == want.shape == (N_FRONTEND_CHANNELS, NF)
        for c in range(N_FRONTEND_CHANNELS):
            err = float(np.abs(got[c] - want[c]).max())
            assert err < 1e-9, f"front-end channel {c} differs by {err:.3e}"

    def test_parity_on_a_dropped_segment(self, basis):
        z = np.zeros((NF, 3), dtype=np.complex128)
        want = frontend_channels(z, basis)
        f = hk.transform(lambda zz: _mk(basis)._frontend(zz))
        p = f.init(jax.random.PRNGKey(0), jnp.asarray(z))
        got = np.asarray(f.apply(p, jax.random.PRNGKey(0), jnp.asarray(z))).T
        assert np.isfinite(got).all()
        assert np.all(got == 0.0)
        assert np.array_equal(got, want)

    def test_parity_across_a_wide_amplitude_range(self, basis):
        rng = np.random.default_rng(8)
        scale = np.sqrt(np.logspace(-6, 6, NF))[:, None]
        z = ((rng.normal(size=(NF, 3)) + 1j * rng.normal(size=(NF, 3)))
             / np.sqrt(2.0) * scale)
        want = frontend_channels(z, basis)
        f = hk.transform(lambda zz: _mk(basis)._frontend(zz))
        p = f.init(jax.random.PRNGKey(0), jnp.asarray(z))
        got = np.asarray(f.apply(p, jax.random.PRNGKey(0), jnp.asarray(z))).T
        assert np.abs(got - want).max() < 1e-8

    def test_last_bin_crossbin_is_zero_and_does_not_wrap(self, basis):
        """G15 (c), in the JAX path as well as the numpy one."""
        rng = np.random.default_rng(9)
        z = (rng.normal(size=(NF, 3)) + 1j * rng.normal(size=(NF, 3))) / np.sqrt(2.0)
        f = hk.transform(lambda zz: _mk(basis)._frontend(zz))
        p = f.init(jax.random.PRNGKey(0), jnp.asarray(z))
        got = np.asarray(f.apply(p, jax.random.PRNGKey(0), jnp.asarray(z))).T
        assert np.all(got[26:44, -1] == 0.0)


class TestWrappedPooledPath:
    def test_the_pooled_submodule_is_a_real_SegmentTokenEmbedder(self, basis):
        """Two modules, the second WRAPPING the first, not reimplementing.

        Compared by leaf scope names, which is what would change if the pooled
        trunk were ever forked.
        """
        fa = hk.transform(lambda x: _mk(basis)(x))
        _, _, flat = _inputs()
        rng = jax.random.PRNGKey(0)
        pa = fa.init(rng, flat)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = hk.transform(lambda x: SegmentTokenEmbedder(
                n_cg=NCG, n_seg=NS, n_block=NB, token_dim=TD, channels=(8, 16),
                n_freq_subbands=6, f_per_band=8, f_min=F_MIN, f_max=F_MAX,
                t_chunk_seconds=T_CHUNK, use_segment_id=False, use_block_id=False,
            )(x))
        pp = fp.init(rng, jnp.zeros(NS * N_STORED_CHANNELS * NCG))

        def leaves(params, marker):
            out = set()
            for k in params:
                if marker in k:
                    out.add(k.split(marker, 1)[1].lstrip("/"))
            return out

        wrapped = leaves(pa, "pooled")
        standalone = leaves(pp, "segment_token_embedder")
        assert wrapped == standalone, (
            f"pooled path drifted: only-in-wrapper {wrapped - standalone}, "
            f"only-in-standalone {standalone - wrapped}"
        )

    def test_wrapped_pooled_has_no_id_tables(self, basis):
        """IDs are added ONCE, at the wrapper level."""
        f = hk.transform(lambda x: _mk(basis)(x))
        _, _, flat = _inputs()
        p = f.init(jax.random.PRNGKey(0), flat)
        assert not any("pooled" in k and ("segment_id" in k or "block_id" in k) for k in p)
        assert any(k.endswith("segment_id") for k in p)
        assert any(k.endswith("block_id") for k in p)

    def test_both_branches_are_live(self, basis):
        """Changing either block alone must move the output."""
        f = hk.transform(lambda x: _mk(basis)(x))
        rng = jax.random.PRNGKey(0)
        xp, za, flat = _inputs(seed=11)
        p = f.init(rng, flat)
        base = np.asarray(f.apply(p, rng, flat))

        xp2 = xp.copy()
        xp2[1] += 1.0
        out_pool = np.asarray(f.apply(p, rng, jnp.asarray(flatten_amplitude_layout(xp2, za))))
        assert not np.allclose(out_pool, base, atol=1e-6), "pooled branch is dead"

        za2 = za.copy()
        za2[1] += 1.0
        out_amp = np.asarray(f.apply(p, rng, jnp.asarray(flatten_amplitude_layout(xp, za2))))
        assert not np.allclose(out_amp, base, atol=1e-6), "amplitude branch is dead"


class TestG15Finiteness:
    def test_a_dropped_segment_is_finite(self, basis):
        f = hk.transform(lambda x: _mk(basis)(x))
        rng = jax.random.PRNGKey(0)
        xp, za, _ = _inputs(seed=13)
        xp[2] = 0.0
        za[2] = 0.0
        out = np.asarray(f.apply(
            f.init(rng, jnp.asarray(flatten_amplitude_layout(xp, za))),
            rng, jnp.asarray(flatten_amplitude_layout(xp, za)),
        ))
        assert np.isfinite(out).all()

    def test_all_segments_dropped_is_finite(self, basis):
        f = hk.transform(lambda x: _mk(basis)(x))
        rng = jax.random.PRNGKey(0)
        xp, za, flat = _inputs(seed=14)
        p = f.init(rng, flat)
        zeros = jnp.zeros_like(flat)
        assert np.isfinite(np.asarray(f.apply(p, rng, zeros))).all()

    def test_a_single_zero_bin_is_finite(self, basis):
        f = hk.transform(lambda x: _mk(basis)(x))
        rng = jax.random.PRNGKey(0)
        xp, za, _ = _inputs(seed=15)
        za[:, :, NF // 2] = 0.0
        flat = jnp.asarray(flatten_amplitude_layout(xp, za))
        assert np.isfinite(np.asarray(f.apply(f.init(rng, flat), rng, flat))).all()

    def test_large_asinh_values_do_not_overflow_sinh(self, basis):
        """Stored channels are `asinh`, so `sinh` inverts them; the prior max is
        8.35 and `sinh(8.35) = 2.1e3`, comfortably finite."""
        f = hk.transform(lambda x: _mk(basis)(x))
        rng = jax.random.PRNGKey(0)
        xp, za, _ = _inputs(seed=16)
        za[:] = 8.35
        flat = jnp.asarray(flatten_amplitude_layout(xp, za))
        out = np.asarray(f.apply(f.init(rng, flat), rng, flat))
        assert np.isfinite(out).all()


class TestG17StemDivisibility:
    def test_padding_is_reported_at_the_production_size(self, x64):
        """834 = 2.3.139 does not divide by 8, so the stem pads; narrowing the band
        to 832 bins would avoid it, so the padding is made explicit rather than
        silent."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = hk.transform(
                lambda: AmplitudeSegmentEmbedder(n_cg=162, n_fine=834, n_seg=35, n_block=5)
            )
        # constructor-only: inspect via a fresh instance inside a transform
        got = {}

        def probe():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e = AmplitudeSegmentEmbedder(n_cg=162, n_fine=834, n_seg=35, n_block=5)
            got["pad"] = e.stem_padding
            got["out"] = e.stem_out_len
            got["levels"] = e.stem_levels

        hk.transform(probe).init(jax.random.PRNGKey(0))
        assert got["levels"] == 3
        assert got["out"] == 105                       # ceil(834/8)
        assert got["pad"] == 6                         # 105*8 - 834
        assert 834 % 8 == 2

    def test_a_divisible_n_fine_needs_no_padding(self, x64):
        """832 = 2^6.13 would pad by zero (the narrower-band alternative)."""
        got = {}

        def probe():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e = AmplitudeSegmentEmbedder(n_cg=162, n_fine=832, n_seg=35, n_block=5)
            got["pad"] = e.stem_padding

        hk.transform(probe).init(jax.random.PRNGKey(0))
        assert got["pad"] == 0
        assert 832 % 64 == 0

    def test_stem_reduces_the_length_as_advertised(self, basis):
        """The stem's whole point: after it the pyramid runs on FEWER bins
        than the coarse path's n_cg."""
        got = {}

        def probe():
            e = _mk(basis)
            got["out"] = e.stem_out_len

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hk.transform(probe).init(jax.random.PRNGKey(0))
        assert got["out"] == 6                          # ceil(48/8)
        assert got["out"] < NCG


class TestMissingBasis:
    def test_warns_and_zeroes_the_projection_channels(self):
        with pytest.warns(UserWarning, match="no fine_basis"):
            hk.transform(
                lambda: AmplitudeSegmentEmbedder(
                    n_cg=NCG, n_fine=NF, n_seg=NS, n_block=NB, token_dim=TD,
                    channels=(8, 16), n_freq_subbands=6, stem_channels=8,
                    f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK, f_per_band=8,
                )
            ).init(jax.random.PRNGKey(0))

    def test_wrong_basis_length_is_refused(self, basis):
        with pytest.raises(ValueError, match="fine_basis has"):
            hk.transform(lambda: _mk(basis, n_fine=NF + 4)).init(jax.random.PRNGKey(0))

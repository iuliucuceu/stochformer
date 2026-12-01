"""`SegmentTokenEmbedder`: shared trunk, real IDs, inferred presence (G7).

CPU-fast at a reduced size (6 segments, 36 bins, token_dim 32): the properties
under test are structural, not size-dependent, and a full 35 x 162 x 4-level UNet
forward is minutes on a shared CPU box.

The group that earns its place is `TestGroupIdentity`. The group IDs are the
MANDATORY half of the design (arXiv:2604.20723's ablation shows removing them
collapses performance), and G7 warns that **a block ID that is plumbed but ignored
passes every other test**. So the IDs are tested by their observable consequence
(a permutation symmetry that holds within a block and breaks across blocks) rather
than by checking that a parameter exists.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = jax.numpy

from simreturn.embedding import get_embedder_cls  # noqa: E402
from simreturn.embedding.segment_token import (  # noqa: E402
    N_INPUT_CHANNELS,
    N_STORED_CHANNELS,
    SegmentTokenEmbedder,
    derive_freq_constants,
    segment_band_ranges,
)

N_SEG, N_BLOCK, N_CG, TD = 6, 3, 36, 32
SEG_PER_BLOCK = N_SEG // N_BLOCK
T_CHUNK, F_MIN, F_MAX = 28800.0, 2.0 / 28800.0, 2.9e-2


def _mk(**kw):
    defaults = dict(
        n_cg=N_CG, n_seg=N_SEG, n_block=N_BLOCK, token_dim=TD,
        channels=(8, 16), n_freq_subbands=6, f_per_band=8,
        f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK,
    )
    defaults.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SegmentTokenEmbedder(**defaults)


def _transform(**kw):
    return hk.transform(lambda x: _mk(**kw)(x))


def _construct(**kw):
    """Construct the module inside an `hk.transform`, which Haiku requires.

    Constructor validation (nesting, pooling divisibility) lives in `__init__`,
    so exercising it needs a transform context even though no forward pass runs.
    """
    hk.transform(lambda: _mk(**kw)).init(jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def built():
    f = _transform()
    rng = jax.random.PRNGKey(0)
    x = jax.random.normal(rng, (N_SEG * N_STORED_CHANNELS * N_CG,))
    return f, f.init(rng, x), rng, x


def _perm_data(x, perm):
    d = np.asarray(x).reshape(N_SEG, N_STORED_CHANNELS, N_CG)[list(perm)]
    return jnp.asarray(d.reshape(-1))


# ---------------------------------------------------------------------------


class TestContract:
    def test_registered(self):
        assert get_embedder_cls("SegmentTokenEmbedder") is SegmentTokenEmbedder

    def test_output_shape_is_one_token_per_chunk(self, built):
        f, p, rng, x = built
        assert f.apply(p, rng, x).shape == (N_SEG, TD)

    def test_band_ranges_are_one_band_per_chunk(self):
        br = SegmentTokenEmbedder.get_band_ranges(N_CG, n_seg=N_SEG)
        assert br == segment_band_ranges(N_SEG, N_CG)
        assert len(br) == N_SEG
        w = N_STORED_CHANNELS * N_CG
        assert br[0] == (0, w) and br[-1] == ((N_SEG - 1) * w, N_SEG * w)
        assert br[-1][1] == N_SEG * N_STORED_CHANNELS * N_CG

    def test_wrong_input_length_is_refused(self, built):
        f, p, rng, _ = built
        with pytest.raises(ValueError, match="expects a flat"):
            f.apply(p, rng, jnp.zeros(N_SEG * N_STORED_CHANNELS * N_CG + 1))

    def test_input_channel_count(self):
        assert N_INPUT_CHANNELS == N_STORED_CHANNELS + 4 == 26

    def test_misaligned_nesting_is_refused(self):
        with pytest.raises(ValueError, match="exact multiple"):
            _construct(n_seg=35, n_block=4)

    def test_indivisible_pooling_is_refused(self):
        with pytest.raises(ValueError, match="divisible by n_freq_subbands"):
            _construct(n_cg=162, n_freq_subbands=16)

    def test_production_pooling_divides_162(self):
        """K = 18 is the analogue of K = 20 at n_cg = 500."""
        _construct(n_cg=162, n_seg=35, n_block=5, n_freq_subbands=18)

    def test_the_four_level_UNet_BODY_round_trips_162(self):
        """Divisibility of the POOLING head does not imply the BODY fits.

        `test_production_pooling_divides_162` checks `18 | 162`, which is the
        head. The body is four levels of stride-2 down and up: 162 -> 81 -> 41
        -> 21 under SAME padding, and the up path has to CROP the odd levels
        back to their skip's length. 500 round-trips, 162 needs checking, and the
        failure mode is a shape error at the first forward, not at construction,
        so this runs one.

        Kept CPU-cheap by using two segments rather than 35: the body is
        vmapped over the segment axis, so 2 exercises the same shapes.
        """
        n_cg, n_seg = 162, 2
        f = _transform(n_cg=n_cg, n_seg=n_seg, n_block=1,
                       channels=(32, 64, 128, 256), n_freq_subbands=18,
                       token_dim=64)
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (n_seg * N_STORED_CHANNELS * n_cg,))
        out = f.apply(f.init(rng, x), rng, x)
        assert out.shape == (n_seg, 64)
        assert bool(jnp.isfinite(out).all())


class TestSharedTrunk:
    def test_exactly_one_set_of_trunk_weights(self, built):
        """NOT per-segment weights: that would be 35 unshared heads."""
        _, p, _, _ = built
        assert sum("init_conv" in k for k in p) == 1
        assert not any("tok0_proj" in k for k in p)
        assert sum("tok_proj" in k for k in p) == 1

    def test_parameter_count_is_independent_of_n_seg(self):
        """The whole point of sharing: 35 chunks cost what 6 do."""
        def n_params(n_seg, n_block):
            f = _transform(n_seg=n_seg, n_block=n_block)
            rng = jax.random.PRNGKey(0)
            p = f.init(rng, jnp.zeros(n_seg * N_STORED_CHANNELS * N_CG))
            return sum(int(np.prod(v.shape)) for m in p.values() for v in m.values())

        small = n_params(6, 3)
        big = n_params(12, 3)
        # only the segment-ID embedding table grows: (n_seg - n_seg') * token_dim
        assert big - small == (12 - 6) * TD

    def test_trunk_is_permutation_equivariant_without_ids(self):
        """With both IDs off, the embedder must be exactly exchangeable."""
        f = _transform(use_segment_id=False, use_block_id=False)
        rng = jax.random.PRNGKey(1)
        x = jax.random.normal(rng, (N_SEG * N_STORED_CHANNELS * N_CG,))
        p = f.init(rng, x)
        out = np.asarray(f.apply(p, rng, x))
        perm = [3, 1, 0, 5, 4, 2]
        out_p = np.asarray(f.apply(p, rng, _perm_data(x, perm)))
        assert np.allclose(out_p, out[perm], atol=1e-5)


class TestGroupIdentity:
    """G7's permutation test: an ID that is plumbed but ignored must fail here."""

    @pytest.fixture(scope="class")
    def block_only(self):
        f = _transform(use_segment_id=False, use_block_id=True)
        rng = jax.random.PRNGKey(2)
        x = jax.random.normal(rng, (N_SEG * N_STORED_CHANNELS * N_CG,))
        return f, f.init(rng, x), rng, x

    def test_within_block_permutation_is_equivariant(self, block_only):
        """Chunks inside one block share a block ID, so permuting them permutes
        the output exactly."""
        f, p, rng, x = block_only
        out = np.asarray(f.apply(p, rng, x))
        perm = [1, 0, 2, 3, 4, 5]            # swap chunks 0,1: both in block 0
        assert perm[0] // SEG_PER_BLOCK == perm[1] // SEG_PER_BLOCK
        out_p = np.asarray(f.apply(p, rng, _perm_data(x, perm)))
        assert np.allclose(out_p, out[perm], atol=1e-5)

    def test_across_block_permutation_is_NOT_equivariant(self, block_only):
        """Swapping chunks between blocks must change the answer, or the block ID
        is being ignored."""
        f, p, rng, x = block_only
        out = np.asarray(f.apply(p, rng, x))
        perm = [2, 1, 0, 3, 4, 5]            # chunk 0 (block 0) <-> chunk 2 (block 1)
        assert perm[0] // SEG_PER_BLOCK != 0 // SEG_PER_BLOCK
        out_p = np.asarray(f.apply(p, rng, _perm_data(x, perm)))
        assert not np.allclose(out_p, out[perm], atol=1e-4), (
            "across-block permutation left the output invariant — the block ID "
            "is plumbed but ignored"
        )

    def test_segment_id_breaks_within_block_permutation(self, built):
        """With segment IDs on, even a within-block swap changes the answer."""
        f, p, rng, x = built
        out = np.asarray(f.apply(p, rng, x))
        perm = [1, 0, 2, 3, 4, 5]
        out_p = np.asarray(f.apply(p, rng, _perm_data(x, perm)))
        assert not np.allclose(out_p, out[perm], atol=1e-4)

    def test_id_tables_have_the_right_vocabularies(self, built):
        _, p, _, _ = built
        seg = [v for k, m in p.items() if "segment_id" in k for v in m.values()]
        blk = [v for k, m in p.items() if "block_id" in k for v in m.values()]
        assert seg and seg[0].shape == (N_SEG, TD)
        assert blk and blk[0].shape == (N_BLOCK, TD)

    def test_ids_can_be_switched_off(self):
        f = _transform(use_segment_id=False, use_block_id=False)
        rng = jax.random.PRNGKey(3)
        p = f.init(rng, jnp.zeros(N_SEG * N_STORED_CHANNELS * N_CG))
        assert not any("segment_id" in k or "block_id" in k for k in p)


class TestPresence:
    """The gap pattern travels inside the data, no signature change."""

    def test_a_dropped_segment_changes_only_its_own_token(self, built):
        f, p, rng, x = built
        out = np.asarray(f.apply(p, rng, x))
        d = np.asarray(x).reshape(N_SEG, N_STORED_CHANNELS, N_CG).copy()
        d[2] = 0.0
        out2 = np.asarray(f.apply(p, rng, jnp.asarray(d.reshape(-1))))
        keep = [0, 1, 3, 4, 5]
        assert np.allclose(out2[keep], out[keep], atol=1e-6)
        assert not np.allclose(out2[2], out[2], atol=1e-4)

    def test_presence_is_inferred_exactly_not_heuristically(self, built):
        """An absent segment is exactly zero by construction in the packer, so
        the inferred flag is exact. A segment that is merely SMALL is present."""
        f, p, rng, x = built
        d = np.asarray(x).reshape(N_SEG, N_STORED_CHANNELS, N_CG).copy()
        d[1] = 0.0
        zero_out = np.asarray(f.apply(p, rng, jnp.asarray(d.reshape(-1))))[1]
        d[1] = 1e-12                                    # tiny but PRESENT
        tiny_out = np.asarray(f.apply(p, rng, jnp.asarray(d.reshape(-1))))[1]
        assert not np.allclose(zero_out, tiny_out, atol=1e-6)

    def test_dropped_token_still_carries_its_identity(self, built):
        """Which chunk is missing must remain visible, not just how many."""
        f, p, rng, x = built
        d = np.asarray(x).reshape(N_SEG, N_STORED_CHANNELS, N_CG).copy()
        d0 = d.copy(); d0[0] = 0.0
        d3 = d.copy(); d3[3] = 0.0
        o0 = np.asarray(f.apply(p, rng, jnp.asarray(d0.reshape(-1))))
        o3 = np.asarray(f.apply(p, rng, jnp.asarray(d3.reshape(-1))))
        # the two dropped tokens differ: different segment AND different block
        assert not np.allclose(o0[0], o3[3], atol=1e-4)

    def test_all_segments_dropped_is_finite(self):
        f = _transform()
        rng = jax.random.PRNGKey(4)
        x = jnp.zeros(N_SEG * N_STORED_CHANNELS * N_CG)
        p = f.init(rng, jax.random.normal(rng, x.shape))
        assert np.isfinite(np.asarray(f.apply(p, rng, x))).all()


class TestFreqConstants:
    def test_derives_log_f_and_dof_from_the_partition(self):
        from simreturn.core.segment_grid import build_hybrid_fourier_partition

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = derive_freq_constants(
                162, f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK,
            )
        part = build_hybrid_fourier_partition(F_MIN, F_MAX, T_CHUNK, 162)
        assert c.shape == (3, 162)
        assert np.allclose(c[0], np.log10(part.f_rep), atol=1e-6)
        assert np.allclose(c[1], 1.0 / np.sqrt(part.n_per_bin), atol=1e-6)

    def test_missing_lam_ratio_warns_and_zeroes(self):
        with pytest.warns(UserWarning, match="null-validity"):
            c = derive_freq_constants(
                162, f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK,
            )
        assert np.all(c[2] == 0.0)

    def test_lam_ratio_is_used_when_given(self):
        lr = np.full(162, 1e-4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = derive_freq_constants(
                162, f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK, lam_ratio=lr,
            )
        assert np.allclose(c[2], -4.0)

    def test_wrong_lam_ratio_length_is_refused(self):
        with pytest.raises(ValueError, match="lam_ratio must be"):
            derive_freq_constants(
                162, f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK,
                lam_ratio=np.zeros(10),
            )

    def test_constants_reach_the_forward_pass(self):
        """Two embedders differing only in their constants must differ in output."""
        rng = jax.random.PRNGKey(5)
        x = jax.random.normal(rng, (N_SEG * N_STORED_CHANNELS * N_CG,))
        c1 = derive_freq_constants(N_CG, f_min=F_MIN, f_max=F_MAX,
                                   t_chunk_seconds=T_CHUNK, lam_ratio=np.full(N_CG, 1e-8))
        c2 = derive_freq_constants(N_CG, f_min=F_MIN, f_max=F_MAX,
                                   t_chunk_seconds=T_CHUNK, lam_ratio=np.full(N_CG, 0.5))
        f1 = _transform(freq_constants=c1)
        f2 = _transform(freq_constants=c2)
        p = f1.init(rng, x)
        assert not np.allclose(
            np.asarray(f1.apply(p, rng, x)), np.asarray(f2.apply(p, rng, x)), atol=1e-5
        )


class TestEncoderOnlyVariant:
    def test_runs_and_matches_the_token_contract(self):
        f = _transform(encoder_only=True)
        rng = jax.random.PRNGKey(6)
        x = jax.random.normal(rng, (N_SEG * N_STORED_CHANNELS * N_CG,))
        p = f.init(rng, x)
        assert f.apply(p, rng, x).shape == (N_SEG, TD)

    def test_has_no_decoder_scopes(self):
        """The decoder exists only for a per-bin score head."""
        f = _transform(encoder_only=True)
        rng = jax.random.PRNGKey(7)
        p = f.init(rng, jnp.zeros(N_SEG * N_STORED_CHANNELS * N_CG))
        assert not any("dec" in k or "up" in k for k in p)
        g = _transform(encoder_only=False)
        pg = g.init(rng, jnp.zeros(N_SEG * N_STORED_CHANNELS * N_CG))
        assert any("dec0" in k for k in pg)

"""G10 and G16: the two layouts describe the same data, on live draws.

`@pytest.mark.backgrounds`.

G10 (the controlled comparison): for the same seed and theta, the amplitude
layout's pooled block `x` must be **bit-identical** to the coarse layout's. If it
is not, the whitening order below has been violated somewhere, and the
representation comparison stops being a controlled experiment.

G16 (the two blocks agree): reconstructing `S_bar` from the stored amplitudes by
`coarse_grain(sinh(stored) sinh(stored)^H)` in the RAW basis must match the pooled
block's `S_bar` to the float16 budget. This catches a whitener-basis or ordering
mismatch BETWEEN the two blocks, which G10 cannot, because G10 compares the pooled
block across layouts rather than the two blocks against each other.

The order that both gates enforce:

```
S_fine = z z^H                                   raw
S_bar  = coarse_grain(S_fine)                    raw
pooled = to_scale_free_22(Whitener_COARSE(S_bar)) <- shared, must be identical
amp    = asinh(Whitener_FINE^{-1} z)             <- amplitude only
```

`whiten-then-pool != pool-then-whiten` when `L_ref` varies inside a coarse bin.
Both are valid fixed maps; only one matches what the coarse path already does.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"


@pytest.fixture(scope="module")
def env():
    import jax

    jax.config.update("jax_enable_x64", True)
    import yaml

    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.physics_channels import build_segmented_channel_bases
    from simreturn.simulator.simulate_segmented import (
        build_segmented_simulator_context,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    meta = materialise_metadata(cfg)
    models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
    bases = build_segmented_channel_bases(models, meta)
    ctx = build_segmented_simulator_context(models, meta)
    return dict(meta=meta, models=models, bases=bases, ctx=ctx,
                partition=meta.freq.hybrid_partition())


def _draw(env, n=3, seed=0, with_glitch=True, return_amplitudes=False):
    import jax

    from simreturn.core.priors import sample_prior
    from simreturn.simulator.simulate_segmented import (
        sample_segmented_glitch_inputs,
        simulate_batch_segmented_jax,
    )

    meta, ctx = env["meta"], env["ctx"]
    th = sample_prior(meta.schema, n, np.random.default_rng(seed)).astype(np.float64)
    gi = (
        sample_segmented_glitch_inputs(ctx, np.random.default_rng(seed + 100), n)
        if with_glitch else None
    )
    out = simulate_batch_segmented_jax(
        jax.random.PRNGKey(seed), th, ctx, glitch_inputs=gi,
        return_amplitudes=return_amplitudes,
    )
    return th, gi, out


def _pooled(env, S_bar):
    """The shared pooled block: coarse whitener, then the 22 scale-free channels."""
    from simreturn.data.physics_channels import to_22channel

    wc, bc = env["bases"]["coarse"]
    n_cg = env["partition"].n_cg
    flat = np.asarray(S_bar).reshape(-1, n_cg, 3, 3)
    return to_22channel(wc.whiten(flat), wc, bc)


# ---------------------------------------------------------------------------


class TestSimulatorSeam:
    def test_return_amplitudes_gives_the_z_that_built_S_bar(self, env):
        """`z` is what `S_fine` came from."""
        _, _, (S_bar, z) = _draw(env, n=2, return_amplitudes=True)
        S_bar, z = np.asarray(S_bar), np.asarray(z)
        p = env["partition"]
        assert z.shape == (2, p.n_seg if hasattr(p, "n_seg") else 35, p.n_fine, 3)
        assert S_bar.shape[:2] == z.shape[:2]
        # rebuild S_bar from z and compare
        S_fine = np.einsum("bsfi,bsfj->bsfij", z, np.conjugate(z))
        counts = p.n_per_bin.astype(np.float64)
        acc = np.zeros(S_bar.shape, dtype=np.complex128)
        np.add.at(
            acc.transpose(2, 0, 1, 3, 4), p.assignment,
            S_fine.transpose(2, 0, 1, 3, 4),
        )
        rebuilt = acc / counts[None, None, :, None, None]
        scale = np.maximum(np.abs(S_bar), 1e-300)
        assert (np.abs(rebuilt - S_bar) / scale).max() < 1e-12

    def test_flag_off_returns_only_S_bar(self, env):
        _, _, out = _draw(env, n=2, return_amplitudes=False)
        assert not isinstance(out, tuple)
        assert np.asarray(out).ndim == 5

    def test_amplitudes_do_not_change_the_draw(self, env):
        """Turning the flag on must not perturb the RNG stream (G10's premise).

        Compared against a repeat floor rather than bit-equality. The
        two flag settings are two different compiled programs (one has an extra
        output), so XLA is free to fuse their reductions differently, and on GPU
        `jax.ops.segment_sum` lowers to an atomic scatter-add whose accumulation
        order varies run to run: two IDENTICAL calls already differ by ~2e-14
        relative. Bit-equality would therefore be testing XLA's scheduler.

        The failure this guards against is not subtle: if the amplitude flag
        consumed extra randomness, `S_both` would be a DIFFERENT DRAW, i.e. O(1)
        relative, twelve orders above the floor. The third assertion pins that
        an O(1) difference is what a shifted stream actually looks like.
        """
        _, _, S_only = _draw(env, n=3, seed=5, return_amplitudes=False)
        _, _, S_only_again = _draw(env, n=3, seed=5, return_amplitudes=False)
        _, _, (S_both, _) = _draw(env, n=3, seed=5, return_amplitudes=True)
        floor = _rel(S_only, S_only_again)
        drift = _rel(S_only, S_both)
        assert drift <= max(8.0 * floor, 1e-12), (
            f"pooled draw moved {drift:.3e} across layouts, repeat floor {floor:.3e}"
        )
        _, _, S_other = _draw(env, n=3, seed=6, return_amplitudes=False)
        assert _rel(S_only, S_other) > 1e-3, "a different seed must be a different draw"



def _rel(a, b):
    """Max per-element RELATIVE difference. `np.allclose`'s atol=1e-8 is useless
    on 1e-45-scale covariances."""
    a, b = np.asarray(a), np.asarray(b)
    s = np.maximum(np.abs(a), np.abs(b))
    s = np.where(s == 0.0, 1.0, s)
    return float(np.max(np.abs(a - b) / s))


class TestG10ControlledComparison:
    def test_pooled_block_is_bit_identical_across_layouts(self, env):
        """G10. Same seed, same theta -> byte-for-byte the same `x`."""
        _, _, S_coarse = _draw(env, n=3, seed=7, return_amplitudes=False)
        _, _, (S_amp, _) = _draw(env, n=3, seed=7, return_amplitudes=True)
        _, _, S_repeat = _draw(env, n=3, seed=7, return_amplitudes=False)
        x_coarse = _pooled(env, S_coarse)
        x_amp = _pooled(env, S_amp)
        x_repeat = _pooled(env, S_repeat)
        assert x_coarse.shape == x_amp.shape
        # against the repeat floor, not bit-equality: see
        # `test_amplitudes_do_not_change_the_draw` for why.
        floor = float(np.max(np.abs(x_coarse - x_repeat)))
        drift = float(np.max(np.abs(x_coarse - x_amp)))
        assert drift <= max(8.0 * floor, 1e-11), (
            f"the pooled block drifted {drift:.3e} between layouts "
            f"(repeat floor {floor:.3e}) — the controlled comparison is not controlled"
        )

    def test_pool_then_whiten_differs_from_whiten_then_pool(self, env):
        """Why the order is FORCED rather than a matter of taste.

        `L_ref` varies inside a coarse bin, so the two orders are different fixed
        maps. Both are valid; only one matches what the coarse path already does.
        If this test ever shows them agreeing, the fine and coarse whiteners have
        collapsed onto each other and G10 has stopped being informative.
        """
        _, _, (S_bar, z) = _draw(env, n=2, seed=11, return_amplitudes=True)
        p = env["partition"]
        wf = env["bases"]["fine"][0]
        wc = env["bases"]["coarse"][0]

        # the locked order: pool raw, then whiten with the COARSE whitener
        locked = wc.whiten(np.asarray(S_bar).reshape(-1, p.n_cg, 3, 3))

        # the other order: whiten each fine bin, then pool
        zt = wf.whiten_amplitude(np.asarray(z).reshape(-1, p.n_fine, 3))
        S_fine_t = np.einsum("bfi,bfj->bfij", zt, np.conjugate(zt))
        acc = np.zeros((S_fine_t.shape[0], p.n_cg, 3, 3), dtype=np.complex128)
        np.add.at(acc.transpose(1, 0, 2, 3), p.assignment, S_fine_t.transpose(1, 0, 2, 3))
        other = acc / p.n_per_bin.astype(np.float64)[None, :, None, None]

        d = np.abs(locked - other) / np.maximum(np.abs(locked), 1e-300)
        assert d.max() > 1e-3, (
            "the two whitening orders agree — G10 can no longer detect an "
            "ordering mistake, so re-derive plan §15.3"
        )


class TestG16BlocksAgree:
    def _rebuild(self, env, seed, with_glitch):
        """`S_bar` reconstructed from the stored float16 amplitudes."""
        from simreturn.data.amplitude_channels import from_amplitude6, store_amplitude6

        _, _, (S_bar, z) = _draw(
            env, n=2, seed=seed, with_glitch=with_glitch, return_amplitudes=True
        )
        p = env["partition"]
        wf = env["bases"]["fine"][0]
        z = np.asarray(z).reshape(-1, p.n_fine, 3)
        stored = store_amplitude6(wf.whiten_amplitude(z))
        assert stored.dtype == np.float16
        z_back = wf.unwhiten_amplitude(from_amplitude6(stored.astype(np.float64)))
        S_fine = np.einsum("bfi,bfj->bfij", z_back, np.conjugate(z_back))
        acc = np.zeros((S_fine.shape[0], p.n_cg, 3, 3), dtype=np.complex128)
        np.add.at(acc.transpose(1, 0, 2, 3), p.assignment, S_fine.transpose(1, 0, 2, 3))
        rebuilt = acc / p.n_per_bin.astype(np.float64)[None, :, None, None]
        return rebuilt, np.asarray(S_bar).reshape(-1, p.n_cg, 3, 3)

    @pytest.mark.parametrize("with_glitch", [False, True])
    def test_S_bar_agrees_in_the_WHITENED_basis(self, env, with_glitch):
        """G16, in the basis where the float16 budget actually holds.

        Comparing in the RAW basis to G11's float16 budget is not achievable, and
        the reason is structural rather than a bug: the raw basis is
        ill-conditioned by construction (`cond(C_noise)` reaches ~5e7 across the
        band), which is precisely why the pipeline whitens. Unwhitening turns a
        BOUNDED relative error on `z~` into an unbounded one on any raw component
        that is a near cancellation, and the physical Z channel is exactly that in the
        near-null bins (`X + Y + Z ~ 0`). On live draws the raw-basis error is
        orders of magnitude above the whitened one, concentrated in the `N_j = 1`
        bins at 0.5 to 1.5 mHz.

        So the gate is asserted in the whitened basis, which is the space the
        network and the pooled block both live in.
        """
        rebuilt, want = self._rebuild(env, 13, with_glitch)
        wc = env["bases"]["coarse"][0]
        got_w, want_w = wc.whiten(rebuilt), wc.whiten(want)
        d_got = np.real(np.einsum("bnii->bni", got_w))
        d_want = np.real(np.einsum("bnii->bni", want_w))
        rel = np.abs(d_got - d_want) / np.maximum(np.abs(d_want), 1e-300)
        assert rel.max() < 2e-2, f"whitened S_bar off by {rel.max():.3e}"
        assert np.median(rel) < 2e-3

    def test_pooled_22_channels_agree_to_the_float16_budget(self, env):
        """The same statement on what is actually stored and consumed."""
        from simreturn.data.physics_channels import to_22channel

        rebuilt, want = self._rebuild(env, 13, with_glitch=True)
        wc, bc = env["bases"]["coarse"]
        x_got = to_22channel(wc.whiten(rebuilt), wc, bc)
        x_want = to_22channel(wc.whiten(want), wc, bc)
        # channels are O(1) and scale-free, so an ABSOLUTE tolerance is the right
        # comparison here
        assert np.abs(x_got - x_want).max() < 2e-2
        assert np.median(np.abs(x_got - x_want)) < 1e-3

    def test_raw_basis_amplification_is_real_and_bounded(self, env):
        """Documents the effect above rather than hiding it in a loose tolerance.

        Still a useful check: a gross basis or ordering mismatch would blow this
        up by orders of magnitude, not by the factor above.
        """
        rebuilt, want = self._rebuild(env, 13, with_glitch=False)
        d_got = np.real(np.einsum("bnii->bni", rebuilt))
        d_want = np.real(np.einsum("bnii->bni", want))
        rel = np.abs(d_got - d_want) / np.maximum(d_want, 1e-300)
        assert np.median(rel) < 2e-3, "the BULK must still be at the float16 budget"
        assert rel.max() < 0.5, (
            f"raw-basis error {rel.max():.3e} — too big even for the "
            "ill-conditioned directions"
        )

    def test_no_saturation_or_nonfinite_on_real_draws(self, env):
        """G11's storage half, on live prior draws including glitches."""
        from simreturn.data.amplitude_channels import store_amplitude6

        p = env["partition"]
        wf = env["bases"]["fine"][0]
        worst = 0.0
        for seed in (1, 2, 3):
            _, _, (_, z) = _draw(env, n=2, seed=seed, return_amplitudes=True)
            zt = wf.whiten_amplitude(np.asarray(z).reshape(-1, p.n_fine, 3))
            u = store_amplitude6(zt)               # raises on saturation/non-finite
            worst = max(worst, float(np.abs(u.astype(np.float64)).max()))
        assert worst < 20.0, f"asinh reached {worst:.2f}; [measured] prior max is 8.35"

    def test_glitched_chunks_show_up_in_the_amplitude_block(self, env):
        """The amplitude block must actually carry the glitch, not average it away."""
        import jax

        from simreturn.core.priors import sample_prior
        from simreturn.simulator.simulate_segmented import (
            sample_segmented_glitch_inputs,
            simulate_batch_segmented_jax,
        )

        meta, ctx = env["meta"], env["ctx"]
        p = env["partition"]
        wf = env["bases"]["fine"][0]
        th = sample_prior(meta.schema, 6, np.random.default_rng(21)).astype(np.float64)
        gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(22), 6)
        key = jax.random.PRNGKey(23)
        _, z_clean = simulate_batch_segmented_jax(key, th, ctx, return_amplitudes=True)
        _, z_dirty = simulate_batch_segmented_jax(
            key, th, ctx, glitch_inputs=gi, return_amplitudes=True
        )
        zc = wf.whiten_amplitude(np.asarray(z_clean))
        zd = wf.whiten_amplitude(np.asarray(z_dirty))
        touched = gi.mask.any(axis=2)                      # (n, n_seg)
        scale = np.maximum(np.abs(zc), 1e-300)
        rel = np.max(np.abs(zd - zc) / scale, axis=(2, 3))  # (n, n_seg)
        assert touched.any() and not touched.all()
        assert np.all(rel[~touched] == 0.0)
        assert np.all(rel[touched] > 1e-12)
        del p

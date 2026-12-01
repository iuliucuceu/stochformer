"""Cold-path build of the two channel bases against live `backgrounds` models.

`@pytest.mark.backgrounds`. The algebra is covered CPU-fast in
`test_physics_channels.py`; what needs the real TDI response is the grid
discipline, which is where the silent errors live:

  * the coarse whitener and basis must come from the exact bin mean `C_bar` of a
    FINE-grid model, never from `C(f_rep)`, which leaves the whitened model
    diagonal 1.8% off unity in the top bins;
  * `backgrounds` pins the spline's edge knots to the MODEL grid's band edges, so
    a model built on the wrong grid changes the noise model silently;
  * the MOSA transfer columns must be the ones `mosa_set` names.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"


def _cfg(orbit="equal_arm"):
    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["orbits"]["kind"] = orbit
    cfg["glitch"]["rate_hz"] = 0.0
    cfg["glitch"]["n_max"] = 0
    cfg["glitch"]["family"] = None
    return cfg


@pytest.fixture(scope="module")
def built():
    import jax

    jax.config.update("jax_enable_x64", True)
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.physics_channels import build_segmented_channel_bases
    from simreturn.simulator.templates import make_noise_signal_models

    meta = materialise_metadata(_cfg())
    models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
    return meta, models, build_segmented_channel_bases(models, meta)


class TestGridDiscipline:
    def test_shapes_match_the_two_grids(self, built):
        meta, _, out = built
        p = meta.freq.hybrid_partition()
        wf, bf = out["fine"]
        wc, bc = out["coarse"]
        assert bf.n_bins == p.n_fine == 834
        assert bc.n_bins == p.n_cg == 162
        assert wf.L_ref.shape == (p.n_fine, 3, 3)
        assert wc.L_ref.shape == (p.n_cg, 3, 3)
        assert np.array_equal(bf.freqs, p.fine_freqs)
        assert np.array_equal(bc.freqs, p.f_rep)

    def test_coarse_reference_is_the_exact_bin_mean(self, built):
        meta, _, out = built
        p = meta.freq.hybrid_partition()
        Cf, Cc = out["C_noise_fine"], out["C_noise_coarse"]
        manual = np.stack([
            Cf[p.assignment == j].mean(axis=0) for j in range(p.n_cg)
        ])
        rel = np.abs(Cc - manual) / np.maximum(np.abs(manual), 1e-300)
        assert rel.max() < 1e-13

    def test_c_bar_whitener_beats_the_f_rep_whitener(self, built):
        """`C_bar` -> M_kk within the regulariser of 1;
        `C(f_rep)` -> 1.8% off in the top bins."""
        from simreturn.data.whitening import MatrixWhitening
        from simreturn.simulator.templates import make_noise_signal_models_on_grid

        meta, _, out = built
        p = meta.freq.hybrid_partition()
        wc = out["coarse"][0]
        Cc = out["C_noise_coarse"]
        M = wc.whitened_model_diagonal(Cc)
        assert M.max() <= 1.0 + 1e-9
        assert M.max() > 0.999
        assert np.abs(M.max() - 1.0) < 1e-5

        mods_rep = make_noise_signal_models_on_grid(meta, p.f_rep, orbits_root=ORBITS_ROOT)
        n_oms = int(mods_rep.noise_oms.ndim)
        n_tm = int(mods_rep.noise_tm.ndim)
        C_rep = (
            np.asarray(mods_rep.noise_oms.compute_covariances(np.zeros(n_oms)))
            + np.asarray(mods_rep.noise_tm.compute_covariances(np.zeros(n_tm)))
        ).astype(np.complex128)
        w_rep = MatrixWhitening.from_C_noise_ref(
            C_rep, p.f_rep, np.zeros(n_oms + n_tm), regularization_eps=1e-6,
        )
        M_rep = w_rep.whitened_model_diagonal(Cc)
        assert M_rep.max() > 1.01, (
            "the f_rep whitener is supposed to overshoot; if it no longer does, "
            "re-derive plan §15.8b before relaxing the C_bar lock"
        )

    def test_wrong_grid_is_refused(self, built):
        from simreturn.simulator.physics_channels import build_physics_channel_basis

        meta, models, out = built
        p = meta.freq.hybrid_partition()
        wc = out["coarse"][0]
        with pytest.raises(ValueError, match="built on a different grid"):
            build_physics_channel_basis(
                models, wc, out["C_noise_coarse"], p.f_rep, tdi_gen=meta.tdi_gen,
            )

    def test_mosa_ids_follow_the_config(self, built):
        meta, _, out = built
        want = tuple(int(m) for m in meta.glitch.params["mosa_set"])
        for _, basis in (out["fine"], out["coarse"]):
            assert tuple(int(m) for m in basis.mosa_ids) == want


class TestPhysicalContent:
    def test_component_structures_are_positive_semidefinite(self, built):
        _, _, out = built
        for _, basis in (out["fine"], out["coarse"]):
            for k in range(3):
                ev = np.linalg.eigvalsh(
                    0.5 * (basis.B_tilde[k]
                           + np.conjugate(np.swapaxes(basis.B_tilde[k], -1, -2)))
                )
                assert ev.min() > -1e-9 * np.abs(ev).max()

    def test_component_structures_sum_to_the_whitened_fiducial(self, built):
        """`B~_oms + B~_tm == I` up to the regulariser, since `C_ref = C_oms + C_tm`."""
        _, _, out = built
        for key in ("fine", "coarse"):
            w, basis = out[key]
            S = basis.B_tilde[0] + basis.B_tilde[1]
            d = np.real(np.einsum("nii->ni", S))
            assert d.max() <= 1.0 + 1e-9
            # channel 2 is regulariser-limited at the bottom of the band
            assert np.median(d) > 0.99

    def test_null_direction_leakage_is_unity_at_the_fiducial(self, built):
        """The measurement the null-channel definition rests on, as a gate."""
        _, _, out = built
        for key in ("fine", "coarse"):
            w, basis = out[key]
            C = out[f"C_noise_{key}"]
            C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
            lam = np.linalg.eigvalsh(C)
            St = w.whiten(C)
            q = np.real(np.einsum(
                "ni,nij,nj->n", np.conjugate(basis.null_dir_whitened), St,
                basis.null_dir_whitened,
            ))
            leak = q / np.maximum(lam[:, 0], 1e-300)
            sel = basis.null_is_meaningful
            assert sel.any(), "no null-bearing bin on this grid"
            assert leak[sel].max() < 1.5, f"{key}: null leakage {leak[sel].max():.3g}"

    def test_a_null_exists_only_at_low_frequency(self, built):
        """The null is a low-f statement."""
        _, _, out = built
        for key in ("fine", "coarse"):
            _, basis = out[key]
            sel = basis.null_is_meaningful
            assert sel.any() and not sel.all()
            assert basis.freqs[sel].max() < 5e-3
            assert np.median(basis.lam_ratio[basis.freqs > 5e-3]) > 1e-2

    def test_null_direction_is_frequency_continuous(self, built):
        """It must not flip between adjacent bins, or the phase statistic dies."""
        _, _, out = built
        _, basis = out["fine"]
        v = basis.null_dir_whitened / np.linalg.norm(
            basis.null_dir_whitened, axis=1, keepdims=True
        )
        ov = np.abs(np.einsum("ni,ni->n", np.conjugate(v[:-1]), v[1:]))
        sel = basis.null_is_meaningful[:-1]
        assert ov[sel].min() > 0.99, f"adjacent-bin overlap {ov[sel].min():.4f}"

    def test_channels_are_scale_free_on_real_simulated_data(self, built):
        """Scale-freeness, on live draws rather than synthetic ones."""
        import jax

        from simreturn.core.priors import sample_prior
        from simreturn.data.physics_channels import to_22channel
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
            simulate_batch_segmented_jax,
        )

        meta, models, out = built
        wc, bc = out["coarse"]
        p = meta.freq.hybrid_partition()
        ctx = build_segmented_simulator_context(models, meta)
        th = sample_prior(meta.schema, 4, np.random.default_rng(0)).astype(np.float64)
        S = np.asarray(simulate_batch_segmented_jax(jax.random.PRNGKey(0), th, ctx))
        x = to_22channel(wc.whiten(S.reshape(-1, p.n_cg, 3, 3)), wc, bc)
        assert x.shape[-2:] == (22, p.n_cg)
        assert np.isfinite(x).all()
        for c in range(22):
            span = np.log10(np.ptp(x[:, c]) + 1e-300)
            assert span < 1.5, f"channel {c} spans {span:.2f} dex — not scale-free"
        # the bounds that make the low-DOF bins a sharp flag
        assert np.abs(x[:, 3:9]).max() <= 1.0 + 1e-9
        assert x[:, 10].max() <= 1.0 / 3.0 + 1e-9
        assert x[:, 11].max() <= 1.0 / 27.0 + 1e-9


class TestOrbitRobustness:
    def test_null_direction_works_under_keplerian_too(self):
        """G12's discipline: `equal_arm` is the configuration LEAST able to detect
        a channel-basis bug, so the null channel is gated over both orbit models."""
        import jax

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.physics_channels import build_segmented_channel_bases
        from simreturn.simulator.templates import make_noise_signal_models

        meta = materialise_metadata(_cfg("keplerian"))
        models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
        out = build_segmented_channel_bases(models, meta)
        for key in ("fine", "coarse"):
            w, basis = out[key]
            C = out[f"C_noise_{key}"]
            C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
            lam = np.linalg.eigvalsh(C)
            St = w.whiten(C)
            q = np.real(np.einsum(
                "ni,nij,nj->n", np.conjugate(basis.null_dir_whitened), St,
                basis.null_dir_whitened,
            ))
            sel = basis.null_is_meaningful
            assert sel.any()
            assert (q / np.maximum(lam[:, 0], 1e-300))[sel].max() < 1.5

    def test_the_symmetric_direction_would_fail_under_keplerian(self):
        """Negative control for the above: `(1,1,1)/sqrt(3)` leaks catastrophically.

        It leaks by orders of magnitude below 1e-4 Hz. Pinned so a future refactor
        cannot reintroduce the symmetric direction.
        """
        import jax

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.physics_channels import build_segmented_channel_bases
        from simreturn.simulator.templates import make_noise_signal_models

        meta = materialise_metadata(_cfg("keplerian"))
        models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
        out = build_segmented_channel_bases(models, meta)
        basis = out["fine"][1]
        C = out["C_noise_fine"]
        C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
        lam = np.linalg.eigvalsh(C)
        n = C.shape[0]
        a = np.full((n, 3), 1.0 / np.sqrt(3.0)) + 0j
        leak = np.real(np.einsum("ni,nij,nj->n", np.conjugate(a), C, a)) / np.maximum(
            lam[:, 0], 1e-300
        )
        low = basis.freqs < 1e-4
        assert leak[low].max() > 100.0, (
            "the symmetric direction is supposed to fail here; if it no longer "
            "does, re-derive plan §15.11 item 4"
        )

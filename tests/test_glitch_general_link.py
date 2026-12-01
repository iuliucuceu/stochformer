"""GeneralLinkShapeletInjector: unequal (Keplerian) arms + any MOSA.

The load-bearing claim is that the new family is a strict *generalisation* of
`ShapeletInjector`, not a different model: in the equal-arm limit, column '12'
of `backgrounds.tdi.compute_tdi_tf_tm` reproduces the hard-coded Muratore
closed form to float64 precision. `test_equal_arm_limit_matches_link12_closed_form`
and `test_delta_z_equal_arm_matches_legacy_injector` pin that. Everything else
(unequal arms, other MOSAs) is then justified by the same matrix.

Structural facts also pinned here (they are relied on by the reference
likelihood's rank-2 non-centrality and by the diagnostics):
  * each MOSA drives exactly two XYZ channels and leaves the third EXACTLY zero,
  * that zero survives unequal arms,
  * `MOSA_ORDER` still agrees with `backgrounds.tdi.mosa_order`.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

# Imports `backgrounds` (TDI + orbits) at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from simreturn.core.metadata import (
    FreqGrid,
    GalaxyConfig,
    GlitchConfig,
    NoiseConfig,
    OrbitsConfig,
    SimulationMetadata,
)
from simreturn.core.parameters import default_schema


LOUD_LOG_DV = -24.0
TEST_BETA = 100.0


@pytest.fixture(scope="module")
def jax_x64():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


@pytest.fixture(scope="module")
def orbits_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


def _build_md(*, orbits_kind: str, family: str | None, mosa_set, rate_hz=1.0, n_max=1):
    schema = default_schema(noise_kind="spline", n_spline_oms=5, n_spline_tm=5)
    freq = FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6,
                    n_fine=4000, n_cg=50, cg_scheme="log")
    return SimulationMetadata(
        schema=schema, freq=freq, channels="XYZ", tdi_gen="2.0",
        noise=NoiseConfig(kind="spline", n_coeffs=5),
        galaxy=GalaxyConfig(),
        glitch=GlitchConfig(
            rate_hz=rate_hz, n_max=n_max, family=family,
            params={"mosa_set": list(mosa_set), "prior": {"beta_high": 1e4}},
        ),
        orbits=OrbitsConfig(kind=orbits_kind),
    )


def _ctx(md, orbits_dir):
    from simreturn.simulator.simulate import build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models
    models = make_noise_signal_models(md, orbits_root=orbits_dir)
    return build_simulator_context(models, md), models


# ---------------------------------------------------------------------------
# 1. Parity with the closed form / the legacy injector
# ---------------------------------------------------------------------------

def test_mosa_order_matches_backgrounds():
    """A backgrounds-side column reorder would inject on the wrong arm."""
    from backgrounds import tdi
    from simreturn.simulator.glitch_general_link import MOSA_ORDER, assert_mosa_order

    assert tuple(int(m) for m in tdi.mosa_order) == MOSA_ORDER
    assert_mosa_order()  # must not raise


def test_equal_arm_limit_matches_link12_closed_form(jax_x64):
    """Column '12' of the general TM transfer == the Muratore closed form.

    Built with constant light-travel times (the exact equal-arm limit) rather
    than an `EqualArmlengthOrbits` file, so the comparison is against the same
    scalar `T_arm` the closed form uses, with no orbit-interpolation slack.
    """
    from backgrounds import tdi
    from simreturn.simulator.glitch import tdi2_link12_xyz_jax
    from simreturn.simulator.glitch_general_link import MOSA_ORDER

    T_arm = 2.5e9 / 299792458.0
    ltt = {
        link: (lambda t, _T=T_arm: np.full_like(np.atleast_1d(t).astype(float), _T))
        for link in (12, 23, 31, 13, 32, 21)
    }
    freqs = np.geomspace(3e-5, 2.9e-2, 500)

    tf_general = np.asarray(tdi.compute_tdi_tf_tm(freqs, ltt, 0.0, gen="2.0"))
    col12 = tf_general[:, :, MOSA_ORDER.index(12)].T          # (3, nf)
    closed = np.asarray(tdi2_link12_xyz_jax(freqs, T_arm))    # (3, nf)

    # X and Y agree to float64 round-off; Z is exactly zero in both.
    np.testing.assert_allclose(col12[:2], closed[:2], rtol=1e-11, atol=0)
    assert np.all(col12[2] == 0.0)
    assert np.all(closed[2] == 0.0)


def test_delta_z_equal_arm_matches_legacy_injector(jax_x64, orbits_dir):
    """End-to-end injector parity on equal-arm orbits, same (tau, dv, beta)."""
    from simreturn.simulator.glitch import GlitchInputs

    md_legacy = _build_md(orbits_kind="equal_arm", family="muratore_shapelet",
                          mosa_set=[12])
    md_general = _build_md(orbits_kind="equal_arm",
                           family="muratore_shapelet_general", mosa_set=[12])
    ctx_l, _ = _ctx(md_legacy, orbits_dir)
    ctx_g, _ = _ctx(md_general, orbits_dir)

    params = np.zeros((1, 4), dtype=np.float64)
    params[0] = [3.0e5, LOUD_LOG_DV, TEST_BETA, 12.0]
    mask = np.ones((1,), dtype=bool)

    dz_l = np.asarray(ctx_l.glitch_injector.delta_z_jax(
        ctx_l.fine_freqs, mask, params, ctx_l.t_obs_seconds))
    dz_g = np.asarray(ctx_g.glitch_injector.delta_z_jax(
        ctx_g.fine_freqs, mask, params, ctx_g.t_obs_seconds))

    assert dz_l.shape == dz_g.shape == (3, md_legacy.freq.n_fine)
    scale = np.abs(dz_l).max()
    assert scale > 0.0
    # The equal-arm ORBIT FILE gives L/c to interpolation accuracy rather than
    # exactly, so allow a small relative slack (the exact-limit check above is
    # the tight one).
    np.testing.assert_allclose(dz_g, dz_l, rtol=2e-3, atol=1e-6 * scale)


# ---------------------------------------------------------------------------
# 2. Structure across MOSAs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mosa,zero_channel",
    [(12, 2), (21, 2), (23, 0), (32, 0), (31, 1), (13, 1)],
)
def test_each_mosa_leaves_one_channel_exactly_zero(jax_x64, orbits_dir, mosa, zero_channel):
    """{12,21}->X,Y  {23,32}->Y,Z  {31,13}->Z,X, with the third EXACTLY zero.

    Checked on KEPLERIAN (unequal) arms: the zero is a structural TDI property
    (that Michelson does not use the arm), not an equal-arm accident. The L1
    reference relies on it for the rank-<=2 non-centrality.
    """
    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=[mosa])
    ctx, _ = _ctx(md, orbits_dir)

    params = np.zeros((1, 4), dtype=np.float64)
    params[0] = [3.0e5, LOUD_LOG_DV, TEST_BETA, float(mosa)]
    dz = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, np.ones((1,), dtype=bool), params, ctx.t_obs_seconds))

    assert np.all(dz[zero_channel] == 0.0), f"MOSA {mosa} leaked into channel {zero_channel}"
    live = [c for c in range(3) if c != zero_channel]
    for c in live:
        assert np.abs(dz[c]).max() > 0.0, f"MOSA {mosa} gave no power in channel {c}"


def test_all_six_mosas_are_drawn_and_injected(jax_x64, orbits_dir):
    """`mosa_set` of all six: the host sampler picks randomly, and every drawn
    MOSA produces a non-zero injection with its own zero-pattern."""
    from simreturn.simulator.glitch_general_link import ALL_MOSAS

    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=list(ALL_MOSAS), rate_hz=1.0, n_max=1)
    ctx, _ = _ctx(md, orbits_dir)
    inj = ctx.glitch_injector
    assert set(inj.mosa_ids) == set(ALL_MOSAS)

    gi = inj.sample_params(np.random.default_rng(0), 300, md.freq.t_obs_seconds)
    drawn = set(int(v) for v in gi.params[gi.mask][:, 3])
    assert drawn == set(ALL_MOSAS), f"not all MOSAs drawn in 300 samples: {sorted(drawn)}"

    # Each drawn MOSA injects power, and exactly one channel is zero.
    for mosa in sorted(ALL_MOSAS):
        params = np.zeros((1, 4), dtype=np.float64)
        params[0] = [3.0e5, LOUD_LOG_DV, TEST_BETA, float(mosa)]
        dz = np.asarray(inj.delta_z_jax(
            ctx.fine_freqs, np.ones((1,), dtype=bool), params, ctx.t_obs_seconds))
        n_zero = sum(bool(np.all(dz[c] == 0.0)) for c in range(3))
        assert n_zero == 1, f"MOSA {mosa}: {n_zero} zero channels, expected 1"


def test_arm_is_identifiable_but_direction_is_nearly_degenerate(jax_x64, orbits_dir):
    """|TF_X(12)/TF_X(21)| ~ 1 at low f, strongly broken only near the band top.

    Documents why 6 MOSAs give ~3 distinguishable morphologies below a few mHz.
    """
    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=[12, 21])
    ctx, _ = _ctx(md, orbits_dir)
    freqs = np.asarray(ctx.fine_freqs)
    tf12 = np.asarray(ctx.glitch_injector.tf_xyz_for_mosa(freqs, 12))
    tf21 = np.asarray(ctx.glitch_injector.tf_xyz_for_mosa(freqs, 21))

    ratio = np.abs(tf12[0]) / np.abs(tf21[0])
    lo = ratio[freqs < 3e-4]
    hi = ratio[freqs > 2.5e-2]
    np.testing.assert_allclose(lo, 1.0, rtol=2e-3)
    assert hi.max() < 0.3, f"expected strong separation at the band top, got {hi.max():.3f}"


# ---------------------------------------------------------------------------
# 3. Cold-path wiring, guards, legacy behaviour
# ---------------------------------------------------------------------------

def test_keplerian_glitch_run_builds_and_simulates(jax_x64, orbits_dir):
    """The whole point: glitches on KEPLERIAN orbits no longer raise, and the
    hot path produces finite multi-channel output."""
    from simreturn.simulator.glitch_general_link import ALL_MOSAS
    from simreturn.simulator.simulate import simulate_batch_jax

    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=list(ALL_MOSAS))
    ctx, _ = _ctx(md, orbits_dir)
    assert ctx.glitch_n_max == 1
    assert ctx.glitch_injector.requires_equal_arm_orbits is False

    N = 8
    theta_mid = md.schema.denormalize(
        np.zeros((1, md.schema.theta_dim), dtype=np.float64))[0]
    thetas = np.broadcast_to(theta_mid, (N, md.schema.theta_dim)).astype(np.float64)
    gi = ctx.glitch_injector.sample_params(np.random.default_rng(1), N,
                                           md.freq.t_obs_seconds)
    out = np.asarray(simulate_batch_jax(jax_x64.random.PRNGKey(0), thetas, ctx,
                                        glitch_inputs=gi))
    assert out.shape == (N, md.freq.n_cg, 3, 3)
    assert np.all(np.isfinite(out.view(np.float64)))


def test_legacy_family_still_requires_equal_arm(jax_x64, orbits_dir):
    """The legacy closed-form family keeps its guard (and its error message)."""
    from simreturn.simulator.simulate import build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models

    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet",
                   mosa_set=[12])
    models = make_noise_signal_models(md, orbits_root=orbits_dir)
    with pytest.raises(ValueError, match="equal_arm"):
        build_simulator_context(models, md)


def test_legacy_family_still_refuses_other_mosas():
    """Unchanged safety behaviour: link-12 closed form + another MOSA raises."""
    from simreturn.simulator.glitch import ShapeletInjector

    with pytest.raises(NotImplementedError, match="link 12"):
        ShapeletInjector(rate_hz=1.0, n_max=1, T_arm=8.339, mosa_set=(23,))


def test_inactive_slots_contribute_exactly_zero(jax_x64, orbits_dir):
    """Zero-padded slots (mask False, params all zero) must inject nothing."""
    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=[12, 23], n_max=3)
    ctx, _ = _ctx(md, orbits_dir)

    params = np.zeros((3, 4), dtype=np.float64)
    params[0] = [3.0e5, LOUD_LOG_DV, TEST_BETA, 23.0]
    mask = np.array([True, False, False])
    dz_one = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, mask, params, ctx.t_obs_seconds))

    only = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, mask[:1], params[:1], ctx.t_obs_seconds))
    np.testing.assert_array_equal(dz_one, only)

    none = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, np.zeros(3, dtype=bool), params, ctx.t_obs_seconds))
    assert np.all(none == 0.0)


def test_two_glitches_on_different_arms_span_all_channels(jax_x64, orbits_dir):
    """Superposition across arms fills all three channels: this is exactly the
    configuration that makes the L1 non-centrality rank-3 (deferred; guarded)."""
    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=[12, 23], n_max=2)
    ctx, _ = _ctx(md, orbits_dir)

    params = np.zeros((2, 4), dtype=np.float64)
    params[0] = [3.0e5, LOUD_LOG_DV, TEST_BETA, 12.0]   # X, Y
    params[1] = [4.0e5, LOUD_LOG_DV, TEST_BETA, 23.0]   # Y, Z
    dz = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, np.ones(2, dtype=bool), params, ctx.t_obs_seconds))
    for c in range(3):
        assert np.abs(dz[c]).max() > 0.0


def test_factory_requires_the_transfer_matrix():
    """`make_injector` must refuse the general family without the transfer."""
    from simreturn.simulator.glitch import make_injector

    with pytest.raises(ValueError, match="tm_link_transfer_xyz"):
        make_injector("muratore_shapelet_general", rate_hz=1.0, n_max=1,
                      T_arm=8.339, params={"mosa_set": [12]})


def test_transfer_helper_shape_and_epoch(jax_x64, orbits_dir):
    """`compute_tm_link_transfer_xyz` is (6, 3, nf) and sits at the models' t0."""
    from backgrounds import tdi
    from simreturn.simulator.templates import (
        compute_tm_link_transfer_xyz, make_noise_signal_models,
    )

    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=[12])
    models = make_noise_signal_models(md, orbits_root=orbits_dir)
    tf = compute_tm_link_transfer_xyz(models, md.tdi_gen)
    assert tf.shape == (6, 3, md.freq.n_fine)
    assert tf.dtype == np.complex128

    direct = np.asarray(tdi.compute_tdi_tf_tm(
        np.asarray(models.freqs, dtype=np.float64), models.noise_tm.ltt,
        float(models.t0_seconds), gen="2.0"))
    np.testing.assert_array_equal(tf, np.transpose(direct, (2, 1, 0)))


def test_general_family_allowed_with_background_reference(jax_x64, orbits_dir):
    """The marginalisation case (the default) must build: the central Wishart
    never touches a glitch waveform."""
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = _build_md(orbits_kind="keplerian", family="muratore_shapelet_general",
                   mosa_set=[12, 23, 31, 13, 21, 32])
    loglik, bundle = build_reference_loglikelihood(md, orbits_root=orbits_dir)
    assert callable(loglik)
    assert bundle.cg_freqs.shape == (md.freq.n_cg,)


# ---------------------------------------------------------------------------
# 4. Glitch-aware reference likelihoods: one glitch, any MOSA
# ---------------------------------------------------------------------------

def _md_glitch_in_theta(*, orbits_kind, family, mosa_set, n_max=1,
                        likelihood="background_with_glitch"):
    """θ=15 metadata (glitch group in θ) for the explicit-glitch references."""
    from simreturn.core.metadata import ReferenceConfig
    from simreturn.core.parameters import glitch_group, with_glitch_group

    md = _build_md(orbits_kind=orbits_kind, family=family, mosa_set=mosa_set,
                   n_max=n_max)
    return SimulationMetadata(
        schema=with_glitch_group(md.schema, glitch_group()),
        freq=md.freq, channels="XYZ", tdi_gen="2.0", noise=md.noise,
        galaxy=md.galaxy, glitch=md.glitch, orbits=md.orbits,
        reference=ReferenceConfig(likelihood=likelihood),
    )


def _m_cg_for(md, orbits_dir, mosa_id=None):
    """Cold-build M_cg(log_dv, log_beta) the way the L1 builder does."""
    from dataclasses import replace as _dc_replace
    from simreturn.reference.glitch_link import resolve_glitch_tf_xyz
    from simreturn.reference.noncentral_wishart import build_glitch_noncentrality
    from simreturn.simulator.glitch import channel_basis_mat_for
    from simreturn.simulator.simulate import _assign_fine_to_cg
    from simreturn.simulator.templates import (
        make_noise_signal_models_on_grid, resolve_t_arm_seconds,
    )

    cg_freqs = md.freq.coarse_freqs().astype(np.float64)
    models = make_noise_signal_models_on_grid(md, cg_freqs, orbits_root=orbits_dir)
    fine_freqs = md.freq.fine_freqs().astype(np.float64)
    assign = _assign_fine_to_cg(fine_freqs, cg_freqs)
    tf_xyz, resolved, prov = resolve_glitch_tf_xyz(md, models, fine_freqs,
                                                  mosa_id=mosa_id)
    m_cg_fn, _, _ = build_glitch_noncentrality(
        fine_freqs, assign, cg_freqs.shape[0],
        T_arm=(resolve_t_arm_seconds(md.orbits) if tf_xyz is None else None),
        tf_xyz=tf_xyz,
        channel_basis_mat=channel_basis_mat_for(md.channels),
        t_obs=float(md.freq.t_obs_seconds),
        beta_low=1.0, beta_high=1e5, n_beta=64,
    )
    return m_cg_fn, resolved, prov


def test_noncentrality_requires_exactly_one_transfer_source(jax_x64):
    """Both / neither of (T_arm, tf_xyz) is a programming error, not a default."""
    from simreturn.reference.noncentral_wishart import build_glitch_noncentrality

    freqs = np.geomspace(1e-4, 1e-2, 32)
    assign = np.zeros(32, dtype=np.int64)
    kw = dict(channel_basis_mat=np.eye(3, dtype=np.complex128), t_obs=1e6,
              beta_low=1.0, beta_high=1e5, n_beta=8)
    with pytest.raises(ValueError, match="exactly one"):
        build_glitch_noncentrality(freqs, assign, 1, **kw)
    with pytest.raises(ValueError, match="exactly one"):
        build_glitch_noncentrality(
            freqs, assign, 1, T_arm=8.339,
            tf_xyz=np.zeros((3, 32), dtype=np.complex128), **kw)


def test_legacy_noncentrality_path_is_untouched(jax_x64, orbits_dir):
    """A legacy-family run must still take the closed-form branch verbatim."""
    md = _md_glitch_in_theta(orbits_kind="equal_arm",
                             family="muratore_shapelet", mosa_set=[12])
    _fn, resolved, prov = _m_cg_for(md, orbits_dir)
    assert resolved == 12
    assert prov == "link12_closed_form"


def test_noncentrality_equal_arm_general_matches_legacy(jax_x64, orbits_dir):
    """On equal-arm orbits, MOSA 12 via the general transfer reproduces the
    closed-form M_cg (the whole justification for the generalisation)."""
    md_l = _md_glitch_in_theta(orbits_kind="equal_arm",
                               family="muratore_shapelet", mosa_set=[12])
    md_g = _md_glitch_in_theta(orbits_kind="equal_arm",
                               family="muratore_shapelet_general", mosa_set=[12])
    fn_l, _, prov_l = _m_cg_for(md_l, orbits_dir)
    fn_g, _, prov_g = _m_cg_for(md_g, orbits_dir)
    assert prov_l == "link12_closed_form"
    assert prov_g == "general_link[mosa=12]"

    M_l = np.asarray(fn_l(-28.0, 2.0))
    M_g = np.asarray(fn_g(-28.0, 2.0))
    scale = np.abs(M_l).max()
    assert scale > 0.0
    # Equal-arm ORBIT FILE gives L/c only to interpolation accuracy, hence the
    # ~1e-3 slack; test_equal_arm_limit_matches_link12_closed_form is the tight one.
    np.testing.assert_allclose(M_g, M_l, rtol=5e-3, atol=1e-6 * scale)


@pytest.mark.parametrize("mosa", [12, 23, 31, 13, 21, 32])
def test_noncentrality_is_rank_two_for_every_mosa(jax_x64, orbits_dir, mosa):
    """The load-bearing claim behind reusing log_0f1_tilde_rank2: one glitch on
    ANY MOSA gives rank <= 2 M_cg, on KEPLERIAN arms."""
    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general",
                             mosa_set=[12, 23, 31, 13, 21, 32])
    fn, resolved, _ = _m_cg_for(md, orbits_dir, mosa_id=mosa)
    assert resolved == mosa
    M = np.asarray(fn(-26.0, 2.0))                       # (n_cg, 3, 3)
    ev = np.linalg.eigvalsh(M)                           # ascending
    tr = np.real(np.einsum("nii->n", M))
    live = tr > 0.0
    assert live.any()
    # Smallest eigenvalue must be zero to numerical precision relative to the trace.
    rel = np.abs(ev[live, 0]) / tr[live]
    assert rel.max() < 1e-12, f"MOSA {mosa}: M_cg not rank<=2, worst {rel.max():.2e}"


def test_noncentrality_depends_on_the_mosa(jax_x64, orbits_dir):
    """Different MOSAs must give genuinely different M_cg (else the plumbing is
    silently ignoring mosa_id)."""
    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general",
                             mosa_set=[12, 23, 31, 13, 21, 32])
    M12 = np.asarray(_m_cg_for(md, orbits_dir, mosa_id=12)[0](-26.0, 2.0))
    M23 = np.asarray(_m_cg_for(md, orbits_dir, mosa_id=23)[0](-26.0, 2.0))
    M21 = np.asarray(_m_cg_for(md, orbits_dir, mosa_id=21)[0](-26.0, 2.0))
    scale = np.abs(M12).max()
    # 12 vs 23 live in different 2-D subspaces -> grossly different.
    assert np.abs(M12 - M23).max() > 0.1 * scale
    # 12 vs 21 share a subspace and are near-degenerate at low f, but must not be
    # bit-identical (they differ in the top of the band).
    assert np.abs(M12 - M21).max() > 0.0


@pytest.mark.parametrize("true_mosa", [12, 23])
def test_l1_loglikelihood_prefers_the_true_mosa(jax_x64, orbits_dir, true_mosa):
    """The real check: simulate an obs with a loud glitch on a known MOSA, then
    the L1 loglik at the true θ must be HIGHER when conditioned on the true
    location than on a wrong one. This exercises the whole chain (general-link
    injector -> obs -> per-MOSA non-centrality) and would fail if the reference
    ignored `glitch_mosa` or gathered the wrong column.
    """
    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.glitch import GlitchInputs
    from simreturn.simulator.simulate import build_simulator_context, simulate_batch_jax
    from simreturn.simulator.templates import make_noise_signal_models

    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general",
                             mosa_set=[12, 23, 31, 13, 21, 32])
    schema = md.schema
    # θ at the prior midpoint, with a LOUD glitch so the non-centrality is not
    # swamped by the background term.
    theta = schema.denormalize(np.zeros((1, schema.theta_dim)))[0]
    log_dv_true = float(schema.specs[schema.index_of("log_dv")].high)   # loudest
    log_beta_true = 2.0
    theta[schema.index_of("log_dv")] = log_dv_true
    theta[schema.index_of("log_beta")] = log_beta_true
    tau_true = 3.0e5

    models = make_noise_signal_models(md, orbits_root=orbits_dir)
    ctx = build_simulator_context(models, md)
    params = np.zeros((1, 1, 4), dtype=np.float64)
    params[0, 0] = [tau_true, log_dv_true, 10.0 ** log_beta_true, float(true_mosa)]
    gi = GlitchInputs(mask=np.ones((1, 1), dtype=bool), params=params)
    x_obs = np.asarray(simulate_batch_jax(
        jax_x64.random.PRNGKey(0), theta[None, :], ctx, glitch_inputs=gi))[0]
    assert x_obs.shape == (md.freq.n_cg, 3, 3)

    vals = {}
    for mosa in (12, 23, 31):
        loglik, _ = build_reference_loglikelihood(
            md, orbits_root=orbits_dir, glitch_mode="exact", glitch_mosa=mosa,
        )
        v = float(np.asarray(loglik(theta, x_obs)))
        assert np.isfinite(v), f"MOSA {mosa} loglik not finite"
        vals[mosa] = v

    best = max(vals, key=vals.get)
    assert best == true_mosa, (
        f"glitch injected on MOSA {true_mosa} but loglik prefers {best}: {vals}"
    )


def test_l1_ambiguous_mosa_raises(jax_x64, orbits_dir):
    """Several MOSAs in play and no explicit choice: refuse, do not guess."""
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general",
                             mosa_set=[12, 23])
    with pytest.raises(ValueError, match="ambiguous"):
        build_reference_loglikelihood(md, orbits_root=orbits_dir,
                                      glitch_mode="exact")


def test_l1_single_mosa_set_is_inferred(jax_x64, orbits_dir):
    """A general-family run narrowed to one MOSA needs no explicit argument."""
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general", mosa_set=[23])
    loglik, _ = build_reference_loglikelihood(md, orbits_root=orbits_dir,
                                             glitch_mode="exact")
    assert callable(loglik)


def test_mosa_outside_the_configured_set_raises(jax_x64, orbits_dir):
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general", mosa_set=[12, 23])
    with pytest.raises(ValueError, match="not in the run's configured"):
        build_reference_loglikelihood(md, orbits_root=orbits_dir,
                                      glitch_mode="exact", glitch_mosa=31)


def test_legacy_family_refuses_non_12_mosa_in_reference(jax_x64, orbits_dir):
    """Asking the closed-form family for MOSA 23 must raise, not mismodel.

    Two independent refusals, in the order the resolver applies them: MOSA 23 is
    not in a `mosa_set: [12]` run at all, and even a (nonsensical) legacy-family
    config that claims a wider set cannot serve a non-12 transfer.
    """
    from simreturn.reference.glitch_link import resolve_glitch_tf_xyz
    from simreturn.simulator.templates import make_noise_signal_models_on_grid

    md = _md_glitch_in_theta(orbits_kind="equal_arm",
                             family="muratore_shapelet", mosa_set=[12])
    cg = md.freq.coarse_freqs().astype(np.float64)
    models = make_noise_signal_models_on_grid(md, cg, orbits_root=orbits_dir)
    fine = md.freq.fine_freqs()
    with pytest.raises(ValueError, match="not in the run's configured"):
        resolve_glitch_tf_xyz(md, models, fine, mosa_id=23)

    md_wide = _md_glitch_in_theta(orbits_kind="equal_arm",
                                  family="muratore_shapelet", mosa_set=[12, 23])
    with pytest.raises(ValueError, match="only models MOSA 12"):
        resolve_glitch_tf_xyz(md_wide, models, fine, mosa_id=23)


def test_glitch_aware_references_refuse_multi_glitch(jax_x64, orbits_dir):
    """n_max > 1 is the case that breaks rank<=2 / p=2: refuse it."""
    from simreturn.reference.glitch_link import assert_single_glitch
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general",
                             mosa_set=[12], n_max=3)
    with pytest.raises(NotImplementedError, match="EXACTLY ONE glitch"):
        assert_single_glitch(md)
    with pytest.raises(NotImplementedError, match="EXACTLY ONE glitch"):
        build_reference_loglikelihood(md, orbits_root=orbits_dir,
                                      glitch_mode="exact")


def test_l2_builds_for_any_mosa(jax_x64, orbits_dir):
    """L2's Gauss-Newton expansion works on a non-12 MOSA, keplerian arms, and
    the MOSA changes the answer."""
    from simreturn.reference.marginal_wishart import build_l2_marginal_loglikelihood

    md = _md_glitch_in_theta(
        orbits_kind="keplerian", family="muratore_shapelet_general",
        mosa_set=[12, 23, 31, 13, 21, 32],
        likelihood="background_with_glitch_marginalized",
    )
    rng = np.random.default_rng(3)
    d_fine = (rng.standard_normal((3, md.freq.n_fine))
              + 1j * rng.standard_normal((3, md.freq.n_fine))) * 1e-22
    y = np.zeros(md.schema.theta_dim - 2, dtype=np.float64)
    from simreturn.reference.marginal_wishart import y_schema_without_glitch
    y_schema = y_schema_without_glitch(md.schema)
    y = y_schema.denormalize(np.zeros((1, y_schema.theta_dim)))[0]

    vals = {}
    for mosa in (12, 23):
        loglik, bundle = build_l2_marginal_loglikelihood(
            md, orbits_root=orbits_dir, x0=(3.0e5, -28.0, 2.0), d_fine=d_fine,
            glitch_mosa=mosa,
        )
        assert bundle.Q_cg.shape[:2] == (2, 2), "p must stay 2"
        v = float(np.asarray(loglik(y, None)))
        assert np.isfinite(v), f"MOSA {mosa} L2 loglik not finite"
        vals[mosa] = v
    assert vals[12] != vals[23]


@pytest.mark.parametrize("mosa", [12, 23, 31, 13, 21, 32])
def test_noncentrality_equals_binned_injected_power(jax_x64, orbits_dir, mosa):
    """SEAM invariant, the strongest check in this file: the reference's
    non-centrality must equal the coarse-binned outer product of the waveform the
    SIMULATOR actually injected, for the same MOSA.

        M_cg(log_dv, log_beta) == sum_{f in cg} dz_f dz_f^dagger

    Both sides are analytic and must agree exactly (tau cancels: it is a pure
    phase). This is what makes an explicit-glitch MCMC meaningful: if the sim
    injected through one transfer and the likelihood modelled another, the
    posterior would be biased with nothing else complaining. It fails loudly if
    either side's MOSA column, normalisation (1/sqrt(t_obs) vs 1/t_obs), or
    channel rotation drifts.
    """
    from simreturn.simulator.simulate import build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models

    md = _md_glitch_in_theta(orbits_kind="keplerian",
                             family="muratore_shapelet_general",
                             mosa_set=[12, 23, 31, 13, 21, 32])
    models = make_noise_signal_models(md, orbits_root=orbits_dir)
    ctx = build_simulator_context(models, md)

    # Land log_beta exactly on the reference's cold beta grid so its linear
    # interpolation is exact and the comparison isolates the physics.
    n_beta = 64
    log_beta_grid = np.linspace(np.log10(1.0), np.log10(1e5), n_beta)
    log_beta = float(log_beta_grid[37])
    log_dv, tau = -27.0, 3.0e5

    params = np.zeros((1, 4), dtype=np.float64)
    params[0] = [tau, log_dv, 10.0 ** log_beta, float(mosa)]
    dz = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, np.ones((1,), dtype=bool), params, ctx.t_obs_seconds))

    # Bin sum_f dz dz^dagger onto the coarse grid with the simulator's assignment.
    n_cg = ctx.cg_freqs.shape[0]
    binned = np.zeros((n_cg, 3, 3), dtype=np.complex128)
    np.add.at(binned, np.asarray(ctx.cg_assignment),
              np.einsum("if,jf->fij", dz, np.conjugate(dz)))

    m_cg_fn, resolved, _ = _m_cg_for(md, orbits_dir, mosa_id=mosa)
    assert resolved == mosa
    M = np.asarray(m_cg_fn(log_dv, log_beta))

    scale = np.abs(binned).max()
    assert scale > 0.0
    np.testing.assert_allclose(M, binned, rtol=1e-8, atol=1e-12 * scale)


def test_legacy_family_also_satisfies_the_seam_invariant(jax_x64, orbits_dir):
    """The same sim-vs-reference invariant on the LEGACY equal-arm link-12 path,
    so this file also guards the pre-existing behaviour it generalises."""
    from simreturn.simulator.simulate import build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models

    md = _md_glitch_in_theta(orbits_kind="equal_arm",
                             family="muratore_shapelet", mosa_set=[12])
    models = make_noise_signal_models(md, orbits_root=orbits_dir)
    ctx = build_simulator_context(models, md)

    n_beta = 64
    log_beta = float(np.linspace(np.log10(1.0), np.log10(1e5), n_beta)[37])
    params = np.zeros((1, 4), dtype=np.float64)
    params[0] = [3.0e5, -27.0, 10.0 ** log_beta, 12.0]
    dz = np.asarray(ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, np.ones((1,), dtype=bool), params, ctx.t_obs_seconds))

    binned = np.zeros((ctx.cg_freqs.shape[0], 3, 3), dtype=np.complex128)
    np.add.at(binned, np.asarray(ctx.cg_assignment),
              np.einsum("if,jf->fij", dz, np.conjugate(dz)))

    m_cg_fn, _, prov = _m_cg_for(md, orbits_dir)
    assert prov == "link12_closed_form"
    M = np.asarray(m_cg_fn(-27.0, log_beta))
    np.testing.assert_allclose(M, binned, rtol=1e-8, atol=1e-12 * np.abs(binned).max())


def test_configured_mosa_set_defaults_keep_drivers_on_the_single_build_path():
    """`science_mcmc_explicit.py` switches to per-obs L1 builds only when the run
    could have used several MOSAs. Pin that predicate so a legacy run keeps its
    single build (and its existing chains stay comparable)."""
    from simreturn.reference.glitch_link import configured_mosa_set

    legacy = _build_md(orbits_kind="equal_arm", family="muratore_shapelet",
                       mosa_set=[12])
    assert configured_mosa_set(legacy) == (12,)
    assert len(set(configured_mosa_set(legacy))) == 1        # -> single build

    narrowed = _build_md(orbits_kind="keplerian",
                         family="muratore_shapelet_general", mosa_set=[23])
    assert configured_mosa_set(narrowed) == (23,)
    assert len(set(configured_mosa_set(narrowed))) == 1      # -> single build

    wide = _build_md(orbits_kind="keplerian",
                     family="muratore_shapelet_general", mosa_set=[12, 23, 31])
    assert configured_mosa_set(wide) == (12, 23, 31)
    assert len(set(configured_mosa_set(wide))) > 1           # -> per-obs builds


def test_glitch_mosa_from_obs_roundtrip(tmp_path):
    """The MCMC driver's way of learning the location: read it off the obs."""
    from simreturn.reference.glitch_link import glitch_mosa_from_obs

    p = tmp_path / "obs0.npz"
    np.savez(p, glitch_mask=np.array([True]),
             glitch_params=np.array([[3.0e5, -28.0, 100.0, 23.0]], dtype=np.float32))
    assert glitch_mosa_from_obs(p) == 23

    p2 = tmp_path / "obs1.npz"
    np.savez(p2, glitch_mask=np.array([False]),
             glitch_params=np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="no active glitch"):
        glitch_mosa_from_obs(p2)

    p3 = tmp_path / "obs2.npz"
    np.savez(p3, x=np.zeros(3))
    with pytest.raises(KeyError, match="no glitch_mask"):
        glitch_mosa_from_obs(p3)

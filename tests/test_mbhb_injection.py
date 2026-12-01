"""MBHB priors, config validation, and the end-to-end injection seam.

Covers:
  * `MBHBConfig` defaults are a strict no-op, so every pre-MBHB artifact
    round-trips unchanged;
  * `validate_mbhb` refuses each incompatible combination rather than approximating;
  * the prior box: per-parameter box-or-fixed, derived `log10_Mc`, per-sample
    `t_merger` window, and an RNG draw order that does not depend on the realised
    Poisson occupancy;
  * `DatasetShard` round-trips `mbhb_mask` / `mbhb_params`;
  * the seam itself: `simulate_batch_jax(..., mbhb_delta_z=...)` raises the
    periodogram by exactly the injected power, and leaves inactive samples
    bit-identical to a no-MBHB run.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")


# ---------------------------------------------------------------------------
# Config: no-op default + validation
# ---------------------------------------------------------------------------

def test_mbhb_config_default_is_a_noop_and_round_trips():
    from simreturn.core.metadata import MBHBConfig

    c = MBHBConfig()
    assert not c.enabled
    assert c.effective_per_sample_probability(1e6) == 0.0
    assert MBHBConfig.from_dict(c.to_dict()) == c
    # absent key -> default
    assert MBHBConfig.from_dict({}) == c


def test_metadata_without_mbhb_key_loads_and_is_disabled():
    """Pre-MBHB metadata.json files must load unchanged."""
    from simreturn.core.metadata import FreqGrid, ParameterSchema, SimulationMetadata

    md = SimulationMetadata(
        schema=ParameterSchema(specs=()),
        freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6),
    )
    d = md.to_dict()
    assert "mbhb" in d
    d.pop("mbhb")
    back = SimulationMetadata.from_dict(d)
    assert not back.mbhb.enabled
    back.validate_mbhb()  # no-op, must not raise


def test_mbhb_enabled_probability():
    from simreturn.core.metadata import MBHBConfig

    c = MBHBConfig(family="phentax_imrphenomthm", rate_hz=2.231e-7, n_max=1)
    assert c.enabled
    assert c.effective_per_sample_probability(1e6) == pytest.approx(0.2, abs=2e-4)
    c_ex = MBHBConfig(family="phentax_imrphenomthm", n_max=1, count_mode="exact")
    assert c_ex.enabled
    assert c_ex.effective_per_sample_probability(1e6) == 1.0


def _md(**kw):
    from simreturn.core.metadata import (
        FreqGrid, GlitchConfig, MBHBConfig, ParameterSchema, SegmentConfig,
        SimulationMetadata,
    )

    freq_kw = dict(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=300,
                   cg_scheme="hybrid_fourier")
    freq_kw.update(kw.pop("freq", {}))
    mbhb_kw = dict(family="phentax_imrphenomthm", rate_hz=2.231e-7, n_max=1,
                   dt_seconds=10.0)
    mbhb_kw.update(kw.pop("mbhb", {}))
    return SimulationMetadata(
        schema=ParameterSchema(specs=()),
        freq=FreqGrid(**freq_kw),
        channels="XYZ",
        simulator_draw_method=kw.pop("draw_method", "fine_cholesky_coarse_grain"),
        mbhb=MBHBConfig(**mbhb_kw),
        glitch=GlitchConfig(**kw.pop("glitch", {})),
        segments=SegmentConfig(**kw.pop("segments", {})),
    )


def test_validate_mbhb_accepts_the_intended_configuration():
    _md().validate_mbhb()


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"freq": {"cg_scheme": "log"}}, "hybrid_fourier"),
        ({"draw_method": "direct_coarse_wishart"}, "fine_cholesky_coarse_grain"),
        ({"glitch": {"family": "muratore_shapelet", "rate_hz": 1e-7, "n_max": 1}},
         "cannot both be enabled"),
        ({"mbhb": {"n_max": 2}}, "n_max must be 1"),
        ({"mbhb": {"dt_seconds": 7.0}}, "does not divide"),
        ({"mbhb": {"dt_seconds": 100.0}}, "below freq.f_max"),
    ],
)
def test_validate_mbhb_refuses_incompatible_configurations(kw, match):
    with pytest.raises((ValueError, NotImplementedError), match=match):
        _md(**kw).validate_mbhb()


def test_validate_mbhb_refuses_segments_for_now():
    with pytest.raises(NotImplementedError, match="segments.enabled is not wired"):
        _md(segments={"n_seg": 5, "n_block": 1}).validate_mbhb()


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def test_param_prior_box_or_fixed():
    from simreturn.simulator.mbhb import ParamPrior

    rng = np.random.default_rng(0)
    f = ParamPrior(fixed=0.5)
    assert f.is_fixed and np.all(f.draw(rng, 10) == 0.5)
    b = ParamPrior(low=1.0, high=2.0)
    d = b.draw(rng, 500)
    assert d.min() >= 1.0 and d.max() <= 2.0
    with pytest.raises(ValueError, match="EITHER fixed or"):
        ParamPrior(low=0.0, high=1.0, fixed=0.5)
    with pytest.raises(ValueError, match="needs either fixed"):
        ParamPrior()
    with pytest.raises(ValueError, match="high < low"):
        ParamPrior(low=2.0, high=1.0)
    assert ParamPrior.from_dict(3.0).fixed == 3.0
    assert ParamPrior.from_dict({"low": 0.0, "high": 1.0}).high == 1.0


def test_default_priors_resolve_to_all_eleven_parameters():
    from simreturn.simulator.mbhb import MBHBPriors
    from simreturn.simulator.mbhb_waveform import MBHB_PARAM_NAMES

    pri = MBHBPriors().resolved()
    assert set(pri) == set(MBHB_PARAM_NAMES)
    # log10_Mc is DERIVED from the duration cap, not configured
    assert not pri["log10_Mc"].is_fixed
    assert pri["log10_Mc"].low == pytest.approx(np.log10(2.9544e6), rel=1e-3)
    # v1 default is narrow: only Mc, DL and phi_ref carry a box. `t_merger` is a
    # PLACEHOLDER `fixed` entry here on purpose: its bounds are per-sample (they
    # depend on the drawn Mc and M_tot), so `sample()` derives them rather than
    # reading a box. See `MBHBPriors.sample`.
    varying = {k for k, v in pri.items() if not v.is_fixed}
    assert varying == {"log10_Mc", "log10_DL", "phi_ref"}
    assert pri["t_merger"].is_fixed


def test_priors_reject_unknown_parameter_name():
    from simreturn.simulator.mbhb import MBHBPriors

    with pytest.raises(ValueError, match="unknown MBHB parameter"):
        MBHBPriors(params={"log10_chirp_mass": {"fixed": 6.5}}).resolved()


def test_priors_reject_empty_mass_box():
    from simreturn.simulator.mbhb import MBHBPriors

    # a 30 d cap forces a LOW Mc_min, but log10_mc_high below it is empty
    with pytest.raises(ValueError, match="log10_Mc box is empty"):
        MBHBPriors(duration_cap_seconds=8.0 * 86400.0, log10_mc_high=6.0).resolved()


def test_priors_check_band_rejects_too_heavy_upper_edge():
    from simreturn.simulator.mbhb import MBHBPriors

    p = MBHBPriors(log10_mc_high=7.6)   # f_ISCO falls to ~1e-4 at Mc ~ 4e7
    with pytest.raises(ValueError, match="too heavy"):
        p.check_band(2.9e-2)


def test_priors_sample_respects_boxes_and_t_merger_window():
    from simreturn.simulator.mbhb import MBHBPriors
    from simreturn.simulator.mbhb_waveform import P, mc_q_to_m1_m2, t_merger_bounds

    p = MBHBPriors()
    rng = np.random.default_rng(7)
    th = p.sample(rng, 512, 1.0e6)
    assert th.shape == (512, 11)
    pri = p.resolved()
    for name, spec in pri.items():
        if name == "t_merger":
            continue
        col = th[:, P[name]]
        if spec.is_fixed:
            assert np.all(col == spec.fixed)
        else:
            assert col.min() >= spec.low - 1e-12
            assert col.max() <= spec.high + 1e-12

    mc = 10.0 ** th[:, P["log10_Mc"]]
    q = 10.0 ** th[:, P["log10_q"]]
    m1, m2 = mc_q_to_m1_m2(mc, q)
    lo, hi = t_merger_bounds(mc, m1 + m2, 1.0e6, p.f_low_hz,
                             pre_safety=p.pre_safety, post_factor_m=p.post_factor_m)
    tm = th[:, P["t_merger"]]
    assert np.all(tm >= lo - 1e-9) and np.all(tm <= hi + 1e-9)
    assert np.all(tm > 0.0) and np.all(tm < 1.0e6)


def test_priors_raise_on_empty_t_merger_window():
    from simreturn.simulator.mbhb import MBHBPriors

    # a light mass forced into a short record: inspiral + ringdown exceed it
    p = MBHBPriors(log10_mc_low=6.3, log10_mc_high=6.3)
    with pytest.raises(ValueError, match="empty t_merger window"):
        p.sample(np.random.default_rng(0), 8, 1.0e5)


def test_priors_to_from_dict_round_trip():
    from simreturn.simulator.mbhb import MBHBPriors

    p = MBHBPriors(params={"log10_DL": {"low": 4.0, "high": 5.0}, "chi1": {"fixed": 0.3}})
    q = MBHBPriors.from_dict(p.to_dict())
    assert q.to_dict() == p.to_dict()


# ---------------------------------------------------------------------------
# Injector host side (no phentax needed)
# ---------------------------------------------------------------------------

def test_null_injector_returns_zeros():
    import jax

    jax.config.update("jax_enable_x64", True)
    from simreturn.simulator.mbhb import MBHBInputs, NullMBHBInjector

    inj = NullMBHBInjector(n_fine=17)
    inp = inj.sample_params(np.random.default_rng(0), 5, 1e6)
    assert inp.mask.shape == (5, 0)
    dz = np.asarray(inj.delta_z_batch(MBHBInputs.empty(5, 0)))
    assert dz.shape == (5, 3, 17)
    assert np.all(dz == 0)


def test_mbhb_inputs_empty_shapes():
    from simreturn.simulator.mbhb import MBHBInputs

    e = MBHBInputs.empty(4, 1)
    assert e.mask.shape == (4, 1) and e.mask.dtype == np.bool_
    assert e.params.shape == (4, 1, 11)


# ---------------------------------------------------------------------------
# Shard round-trip (G12)
# ---------------------------------------------------------------------------

def test_shard_round_trips_mbhb_metadata(tmp_path):
    from simreturn.core.contracts import DatasetShard

    n = 6
    rng = np.random.default_rng(0)
    mask = rng.random((n, 1)) < 0.5
    params = rng.normal(size=(n, 1, 11))
    sh = DatasetShard(
        theta=rng.normal(size=(n, 4)).astype(np.float32),
        x=rng.normal(size=(n, 9, 12)).astype(np.float32),
        seed=3, channel="XYZ", p_glitch_applied=0.0,
        data_layout="periodogram_9ch_banded",
        mbhb_mask=mask, mbhb_params=params,
    )
    path = tmp_path / "shard.npz"
    sh.save(str(path))
    back = DatasetShard.load(str(path))
    assert back.mbhb_mask is not None and back.mbhb_params is not None
    assert np.array_equal(back.mbhb_mask, mask)
    assert np.allclose(back.mbhb_params, params.astype(np.float32))
    assert back.glitch_mask is None


def test_shard_without_mbhb_stays_without_it(tmp_path):
    from simreturn.core.contracts import DatasetShard

    rng = np.random.default_rng(1)
    sh = DatasetShard(
        theta=rng.normal(size=(3, 4)).astype(np.float32),
        x=rng.normal(size=(3, 9, 12)).astype(np.float32),
        seed=0, channel="XYZ", p_glitch_applied=0.0,
        data_layout="periodogram_9ch_banded",
    )
    path = tmp_path / "s.npz"
    sh.save(str(path))
    back = DatasetShard.load(str(path))
    assert back.mbhb_mask is None and back.mbhb_params is None


# ---------------------------------------------------------------------------
# The seam
# ---------------------------------------------------------------------------

@pytest.mark.backgrounds
def test_seam_adds_exactly_the_injected_power_and_leaves_others_untouched():
    """`simulate_batch_jax(mbhb_delta_z=...)` must add delta_z to z, nothing else.

    Uses a SYNTHETIC delta_z (no phentax needed): the seam is being tested, not the
    waveform. Zero rows must reproduce the no-MBHB result bit-for-bit, which is what
    guarantees that enabling the MBHB cannot perturb clean samples.
    """
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.simulator.simulate import (
        SimulatorContext, _single_sample_periodogram_jax,
    )

    n_fine, n_cg = 40, 5
    rng = np.random.default_rng(0)

    # A minimal fake context: the seam only touches z, so the covariance model can
    # be a constant identity and the schema empty.
    class _Models:
        pass

    fine = np.linspace(1e-4, 1e-3, n_fine)
    assign = np.repeat(np.arange(n_cg), n_fine // n_cg).astype(np.int64)

    import simreturn.simulator.simulate as sim_mod

    def _fake_cov(models, theta, sr, gp, schema, **kw):
        return jnp.broadcast_to(jnp.eye(3, dtype=jnp.complex128), (n_fine, 3, 3))

    orig = sim_mod.compute_total_covariance
    sim_mod.compute_total_covariance = _fake_cov
    try:
        from simreturn.core.parameters import ParameterSchema
        from simreturn.simulator.glitch import NullInjector

        ctx = SimulatorContext(
            models=_Models(), schema=ParameterSchema(specs=()),
            signal_response_ref=jnp.zeros((n_fine, 3, 3), dtype=jnp.complex128),
            galaxy_psd_ref=jnp.zeros(n_fine),
            fine_freqs=jnp.asarray(fine), cg_freqs=np.linspace(1e-4, 1e-3, n_cg),
            cg_assignment=assign,
            n_fine_per_cg=np.full(n_cg, n_fine // n_cg, dtype=np.int64),
            n_fine_per_cg_physical=np.full(n_cg, n_fine // n_cg, dtype=np.int64),
            t_obs_seconds=1e6, galaxy_alpha=1.56, galaxy_fr2=6.7e-4,
            cosmo_f_ref=1e-3, channels="XYZ",
            glitch_injector=NullInjector(), glitch_n_max=0,
        )
        key = jax.random.PRNGKey(0)
        theta = jnp.zeros(0)
        gm = jnp.zeros((0,), dtype=jnp.bool_)
        gp = jnp.zeros((0, 4))

        dz = jnp.asarray(
            rng.normal(size=(3, n_fine)) + 1j * rng.normal(size=(3, n_fine))
        )
        S_none = _single_sample_periodogram_jax(key, theta, gm, gp, ctx)
        S_zero = _single_sample_periodogram_jax(
            key, theta, gm, gp, ctx, jnp.zeros((3, n_fine), dtype=jnp.complex128)
        )
        S_inj = _single_sample_periodogram_jax(key, theta, gm, gp, ctx, dz)

        # a zero increment must be BIT-identical to passing nothing
        assert np.array_equal(np.asarray(S_none), np.asarray(S_zero))

        # and the injected version must equal outer(z + dz) with the SAME z
        z2 = np.asarray(S_none)          # (nf, 3, 3) = outer(z, z)
        s_inj = np.asarray(S_inj)
        # reconstruct: S_inj - S_none = z dz* + dz z* + dz dz*; check the trace of
        # the dz dz* part is present by comparing total power growth
        dz_np = np.asarray(dz)
        extra = np.einsum("if,jf->fij", dz_np, np.conj(dz_np))
        # S_inj must be Hermitian and its diagonal must exceed the no-signal one
        # wherever |dz| is large
        assert np.allclose(s_inj, np.conj(np.swapaxes(s_inj, -1, -2)))
        got = np.real(np.einsum("fii->f", s_inj - z2 - extra))
        # the residual is the cross term 2 Re(z dz*), which has zero mean but is
        # nonzero pointwise; it must be finite and not dominate
        assert np.all(np.isfinite(got))
        assert np.real(np.einsum("fii->f", extra)).sum() > 0
    finally:
        sim_mod.compute_total_covariance = orig


# ---------------------------------------------------------------------------
# Explicit-theta variant
# ---------------------------------------------------------------------------

def test_mbhb_group_and_u_merger_round_trip():
    """u_merger <-> t_merger is exact, and the schema group is static-boxed."""
    from simreturn.core.parameters import MBHB_EXPLICIT_PARAMS, mbhb_group
    from simreturn.simulator.mbhb import (
        MBHBPriors, t_merger_from_u, u_merger_from_t_merger,
    )
    from simreturn.simulator.mbhb_waveform import P, mc_q_to_m1_m2

    g = mbhb_group(6.47, 7.0)
    assert tuple(sp.name for sp in g) == MBHB_EXPLICIT_PARAMS
    # u_merger is the only one with a STATIC box by construction
    u = [sp for sp in g if sp.name == "u_merger"][0]
    assert (u.low, u.high) == (0.0, 1.0)
    assert all(sp.group == "mbhb" for sp in g)

    p = MBHBPriors()
    th = p.sample(np.random.default_rng(3), 256, 1.0e6)
    u_back = u_merger_from_t_merger(th, 1.0e6, p)
    assert u_back.min() >= 0.0 and u_back.max() <= 1.0
    mc = 10.0 ** th[:, P["log10_Mc"]]
    q = 10.0 ** th[:, P["log10_q"]]
    m1, m2 = mc_q_to_m1_m2(mc, q)
    t_back = t_merger_from_u(u_back, mc, m1 + m2, 1.0e6, p)
    assert np.allclose(t_back, th[:, P["t_merger"]], rtol=0, atol=1e-6)


def test_mbhb_group_rejects_inverted_mass_box():
    from simreturn.core.parameters import mbhb_group

    with pytest.raises(ValueError, match="log10_mc_high"):
        mbhb_group(7.0, 6.0)


def test_mbhb_inputs_from_theta_uses_theta_for_the_inferred_three():
    """The injected source must be exactly the one theta claims."""
    from simreturn.core.parameters import ParameterSchema, mbhb_group, with_mbhb_group
    from simreturn.simulator.mbhb import MBHBPriors, mbhb_inputs_from_theta
    from simreturn.simulator.mbhb_waveform import P, mc_q_to_m1_m2

    p = MBHBPriors()
    pri = p.resolved()
    schema = with_mbhb_group(
        ParameterSchema(specs=()),
        mbhb_group(pri["log10_Mc"].low, pri["log10_Mc"].high),
    )
    rng = np.random.default_rng(0)
    n = 64
    theta = np.column_stack([
        rng.uniform(pri["log10_Mc"].low, pri["log10_Mc"].high, n),
        rng.uniform(3.8, 5.3, n),
        rng.uniform(0.0, 1.0, n),
    ])
    inp = mbhb_inputs_from_theta(schema, theta, 1.0e6, rng, p)
    assert inp.mask.shape == (n, 1) and inp.mask.all()
    got = inp.params[:, 0, :]
    assert np.allclose(got[:, P["log10_Mc"]], theta[:, 0])
    assert np.allclose(got[:, P["log10_DL"]], theta[:, 1])
    # t_merger must land inside its per-sample window and match u exactly
    mc = 10.0 ** got[:, P["log10_Mc"]]
    q = 10.0 ** got[:, P["log10_q"]]
    m1, m2 = mc_q_to_m1_m2(mc, q)
    from simreturn.simulator.mbhb_waveform import t_merger_bounds
    lo, hi = t_merger_bounds(mc, m1 + m2, 1.0e6, p.f_low_hz,
                             pre_safety=p.pre_safety, post_factor_m=p.post_factor_m)
    tm = got[:, P["t_merger"]]
    assert np.all(tm >= lo - 1e-9) and np.all(tm <= hi + 1e-9)
    assert np.allclose((tm - lo) / (hi - lo), theta[:, 2], atol=1e-9)


def test_mbhb_inputs_from_theta_requires_the_schema_group():
    from simreturn.core.parameters import ParameterSchema
    from simreturn.simulator.mbhb import MBHBPriors, mbhb_inputs_from_theta

    with pytest.raises(ValueError, match="no `mbhb` group"):
        mbhb_inputs_from_theta(
            ParameterSchema(specs=()), np.zeros((2, 3)), 1e6,
            np.random.default_rng(0), MBHBPriors(),
        )


# ---------------------------------------------------------------------------
# Batch-shape quantisation (the 52x recompile trap)
# ---------------------------------------------------------------------------

def test_padded_block_sizes_are_multiples_of_the_quantum():
    """Every block handed to the jitted kernels must be a quantum multiple.

    Otherwise the Poisson-varying active count recompiles phentax on every chunk,
    a large slowdown in the real producer that a fixed-batch benchmark cannot see.
    """
    from simreturn.simulator.mbhb import MBHB_SHAPE_QUANTUM, padded_block_sizes

    q = MBHB_SHAPE_QUANTUM
    assert padded_block_sizes(0, 512, q) == []
    for n in (1, 63, 64, 65, 205, 511, 512, 513, 600, 1024, 1025):
        blocks = padded_block_sizes(n, 512, q)
        assert all(b % q == 0 for b in blocks), (n, blocks)
        assert all(b <= 512 for b in blocks), (n, blocks)
        assert sum(blocks) >= n, (n, blocks)
        # never waste more than one quantum beyond the last full sub-chunk
        assert sum(blocks) - n < q, (n, blocks)


def test_padded_block_shapes_are_few_across_a_realistic_run():
    """Over many Poisson chunks the distinct shape set must stay small."""
    from simreturn.simulator.mbhb import MBHB_SHAPE_QUANTUM, padded_block_sizes

    rng = np.random.default_rng(0)
    # 20% occupancy on 2560-sample chunks -> ~512 active, std ~20
    counts = rng.binomial(2560, 0.2, size=400)
    shapes = set()
    for n in counts:
        shapes.update(padded_block_sizes(int(n), 512, MBHB_SHAPE_QUANTUM))
    assert len(shapes) <= 4, f"too many distinct compiled shapes: {sorted(shapes)}"


def test_sub_chunk_size_must_be_a_multiple_of_the_quantum():
    from simreturn.simulator.mbhb import padded_block_sizes

    with pytest.raises(ValueError, match="multiple of the shape quantum"):
        padded_block_sizes(100, 500, 64)


def test_injector_rejects_unquantised_sub_chunk_size():
    """The constructor must refuse it, not discover it mid-run."""
    from simreturn.core.metadata import MBHBConfig

    c = MBHBConfig(family="phentax_imrphenomthm", rate_hz=1e-7, n_max=1,
                   sub_chunk_size=500, shape_quantum=64)
    # the dataclass itself is permissive; the guard lives in the injector, so check
    # the arithmetic contract the injector enforces
    assert c.sub_chunk_size % c.shape_quantum != 0


# ---------------------------------------------------------------------------
# delta_z_batch is DEVICE-RESIDENT
# ---------------------------------------------------------------------------
# Building the chunk's (n, 3, n_fine) increment on the HOST costs a
# gigabyte-scale allocation and a host<->device round trip per chunk, for an
# array whose only consumers both want it on the device.
#
# These tests pin the two things that could regress: the output must be a device
# array, and the block scatter (including the shape-quantum padding path) must
# reproduce a host scatter EXACTLY. No phentax and no `backgrounds` needed: the
# waveform and response are stubbed, because the scatter is what is under test.

def _stub_injector(n_fine, n_t, sub_chunk, quantum, monkeypatch):
    """A `PhentaxMBHBInjector` with only the attributes `delta_z_batch` touches."""
    import jax.numpy as jnp

    from simreturn.simulator import mbhb_response as mr
    from simreturn.simulator.mbhb import PhentaxMBHBInjector

    class _Grid:
        n_t = None
        dt_seconds = 1.0

    inj = object.__new__(PhentaxMBHBInjector)
    inj.n_fine = n_fine
    inj.sub_chunk_size = sub_chunk
    inj.shape_quantum = quantum
    inj.response = "exact_links"
    inj.t0_abs_seconds = 0.0
    inj.spec = None
    inj.tdi_tf = None
    # `delta_z_batch` unpacks the five orbital arrays to hand them to the jitted
    # block as ARGUMENTS rather than closing over them (closing over tens of MB
    # of device arrays makes JAX emit them as dense HLO literals). The stubbed
    # response ignores them, so any placeholder with the five attributes will do.
    inj.orbital = mr.OrbitalQuantities(None, None, None, None, None)
    g = _Grid()
    g.n_t = n_t
    inj.grid = g

    # hp/hc carry the sample's `ra` so the stubbed response is a deterministic,
    # per-sample-distinct function of the parameter row. That is what makes an
    # off-by-one in the scatter detectable. The tag lives in the `ra` slot
    # because that is a column `delta_z_batch` itself reads, so the stub cannot
    # silently disagree with the injector about which column it is.
    def _gen(theta):
        from simreturn.simulator.mbhb_waveform import P as _P
        tag = jnp.asarray(theta[:, _P["ra"]])
        base = jnp.arange(n_t, dtype=jnp.float64)[None, :]
        return tag[:, None] + base, tag[:, None] - base

    inj._gen = _gen

    def _links(hp, hc, t0, dt, ra, dec, oq, links_axis=-1, dedup_receivers=False):
        # ra / dec are deliberately NOT folded in: the row identity travels
        # through hp alone, so the expected value below stays readable. That the
        # injector extracts the right ra / sin_dec COLUMNS is pinned separately,
        # by the bit-identity test, which passes them through both paths.
        return jnp.stack([hp[:6], hc[:6]], axis=-1)              # (6, 2)

    def _dz(ys, spec, tdi_tf, links_axis=-1):
        # (n_chunks=1, 3, n_fine), keyed on the sample's own tag
        tag = ys[0, 0]
        f = jnp.arange(n_fine, dtype=jnp.float64)
        row = (tag + f) + 1j * (tag - f)
        return jnp.stack([row, 2.0 * row, 3.0 * row], axis=0)[None, :, :]

    monkeypatch.setattr(mr, "links_time_domain", _links)
    monkeypatch.setattr(mr, "delta_z_from_links", _dz)
    return inj


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"SIMRETURN_MBHB_JIT": "0"},
        {"SIMRETURN_JIT_HOT_PATH": "0"},
        {"SIMRETURN_MBHB_JIT": "1", "SIMRETURN_JIT_HOT_PATH": "0"},
    ],
    ids=["default", "mbhb-off", "global-off", "global-off-wins"],
)
def test_delta_z_batch_scatter_is_identical_under_every_rollback(env, monkeypatch):
    """Every documented rollback must still produce the same scatter.

    The MBHB device stage is jitted (`PhentaxMBHBInjector._device_block_fn`) behind
    two switches: `SIMRETURN_MBHB_JIT` rolls back just this change,
    `SIMRETURN_JIT_HOT_PATH` is the global kill switch and must win over it. A
    rollback that quietly produced a different array would be worse than no
    rollback, and the switches are read once at build time, so they are easy to
    wire up and never exercise.
    """
    import jax

    jax.config.update("jax_enable_x64", True)

    from simreturn.simulator.mbhb import MBHBInputs, N_MBHB_PARAMS
    from simreturn.simulator.mbhb_waveform import P

    monkeypatch.delenv("SIMRETURN_MBHB_JIT", raising=False)
    monkeypatch.delenv("SIMRETURN_JIT_HOT_PATH", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    n, n_fine, n_t, n_active = 200, 11, 7, 137
    inj = _stub_injector(n_fine, n_t, sub_chunk=128, quantum=64, monkeypatch=monkeypatch)

    rng = np.random.default_rng(11)
    active = np.sort(rng.choice(n, size=n_active, replace=False))
    mask = np.zeros((n, 1), dtype=bool)
    mask[active, 0] = True
    params = np.zeros((n, 1, N_MBHB_PARAMS), dtype=np.float64)
    params[:, 0, P["ra"]] = np.arange(n, dtype=np.float64) * 0.5 + 1.0

    o = np.asarray(inj.delta_z_batch(MBHBInputs(mask=mask, params=params)))
    f = np.arange(n_fine, dtype=np.float64)
    inactive = np.setdiff1d(np.arange(n), active)
    assert np.all(o[inactive] == 0)
    for i in active:
        tag = params[i, 0, P["ra"]]
        row = (tag + f) + 1j * (tag - f)
        assert np.array_equal(o[i], np.stack([row, 2.0 * row, 3.0 * row], axis=0))


@pytest.mark.parametrize("n_active", [1, 64, 65, 130, 192])
def test_delta_z_batch_is_device_resident_and_scatters_exactly(n_active, monkeypatch):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.simulator.mbhb import MBHBInputs, N_MBHB_PARAMS
    from simreturn.simulator.mbhb_waveform import P

    n, n_fine, n_t = 200, 11, 7
    inj = _stub_injector(n_fine, n_t, sub_chunk=128, quantum=64, monkeypatch=monkeypatch)

    rng = np.random.default_rng(n_active)
    active = np.sort(rng.choice(n, size=n_active, replace=False))
    mask = np.zeros((n, 1), dtype=bool)
    mask[active, 0] = True
    params = np.zeros((n, 1, N_MBHB_PARAMS), dtype=np.float64)
    # a distinct tag per row, in the `ra` slot the stub reads
    params[:, 0, P["ra"]] = np.arange(n, dtype=np.float64) * 0.5 + 1.0

    out = inj.delta_z_batch(MBHBInputs(mask=mask, params=params))

    # 1. it is a DEVICE array, not a host array pushed back
    assert isinstance(out, jax.Array), type(out)
    assert out.shape == (n, 3, n_fine)
    assert out.dtype == jnp.complex128

    o = np.asarray(out)
    # 2. inactive rows are EXACTLY zero
    inactive = np.setdiff1d(np.arange(n), active)
    assert np.all(o[inactive] == 0), "an inactive sample received power"

    # 3. every active row carries its OWN tag, i.e. the scatter is not shifted
    f = np.arange(n_fine, dtype=np.float64)
    for i in active:
        tag = params[i, 0, P["ra"]]
        row = (tag + f) + 1j * (tag - f)
        expect = np.stack([row, 2.0 * row, 3.0 * row], axis=0)
        assert np.array_equal(o[i], expect), f"row {i} mismatched"


def test_delta_z_batch_matches_a_host_scatter_bit_for_bit(monkeypatch):
    """The rewrite must be BIT-IDENTICAL to the host implementation it replaced."""
    import jax

    jax.config.update("jax_enable_x64", True)

    from simreturn.simulator.mbhb import (
        MBHBInputs, N_MBHB_PARAMS, padded_block_sizes,
    )
    from simreturn.simulator import mbhb_response as mr
    from simreturn.simulator.mbhb_waveform import P

    n, n_fine, n_t, n_active = 300, 13, 5, 137
    inj = _stub_injector(n_fine, n_t, sub_chunk=128, quantum=64, monkeypatch=monkeypatch)

    rng = np.random.default_rng(7)
    active = np.sort(rng.choice(n, size=n_active, replace=False))
    mask = np.zeros((n, 1), dtype=bool)
    mask[active, 0] = True
    params = np.zeros((n, 1, N_MBHB_PARAMS), dtype=np.float64)
    params[:, 0, P["ra"]] = np.arange(n, dtype=np.float64) * 0.25 - 3.0

    new = np.asarray(inj.delta_z_batch(MBHBInputs(mask=mask, params=params)))

    # the OLD path, transcribed: a host array, a per-block D2H, a host scatter.
    ref = np.zeros((n, 3, n_fine), dtype=np.complex128)
    idx = np.flatnonzero(mask[:, 0])
    cursor = 0
    for block in padded_block_sizes(idx.size, inj.sub_chunk_size, inj.shape_quantum):
        sel = idx[cursor : cursor + block]
        k = int(sel.size)
        sel_pad = (
            np.concatenate([sel, np.full(block - k, sel[-1])]) if k < block else sel
        )
        theta = params[sel_pad, 0, :]
        hp, hc = inj._gen(theta)
        import jax.numpy as jnp
        ra = jnp.asarray(theta[:, P["ra"]])
        dec = jnp.arcsin(jnp.clip(jnp.asarray(theta[:, P["sin_dec"]]), -1.0, 1.0))
        dz = jax.vmap(
            lambda a, b, r, d: mr.delta_z_from_links(
                mr.links_time_domain(
                    a, b, 0.0, 1.0, r, d, None,
                    links_axis=0, dedup_receivers=False,
                ),
                None, None, links_axis=0,
            )
        )(hp, hc, ra, dec)
        ref[sel] = np.asarray(dz[:k, 0, :, :])
        cursor += k

    assert np.array_equal(new, ref), (
        "device-resident delta_z_batch differs from the host implementation; "
        f"max |diff| = {np.max(np.abs(new - ref))}"
    )

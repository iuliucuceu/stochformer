"""Post-hoc prior narrowing by simformer interval guidance.

Three layers, and the middle one is the reason this file exists.

1. **The box algebra**: physical -> latent, the widening refusal, and the
   retained prior mass, which for a truncated normal is NOT the width ratio.
2. **The constraint function's CONTRACT with scoresbibm**, checked against the
   real `log_step_fn` / `jax.grad` with no checkpoint:
     * `a` / `b` shaped `(n,)` instead of `(n, 1)` makes `x - a` a 38x38 OUTER
       PRODUCT, and the summed "constraint" is then a different function whose
       gradient is finite and wrong: no error, no NaN, just a wrong force.
       The one silent trap here.
     * `+-inf` off the constrained set is EQUIVALENT to the finite sentinel,
       contrary to a plausible-sounding assumption that it would NaN through the
       zero mask; the sentinel is kept for serialisation and for the sibling
       constraint families, not for this one.
     * the raw gradient on a violated bound is `scale` (1e8 at `sigma_min` =
       1e-4), and the VESDE's `g(t)^2` cancels it to a constant (23.03 for
       sigma in [1e-4, 10]) at every t. That is the number that governs
       stability.
   The all-False mask must also give EXACTLY zero, or the "Euler control" is
   not a control.
3. **End to end** on the tiny tour checkpoint (marked `gpu` for cost, not for
   hardware): the guided draw runs, stays finite, and moves toward the box.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

TINY = "tests/fixtures/tiny_checkpoint/checkpoint_best.pkl"


def _tiny():
    from simreturn.training.checkpoint import load_checkpoint

    if not os.path.exists(TINY):
        pytest.skip(f"{TINY} not present")
    return load_checkpoint(TINY)


# ---------------------------------------------------------------------------
# 1. The box algebra
# ---------------------------------------------------------------------------

def test_box_maps_physical_bounds_into_the_latent_coordinate():
    """The latent bounds must be the sampler's own encoding of the physical
    ones, i.e. `normalize` then z-score, and must bracket the training box."""
    from simreturn.inference.log_prob import _encode_theta_to_latent
    from simreturn.inference.prior_guidance import resolve_narrowed_box

    ckpt = _tiny()
    schema = ckpt.simulation_metadata.schema
    lo, hi = -1.0, 0.5
    box = resolve_narrowed_box(ckpt, {"c_oms_2": [lo, hi]})
    j = schema.index_of("c_oms_2")

    # the same encoder the density / sampler paths use, on the two edges
    ref = np.asarray(_encode_theta_to_latent(
        ckpt, np.stack([box.lo_full, box.hi_full])
    ))
    np.testing.assert_allclose(float(box.a_latent[j, 0]), ref[0, j], rtol=1e-6)
    np.testing.assert_allclose(float(box.b_latent[j, 0]), ref[1, j], rtol=1e-6)
    assert box.a_latent[j, 0] < box.b_latent[j, 0], "the map must stay increasing"
    assert box.constraint_mask[j] and box.constraint_mask.sum() == 1
    # nothing outside the theta block: scoresbibm removes constrained nodes from
    # the condition mask, so a data node there would UNPIN the observation
    assert not box.constraint_mask[box.theta_dim:].any()


def test_box_refuses_a_widening():
    from simreturn.inference.prior_guidance import resolve_narrowed_box

    ckpt = _tiny()
    with pytest.raises(ValueError, match="not inside the TRAINING prior"):
        resolve_narrowed_box(ckpt, {"c_oms_0": [-5.0, 5.0]})
    with pytest.raises(ValueError, match="not a parameter"):
        resolve_narrowed_box(ckpt, {"not_a_param": [0.0, 1.0]})
    with pytest.raises(ValueError, match="lo < hi"):
        resolve_narrowed_box(ckpt, {"c_oms_0": [1.0, -1.0]})
    with pytest.raises(ValueError, match="not a prior change"):
        resolve_narrowed_box(ckpt, {})


def test_retained_mass_for_a_truncated_normal_is_not_the_width_ratio():
    """THE POINT THAT MISLEADS. A per-link contrast prior N(0, 0.3646) truncated
    at +-1.823, i.e. at 5 sigma: HALVING that width leaves 98.8% of the prior
    mass and narrows essentially nothing, while halving a uniform spline
    coefficient leaves exactly 50%. `prior_acceptance` has to reflect
    that, or the predicted rejection rate is wrong by orders of magnitude."""
    from simreturn.core.parameters import ParameterSpec
    from simreturn.inference.prior_guidance import _retained_prior_mass

    uni = ParameterSpec(name="c", group="g", low=-2.0, high=2.0, prior="uniform")
    assert _retained_prior_mass(uni, -1.0, 1.0) == pytest.approx(0.5)

    nor = ParameterSpec(
        name="u", group="g", low=-1.8232156, high=1.8232156, prior="normal",
        loc=0.0, scale=0.36464311,
    )
    half = _retained_prior_mass(nor, -0.9116078, 0.9116078)
    assert half == pytest.approx(0.9876, abs=1e-3), half
    # a box that actually narrows a 5-sigma-truncated Gaussian is a ~1-sigma one
    assert _retained_prior_mass(nor, -0.36464311, 0.36464311) == pytest.approx(
        0.6827, abs=1e-3
    )


def test_prior_acceptance_is_the_product():
    from simreturn.inference.prior_guidance import resolve_narrowed_box

    ckpt = _tiny()
    lo, hi = -1.1512925, 1.1512925          # half of the spline box
    box = resolve_narrowed_box(
        ckpt, {n: [lo, hi] for n in ("c_oms_0", "c_oms_1", "c_tm_0")}
    )
    assert box.prior_acceptance == pytest.approx(0.5 ** 3, rel=1e-3)
    assert box.names == ("c_oms_0", "c_oms_1", "c_tm_0")
    assert "prior-only acceptance" in box.describe()


def test_inside_tests_every_parameter_not_only_the_narrowed_ones():
    """A draw the network put outside its own TRAINING prior must be rejected
    too: that is part of what "the exact truncated posterior" means, and
    railing posteriors do produce such draws."""
    from simreturn.inference.prior_guidance import resolve_narrowed_box

    ckpt = _tiny()
    schema = ckpt.simulation_metadata.schema
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-1.0, 1.0]})
    lo, hi = schema.prior_low_high()
    good = 0.5 * (lo + hi)
    bad_untouched = good.copy()
    bad_untouched[schema.index_of("log_Agal")] = float(hi[0]) + 1.0
    bad_narrowed = good.copy()
    bad_narrowed[schema.index_of("c_oms_0")] = 2.0
    got = box.inside(np.stack([good, bad_untouched, bad_narrowed]))
    assert list(got) == [True, False, False]


# ---------------------------------------------------------------------------
# 2. The constraint's contract with scoresbibm (no checkpoint)
# ---------------------------------------------------------------------------

def _log_step(x, a, b, mask, scale=3.0):
    """scoresbibm's own `log_step_fn`, called exactly as `generalized_guidance`
    calls it (a `(n,)` Tweedie point, `scaling_fn` collapsed to a constant)."""
    from scoresbibm.methods.guidance import log_step_fn

    return log_step_fn(
        x, 0.5, constraint_mask=mask, x_o=None, a=a, b=b,
        scaling_fn=lambda t: scale,
    )


def test_bounds_must_be_column_shaped_or_the_force_is_an_outer_product():
    """`log_step_fn` reshapes `x` to `(n, 1)`. A `(n,)` bound then broadcasts to
    `(n, n)` and the sum is a DIFFERENT function whose gradient is finite and
    wrong: the worst possible failure mode, because nothing raises."""
    import jax
    import jax.numpy as jnp

    n = 6
    x = jnp.asarray(np.linspace(-2.0, 2.0, n))
    mask = jnp.asarray(np.ones(n, dtype=bool))
    a_col = jnp.asarray(np.full((n, 1), -1.0))
    b_col = jnp.asarray(np.full((n, 1), 1.0))
    a_flat, b_flat = a_col.reshape(-1), b_col.reshape(-1)

    g_col = jax.grad(lambda z: _log_step(z, a_col, b_col, mask))(x)
    g_flat = jax.grad(lambda z: _log_step(z, a_flat, b_flat, mask))(x)
    assert g_col.shape == (n,) and g_flat.shape == (n,)
    # both finite, and DIFFERENT: this is why the shape is asserted in the code
    assert np.all(np.isfinite(g_col)) and np.all(np.isfinite(g_flat))
    assert not np.allclose(g_col, g_flat), (
        "if these agreed the shape trap would be harmless and the (n, 1) "
        "requirement could be dropped"
    )
    # the column form is the correct one: the force points INTO [a, b]
    assert g_col[0] > 0 and g_col[-1] < 0
    assert abs(float(g_col[n // 2])) < abs(float(g_col[0]))


def test_our_box_produces_column_shaped_bounds():
    from simreturn.inference.prior_guidance import resolve_narrowed_box

    ckpt = _tiny()
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-1.0, 1.0]})
    assert box.a_latent.shape == (box.n_nodes, 1)
    assert box.b_latent.shape == (box.n_nodes, 1)


@pytest.mark.parametrize("x_at", [0.0, 5.0, -5.0])
@pytest.mark.parametrize("scale", [3.0, 1.0e8])
def test_a_finite_sentinel_is_equivalent_to_infinity(scale, x_at):
    """Pinned, because it corrects the reason the sentinel exists.

    `+-inf` off the constrained set is NOT a NaN hazard through `log_step_fn`:
    `jax.nn.log_sigmoid` is stable at `+inf` and the masked rows come out
    exactly 0 rather than `0 * inf`, so the two forms agree bit for bit, at
    `scale` 3 and at 1e8 (= `1/sigma_min^2` for `sigma_min = 1e-4`), inside the
    box and far outside it.

    The finite value is kept for reasons that are NOT about this function:
    `a_latent` is serialised, printed and reduced over, and the sibling
    `get_constraint_fn` families (`linear`, `polytope`) are not
    log-sigmoid-based. This test pins the equivalence so that if a future JAX
    changes it, the claim in the module docstring fails rather than rots.
    """
    import jax
    import jax.numpy as jnp

    from simreturn.inference.prior_guidance import _SENTINEL

    n = 4
    x = jnp.full((n,), float(x_at))
    mask = jnp.asarray(np.array([True, False, False, False]))
    a_inf = jnp.asarray(np.array([[-1.0], [-np.inf], [-np.inf], [-np.inf]]))
    b_inf = jnp.asarray(np.array([[1.0], [np.inf], [np.inf], [np.inf]]))
    a_fin = jnp.asarray(np.where(np.isfinite(a_inf), a_inf, -_SENTINEL))
    b_fin = jnp.asarray(np.where(np.isfinite(b_inf), b_inf, +_SENTINEL))

    v_inf = float(_log_step(x, a_inf, b_inf, mask, scale))
    v_fin = float(_log_step(x, a_fin, b_fin, mask, scale))
    g_inf = np.asarray(jax.grad(lambda z: _log_step(z, a_inf, b_inf, mask, scale))(x))
    g_fin = np.asarray(jax.grad(lambda z: _log_step(z, a_fin, b_fin, mask, scale))(x))

    assert np.isfinite(v_inf) and np.isfinite(v_fin) and v_inf == v_fin
    assert np.all(np.isfinite(g_inf)) and np.all(np.isfinite(g_fin))
    np.testing.assert_array_equal(g_inf, g_fin)
    # unconstrained rows contribute EXACTLY nothing, either way
    assert np.all(g_fin[1:] == 0.0)


def test_the_raw_constraint_gradient_is_scale_and_the_vesde_cancels_it():
    """THE FORCE-MAGNITUDE FACT, because 1e8 looks alarming and is not.

    On a violated bound the constraint gradient IS `scale`, so at
    `sigma_min = 1e-4`, `scaling_fn(T_min) = 1/sigma_min^2 = 1e8`, it is 1e8
    latent units. The
    reverse drift then multiplies it by
    `g(t)^2 = 2 sigma(t)^2 log(sigma_max/sigma_min)`, and since
    `scale = 1/sigma(t)^2` the product is the CONSTANT
    `2 log(sigma_max/sigma_min)` at every t. That constant, not the gradient, is
    the per-unit-time displacement, and it is why `default_scaling_fn_bias`
    stays 0 on a VESDE.
    """
    import jax
    import jax.numpy as jnp

    n = 2
    mask = jnp.asarray(np.ones(n, dtype=bool))
    lo, hi, at = -1.0, 1.0, 5.0
    a = jnp.asarray(np.full((n, 1), lo))
    b = jnp.asarray(np.full((n, 1), hi))
    sigma_min, sigma_max = 1e-4, 10.0
    const = 2.0 * np.log(sigma_max / sigma_min)          # the VESDE constant

    def sig(u):
        # overflow-safe: at scale = 1e8 the arguments reach +-6e8
        return np.where(u >= 0.0, 1.0 / (1.0 + np.exp(-np.abs(u))),
                        np.exp(-np.abs(u)) / (1.0 + np.exp(-np.abs(u))))

    for sigma in (sigma_min, 1e-2, 1.0):
        scale = 1.0 / sigma ** 2
        x = jnp.full((n,), at)                           # above the upper bound
        g = np.asarray(jax.grad(lambda z: _log_step(z, a, b, mask, scale))(x))
        # d/dx [log_sig(s(x-a)) + log_sig(s(b-x))]
        #     = s * sigmoid(-s(x-a)) - s * sigmoid(s(x-b))
        # The exact form, not the saturated limit: the sigmoid only saturates
        # once `scale * margin >> 1`, and at scale = 1 with margin 4 it is
        # 0.9795 of `scale`, which is why the assertion is the formula.
        exact = scale * (sig(-scale * (at - lo)) - sig(scale * (at - hi)))
        np.testing.assert_allclose(g, exact, rtol=1e-4)
        # SATURATED (which is the operating regime: scale >= 1e4 over almost the
        # whole schedule), the magnitude IS `scale`, and `g(t)^2 * scale` is the
        # constant, at every t, which is the stability statement
        if scale >= 1e4:
            np.testing.assert_allclose(abs(g[0]), scale, rtol=1e-6)
            g_sq = 2.0 * sigma ** 2 * np.log(sigma_max / sigma_min)
            np.testing.assert_allclose(g_sq * abs(g[0]), const, rtol=1e-6)
    # ... and that constant is 23.03 for (sigma_min, sigma_max) = (1e-4, 10),
    # i.e. 0.115 latent units per step at num_steps = 200, against a prior
    # half-width of ~1.7
    assert const == pytest.approx(23.03, abs=0.01)


def test_an_all_false_mask_gives_exactly_zero_force():
    """This is what makes `euler_control` a CONTROL rather than an approximation
    of one: the same discrete map with the force switched off, not weakened."""
    import jax
    import jax.numpy as jnp

    from simreturn.inference.prior_guidance import resolve_narrowed_box

    ckpt = _tiny()
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-0.5, 0.5], "c_tm_0": [-0.5, 0.5]})
    n = box.n_nodes
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=n))
    a, b = jnp.asarray(box.a_latent), jnp.asarray(box.b_latent)

    off = jnp.asarray(np.zeros(n, dtype=bool))
    g_off = np.asarray(jax.grad(lambda z: _log_step(z, a, b, off))(x))
    assert np.all(g_off == 0.0), "must be EXACTLY zero, not merely small"

    on = jnp.asarray(box.constraint_mask)
    g_on = np.asarray(jax.grad(lambda z: _log_step(z, a, b, on))(x))
    assert np.all(np.isfinite(g_on))
    # ... and the force lives only on the narrowed coordinates
    free = np.ones(n, dtype=bool)
    free[list(box.idx)] = False
    assert np.all(g_on[free] == 0.0)


def test_guidance_kwargs_shape_and_switch():
    from simreturn.inference.prior_guidance import _guidance_kwargs, resolve_narrowed_box

    ckpt = _tiny()
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-0.5, 0.5]})
    on = _guidance_kwargs(box, guided=True, scaling_bias=0.0)
    off = _guidance_kwargs(box, guided=False, scaling_bias=0.0)
    assert on["constraint_name"] == "interval"
    assert bool(np.asarray(on["constraint_mask"]).any())
    assert not bool(np.asarray(off["constraint_mask"]).any())
    # the BOUNDS are identical between the two: only the mask switches, so the
    # control differs from the guided run in the force and in nothing else
    for k in ("a", "b"):
        np.testing.assert_array_equal(
            np.asarray(on["constraint_kwargs"][k]),
            np.asarray(off["constraint_kwargs"][k]),
        )
        assert np.asarray(on["constraint_kwargs"][k]).shape == (box.n_nodes, 1)


# ---------------------------------------------------------------------------
# The rejection baseline
# ---------------------------------------------------------------------------

def test_rejection_baseline_accounting():
    from simreturn.inference.prior_guidance import rejection_baseline, resolve_narrowed_box

    ckpt = _tiny()
    schema = ckpt.simulation_metadata.schema
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-1.0, 1.0]})
    lo, hi = schema.prior_low_high()
    j = schema.index_of("c_oms_0")
    th = np.tile(0.5 * (lo + hi), (10, 1))
    th[:4, j] = 2.0                                   # outside the narrowed box
    rej = rejection_baseline(th, box)
    assert rej["n_total"] == 10 and rej["n_kept"] == 6
    assert rej["acceptance"] == pytest.approx(0.6)
    assert rej["mc_rel_error"] == pytest.approx(1.0 / np.sqrt(6))
    assert rej["per_param_acceptance"]["c_oms_0"] == pytest.approx(0.6)
    assert rej["theta"].shape == (6, schema.theta_dim)


def test_rejection_reports_infinite_error_when_nothing_survives():
    """A zero-acceptance box must not silently report a finite Monte Carlo
    error: at that point the exact baseline does not exist and the acceptance
    rate IS the result."""
    from simreturn.inference.prior_guidance import rejection_baseline, resolve_narrowed_box

    ckpt = _tiny()
    schema = ckpt.simulation_metadata.schema
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-0.01, 0.01]})
    lo, hi = schema.prior_low_high()
    th = np.tile(0.5 * (lo + hi), (5, 1))
    th[:, schema.index_of("c_oms_0")] = 2.0
    rej = rejection_baseline(th, box)
    assert rej["n_kept"] == 0 and rej["acceptance"] == 0.0
    assert not np.isfinite(rej["mc_rel_error"])


def test_comparison_refuses_a_starved_c2st():
    """A C2ST between 2000 guided draws and 12 surviving rejection draws is a
    statement about 12 draws, and its null is wider than any difference it could
    resolve. Refuse with a reason rather than report a meaningless z."""
    from simreturn.inference.prior_guidance import compare_draw_sets, resolve_narrowed_box

    ckpt = _tiny()
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [-1.0, 1.0]})
    d = int(ckpt.simulation_metadata.schema.theta_dim)
    rng = np.random.default_rng(0)
    rep = {
        "guided": rng.normal(size=(200, d)),
        "rejection_theta": rng.normal(size=(12, d)),
        "euler_control": rng.normal(size=(200, d)),
        "production": rng.normal(size=(200, d)),
    }
    out = compare_draw_sets(rep, box, min_n=64)
    assert out["guided_vs_rejection"]["skipped"] is True
    assert "min_n" in out["guided_vs_rejection"]["reason"]
    assert out["control_vs_production"]["skipped"] is False
    assert "c2st" in out["control_vs_production"]


def test_resampling_steps_reaches_the_guidance_path():
    """`model.sample` reads `resampling_steps` out of `**kwargs`. If
    `_resolve_sampler_runtime` forwarded it only for "repaint", a guided draw
    would silently run at models.py's own default of 0, while the resampling
    loop is most of the guided path's cost (the simformer tutorial uses 5).
    Configs with `method` "sde" are unaffected: the branch does not fire."""
    from simreturn.inference.sampling import _resolve_sampler_runtime

    ckpt = _tiny()
    for method, expect in (
        ("generalized_guidance", True), ("repaint", True),
        ("sde", False), ("ode", False),
    ):
        *_, merged = _resolve_sampler_runtime(ckpt, method, None, None, 5, {})
        assert ("resampling_steps" in merged) is expect, method
        if expect:
            assert merged["resampling_steps"] == 5
    # and the plain path stays untouched, which is the compatibility claim
    *_, merged = _resolve_sampler_runtime(ckpt, None, None, None, None, {})
    assert "resampling_steps" not in merged


def test_guided_path_does_not_inherit_the_production_batch_size():
    """The guided path vmaps the whole joint vector with NO embedder cache, so
    the checkpoint's `SamplerConfig.batch_size` (tuned for the cached `sdeint`
    path) is the wrong memory profile to inherit, on any device. The fallback
    number itself is a conservative guess, not a GPU measurement; what this pins
    is only that the inheritance does not happen silently."""
    from simreturn.inference.prior_guidance import DEFAULT_GUIDANCE_BATCH

    ckpt = _tiny()
    seen: dict = {}

    import simreturn.inference.prior_guidance as pg

    real = pg.sample_posterior if hasattr(pg, "sample_posterior") else None
    assert real is None, "sample_posterior is imported lazily; update this test"

    # patch the lazily-imported symbol at its source
    import simreturn.inference.sampling as sampling

    orig = sampling.sample_posterior

    def spy(*a, **kw):
        seen.update(kw)
        raise RuntimeError("stop before sampling")

    sampling.sample_posterior = spy
    try:
        box = pg.resolve_narrowed_box(ckpt, {"c_oms_0": [-1.0, 1.0]})
        for passed, expect in ((None, DEFAULT_GUIDANCE_BATCH), (8, 8)):
            seen.clear()
            with pytest.raises(RuntimeError, match="stop before sampling"):
                pg.guided_samples(
                    ckpt, np.zeros(1), box, 4, sampling_batch_size=passed,
                )
            assert seen["sampling_batch_size"] == expect
    finally:
        sampling.sample_posterior = orig


def test_guidance_refuses_a_non_dsm_checkpoint():
    """`generalized_guidance` adds `grad log constraint` TO THE SCORE. An FM
    checkpoint's network emits a velocity, so the sum would be meaningless
    rather than merely approximate, and silently so. DSM checkpoints only."""
    from dataclasses import replace

    from simreturn.inference.prior_guidance import _require_score_sde

    ckpt = _tiny()
    _require_score_sde(ckpt)                     # the DSM tour ckpt is fine
    tcfg = dict(ckpt.training_config or {})
    tcfg.update({"objective": "fm", "sampler": {"kind": "velocity_ode"}})
    with pytest.raises(ValueError, match="score-SDE"):
        _require_score_sde(replace(ckpt, training_config=tcfg))


def test_box_yaml_round_trip(tmp_path):
    from simreturn.inference.prior_guidance import load_box_yaml

    p = tmp_path / "box.yaml"
    p.write_text(
        "narrow:\n  c_oms_0: [-1.0, 1.0]\n  c_tm_0: [-0.5, 0.5]\n"
        "note: a calibration bound\n"
    )
    doc = load_box_yaml(p, ckpt=_tiny())
    assert doc["narrow"] == {"c_oms_0": [-1.0, 1.0], "c_tm_0": [-0.5, 0.5]}
    assert doc["meta"]["note"] == "a calibration bound"

    # a bare mapping is accepted too
    q = tmp_path / "bare.yaml"
    q.write_text("c_oms_0: [-1.0, 1.0]\n")
    assert load_box_yaml(q)["narrow"] == {"c_oms_0": [-1.0, 1.0]}

    # and a typo fails at LOAD time when a checkpoint is given, not hours later
    r = tmp_path / "bad.yaml"
    r.write_text("narrow:\n  c_oms_99: [-1.0, 1.0]\n")
    with pytest.raises(ValueError, match="not a parameter"):
        load_box_yaml(r, ckpt=_tiny())


# ---------------------------------------------------------------------------
# 3. End to end
# ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_guided_and_control_draws_run_and_the_force_points_inward():
    """The full scoresbibm guidance path on a real checkpoint: finite draws of
    the right shape, an exactly-unforced control, and a guided cloud that has
    moved TOWARD the box on the narrowed coordinate.

    Marked `gpu` for COST, not hardware: `1 + 2r` network evaluations per step
    with no data-embedder cache. Kept deliberately tiny (16 draws, 12 steps,
    r = 1) so it measures the plumbing, not the sampler's accuracy; at 12
    steps the draws are not a posterior and must not be asserted against one.
    """
    from simreturn.inference.prior_guidance import (
        guided_samples,
        resolve_narrowed_box,
    )

    ckpt = _tiny()
    schema = ckpt.simulation_metadata.schema
    n_cg = int(ckpt.simulation_metadata.freq.n_cg)
    # The X-channel path gates `x_obs` to the RAW log10-PSD range [-50, -25], so
    # a synthetic O(1) array is refused at the API boundary (correctly). Build
    # the observation off the run's own reference spectrum instead: the point
    # here is the guidance plumbing, not which observation it runs on.
    ref = getattr(ckpt, "ref_log_psd", None)
    if ref is None:
        pytest.skip("tiny checkpoint carries no ref_log_psd to build an obs from")
    rng = np.random.default_rng(0)
    x_obs = (
        np.asarray(ref, dtype=np.float64).reshape(-1)[:n_cg]
        + 0.1 * rng.normal(size=n_cg)
    ).astype(np.float32)

    j = schema.index_of("c_oms_0")
    lo, hi = float(schema.specs[j].low), float(schema.specs[j].high)
    # a HARD one-sided narrowing, so a shift is unambiguous at 16 draws
    box = resolve_narrowed_box(ckpt, {"c_oms_0": [lo, lo + 0.15 * (hi - lo)]})

    kw = dict(num_steps=12, resampling_steps=1, sampling_batch_size=16)
    ctrl = guided_samples(ckpt, x_obs, box, 16, guided=False, **kw).theta
    guid = guided_samples(ckpt, x_obs, box, 16, guided=True, **kw).theta

    for name, th in (("control", ctrl), ("guided", guid)):
        th = np.asarray(th)
        assert th.shape == (16, schema.theta_dim), f"{name}: {th.shape}"
        assert np.all(np.isfinite(th)), f"{name} has non-finite draws"

    assert np.mean(guid[:, j]) < np.mean(ctrl[:, j]), (
        "guidance toward the LOWER 15% of the box must move the mean down; "
        f"got guided {np.mean(guid[:, j]):.4f} vs control {np.mean(ctrl[:, j]):.4f}"
    )
    # the untouched coordinates must not be dragged along at O(1)
    others = [k for k in range(schema.theta_dim) if k != j]
    drift = np.abs(guid[:, others].mean(0) - ctrl[:, others].mean(0))
    scale = np.maximum(ctrl[:, others].std(0), 1e-12)
    assert np.max(drift / scale) < 5.0, dict(zip(
        [schema.names[k] for k in others], (drift / scale).round(3)
    ))

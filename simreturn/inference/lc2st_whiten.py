"""PAUSED (2026-11-06): L-C2ST v2, out of the paper since 2026-10-09 (localised SBC
replaced it); last used by pass 1 on runs 55-62 and 68-75 (2026-09-23); known issues:
design A reuses design B's whitened class-Q draws, so only its null is analytic (it
is not L-C2ST-NF); the `corr` control rung is a no-op in whitened base space; resume:
pass 2 is built and was never submitted (cluster/submit_lc2st2_test.sh). See
DEPRECATED.md.

The inverse probability-flow map `T_x^{-1}`, batched over observations.

This is the one piece of genuinely new numerics in L-C2ST v2; everything else
reuses code that already existed.

WHAT IT IS FOR
--------------
`T_x` is the PF-ODE map from the base Gaussian to `q(theta|x)`, so `T_x^{-1}` is a
CONDITIONAL WHITENING: under H0 the images of both L-C2ST classes are base-
Gaussian, independent of x. Testing there is a reparametrisation, not a
compression, so unlike the `s(x)` side it costs no information and removes the
x-dependence of the function the classifier has to represent.

Design B (the test) pushes BOTH classes through the SAME `T_x^{-1}`. Under H0
`theta_true` and `theta'_q` are iid from the same conditional given x, so their
images are iid from the same law WHATEVER the map does: integrator error, the
`sigma_min` terminal blur, f32 and the SDE-vs-ODE mismatch cost POWER ONLY, never
type I error. That is why design B is the test and design A (whose analytic null
holds only for an exact map) is only a falsification probe.

WHY IT IS NEW CODE
------------------
`guided_flow._make_field` already builds this field for both families, with the
two grid-direction conventions resolved and the per-family base Gaussian in
`_GuidedCtx`. But it CLOSES OVER the observation (`ctx.base_full`), so it cannot
be vmapped over observations, and `_scan_one` carries an exact per-step `jacfwd`
log-det that costs ~theta_dim x the map and that we do not need. So: the same
field with `base_full` as an ARGUMENT, map only.

GRID CONVENTION (inherited from `guided_flow`, not re-derived)
--------------------------------------------------------------
The step is `z_next = z + eta * u`, `eta = t - t_next`, for both families:

  * FM `stochastic_interpolant`: forward grid ASCENDS `T_min -> T_max`
    (noise -> data), and `u` is the NEGATED network velocity, so the composed
    Heun step is term-for-term `sampling._velocity_ode_sample`'s update.
  * DSM `vp_equiv` VESDE: forward grid DESCENDS `T_max -> T_min`, and
    `u = 0.5 g^2(t) s_phi(z, t)` with `t` the VESDE FORWARD time (scoresbibm
    applies its own `T_max - t` flip before calling the score, so passing `t`
    straight through is correct here).

The inverse is the same integrator on the REVERSED grid. Reverse Heun is not the
exact inverse of forward Heun, which is what the round-trip gate measures.

THE BASE GAUSSIAN DIFFERS BY FAMILY, so it is read and never assumed:

  * FM: `N(0, source_std^2 I)` with `source_std = 1`.
  * DSM VESDE (`sigma_max = 10`): `N(mean_end[node], std_end[node])`, the exact
    per-node stats `scoresbibm._sample` initialises `x_T` from. They are
    `mean_end = 0` and `std_end = sigma_max` exactly, because
    `_build_scoresbibm_model` seeds the SDE with a dummy zeros array so `p0`
    contributes no variance (it is NOT `sqrt(Var_data + sigma_max^2) = 10.05`,
    which is what probjax's `marginal_variance` would give on data-seeded p0).

Getting that wrong survives design B (a fixed affine map applied to both classes)
but destroys design A and the map audit.

JIT
---
Every per-call quantity is an ARGUMENT and the compiled program is cached on the
static shape spec. Nothing that varies per call may close over a jitted function:
each new closure is a fresh compile. Here the cache key is `_WhitenSpec`
(direction, steps, integrator, n_draws, obs_chunk), so one compile serves every
chunk of every observation, and the observation chunk is PADDED to `obs_chunk` to
keep a single shape.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..core.contracts import ModelCheckpoint


Direction = Literal["inverse", "forward"]


@dataclass(frozen=True)
class _WhitenSpec:
    """Hashable compile-cache key. No arrays, by construction."""

    direction: str
    steps: int
    sampler_map: str
    n_draws: int
    obs_chunk: int


@dataclass(frozen=True)
class _TweedieSpec:
    """Hashable compile-cache key for the one-forward posterior mean."""

    n_eps: int
    obs_chunk: int


# ---------------------------------------------------------------------------
# context: the observation-INDEPENDENT half of the field
# ---------------------------------------------------------------------------

class _WhitenCtx:
    """Network, masks, z-score vectors, time grid and base Gaussian.

    Deliberately assembled from the SAME helpers the production samplers use, so
    the discrete map here is the production map:

      * FM: `sampling._FMSamplerCtx`, exactly as `_velocity_ode_sample_batched`
        uses it (built on a placeholder all-zeros observation, whose
        `cond_full_z` is ignored and rebuilt per observation inside the vmap).
      * DSM: `sampling._build_scoresbibm_model` with NO `cache_x_obs_pp` (that
        argument bakes one observation's embedding into the closure, which is
        precisely wrong when the observation is the vmapped axis), and its
        `marginal_end_mean/std` for the base Gaussian.
    """

    def __init__(self, ckpt: ModelCheckpoint, *, steps: int | None = None):
        import jax.numpy as jnp

        from .log_prob import _full_node_id
        from .sampling import (
            _build_scoresbibm_model,
            _data_dim_from_layout,
            _effective_sampler_kind,
            _FMSamplerCtx,
            _resolve_sampler_runtime,
        )

        # EMA SWAP, and it is load-bearing. `sample_posterior` and
        # `sample_posterior_batched` both replace `params` by `ema_params`
        # (`inference_checkpoint`) when the run set `use_ema_for_sampling`, so a
        # sweep of such a run cached draws from the EMA weights. Whitening them
        # with the raw weights would apply a map from a DIFFERENT NETWORK: design
        # B would stay valid (the map is still deterministic and applied to both
        # classes) but it would lose most of its power, and the map audit would
        # measure the raw-vs-EMA gap while reporting it as integrator error.
        from .sampling import inference_checkpoint

        self.used_ema = bool(
            ((getattr(ckpt, "training_config", None) or {}).get(
                "use_ema_for_sampling", False))
            and getattr(ckpt, "ema_params", None) is not None
        )
        ckpt = inference_checkpoint(ckpt)

        self.ckpt = ckpt
        self.kind = _effective_sampler_kind(ckpt)
        if self.kind not in ("velocity_ode", "score_sde"):
            raise NotImplementedError(
                f"lc2st_whiten supports DSM (score_sde) and fm_velocity "
                f"(velocity_ode) checkpoints; got resolved sampler kind "
                f"{self.kind!r}. The dual eps(t)-SDE path is a stochastic sampler "
                "with its own noise bookkeeping and no arm of the paper ladder "
                "uses it (runs 55-75 are all `dsm` or `fm_velocity`)."
            )

        schema = ckpt.simulation_metadata.schema
        self.theta_dim = int(schema.theta_dim)
        self.n_data = int(_data_dim_from_layout(ckpt))
        node_id = np.asarray(_full_node_id(ckpt))
        self.total = int(node_id.shape[0])
        self.node_id_j = jnp.asarray(node_id)
        cond = np.concatenate(
            [np.zeros(self.theta_dim, dtype=bool), np.ones(self.n_data, dtype=bool)])
        self.cond = cond
        self.cond_j = jnp.asarray(cond)
        self.free_j = ~self.cond_j

        _, resolved_steps, _, _, _ = _resolve_sampler_runtime(
            ckpt, None, steps, None, None, {})
        self.steps = int(resolved_steps)

        if self.kind == "velocity_ode":
            self.fm = _FMSamplerCtx(
                ckpt, node_id, np.zeros(self.n_data, dtype=np.float32), cond,
                cache_data_embedding=False,
            )
            self.T_min, self.T_max = float(self.fm.T_min), float(self.fm.T_max)
            self.base_mean = np.zeros(self.theta_dim, dtype=np.float64)
            self.base_std = np.full(
                self.theta_dim, float(self.fm.source_std), dtype=np.float64)
            self.mean_1d = self.fm.mean_1d
            self.std_1d = self.fm.std_1d
            self._zid = self.fm._zid
            self.model = None
        else:
            model, node_id_m, T_min, T_max = _build_scoresbibm_model(ckpt)
            if not np.array_equal(np.asarray(node_id_m), node_id):
                raise RuntimeError(
                    "node_id from _build_scoresbibm_model disagrees with "
                    "log_prob._full_node_id; the z-score lookup would be wrong."
                )
            self.model = model
            self.T_min, self.T_max = float(T_min), float(T_max)
            dmd = ckpt.diffusion_metadata
            if str(dmd.sde_name).lower() != "vesde":
                raise NotImplementedError(
                    f"lc2st_whiten's score branch is VESDE only; got "
                    f"sde_name={dmd.sde_name!r}."
                )
            self.sigma_min = float(dmd.sigma_min if dmd.sigma_min is not None else 0.01)
            self.sigma_max = float(dmd.sigma_max if dmd.sigma_max is not None else 10.0)
            # The SAME per-node base stats `scoresbibm._sample` initialises x_T
            # from, which is the only thing that matters for consistency.
            #
            # This is EXACTLY sigma_max (10.0), not sqrt(Var_data + sigma_max^2)
            # (10.0499). probjax's `VESDE.marginal_variance` does add
            # `p0.variance`, but `_build_scoresbibm_model` initialises the SDE on
            # a DUMMY `jnp.zeros((2, total_vars, 1))` array, so
            # `p0 = Empirical(zeros)` has zero variance and zero mean. The
            # production sampler draws x_T from these same stats, so the map and
            # the sampler agree and this is not a defect here.
            #
            # It does mean the PF-ODE's base is N(0, sigma_max^2) while the true
            # VESDE marginal at T_max has variance Var(theta) + sigma_max^2, a
            # ~0.5% std mismatch in z-scored units. That is a property of q AS
            # DEPLOYED, not of this map: design B applies the same map to both
            # classes and is immune to it; design A is not.
            nid = np.asarray(node_id)[: self.theta_dim]
            self.base_mean = np.asarray(
                np.asarray(model.marginal_end_mean)[nid], dtype=np.float64)
            self.base_std = np.asarray(
                np.asarray(model.marginal_end_std)[nid], dtype=np.float64)
            z = ckpt.z_score
            self.mean_1d = jnp.asarray(np.asarray(z.mean).reshape(-1))
            self.std_1d = jnp.maximum(
                jnp.asarray(np.asarray(z.std).reshape(-1)),
                float(getattr(z, "min_std", 0.0) or 0.0))
            n_bands = int(self.mean_1d.shape[0]) - self.theta_dim

            def _zid(nid_sub):
                max_valid = jnp.asarray(self.theta_dim + n_bands, nid_sub.dtype)
                return jnp.where(
                    nid_sub >= max_valid,
                    jnp.asarray(self.theta_dim, nid_sub.dtype), nid_sub)

            self._zid = _zid
            self.fm = None

        # Forward (noise -> data) grid, per family. The inverse reverses it.
        if self.kind == "velocity_ode":
            self._ts_forward = jnp.linspace(self.T_min, self.T_max, self.steps + 1)
        else:
            self._ts_forward = jnp.linspace(self.T_max, self.T_min, self.steps + 1)

    # -- the field, with the observation as an ARGUMENT ---------------------

    def field(self):
        """`u(z_theta, t, base_full)` in `guided_flow`'s step convention.

        `z_theta` is (n_draws, theta_dim); `base_full` is (total,) with the
        z-scored observation on the conditioned tokens and zeros on the free ones.
        """
        import jax.numpy as jnp

        theta_dim, total = self.theta_dim, self.total

        def _place(z_theta, base_full):
            nB = z_theta.shape[0]
            X = jnp.broadcast_to(base_full.reshape(1, total, 1), (nB, total, 1))
            return X.at[:, :theta_dim, 0].set(z_theta.astype(jnp.float32))

        if self.kind == "velocity_ode":
            fm = self.fm

            def u(z_theta, t, base_full):
                X = _place(z_theta, base_full)
                v = fm.velocity(jnp.reshape(t, ()).astype(jnp.float32), X)
                # NEGATED: with the ASCENDING FM grid, eta = t - t_next < 0, so
                # this composes into the production Heun update. Same convention
                # as `guided_flow._make_field`; do not "fix" the sign.
                return -v[:, :theta_dim, 0].astype(z_theta.dtype)

            return u

        model = self.model
        node_id_j = self.node_id_j
        # The FLOAT (nB, total) mask the production samplers pass
        # (`_FMSamplerCtx.cond_mask_2d_unit` broadcast over the draw axis), not
        # the (total,) bool that `guided_flow`'s single-draw score path uses:
        # here the draw axis has width n_draws, and only the broadcast form is
        # exercised by the batched production path.
        cond_unit = jnp.asarray(self.cond, dtype=jnp.float32).reshape(1, self.total)
        log_ratio = float(np.log(self.sigma_max / self.sigma_min))
        sig_min2 = float(self.sigma_min ** 2)

        def g2(t):
            # g(t)^2 = d sigma_k^2 / dt for the VESDE, in the TRAINED convention
            # (probjax VESDE: sigma(t) = sigma_min r^t, Song form).
            return 2.0 * log_ratio * sig_min2 * jnp.exp(2.0 * log_ratio * t)

        def u(z_theta, t, base_full):
            X = _place(z_theta, base_full)
            nB = X.shape[0]
            t32 = jnp.full((nB,), jnp.reshape(t, ()), jnp.float32)
            cm = jnp.broadcast_to(cond_unit, (nB, total))
            s = model.model_fn(model.params, t32, X, node_id_j, cm)
            s = s[0] if isinstance(s, tuple) else s
            return (0.5 * g2(t) * s[:, :theta_dim, 0]).astype(z_theta.dtype)

        return u

    def zscore_observations(self, x_pp: np.ndarray):
        """(n_obs, n_data) preprocessed observations -> z-scored, outside the vmap."""
        import jax.numpy as jnp

        data_nid = self.node_id_j[self.theta_dim:]
        d_m = self.mean_1d[self._zid(data_nid)]
        d_s = self.std_1d[self._zid(data_nid)]
        return (jnp.asarray(np.asarray(x_pp), dtype=jnp.float32) - d_m) / d_s

    def base_full_from_xz(self, x_z):
        """(n_obs, n_data) z-scored -> (n_obs, total) padded token vector."""
        import jax.numpy as jnp

        pad = jnp.zeros((x_z.shape[0], self.theta_dim), x_z.dtype)
        return jnp.concatenate([pad, x_z], axis=1)


# ---------------------------------------------------------------------------
# the integrator
# ---------------------------------------------------------------------------

def _make_map(ctx: _WhitenCtx, spec: _WhitenSpec):
    """Build the jitted, vmapped discrete map for one shape spec.

    Map ONLY: `guided_flow._scan_one` additionally accumulates the exact per-step
    `jacfwd` log-det, which is a theta_dim-fold cost we do not need here (L-C2ST
    needs the map, not the density).
    """
    import jax
    import jax.numpy as jnp

    u = ctx.field()
    ts = ctx._ts_forward if spec.direction == "forward" else ctx._ts_forward[::-1]

    def step(z, t0, t1, base_full):
        eta = t0 - t1
        u1 = u(z, t0, base_full)
        if spec.sampler_map == "euler":
            return z + eta * u1
        if spec.sampler_map == "heun":
            return z + 0.5 * eta * (u1 + u(z + eta * u1, t1, base_full))
        raise ValueError(f"sampler_map must be 'euler' or 'heun', got {spec.sampler_map!r}")

    def one(base_full, z_start):
        def body(z, tp):
            return step(z, tp[0], tp[1], base_full), None

        z, _ = jax.lax.scan(body, z_start, (ts[:-1], ts[1:]))
        return z

    return jax.jit(jax.vmap(one, in_axes=(0, 0)))


def _make_tweedie(ctx: _WhitenCtx, spec: _TweedieSpec):
    """Jitted, vmapped ONE-FORWARD conditional mean, in the z-scored latent space.

    Cached on `_TweedieSpec` for the same reason the map is: a per-call closure
    would recompile every time.
    """
    import jax
    import jax.numpy as jnp

    theta_dim, total = ctx.theta_dim, ctx.total

    if ctx.kind == "velocity_ode":
        fm = ctx.fm
        t0 = float(ctx.T_min)          # the NOISE end of the FM grid
        source_std = float(fm.source_std)

        def one(base_full, key):
            z0 = jax.random.normal(key, (spec.n_eps, total, 1)) * source_std
            X = jnp.broadcast_to(base_full.reshape(1, total, 1),
                                 (spec.n_eps, total, 1))
            X = X.at[:, :theta_dim, 0].set(z0[:, :theta_dim, 0])
            v = fm.velocity(jnp.asarray(t0, jnp.float32), X)
            # theta = X_t + (1 - t) v   for  X_t = t theta + (1 - t) eps
            mu = (1.0 - t0) * v[:, :theta_dim, 0] + X[:, :theta_dim, 0]
            return jnp.mean(mu, axis=0)

        return jax.jit(jax.vmap(one, in_axes=(0, 0)))

    model = ctx.model
    node_id_j = ctx.node_id_j
    cond_unit = jnp.asarray(ctx.cond, dtype=jnp.float32).reshape(1, total)
    t_end = float(ctx.T_max)           # the NOISE end of the VESDE grid
    # sigma_k(T_max)^2 in the TRAINED convention (probjax VESDE, Song form):
    # sigma_min^2 (sigma_max/sigma_min)^(2t) -> sigma_max^2 at t = T_max.
    kernel_var = float(ctx.sigma_min ** 2
                       * np.exp(2.0 * np.log(ctx.sigma_max / ctx.sigma_min) * t_end))
    base_mean_j = jnp.asarray(ctx.base_mean, jnp.float32)
    base_std_j = jnp.asarray(ctx.base_std, jnp.float32)

    def one(base_full, key):
        eps = jax.random.normal(key, (spec.n_eps, theta_dim))
        xT = base_mean_j + base_std_j * eps
        X = jnp.broadcast_to(base_full.reshape(1, total, 1), (spec.n_eps, total, 1))
        X = X.at[:, :theta_dim, 0].set(xT)
        t32 = jnp.full((spec.n_eps,), t_end, jnp.float32)
        cm = jnp.broadcast_to(cond_unit, (spec.n_eps, total))
        s = model.model_fn(model.params, t32, X, node_id_j, cm)
        s = s[0] if isinstance(s, tuple) else s
        # Tweedie / Miyasawa:  E[theta | X_t] = X_t + sigma_k(t)^2 score
        mu = xT + kernel_var * s[:, :theta_dim, 0]
        return jnp.mean(mu, axis=0)

    return jax.jit(jax.vmap(one, in_axes=(0, 0)))


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

class BaseWhitener:
    """`T_x^{-1}` and `T_x` for one checkpoint, batched over observations.

    Build once per checkpoint; the compiled programs are cached per shape spec on
    the instance, so a whole run's worth of chunks pays one compile each way.

    All theta arguments and returns are in PHYSICAL units (what the samplers and
    `core.priors` consume). The base-space arrays are STANDARDISED by the
    analytic base Gaussian, i.e. `(z_raw - base_mean) / base_std`, so "departure
    from N(0, I)" is directly readable and design A's analytic null is exactly
    `N(0, I)`.
    """

    def __init__(self, ckpt: ModelCheckpoint, *, steps: int | None = None,
                 sampler_map: str = "heun"):
        self.ctx = _WhitenCtx(ckpt, steps=steps)
        # The ctx may have swapped in the EMA weights; use ITS checkpoint
        # everywhere so there is exactly one checkpoint object in play.
        self.ckpt = self.ctx.ckpt
        self.sampler_map = str(sampler_map)
        self._programs: dict[_WhitenSpec, Any] = {}
        self._tweedie_programs: dict[_TweedieSpec, Any] = {}

    # -- properties --------------------------------------------------------

    @property
    def kind(self) -> str:
        return self.ctx.kind

    @property
    def steps(self) -> int:
        return self.ctx.steps

    @property
    def base_mean(self) -> np.ndarray:
        return self.ctx.base_mean

    @property
    def base_std(self) -> np.ndarray:
        return self.ctx.base_std

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.ctx.kind, "steps": self.ctx.steps,
            "sampler_map": self.sampler_map,
            "T_min": self.ctx.T_min, "T_max": self.ctx.T_max,
            "theta_dim": self.ctx.theta_dim, "n_data": self.ctx.n_data,
            "used_ema": bool(self.ctx.used_ema),
            "base_std_median": float(np.median(self.ctx.base_std)),
            "base_mean_absmax": float(np.max(np.abs(self.ctx.base_mean))),
        }

    # -- plumbing ----------------------------------------------------------

    def _program(self, spec: _WhitenSpec):
        prog = self._programs.get(spec)
        if prog is None:
            prog = _make_map(self.ctx, spec)
            self._programs[spec] = prog
        return prog

    def _preprocess(self, x_obs_list) -> np.ndarray:
        """(n_obs,) raw observations -> (n_obs, n_data) preprocessed flat."""
        from .log_prob import _preprocess_and_cond

        rows = []
        for x in x_obs_list:
            x_pp, _cond = _preprocess_and_cond(self.ckpt, x)
            rows.append(np.asarray(x_pp).reshape(-1))
        return np.stack(rows)

    def _encode(self, theta_phys: np.ndarray) -> np.ndarray:
        from .log_prob import _encode_theta_to_latent

        flat = np.asarray(theta_phys, dtype=np.float64).reshape(-1, self.ctx.theta_dim)
        return np.asarray(_encode_theta_to_latent(self.ckpt, flat)).reshape(
            np.asarray(theta_phys).shape)

    def _decode(self, theta_latent: np.ndarray) -> np.ndarray:
        """Inverse of `_encode`, in numpy (the samplers do this in jnp)."""
        schema = self.ckpt.simulation_metadata.schema
        from .log_prob import _params_are_normalized, _theta_node_ids

        z = self.ckpt.z_score
        tid = _theta_node_ids(self.ckpt)
        mu = np.asarray(z.mean).reshape(-1)[tid]
        sd = np.maximum(np.asarray(z.std).reshape(-1)[tid],
                        float(getattr(z, "min_std", 0.0) or 0.0))
        shape = np.asarray(theta_latent).shape
        flat = np.asarray(theta_latent, dtype=np.float64).reshape(-1, self.ctx.theta_dim)
        out = flat * sd + mu
        if _params_are_normalized(self.ckpt):
            out = schema.denormalize(out)
        return out.reshape(shape)

    def _run(self, base_full, starts, *, direction: str, obs_chunk: int):
        """Chunk over observations with ONE compiled shape (last chunk padded)."""
        import jax.numpy as jnp

        n_obs = int(starts.shape[0])
        ch = max(1, min(int(obs_chunk), n_obs))
        spec = _WhitenSpec(direction=direction, steps=self.ctx.steps,
                           sampler_map=self.sampler_map,
                           n_draws=int(starts.shape[1]), obs_chunk=ch)
        prog = self._program(spec)
        outs = []
        for s in range(0, n_obs, ch):
            e = min(s + ch, n_obs)
            bf, st = base_full[s:e], starts[s:e]
            if e - s < ch:
                pad = ch - (e - s)
                bf = jnp.concatenate([bf, jnp.repeat(bf[-1:], pad, 0)], 0)
                st = jnp.concatenate([st, jnp.repeat(st[-1:], pad, 0)], 0)
                outs.append(np.asarray(prog(bf, st))[: e - s])
            else:
                outs.append(np.asarray(prog(bf, st)))
        return np.concatenate(outs, axis=0)

    # -- the two directions ------------------------------------------------

    def inverse(
        self, theta_phys: np.ndarray, x_obs_list, *,
        obs_chunk: int = 32, standardise: bool = True,
    ) -> np.ndarray:
        """`T_x^{-1}(theta)`: PHYSICAL theta -> base space.

        `theta_phys` is (n_obs, n_draws, theta_dim) and `x_obs_list` has n_obs
        raw observations. Returns (n_obs, n_draws, theta_dim).
        """
        theta_phys = np.asarray(theta_phys)
        if theta_phys.ndim != 3 or theta_phys.shape[2] != self.ctx.theta_dim:
            raise ValueError(
                f"theta_phys must be (n_obs, n_draws, {self.ctx.theta_dim}); got "
                f"{theta_phys.shape}"
            )
        if len(x_obs_list) != theta_phys.shape[0]:
            raise ValueError(
                f"{len(x_obs_list)} observations but theta_phys has "
                f"{theta_phys.shape[0]} rows; the map is conditional, so these "
                "must be aligned row-for-row."
            )
        x_z = self.ctx.zscore_observations(self._preprocess(x_obs_list))
        base_full = self.ctx.base_full_from_xz(x_z)
        starts = self._encode(theta_phys).astype(np.float32)
        z = self._run(base_full, starts, direction="inverse", obs_chunk=obs_chunk)
        if standardise:
            z = (z - self.ctx.base_mean) / self.ctx.base_std
        return z

    def forward(
        self, z_base: np.ndarray, x_obs_list, *,
        obs_chunk: int = 32, standardised: bool = True,
    ) -> np.ndarray:
        """`T_x(z)`: base space -> PHYSICAL theta. The gate's reference direction."""
        z_base = np.asarray(z_base)
        if z_base.ndim != 3 or z_base.shape[2] != self.ctx.theta_dim:
            raise ValueError(
                f"z_base must be (n_obs, n_draws, {self.ctx.theta_dim}); got "
                f"{z_base.shape}"
            )
        if standardised:
            z_base = z_base * self.ctx.base_std + self.ctx.base_mean
        x_z = self.ctx.zscore_observations(self._preprocess(x_obs_list))
        base_full = self.ctx.base_full_from_xz(x_z)
        lat = self._run(base_full, z_base.astype(np.float32),
                        direction="forward", obs_chunk=obs_chunk)
        return self._decode(lat)

    def tweedie_mean(
        self, x_obs_list, *, n_eps: int = 4, seed: int = 0, obs_chunk: int = 32,
    ) -> np.ndarray:
        """`mu_hat(x) ~ E_q[theta | x]` from ONE network forward pass.

        (n_obs, theta_dim) in PHYSICAL units. This is the location block of
        `s(x)`, and it is far cheaper than a posterior draw: one batched forward
        against 2 x steps forwards for a Heun solve.

        Family-dependent, and both forms are the same identity read at the NOISE
        end of the path:

        * FM `stochastic_interpolant`, `X_t = t theta + (1-t) eps`, `v = theta - eps`
          so `theta = X_t + (1-t) v`. At `t = T_min` the state is (almost) pure
          noise and one velocity evaluation gives the conditional mean.
        * DSM VESDE, `X_t = theta + sigma_k(t) eps`, Tweedie/Miyasawa gives
          `E[theta | X_t] = X_t + sigma_k(t)^2 s_phi(X_t, t)`. Read at `t = T_max`
          where `sigma_k = sigma_max = 10`, so `X_T` carries essentially no
          information about theta (the shrinkage toward `X_T` is
          `Var(theta|x) / (Var + sigma_max^2)` ~ 1e-6 in z-scored units) and the
          result is `E_q[theta|x]`.

        LEGALITY. `mu_hat` is a deterministic function of x through a network
        fitted on DISJOINT training data, so unlike anything built from the
        calibration draws it carries no disjointness obligation and cannot break
        class exchangeability. The `n_eps` noise draws are shared by both classes
        of a pair and keyed on `seed`, so the value is reproducible; averaging
        them only reduces the variance of a conditioning variable, which is a
        power question and not a validity one.
        """
        import jax
        import jax.numpy as jnp

        x_z = self.ctx.zscore_observations(self._preprocess(x_obs_list))
        base_full = self.ctx.base_full_from_xz(x_z)
        n_obs = int(base_full.shape[0])
        ch = max(1, min(int(obs_chunk), n_obs))
        spec = _TweedieSpec(n_eps=int(n_eps), obs_chunk=ch)
        prog = self._tweedie_programs.get(spec)
        if prog is None:
            prog = _make_tweedie(self.ctx, spec)
            self._tweedie_programs[spec] = prog

        keys = jax.random.split(jax.random.PRNGKey(int(seed)), n_obs)
        outs = []
        for s in range(0, n_obs, ch):
            e = min(s + ch, n_obs)
            bf, kk = base_full[s:e], keys[s:e]
            if e - s < ch:
                pad = ch - (e - s)
                bf = jnp.concatenate([bf, jnp.repeat(bf[-1:], pad, 0)], 0)
                kk = jnp.concatenate([kk, jnp.repeat(kk[-1:], pad, 0)], 0)
                outs.append(np.asarray(prog(bf, kk))[: e - s])
            else:
                outs.append(np.asarray(prog(bf, kk)))
        return self._decode(np.concatenate(outs, axis=0))

    def base_draws(self, n_obs: int, n_draws: int, *, seed: int = 0,
                   standardised: bool = True) -> np.ndarray:
        """iid base-Gaussian draws, for the forward gate (`round_trip`).

        `lc2st2.run_test`'s design A does not use them: it reuses design B's
        whitened class-Q draws.
        """
        z = np.random.default_rng(int(seed)).standard_normal(
            (int(n_obs), int(n_draws), self.ctx.theta_dim))
        return z if standardised else z * self.ctx.base_std + self.ctx.base_mean


# ---------------------------------------------------------------------------
# gate 3: the base Gaussian is what the family says it is
# ---------------------------------------------------------------------------

def check_base_gaussian(wh: BaseWhitener, *, rtol: float = 0.02) -> dict[str, Any]:
    """Assert the per-family base Gaussian, rather than trusting it.

    FM `stochastic_interpolant`: `source_std = 1`, mean 0, within `rtol`.
    DSM VESDE: `sigma_max` (10.0), because `_build_scoresbibm_model` initialises
    the SDE on a dummy zeros array so `p0` contributes no variance; the
    `sqrt(1 + sigma_max^2)` of a data-seeded SDE is accepted too. Both DSM
    checks use a fixed 2% tolerance, not `rtol`. Mixing the families up destroys
    design A and the map audit; design B survives either way but loses power.
    """
    ctx = wh.ctx
    out = {"kind": ctx.kind, "base_std": ctx.base_std.tolist(),
           "base_mean": ctx.base_mean.tolist()}
    if ctx.kind == "velocity_ode":
        want = float(ctx.fm.source_std)
        out["expected_std"] = want
        ok = bool(np.allclose(ctx.base_std, want, rtol=rtol)
                  and np.allclose(ctx.base_mean, 0.0, atol=1e-6))
    else:
        want = float(ctx.sigma_max)
        out["expected_std"] = want
        # Accept the sqrt(Var_data + sigma_max^2) form too: a future checkpoint
        # whose sde is built on real data rather than the dummy zeros would land
        # there, and both are internally consistent with their own sampler.
        alt = float(np.sqrt(1.0 + ctx.sigma_max ** 2))
        out["expected_std_if_data_seeded"] = alt
        ok = bool(np.all(np.abs(ctx.base_std - want) / want < 0.02)
                  or np.all(np.abs(ctx.base_std - alt) / alt < 0.02))
    out["ok"] = ok
    if not ok:
        warnings.warn(
            f"base Gaussian check FAILED for {ctx.kind}: std "
            f"{ctx.base_std[:4]} ... vs expected ~{out['expected_std']:.4f}. "
            "Design A and the map audit both assume this; design B survives it "
            "but loses power.",
            RuntimeWarning, stacklevel=2,
        )
    return out


# ---------------------------------------------------------------------------
# gate 2: the round trip
# ---------------------------------------------------------------------------

def round_trip(
    wh: BaseWhitener, x_obs_list, *, n_draws: int = 8, seed: int = 0,
    obs_chunk: int = 8, post_sd: np.ndarray | None = None,
) -> dict[str, Any]:
    """`||T^{-1}(T(z)) - z||` in base-std units and `||T(T^{-1}(th)) - th||`.

    Reverse Heun is not the exact inverse of forward Heun, so this is the direct
    measurement of the map error that design B tolerates and design A does not.
    `post_sd` (n_obs, theta_dim) puts the theta-side error in units of that
    trial's own posterior sd, which is the scale that matters.
    """
    n_obs = len(x_obs_list)
    z0 = wh.base_draws(n_obs, n_draws, seed=seed)
    th = wh.forward(z0, x_obs_list, obs_chunk=obs_chunk)
    z1 = wh.inverse(th, x_obs_list, obs_chunk=obs_chunk)
    dz = np.abs(z1 - z0)

    th2 = wh.forward(z1, x_obs_list, obs_chunk=obs_chunk)
    dth = np.abs(th2 - th)
    scale = (np.asarray(post_sd)[:, None, :] if post_sd is not None
             else np.std(th, axis=1, keepdims=True) + 1e-30)

    return {
        "steps": wh.steps, "kind": wh.kind, "n_obs": n_obs, "n_draws": n_draws,
        # z-side error is already in base-std units (both are standardised)
        "z_rt_median": float(np.median(dz)),
        "z_rt_p99": float(np.percentile(dz, 99)),
        "z_rt_max": float(np.max(dz)),
        # theta-side error in units of the posterior sd at that observation
        "theta_rt_median_over_sd": float(np.median(dth / scale)),
        "theta_rt_p99_over_sd": float(np.percentile(dth / scale, 99)),
        "theta_rt_max_over_sd": float(np.max(dth / scale)),
    }


# ---------------------------------------------------------------------------
# the map audit: the round trip done on real q-draws
# ---------------------------------------------------------------------------

def map_audit(z_whitened: np.ndarray, *, param_names=None) -> dict[str, Any]:
    """Test whitened CACHED q-draws against the known base Gaussian.

    Stronger than `round_trip`, and free once design B's solves are paid: those
    draws are q-distributed BY CONSTRUCTION, so any departure of their images
    from `N(0, I)` is pure map error (integrator, the `sigma_min` terminal blur,
    f32, and on the DSM `sde` route the SDE-vs-ODE mismatch). Run it on the `ode`
    and `sde` routes separately to split the last one out.

    `z_whitened` is (n_obs, n_draws, theta_dim), standardised. Reported:
      * per-coordinate KS against N(0,1), and the pooled KS p-value
      * the radial statistic `||z||^2` against `chi^2_m` (exact, no calibration)
      * the covariance eigenvalue spectrum, which should be all ones

    This is a DIAGNOSTIC, not a test of the posterior: it sets the approximation
    floor, i.e. the n_cal beyond which L-C2ST would start detecting the solver.
    """
    from scipy import stats

    z = np.asarray(z_whitened, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError(f"z_whitened must be (n_obs, n_draws, d); got {z.shape}")
    n_obs, n_draws, d = z.shape
    flat = z.reshape(-1, d)

    ks = [stats.kstest(flat[:, j], "norm") for j in range(d)]
    ks_stat = np.array([k.statistic for k in ks])
    ks_p = np.array([k.pvalue for k in ks])

    r2 = np.sum(z ** 2, axis=2).reshape(-1)
    ks_r = stats.kstest(r2, "chi2", args=(d,))
    # THE RADIAL MEAN'S OWN NULL. Under H0, ||z||^2 ~ chi2_d has variance 2d, so
    # the sample mean has sd sqrt(2d/N). Quoted without that band, a small
    # excess on a few thousand draws reads as a map error when it is noise:
    # never an effect size without its null.
    n_tot = int(r2.size)
    radial_sd = float(np.sqrt(2.0 * d / max(n_tot, 1)))

    cov = np.cov(flat, rowvar=False)
    eig = np.linalg.eigvalsh(cov)

    return {
        "n_obs": int(n_obs), "n_draws": int(n_draws), "theta_dim": int(d),
        "mean_absmax": float(np.max(np.abs(flat.mean(0)))),
        "std_min": float(flat.std(0).min()), "std_max": float(flat.std(0).max()),
        "ks_stat_max": float(ks_stat.max()),
        "ks_p_min": float(ks_p.min()),
        "ks_p_min_param": (list(param_names)[int(np.argmin(ks_p))]
                           if param_names is not None else int(np.argmin(ks_p))),
        "radial_ks_stat": float(ks_r.statistic),
        "radial_ks_p": float(ks_r.pvalue),
        "radial_mean": float(r2.mean()), "radial_mean_expected": float(d),
        "radial_mean_sd": radial_sd,
        "radial_excess_sigma": float((r2.mean() - d) / radial_sd) if radial_sd else 0.0,
        # half the fractional radial excess, because a width factor c scales
        # ||z||^2 by c^2. Reported WITH its 1-sigma band so it cannot be read as
        # a measurement when it is noise.
        "width_equiv_pct": float(50.0 * (r2.mean() - d) / d),
        "width_equiv_pct_sd": float(50.0 * radial_sd / d),
        "cov_eig_min": float(eig.min()), "cov_eig_max": float(eig.max()),
        "per_param_ks_stat": ks_stat.tolist(),
        "per_param_ks_p": ks_p.tolist(),
    }

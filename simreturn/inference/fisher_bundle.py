"""The `(C, dC/dtheta)` bundle both Fisher calculations are built on.

Why a bundle at all: the two working envs split the packages (haiku is absent
from `backgrounds`, `backgrounds` from `simformer_gw_sgwb`), so in either one the
embedding Fisher cannot autodiff end to end from theta through the simulator and
into the embedder. Cutting the interface at the coarse covariance fixes that
without approximating anything, and without needing an env that holds both
(only `simformer_guided` does):

* everything upstream of `C(theta)` needs `backgrounds` and is model physics;
* everything downstream (the Bartlett draw, the whitener, the 9-channel
  decomposition, the z-score, the embedder) is pure JAX and lives in the other
  env;
* and the whole calculation is a derivative AT `theta0`, so `C0` plus
  `dC/dtheta|theta0` is not a truncation, it is exactly the information the
  chain rule needs.

The second reason is more important than the plumbing: the exact Wishart Fisher
and the embedding Fisher are computed from the SAME two arrays, so a ratio
between them cannot be contaminated by the two sides disagreeing about the
forward model, the grid, the DOF or the prior.

Env split: the dataclass, `save`, `load` and every Fisher on this page are pure
numpy and import anywhere. `build_fisher_bundle` needs `backgrounds` and is the
only thing here that does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class FisherBundle:
    """Everything needed to evaluate any Fisher for one `theta0`.

    Attributes
    ----------
    theta0 : (p,)
        Expansion point.
    param_names : list of str
        Schema order, so every report can be read without a lookup.
    C0 : (n_cg, 3, 3) complex128
        Coarse-grained model covariance at `theta0`, i.e. the mean of the
        sample covariance the simulator draws.
    dC : (p, n_cg, 3, 3) complex128
        `dC/dtheta_a` at `theta0`.
    k_seg : (n_cg,) float64
        Wishart DOF per coarse bin. This is `ctx.n_fine_per_cg`, the COUNT of
        fine bins per coarse bin, which is the convention the simulator draws
        with and `reference/wishart.py` scores with; it is NOT
        `round(df_cg / df_obs)` on a geomspace fine grid.
    freqs : (n_cg,) float64
    L_ref_inv : (n_cg, 3, 3) complex128
        Inverse Cholesky factor of the whitening reference.
    diag_floor : float
    zscore_mean, zscore_std : (9,) float64
        Per-INPUT-CHANNEL affine constants, expanded from the writer's 6 band
        nodes (see `data.whitening.zscore_channel_stats`).
    prior_precision : (p,)
        `1/scale^2` for normal priors, `12/(hi-lo)^2` for uniform ones, so the
        reported sigmas are posterior sigmas rather than likelihood-only ones.
    regularization_eps : float
        The simulator's per-bin Cholesky ridge, reproduced so the draw here
        matches the draw the training data came from.
    channels : str
    """

    theta0: np.ndarray
    param_names: list[str]
    C0: np.ndarray
    dC: np.ndarray
    k_seg: np.ndarray
    freqs: np.ndarray
    L_ref_inv: np.ndarray
    diag_floor: float
    zscore_mean: np.ndarray
    zscore_std: np.ndarray
    prior_precision: np.ndarray
    regularization_eps: float = 1e-12
    channels: str = "XYZ"

    @property
    def n_cg(self) -> int:
        return int(self.C0.shape[0])

    @property
    def theta_dim(self) -> int:
        return int(self.theta0.shape[0])

    def check(self) -> "FisherBundle":
        p, n = self.theta_dim, self.n_cg
        if self.C0.shape != (n, 3, 3):
            raise ValueError(f"C0 must be ({n}, 3, 3); got {self.C0.shape}")
        if self.dC.shape != (p, n, 3, 3):
            raise ValueError(f"dC must be ({p}, {n}, 3, 3); got {self.dC.shape}")
        for name, arr, shape in (
            ("k_seg", self.k_seg, (n,)),
            ("freqs", self.freqs, (n,)),
            ("L_ref_inv", self.L_ref_inv, (n, 3, 3)),
            ("zscore_mean", self.zscore_mean, (9,)),
            ("zscore_std", self.zscore_std, (9,)),
            ("prior_precision", self.prior_precision, (p,)),
        ):
            if np.shape(arr) != shape:
                raise ValueError(f"{name} must be {shape}; got {np.shape(arr)}")
        if len(self.param_names) != p:
            raise ValueError(
                f"param_names has {len(self.param_names)} entries for theta_dim {p}"
            )
        if not np.all(self.k_seg >= 1):
            raise ValueError("k_seg must be >= 1 everywhere")
        herm = np.abs(self.C0 - np.conjugate(np.swapaxes(self.C0, -1, -2))).max()
        scale = np.abs(self.C0).max()
        if herm > 1e-10 * max(scale, 1e-300):
            raise ValueError(f"C0 is not Hermitian (max asymmetry {herm:.3e})")
        return self

    # --- io ------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            str(path),
            theta0=self.theta0,
            param_names=np.asarray(self.param_names, dtype=object),
            C0=self.C0,
            dC=self.dC,
            k_seg=self.k_seg,
            freqs=self.freqs,
            L_ref_inv=self.L_ref_inv,
            diag_floor=np.asarray(self.diag_floor),
            zscore_mean=self.zscore_mean,
            zscore_std=self.zscore_std,
            prior_precision=self.prior_precision,
            regularization_eps=np.asarray(self.regularization_eps),
            channels=np.asarray(self.channels),
        )

    @classmethod
    def load(cls, path: str | Path) -> "FisherBundle":
        with np.load(str(path), allow_pickle=True) as z:
            return cls(
                theta0=np.asarray(z["theta0"], dtype=np.float64),
                param_names=[str(s) for s in z["param_names"]],
                C0=np.asarray(z["C0"], dtype=np.complex128),
                dC=np.asarray(z["dC"], dtype=np.complex128),
                k_seg=np.asarray(z["k_seg"], dtype=np.float64),
                freqs=np.asarray(z["freqs"], dtype=np.float64),
                L_ref_inv=np.asarray(z["L_ref_inv"], dtype=np.complex128),
                diag_floor=float(z["diag_floor"]),
                zscore_mean=np.asarray(z["zscore_mean"], dtype=np.float64),
                zscore_std=np.asarray(z["zscore_std"], dtype=np.float64),
                prior_precision=np.asarray(z["prior_precision"], dtype=np.float64),
                regularization_eps=float(z["regularization_eps"]),
                channels=str(z["channels"]),
            ).check()


# ---------------------------------------------------------------------------
# Exact Fishers of the DATA (the ceilings the embedding is measured against)
# ---------------------------------------------------------------------------

def wishart_fisher(bundle: FisherBundle, mode: str = "full") -> np.ndarray:
    """Exact Fisher of the coarse sample covariance, `(p, p)`.

    Three analyses of the same data, a channel ladder:

      * `"full"`: the p=3 complex Wishart on the whole 3x3.
      * `"diag"`: the three auto-spectra treated as independent gammas. This
        is OPTIMISTIC, not better: the autos are not independent, so a `diag`
        sigma below the `full` one means "wrong error bar", not "more
        information".
      * `"single"`: the first auto channel alone.

    The complex-Wishart Fisher for `S_j ~ CW_{N_j}(C_j / N_j)` is
    `F_ab = sum_j N_j tr(C^-1 dC_a C^-1 dC_b)`, real by Hermiticity.
    """
    if mode not in ("full", "diag", "single"):
        raise ValueError(f"mode must be full|diag|single; got {mode!r}")
    C = np.asarray(bundle.C0)
    # (n_cg, 3, 3, p), the layout the einsums below are written for.
    J = np.moveaxis(np.asarray(bundle.dC), 0, -1)
    N = np.asarray(bundle.k_seg, dtype=np.float64)
    if mode == "full":
        A = np.einsum("jkl,jlma->jkma", np.linalg.inv(C), J)
        return np.real(np.einsum("j,jkla,jlkc->ac", N, A, A))
    d = np.real(np.einsum("jkk->jk", C))          # (n_cg, 3)
    dJ = np.real(np.einsum("jkka->jka", J))       # (n_cg, 3, p)
    if mode == "diag":
        return np.einsum("j,jka,jkc,jk->ac", N, dJ, dJ, 1.0 / d ** 2)
    return np.einsum("j,ja,jc,j->ac", N, dJ[:, 0], dJ[:, 0], 1.0 / d[:, 0] ** 2)


def marginal_sigma(
    F: np.ndarray, prior_precision: np.ndarray | None = None
) -> np.ndarray:
    """DEPRECATED (2026-11-06): used only by the embedding-Fisher studies
    (misc/sec4_design, misc/reference_obs); last used by no run; known issues: none
    recorded. See DEPRECATED.md.

    Posterior marginal sigmas from a Fisher, `sqrt(diag(inv(F + prior)))`."""
    F = np.asarray(F, dtype=np.float64)
    if prior_precision is not None:
        F = F + np.diag(np.asarray(prior_precision, dtype=np.float64))
    return np.sqrt(np.diag(np.linalg.inv(F)))


def information_ratio(
    F_summary: np.ndarray,
    F_reference: np.ndarray,
    prior_precision: np.ndarray | None = None,
) -> np.ndarray:
    """DEPRECATED (2026-11-06): used only by the embedding-Fisher studies
    (misc/sec4_design); last used by no run; known issues: none recorded. See
    DEPRECATED.md.

    Per-parameter `sigma_summary / sigma_reference`.

    This is the number to quote ("this embedding costs 1.3x on log10_Omega").
    Reporting a ratio of Fisher ELEMENTS instead would be meaningless under
    parameter correlation, which is strong here (between `log10_Omega` and
    `n_t`); the marginal sigma is the thing that is comparable.

    Whether a ratio below 1 is impossible depends on WHICH Fisher is passed, and
    the distinction is easy to get wrong:

    * the MEAN term `J^T Sigma^-1 J` alone is a genuine lower bound on the
      information in the summary. For a location family the Gaussian minimises
      Fisher information at fixed second moment, so this term never exceeds the
      true Fisher of `t`, which by data processing never exceeds the Fisher of
      `x`. A ratio below 1 here really is an estimator failure (an over-fitted
      `Sigma^-1`, or a Jacobian from too few draws), and `n_cov` and `n_sim`
      must go up (`summary_fisher`'s `n_cov` controls the `Sigma^-1` bias).
    * `F_mean + F_cov`, the Fisher of the Gaussian APPROXIMATION to `p(t|theta)`,
      carries no such guarantee. It can exceed the exact data Fisher when the
      token distribution is far from Gaussian, and `dSigma/dtheta` is the noisiest
      thing the estimator produces. Read a slightly-under-1 total as "consistent
      with 1", and use the mean term for the strict check.

    `SummaryFisherResult.report` reports both, and only flags the mean term.
    """
    s_sum = marginal_sigma(F_summary, prior_precision)
    s_ref = marginal_sigma(F_reference, prior_precision)
    return s_sum / s_ref


# ---------------------------------------------------------------------------
# Builder (backgrounds env only)
# ---------------------------------------------------------------------------

def build_fisher_bundle(
    sim_cfg: dict | str | Path,
    *,
    orbits_root: str | Path,
    theta0: Sequence[float] | None = None,
    whitening: Any = None,
    z_score: Any = None,
    theta_dim_offset: int | None = None,
) -> FisherBundle:
    """DEPRECATED (2026-11-06): used only by the embedding-Fisher studies
    (misc/sec4_design); last used by no run; known issues: none recorded. See
    DEPRECATED.md.

    Build the bundle from a sim config. Requires the `backgrounds` env.

    `theta0=None` uses the prior centre (`loc` for a normal prior, the box
    midpoint otherwise), which is a defensible default only for a coarse
    survey: the Fisher is local, and the prior centre is a special, measure-zero
    point (all spline coefficients zero). Pass a real prior draw for anything
    that gets quoted.

    `whitening` / `z_score` are REQUIRED (the call raises without them): pass
    the run's own, `<run_dir>/matrix_whitening.npz` and
    `<run_dir>/zscore_stats.npz`. Both matter: the embedding Fisher must see the
    same input distribution the network was trained on, so the whitener and the
    z-score are part of the measured object, not a preprocessing detail.
    """
    import jax
    import jax.numpy as jnp
    import yaml

    from ..cli.common import materialise_metadata
    from ..data.whitening import WRITER_BAND_GROUPS, zscore_channel_stats
    from ..simulator.noise import compute_total_covariance, precompute_signal_response
    from ..simulator.simulate import build_simulator_context
    from ..simulator.templates import make_noise_signal_models

    jax.config.update("jax_enable_x64", True)

    if not isinstance(sim_cfg, dict):
        sim_cfg = yaml.safe_load(open(str(sim_cfg)))
    meta = materialise_metadata(sim_cfg)
    models = make_noise_signal_models(meta, orbits_root=str(orbits_root))
    ctx = build_simulator_context(models, meta)

    sig_ref, _ = precompute_signal_response(models)
    sig_ref = jnp.asarray(sig_ref)
    assign = jnp.asarray(ctx.cg_assignment)
    n_cg = int(ctx.cg_freqs.shape[0])
    counts = jnp.asarray(
        np.bincount(np.asarray(ctx.cg_assignment), minlength=n_cg), dtype=jnp.float64
    )

    def cbar(theta):
        """Coarse-grained total covariance: the mean of what the simulator draws."""
        C = compute_total_covariance(
            models, theta, sig_ref, None, meta.schema,
            alpha=float(meta.galaxy.alpha), fr2=float(meta.galaxy.fr2),
            cosmo_f_ref=float(meta.cosmo.f_ref), jax_mode=True,
        )
        return jax.ops.segment_sum(C, assign, num_segments=n_cg) / counts[:, None, None]

    specs = meta.schema.specs
    if theta0 is None:
        th = []
        for s in specs:
            if getattr(s, "prior", "uniform") in ("normal", "truncnormal", "truncated_normal"):
                th.append(float(s.loc))
            else:
                th.append(0.5 * (float(s.low) + float(s.high)))
        theta0 = np.asarray(th, dtype=np.float64)
    theta0 = np.asarray(theta0, dtype=np.float64)

    th_j = jnp.asarray(theta0, dtype=jnp.float64)
    C0 = np.asarray(cbar(th_j), dtype=np.complex128)
    # (n_cg, 3, 3, p) from jacfwd -> (p, n_cg, 3, 3).
    dC = np.moveaxis(np.asarray(jax.jacfwd(cbar)(th_j), dtype=np.complex128), -1, 0)

    prior = np.zeros(len(specs), dtype=np.float64)
    for i, s in enumerate(specs):
        if getattr(s, "prior", "uniform") in ("normal", "truncnormal", "truncated_normal"):
            prior[i] = 1.0 / float(s.scale) ** 2
        else:
            prior[i] = 12.0 / (float(s.high) - float(s.low)) ** 2

    if whitening is None:
        raise ValueError(
            "build_fisher_bundle needs the run's MatrixWhitening: the embedding "
            "Fisher measures the network on the input distribution it was "
            "trained on, and a different whitener is a different distribution. "
            "Load it from <run_dir>/matrix_whitening.npz."
        )
    if z_score is None:
        raise ValueError(
            "build_fisher_bundle needs the run's ZScore, for the same reason as "
            "the whitener. Load <run_dir>/zscore_stats.npz."
        )
    zm, zs = zscore_channel_stats(
        z_score,
        int(meta.schema.theta_dim if theta_dim_offset is None else theta_dim_offset),
        WRITER_BAND_GROUPS,
    )

    return FisherBundle(
        theta0=theta0,
        param_names=[s.name for s in specs],
        C0=C0,
        dC=dC,
        k_seg=np.asarray(ctx.n_fine_per_cg, dtype=np.float64),
        freqs=np.asarray(ctx.cg_freqs, dtype=np.float64),
        L_ref_inv=np.asarray(whitening.L_ref_inv, dtype=np.complex128),
        diag_floor=float(whitening.diag_floor),
        zscore_mean=np.asarray(zm, dtype=np.float64),
        zscore_std=np.asarray(zs, dtype=np.float64),
        prior_precision=prior,
        regularization_eps=float(getattr(ctx, "regularization_eps", 1e-12) or 1e-12),
        channels=str(meta.channels),
    ).check()

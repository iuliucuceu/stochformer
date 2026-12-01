"""The coarse-bin mean the simulator's data actually has, for the reference likelihoods.

The simulator's coarse bin j is S_j = N_j^-1 sum_{k in P_j} z_k z_k^H with
z_k ~ CN(0, C(f_k)), so E S_j is the BIN MEAN

    Cbar_j(theta) = N_j^-1 sum_{k in P_j} C(f_k; theta),

not C at one representative frequency. Evaluating C(f_rep) on models built on
the coarse grid would also pin the spline's top edge knot at f_rep[-1] instead of
the simulator's fine[-1] (backgrounds' SplineNoiseModel puts its edge knots at
the ends of the grid it is built on).

HOW Cbar IS COMPUTED, and why it is exact to working precision
---------------------------------------------------------------
C(f; theta) is smooth in f inside every bin except where a spline knot falls (the
Akima interpolant is C^1 there): the spectra are power laws / the Cornish-Robson
shape / exp(spline) on scales of tens of percent in f, the TDI kernels vary on
1/(4 pi L) ~ 9.5 mHz, and the production grids' widest bins are ~2.5% in f. So
each bin (split at the interior knots) is integrated with a DISCRETE Gauss rule: q
nodes and weights that reproduce the mean over the bin's own N Fourier points of
every polynomial of degree <= 2q-1 (Golub-Welsch on the Stieltjes recurrence of
that discrete measure). Pieces with N <= q use their own points, which is exact.

HOW MANY NODES is decided per bin by the build, not assumed. The build evaluates the
brute-force fine-grid mean at `n_check` thetas (the prior centre plus fixed-seed prior
draws) and requires, in every bin at every check theta, BOTH
  * relative Frobenius error <= CHECK_RTOL_REL (the bulk directions), and
  * whitened error |L^-1 (Cq - Cbar) L^-H|_F <= CHECK_RTOL_WHITE + ROUNDING_K eps
    cond(Cbar), L = chol(Cbar). This is the direction the Wishart amplifies, and it
    bounds the relative error of every diagonal entry and every sub-block, so it covers
    the single-channel / block likelihoods. The cond term is the rounding floor that
    ANY evaluation of C carries there (see the constants), so the gate does
    not chase noise.
Every bin starts at `nodes_per_bin` and doubles (3, 6, 12) until both hold, then falls
back to its own points (exact), so a coarse test grid gets as many nodes as it needs
and the production grids keep 3.

C itself comes from `simulator.noise.compute_total_covariance` evaluated on the node
grid (one covariance assembler for simulator and reference), with the grid's
ends pinned to the fine grid's ends by zero-weight nodes so every spline knot is
the simulator's. Cost on the production grids: ~1300-1400 nodes against
n_cg = 500-512, i.e. ~2.7x the elementwise model build of a one-point-per-bin
evaluation with the same Wishart; evaluating all 28971 fine bins instead would be
~58x.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.metadata import SimulationMetadata
from ..core.parameters import ParameterSchema

DEFAULT_NODES_PER_BIN = 3
MAX_GAUSS_NODES = 12   # Stieltjes/Golub-Welsch stays exact to ~1e-14 up to here; beyond,
                       # the bin just uses its own points (exact by definition)
# THE GATE, per bin, at every check theta; both must hold.
#  * relative Frobenius |Cq - Cbar|_F / |Cbar|_F <= CHECK_RTOL_REL. Rounding floor
#    ~1e-15. On the production grids q = 3 passes with orders of magnitude to
#    spare (worst in the last bins under the TDI-2 null), while q = 2, or a bin
#    left unsplit at a knot, does not.
#  * WHITENED |L^-1 (Cq - Cbar) L^-H|_F <= CHECK_RTOL_WHITE + ROUNDING_K * eps * cond(Cbar):
#    the direction the Wishart amplifies. Its rounding floor is NOT small: with every
#    fine point as a node (exact), the whitened difference is c * eps * cond with c
#    of order one, because each entry of C carries ~eps * |C|_max. Any evaluation of
#    C has that noise, so the gate accepts it (K = 64, well above the c seen)
#    instead of refining after it.
CHECK_RTOL_REL = 1e-9
CHECK_RTOL_WHITE = 1e-8
ROUNDING_K = 64.0
DEFAULT_N_CHECK = 8


def discrete_gauss_rule(x: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes/weights reproducing mean_i p(x_i) for every polynomial p of degree <= 2q-1.

    `x` is the (sorted) point set, uniformly weighted. For len(x) <= q the points
    themselves are returned with weights 1/len(x) (exact for any function).
    Weights sum to 1; nodes lie strictly inside [x_0, x_-1].
    """
    x = np.asarray(x, dtype=np.float64)
    m = x.shape[0]
    if m <= q or q > MAX_GAUSS_NODES:
        return x.copy(), np.full(m, 1.0 / m)
    lo, hi = float(x[0]), float(x[-1])
    t = (2.0 * x - (lo + hi)) / (hi - lo)           # [-1, 1]: well conditioned
    w = np.full(m, 1.0 / m)
    a = np.empty(q)
    b = np.zeros(q)
    p_prev, p = np.zeros(m), np.ones(m)
    norm_prev = 1.0
    for k in range(q):
        norm = float(np.sum(w * p * p))
        a[k] = float(np.sum(w * t * p * p)) / norm
        if k > 0:
            b[k] = norm / norm_prev
        p_next = (t - a[k]) * p - (b[k] * p_prev if k > 0 else 0.0)
        p_prev, p, norm_prev = p, p_next, norm
    jac = np.diag(a) + np.diag(np.sqrt(b[1:]), 1) + np.diag(np.sqrt(b[1:]), -1)
    tau, vec = np.linalg.eigh(jac)
    wts = vec[0] ** 2
    wts = wts / wts.sum()
    # The rule's defining property, asserted rather than assumed.
    for deg in range(2 * q):
        got, want = float(np.sum(wts * tau ** deg)), float(np.mean(t ** deg))
        if abs(got - want) > 1e-10 * max(1.0, abs(want)):
            raise RuntimeError(f"discrete Gauss rule inexact at degree {deg}: {got} vs {want}")
    return lo + 0.5 * (tau + 1.0) * (hi - lo), wts


def spline_interior_knots_hz(
    metadata: SimulationMetadata, fine_freqs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Interior knots per spline noise component ("oms", "tm"), as the SIMULATOR's
    models place them: explicit config knots, else backgrounds' default of `n_coeffs`
    log-spaced knots between the fine grid's ends. Empty dict for analytic noise."""
    if metadata.noise.kind != "spline":
        return {}
    lo, hi = np.log(fine_freqs[0]), np.log(fine_freqs[-1])
    out = {}
    for comp in ("oms", "tm"):
        kk = metadata.noise.knots_for(comp)
        if kk is None:
            kk = np.exp(np.linspace(lo, hi, int(metadata.noise.n_coeffs))[1:-1])
        out[comp] = np.asarray(kk, dtype=np.float64)
    return out


@dataclass
class BinMeanCovariance:
    """theta -> Cbar (n_cg, 3, 3): the covariance the simulator's coarse bins have."""

    models: Any                     # SimulatorModels on `node_freqs`
    signal_response: Any            # (n_nodes, 3, 3) jax complex
    node_freqs: np.ndarray          # (n_nodes,) strictly increasing, ends == fine ends
    weights: Any                    # (n_nodes,) jax float64; sum over a bin's nodes = 1
    node_bin: Any                   # (n_nodes,) jax int32
    n_per_bin: np.ndarray           # (n_cg,) int64, N_j of the simulator's map
    schema: ParameterSchema
    alpha: float
    fr2: float
    cosmo_f_ref: float
    knots_hz: np.ndarray            # interior spline knots the bins were split at
    q_per_bin: np.ndarray           # (n_cg,) nodes per piece the build settled on
    # Build-time check, max over bins and check thetas (nan when skipped): relative
    # Frobenius error, and the whitened error in units of its per-bin gate.
    check_max_rel: float = float("nan")
    check_max_white_over_gate: float = float("nan")
    n_refined: int = 0              # bins that needed more than `nodes_per_bin` nodes

    @property
    def n_cg(self) -> int:
        return int(self.n_per_bin.shape[0])

    def __call__(self, theta: Any, *, schema: ParameterSchema | None = None) -> Any:
        """Cbar(theta). `schema` overrides the build schema (L2 passes its y-schema)."""
        import jax

        from ..simulator.noise import compute_total_covariance

        C = compute_total_covariance(
            self.models, theta, self.signal_response, None,
            self.schema if schema is None else schema,
            alpha=self.alpha, fr2=self.fr2, cosmo_f_ref=self.cosmo_f_ref, jax_mode=True,
        )
        return jax.ops.segment_sum(
            C * self.weights[:, None, None].astype(C.dtype), self.node_bin,
            num_segments=self.n_cg,
        )


def _prior_centre(schema: ParameterSchema) -> np.ndarray:
    """Prior centre (loc for normal priors), the same rule as `build_fisher_bundle`."""
    th = []
    for s in schema.specs:
        if getattr(s, "prior", "uniform") in ("normal", "truncnormal", "truncated_normal"):
            th.append(float(s.loc))
        else:
            th.append(0.5 * (float(s.low) + float(s.high)))
    return np.asarray(th, dtype=np.float64)


def _node_grid(fine, assign, counts, knots, q_per_bin):
    """(nodes, weights, bin ids) for per-bin node counts, pieces split at knots,
    ends pinned to the fine grid's with zero-weight nodes."""
    n_cg = counts.shape[0]
    nodes, wts, bins = [], [], []
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for j in range(n_cg):
        f = fine[starts[j]:starts[j] + counts[j]]
        # Split before the first point at or above each knot inside the bin, so every
        # piece lies on one side of every knot (the integrand is smooth there).
        cuts = np.unique(np.searchsorted(f, knots[(knots > f[0]) & (knots <= f[-1])],
                                         side="left"))
        for piece in np.split(f, cuts):
            x, w = discrete_gauss_rule(piece, int(q_per_bin[j]))
            nodes.append(x)
            wts.append(w * (piece.shape[0] / f.shape[0]))
            bins.append(np.full(x.shape[0], j, dtype=np.int32))
    nodes, wts, bins = np.concatenate(nodes), np.concatenate(wts), np.concatenate(bins)
    # Pin the model grid's ends to the fine grid's: backgrounds places the spline's
    # edge knots at the ends of the grid it is built on.
    if nodes[0] != fine[0]:
        nodes, wts, bins = (np.concatenate([[fine[0]], nodes]), np.concatenate([[0.0], wts]),
                            np.concatenate([[0], bins]).astype(np.int32))
    if nodes[-1] != fine[-1]:
        nodes, wts, bins = (np.concatenate([nodes, [fine[-1]]]), np.concatenate([wts, [0.0]]),
                            np.concatenate([bins, [n_cg - 1]]).astype(np.int32))
    if not np.all(np.diff(nodes) > 0.0):
        raise RuntimeError("bin-mean node grid is not strictly increasing")
    if not np.allclose(np.bincount(bins, weights=wts, minlength=n_cg), 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("bin-mean weights do not sum to 1 in every bin")
    return nodes, wts, bins


def _whitened_error(Cq: np.ndarray, Cb: np.ndarray) -> np.ndarray:
    """|L^-1 (Cq - Cb) L^-H|_F with L = chol(Cb), over any leading axes."""
    L = np.linalg.cholesky(Cb)
    A = np.linalg.solve(L, Cq - Cb)                                   # L^-1 D
    W = np.conj(np.swapaxes(np.linalg.solve(L, np.conj(np.swapaxes(A, -1, -2))), -1, -2))
    return np.linalg.norm(W, axis=(-2, -1))


def build_bin_mean_covariance(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    nodes_per_bin: int = DEFAULT_NODES_PER_BIN,
    check: bool = True,
    n_check: int = DEFAULT_N_CHECK,
    max_rounds: int = 8,
) -> BinMeanCovariance:
    """Cold-path build.

    `check=False` skips the brute-force check AND the refinement (uniform
    `nodes_per_bin`; for measurements of the rule itself only).
    """
    import jax
    import jax.numpy as jnp
    from dataclasses import replace as _dc_replace

    from ..simulator.noise import compute_total_covariance, precompute_signal_response
    from ..simulator.simulate import fine_to_coarse_assignment
    from ..simulator.templates import make_noise_signal_models_on_grid

    freq = metadata.freq
    if freq.n_fine is None and not freq.is_segmented_grid:
        from ..simulator.coarse_grain import derive_n_fine
        freq = _dc_replace(freq, n_fine=derive_n_fine(freq.coarse_freqs(), freq.t_obs_seconds))
    fine = freq.fine_freqs().astype(np.float64)
    assign = fine_to_coarse_assignment(freq, fine)
    n_cg = int(metadata.freq.n_cg)
    counts = np.bincount(assign, minlength=n_cg).astype(np.int64)
    if int(counts.min()) < 1:
        raise RuntimeError("a coarse bin holds no fine bin; the bin mean is undefined")
    if not np.all(np.diff(assign) >= 0):
        raise RuntimeError("the fine -> coarse map is not monotone; bins are not contiguous runs")
    knots_by_comp = spline_interior_knots_hz(metadata, fine)
    knots = (np.unique(np.concatenate(list(knots_by_comp.values())))
             if knots_by_comp else np.zeros(0))
    kw = dict(alpha=float(metadata.galaxy.alpha), fr2=float(metadata.galaxy.fr2),
              cosmo_f_ref=float(metadata.cosmo.f_ref))

    def _build(q_per_bin):
        nodes, wts, bins = _node_grid(fine, assign, counts, knots, q_per_bin)
        models = make_noise_signal_models_on_grid(metadata, nodes, orbits_root=orbits_root)
        for comp, want_int in knots_by_comp.items():
            nm = getattr(models, f"noise_{comp}")
            got = np.exp(np.concatenate([[nm.x_min], np.asarray(nm.logf_knots), [nm.x_max]]))
            want = np.concatenate([[fine[0]], want_int, [fine[-1]]])
            if got.shape != want.shape or not np.allclose(got, want, rtol=1e-12, atol=0.0):
                raise RuntimeError(
                    f"noise_{comp}: node-grid spline knots {got} are not the simulator's {want}")
        sig, _ = precompute_signal_response(models)
        return BinMeanCovariance(
            models=models, signal_response=jnp.asarray(sig), node_freqs=nodes,
            weights=jnp.asarray(wts, dtype=jnp.float64), node_bin=jnp.asarray(bins),
            n_per_bin=counts, schema=metadata.schema, knots_hz=knots,
            q_per_bin=np.asarray(q_per_bin, dtype=np.int64).copy(), **kw,
        )

    if getattr(metadata, "simulator_draw_method", None) == "direct_coarse_wishart":
        # That simulator (`simulate_direct_wishart`) draws Wishart_k(C(f_cg)) from
        # models built ON the coarse grid, so the mean of its bins IS C(f_cg), coarse
        # knots included: one node per bin, exact by construction, nothing to check.
        cg = metadata.freq.coarse_freqs().astype(np.float64)
        models = make_noise_signal_models_on_grid(metadata, cg, orbits_root=orbits_root)
        sig, _ = precompute_signal_response(models)
        return BinMeanCovariance(
            models=models, signal_response=jnp.asarray(sig), node_freqs=cg,
            weights=jnp.ones(n_cg, dtype=jnp.float64),
            node_bin=jnp.arange(n_cg, dtype=jnp.int32), n_per_bin=counts,
            schema=metadata.schema, knots_hz=np.zeros(0),
            q_per_bin=np.ones(n_cg, dtype=np.int64), **kw,
        )

    q = np.minimum(np.full(n_cg, int(nodes_per_bin), dtype=np.int64), counts)
    if not check:
        return _build(q)

    # The brute-force truth at the check thetas: the fine-grid C, bin-averaged with
    # the simulator's own map. One fine model build; each theta is one assembler call.
    from ..core.priors import sample_prior

    mf = make_noise_signal_models_on_grid(metadata, fine, orbits_root=orbits_root)
    sf = jnp.asarray(precompute_signal_response(mf)[0])
    thetas = np.concatenate([
        _prior_centre(metadata.schema)[None],
        np.asarray(sample_prior(metadata.schema, max(int(n_check) - 1, 0),
                                np.random.default_rng(20260928)), dtype=np.float64),
    ])
    asg_j, N_j = jnp.asarray(assign), jnp.asarray(counts, jnp.float64)

    def _brute(th):
        Cf = compute_total_covariance(mf, th, sf, None, metadata.schema, jax_mode=True, **kw)
        return jax.ops.segment_sum(Cf, asg_j, num_segments=n_cg) / N_j[:, None, None]

    Cb = np.asarray(jax.vmap(_brute)(jnp.asarray(thetas)))            # (n_check, n_cg, 3, 3)
    del mf, sf
    eps = float(np.finfo(np.float64).eps)
    white_gate = CHECK_RTOL_WHITE + ROUNDING_K * eps * np.linalg.cond(Cb)   # (n_check, n_cg)
    norm_b = np.linalg.norm(Cb, axis=(-2, -1))
    for _ in range(int(max_rounds)):
        cov = _build(q)
        Cq = np.asarray(jax.vmap(cov)(jnp.asarray(thetas)))
        rel = (np.linalg.norm(Cq - Cb, axis=(-2, -1)) / norm_b).max(axis=0)
        white = (_whitened_error(Cq, Cb) / white_gate).max(axis=0)
        bad = (rel > CHECK_RTOL_REL) | (white > 1.0)
        if not bad.any():
            cov.check_max_rel = float(rel.max())
            cov.check_max_white_over_gate = float(white.max())
            cov.n_refined = int(np.sum(q > int(nodes_per_bin)))
            return cov
        if np.any(q[bad] >= counts[bad]):
            j = int(np.flatnonzero(bad & (q >= counts))[0])
            raise RuntimeError(
                f"coarse bin {j} misses the brute-force mean (relative {rel[j]:.3g}, whitened "
                f"{white[j]:.3g} x its rounding gate) with ALL its own points as nodes: that "
                "is not quadrature error; the node-grid models differ from the fine-grid ones.")
        nxt = 2 * q[bad]
        q[bad] = np.where(nxt > MAX_GAUSS_NODES, counts[bad], np.minimum(nxt, counts[bad]))
    raise RuntimeError(f"bin-mean refinement did not converge in {max_rounds} rounds")

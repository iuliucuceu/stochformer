"""Jitted device-side shard packer for the segmented layouts and flat `matrix9_xyz`.

**Mandatory, not an optimisation.** The host packer
(`offline_writer.pack_normalized_shard`) whitens with two 3x3 `np.linalg.solve`
calls per bin, millions per shard, which is CPU-bound; at 22 stored channels
per segment it would make the producer the bottleneck.

What moves to the device:

* whitening as an einsum against the precomputed `L_ref^{-1}` (two 3x3 matmuls
  instead of two `np.linalg.solve` calls);
* the scale-free 9-channel core and the 13 derived physics channels
  (`PhysicsChannelBasis.derived_channels`);
* the amplitude branch's `asinh`, three lines (whiten, asinh, cast);
* the z-score and the storage cast.

Everything here mirrors the numpy reference in `data/whitening.py`,
`data/physics_channels.py` and `data/amplitude_channels.py` (the one
deliberate difference: whitening is an einsum against `L_ref^{-1}`, not a
solve), and `tests/test_pack_device.py` asserts the parity to round-off. The
numpy versions stay the readable definition; this is the fast path, and a
divergence between them is a bug in this file.

The order of operations is fixed: pool RAW, then whiten with the COARSE whitener
for the pooled block; whiten with the FINE whitener for the amplitude block.
Whitening before pooling is a different (also valid) fixed map and would
silently break the same-seed identity of the two layouts that
`tests/test_amplitude_layout_build.py` checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..data.amplitude_channels import N_AMPLITUDE_CHANNELS
from ..data.physics_channels import N_DERIVED_CHANNELS, PhysicsChannelBasis
from ..data.whitening import N_CHANNELS_9, MatrixWhitening

N_POOLED_CHANNELS: int = N_CHANNELS_9 + N_DERIVED_CHANNELS   # 22

# Mirrors `data/physics_channels._TR_FLOOR`: it must survive being CUBED, so
# 1e-300 is wrong (it underflows to 0 and `det/tr^3` becomes 0/0).
_TR_FLOOR: float = 1e-100
_OFF_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))


@dataclass
class DevicePackContext:
    """Precomputed constants for the jitted packer, all already on device.

    Built once cold-path by `build_device_pack_context` from the same
    `MatrixWhitening` + `PhysicsChannelBasis` objects the numpy path uses, so the
    two cannot disagree about the whitener or the contractions.
    """

    # coarse grid (the pooled block)
    Li_coarse: Any                 # (n_cg, 3, 3) complex
    B_tilde: Any                   # (3, n_cg, 3, 3) complex
    B_norm: Any                    # (3, n_cg)
    t_tilde: Any                   # (n_mosa, n_cg, 3) complex
    t_norm2: Any                   # (n_mosa, n_cg)
    null_dir: Any                  # (n_cg, 3) complex
    null_norm2: Any                # (n_cg,)
    diag_floor: float
    # fine grid (the amplitude block); None on the pooled-only layout
    Li_fine: Any = None            # (n_fine, 3, 3) complex
    # z-score, applied to the POOLED block only (the amplitude block is
    # `zscore: none`: `asinh` already bounds it, and a robust scale over the
    # prior would be dominated by the heavy `M_kk` tail and squash the median).
    zs_mean: Any = None            # (n_nodes, )
    zs_std: Any = None             # (n_nodes, )
    node_id_data: Any = None       # (22,) int: one node per CHANNEL, see below

    @property
    def n_cg(self) -> int:
        return int(self.B_norm.shape[-1])

    @property
    def n_mosa(self) -> int:
        return int(self.t_norm2.shape[0])


def build_device_pack_context(
    whitening_coarse: MatrixWhitening,
    basis_coarse: PhysicsChannelBasis,
    *,
    whitening_fine: MatrixWhitening | None = None,
    z_score: Any = None,
    theta_dim: int | None = None,
) -> DevicePackContext:
    """Move the cold-path constants to device."""
    import jax.numpy as jnp

    if basis_coarse.n_bins != whitening_coarse.L_ref.shape[0]:
        raise ValueError(
            f"basis has {basis_coarse.n_bins} bins, coarse whitener has "
            f"{whitening_coarse.L_ref.shape[0]}"
        )
    zs_mean = zs_std = node_id_data = None
    if z_score is not None:
        if theta_dim is None:
            raise ValueError("theta_dim is required when a z_score is supplied")
        zs_mean = jnp.asarray(np.asarray(z_score.mean, dtype=np.float64))
        zs_std = jnp.asarray(
            np.maximum(
                np.asarray(z_score.std, dtype=np.float64),
                float(getattr(z_score, "min_std", 0.0) or 0.0),
            )
        )
        node_id_data = jnp.asarray(
            theta_dim + np.arange(N_POOLED_CHANNELS, dtype=np.int64)
        )
    return DevicePackContext(
        Li_coarse=jnp.asarray(whitening_coarse.L_ref_inv),
        B_tilde=jnp.asarray(basis_coarse.B_tilde),
        B_norm=jnp.asarray(basis_coarse.B_norm),
        t_tilde=jnp.asarray(basis_coarse.t_tilde),
        t_norm2=jnp.asarray(basis_coarse.t_norm2),
        null_dir=jnp.asarray(basis_coarse.null_dir_whitened),
        null_norm2=jnp.asarray(basis_coarse.null_norm2),
        diag_floor=float(whitening_coarse.diag_floor),
        Li_fine=(
            None if whitening_fine is None else jnp.asarray(whitening_fine.L_ref_inv)
        ),
        zs_mean=zs_mean,
        zs_std=zs_std,
        node_id_data=node_id_data,
    )


# ---------------------------------------------------------------------------
# node ids
# ---------------------------------------------------------------------------

# The two node-id builders live in `data/segment_layout.py`, which is
# ENV-NEUTRAL. They are pure numpy layout arithmetic, and the trainer needs them,
# but importing anything from `simreturn.simulator` runs this package's
# `__init__`, which imports `offline_writer` (and `online_producer`), each with
# a module-level `jax.config.update("jax_enable_x64", True)`: x64 then flips in
# the middle of a training run and every Haiku conv fails with "requires
# arguments to have the same dtypes, got float64, float32". Same reasoning as
# `core/segment_grid.py` and the layout helpers themselves.
from ..data.segment_layout import (  # noqa: F401  (re-exported)
    segmented_amplitude_node_id,
    segmented_node_id,
)


# ---------------------------------------------------------------------------
# the pooled block, on device
# ---------------------------------------------------------------------------

def _scale_free_9_jax(
    S_tilde: Any,
    diag_floor: float,
    *,
    return_guard: bool = False,
    warn_excess: float = 1.0e-12,
    fail_excess: float = 1.0e-12,
) -> Any:
    """`(..., n, 3, 3) -> (..., 9, n)`, and optionally the guard reduction.

    Not a hand-written mirror: it calls `data.whitening.coherence_channels` with
    `xp = jax.numpy`, the SAME function the host packer calls with
    `xp = numpy`, so the two paths cannot drift on the floor, the clamp or the
    guard.

    `diag_floor` is a COEFFICIENT on `tr(S~)/3`, not a value in whitened units
    (see the banner in `data/whitening.py`).

    With `return_guard=True` this also returns an `(8,)` float array
    `[max_cs_excess, n_over_warn, n_floored, n_negative_diag, worst_floor_ratio,
    n_over_fail, n_empty_bins, worst_neg_diag_rel]` reduced INSIDE the jit,
    because nothing can be raised or warned from here and the host needs the
    numbers to apply the policy. The
    counts come back as floats so the whole thing is one array;
    `DeviceXYZPackContext.__call__` converts to a `CoherenceGuard`.

    `warn_excess` / `fail_excess` are baked in as STATIC floats so the counts
    are exact rather than re-derived on the host. They come from the policy,
    which is built once cold-path, so this costs one trace and never retraces.
    """
    import jax.numpy as jnp

    from ..data.whitening import coherence_channels

    log_diag, g, diag_raw, abs_g, floor = coherence_channels(
        S_tilde, float(diag_floor), xp=jnp
    )
    chans = [log_diag[..., i] for i in range(3)]
    for k in range(len(_OFF_PAIRS)):
        chans.append(jnp.real(g[..., k]))
        chans.append(jnp.imag(g[..., k]))
    out = jnp.stack(chans, axis=-2)
    if not return_guard:
        return out
    empty = jnp.sum(diag_raw, axis=-1) <= 0.0
    fired = (diag_raw < floor[..., None]) & ~empty[..., None]
    ratio = jnp.where(
        fired, floor[..., None] / jnp.where(diag_raw > 0.0, diag_raw, jnp.inf), 0.0
    )
    excess = abs_g - 1.0
    # The trace-normalised magnitude of the worst negative diagonal. Same
    # `tr(S~)/3` substitution as `coherence_channels`, so an empty bin does not
    # divide by zero. `severity` grades on this; see `CoherenceGuard.severity`
    # for why the test is graded and not the binary one it replaced.
    tr3_raw = jnp.sum(diag_raw, axis=-1) / 3.0
    tr3 = jnp.where(tr3_raw > 0.0, tr3_raw, 1.0)
    neg_rel = jnp.minimum(diag_raw / tr3[..., None], 0.0)
    stats = jnp.stack([
        jnp.max(excess),
        jnp.sum(excess > float(warn_excess)).astype(excess.dtype),
        jnp.sum(fired).astype(excess.dtype),
        # STRICTLY negative only; an exactly-empty bin is a legitimate dropped
        # segment and is counted separately. Same split as
        # `whitening.reduce_coherence_guard`.
        jnp.sum(diag_raw < 0.0).astype(excess.dtype),
        jnp.max(ratio),
        jnp.sum(excess > float(fail_excess)).astype(excess.dtype),
        jnp.sum(empty).astype(excess.dtype),
        jnp.min(neg_rel).astype(excess.dtype),        # index 7
    ])
    return out, stats


# Eigenvalues for `_derived_13_jax` come from a cyclic Jacobi written out in
# plain jnp, NOT from `jnp.linalg.eigvalsh`. On GPU that call is cuSolver's
# batched Jacobi (`ZheevjBatched`), whose int workspace query refuses batches of
# the producer's size (millions of 3x3 matrices); on CPU the same call is LAPACK
# `zheevd`, which has no such limit, so no CPU test can see the failure. Written
# out, the kernel is elementwise: no batch or workspace limit, the same
# algorithm on every backend, and accurate to float64 round-off (five sweeps
# leave an off-diagonal residual far below it). A closed form (trigonometric /
# Cardano) is NOT a substitute: it goes through the characteristic polynomial,
# where a rank-1 bin is a double root and the error grows to ~sqrt(eps) x tr.
# `tests/test_derived_invariants_eigvalsh.py` pins the lowering to contain no
# custom_call at all.
_JACOBI_SWEEPS: int = 5


def _eigvalsh_herm3_jax(S: Any, n_sweeps: int = _JACOBI_SWEEPS) -> Any:
    """Ascending eigenvalues of `(..., 3, 3)` Hermitian `S`, like `jnp.linalg.eigvalsh`.

    Symmetrises as `eigvalsh` does (real diagonal, mean of `S_ij` and
    `conj(S_ji)`), then sweeps the planes (0,1), (0,2), (1,2). Each rotation makes
    the pivot real with a diagonal phase and zeroes it with the real rotation of
    Numerical Recipes 11.1; both are unitary, so the spectrum is kept
    backward-stably. An exactly zero pivot is skipped, so a dropped (all-zero) bin
    stays exactly zero.
    """
    import jax.numpy as jnp

    d = [jnp.real(S[..., i, i]) for i in range(3)]
    o = {(i, j): 0.5 * (S[..., i, j] + jnp.conj(S[..., j, i])) for (i, j) in _OFF_PAIRS}

    def get(i, j):                     # S[i, j], i != j, from the upper triangle
        return o[(i, j)] if i < j else jnp.conj(o[(j, i)])

    def put(i, j, v):
        if i < j:
            o[(i, j)] = v
        else:
            o[(j, i)] = jnp.conj(v)

    for _ in range(n_sweeps):
        for (p, q) in _OFF_PAIRS:
            r = 3 - p - q
            h = o[(p, q)]
            m = jnp.abs(h)
            nz = m > 0.0
            m_s = jnp.where(nz, m, 1.0)
            u = jnp.where(nz, h / m_s, jnp.ones_like(h))       # pivot phase
            # theta^2 may overflow to inf for a negligible pivot; t then rounds
            # to 0, which is the right limit (no rotation), not a NaN.
            theta = (d[q] - d[p]) / (2.0 * m_s)
            sgn = jnp.where(theta >= 0.0, 1.0, -1.0)
            t = jnp.where(nz, sgn / (jnp.abs(theta) + jnp.sqrt(theta * theta + 1.0)), 0.0)
            c = 1.0 / jnp.sqrt(t * t + 1.0)
            s = t * c
            arp = get(r, p)
            arq = get(r, q) * jnp.conj(u)
            d[p] = d[p] - t * m
            d[q] = d[q] + t * m
            o[(p, q)] = jnp.zeros_like(h)
            put(r, p, c * arp - s * arq)
            put(r, q, s * arp + c * arq)
    return jnp.sort(jnp.stack(d, axis=-1), axis=-1)


def _derived_13_jax(S_tilde: Any, ctx: DevicePackContext) -> Any:
    """Mirror of `PhysicsChannelBasis.derived_channels`. `(..., n, 3, 3) -> (..., 13, n)`."""
    import jax.numpy as jnp

    tr = jnp.real(jnp.einsum("...nii->...n", S_tilde))
    present = tr > 0.0
    inv_tr = jnp.where(present, 1.0 / jnp.maximum(tr, _TR_FLOOR), 0.0)

    log_tr = jnp.where(present, jnp.log10(jnp.maximum(tr, _TR_FLOOR)), 0.0)
    # Products of CLAMPED eigenvalues, not `tr^2 - tr(S^2)` and `det`, which are
    # cancellation residue on near-rank-deficient bins (in lockstep with
    # `data/physics_channels.py::derived_channels`, which carries the
    # rationale). Non-negative and bounded by construction, and stable under
    # jit, which the cancelling form is not. The eigenvalues come from
    # `_eigvalsh_herm3_jax`, not `jnp.linalg.eigvalsh` (see its note).
    lam = jnp.maximum(_eigvalsh_herm3_jax(S_tilde), 0.0)        # (..., n, 3)
    l1, l2, l3 = lam[..., 0], lam[..., 1], lam[..., 2]
    tr_e = l1 + l2 + l3
    inv_e = jnp.where(present & (tr_e > 0.0), 1.0 / jnp.maximum(tr_e, _TR_FLOOR), 0.0)
    i2 = (l1 * l2 + l1 * l3 + l2 * l3) * inv_e * inv_e
    det_n = (l1 * l2 * l3) * inv_e * inv_e * inv_e

    chans = [log_tr, i2, det_n]
    for k in range(3):
        # `"nij,..."`, NOT `"nji,..."`, in lockstep with
        # `data/physics_channels.py::derived_channels`, which carries the
        # rationale: tr(B^H S) = sum_ij conj(B)_ij S_ij.
        proj = jnp.real(
            jnp.einsum("nij,...nij->...n", jnp.conjugate(ctx.B_tilde[k]), S_tilde)
        )
        chans.append(proj * inv_tr / jnp.maximum(ctx.B_norm[k], _TR_FLOOR))
    for m in range(ctx.n_mosa):
        t = ctx.t_tilde[m]
        q = jnp.real(jnp.einsum("ni,...nij,nj->...n", jnp.conjugate(t), S_tilde, t))
        chans.append(q * inv_tr / jnp.maximum(ctx.t_norm2[m], _TR_FLOOR))
    qn = jnp.real(
        jnp.einsum("ni,...nij,nj->...n", jnp.conjugate(ctx.null_dir), S_tilde, ctx.null_dir)
    )
    chans.append(qn * inv_tr / jnp.maximum(ctx.null_norm2, _TR_FLOOR))
    return jnp.stack(chans, axis=-2)


def pack_pooled_jax(
    S_bar: Any, ctx: DevicePackContext, *, return_guard: bool = False
) -> Any:
    """`(..., n_cg, 3, 3)` RAW coarse sample cov -> `(..., 22, n_cg)` float64.

    Whitens with the COARSE whitener (an einsum against `L_ref^{-1}`, not a
    triangular solve) and concatenates the 9 core and 13 derived channels.

    `return_guard=True` also returns the `(8,)` coherence-guard reduction; see
    `_scale_free_9_jax`.
    """
    import jax.numpy as jnp

    Li = ctx.Li_coarse
    S_t = jnp.einsum("nij,...njk,nlk->...nil", Li, S_bar, jnp.conjugate(Li))
    nine = _scale_free_9_jax(S_t, ctx.diag_floor, return_guard=return_guard)
    if return_guard:
        nine, stats = nine
        return jnp.concatenate([nine, _derived_13_jax(S_t, ctx)], axis=-2), stats
    return jnp.concatenate([nine, _derived_13_jax(S_t, ctx)], axis=-2)


########################################################################
########################################################################
###  matrix9_xyz (NON-segmented) DEVICE DECOMPOSITION                ###
###                                                                  ###
###  The flat `matrix9_xyz` layout whitens on the device for the     ###
###  same reason as the segmented layouts: the host path is two      ###
###  `np.linalg.solve` calls per bin, CPU-bound, and more writer     ###
###  threads cannot help a path that does not scale.                 ###
###                                                                  ###
###  NUMERICS, stated because it is NOT bit-identical. Whitening     ###
###  here is an einsum against `L_ref^{-1}`, exactly as              ###
###  `pack_pooled_jax` does, rather than the host's two              ###
###  `np.linalg.solve` calls. The stored channels agree with the     ###
###  host below float32 eps almost everywhere; the heavy-tailed      ###
###  exceptions all sit in ch2 (log10 S~_22) and ch5-8 (the          ###
###  coherences touching channel 2) at the bottom of the band: the   ###
###  X+Y+Z symmetric mode, which only `regularization_eps` makes     ###
###  invertible. That direction is ill-conditioned:                  ###
###  `np.linalg.solve`, `solve_triangular` and written-out           ###
###  substitution all disagree there at the same level, so the host  ###
###  value is not the true one either.                               ###
########################################################################
########################################################################
@dataclass
class DeviceXYZPackContext:
    """Device constants for the flat `matrix9_xyz` decomposition.

    Deliberately minimal: only the whitener moves. The z-score, the theta
    concatenation and the storage cast stay in `pack_normalized_shard` on the
    host, because together they are a small fraction of the pack's cost.
    """

    Li: Any                        # (n_cg, 3, 3) complex: L_ref^{-1}
    diag_floor: float              # COEFFICIENT on tr(S~)/3, not an absolute value
    n_cg: int
    _fn: Any = None                # jitted callable, built once cold-path
    guard_policy: Any = None       # CoherenceGuardPolicy, predicted from `Li`
    _fn_guard: Any = None          # jitted callable returning (u, stats)

    def __call__(self, S_cg: Any, *, return_guard: bool = False) -> np.ndarray:
        """`(B, n_cg, 3, 3)` complex -> `(B, 9, n_cg)` float32 numpy, band-ordered.

        `return_guard=True` returns `(u, CoherenceGuard)`. The guard is reduced
        inside the jit and assembled here; the CALLER applies the policy, so a
        writer thread can turn a failure into the producer's existing
        repack / re-simulate / skip path rather than dying inside a jit.
        """
        if self._fn is None:
            raise RuntimeError(
                "DeviceXYZPackContext was not built by "
                "build_device_xyz_pack_context; `_fn` is unset."
            )
        import jax.numpy as jnp
        if not return_guard:
            return np.asarray(self._fn(jnp.asarray(S_cg)))
        from ..data.whitening import CoherenceGuard
        if self._fn_guard is None:
            raise RuntimeError("DeviceXYZPackContext has no guard callable.")
        u, stats = self._fn_guard(jnp.asarray(S_cg))
        s = np.asarray(stats, dtype=np.float64)
        n_entries = int(np.asarray(S_cg).shape[0]) * int(self.n_cg) * 3
        return np.asarray(u), CoherenceGuard(
            n_entries=n_entries,
            n_nonpos_diag=int(s[3]),
            n_floored=int(s[2]),
            worst_floor_ratio=float(s[4]),
            max_cs_excess=float(s[0]),
            n_cs_over_warn=int(s[1]),
            n_cs_over_fail=int(s[5]),
            n_empty_bins=int(s[6]),
            worst_neg_diag_rel=float(s[7]),
        )


def build_device_xyz_pack_context(
    whitening: MatrixWhitening,
    *,
    cross_channel_repr: str = "coherence",
) -> DeviceXYZPackContext:
    """Cold-path build, including the `jax.jit` so no writer thread ever traces.

    Only `cross_channel_repr="coherence"` is supported. The `linear` layout needs
    `to_9channel` + `to_band_order`, which is a second mirror to keep in step for
    no current caller (every config uses `coherence`); a caller on `linear`
    must stay on the host path rather than get a silently different one, so this
    raises instead of guessing.
    """
    import jax
    import jax.numpy as jnp

    if cross_channel_repr != "coherence":
        raise ValueError(
            "build_device_xyz_pack_context supports cross_channel_repr="
            f"'coherence' only; got {cross_channel_repr!r}. Leave that run on "
            "the host packer (offline_writer._decompose_S_cg_to_9channel_banded)."
        )
    Li = jnp.asarray(whitening.L_ref_inv)
    diag_floor = float(whitening.diag_floor)
    n_cg = int(whitening.L_ref.shape[0])
    policy = whitening.guard_policy

    @jax.jit
    def _decompose(S_cg: Any) -> Any:
        # The SAME einsum spelling as `pack_pooled_jax`, so the flat and
        # segmented device paths cannot drift on the whitener.
        S_t = jnp.einsum("nij,...njk,nlk->...nil", Li, S_cg, jnp.conjugate(Li))
        return _scale_free_9_jax(S_t, diag_floor).astype(jnp.float32)

    @jax.jit
    def _decompose_guard(S_cg: Any) -> Any:
        S_t = jnp.einsum("nij,...njk,nlk->...nil", Li, S_cg, jnp.conjugate(Li))
        u, stats = _scale_free_9_jax(
            S_t, diag_floor, return_guard=True,
            warn_excess=policy.warn_excess, fail_excess=policy.fail_excess,
        )
        return u.astype(jnp.float32), stats

    return DeviceXYZPackContext(
        Li=Li, diag_floor=diag_floor, n_cg=n_cg, _fn=_decompose,
        guard_policy=policy, _fn_guard=_decompose_guard,
    )
########################################################################
###  END matrix9_xyz DEVICE DECOMPOSITION                            ###
########################################################################


def pack_amplitude_jax(z: Any, ctx: DevicePackContext) -> Any:
    """`(..., n_fine, 3)` RAW amplitudes -> `(..., 6, n_fine)` float64 `asinh` channels."""
    import jax.numpy as jnp

    if ctx.Li_fine is None:
        raise ValueError(
            "pack_amplitude_jax needs the FINE whitener; build the context with "
            "whitening_fine=... . Handing it the coarse whitener would be a "
            "silent grid error."
        )
    z_t = jnp.einsum("nij,...nj->...ni", ctx.Li_fine, z)
    chans = []
    for i in range(3):
        chans.append(jnp.arcsinh(jnp.real(z_t[..., i])))
        chans.append(jnp.arcsinh(jnp.imag(z_t[..., i])))
    return jnp.stack(chans, axis=-2)


def apply_zscore_pooled_jax(x: Any, ctx: DevicePackContext) -> Any:
    """Per-CHANNEL z-score of `(..., n_seg, 22, n_cg)`, shared across segments/bins."""
    import jax.numpy as jnp

    if ctx.zs_mean is None:
        return x
    m = ctx.zs_mean[ctx.node_id_data][:, None]        # (22, 1)
    s = ctx.zs_std[ctx.node_id_data][:, None]
    return (x - m) / s


def pack_segmented_jax(
    S_bar: Any,
    ctx: DevicePackContext,
    z: Any = None,
    *,
    presence: Any = None,
    apply_zscore: bool = True,
) -> tuple[Any, Any]:
    """End-to-end device pack -> `(x_float32, z_amp_float16_or_None)`.

    `S_bar` is `(N, n_seg, n_cg, 3, 3)` RAW, `z` is `(N, n_seg, n_fine, 3)` RAW.
    `presence` is `(N, n_seg)` bool; where False the data channels are zeroed
    (the gap pattern travels inside the data).

    Zeroing happens AFTER the z-score so an absent segment reads as exactly zero
    in the network's input space rather than as "whatever the z-score maps zero
    to", which would be a large systematic offset.
    """
    import jax.numpy as jnp

    x = pack_pooled_jax(S_bar, ctx)                   # (N, n_seg, 22, n_cg)
    if apply_zscore:
        x = apply_zscore_pooled_jax(x, ctx)
    z_amp = None if z is None else pack_amplitude_jax(z, ctx)
    if presence is not None:
        mask = jnp.asarray(presence, dtype=bool)[..., None, None]
        x = jnp.where(mask, x, 0.0)
        if z_amp is not None:
            z_amp = jnp.where(mask, z_amp, 0.0)
    return (
        x.astype(jnp.float32),
        None if z_amp is None else z_amp.astype(jnp.float16),
    )


# ---------------------------------------------------------------------------
# fused draw + pack
# ---------------------------------------------------------------------------

def simulate_and_pack_segmented_jax(
    key: Any,
    thetas: Any,
    sim_ctx: Any,
    ctx: DevicePackContext,
    *,
    glitch_inputs: Any = None,
    presence: Any = None,
    with_amplitudes: bool = True,
    apply_zscore: bool = True,
) -> tuple[Any, Any]:
    """Draw and pack in ONE `vmap`, so no batched raw array is ever materialised.

    This is the entry point the offline writer and the online producer both use,
    and the reason it exists rather than calling `simulate_batch_segmented_jax`
    followed by `pack_segmented_jax`: the two-call form has to hold the whole
    batch's raw products at once (the fine `z` alone is 717 MB at `N = 512`; see
    `simulate_batch_segmented_jax`'s note). Fusing them means the per-SAMPLE raw
    products are the only intermediates, and XLA is free to never write them to
    HBM at all. The packed result (float32 `x`, float16 `z_amp`) is several
    times smaller, so this cuts peak memory and removes the host transfer of
    the fine amplitudes entirely.

    Returns `(x float32 (N, n_seg, 22, n_cg), z_amp float16 (N, n_seg, 6, n_fine)
    or None)`.

    `presence` is `(N, n_seg)` bool or None (all present). Zeroing happens after
    the z-score, exactly as in `pack_segmented_jax`: an absent segment must read
    as exactly zero in the network's input space.
    """
    import jax
    import jax.numpy as jnp

    from .simulate_segmented import (
        _single_sample_segmented_jax,
        default_segmented_glitch_inputs,
    )
    from .glitch import GlitchInputs

    thetas = jnp.asarray(thetas, dtype=jnp.float64)
    N = int(thetas.shape[0])
    keys = jax.random.split(key, N)

    if glitch_inputs is None:
        mask_b, params_b = default_segmented_glitch_inputs(
            N, sim_ctx.n_seg, sim_ctx.glitch_n_max
        )
    else:
        if isinstance(glitch_inputs, GlitchInputs):
            m, p = glitch_inputs.mask, glitch_inputs.params
        else:
            m, p = glitch_inputs
        mask_b = jnp.asarray(m, dtype=jnp.bool_)
        params_b = jnp.asarray(p, dtype=jnp.float64)
        want = (N, sim_ctx.n_seg, sim_ctx.glitch_n_max)
        if tuple(mask_b.shape) != want:
            raise ValueError(
                f"segmented glitch mask has shape {tuple(mask_b.shape)}, expected "
                f"{want} (batch, n_seg, n_max)."
            )
        if tuple(params_b.shape) != want + (4,):
            raise ValueError(
                f"segmented glitch params have shape {tuple(params_b.shape)}, "
                f"expected {want + (4,)}."
            )

    if presence is None:
        pres_b = jnp.ones((N, sim_ctx.n_seg), dtype=bool)
    else:
        pres_b = jnp.asarray(presence, dtype=bool)
        if tuple(pres_b.shape) != (N, sim_ctx.n_seg):
            raise ValueError(
                f"presence must be (N, n_seg) = {(N, sim_ctx.n_seg)}; "
                f"got {tuple(pres_b.shape)}"
            )

    def one(k, th, mi, pi, pr):
        out = _single_sample_segmented_jax(k, th, mi, pi, sim_ctx, with_amplitudes)
        S, z = out if with_amplitudes else (out, None)
        x = pack_pooled_jax(S, ctx)                       # (n_seg, 22, n_cg)
        if apply_zscore:
            x = apply_zscore_pooled_jax(x, ctx)
        za = None if z is None else pack_amplitude_jax(z, ctx)
        m = pr[:, None, None]
        x = jnp.where(m, x, 0.0).astype(jnp.float32)
        if za is not None:
            za = jnp.where(m, za, 0.0).astype(jnp.float16)
        return x, za

    if with_amplitudes:
        return jax.vmap(one)(keys, thetas, mask_b, params_b, pres_b)
    x, _ = jax.vmap(lambda *a: (one(*a)[0], 0.0))(keys, thetas, mask_b, params_b, pres_b)
    return x, None

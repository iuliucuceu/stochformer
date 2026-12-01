"""Cold-path builder for `PhysicsChannelBasis`. Needs `backgrounds`.

The channel algebra is env-neutral and lives in `data/physics_channels.py`; only
the fixed contractions need the TDI transfers, so only this half imports
`backgrounds`.

What gets built, per grid:

* `B_k`, the three component covariance SHAPES. `C_oms(theta) = C_oms(0) *
  exp(spline(f; c))` because the spline modulates a scalar multiplier on the
  single-link PSD, so at each frequency the OMS contribution is a scalar times
  the FIXED matrix `C_oms(0)`. Same for TM, and the isotropic signal enters as
  `R(f) S(f)` with `R` fixed. Hence `M(theta, f) = s_oms(f) B~_oms(f) +
  s_tm(f) B~_tm(f) + s_sig(f) B~_sig(f)` with three positive scalars, and the
  informative functionals of the whitened 3x3 are the projections onto those
  three duals rather than nine independent numbers.
* `t_m`, the six MOSA single-link glitch directions, from
  `backgrounds.tdi.compute_tdi_tf_tm`. A glitch on link `m` contributes
  `delta_z = t_m(f) g(f)`, so `t~_m = L_ref^-1 t_m` is its whitened direction.
* the null-mode direction, `v_min(C_noise_ref)` per bin (see
  `data/physics_channels` for why it is neither `(1,1,1)/sqrt(3)` nor Cholesky
  channel 2).

**Grid discipline.** The pooled block lives on the COARSE grid, so its basis and
its whitener must both be built from the exact bin mean `C_bar` of a model
evaluated on the FINE grid, not from `C(f_rep)`. Two reasons: backgrounds pins
the spline's edge knots to the MODEL grid's band edges, so a model built on
`f_rep` silently moves the top knot; and the pooled data average the model over
each bin, so only a whitener built from `C_bar` whitens it (one built from
`C(f_rep)` leaves the whitened model diagonal off unity in the top bins).
`build_segmented_channel_bases` builds both grids this way.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data.physics_channels import PhysicsChannelBasis, null_direction_from_C_noise
from ..data.whitening import MatrixWhitening, SEGMENTED_DIAG_FLOOR


def component_covariances_on_grid(models: Any, n_bins: int) -> np.ndarray:
    """`(3, n, 3, 3)` complex: the raw OMS / TM / signal structures on `models.freqs`.

    Evaluated at zero noise theta (so the spline multiplier is exactly 1) and at
    unit strain PSD for the signal, which is what makes them theta-independent.
    """
    n_oms = int(models.noise_oms.ndim)
    n_tm = int(models.noise_tm.ndim)
    B_oms = np.asarray(
        models.noise_oms.compute_covariances(np.zeros(n_oms, dtype=np.float64))
    )
    B_tm = np.asarray(
        models.noise_tm.compute_covariances(np.zeros(n_tm, dtype=np.float64))
    )
    from .noise import precompute_signal_response

    B_sig, _ = precompute_signal_response(models)
    B = np.stack([B_oms, B_tm, np.asarray(B_sig)]).astype(np.complex128)
    if B.shape != (3, n_bins, 3, 3):
        raise RuntimeError(f"component structures came out {B.shape}, expected (3, {n_bins}, 3, 3)")
    return B


def mosa_transfers_on_grid(
    models: Any, freqs: np.ndarray, tdi_gen: str, mosa_ids: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """`(n_mosa, n, 3)` complex glitch directions + the matching `(n_mosa,)` ids.

    Column order follows `backgrounds.tdi.mosa_order`, mirrored by
    `glitch_general_link.MOSA_ORDER`; `mosa_ids` selects and reorders.
    """
    from .glitch_general_link import MOSA_ORDER
    from .templates import compute_tm_link_transfer_xyz_on_grid

    tf = compute_tm_link_transfer_xyz_on_grid(
        freqs, models.noise_tm.ltt, models.t0_seconds, tdi_gen=tdi_gen,
    )                                                  # (6, 3, n)
    order = {int(m): i for i, m in enumerate(MOSA_ORDER)}
    idx = [order[int(m)] for m in mosa_ids]
    t = np.transpose(tf[idx], (0, 2, 1))               # (n_mosa, n, 3)
    return np.ascontiguousarray(t).astype(np.complex128), np.asarray(mosa_ids, dtype=np.int64)


def build_physics_channel_basis(
    models: Any,
    whitening: MatrixWhitening,
    C_noise_ref: np.ndarray,
    freqs: np.ndarray,
    *,
    tdi_gen: str = "2.0",
    mosa_ids: tuple[int, ...] = (12, 23, 31, 13, 21, 32),
) -> PhysicsChannelBasis:
    """Build the basis on the grid `models` was constructed on.

    `C_noise_ref` must be the SAME matrix the whitener was factorised from, on the
    same grid, because the null direction and the whitened contractions have to
    agree with `L_ref`.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    n = int(freqs.shape[0])
    model_freqs = np.asarray(models.freqs, dtype=np.float64)
    if model_freqs.shape != freqs.shape or not np.allclose(model_freqs, freqs, atol=0.0, rtol=1e-15):
        raise ValueError(
            "build_physics_channel_basis: `models` were built on a different grid "
            f"({model_freqs.shape[0]} bins spanning "
            f"[{model_freqs[0]:.6g}, {model_freqs[-1]:.6g}]) than `freqs` "
            f"({n} bins spanning [{freqs[0]:.6g}, {freqs[-1]:.6g}]). The spline's "
            "edge knots are pinned to the model grid, so this is never harmless."
        )
    if whitening.L_ref.shape[0] != n:
        raise ValueError(
            f"whitener has {whitening.L_ref.shape[0]} bins, grid has {n}"
        )

    Li = whitening.L_ref_inv                            # (n, 3, 3)
    LiH = np.conjugate(np.swapaxes(Li, -1, -2))

    B = component_covariances_on_grid(models, n)
    B_tilde = np.einsum("nij,knjl,nml->knim", Li, B, np.conjugate(Li))
    B_norm = np.linalg.norm(B_tilde.reshape(3, n, 9), axis=-1)

    t_raw, ids = mosa_transfers_on_grid(models, freqs, tdi_gen, mosa_ids)
    t_tilde = np.einsum("nij,mnj->mni", Li, t_raw)
    t_norm2 = np.real(np.einsum("mni,mni->mn", np.conjugate(t_tilde), t_tilde))

    w, w_norm2, lam_ratio = null_direction_from_C_noise(C_noise_ref, whitening.L_ref)
    del LiH

    return PhysicsChannelBasis(
        freqs=freqs,
        B_tilde=B_tilde,
        B_norm=B_norm,
        t_tilde=t_tilde,
        t_norm2=t_norm2,
        mosa_ids=ids,
        null_dir_whitened=w,
        null_norm2=w_norm2,
        lam_ratio=lam_ratio,
        whitener_theta_noise_ref=np.asarray(whitening.theta_noise_ref, dtype=np.float64),
    )


def build_segmented_channel_bases(
    models: Any,
    metadata: Any,
    *,
    regularization_eps: float = 1e-6,
    diag_floor: float = SEGMENTED_DIAG_FLOOR,
) -> dict[str, Any]:
    """The cold-path build for the segmented run: both grids, one call.

    Returns `{"fine": (whitener, basis), "coarse": (whitener, basis),
    "C_noise_fine": ..., "C_noise_coarse": ...}`.

    `models` MUST be on the chunk's fine Fourier grid. The coarse quantities are
    the EXACT BIN MEAN of the fine ones over the partition (the same
    `segment_sum` the simulator and the reference use), so the coarse whitener
    is built from `C_bar` and not from `C(f_rep)`.
    """
    partition = metadata.freq.hybrid_partition()
    fine = partition.fine_freqs
    model_freqs = np.asarray(models.freqs, dtype=np.float64)
    if model_freqs.shape != fine.shape or not np.allclose(model_freqs, fine, atol=0.0, rtol=1e-15):
        raise ValueError(
            "build_segmented_channel_bases needs `models` on the chunk's fine "
            f"Fourier grid ({partition.n_fine} bins); got {model_freqs.shape[0]}."
        )

    n_oms = int(models.noise_oms.ndim)
    n_tm = int(models.noise_tm.ndim)
    theta_noise_ref = np.zeros(n_oms + n_tm, dtype=np.float64)
    C_fine = (
        np.asarray(models.noise_oms.compute_covariances(np.zeros(n_oms)))
        + np.asarray(models.noise_tm.compute_covariances(np.zeros(n_tm)))
    ).astype(np.complex128)

    # Exact bin mean, identical to `coarse_grain_C_jax`.
    counts = partition.n_per_bin.astype(np.float64)
    C_coarse = np.zeros((partition.n_cg, 3, 3), dtype=np.complex128)
    np.add.at(C_coarse, partition.assignment, C_fine)
    C_coarse /= counts[:, None, None]

    w_fine = MatrixWhitening.from_C_noise_ref(
        C_fine, fine, theta_noise_ref,
        regularization_eps=regularization_eps, diag_floor=diag_floor,
    )
    w_coarse = MatrixWhitening.from_C_noise_ref(
        C_coarse, partition.f_rep, theta_noise_ref,
        regularization_eps=regularization_eps, diag_floor=diag_floor,
    )

    mosa_ids = tuple(
        int(m) for m in (metadata.glitch.params or {}).get(
            "mosa_set", (12, 23, 31, 13, 21, 32)
        )
    ) or (12, 23, 31, 13, 21, 32)

    basis_fine = build_physics_channel_basis(
        models, w_fine, C_fine, fine, tdi_gen=metadata.tdi_gen, mosa_ids=mosa_ids,
    )
    # The coarse basis needs the same contractions bin-averaged onto the coarse
    # grid; build them from the fine model and reduce, so nothing is ever
    # evaluated at f_rep.
    basis_coarse = _coarsen_basis(
        basis_fine, w_coarse, C_coarse, partition, models, metadata, mosa_ids,
    )
    return {
        "fine": (w_fine, basis_fine),
        "coarse": (w_coarse, basis_coarse),
        "C_noise_fine": C_fine,
        "C_noise_coarse": C_coarse,
    }


def _coarsen_basis(
    basis_fine: PhysicsChannelBasis,
    w_coarse: MatrixWhitening,
    C_coarse: np.ndarray,
    partition: Any,
    models: Any,
    metadata: Any,
    mosa_ids: tuple[int, ...],
) -> PhysicsChannelBasis:
    """Coarse-grid basis, built by reducing FINE-grid quantities.

    Covariance-like objects (`B_k`) are bin-AVERAGED, which is the operation that
    matches how the data itself is pooled. Direction-like objects (`t_m`, and the
    null direction) are taken from `C_bar` / from the transfer evaluated at
    `f_rep`, because averaging a rapidly-rotating complex direction across a bin
    partially cancels it and a direction has no averaging convention anyway. The
    split is deliberate: only the pooled MOSA matched-filter channels are
    affected (`pack_device._derived_13_jax`), and they are fixed contractions
    fed to the network as input, not a likelihood term.
    """
    n_cg = partition.n_cg
    counts = partition.n_per_bin.astype(np.float64)
    Li = w_coarse.L_ref_inv

    B_fine_raw = component_covariances_on_grid(models, partition.n_fine)
    B_coarse_raw = np.zeros((3, n_cg, 3, 3), dtype=np.complex128)
    for k in range(3):
        acc = np.zeros((n_cg, 3, 3), dtype=np.complex128)
        np.add.at(acc, partition.assignment, B_fine_raw[k])
        B_coarse_raw[k] = acc / counts[:, None, None]
    B_tilde = np.einsum("nij,knjl,nml->knim", Li, B_coarse_raw, np.conjugate(Li))
    B_norm = np.linalg.norm(B_tilde.reshape(3, n_cg, 9), axis=-1)

    t_raw, ids = mosa_transfers_on_grid(models, partition.f_rep, metadata.tdi_gen, mosa_ids)
    t_tilde = np.einsum("nij,mnj->mni", Li, t_raw)
    t_norm2 = np.real(np.einsum("mni,mni->mn", np.conjugate(t_tilde), t_tilde))

    w, w_norm2, lam_ratio = null_direction_from_C_noise(C_coarse, w_coarse.L_ref)
    return PhysicsChannelBasis(
        freqs=partition.f_rep,
        B_tilde=B_tilde,
        B_norm=B_norm,
        t_tilde=t_tilde,
        t_norm2=t_norm2,
        mosa_ids=ids,
        null_dir_whitened=w,
        null_norm2=w_norm2,
        lam_ratio=lam_ratio,
        whitener_theta_noise_ref=np.asarray(w_coarse.theta_noise_ref, dtype=np.float64),
    )

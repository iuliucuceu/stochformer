"""Cold-path BUILDER for the physics contraction block.

Opt-in: nothing here runs unless a config asks for it, and the default embedder
path does not use it. Needs `backgrounds`. The env-neutral contract
(`ContractionBlock`, its validation and its npz round-trip) lives in
`data/contractions.py` so the TRAINER can load a block without importing this
package, whose `__init__` imports the writers (`offline_writer`,
`online_producer`), which turn `jax_enable_x64` on at import and would break
every Haiku conv. Same split as
`data/physics_channels.py` against `simulator/physics_channels.py`.

WHAT THE BLOCK IS
-----------------
`FreqSeriesEmbedder.extra_contractions` takes `(E, n_cg, 3, 3)` Hermitian
matrices and forms, per coarse bin,

    channel_e(f) = w_e(f) * Re tr(B_e^H S~) / (||B_e||_F  tr S~)

on the WHITENED, per-bin-scale-normalised matrix the front end rebuilds from the
stored nine channels. Two properties of that form drive every choice below:

1. **without a weight, any frequency envelope in `B_e` cancels exactly**, so an
   unweighted entry carries only `B_e`'s DIRECTION in the 9-real-dimensional
   space of Hermitian 3x3 matrices. With a weight it becomes the per-bin
   integrand of an INCOHERENT matched filter, so a sub-band mean is a partial
   `rho^2` and the token head's Linear over all K sub-bands can complete the
   band integral. The COHERENT matched filter is not available at all: it needs
   phase, and coarse-graining destroys phase by construction, which is the same
   reason `tau` cancels identically for a glitch.
2. **`use_invariants` still has to be on.** `tr`, `I2/tr^2` and `det/tr^3` are
   NONLINEAR in `S~` and cannot ride this slot, so only 10 of
   `data/physics_channels.py`'s 13 derived channels fit here.

COMPOSITION, E = 20 with the default (MOSA x beta) grid
------------------------------------------------------
    0-2    the three component SHAPES, `B_oms`, `B_tm`, `B_sig`, whitened.
           Reproduces `PhysicsChannelBasis`'s channels 3-5 exactly.
    3-8    the six MOSA glitch matched filters, `B = t~_m t~_m^H`. Exactly
           channels 6-11, because `tr(B^H S~) = t~^H S~ t~` and
           `||B||_F = ||t~||^2`.
    9      the null-mode projection, `B = w w^H` with `w = L_ref^H v_min`.
           Exactly channel 12. `lam_ratio` rides along as a coordinate row,
           because a null exists only below ~3.75 mHz and without it the network
           is left to infer from frequency where this channel means anything.
    10-13  the MBHB sky bank, `N_MBHB_BANK` = 4.
    14-19  the glitch matched-filter bank, `DEFAULT_BETA_MOSAS` x `N_BETA_BANK`
           = 1 x 6: one MOSA direction with six weights, i.e. the incoherent
           matched filter for a shapelet of decay time `beta_e`. The shapelet's
           only shape parameter is `beta` and it enters as a WEIGHT, not a
           direction, which is exactly what the weighted slot is for.

           BOTH AXES ARE CONFIGURABLE (`beta_mosa`, and `n_beta`/`beta_range`
           or an explicit `betas`), because glitches on MOSA 12 alone (the
           default) are a special case: the general-link glitch family draws
           from all six MOSAs with multiplicity up to `n_max`. The defaults
           give exactly the E = 20 layout above.

Weights are MAX-normalised by the embedder, so a row of ones reproduces the
unweighted channel bit-for-bit and one array carries both kinds.

The block does not depend on which transients a run injects (it is one
physics-informed embedder input, not a component-level ablation), which is why
the MBHB bank is built even on a run with no MBHB injector. Everything it needs
comes from `models`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..data.contractions import (  # noqa: F401  (re-exported for callers)
    BETA_BANK_RANGE,
    CONTRACTIONS_FILENAME,
    DEFAULT_BETA_MOSAS,
    N_BETA_BANK,
    N_MBHB_BANK,
    ContractionBlock,
    herm_to_vec,
    normalise_entries,
    resolve_beta_mosas,
    vec_to_herm,
)


# ---------------------------------------------------------------------------
# The MBHB sky bank
# ---------------------------------------------------------------------------

def mbhb_sky_bank(
    models: Any,
    whitening: Any,
    freqs: np.ndarray,
    *,
    tdi_gen: str = "2.0",
    t_obs_seconds: float,
    cos_inc: float = 0.5,
    n_sky: int = 96,
    n_epoch: int = 3,
    n_bank: int = N_MBHB_BANK,
    seed: int = 0,
) -> np.ndarray:
    """`(n_bank, n_cg, 3, 3)` Hermitian basis spanning the MBHB's channel content.

    For the (2,2) mode an MBHB is rank 1 per fine bin,
    `d(f) = A(f) e^{i Psi(f)} v(f)` with
    `v = F_+ (1 + cos^2 i)/2 + i cos(i) F_x`, so its contribution to the
    covariance is `|A|^2 v v^H`. The bank must therefore span
    `{v~ v~^H : sky, epoch}` with `v~ = L_ref^-1 v` the whitened direction, and
    the right object is a PCA over the ensemble of the VECTORISED members, per
    bin, NOT the mean `E[v v^H]` (which is just the isotropic response, and is
    already entry 2 of this block).

    **`n_bank = 4` is EXACT rather than a tolerance** wherever the null exists,
    and the reason is physics: 4 = 2^2, i.e. `v` lies in a 2-COMPLEX-dimensional
    subspace of C^3 as the sky varies, because in the long-wavelength limit the
    TDI null direction removes one complex dimension. It degrades exactly where
    the null stops existing (above ~5 mHz).

    `psi` and `cos_inc` are held fixed (`psi = 0`, `cos_inc` as given), and that
    costs nothing: `a_+` and `a_x` only re-mix `F_+` and `F_x`, both already
    orthogonal to the null, so freeing them cannot raise the span's dimension.

    The epoch is scanned because the constellation rotates (~1 deg per day) over
    the record; three epochs suffice because the span is already complete at
    each of them.
    """
    import jax.numpy as jnp

    from .mbhb_response import (
        build_orbital_quantities,
        frozen_link_kernel,
        tdi_transfer_links_to_xyz,
    )

    freqs = np.asarray(freqs, dtype=np.float64)
    n_cg = int(freqs.shape[0])
    t0_abs = float(models.t0_seconds)

    # A COARSE time grid: only the geometry at a handful of epochs is needed, so
    # there is no reason to build the MBHB's own dt = 10 s record here.
    n_t = max(int(n_epoch) * 8, 64)
    abs_times = t0_abs + np.linspace(0.0, float(t_obs_seconds), n_t)
    oq = build_orbital_quantities(models.noise_tm, abs_times)
    tdi = np.asarray(
        tdi_transfer_links_to_xyz(freqs, models.noise_tm, t0_abs, tdi_gen=str(tdi_gen))
    )                                                     # (n_cg, 3, 6)

    a_p = (1.0 + float(cos_inc) ** 2) / 2.0
    a_x = 1j * float(cos_inc)
    rng = np.random.default_rng(int(seed))
    ra = rng.uniform(0.0, 2.0 * np.pi, int(n_sky))
    dec = np.arcsin(rng.uniform(-1.0, 1.0, int(n_sky)))
    anchors = np.clip(
        (np.linspace(0.15, 0.85, int(n_epoch)) * n_t).astype(np.int64), 0, n_t - 1
    )

    Li = np.asarray(whitening.L_ref_inv)                  # (n_cg, 3, 3)
    V = np.empty((int(n_epoch) * int(n_sky), 3, n_cg), dtype=np.complex128)
    k = 0
    for ia in anchors:
        for s in range(int(n_sky)):
            gp, gx = frozen_link_kernel(
                jnp.asarray(freqs), jnp.asarray(ra[s]), jnp.asarray(dec[s]),
                jnp.asarray(int(ia)), oq,
            )
            ys = np.asarray(gp) * a_p + np.asarray(gx) * a_x      # (6, n_cg)
            v = np.einsum("fkl,lf->kf", tdi, ys)                  # (3, n_cg) XYZ
            V[k] = np.einsum("fij,jf->if", Li, v)                 # whitened
            k += 1

    out = np.zeros((int(n_bank), n_cg, 3, 3), dtype=np.complex128)
    for j in range(n_cg):
        # (N, 3, 3) rank-1 members, each Frobenius-normalised so that no single
        # loud sky position dominates the second moment.
        Bj = np.einsum("ni,nj->nij", V[:, :, j], np.conjugate(V[:, :, j]))
        nrm = np.linalg.norm(Bj.reshape(Bj.shape[0], 9), axis=1)
        Bj = Bj / np.maximum(nrm, 1e-300)[:, None, None]
        X = herm_to_vec(Bj)                                       # (N, 9) real
        _w, U = np.linalg.eigh(X.T @ X / X.shape[0])
        for e in range(int(n_bank)):
            out[e, j] = vec_to_herm(U[:, -1 - e])
    return out


# ---------------------------------------------------------------------------
# The glitch beta bank
# ---------------------------------------------------------------------------

def glitch_beta_weights(
    freqs: np.ndarray,
    t_norm2: np.ndarray,
    *,
    n_beta: int = N_BETA_BANK,
    beta_range: tuple[float, float] = BETA_BANK_RANGE,
    betas: Sequence[float] | None = None,
) -> tuple[np.ndarray, tuple[float, ...]]:
    """`(n_beta, n_cg)` matched-filter weights, plus the betas they belong to.

    `w_e(f) = |dnu~(f; beta_e)|^2 ||t~(f)||^2`. The `||t~||^2` factor is there
    because the channel divides by it, so including it makes the summed channel
    the (tr-normalised) matched-filter statistic rather than a
    direction-averaged one. `tau` and the amplitude are irrelevant: `|dnu~|` is
    exactly tau-independent (tau is a pure phase) and the weights are
    max-normalised downstream.

    SIX LOG-SPACED TEMPLATES rather than PCA components of the weight family,
    and the choice is deliberate: four PCA components would span the family
    more tightly than six templates, but PCA components are SIGNED, and a signed
    weight is not a matched filter, it is a basis element of a family. The "a
    sub-band mean is a partial rho^2" reading, and the interpretation of the
    channel as "the filter for a glitch of decay time beta_e", both require
    non-negativity; the extra templates are the price of keeping every channel
    interpretable.

    `betas` overrides `(n_beta, beta_range)` with an EXPLICIT grid, so a bank is
    not forced to be log-spaced over one interval: a glitch prior with a
    different `beta` range, or a hand-picked set, is expressible without a new
    code path. `t_norm2` is per-MOSA, so one call builds the weights for ONE
    direction; see `glitch_matched_filter_bank` for the (MOSA x beta) product.
    """
    from .glitch import shapelet_ft_jax

    freqs = np.asarray(freqs, dtype=np.float64)
    if betas is not None:
        b_arr = np.asarray([float(b) for b in betas], dtype=np.float64)
        if b_arr.size == 0:
            raise ValueError("betas was given but is empty.")
        if np.any(b_arr <= 0.0) or not np.all(np.isfinite(b_arr)):
            raise ValueError(f"every beta must be finite and > 0; got {list(b_arr)}")
    else:
        lo, hi = float(beta_range[0]), float(beta_range[1])
        if not 0.0 < lo <= hi:
            raise ValueError(f"beta_range must satisfy 0 < lo <= hi; got {beta_range}")
        b_arr = np.geomspace(lo, hi, int(n_beta))
    W = np.empty((b_arr.shape[0], freqs.shape[0]), dtype=np.float64)
    for e, b in enumerate(b_arr):
        dnu = np.asarray(shapelet_ft_jax(freqs, 0.0, 0.0, float(b)))
        W[e] = np.abs(dnu) ** 2 * np.asarray(t_norm2, dtype=np.float64)
    return W, tuple(float(b) for b in b_arr)


def glitch_matched_filter_bank(
    basis: Any,
    freqs: np.ndarray,
    *,
    mosas: Sequence[int] | int | str = DEFAULT_BETA_MOSAS,
    n_beta: int = N_BETA_BANK,
    beta_range: tuple[float, float] = BETA_BANK_RANGE,
    betas: Sequence[float] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """The (MOSA x beta) incoherent matched-filter bank: `(B, W, labels)` lists.

    One entry per `(m, beta)` pair: the SAME direction `B = t~_m t~_m^H` repeated
    across that MOSA's betas, each carrying its own weight
    `w(f) = |dnu~(f; beta)|^2 ||t~_m(f)||^2`. That factorisation is forced by the
    channel's algebra, not chosen: a shapelet's `beta` changes only the frequency
    ENVELOPE, and an envelope in `B` cancels exactly, so `beta` HAS to ride in
    the weight while the MOSA rides in the direction.

    WHY THIS IS A LIST OF MOSAs AND NOT A SCALAR. Glitches on MOSA 12 alone (the
    link-12 family) are covered by `(12,)`, the default; the general-link family
    draws from `mosa_set` (all six MOSAs unless configured) with multiplicity up
    to `n_max`, and a bank on one direction is then a filter for the wrong link
    5 times out of 6. Multiplicity itself needs nothing extra:
    the channel is LINEAR in `S~` and two simultaneous glitches add their
    covariances, so the per-MOSA entries of a superposition are the sum of the
    single-glitch values, which the token head's Linear can already combine.

    COST, because it is `len(mosas) * n_beta` entries and the front end
    dominates the embedder's forward FLOPs: every entry adds one channel to
    `init_conv`'s input, i.e. `k_init * C[0]` MACs per coarse bin. At `mosas` =
    all six and `n_beta` = 6 that is 36 entries against the default 6, taking
    `FreqSeriesEmbedder.n_input_features` from 35 to 65, so it roughly doubles
    the FIRST conv and leaves the rest of the trunk alone. It is not free, and
    it is not the default.
    """
    ids = [int(x) for x in np.asarray(basis.mosa_ids).reshape(-1)]
    sel = resolve_beta_mosas(mosas, ids)
    t = np.asarray(basis.t_tilde, dtype=np.complex128)              # (m, n_cg, 3)
    Bs: list[np.ndarray] = []
    Ws: list[np.ndarray] = []
    labels: list[str] = []
    for m in sel:
        j = ids.index(m)
        Bm = np.einsum("ni,nj->nij", t[j], np.conjugate(t[j]))
        Wb, betas_used = glitch_beta_weights(
            freqs, np.asarray(basis.t_norm2[j]),
            n_beta=int(n_beta), beta_range=beta_range, betas=betas,
        )
        for e, b in enumerate(betas_used):
            Bs.append(Bm.copy())
            Ws.append(Wb[e])
            labels.append(f"glitch_mosa{m}_beta{b:.3g}")
    return Bs, Ws, labels


# ---------------------------------------------------------------------------
# The whole block
# ---------------------------------------------------------------------------

def build_contraction_block(
    models: Any,
    whitening: Any,
    C_noise_ref: np.ndarray,
    freqs: np.ndarray,
    *,
    t_obs_seconds: float,
    tdi_gen: str = "2.0",
    mosa_ids: tuple[int, ...] = (12, 23, 31, 13, 21, 32),
    beta_mosa: Any = DEFAULT_BETA_MOSAS,
    n_mbhb_bank: int = N_MBHB_BANK,
    n_beta: int = N_BETA_BANK,
    beta_range: tuple[float, float] = BETA_BANK_RANGE,
    betas: Sequence[float] | None = None,
    n_sky: int = 96,
    n_epoch: int = 3,
    cos_inc: float = 0.5,
    seed: int = 0,
) -> ContractionBlock:
    """Build the whole block on the COARSE grid `freqs`.

    `whitening` and `C_noise_ref` must be the SAME pair the shards were written
    with, on the same grid: the channel contracts against the whitened matrix the
    front end rebuilds, so a different whitener is a different basis and the
    block would be silently meaningless.

    THE GLITCH BANK IS (MOSA x beta) AND BOTH AXES ARE FREE. `beta_mosa` takes
    an int, a list, or `"all"` (default `(12,)`); `betas` overrides the
    `(n_beta, beta_range)` log-spaced grid with an explicit one. The defaults
    give E = 20, entries 14-19 on MOSA 12 (the module docstring's layout).
    Widening either axis costs `len(mosas) * n_beta` embedder input channels;
    see `glitch_matched_filter_bank`.
    """
    from .physics_channels import build_physics_channel_basis

    freqs = np.asarray(freqs, dtype=np.float64)
    n_cg = int(freqs.shape[0])
    basis = build_physics_channel_basis(
        models, whitening, C_noise_ref, freqs, tdi_gen=str(tdi_gen),
        mosa_ids=tuple(int(m) for m in mosa_ids),
    )

    Bs: list[np.ndarray] = []
    Ws: list[np.ndarray] = []
    labels: list[str] = []
    ones = np.ones(n_cg, dtype=np.float64)

    # 1. the three component shapes. Already whitened by the basis builder.
    for k, name in enumerate(("oms", "tm", "signal")):
        Bs.append(np.asarray(basis.B_tilde[k], dtype=np.complex128))
        Ws.append(ones.copy())
        labels.append(f"component_{name}")

    # 2. the six MOSA glitch matched filters, B = t~ t~^H.
    t = np.asarray(basis.t_tilde, dtype=np.complex128)          # (m, n_cg, 3)
    for k, m in enumerate(basis.mosa_ids):
        Bs.append(np.einsum("ni,nj->nij", t[k], np.conjugate(t[k])))
        Ws.append(ones.copy())
        labels.append(f"mosa_{int(m)}")

    # 3. the null-mode projection, B = w w^H.
    w = np.asarray(basis.null_dir_whitened, dtype=np.complex128)   # (n_cg, 3)
    Bs.append(np.einsum("ni,nj->nij", w, np.conjugate(w)))
    Ws.append(ones.copy())
    labels.append("null_mode")

    # 4. the MBHB sky bank.
    if int(n_mbhb_bank) > 0:
        bank = mbhb_sky_bank(
            models, whitening, freqs, tdi_gen=str(tdi_gen),
            t_obs_seconds=float(t_obs_seconds), cos_inc=float(cos_inc),
            n_sky=int(n_sky), n_epoch=int(n_epoch), n_bank=int(n_mbhb_bank),
            seed=int(seed),
        )
        for e in range(int(n_mbhb_bank)):
            Bs.append(bank[e])
            Ws.append(ones.copy())
            labels.append(f"mbhb_sky_pc{e}")

    # 5. the glitch matched-filter bank: `len(beta_mosa)` directions x betas.
    # `n_beta <= 0` with no explicit `betas` (or an empty `beta_mosa`) drops the
    # bank entirely and keeps the same first 14 entries.
    if int(n_beta) > 0 or betas is not None:
        Bb, Wbb, lab = glitch_matched_filter_bank(
            basis, freqs, mosas=beta_mosa, n_beta=int(n_beta),
            beta_range=beta_range, betas=betas,
        )
        Bs.extend(Bb)
        Ws.extend(Wbb)
        labels.extend(lab)

    # 6. extra coordinate rows. `lam_ratio` is theta-independent and says WHERE
    # the null-mode channel means anything: a null exists only below ~3.75 mHz,
    # and above ~5 mHz the noise covariance is full rank.
    #
    # LOG10 AND RESCALED, not raw. `lam_ratio` spans many decades, and a
    # coordinate channel is fed straight into `init_conv` beside `log10 f` and
    # `1/sqrt(N_j)`, both O(1). The embedder's own row 0
    # (`embedding/freq_series.py`) is rescaled to [-1, 1] for exactly this reason
    # ("an O(1) input keeps `init_conv`'s effective learning rate on this channel
    # comparable to the data channels'"), and
    # `PhysicsChannelBasis.embedder_constants` already passes log10 of this
    # quantity rather than the ratio. The map `clip(log10, -12, 0) / 12` has
    # fixed, interpretable endpoints rather than run-dependent ones; the 1e-30
    # floor and the clip guard a zero ratio.
    grid_extra = (
        np.clip(np.log10(np.maximum(np.asarray(basis.lam_ratio, dtype=np.float64), 1e-30)),
                -12.0, 0.0) / 12.0
    )[None, :]

    # MAX-NORMALISE THE WEIGHTS HERE TOO, not only in the embedder. The raw
    # matched-filter weights `|dnu~|^2 ||t~||^2` are huge in SI units, which
    # float64 holds fine but which is a needless overflow trap in the sidecar the
    # moment anyone changes units, and makes the block impossible to eyeball.
    # The embedder's own normalisation is then IDEMPOTENT, and a row of ones
    # still means "unweighted". With the default bank the normalised weights
    # stay far above float32's minimum normal, so nothing underflows when the
    # embedder casts them.
    _W = np.stack(Ws).astype(np.float64)
    _W = _W / np.maximum(_W.max(axis=1, keepdims=True), 1e-300)

    # `.check()` FIRST, on the raw entries, so the Hermiticity gate still sees
    # what was actually built and can catch a structural defect; `.hermitised()`
    # SECOND, so what lands on disk is exactly Hermitian on every device. The
    # whitening congruence `L^-1 C L^-H` loses digits of symmetry at the
    # ill-conditioned band edges (the residue grows like cond(L^-1)^2), enough
    # to turn a 1-ulp asymmetry in the component covariances into a failed
    # Hermiticity check on another device. Both steps are exact no-ops on the
    # channel: it takes `Re tr(B^H S~)` against a Hermitian `S~`.
    return ContractionBlock(
        B=normalise_entries(np.stack(Bs).astype(np.complex128)),
        W=_W,
        labels=tuple(labels),
        grid_extra=grid_extra,
        grid_extra_labels=("lam_ratio",),
        freqs=freqs,
    ).check().hermitised()

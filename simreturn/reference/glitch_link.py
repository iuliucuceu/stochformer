"""Which MOSA's transfer the glitch-aware reference likelihoods should use.

Single resolver shared by L1 (`noncentral_wishart`) and L2 (`marginal_wishart`)
so the two can never disagree about the glitch's location or geometry, the same
way `simulator/noise.compute_total_covariance` is the one covariance assembler
shared by the simulator and the references.

The likelihood MATH is unchanged by any of this. Both L1 and L2 model **exactly
one** glitch, and for one glitch on any single MOSA:

  * the waveform is still `TF_mosa(f) · Δν̃(f;τ,Δv̇,β) / √t_obs`,
  * exactly one XYZ component of `TF_mosa` is identically zero (structural: the
    third Michelson does not use that arm, and this survives unequal arms), so
    `M_cg` stays rank <= 2 and L1's `log_0f1_tilde_rank2` path remains exact,
  * L2's `p = 2` Gauss-Newton linearisation is untouched.

So generalising from "link 12, equal arms" to "any MOSA, any arms" really is
plumbing: which `(3, n_fine)` array goes in.

What is NOT covered: two or more simultaneous glitches on DIFFERENT arms. That
spans all three channels, makes `M_cg` rank 3, and needs a `₀F̃₁` of a full 3x3
matrix argument (L1) / a `p > 2` per-MOSA parameter block (L2). Both builders
refuse that case loudly rather than silently mismodel it.

Conditioning on the location
----------------------------
The returned likelihood is conditional on a KNOWN MOSA. That is the right object
for agreement tests (the obs sidecar records the injected
`mosa_id`, so an MCMC on that obs conditions on the truth exactly as it already
conditions on the injected `τ`). If a future run wants the location treated as
unknown, the two clean options are a discrete marginalisation (log-sum-exp of
this likelihood over the 6 MOSAs with a uniform weight) or a 3rd glitch θ
component; `glitch_tf_xyz_all_mosas` returns the whole `(6, 3, n_fine)` stack so
either is a small step from here. Neither is chosen for you.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


#: Families whose glitch waveform is the link-12 equal-arm closed form.
LEGACY_LINK12_FAMILIES: tuple[str, ...] = ("muratore_shapelet",)
#: Families whose waveform reads a column of the general TM link -> XYZ transfer.
GENERAL_LINK_FAMILIES: tuple[str, ...] = ("muratore_shapelet_general",)


def glitch_tf_xyz_all_mosas(
    models: Any,
    fine_freqs: np.ndarray,
    tdi_gen: str = "2.0",
) -> np.ndarray:
    """``(6, 3, n_fine)`` TM single-link → XYZ transfer on the FINE grid.

    `models` is the reference likelihood's coarse-grid `SimulatorModels`; only
    its light-travel times and `t0_seconds` are used, so the transfer lands on
    `fine_freqs` at the same epoch and geometry as the noise model.
    """
    from ..simulator.templates import compute_tm_link_transfer_xyz_on_grid

    return compute_tm_link_transfer_xyz_on_grid(
        fine_freqs, models.noise_tm.ltt, models.t0_seconds, tdi_gen=tdi_gen,
    )


def configured_mosa_set(metadata: Any) -> tuple[int, ...]:
    """The MOSAs the run's simulator could have put a glitch on."""
    params = dict(getattr(metadata.glitch, "params", {}) or {})
    raw = params.get("mosa_set", (12,))
    ids = tuple(int(m) for m in np.atleast_1d(np.asarray(raw)).ravel())
    return ids if ids else (12,)


def assert_single_glitch(metadata: Any) -> None:
    """Refuse `n_max > 1`: rank-3 `M` / `p > 2` are not derived.

    A run may inject at most one glitch per sample for the glitch-aware
    references to apply. Glitch-MARGINALISED runs (`likelihood: "background"`)
    are unaffected and never call this.
    """
    n_max = int(getattr(metadata.glitch, "n_max", 0) or 0)
    if n_max > 1:
        raise NotImplementedError(
            f"glitch-aware reference likelihoods model EXACTLY ONE glitch, but "
            f"glitch.n_max={n_max}. Two glitches on the same arm would still be "
            "rank <= 2, but on DIFFERENT arms M_cg becomes rank 3 and needs a "
            "0F1-tilde of a full 3x3 matrix argument (L1) / a per-MOSA parameter "
            "block (L2). Neither is derived. Use likelihood='background' (glitch "
            "marginalised at sim time) for multi-glitch runs."
        )


def resolve_glitch_tf_xyz(
    metadata: Any,
    models: Any,
    fine_freqs: np.ndarray,
    *,
    mosa_id: int | None = None,
) -> tuple[np.ndarray | None, int, str]:
    """Resolve the glitch transfer for a run's configured family.

    Returns `(tf_xyz, resolved_mosa_id, provenance)`:

    * `tf_xyz is None` means "use the link-12 equal-arm closed form": the
      legacy families take that branch so their numbers stay bit-identical to
      the chains already on disk (the closed form is rebuilt with the same float
      ops inside the consuming builder, not re-derived here).
    * otherwise `tf_xyz` is `(3, n_fine)` complex, column `resolved_mosa_id` of
      the general unequal-arm transfer.

    `mosa_id` selects the location. When omitted it is inferred from the run's
    `glitch.params.mosa_set` if that has exactly one entry; if the run could
    have placed the glitch on several MOSAs, the caller must say which (the
    injected value is in the obs sidecar's `glitch_params[..., 3]`, see
    `glitch_mosa_from_obs`).
    """
    assert_single_glitch(metadata)

    family = getattr(metadata.glitch, "family", None)
    mosa_set = configured_mosa_set(metadata)

    if mosa_id is None:
        if len(set(mosa_set)) == 1:
            resolved = int(mosa_set[0])
        else:
            raise ValueError(
                "the glitch location is ambiguous: this run's "
                f"glitch.params.mosa_set = {list(mosa_set)}, so the reference "
                "likelihood cannot infer which MOSA the obs glitch sat on. Pass "
                "`glitch_mosa=<id>` explicitly — the injected value is recorded "
                "in the obs sidecar as glitch_params[0, 3] (helper: "
                "reference.glitch_link.glitch_mosa_from_obs). To treat the "
                "location as unknown instead, marginalise this likelihood over "
                "the 6 MOSAs (uniform log-sum-exp) or add it to theta; neither "
                "is done for you."
            )
    else:
        resolved = int(mosa_id)
        if resolved not in mosa_set:
            raise ValueError(
                f"glitch_mosa={resolved} is not in the run's configured "
                f"mosa_set {list(mosa_set)}; the obs cannot contain a glitch "
                "there."
            )

    if family in GENERAL_LINK_FAMILIES:
        from ..simulator.glitch_general_link import mosa_column

        tf_all = glitch_tf_xyz_all_mosas(models, fine_freqs, metadata.tdi_gen)
        tf = np.ascontiguousarray(tf_all[mosa_column(resolved)])
        return tf, resolved, f"general_link[mosa={resolved}]"

    if family in LEGACY_LINK12_FAMILIES or family is None:
        if resolved != 12:
            raise ValueError(
                f"glitch family {family!r} only models MOSA 12 (hard-coded "
                f"equal-arm closed form) but MOSA {resolved} was requested. Use "
                "family='muratore_shapelet_general' to place glitches on other "
                "MOSAs."
            )
        return None, 12, "link12_closed_form"

    raise ValueError(
        f"unknown glitch family {family!r} for a glitch-aware reference "
        f"likelihood; known: {LEGACY_LINK12_FAMILIES + GENERAL_LINK_FAMILIES}"
    )


def glitch_mosa_from_obs(obs_path: str | Path) -> int:
    """Read the injected `mosa_id` out of an obs sidecar npz.

    Convenience for MCMC drivers: the writer stores the per-slot glitch draw as
    `glitch_params[slot, 3]` alongside `glitch_mask`. Raises if the obs has no
    active glitch (a glitch-free obs needs the central-Wishart reference, not a
    glitch-aware one).
    """
    with np.load(str(obs_path), allow_pickle=False) as npz:
        if "glitch_params" not in npz.files or "glitch_mask" not in npz.files:
            raise KeyError(
                f"{obs_path} carries no glitch_mask/glitch_params: it was written "
                "by a glitch-free config, so use likelihood='background'."
            )
        mask = np.atleast_1d(np.asarray(npz["glitch_mask"]).ravel())
        params = np.asarray(npz["glitch_params"]).reshape(-1, 4)
    active = np.flatnonzero(mask)
    if active.size == 0:
        raise ValueError(
            f"{obs_path} contains no active glitch (mask all False); a "
            "glitch-aware reference likelihood does not apply to it."
        )
    if active.size > 1:
        raise NotImplementedError(
            f"{obs_path} contains {active.size} active glitches; the glitch-aware "
            "references model exactly one (see assert_single_glitch)."
        )
    return int(round(float(params[active[0], 3])))


__all__ = [
    "GENERAL_LINK_FAMILIES",
    "LEGACY_LINK12_FAMILIES",
    "assert_single_glitch",
    "configured_mosa_set",
    "glitch_mosa_from_obs",
    "glitch_tf_xyz_all_mosas",
    "resolve_glitch_tf_xyz",
]

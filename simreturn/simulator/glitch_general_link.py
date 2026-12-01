"""Shapelet glitch injector on ANY MOSA, with unequal-arm (Keplerian) orbits.

Sibling of ``glitch.ShapeletInjector`` (``family: muratore_shapelet``, link 12
and equal arms only); this one is selected by ``family:
muratore_shapelet_general``.

What changes
------------
The shapelet itself (``glitch.shapelet_ft_jax``, Muratore et al. 2025,
[arXiv:2505.19870](https://arxiv.org/abs/2505.19870)) is **identical**. Only
the single-link → TDI transfer differs:

* ``ShapeletInjector`` hard-codes the paper's closed form at a single scalar
  arm light-travel time ``T_arm``, valid for MOSA 12 and equal arms only::

      TF_X = exp(-8iTw) (-1 + exp(4iTw))^2 ;  TF_Y = 8 exp(-4iTw) sin(2Tw) sin(Tw) ;  TF_Z = 0

* ``GeneralLinkShapeletInjector`` reads column ``mosa_id`` of the
  ``(nf, 3, 6)`` transfer matrix ``backgrounds.tdi.compute_tdi_tf_tm``, which
  is general in the six arm light-travel times and therefore valid for
  **unequal (Keplerian) arms and all six MOSAs**. This is the *same* matrix
  the TM noise model already uses internally, so the glitch and the TM
  noise it rides on can never disagree about the constellation geometry.

The closed form is a special case, not an independent model: in the equal-arm
limit column ``'12'`` of ``compute_tdi_tf_tm`` reproduces it to float64
precision (``TF_Z == 0`` exactly). That parity is pinned by
``tests/test_glitch_general_link.py``, so switching family cannot silently
change the physics of an existing run.

Consequences worth knowing
--------------------------
* ``TF_Z = 0`` for MOSA 12 is **structural**, not an equal-arm artefact (the Z
  Michelson does not use that arm). Each MOSA drives exactly two of the three
  XYZ channels and leaves the third exactly zero:
  ``{12, 21} → X, Y`` · ``{23, 32} → Y, Z`` · ``{31, 13} → Z, X``.
* Within an arm the two directions are nearly degenerate below a few mHz (the
  ratio ``|TF_X(12) / TF_X(21)|`` stays near 1 there and falls towards the top
  of the band), so 6 MOSAs give ~3 distinguishable morphologies there, not 6
  (``test_arm_is_identifiable_but_direction_is_nearly_degenerate``).
* Keplerian vs equal-arm changes the transfer by a fraction of a percent below
  ~7 mHz and by a few percent at the top of the band, mostly through the
  mean-arm offset (the L3 ``L/c`` against the Keplerian mean); the genuine
  cross-link spread is a few tenths of a percent.

The transfer matrix is a **cold-path** input: ``build_simulator_context`` (or its
segmented sibling)
computes it once on the simulator's fine grid at the same ``t0`` the noise
models use, and hands it in. Size is ``6 x 3 x n_fine`` complex128 = 8.3 MB at
``n_fine = 28970``.

Reference likelihoods
---------------------
Both glitch-aware references work with this family for **one glitch on any
MOSA**: L1 (``reference/noncentral_wishart.py``) and L2
(``reference/marginal_wishart.py``) take the same ``(3, n_fine)`` column through
``reference/glitch_link.py::resolve_glitch_tf_xyz``, so an explicit-glitch MCMC
stays available. The math is untouched, because one glitch on any MOSA leaves one
XYZ component identically zero and therefore keeps ``M_cg`` rank <= 2 (L1) and
``p = 2`` (L2). Those builders refuse ``glitch.n_max > 1``, where two glitches on
different arms would make ``M_cg`` rank 3. Glitch-marginalised runs
(``glitch.in_theta: false``, central-Wishart background reference) never build a
glitch waveform at all and are unaffected either way.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .glitch import (
    GLITCH_REGISTRY,
    ShapeletInjector,
    ShapeletPriors,
    shapelet_ft_jax,
)


#: MOSA (column) order of ``backgrounds.tdi.compute_tdi_tf_tm``'s last axis.
#: Mirrors ``backgrounds.tdi.mosa_order``; ``assert_mosa_order()`` verifies the
#: two agree, so a backgrounds-side reordering can never silently permute the
#: links (which would inject a glitch on the wrong arm with no error).
MOSA_ORDER: tuple[int, ...] = (12, 23, 31, 13, 21, 32)

#: All six MOSAs, the natural default for this family.
ALL_MOSAS: tuple[int, ...] = MOSA_ORDER


def assert_mosa_order() -> None:
    """Raise if ``backgrounds.tdi.mosa_order`` no longer matches ``MOSA_ORDER``."""
    from backgrounds import tdi

    found = tuple(int(m) for m in tdi.mosa_order)
    if found != MOSA_ORDER:
        raise RuntimeError(
            "backgrounds.tdi.mosa_order has changed: expected "
            f"{MOSA_ORDER}, found {found}. The glitch link transfer is indexed "
            "by this order; refusing to run rather than inject on the wrong arm."
        )


def mosa_column(mosa_id: int | float) -> int:
    """Column index into the ``(6, 3, nf)`` transfer for a MOSA id."""
    m = int(round(float(mosa_id)))
    if m not in MOSA_ORDER:
        raise ValueError(f"Unknown MOSA id {mosa_id!r}; expected one of {MOSA_ORDER}")
    return MOSA_ORDER.index(m)


class GeneralLinkShapeletInjector(ShapeletInjector):
    """Muratore shapelet on an arbitrary MOSA, arbitrary (unequal) arms.

    Host-side draws are **inherited verbatim** from ``ShapeletInjector``:
    ``N_i ~ Poisson(rate_hz * t_obs)`` clipped to ``n_max`` (exactly ``n_max``
    under ``count_mode="exact"``), then
    ``(tau, log dv, beta)`` from ``priors`` and ``mosa_id`` uniform over
    ``mosa_set``. Only ``delta_z_jax`` is overridden. Keeping one sampler
    means the prior semantics and the RNG consumption order are identical to
    the link-12 family, so a run can switch to this injector without its draw
    sequence moving.
    """

    name = "muratore_shapelet_general"
    #: Unlike the link-12 family, no equal-arm requirement.
    requires_equal_arm_orbits = False
    #: Tells ``build_simulator_context`` to precompute the link transfer.
    needs_link_transfer = True

    def __init__(
        self,
        rate_hz: float,
        n_max: int,
        T_arm: float,
        tm_link_transfer_xyz: np.ndarray,
        channel_basis_mat: np.ndarray | None = None,
        mosa_set: Sequence[int] | Sequence[str] = ALL_MOSAS,
        priors: ShapeletPriors | None = None,
        count_mode: str = "poisson",
    ) -> None:
        assert_mosa_order()

        # ShapeletInjector.__init__ deliberately refuses any MOSA other than 12
        # (its hard-coded link-12 transfer would otherwise produce silently
        # wrong physics). Construct through the value it accepts, then install
        # the real set: `sample_params` reads `self.mosa_ids` at call time.
        super().__init__(
            rate_hz=rate_hz,
            n_max=n_max,
            T_arm=T_arm,
            channel_basis_mat=channel_basis_mat,
            mosa_set=(12,),
            priors=priors,
            count_mode=count_mode,
        )

        ids = tuple(int(m) for m in mosa_set)
        if not ids:
            raise ValueError("mosa_set must be non-empty")
        for m in ids:
            if m not in MOSA_ORDER:
                raise ValueError(f"Unknown MOSA id {m!r}; expected one of {MOSA_ORDER}")
        self.mosa_ids = ids

        tf = np.asarray(tm_link_transfer_xyz)
        if tf.ndim != 3 or tf.shape[0] != 6 or tf.shape[1] != 3:
            raise ValueError(
                "tm_link_transfer_xyz must have shape (6, 3, n_fine) in "
                f"backgrounds MOSA order {MOSA_ORDER}; got {tf.shape}"
            )
        #: ``(6, 3, n_fine)`` complex TM single-link → XYZ transfer.
        self.tm_link_transfer_xyz = tf.astype(np.complex128, copy=True)

    # --- transfer accessor (cold path: checks / plots) --------------------

    def tf_xyz_for_mosa(self, fine_freqs: Any, mosa_id: int | float) -> np.ndarray:
        """``(3, n_fine)`` XYZ transfer for one MOSA (pre channel rotation)."""
        n_fine = int(np.asarray(fine_freqs).shape[0])
        if self.tm_link_transfer_xyz.shape[-1] != n_fine:
            raise ValueError(
                f"link transfer was built on {self.tm_link_transfer_xyz.shape[-1]} "
                f"fine bins but {n_fine} were requested; rebuild the context"
            )
        return self.tm_link_transfer_xyz[mosa_column(mosa_id)]

    # --- JAX-side --------------------------------------------------------

    def delta_z_jax(
        self,
        fine_freqs: Any,
        mask_i: Any,
        params_i: Any,
        t_obs: float,
    ) -> Any:
        import jax
        import jax.numpy as jnp

        tf_links = jnp.asarray(self.tm_link_transfer_xyz)  # (6, 3, n_fine)
        if tf_links.shape[-1] != fine_freqs.shape[0]:
            raise ValueError(
                f"link transfer has {tf_links.shape[-1]} fine bins but the "
                f"context grid has {fine_freqs.shape[0]}; rebuild the context"
            )

        inv_sqrt_t = 1.0 / jnp.sqrt(t_obs)
        cb = jnp.asarray(self.channel_basis_mat)           # (3, 3) complex128
        ids = jnp.asarray(MOSA_ORDER, dtype=jnp.int32)     # (6,)

        def _per_slot(m: Any, p: Any) -> Any:
            tau, log_dv, beta = p[0], p[1], p[2]
            # p[3] carries the MOSA id (12.0, 23.0, ...) exactly in float64.
            matches = ids == jnp.round(p[3]).astype(jnp.int32)   # (6,) bool
            col = jnp.argmax(matches)
            # Fail-to-zero on an id outside MOSA_ORDER (unreachable: the
            # host-side sampler only writes validated ids, and inactive slots
            # carry 0.0 and are killed by `m` anyway). Preferred over letting
            # `argmax`'s all-False fallback inject on MOSA 12 unannounced.
            keep = matches.any().astype(jnp.float64) * m.astype(jnp.float64)

            dnu = shapelet_ft_jax(fine_freqs, tau, log_dv, beta)  # (n_fine,)
            tf_xyz = jnp.take(tf_links, col, axis=0)              # (3, n_fine)
            xyz = tf_xyz * dnu[None, :] * inv_sqrt_t              # (3, n_fine)
            channel = cb @ xyz                                    # (3, n_fine)
            return channel * keep.astype(channel.dtype)

        contribs = jax.vmap(_per_slot)(mask_i, params_i)  # (n_max, 3, n_fine)
        return jnp.sum(contribs, axis=0)


GLITCH_REGISTRY[GeneralLinkShapeletInjector.name] = GeneralLinkShapeletInjector


__all__ = [
    "ALL_MOSAS",
    "MOSA_ORDER",
    "GeneralLinkShapeletInjector",
    "assert_mosa_order",
    "mosa_column",
]

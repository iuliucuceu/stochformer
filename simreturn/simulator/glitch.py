"""Glitch injection on the fine-grid simulator path.

This module provides two-sided injectors:

* **Host-side** (``sample_params``): pure NumPy, runs once per batch before
  the JAX hot path. Returns ``(mask, params)`` arrays describing each
  sample's per-slot glitch population (zero-padded up to ``n_max``).
* **JAX-side** (``delta_z_jax``): pure JAX, runs inside ``jax.vmap``.
  Returns the additive complex Fourier-domain contribution
  ``δz(3, n_fine)`` that gets summed into the noise+signal draw ``z`` in
  ``simulate.py`` before the periodogram is formed.

Physics for the shapelet families is taken **verbatim** from Muratore et al. 2025
(arXiv:2505.19870); the port follows ``glitch_shapelet_analytical_waveform.py`` in
the ``artifacts`` clone (``artifacts/code/utility_funcs/glitch_code/``).
``ShapeletInjector`` implements link 12 only (TDI 2.0; the per-slot ``mosa_id``
is not branched on); all six MOSAs and unequal arms are
``glitch_general_link.GeneralLinkShapeletInjector``.

Normalisation contract: ``z(3, n_fine)`` in ``simulate.py`` is drawn so
that ``<z[i,f] z[j,f]*> = C_ij(f)`` (PSD-amplitude units). The artifact's
``Δν̃(f)`` is the continuous-time Fourier transform (strain·s). The
deterministic glitch contribution is scaled by ``1/√t_obs``::

    δz(f) = (channel_basis @ TF_link(f)) · Δν̃(f) / √t_obs

This is checked end-to-end in ``tests/test_glitch_injection_endtoend.py``.

**This is √2 BELOW the noise footing, deliberately kept.** ``C`` is a ONE-SIDED
cross-PSD matrix in ``backgrounds``' own periodogram convention
(``backgrounds/psd.py:178``: ``x_tf = fft(wd*x)*sqrt(2/(k2*fs))``), i.e. the
noise satisfies ``z = sqrt(2/T)·X(f)``. A deterministic transient on the SAME
footing would enter as ``sqrt(2/T)·X``, not ``X/sqrt(T)``, so the injected
glitch power is **2× low** and the matched-filter SNR² is 2× low for the
``log_dv`` it is drawn at.

The simulator and BOTH reference likelihoods (``reference/marginal_wishart.py``
uses the identical ``1/√t_obs``) share the convention, so they agree with each
other; the effect is that the injected glitch population is milder than the
``log_dv`` bounds nominally imply.

The code keeps it: changing it would break the reproducibility of existing glitch
shards and their reference posteriors, for a factor that is degenerate with an
amplitude prior that was never calibrated anyway. Instead the √2 is folded into
``log_dv``: the prior bounds carry ``+ln(√2) = +0.3466`` relative to the physical
amplitude they describe, and any re-derivation against the Armano / Muratore LPF
distribution must start from that offset.

Per-slot parameter layout (``glitch_params[..., g, :]`` columns)::

    0: tau_seconds      : trigger time, uniform in [tau_low, tau_high] (default
                          [0, t_obs]; [-k·β, tau_high] under tau_low_beta_multiple)
    1: log_dv_natural   : natural log of Δv̇ amplitude (LISA strain-rate)
    2: beta_seconds     : shapelet decay scale
    3: mosa_id          : int-as-float (12.0 for the link-12 family)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import numpy as np


# Glitch-param layout. Keep in sync with the docstring above and with
# `DatasetShard.glitch_params` (core/contracts.py).
N_GLITCH_PARAMS: int = 4
GLITCH_PARAM_NAMES: tuple[str, ...] = ("tau", "log_dv", "beta", "mosa_id")


class GlitchInputs(NamedTuple):
    """Host-side container for per-batch glitch metadata.

    ``mask`` is the ground truth of "did slot g hold an active glitch?";
    ``params`` holds the actual parameters (zero-padded in inactive slots).
    Both have a leading batch axis of length ``N`` and a ``n_max`` slot axis
    (the segmented draw, ``simulate_segmented.sample_segmented_glitch_inputs``,
    adds an ``n_seg`` axis between them); the JAX-side ``delta_z_jax`` is called
    per-sample inside vmap with the slot axis kept.
    """

    mask: np.ndarray    # (N, n_max) bool
    params: np.ndarray  # (N, n_max, N_GLITCH_PARAMS) float64

    @classmethod
    def empty(cls, n_samples: int, n_max: int = 0) -> "GlitchInputs":
        """Zero-filled inputs, used when ``rate_hz == 0`` (NullInjector)."""
        n_max = max(int(n_max), 0)
        return cls(
            mask=np.zeros((n_samples, n_max), dtype=np.bool_),
            params=np.zeros((n_samples, n_max, N_GLITCH_PARAMS), dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# JAX-side analytic shapelet + TDI 2.0 link-12 transfer
# ---------------------------------------------------------------------------

def shapelet_ft_jax(freqs: Any, tau: Any, log_dv: Any, beta: Any) -> Any:
    """Analytic frequency-domain shapelet for a single glitch.

    Direct JAX port of ``glitch_shapelet_analytical_waveform.py:319`` (the
    ``artifacts`` clone)::

        Δν̃_s(f) = -2 · exp(Δv) · β / (i·c·2πf)
                  · exp(-i·τ·2πf)
                  / (-i + β·2πf)²

    Inputs:
        freqs:  (n_fine,) real frequency grid [Hz], strictly positive
        tau:    () scalar, trigger time [s]
        log_dv: () scalar, natural log of Δv̇ amplitude
        beta:   () scalar, shapelet decay scale [s]

    Returns ``(n_fine,)`` complex JAX array (continuous-FT units, strain·s).
    """
    import jax.numpy as jnp
    from .templates import C_LIGHT_M_PER_S

    two_pi_f = 2.0 * jnp.pi * freqs
    denom = (-1j + beta * two_pi_f) ** 2
    phase = jnp.exp(-1j * tau * two_pi_f)
    return -2.0 * jnp.exp(log_dv) * beta / (1j * C_LIGHT_M_PER_S * two_pi_f) * phase / denom


def tdi2_link12_xyz_jax(freqs: Any, T_arm: float) -> Any:
    """TDI 2.0 single-link transfer for a glitch on MOSA 12 → (X, Y, Z).

    Direct JAX port of the second_gen branch at
    ``glitch_shapelet_analytical_waveform.py:335-337`` (the ``artifacts`` clone)::

        TF_X^(12)(f) = exp(-8iT·2πf) · (-1 + exp(4iT·2πf))²
        TF_Y^(12)(f) =  8 · exp(-4iT·2πf) · sin(2T·2πf) · sin(T·2πf)
        TF_Z^(12)(f) =  0

    Returns ``(3, n_fine)`` complex JAX array. The leading axis is the XYZ
    channel; the ordering matches ``simulate.py``'s ``z(3, n_fine)``.
    """
    import jax.numpy as jnp

    two_pi_f_T = 2.0 * jnp.pi * freqs * T_arm
    tfx = jnp.exp(-8j * two_pi_f_T) * (-1.0 + jnp.exp(4j * two_pi_f_T)) ** 2
    tfy = 8.0 * jnp.exp(-4j * two_pi_f_T) * jnp.sin(2.0 * two_pi_f_T) * jnp.sin(two_pi_f_T)
    tfz = jnp.zeros_like(tfx)
    return jnp.stack([tfx, tfy, tfz], axis=0)


# ---------------------------------------------------------------------------
# Abstract injector
# ---------------------------------------------------------------------------

class GlitchInjector(ABC):
    """Abstract glitch injector. Subclass and register in ``GLITCH_REGISTRY``.

    Two class-level capability flags let the cold path (``build_simulator_
    context``) reason about a family *before* constructing it:

    * ``requires_equal_arm_orbits``: the family's transfer assumes a single
      scalar arm light-travel time, so the run must use
      ``orbits.kind="equal_arm"``. True for ``ShapeletInjector`` (hard-coded
      Muratore closed form), False for the general-link family.
    * ``needs_link_transfer``: the family consumes the precomputed
      ``(6, 3, n_fine)`` TM single-link → XYZ transfer matrix, which the cold
      path must build and pass as ``tm_link_transfer_xyz``.
    """

    name: str = "<abstract>"
    n_max: int = 0
    n_params_per_glitch: int = N_GLITCH_PARAMS
    requires_equal_arm_orbits: bool = False
    needs_link_transfer: bool = False

    @abstractmethod
    def sample_params(
        self,
        rng: np.random.Generator,
        n_samples: int,
        t_obs: float,
    ) -> GlitchInputs:
        """Host-side draw of glitch population for a batch of ``n_samples``."""

    @abstractmethod
    def delta_z_jax(
        self,
        fine_freqs: Any,
        mask_i: Any,
        params_i: Any,
        t_obs: float,
    ) -> Any:
        """JAX-side per-sample contribution. Shape ``(3, n_fine)`` complex.

        Pure JAX; runs inside ``jax.vmap``. ``mask_i`` and ``params_i`` are
        single-sample slices (slot axis kept).
        """

    def tf_xyz_for_mosa(self, fine_freqs: Any, mosa_id: int | float) -> Any:
        """``(3, n_fine)`` XYZ single-link transfer for one MOSA, pre channel
        rotation. Cold path only (diagnostics / SNR plots); the hot path builds
        the same quantity inside ``delta_z_jax``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not expose a per-MOSA transfer."
        )


# ---------------------------------------------------------------------------
# NullInjector
# ---------------------------------------------------------------------------

class NullInjector(GlitchInjector):
    """No-op injector. Selected when ``rate_hz == 0`` or ``family is None``."""

    name = "null"
    n_max = 0

    def sample_params(
        self,
        rng: np.random.Generator,  # noqa: ARG002
        n_samples: int,
        t_obs: float,  # noqa: ARG002
    ) -> GlitchInputs:
        return GlitchInputs.empty(n_samples, n_max=0)

    def delta_z_jax(
        self,
        fine_freqs: Any,
        mask_i: Any,  # noqa: ARG002
        params_i: Any,  # noqa: ARG002
        t_obs: float,  # noqa: ARG002
    ) -> Any:
        import jax.numpy as jnp
        n_fine = fine_freqs.shape[0]
        return jnp.zeros((3, n_fine), dtype=jnp.complex128)

    def tf_xyz_for_mosa(self, fine_freqs: Any, mosa_id: int | float) -> Any:  # noqa: ARG002
        import jax.numpy as jnp
        return jnp.zeros((3, fine_freqs.shape[0]), dtype=jnp.complex128)


# ---------------------------------------------------------------------------
# Muratore shapelet injector
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShapeletPriors:
    """Priors for the Muratore shapelet glitch.

    `beta_log_uniform` (default False: a linear draw) makes β LOG-uniform over
    `[beta_low, beta_high]`, i.e. `log10 β ~ U(log10 beta_low, log10
    beta_high)`, which matches a θ that carries `log10 β` (the explicit-glitch
    mode, `glitch_inputs_from_theta`).

    `tau_low_beta_multiple` (default None: the fixed `tau_low`) makes the τ lower
    edge PER-GLITCH: `τ ~ U[-k·β, tau_high]` with `k` the multiple. That is the
    segmented convention: τ is measured from the CHUNK's start and may be
    negative, so a glitch that began before the chunk contributes only its tail.
    Setting it also changes the host-side draw ORDER (β must be drawn before τ),
    so it is opt-in: configs without it keep their RNG stream.
    """

    tau_low: float = 0.0          # seconds; unused under tau_low_beta_multiple
    tau_high: float | None = None  # None → t_obs (full segment)
    log_dv_low: float = -35.0     # natural log of Δv̇
    log_dv_high: float = -20.0
    beta_low: float = 1.0         # seconds
    beta_high: float = 1.0e5
    beta_log_uniform: bool = False
    tau_low_beta_multiple: float | None = None

    def to_dict(self) -> dict:
        out = {
            "tau_low": float(self.tau_low),
            "tau_high": (None if self.tau_high is None else float(self.tau_high)),
            "log_dv_low": float(self.log_dv_low),
            "log_dv_high": float(self.log_dv_high),
            "beta_low": float(self.beta_low),
            "beta_high": float(self.beta_high),
            "beta_log_uniform": bool(self.beta_log_uniform),
        }
        if self.tau_low_beta_multiple is not None:
            out["tau_low_beta_multiple"] = float(self.tau_low_beta_multiple)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ShapeletPriors":
        tlbm = d.get("tau_low_beta_multiple")
        return cls(
            tau_low=float(d.get("tau_low", 0.0)),
            tau_high=(None if d.get("tau_high") is None else float(d["tau_high"])),
            log_dv_low=float(d.get("log_dv_low", -35.0)),
            log_dv_high=float(d.get("log_dv_high", -20.0)),
            beta_low=float(d.get("beta_low", 1.0)),
            beta_high=float(d.get("beta_high", 1.0e5)),
            beta_log_uniform=bool(d.get("beta_log_uniform", False)),
            tau_low_beta_multiple=(None if tlbm is None else float(tlbm)),
        )


# MOSA IDs we know about. `ShapeletInjector` implements link 12 only.
_KNOWN_MOSA_IDS: tuple[int, ...] = (12, 21, 13, 31, 23, 32)


class ShapeletInjector(GlitchInjector):
    """Muratore et al. 2025 shapelet, link-12 only, TDI 2.0.

    Host-side draws ``N_i ~ Poisson(rate_hz · t_obs)`` clipped to ``n_max``
    (exactly ``n_max`` under ``count_mode="exact"``);
    each accepted glitch's ``(τ, log Δv̇, β, mosa_id)`` is drawn from
    ``priors`` (mosa_id is a uniform pick from ``mosa_set``).

    JAX-side computes the link-12 XYZ contribution and rotates into the
    simulator's channel basis via ``channel_basis_mat`` (identity for
    XYZ/X, ``backgrounds.tdi.aet_mat`` for AET/A).

    For unequal (Keplerian) arms and/or MOSAs other than 12, use
    ``glitch_general_link.GeneralLinkShapeletInjector`` (family
    ``muratore_shapelet_general``), which reads the general
    ``backgrounds.tdi.compute_tdi_tf_tm`` matrix instead of this closed form
    and reduces to it exactly in the equal-arm limit.
    """

    name = "muratore_shapelet"
    #: The closed form below assumes one scalar arm light-travel time.
    requires_equal_arm_orbits = True

    def __init__(
        self,
        rate_hz: float,
        n_max: int,
        T_arm: float,
        channel_basis_mat: np.ndarray | None = None,
        mosa_set: Sequence[int] | Sequence[str] = (12,),
        priors: ShapeletPriors | None = None,
        count_mode: str = "poisson",
    ) -> None:
        if rate_hz < 0.0:
            raise ValueError(f"rate_hz must be >= 0, got {rate_hz}")
        if count_mode not in ("poisson", "exact"):
            raise ValueError(
                f"count_mode must be 'poisson' or 'exact', got {count_mode!r}"
            )
        if n_max < 1:
            raise ValueError(
                f"ShapeletInjector requires n_max >= 1 (got {n_max}). Use NullInjector "
                "for the no-glitch case."
            )
        mosa_ids = tuple(int(m) for m in mosa_set)
        for m in mosa_ids:
            if m not in _KNOWN_MOSA_IDS:
                raise ValueError(f"Unknown MOSA id {m!r}; expected one of {_KNOWN_MOSA_IDS}")
        # Only link 12 is implemented here; anything else would silently use the
        # link-12 transfer and produce wrong physics, so refuse loudly.
        if any(m != 12 for m in mosa_ids):
            raise NotImplementedError(
                "ShapeletInjector only implements link 12 in v1. Multi-MOSA "
                "support is reserved for a future change (see project plan)."
            )
        self.rate_hz = float(rate_hz)
        self.n_max = int(n_max)
        self.T_arm = float(T_arm)
        self.mosa_ids = mosa_ids
        self.count_mode = str(count_mode)
        self.priors = priors if priors is not None else ShapeletPriors()
        # Default to XYZ identity rotation.
        if channel_basis_mat is None:
            channel_basis_mat = np.eye(3, dtype=np.complex128)
        cb = np.asarray(channel_basis_mat)
        if cb.shape != (3, 3):
            raise ValueError(f"channel_basis_mat must be (3, 3); got {cb.shape}")
        self.channel_basis_mat = cb.astype(np.complex128, copy=True)

    # --- host-side -------------------------------------------------------

    def sample_params(
        self,
        rng: np.random.Generator,
        n_samples: int,
        t_obs: float,
    ) -> GlitchInputs:
        n_samples = int(n_samples)
        n_max = int(self.n_max)
        mask = np.zeros((n_samples, n_max), dtype=np.bool_)
        params = np.zeros((n_samples, n_max, N_GLITCH_PARAMS), dtype=np.float64)

        if (self.rate_hz <= 0.0 and self.count_mode != "exact") or n_max == 0:
            return GlitchInputs(mask=mask, params=params)

        if self.count_mode == "exact":
            # EXACTLY n_max glitches on every sample (explicit-glitch validation
            # run): every sample carries a glitch so its (log_dv, β) is defined.
            counts = np.full(n_samples, n_max, dtype=np.int64)
        else:
            # N_i ~ Poisson(λ · t_obs), clip to n_max (the marginalisation runs).
            lam = float(self.rate_hz) * float(t_obs)
            counts = rng.poisson(lam=lam, size=n_samples).astype(np.int64)
            counts = np.minimum(counts, n_max)

        tau_high = self.priors.tau_high if self.priors.tau_high is not None else float(t_obs)
        tau_low = float(self.priors.tau_low)
        ldv_low, ldv_high = float(self.priors.log_dv_low), float(self.priors.log_dv_high)
        beta_low, beta_high = float(self.priors.beta_low), float(self.priors.beta_high)
        mosa_choices = np.asarray(self.mosa_ids, dtype=np.float64)

        # Vectorise the per-glitch draws over an indicator grid (samples × slots).
        slot_idx = np.arange(n_max)[None, :]  # (1, n_max)
        active = slot_idx < counts[:, None]   # (N, n_max) bool
        n_active = int(active.sum())
        if n_active == 0:
            return GlitchInputs(mask=mask, params=params)

        def _draw_betas() -> np.ndarray:
            if self.priors.beta_log_uniform:
                # log10 β ~ U(log10 beta_low, log10 beta_high)  ⇒  β log-uniform.
                return 10.0 ** rng.uniform(
                    np.log10(beta_low), np.log10(beta_high), size=n_active
                )
            return rng.uniform(beta_low, beta_high, size=n_active)

        k_tau = self.priors.tau_low_beta_multiple
        if k_tau is None:
            # Default order (τ, log Δv̇, β): do not reorder, existing shards are
            # reproducible only if the stream is consumed identically.
            taus = rng.uniform(tau_low, tau_high, size=n_active)
            ldvs = rng.uniform(ldv_low, ldv_high, size=n_active)
            betas = _draw_betas()
        else:
            # Segmented convention: τ ~ U[-k·β, tau_high] per glitch, so β first.
            betas = _draw_betas()
            taus = rng.uniform(-float(k_tau) * betas, tau_high, size=n_active)
            ldvs = rng.uniform(ldv_low, ldv_high, size=n_active)
        mosa_pick = rng.choice(mosa_choices, size=n_active)

        flat_params = np.zeros((n_samples * n_max, N_GLITCH_PARAMS), dtype=np.float64)
        flat_active = active.reshape(-1)
        flat_params[flat_active, 0] = taus
        flat_params[flat_active, 1] = ldvs
        flat_params[flat_active, 2] = betas
        flat_params[flat_active, 3] = mosa_pick
        params = flat_params.reshape(n_samples, n_max, N_GLITCH_PARAMS)
        mask = active

        return GlitchInputs(mask=mask, params=params)

    # --- transfer accessor (cold path: checks / plots) --------------------

    def tf_xyz_for_mosa(self, fine_freqs: Any, mosa_id: int | float = 12) -> Any:  # noqa: ARG002
        """Link-12 closed form at ``self.T_arm``. ``mosa_id`` is ignored:
        this family only ever populates MOSA 12 (enforced in ``__init__``)."""
        import jax.numpy as jnp
        return tdi2_link12_xyz_jax(jnp.asarray(fine_freqs), self.T_arm)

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

        inv_sqrt_t = 1.0 / jnp.sqrt(t_obs)
        cb = jnp.asarray(self.channel_basis_mat)  # (3, 3) complex128

        def _per_slot(m: Any, p: Any) -> Any:
            tau, log_dv, beta = p[0], p[1], p[2]
            # p[3] is mosa_id, not branched on (link 12 only).
            dnu = shapelet_ft_jax(fine_freqs, tau, log_dv, beta)        # (n_fine,)
            tf_xyz = tdi2_link12_xyz_jax(fine_freqs, self.T_arm)          # (3, n_fine)
            xyz = tf_xyz * dnu[None, :] * inv_sqrt_t                      # (3, n_fine)
            channel = cb @ xyz                                            # (3, n_fine)
            return channel * m.astype(channel.dtype)

        contribs = jax.vmap(_per_slot)(mask_i, params_i)  # (n_max, 3, n_fine)
        return jnp.sum(contribs, axis=0)


# ---------------------------------------------------------------------------
# Registry and factory
# ---------------------------------------------------------------------------

GLITCH_REGISTRY: dict[str, type[GlitchInjector]] = {
    "null": NullInjector,
    "muratore_shapelet": ShapeletInjector,
}


def _register_optional_families() -> None:
    """Import sibling modules that self-register into ``GLITCH_REGISTRY``.

    Kept lazy so ``glitch.py`` stays import-cycle-free: the general-link module
    subclasses ``ShapeletInjector`` and therefore imports *this* module.
    """
    from . import glitch_general_link  # noqa: F401  (registers on import)


def resolve_injector_cls(family: str | None) -> type[GlitchInjector] | None:
    """Registry lookup WITHOUT constructing.

    Lets the cold path inspect a family's capability flags
    (``requires_equal_arm_orbits``, ``needs_link_transfer``) before deciding
    what to precompute. Returns ``None`` for the no-glitch families.
    """
    if family is None or family == "null":
        return None
    _register_optional_families()
    cls = GLITCH_REGISTRY.get(family)
    if cls is None:
        raise KeyError(
            f"Unknown glitch family {family!r}; registered: {sorted(GLITCH_REGISTRY)}"
        )
    return None if cls is NullInjector else cls


def make_injector(
    family: str | None,
    *,
    rate_hz: float = 0.0,
    n_max: int = 0,
    T_arm: float | None = None,
    channel_basis_mat: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    tm_link_transfer_xyz: np.ndarray | None = None,
) -> GlitchInjector:
    """Factory: build an injector from a config-level family + params dict.

    Argument resolution:
      - ``family is None``, ``rate_hz == 0`` or ``n_max == 0`` ⇒ ``NullInjector``
        (cheap path).
      - ``family == "muratore_shapelet"``: requires ``T_arm`` (seconds), pulls
        ``mosa_set`` and ``prior`` (or ``priors``) from ``params``. Link 12 and
        equal arms only.
      - ``family == "muratore_shapelet_general"``: additionally requires
        ``tm_link_transfer_xyz``, the ``(6, 3, n_fine)`` TM single-link → XYZ
        transfer from ``templates.compute_tm_link_transfer_xyz``. Any MOSA,
        any (unequal) arms. ``mosa_set`` defaults to all six.
    """
    params = dict(params or {})

    if family is None or family == "null" or rate_hz <= 0.0 or n_max == 0:
        return NullInjector()

    _register_optional_families()
    cls = GLITCH_REGISTRY.get(family)
    if cls is None:
        raise KeyError(
            f"Unknown glitch family {family!r}; registered: {sorted(GLITCH_REGISTRY)}"
        )

    if cls is NullInjector:
        return NullInjector()

    from .glitch_general_link import ALL_MOSAS, GeneralLinkShapeletInjector

    if cls is GeneralLinkShapeletInjector:
        if T_arm is None:
            raise ValueError(
                "GeneralLinkShapeletInjector requires `T_arm` (arm light-travel "
                "time in seconds; provenance only, the transfer comes from "
                "`tm_link_transfer_xyz`)."
            )
        if tm_link_transfer_xyz is None:
            raise ValueError(
                "family='muratore_shapelet_general' requires "
                "`tm_link_transfer_xyz` — the (6, 3, n_fine) TM single-link → "
                "XYZ transfer from "
                "`templates.compute_tm_link_transfer_xyz(models, tdi_gen)`. "
                "`build_simulator_context` supplies it automatically; bare "
                "callers must build it themselves."
            )
        prior_block = params.get("prior") or params.get("priors") or {}
        return GeneralLinkShapeletInjector(
            rate_hz=rate_hz,
            n_max=n_max,
            T_arm=float(T_arm),
            tm_link_transfer_xyz=tm_link_transfer_xyz,
            channel_basis_mat=channel_basis_mat,
            mosa_set=params.get("mosa_set", ALL_MOSAS),
            priors=(ShapeletPriors.from_dict(prior_block) if prior_block else ShapeletPriors()),
            count_mode=str(params.get("count_mode", "poisson")),
        )

    if cls is ShapeletInjector:
        if T_arm is None:
            raise ValueError(
                "ShapeletInjector requires `T_arm` (arm light-travel time in seconds)."
            )
        mosa_set = params.get("mosa_set", (12,))
        prior_block = params.get("prior") or params.get("priors") or {}
        priors = ShapeletPriors.from_dict(prior_block) if prior_block else ShapeletPriors()
        return ShapeletInjector(
            rate_hz=rate_hz,
            n_max=n_max,
            T_arm=float(T_arm),
            channel_basis_mat=channel_basis_mat,
            mosa_set=mosa_set,
            priors=priors,
            count_mode=str(params.get("count_mode", "poisson")),
        )

    # Generic fallback for future families: pass params through verbatim.
    return cls(**params)  # type: ignore[call-arg]


def glitch_inputs_from_theta(
    schema: Any,
    thetas: np.ndarray,
    t_obs: float,
    tau_rng: np.random.Generator,
    *,
    mosa_id: float = 12.0,
    tau_low: float = 0.0,
    tau_high: float | None = None,
) -> GlitchInputs:
    """Build EXACTLY-1-glitch ``GlitchInputs`` from a batch of θ vectors.

    Used by the OPT-IN explicit-glitch mode (``glitch.in_theta: true``). The
    shapelet's ``(log_dv, β)`` are read straight
    from each sample's own θ draw via the schema's ``glitch`` group:

        log_dv = θ[..., idx('log_dv')]           (natural log of Δv̇)
        β      = 10 ** θ[..., idx('log_beta')]   (seconds; θ carries log10 β)

    so ``θ_glitch`` is GUARANTEED to be a genuine prior sample and the injected
    glitch matches θ exactly (no draw/copy round-trip). ``τ`` is dropped from θ
    (the L1 likelihood is τ-free), so it is drawn fresh per sample here and
    marginalised at sim time. ``mosa_id`` is fixed (12.0 by default).

    The glitch group enters θ only in this explicit mode; the marginalisation
    runs never call this.
    """
    idx_log_dv = schema.index_of("log_dv")
    idx_log_beta = schema.index_of("log_beta")
    thetas = np.asarray(thetas)
    n = int(thetas.shape[0])
    log_dv = thetas[:, idx_log_dv].astype(np.float64)
    beta = 10.0 ** thetas[:, idx_log_beta].astype(np.float64)
    th = float(tau_high) if tau_high is not None else float(t_obs)
    taus = tau_rng.uniform(float(tau_low), th, size=n)
    mask = np.ones((n, 1), dtype=np.bool_)
    params = np.zeros((n, 1, N_GLITCH_PARAMS), dtype=np.float64)
    params[:, 0, 0] = taus
    params[:, 0, 1] = log_dv
    params[:, 0, 2] = beta
    params[:, 0, 3] = float(mosa_id)
    return GlitchInputs(mask=mask, params=params)


def channel_basis_mat_for(channels: str) -> np.ndarray:
    """Return the (3, 3) complex rotation that maps XYZ → channel basis.

    Used at context-build time so the injector's δz is in the same basis as
    the simulator's ``z``.

    - ``"XYZ"`` or ``"X"`` ⇒ identity (z is in XYZ basis).
    - ``"AET"`` or ``"A"`` ⇒ ``backgrounds.tdi.aet_mat``.
    """
    if channels in ("XYZ", "X"):
        return np.eye(3, dtype=np.complex128)
    if channels in ("AET", "A"):
        from backgrounds import tdi
        return np.asarray(tdi.aet_mat, dtype=np.complex128)
    raise ValueError(f"Unknown channels {channels!r}; expected X / XYZ / A / AET")

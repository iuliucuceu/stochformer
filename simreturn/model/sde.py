"""SDE wrapper around scoresbibm.init_sde_related.

We re-export it under our own name and also produce a `DiffusionMetadata`
instance so the exact sampling schedule can be reconstructed from a
checkpoint without re-running `init_sde_related`.
"""

from __future__ import annotations

from typing import Any

from ..core.metadata import DiffusionMetadata


def init_sde(
    data: Any,
    sde_name: str = "vpsde",
    beta_min: float = 0.01,
    beta_max: float = 10.0,
    sigma_min: float = 0.01,
    sigma_max: float = 10.0,
    T_min: float = 1e-5,
    T_max: float = 1.0,
    scale_min: float | None = None,
) -> tuple[Any, float, float, Any, Any, DiffusionMetadata]:
    """Build an SDE + weight_fn + output_scale_fn matching scoresbibm.

    Returns `(sde, T_min, T_max, weight_fn, output_scale_fn, diffusion_metadata)`.
    The last element is what the trainer stashes inside the checkpoint.

    `scale_min` is forwarded to `scoresbibm.methods.sde.init_sde_related`'s
    `output_scale_fn` clamp. When `None`, uses scoresbibm's SDE-specific
    default (0 for VPSDE, 1e-3 for VESDE). For VESDE runs with very low
    `sigma_min` (e.g. 1e-4, 1e-7), set this explicitly to match the
    marginal_variance(t) floor so the score network's output_scale doesn't
    blow up at t → T_min.
    """
    from scoresbibm.methods.sde import init_sde_related

    kwargs: dict[str, float] = {
        "beta_min": beta_min,
        "beta_max": beta_max,
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "T_min": T_min,
        "T_max": T_max,
    }
    if scale_min is not None:
        kwargs["scale_min"] = float(scale_min)
    sde, T_min_out, T_max_out, _weight_fn, output_scale_fn = init_sde_related(
        data, name=sde_name, **kwargs
    )

    # scoresbibm's weight_fn returns shape (B, 1), but
    # probjax.denoising_score_matching_loss multiplies it against the
    # per-sample summed-loss tensor of shape (B, 1, 1) at axis=-2. Without
    # this reshape, (B,1)*(B,1,1) numpy-broadcasts to (B, B, 1), an outer
    # product across the batch, and the loss decouples into <w>·<L>
    # instead of <w·L>, blowing up by ~σ_t² · 1/σ_t² ≈ 1e7 for VESDE with
    # σ_min=1e-4, σ_max=10.
    def weight_fn(t):
        return _weight_fn(t).reshape(-1, 1, 1)
    # Resolve the scale_min actually used: scoresbibm defaults to 0 for VPSDE
    # and 1e-3 for VESDE if not passed.
    scale_min_resolved = (
        float(scale_min) if scale_min is not None
        else (0.0 if sde_name.lower() == "vpsde" else 1e-3)
    )
    diffusion_metadata = DiffusionMetadata(
        sde_name=sde_name,
        beta_min=beta_min,
        beta_max=beta_max,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        T_min=T_min_out,
        T_max=T_max_out,
        scale_min=scale_min_resolved,
    )
    return sde, T_min_out, T_max_out, weight_fn, output_scale_fn, diffusion_metadata


def sde_init_params_for(metadata: DiffusionMetadata, data: Any) -> dict:
    """Return the kwargs to pass to `init_sde_related` so we can rebuild the SDE
    from a stored DiffusionMetadata."""
    return {
        "data": data,
        "name": metadata.sde_name,
        "beta_min": metadata.beta_min,
        "beta_max": metadata.beta_max,
        "sigma_min": metadata.sigma_min,
        "sigma_max": metadata.sigma_max,
        "T_min": metadata.T_min,
        "T_max": metadata.T_max,
        "scale_min": metadata.scale_min,
    }

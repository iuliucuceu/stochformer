"""Pickle-based checkpoint save/load with model rehydration.

A checkpoint is a single pickle of a `core.contracts.ModelCheckpoint`:

    - params              (JAX PyTree)
    - token_metadata      (TokenMetadata)
    - simulation_metadata (SimulationMetadata used to train)
    - diffusion_metadata  (DiffusionMetadata)
    - z_score             (ZScore instance, picklable)
    - ref_log_psd         (numpy array or None)
    - matrix_whitening    (MatrixWhitening or None)
    - data_layout         (the shard layout string)
    - training_config     (dict snapshot)
    - step, best_loss
    - ema_params          (weight-EMA PyTree or None)
    - schema_version

`load_checkpoint(path)` returns the `ModelCheckpoint`. JAX closures are not
pickled, so `rebuild_apply_fn(ckpt)` rebuilds `(init_fn, apply_fn)` from the
stored metadata; the ZScore pickles cleanly and needs no restore step.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import jax.numpy as jnp

from ..core.contracts import ModelCheckpoint


def save_checkpoint(path: str | Path, ckpt: ModelCheckpoint) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(ckpt, f)


def load_checkpoint(path: str | Path) -> ModelCheckpoint:
    with open(path, "rb") as f:
        return pickle.load(f)


def _cfg_shim_from_training_config(tcfg: dict) -> Any:
    """A lightweight attribute-access view over the stored training_config dict.

    `get_objective` + `Objective.build_path` read scalar fields (objective,
    path_kind, sde_name, sigma_min/max, scale_min, ot_sigma_min, ...) by
    attribute. Checkpoints from before the FM / dual objectives lack their
    fields; the objectives code reads them with getattr defaults, so such a
    checkpoint resolves to the DSM objective and rebuilds the network it was
    trained with.
    """
    from types import SimpleNamespace

    return SimpleNamespace(**dict(tcfg))


def rebuild_apply_fn(ckpt: ModelCheckpoint) -> tuple[Any, Any]:
    """Rebuild `(init_fn, apply_fn)` from a checkpoint, objective-aware.

    The network architecture (schema, embedder, transformer config) comes from
    `ckpt.token_metadata` + the training_config snapshot. The OUTPUT head(s) and
    their scaling come from the run's objective (`model.objectives`):
      - DSM: single score head, output_scale_fn = the SDE's sqrt(Var) clamp.
      - FM/dual: velocity / denoiser / raw-score heads with the path-aware
        scaling, selected by `token_metadata.head_spec`.

    Checkpoints without an objective field or a head_spec resolve to the DSM
    objective and head_spec=None (the single_score branch).
    """
    from ..model.objectives import get_objective
    from ..model.score_network import build_score_network

    schema = ckpt.simulation_metadata.schema
    n_cg = ckpt.simulation_metadata.freq.n_cg
    tcfg = ckpt.training_config
    cfg = _cfg_shim_from_training_config(tcfg)

    # Build the path through the objective (DSM -> init_sde + its scale_fn;
    # FM/dual -> the analytic path + path-aware score scaling). The sde_data
    # seed only affects the VESDE empirical-p0 init, which does not enter the
    # output scaling, so a zeros placeholder is enough.
    data = jnp.zeros((2, schema.theta_dim + n_cg, 1), dtype=jnp.float32)
    objective = get_objective(cfg)
    path = objective.build_path(data, cfg)

    # head_spec is authoritative from the checkpoint (None on legacy ckpts ->
    # single_score); fall back to the objective's head_spec for safety.
    head_spec = getattr(ckpt.token_metadata, "head_spec", None)
    if head_spec is None:
        head_spec = objective.head_spec(cfg)

    init_fn, apply_fn, _ = build_score_network(
        schema=schema, n_cg=n_cg,
        embedder_cls=ckpt.token_metadata.embedder_cls_name,
        embedder_kwargs=ckpt.token_metadata.embedder_extra_kwargs,
        token_dim=ckpt.token_metadata.token_dim,
        condition_token_dim=int(tcfg.get("condition_token_dim", 16)),
        time_embedding_dim=int(tcfg.get("time_embedding_dim", 128)),
        num_heads=int(tcfg.get("num_heads", 4)),
        num_layers=int(tcfg.get("num_layers", 4)),
        attn_size=int(tcfg.get("attn_size", 32)),
        widening_factor=int(tcfg.get("widening_factor", 4)),
        output_scale_fn=objective.head_output_scale_fn(path, cfg),
        attention_mask_mode=str(tcfg.get("attention_mask_mode", "full")),
        head_spec=head_spec,
        # Legacy checkpoints have no key -> True (heads always existed there).
        emit_data_score_heads=bool(tcfg.get("emit_data_score_heads", True)),
    )
    return init_fn, apply_fn

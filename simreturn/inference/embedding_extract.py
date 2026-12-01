"""Generic, embedder-agnostic extraction of the network's view of x.

L-C2ST (v1 in `sbi_checks`, v2 in `lc2st2`) conditions its classifier on a
summary of the observation x. The most faithful summary is the one the trained
posterior network itself computes: the data embedder's output. This module
exposes that as a single function, `data_embedding(ckpt, x_list)`, that is
resolved entirely from the checkpoint and never hardcodes an embedder class.

Why this stays embedding-agnostic:
  - the embedder class + kwargs + token_dim come from `ckpt.token_metadata`;
  - the standalone embedder transform (`build_data_embedder_fn`) is built with
    the exact same construction as the full network, so the checkpoint's
    embedder params load by name with no class-specific code;
  - if a future embedder cannot be matched (renamed scope, structural change),
    we fall back to an embedder-INDEPENDENT band-moment summary, so the
    diagnostic keeps running and its tests never depend on a specific embedder.

The preprocessing reuses the canonical inference path
(`sampling._preprocess_x_obs_xyz`, or `_preprocess_x_obs_segmented` on the
segmented layouts) and the trained z-score (`ckpt.z_score`), so the embedder
sees exactly the input distribution it was trained on. `sampling`'s exact
embedder cache reuses `_extract_embedder_params`.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np

_logger = logging.getLogger(__name__)


def _flat_zscored_data_blocks(ckpt: Any, x_list: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess + z-score each observation into the network's flat data block.

    Returns `(flats, data_node_id)` with `flats` of shape `(B, n_data)` and
    `data_node_id` of shape `(n_data,)` (the per-element z-score band ids).
    Supports `matrix9_xyz` and the segmented layouts; `periodogram_1ch` raises
    NotImplementedError, since that single-channel path has no separable
    multi-channel embedder worth conditioning on.
    """
    from ..core.contracts import SEGMENTED_LAYOUTS
    from .sampling import (
        _preprocess_x_obs_segmented, _preprocess_x_obs_xyz, resolve_node_id,
    )

    layout = getattr(ckpt, "data_layout", "periodogram_1ch")
    schema = ckpt.simulation_metadata.schema

    # Segmented layouts. Two things this must do as the sampling path does:
    #   * `_preprocess_x_obs_segmented`, not `_preprocess_x_obs_xyz`: the segmented
    #     obs file stores the PACKED, z-scored block as `x`, and that preprocessor
    #     is the one that inverts the packer's z-score (so what comes back here is
    #     un-z-scored, matching the XYZ path's contract).
    #   * `resolve_node_id`, not `make_node_id`: on a segmented layout
    #     `make_node_id` gives one node per BAND, i.e. per CHUNK, against the
    #     packer's per-CHANNEL nodes, so the z-score would be indexed by segment
    #     number.
    if layout in SEGMENTED_LAYOUTS:
        theta_dim = schema.theta_dim
        data_nid = np.asarray(resolve_node_id(ckpt))[theta_dim:]
        flats = []
        for x in x_list:
            flat = np.asarray(_preprocess_x_obs_segmented(np.asarray(x), ckpt)).reshape(-1)
            if flat.shape[0] != data_nid.shape[0]:
                raise ValueError(
                    f"data_embedding (segmented): flat data block ({flat.shape[0]}) "
                    f"does not match the z-score node_id grid ({data_nid.shape[0]})."
                )
            flats.append(np.asarray(ckpt.z_score(flat, data_nid), dtype=np.float32))
        return np.stack(flats), data_nid

    if layout != "matrix9_xyz":
        raise NotImplementedError(
            f"data_embedding: supported layouts are matrix9_xyz and "
            f"{sorted(SEGMENTED_LAYOUTS)}; got {layout!r}."
        )
    theta_dim = schema.theta_dim
    # The WRITER's z-score map over the channels this embedder reads, from the one
    # place that owns it (`resolve_node_id`), not the embedder's `band_ranges`:
    # the two differ whenever the embedder's bands are not the writer's six
    # groups. `resolve_node_id` needs no persisted band_ranges, so legacy
    # checkpoints need no fallback either.
    data_nid = np.asarray(resolve_node_id(ckpt))[theta_dim:]
    # CLAMP out-of-range band ids onto theta_dim, the convention of every other
    # consumer of these z-score stats (`sampling._build_scoresbibm_model`'s
    # `_zscore_lookup_id`, `_FMSamplerCtx._zid`, `un_z_score_flat_data`).
    # `data.stats.ZScore.__call__` does a bare fancy-index, so an out-of-range
    # id would be an IndexError rather than a clamp. With the writer's map every
    # id is in range, so the clamp is a no-op kept as a safety net.
    n_data_bands = int(np.asarray(ckpt.z_score.mean).reshape(-1).shape[0]) - theta_dim
    if n_data_bands > 0:
        data_nid = np.where(data_nid >= theta_dim + n_data_bands, theta_dim, data_nid)

    flats = []
    for x in x_list:
        flat = np.asarray(_preprocess_x_obs_xyz(np.asarray(x), ckpt))  # (n_data,), un-z-scored
        if flat.shape[0] != data_nid.shape[0]:
            raise ValueError(
                f"data_embedding: flat data block ({flat.shape[0]}) does not match the "
                f"z-score node_id grid ({data_nid.shape[0]}); band_ranges are inconsistent "
                "with the embedder's channel/band layout."
            )
        flat_z = np.asarray(ckpt.z_score(flat, data_nid), dtype=np.float32)
        flats.append(flat_z)
    return np.stack(flats, axis=0), data_nid


def _band_moment_summary(flats: np.ndarray, data_node_id: np.ndarray) -> np.ndarray:
    """Embedder-INDEPENDENT fallback: per-z-score-band moments of the data block.

    For each unique band id, summarise that segment of the (already z-scored)
    flat data block by (mean, std, min, max, median). Stateless and
    deterministic, so it is consistent between the calibration set and the
    evaluation observation without any fit step. Returns `(B, n_bands*5)`.
    """
    ids = np.unique(data_node_id)
    feats = []
    for b in ids:
        seg = flats[:, data_node_id == b]
        feats.append(np.stack([
            seg.mean(axis=1), seg.std(axis=1), seg.min(axis=1),
            seg.max(axis=1), np.median(seg, axis=1),
        ], axis=1))
    return np.concatenate(feats, axis=1).astype(np.float32)


def _extract_embedder_params(skeleton: dict, full_params: dict) -> dict | None:
    """Pull the embedder subtree out of a full checkpoint param tree by name.

    `skeleton` is the standalone embedder's freshly-initialised param tree (so
    its keys are exactly the embedder's module scopes). Returns the matching
    subtree from `full_params`, or `None` if any module/leaf is missing or
    shape-mismatched (the signal to fall back to the agnostic summary).
    """
    out: dict = {}
    for mod, leaves in skeleton.items():
        if mod not in full_params:
            _logger.warning("data_embedding: embedder module %r absent from checkpoint params", mod)
            return None
        ck_leaves = full_params[mod]
        for leaf, arr in leaves.items():
            if leaf not in ck_leaves or np.asarray(ck_leaves[leaf]).shape != np.asarray(arr).shape:
                _logger.warning("data_embedding: embedder leaf %r/%r shape mismatch", mod, leaf)
                return None
        out[mod] = ck_leaves
    return out


def data_embedding(
    ckpt: Any,
    x_list: Iterable[np.ndarray],
    *,
    use_embedder: bool = True,
    chunk: int = 128,
) -> dict[str, Any]:
    """Return the network's embedding (or agnostic fallback) of each observation.

    Parameters
    ----------
    ckpt : ModelCheckpoint
        A loaded checkpoint (provides the embedder class/kwargs, params and
        z-score).
    x_list : iterable of observations
        Each in a form the layout's preprocessor accepts: on `matrix9_xyz` a raw
        `(n_cg, 3, 3)` complex sample covariance or a `(9, n_cg)` float banded
        shard sample (`_preprocess_x_obs_xyz`); on the segmented layouts the
        packed obs (`_preprocess_x_obs_segmented`).
    use_embedder : bool
        If True (default) use the trained data embedder; on any param mismatch
        fall back to the band-moment summary. If False, always use the
        fallback.
    chunk : int
        Observations per embedder call.

    Returns `{"embedding": (B, D), "kind": "embedder"|"band_moments"}`.
    """
    x_list = list(x_list)
    flats, data_nid = _flat_zscored_data_blocks(ckpt, x_list)

    if use_embedder:
        import jax
        import jax.numpy as jnp

        from ..model.score_network import build_data_embedder_fn

        tm = ckpt.token_metadata
        n_cg = int(ckpt.simulation_metadata.freq.n_cg)
        init_fn, apply_fn = build_data_embedder_fn(
            n_cg, tm.embedder_cls_name, tm.embedder_extra_kwargs, tm.token_dim,
        )
        skeleton = init_fn(jax.random.PRNGKey(0), jnp.asarray(flats[:1]))
        emb_params = _extract_embedder_params(skeleton, ckpt.params)
        if emb_params is not None:
            outs = []
            for s in range(0, len(flats), int(chunk)):
                tok = apply_fn(emb_params, jnp.asarray(flats[s : s + int(chunk)]))
                outs.append(np.asarray(tok).reshape(tok.shape[0], -1))
            return {"embedding": np.concatenate(outs, axis=0).astype(np.float32), "kind": "embedder"}
        _logger.warning("data_embedding: embedder params unmatched; using band-moment fallback")

    return {"embedding": _band_moment_summary(flats, data_nid), "kind": "band_moments"}

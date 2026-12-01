"""Z-score bootstrap from a ShardReader.

Pulls `n_bootstrap` (theta, x) samples out of an offline or online reader,
applies `data.preprocess.apply_preprocessing` to x, stacks a joint
`[θ || x]` layout, and builds a picklable `ZScore` with per-node stats.

The trainer does not use it: `training/loop.py` loads the simulator's
z-score sidecar (`zscore_stats.npz`) and takes its own bootstrap batch for
the SDE initialisation. This standalone version serves the unit tests
(`tests/test_bootstrap.py`) and the tutorial notebooks.

Works identically for `OfflineShardReader` and `OnlineTmpfsShardReader`
because both honour the `reader.bootstrap(n)` contract.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data.preprocess import PreprocessConfig, apply_preprocessing
from ..data.shards import ShardReader
from ..data.stats import ZScore


def bootstrap_z_score(
    reader: ShardReader,
    node_id: np.ndarray,
    preprocess_cfg: PreprocessConfig | None,
    n_bootstrap: int,
    *,
    enabled: bool = True,
) -> tuple[ZScore, dict[str, np.ndarray]]:
    """Return (ZScore, raw_joint_boot_dict).

    When `enabled=False`, returns a unit ZScore (mean=0, std=1 per node)
    and still pulls the bootstrap batch: the caller needs some example data
    to hand to `scoresbibm.init_sde_related` for the VESDE empirical-p0
    default.

    The raw dict has keys `{"theta", "x", "x_preprocessed", "joint"}`;
    `joint` is not z-scored (`zscored_joint` applies the ZScore; the SDE
    init wants z-scored data).
    """
    boot = reader.bootstrap(n_bootstrap)
    theta = np.asarray(boot["theta"], dtype=np.float32)
    x = np.asarray(boot["x"], dtype=np.float32)
    x_pp = apply_preprocessing(x, preprocess_cfg)

    joint = np.concatenate([theta, x_pp], axis=-1)
    node_id_np = np.asarray(node_id, dtype=np.int64)

    if enabled:
        zs = ZScore.from_data(joint, node_id_np)
    else:
        n_nodes = int(node_id_np.max()) + 1
        zs = ZScore(
            mean=np.zeros(n_nodes, dtype=np.float32),
            std=np.ones(n_nodes, dtype=np.float32),
        )

    return zs, {"theta": theta, "x": x, "x_preprocessed": x_pp, "joint": joint}


def zscored_joint(
    joint_raw: np.ndarray,
    zs: ZScore,
    node_id: np.ndarray,
) -> np.ndarray:
    """Apply an already-computed ZScore to a raw joint (B, n_tokens) block.

    Broadcast-friendly 2D path; returns (B, n_tokens). The trainer's update
    step takes the joint as (B, n_tokens, 1).
    """
    node_id_np = np.asarray(node_id, dtype=np.int64)
    m = np.asarray(zs.mean)[node_id_np]  # (n_tokens,)
    s = np.asarray(zs.std)[node_id_np]
    return (joint_raw - m) / s

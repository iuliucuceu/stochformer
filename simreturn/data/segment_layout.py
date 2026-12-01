"""Flat-vector layout of the segmented data blocks. Env-neutral.

The band layout is a CONTRACT between the writer and the embedder, and the writer
lives in the `backgrounds` env, which has no Haiku. So it cannot live in
`simreturn.embedding`: importing that package pulls in `haiku` via the other
embedders. Same reasoning as `core/segment_grid.py`: the layout is data, not
network code.

`simreturn.embedding.segment_token` and `.segment_amplitude` re-export these, so
the embedders remain the obvious place to look.

Two layouts:

* **pooled** (`matrix9_xyz_seg`): flat is chunk-major over the 22-channel block,
  `[pooled_0, pooled_1, ...]`, one band per chunk of width `22 * n_cg`.
* **amplitude** (`amplitude6_xyz_seg`): flat INTERLEAVES the two blocks per
  chunk, `[pooled_0, amp_0, pooled_1, amp_1, ...]`, so each chunk's band is
  still CONTIGUOUS, which the score-head / node-id contract requires. Appending
  the whole amplitude block after the whole pooled block would break that.
"""

from __future__ import annotations

import numpy as np


N_STORED_CHANNELS: int = 22
N_AMPLITUDE_CHANNELS: int = 6


def segment_band_ranges(n_seg: int, n_cg: int) -> list[tuple[int, int]]:
    """One band per chunk over the flat `(n_seg * 22 * n_cg,)` pooled vector."""
    w = N_STORED_CHANNELS * int(n_cg)
    return [(i * w, (i + 1) * w) for i in range(int(n_seg))]


def amplitude_band_ranges(n_seg: int, n_cg: int, n_fine: int) -> list[tuple[int, int]]:
    """One band per chunk over the interleaved pooled+amplitude flat vector."""
    w = N_STORED_CHANNELS * int(n_cg) + N_AMPLITUDE_CHANNELS * int(n_fine)
    return [(i * w, (i + 1) * w) for i in range(int(n_seg))]


def flatten_amplitude_layout(x: np.ndarray, z_amp: np.ndarray) -> np.ndarray:
    """`(..., n_seg, 22, n_cg)` + `(..., n_seg, 6, n_fine)` -> flat, chunk-major.

    The single place the two blocks are interleaved, so the embedder's band
    layout and the writer can never disagree about the order.
    """
    x = np.asarray(x)
    z_amp = np.asarray(z_amp)
    if x.shape[:-2] != z_amp.shape[:-2]:
        raise ValueError(f"leading/segment axes differ: {x.shape} vs {z_amp.shape}")
    lead = x.shape[:-3]
    n_seg = x.shape[-3]
    parts = np.concatenate(
        [x.reshape(*lead, n_seg, -1), z_amp.reshape(*lead, n_seg, -1)], axis=-1
    )
    return parts.reshape(*lead, -1)


def split_amplitude_layout(
    flat: np.ndarray, n_seg: int, n_cg: int, n_fine: int
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `flatten_amplitude_layout`."""
    flat = np.asarray(flat)
    w_pool = N_STORED_CHANNELS * int(n_cg)
    w = w_pool + N_AMPLITUDE_CHANNELS * int(n_fine)
    lead = flat.shape[:-1]
    per = flat.reshape(*lead, int(n_seg), w)
    x = per[..., :w_pool].reshape(*lead, int(n_seg), N_STORED_CHANNELS, int(n_cg))
    z = per[..., w_pool:].reshape(*lead, int(n_seg), N_AMPLITUDE_CHANNELS, int(n_fine))
    return x, z


def segmented_node_id(theta_dim: int, n_seg: int, n_cg: int) -> np.ndarray:
    """`(theta_dim + n_seg*22*n_cg,)` int64 z-score node ids.

    **The 22 data nodes are SHARED across the `n_seg` segments and across the
    `n_cg` bins.** Giving each (segment, channel) its own node would create
    `n_seg x 22` nodes and split every per-channel statistic `n_seg` ways, an
    error invisible in any marginal check (`tests/test_pack_device.py::TestNodeIds`).

    Layout: `[0 .. theta_dim-1]` for theta (one node each), then
    `theta_dim + c` for channel `c` of every segment and every bin.
    """
    ids = np.empty(theta_dim + n_seg * N_STORED_CHANNELS * n_cg, dtype=np.int64)
    ids[:theta_dim] = np.arange(theta_dim, dtype=np.int64)
    per_seg = np.repeat(
        theta_dim + np.arange(N_STORED_CHANNELS, dtype=np.int64), n_cg
    )
    ids[theta_dim:] = np.tile(per_seg, n_seg)
    return ids


def segmented_amplitude_node_id(
    theta_dim: int, n_seg: int, n_cg: int, n_fine: int
) -> np.ndarray:
    """`segmented_node_id` extended over the INTERLEAVED amplitude layout.

    Per chunk the flat vector is `[22 * n_cg pooled | 6 * n_fine amplitude]`
    (`data/segment_layout.flatten_amplitude_layout`), so the ids interleave the
    same way. The 6 amplitude channels get their own nodes
    `theta_dim + 22 .. theta_dim + 27`, whose z-score entries are the IDENTITY
    (mean 0, std 1): the amplitude block is deliberately not standardised
    (`asinh` already bounds it, and a robust scale over the prior would be
    dominated by the heavy tail of the amplitudes and squash the median). Giving
    them real nodes rather than reusing a pooled channel's is what makes any
    consumer that inverts the z-score over the whole joint vector correct by
    construction instead of correct by accident.
    """
    theta_dim, n_seg, n_cg, n_fine = (
        int(theta_dim), int(n_seg), int(n_cg), int(n_fine)
    )
    pooled = np.repeat(
        theta_dim + np.arange(N_STORED_CHANNELS, dtype=np.int64), n_cg
    )
    amp = np.repeat(
        theta_dim + N_STORED_CHANNELS + np.arange(N_AMPLITUDE_CHANNELS, dtype=np.int64),
        n_fine,
    )
    per_seg = np.concatenate([pooled, amp])
    return np.concatenate([
        np.arange(theta_dim, dtype=np.int64), np.tile(per_seg, n_seg),
    ])

def segmented_data_dim(
    *, n_seg: int, n_cg: int, n_fine: int = 0, with_amplitudes: bool = False,
) -> int:
    """Length of the FLAT data block the trainer feeds the network.

    `n_seg * 22 * n_cg` for the pooled layout, plus `n_seg * 6 * n_fine` when the
    amplitude block is stored. This is the single arithmetic the shard writer,
    the trainer and `inference.sampling` must agree on; it lives here because
    this module is already the writer/reader contract and is env-neutral.
    """
    n = int(n_seg) * N_STORED_CHANNELS * int(n_cg)
    if with_amplitudes:
        n += int(n_seg) * N_AMPLITUDE_CHANNELS * int(n_fine)
    return n

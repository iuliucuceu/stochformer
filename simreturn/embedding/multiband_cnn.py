"""DEPRECATED (2026-11-06): per-band CNN embedder, never selected by a run config
(tutorials and tests only); last used by no run; known issues: none recorded. See
DEPRECATED.md.

Per-band 1D CNN embedder.

One independent Conv1D stack per frequency band; each band produces one
token of size `token_dim`. Layer names are kept fixed so old checkpoints can be
rehydrated into this class.
"""

from __future__ import annotations

from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp

from .bands import compute_band_ranges
from .base import PeriodogramEmbedder, register


@register
class MultiBandCNNEmbedder(hk.Module, PeriodogramEmbedder):
    """DEPRECATED (2026-11-06): per-band CNN embedder, never selected by a run config
    (tutorials and tests only); last used by no run; known issues: none recorded. See
    DEPRECATED.md.

    Per-band CNN → one token per band, one Conv1D stack per band."""

    def __init__(
        self,
        n_cg: int = 400,
        n_bands: int = 4,
        band_bin_starts: tuple | None = None,
        channels: tuple = (32, 64),
        kernel_size: int = 5,
        stride: int = 2,
        token_dim: int = 128,
        name: str = "multiband_cnn_embedder",
    ) -> None:
        super().__init__(name=name)
        self.n_cg = n_cg
        self.channels = tuple(channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.token_dim = int(token_dim)
        self._band_ranges = compute_band_ranges(n_cg, n_bands, band_bin_starts)

    @classmethod
    def get_band_ranges(
        cls,
        n_cg: int = 400,
        n_bands: int = 4,
        band_bin_starts: tuple | None = None,
        **_: Any,
    ) -> list[tuple[int, int]]:
        return compute_band_ranges(n_cg, n_bands, band_bin_starts)

    @property
    def n_bands(self) -> int:
        return len(self._band_ranges)

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    def __call__(self, x: jax.Array) -> jax.Array:
        """x : (n_cg,) → (n_bands, token_dim)"""
        tokens = []
        for b, (start, end) in enumerate(self._band_ranges):
            h = x[start:end].reshape(-1, 1)
            for i, ch in enumerate(self.channels):
                h = hk.Conv1D(
                    output_channels=ch,
                    kernel_shape=self.kernel_size,
                    stride=self.stride,
                    padding="SAME",
                    name=f"band{b}_conv{i}",
                )(h)
                h = jax.nn.gelu(h)
            h = h.mean(axis=0)  # (channels[-1],)
            tok = hk.Linear(self.token_dim, name=f"band{b}_proj")(h)
            tokens.append(tok)
        return jnp.stack(tokens, axis=0)

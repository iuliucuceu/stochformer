"""DEPRECATED (2026-11-06): embedder-bottleneck variant C, a skeleton never wired
through the score network; last used by no run; known issues: __call__ raises
NotImplementedError. See DEPRECATED.md.

XYZFreqTokenEmbedder · Variant C: one token per frequency bin (skeleton).

**Status: skeleton, not wired through the score-network factory.** Documented
here so the design lives in the embedding folder.

Idea: instead of grouping by channel (Variants A and B) and producing a
handful of channel-band tokens, produce **n_cg tokens, one per coarse-grid
frequency bin**, each token carrying the 9 channel values at that frequency
(or a learned projection of them). The transformer's attention then
operates natively across frequency · the physical structure of a PSD
posterior. This is also where fancy attention-mask patterns (e.g. local
freq attention, banded masks, all-conditional masks per-freq) become
natural.

Why it's a skeleton and not active:
  - The current shard layout is **channel-major** in the flattened data
    axis: indices [0, n_cg) are channel 0, [n_cg, 2 n_cg) are channel 1,
    etc. The score head (`model/score_network.py`) projects each
    token's output linearly back into a CONTIGUOUS band slice of the
    flat data axis. For freq-major tokens (1 token covers 9 indices at
    [f, n_cg+f, 2 n_cg+f, ..., 8 n_cg+f]) the band would be **non-
    contiguous**, which the current `band_ranges` API (and the score
    head's `Linear(band_size)`) does not support.
  - Activation paths:
      1. Add a freq-major `data_layout` option to
         `simreturn/data/whitening.py` + `simulator/offline_writer.py`
         that writes shards in freq-major flat order. Then bands are
         (f·9, f·9 + 9) for f in 0..n_cg-1 · contiguous, score head works.
      2. Or, modify the score head to handle a per-token "scatter to flat
         indices" map instead of contiguous band slices. More invasive.
  - Token-count cost: n_cg=400 plus 13 θ-tokens = 413 transformer tokens,
    and attention memory grows with the square of that count. Hence either a
    smaller n_cg (e.g. 128 + 13 = 141 tokens) or a hybrid B-C scheme: group
    consecutive frequencies into chunks of size G, giving (n_cg/G) tokens of
    width G·9 each. The hybrid is the most practical extension.

The B-C hybrid:
  - Define `freq_chunk_size G` (e.g. 8 or 16).
  - Produce n_cg/G tokens. Each token = the 9·G dimensional vector of all
    9 channels across G consecutive frequency bins, projected via Linear
    to token_dim.
  - With G=8 and n_cg=400: 50 tokens, each token 72-dim raw → tractable.
  - Combine with a B-style per-channel Linear smoother for stability.

`__call__` raises `NotImplementedError` so no YAML can select the class by
accident.
"""

from __future__ import annotations

from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp

from .base import PeriodogramEmbedder, register


@register
class XYZFreqTokenEmbedder(hk.Module, PeriodogramEmbedder):
    """DEPRECATED (2026-11-06): embedder-bottleneck variant C, a skeleton never wired
    through the score network; last used by no run; known issues: __call__ raises
    NotImplementedError. See DEPRECATED.md.

    Skeleton: per-frequency tokens, NOT wired through the score head.

    Constructor arguments follow the full design; `__call__` raises so no YAML
    can route a training run to it without a freq-major shard layout or a
    scatter-style score head.
    """

    def __init__(
        self,
        n_cg: int = 400,
        auto_only: bool = False,
        token_dim: int = 64,
        freq_chunk_size: int = 1,    # 1 = pure Variant C; >1 = B-C hybrid
        name: str = "xyz_freq_token_embedder",
        **_: Any,
    ) -> None:
        super().__init__(name=name)
        self.n_cg = int(n_cg)
        self.auto_only = bool(auto_only)
        self.in_channels = 3 if self.auto_only else 9
        self.token_dim = int(token_dim)
        self.freq_chunk_size = int(freq_chunk_size)
        if self.freq_chunk_size < 1:
            raise ValueError(f"freq_chunk_size must be >= 1; got {self.freq_chunk_size}")
        if self.n_cg % self.freq_chunk_size != 0:
            raise ValueError(
                f"n_cg ({self.n_cg}) must be divisible by freq_chunk_size "
                f"({self.freq_chunk_size})."
            )
        self.n_tokens = self.n_cg // self.freq_chunk_size

    @classmethod
    def get_band_ranges(
        cls, n_cg: int = 400, auto_only: bool = False,
        freq_chunk_size: int = 1, **_: Any,
    ) -> list[tuple[int, int]]:
        # Skeleton: band_ranges only well-defined for freq-major shard
        # layout, which no writer produces. We return what the layout WOULD
        # look like in freq-major flat indexing so the design intent is
        # readable; the score-network factory must not be allowed to wire
        # this up against the current channel-major shards.
        n_channels = 3 if auto_only else 9
        chunk = int(freq_chunk_size)
        n_chunks = int(n_cg) // chunk
        band_w = n_channels * chunk
        return [(i * band_w, (i + 1) * band_w) for i in range(n_chunks)]

    @classmethod
    def shard_channel_selection(
        cls, auto_only: bool = False, **_: Any,
    ) -> tuple[int, ...] | None:
        return (0, 1, 2) if auto_only else None

    @property
    def n_bands(self) -> int:
        return self.n_tokens

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self.get_band_ranges(
            n_cg=self.n_cg, auto_only=self.auto_only,
            freq_chunk_size=self.freq_chunk_size,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        # Intentionally not implemented: see module docstring. Activating
        # this needs either a freq-major `data_layout` shard option or a
        # scatter-style score head; either is additive but invasive.
        raise NotImplementedError(
            "XYZFreqTokenEmbedder is a forward-looking skeleton. Activating "
            "it requires (a) a freq-major shard layout option in the data "
            "module + offline writer, OR (b) modifying the score head in "
            "model/score_network.py to handle non-contiguous (scatter-style) "
            "band layouts. See module docstring for the B-C hybrid plan and "
            "the token-count budget caveat."
        )

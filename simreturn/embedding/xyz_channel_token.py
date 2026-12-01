"""DEPRECATED (2026-11-06): embedder-bottleneck variant B (one token per channel), never
selected by a run config; last used by no run; known issues: none recorded. See
DEPRECATED.md.

XYZChannelTokenEmbedder · Variant B: one token per channel, vector-wide.

Instead of squeezing each channel-band's full freq vector into a scalar /
few-scalar projection (a global mean pool) or pooling into K freq sub-bands of
C[0]-dim features (Variant A; see `xyz_global_unet1d.py`), this embedder skips
the mean pool entirely and packs each channel-band's full `n_cg`-long freq
vector into a token via a Linear projection.

Trade-off: each token carries `min(band size, token_dim)` dim of information
about its band (`n_cg` for an auto band, `2·n_cg` for a cross pair). With
`token_dim` at least the band size the projection is information-preserving
(modulo a single Linear's null space).

It trades `n_cg` against `token_dim`: a smaller `n_cg` with a larger
`token_dim` to project into (e.g. `n_cg = 128`, `token_dim = 512`) is cheaper
to train, keeps the per-bin data unpooled, and has no UNet body.

Output is **6 data tokens** (full XYZ) or **3** (auto-only, via
`shard_channel_selection`), matching the band layout of
`XYZGlobalUNet1DEmbedder` / `XYZAutoGlobalUNet1DEmbedder`, so the score head,
`band_ranges` and z-score wiring are the same.

Architecture:

  1. Reshape flat input (9·n_cg,) -> (9, n_cg).  [Or (3, n_cg) auto-only.]
  2. Optional light Conv1D smoother over frequency (`smooth_kernel=5` by
     default, `n_smooth_layers=1`): it mixes the channels into
     `smooth_channels` features and projects back to one feature per channel
     with a 1x1 conv. This lets the embedder learn local frequency
     correlations cheaply without a deep Unet.
  3. For each band b (6 or 3), gather the channel(s) belonging to it:
     - Auto bands (3): one channel each, `(n_cg,)`.
     - Cross-pair bands (3): two channels (re, im) concatenated to
       `(2·n_cg,)`.
  4. Each band's flat vector goes through `Linear(token_dim)` ->
     `(token_dim,)`. The Linear sees the full freq vector for that band
     · no pooling, no scalar squeeze.

Hyperparameter requirements:

  - `token_dim >= ratio * max(band_size)` warns if too small. Default
    `min_token_dim_ratio = 0.5` (i.e., token_dim >= 0.5 * max band size).
    Lower values risk a real information bottleneck; the Linear's rank
    is min(input_dim, output_dim). For `n_cg = 400` and 9-channel cross
    bands of size 800, `token_dim >= 400` is the soft requirement.

The shard layout, z-score node IDs, score head, and `make_node_id` are
those of the XYZ UNet embedders.
"""

from __future__ import annotations

import warnings
from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp

from .base import PeriodogramEmbedder, register


# Channel index map for the band-aligned 9-channel layout (see
# `simreturn.data.whitening.BAND_PERMUTATION`):
#   0: XX_auto    1: YY_auto    2: ZZ_auto
#   3: XY_re      4: XY_im
#   5: XZ_re      6: XZ_im
#   7: YZ_re      8: YZ_im
_AUTO_CHANNELS: tuple[int, ...] = (0, 1, 2)
_CROSS_PAIRS: tuple[tuple[int, int], ...] = ((3, 4), (5, 6), (7, 8))


def _xyz_band_ranges(n_cg: int, n_channels: int) -> list[tuple[int, int]]:
    """Same band layout as `xyz_global_unet1d._xyz_band_ranges` / its auto
    sibling, kept here so the embedder file is self-contained and the
    layout is explicit at module level.

    Full XYZ (n_channels=9): 3 auto bands of size n_cg + 3 cross-pair
        bands of size 2·n_cg = 9·n_cg total.
    Auto-only (n_channels=3): 3 auto bands of size n_cg = 3·n_cg total.
    """
    if n_channels == 9:
        return [
            (0, n_cg), (n_cg, 2 * n_cg), (2 * n_cg, 3 * n_cg),
            (3 * n_cg, 5 * n_cg), (5 * n_cg, 7 * n_cg), (7 * n_cg, 9 * n_cg),
        ]
    if n_channels == 3:
        return [(0, n_cg), (n_cg, 2 * n_cg), (2 * n_cg, 3 * n_cg)]
    raise ValueError(
        f"XYZChannelTokenEmbedder: n_channels must be 3 (auto-only) or 9 "
        f"(full XYZ); got {n_channels}."
    )


@register
class XYZChannelTokenEmbedder(hk.Module, PeriodogramEmbedder):
    """DEPRECATED (2026-11-06): embedder-bottleneck variant B (one token per channel),
    never selected by a run config; last used by no run; known issues: none recorded.
    See DEPRECATED.md.

    Variant B: per-channel-band tokens via direct Linear projection.

    No Unet body, no mean pool. Each band's full freq vector goes into a
    Linear → token_dim. Auto-only or full 9-channel via `auto_only`.
    """

    DEFAULT_N_SMOOTH_LAYERS: int = 1
    DEFAULT_SMOOTH_KERNEL: int = 5
    DEFAULT_SMOOTH_CHANNELS: int = 16
    DEFAULT_MIN_TOKEN_DIM_RATIO: float = 0.5

    def __init__(
        self,
        n_cg: int = 400,
        auto_only: bool = False,
        token_dim: int = 512,
        n_smooth_layers: int = DEFAULT_N_SMOOTH_LAYERS,
        smooth_kernel: int = DEFAULT_SMOOTH_KERNEL,
        smooth_channels: int = DEFAULT_SMOOTH_CHANNELS,
        min_token_dim_ratio: float = DEFAULT_MIN_TOKEN_DIM_RATIO,
        name: str = "xyz_channel_token_embedder",
        **_: Any,
    ) -> None:
        super().__init__(name=name)
        self.n_cg = int(n_cg)
        self.auto_only = bool(auto_only)
        self.in_channels = 3 if self.auto_only else 9
        # Store internally; expose via the ABC's `n_bands` property below.
        self._n_bands = 3 if self.auto_only else 6
        self.token_dim = int(token_dim)
        self.n_smooth_layers = max(0, int(n_smooth_layers))
        self.smooth_kernel = int(smooth_kernel)
        self.smooth_channels = int(smooth_channels)
        self._band_ranges = _xyz_band_ranges(self.n_cg, self.in_channels)
        # Largest per-band freq vector going into a Linear (auto = n_cg,
        # cross-pair = 2·n_cg). Used for the hyperparam check below.
        max_band_freq_width = self.n_cg if self.auto_only else 2 * self.n_cg
        required_token_dim = int(min_token_dim_ratio * max_band_freq_width)
        if self.token_dim < required_token_dim:
            warnings.warn(
                f"XYZChannelTokenEmbedder: token_dim={self.token_dim} is < "
                f"{min_token_dim_ratio:g} × max-band-freq-width "
                f"({max_band_freq_width}) = {required_token_dim}. The per-band "
                "Linear's rank is bounded by min(input_dim, output_dim); a "
                "small token_dim with large n_cg is itself a bottleneck. "
                "Either lower n_cg or raise token_dim — that's the whole "
                "point of Variant B.",
                stacklevel=2,
            )

    @classmethod
    def get_band_ranges(
        cls, n_cg: int = 400, auto_only: bool = False, **_: Any,
    ) -> list[tuple[int, int]]:
        n_channels = 3 if auto_only else 9
        return _xyz_band_ranges(int(n_cg), n_channels)

    @classmethod
    def shard_channel_selection(
        cls, auto_only: bool = False, **_: Any,
    ) -> tuple[int, ...] | None:
        """Slice the (B, 9, n_cg) banded shard down to the embedder's channels.

        Returns `(0, 1, 2)` for auto-only or `None` (= keep all 9) for
        full XYZ. Matches the contract used by
        `XYZAutoGlobalUNet1DEmbedder.shard_channel_selection`.
        """
        if auto_only:
            return _AUTO_CHANNELS
        return None

    @property
    def n_bands(self) -> int:
        return self._n_bands

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    # ------------------------------------------------------------------
    # Forward: single-sample
    # ------------------------------------------------------------------

    def __call__(self, x: jax.Array) -> jax.Array:
        # x: flat (n_channels · n_cg,). Reshape to (n_channels, n_cg).
        n_cg = self.n_cg
        h = x.reshape(self.in_channels, n_cg)            # (n_ch, n_cg)

        # Optional smoothing: transpose to (n_cg, n_ch) for Haiku Conv1D
        # channels-last, run a few (non-residual) conv layers, transpose back.
        # The smoother is intentionally light (n_smooth_layers default 1)
        # so the embedder stays close to "direct projection" semantics.
        if self.n_smooth_layers > 0:
            h_t = jnp.transpose(h, (1, 0))               # (n_cg, n_ch)
            h_t = hk.Conv1D(
                self.smooth_channels, kernel_shape=self.smooth_kernel,
                padding="SAME", name="smooth_in",
            )(h_t)
            for li in range(self.n_smooth_layers):
                h_t = jax.nn.gelu(h_t)
                h_t = hk.Conv1D(
                    self.smooth_channels, kernel_shape=self.smooth_kernel,
                    padding="SAME", name=f"smooth_{li}",
                )(h_t)
            # Project back to per-channel scalar features so each band can
            # still read its own freq vector from the n_channels axis.
            h_t = jax.nn.gelu(h_t)
            h_t = hk.Conv1D(
                self.in_channels, kernel_shape=1, padding="SAME",
                name="smooth_out",
            )(h_t)                                       # (n_cg, n_ch)
            h = jnp.transpose(h_t, (1, 0))               # (n_ch, n_cg)

        # Auto bands: each band = one channel's (n_cg,) freq vector.
        tokens = []
        for ti, c in enumerate(_AUTO_CHANNELS):
            band_vec = h[c]                              # (n_cg,)
            tok = hk.Linear(self.token_dim, name=f"tok{ti}_proj")(band_vec)
            tokens.append(tok)

        if not self.auto_only:
            # Cross-pair bands: each band = concat(re_chan, im_chan) -> (2·n_cg,).
            for pi, (cr, ci) in enumerate(_CROSS_PAIRS):
                band_vec = jnp.concatenate([h[cr], h[ci]], axis=-1)  # (2·n_cg,)
                ti = len(_AUTO_CHANNELS) + pi
                tok = hk.Linear(self.token_dim, name=f"tok{ti}_proj")(band_vec)
                tokens.append(tok)

        return jnp.stack(tokens, axis=0)                 # (n_bands, token_dim)

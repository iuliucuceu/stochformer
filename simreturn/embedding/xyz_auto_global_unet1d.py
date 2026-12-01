"""DEPRECATED (2026-11-06): auto-spectra-only variant of XYZGlobalUNet1DEmbedder; kept
so the checkpoints of the runs that used it still load; last used by run23; known
issues: none recorded. See DEPRECATED.md.

XYZAutoGlobalUNet1DEmbedder · auto-only sibling of `XYZGlobalUNet1DEmbedder`.

Drops the 6 cross channels (Re/Im of XY/XZ/YZ) and feeds only the 3 auto
log-diagonals (XX, YY, ZZ) through the UNet, then uses `XYZGlobalUNet1DEmbedder`'s
Variant A pooling (per-band freq-sub-band C[0]-dim pool, NOT a global mean over
project_to scalars). Input is the band-aligned 3-channel real decomposition of
the prewhitened TDI sample covariance:

    log10 Re S_XX | log10 Re S_YY | log10 Re S_ZZ

(See `simreturn.data.whitening.BAND_PERMUTATION` · the auto channels are
the first three positions of the 9-channel layout, so the slice
`(0, 1, 2)` is well-defined regardless of how the cross channels are
ordered downstream.)

Output is **3 data tokens**:

    token 0: pooled feature for auto X (n_cg score outputs in band 0)
    token 1: pooled feature for auto Y (n_cg score outputs in band 1)
    token 2: pooled feature for auto Z (n_cg score outputs in band 2)

Total score outputs across the 3 bands: 3·n_cg, matching the flattened
input dimension after the trainer/inference paths slice the 9-channel
shard down to the auto channels via `shard_channel_selection`.

Architecture mirrors `XYZGlobalUNet1DEmbedder` (Variant A):

  1. Reshape flat input (3·n_cg,) -> (3, n_cg) -> transpose to (n_cg, 3).
  2. UNet body: same encoder/bottleneck/decoder topology as
     `XYZGlobalUNet1DEmbedder` / `GlobalUNet1DEmbedder`. `init_conv` maps
     3 -> C[0]; layer names match the 9-channel sibling so a body warm-start
     via `bridge.weight_transfer` is possible.
  3. Per-band feature expansion: 1x1 conv projects (n_cg, C[0]) ->
     (n_cg, project_to · F_per_band).
  4. Per-(band, freq-sub-band) pool: K freq sub-bands per band, each pooled
     to F_per_band-dim. Concatenate to K·F_per_band per band.
  5. Per-band Linear: token_dim per band → 3 tokens.

Info budget per token: K · F_per_band (default 5 · 32 = 160), against one
scalar per token for a global mean pool. Three tokens × 160 = 480 dim to the
transformer.

The `shard_channel_selection() == (0, 1, 2)` classmethod tells both the
trainer's `_flatten_x` and the inference path's `_preprocess_x_obs_xyz`
to slice the 9-channel banded shard / observation down to the auto
channels before flattening to the (3·n_cg,) joint-data block this
embedder consumes.

Backward compatibility:
- Lives in its own Haiku scope (`xyz_auto_global_unet1d_embedder`); cannot
  cross-load weights with `XYZGlobalUNet1DEmbedder` even if filenames match.
- Encoder/bottleneck/decoder layer names match the 9-channel sibling so the
  body can be warm-started via `bridge.weight_transfer`. `init_conv`
  (3 channels), `output_proj` (3·F_per_band outputs) and the per-token
  heads (K·F_per_band inputs) have shapes of their own and are not
  transferred.
"""

from __future__ import annotations

from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp

from .base import PeriodogramEmbedder, register
from .global_unet1d import _ResNet1DBlock


# Fixed contract: 3 input channels (auto X/Y/Z), 3 output tokens.
DEFAULT_IN_CHANNELS: int = 3
DEFAULT_PROJECT_TO: int = 3
# Slice into the band-aligned 9-channel layout. Positions 0, 1, 2 are the
# 3 log-diagonal auto channels per `simreturn.data.whitening.BAND_PERMUTATION`.
AUTO_CHANNEL_INDICES: tuple[int, ...] = (0, 1, 2)
# Variant A pooling defaults: K freq sub-bands per band, F-per-band features
# from the 1x1 conv output projection. K=1 would mean-pool each band's WHOLE
# frequency axis into one vector and lose all frequency locality; __init__
# enforces K >= 2.
DEFAULT_N_FREQ_SUBBANDS: int = 5
DEFAULT_F_PER_BAND: int | None = None  # None -> use C[0]
MIN_N_FREQ_SUBBANDS: int = 2


def _xyz_auto_band_ranges(n_cg: int) -> list[tuple[int, int]]:
    """Band layout over the flattened (3·n_cg,) auto-only data axis.

    3 auto bands of size n_cg, sums to 3·n_cg.
    """
    return [
        (0, n_cg),
        (n_cg, 2 * n_cg),
        (2 * n_cg, 3 * n_cg),
    ]


@register
class XYZAutoGlobalUNet1DEmbedder(hk.Module, PeriodogramEmbedder):
    """DEPRECATED (2026-11-06): auto-spectra-only variant of XYZGlobalUNet1DEmbedder;
    kept so the checkpoints of the runs that used it still load; last used by run23;
    known issues: none recorded. See DEPRECATED.md.

    1D UNet, 3-channel auto-only input, 3 output tokens (one per auto channel)."""

    def __init__(
        self,
        n_cg: int = 400,
        in_channels: int = DEFAULT_IN_CHANNELS,
        project_to: int = DEFAULT_PROJECT_TO,
        channels: tuple = (32, 64, 128, 256),
        kernel_size: int = 3,
        upsample_kernel: int = 4,
        with_attention: bool = False,
        token_dim: int = 128,
        n_freq_subbands: int = DEFAULT_N_FREQ_SUBBANDS,
        f_per_band: int | None = DEFAULT_F_PER_BAND,
        name: str = "xyz_auto_global_unet1d_embedder",
        **_: Any,
    ) -> None:
        super().__init__(name=name)
        if int(in_channels) != DEFAULT_IN_CHANNELS:
            # Hard contract for v1: the band layout assumes 3 auto channels in
            # band-aligned positions (0, 1, 2). Loosening this needs a parallel
            # band-layout helper.
            raise ValueError(
                f"XYZAutoGlobalUNet1DEmbedder is fixed to {DEFAULT_IN_CHANNELS} "
                f"input channels in v1; got in_channels={in_channels}. Add a new "
                f"embedder if you need a different channel count."
            )
        if int(project_to) != DEFAULT_PROJECT_TO:
            raise ValueError(
                f"XYZAutoGlobalUNet1DEmbedder is fixed to project_to="
                f"{DEFAULT_PROJECT_TO} in v1; got project_to={project_to}."
            )
        if int(n_freq_subbands) < MIN_N_FREQ_SUBBANDS:
            raise ValueError(
                f"n_freq_subbands must be >= {MIN_N_FREQ_SUBBANDS}; got "
                f"{n_freq_subbands}."
            )
        if int(n_cg) % int(n_freq_subbands) != 0:
            raise ValueError(
                f"n_cg ({n_cg}) must be divisible by n_freq_subbands "
                f"({n_freq_subbands}); pick a divisor."
            )
        self.n_cg = int(n_cg)
        self.in_channels = int(in_channels)
        self.project_to = int(project_to)
        self.channels = tuple(channels)
        self.kernel_size = int(kernel_size)
        self.upsample_kernel = int(upsample_kernel)
        self.with_attention = bool(with_attention)
        self.token_dim = int(token_dim)
        self.n_freq_subbands = int(n_freq_subbands)
        self.f_per_band = int(f_per_band) if f_per_band is not None else int(self.channels[0])
        self._band_ranges = _xyz_auto_band_ranges(self.n_cg)

    @classmethod
    def get_band_ranges(cls, n_cg: int = 400, **_: Any) -> list[tuple[int, int]]:
        return _xyz_auto_band_ranges(int(n_cg))

    @classmethod
    def shard_channel_selection(cls, **_: Any) -> tuple[int, ...]:
        """Slice the (B, 9, n_cg) banded shard down to the 3 auto channels.

        See `simreturn.data.whitening.BAND_PERMUTATION`: positions 0, 1, 2
        of the band-aligned channel layout are log10 Re S[XX], log10 Re S[YY],
        log10 Re S[ZZ] respectively.
        """
        return AUTO_CHANNEL_INDICES

    @property
    def n_bands(self) -> int:
        return len(self._band_ranges)

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    # ------------------------------------------------------------------
    # Internals: same shape as XYZGlobalUNet1DEmbedder / GlobalUNet1DEmbedder.
    # ------------------------------------------------------------------

    def _resnet_stack(self, h: jax.Array, channels: int, tag: str) -> jax.Array:
        h = _ResNet1DBlock(channels, self.kernel_size, name=f"{tag}_blk0")(h)
        h = _ResNet1DBlock(channels, self.kernel_size, name=f"{tag}_blk1")(h)
        if self.with_attention:
            h = self._self_attn(h, channels, tag=f"{tag}_attn")
        return h

    def _self_attn(self, h: jax.Array, channels: int, tag: str) -> jax.Array:
        num_heads = 4
        key_size = max(1, channels // num_heads)
        h_norm = hk.LayerNorm(
            axis=-1, create_scale=True, create_offset=True, name=f"{tag}_ln"
        )(h)
        attn_out = hk.MultiHeadAttention(
            num_heads=num_heads,
            key_size=key_size,
            model_size=channels,
            w_init=hk.initializers.VarianceScaling(1.0),
            name=f"{tag}_mha",
        )(h_norm, h_norm, h_norm)
        return h + attn_out

    # ------------------------------------------------------------------
    # Forward: single-sample (vmapped externally by the score model)
    # ------------------------------------------------------------------

    def __call__(self, x: jax.Array) -> jax.Array:
        # x: flat (3·n_cg,) per sample. Reshape to (3, n_cg) then transpose
        # to channels-last (n_cg, 3) for Haiku Conv1D.
        n_cg = self.n_cg
        h = x.reshape(self.in_channels, n_cg)        # (3, n_cg)
        h = jnp.transpose(h, (1, 0))                 # (n_cg, 3)

        C = self.channels
        h = hk.Conv1D(C[0], kernel_shape=7, padding="SAME", name="init_conv")(h)

        skips = []
        for i in range(len(C) - 1):
            h = self._resnet_stack(h, C[i], tag=f"enc{i}")
            skips.append(h)
            h = hk.Conv1D(
                C[i + 1], kernel_shape=4, stride=2, padding="SAME", name=f"down{i}",
            )(h)

        h = self._resnet_stack(h, C[-1], tag="bottleneck")

        for i in reversed(range(len(C) - 1)):
            h = hk.Conv1DTranspose(
                C[i], kernel_shape=self.upsample_kernel, stride=2,
                padding="SAME", name=f"up{i}",
            )(h)
            skip = skips.pop()
            if h.shape[0] != skip.shape[0]:
                h = h[: skip.shape[0]]
            h = jnp.concatenate([h, skip], axis=-1)
            h = self._resnet_stack(h, C[i], tag=f"dec{i}")

        # End: h has shape (n_cg, C[0]). Variant A output stage (see
        # `xyz_global_unet1d.py` for the full derivation): per-band feature
        # expansion via 1x1 conv, then per-(band, freq-sub-band) pool +
        # per-band Linear.
        F = self.f_per_band
        h = hk.Conv1D(
            self.project_to * F, kernel_shape=1, padding="SAME",
            name="output_proj",
        )(h)                                          # (n_cg, project_to * F)

        K = self.n_freq_subbands
        sub_w = self.n_cg // K
        tokens = []
        for ti in range(self.project_to):
            h_band = h[:, ti * F:(ti + 1) * F]        # (n_cg, F)
            pooled = []
            for k in range(K):
                lo = k * sub_w
                hi = lo + sub_w
                pool_k = h_band[lo:hi].mean(axis=0)   # (F,)
                pooled.append(pool_k)
            pooled_flat = jnp.concatenate(pooled, axis=-1)  # (K * F,)
            tok = hk.Linear(self.token_dim, name=f"tok{ti}_proj")(pooled_flat)
            tokens.append(tok)
        return jnp.stack(tokens, axis=0)              # (project_to, token_dim)

"""GlobalUNet1DEmbedder: 1D UNet → one (or per-band) token.

IMPORTANT: Haiku layer names in this file are a load-bearing contract with
`simreturn.bridge.weight_transfer`, whose key map is written for this class's
scope (`global_unet1d_embedder`). Renaming layers or changing their nesting
breaks the ability to warm-start a simformer checkpoint from an NPE UNet
checkpoint (and vice versa).
"""

from __future__ import annotations

from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp

from .base import PeriodogramEmbedder, register


class _ResNet1DBlock(hk.Module):
    """Pre-norm 1D residual block (layer names must match for weight transfer)."""

    def __init__(self, channels: int, kernel_size: int, name: str | None = None) -> None:
        super().__init__(name=name)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, name="ln0")(x)
        h = jax.nn.gelu(h)
        h = hk.Conv1D(self.channels, self.kernel_size, padding="SAME", name="conv0")(h)
        h = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, name="ln1")(h)
        h = jax.nn.gelu(h)
        h = hk.Conv1D(self.channels, self.kernel_size, padding="SAME", name="conv1")(h)
        if x.shape[-1] != self.channels:
            x = hk.Linear(self.channels, with_bias=False, name="skip_proj")(x)
        return h + x


@register
class GlobalUNet1DEmbedder(hk.Module, PeriodogramEmbedder):
    """1D UNet producing one token per band (single global band by default)."""

    def __init__(
        self,
        n_cg: int = 400,
        channels: tuple = (32, 64, 128, 256),
        kernel_size: int = 3,
        upsample_kernel: int = 4,
        with_attention: bool = False,
        token_dim: int = 128,
        band_bin_starts: tuple | None = None,
        name: str = "global_unet1d_embedder",
        **_: Any,
    ) -> None:
        super().__init__(name=name)
        self.n_cg = int(n_cg)
        self.channels = tuple(channels)
        self.kernel_size = int(kernel_size)
        self.upsample_kernel = int(upsample_kernel)
        self.with_attention = bool(with_attention)
        self.token_dim = int(token_dim)
        self.band_bin_starts = band_bin_starts
        if band_bin_starts is not None:
            starts = list(band_bin_starts)
            if starts[0] != 0:
                starts = [0, *starts]
            ends = starts[1:] + [n_cg]
            self._band_ranges = list(zip(starts, ends))
        else:
            self._band_ranges = [(0, n_cg)]

    @classmethod
    def get_band_ranges(
        cls,
        n_cg: int = 400,
        band_bin_starts: tuple | None = None,
        **_: Any,
    ) -> list[tuple[int, int]]:
        if band_bin_starts is not None:
            starts = list(band_bin_starts)
            if starts[0] != 0:
                starts = [0, *starts]
            ends = starts[1:] + [n_cg]
            return list(zip(starts, ends))
        return [(0, n_cg)]

    @property
    def n_bands(self) -> int:
        return len(self._band_ranges)

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    # --- private helpers -------------------------------------------------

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

    # --- forward ---------------------------------------------------------

    def __call__(self, x: jax.Array) -> jax.Array:
        C = self.channels
        h = x.reshape(-1, 1)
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

        tokens = []
        for ti, (start, end) in enumerate(self._band_ranges):
            pooled = h[start:end].mean(axis=0)
            tok = hk.Linear(self.token_dim, name=f"tok{ti}_proj")(pooled)
            tokens.append(tok)
        return jnp.stack(tokens, axis=0)

"""DEPRECATED (2026-11-06): superseded by FreqSeriesEmbedder (its parity mode reproduces
this class); kept so the checkpoints of the runs that used it still load; last used
by run52; known issues: none recorded. See DEPRECATED.md.

XYZGlobalUNet1DEmbedder · 9-channel UNet for matrix-prewhitened XYZ data.

9-channel input, 6 output tokens (3 auto + 3 cross), where each token is a
**vector projection** of K freq sub-bands of band-specific features · NOT a
scalar projection of a globally-mean-pooled 6-vector, which would leave the
transformer a handful of scalars. Input is the 9-component real decomposition of
the prewhitened TDI 3x3 sample covariance:

    log10 Re S_XX | log10 Re S_YY | log10 Re S_ZZ
    | Re S_XY | Im S_XY | Re S_XZ | Im S_XZ | Re S_YZ | Im S_YZ

(See `simreturn.data.whitening.BAND_PERMUTATION` for the channel order
contract · the auto channels first, then each cross channel's re+im
adjacent so the simformer score head's contiguous-band scheme works.)

Output is **6 data tokens**:

    token 0: pooled feature for auto X (n_cg score outputs in band 0)
    token 1: pooled feature for auto Y (n_cg score outputs in band 1)
    token 2: pooled feature for auto Z (n_cg score outputs in band 2)
    token 3: pooled feature for cross XY (2·n_cg score outputs in band 3)
    token 4: pooled feature for cross XZ (2·n_cg score outputs in band 4)
    token 5: pooled feature for cross YZ (2·n_cg score outputs in band 5)

Total score outputs across the 6 bands: 3·n_cg + 3·2·n_cg = 9·n_cg, matching
the flattened input dimension. The score head, z-score nodes and band layout
are the standard 9-channel ones; this class only sets the embedder's internal
pooling.

Architecture (variant A: per-band features pooled per frequency sub-band,
rather than a 1x1 conv to 6 channels and a global mean pool, which leaves the
transformer 6 data scalars per sample):

  1. Reshape flat input (9·n_cg,) -> (9, n_cg) -> transpose to (n_cg, 9).
  2. UNet body: same encoder/bottleneck/decoder topology and layer names
     as `GlobalUNet1DEmbedder` (load-bearing for `bridge.weight_transfer`).
     Output `h` shape: (n_cg, C[0]).
  3. **Per-band feature expansion**: 1x1 conv projects `(n_cg, C[0])`
     to `(n_cg, n_bands · F_per_band)`. Each band gets its own
     `F_per_band`-dim feature stream (default `F_per_band = C[0]`).
  4. **Per-(band, freq-sub-band) pool**: split the n_cg freq axis into K
     contiguous sub-bands (default K=5). For each band b, take its
     `F_per_band` feature slice, pool each freq sub-band to a
     `F_per_band`-dim vector, then concatenate K vectors into a
     `K · F_per_band`-dim feature per band.
  5. Per-band Linear head: `Linear(token_dim)` on the
     `K · F_per_band`-dim feature → one `token_dim`-dim token per band.

Effective info budget to the transformer: 6 tokens × K·F_per_band of
band-specific data (a global mean pool gives at most 6 scalars). With defaults
K=5, F=C[0]=32: 160 per token, 960 in total.

Backward compatibility:
- Lives in its own Haiku scope (`xyz_global_unet1d_embedder`); cannot
  cross-load weights with `GlobalUNet1DEmbedder` even if filenames match.
- Encoder/bottleneck/decoder layer names match `GlobalUNet1DEmbedder` so
  the body can be warm-started from an X-channel checkpoint via the
  `bridge.weight_transfer` machinery. `init_conv` (9 channels),
  `output_proj` (`n_bands·F_per_band` outputs) and the per-token
  `tok{ti}_proj` heads (K·F_per_band inputs) have shapes of their own and
  are not transferred.
"""

from __future__ import annotations

from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp

from .base import PeriodogramEmbedder, register
from .global_unet1d import _ResNet1DBlock


# Fixed contract: 9 input channels, 6 output tokens, 3 auto + 3 cross.
DEFAULT_IN_CHANNELS: int = 9
DEFAULT_PROJECT_TO: int = 6
# Variant A defaults: K freq sub-bands per channel-band token, F-per-band features
# expanded by the 1x1 output projection so each token gets channel-band-specific
# content. K * F_per_band is the per-token data-feature budget; with the
# defaults below it's 5 * 32 = 160 per token. K=1 would mean-pool each band's
# WHOLE frequency axis into one vector and lose all frequency locality, so
# __init__ enforces K >= 2.
DEFAULT_N_FREQ_SUBBANDS: int = 5
DEFAULT_F_PER_BAND: int | None = None  # None -> use C[0]
MIN_N_FREQ_SUBBANDS: int = 2
# Per-sub-band pooling statistics. The mean alone dilutes a localized excess (a
# shapelet glitch lights up a few bins of a 25-bin sub-band; the mean shrinks it
# ~25x, and the robust z-score upstream has already squashed the tails). Adding
# "max" (or "std") restores spike sensitivity at near-zero FLOP cost; each extra
# statistic widens the pooled vector (and the tok{ti}_proj input) by F per
# sub-band. The default ("mean",) keeps the parameter shapes of mean-only
# checkpoints.
DEFAULT_POOL_STATS: tuple = ("mean",)
_ALLOWED_POOL_STATS: tuple = ("mean", "max", "std")


def _xyz_band_ranges(n_cg: int) -> list[tuple[int, int]]:
    """Band layout over the flattened (9·n_cg,) data axis.

    3 auto bands of size n_cg, 3 cross bands of size 2·n_cg. Sums to 9·n_cg.
    """
    return [
        (0, n_cg),
        (n_cg, 2 * n_cg),
        (2 * n_cg, 3 * n_cg),
        (3 * n_cg, 5 * n_cg),
        (5 * n_cg, 7 * n_cg),
        (7 * n_cg, 9 * n_cg),
    ]


@register
class XYZGlobalUNet1DEmbedder(hk.Module, PeriodogramEmbedder):
    """DEPRECATED (2026-11-06): superseded by FreqSeriesEmbedder (its parity mode
    reproduces this class); kept so the checkpoints of the runs that used it still
    load; last used by run52; known issues: none recorded. See DEPRECATED.md.

    1D UNet, 9-channel input, 6 output tokens (3 auto + 3 cross)."""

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
        pool_stats: tuple | list = DEFAULT_POOL_STATS,
        name: str = "xyz_global_unet1d_embedder",
        **_: Any,
    ) -> None:
        super().__init__(name=name)
        if int(in_channels) != DEFAULT_IN_CHANNELS:
            # Hard contract for v1: the band layout assumes 9 channels arranged
            # as 3 auto + 3 cross-with-re-im-adjacent. Loosening this needs a
            # parallel band-layout helper.
            raise ValueError(
                f"XYZGlobalUNet1DEmbedder is fixed to {DEFAULT_IN_CHANNELS} input "
                f"channels in v1; got in_channels={in_channels}. Add a new embedder "
                f"if you need a different channel count."
            )
        if int(project_to) != DEFAULT_PROJECT_TO:
            raise ValueError(
                f"XYZGlobalUNet1DEmbedder is fixed to project_to={DEFAULT_PROJECT_TO} "
                f"in v1; got project_to={project_to}."
            )
        if int(n_freq_subbands) < MIN_N_FREQ_SUBBANDS:
            raise ValueError(
                f"n_freq_subbands must be >= {MIN_N_FREQ_SUBBANDS}; got "
                f"{n_freq_subbands}. K=1 pools the band's whole freq axis into "
                "one vector and loses all per-freq locality. Use K>=2."
            )
        if int(n_cg) % int(n_freq_subbands) != 0:
            raise ValueError(
                f"n_cg ({n_cg}) must be divisible by n_freq_subbands "
                f"({n_freq_subbands}) so each freq sub-band has equal width. "
                "Pad n_cg or pick a divisor; per-band score head sizes also "
                "depend on this divisibility."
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
        # f_per_band default = C[0] (the Unet feature dim). Setting larger or
        # smaller trades per-band feature budget against `output_proj` width.
        self.f_per_band = int(f_per_band) if f_per_band is not None else int(self.channels[0])
        stats = tuple(str(s) for s in pool_stats)
        if not stats:
            raise ValueError("pool_stats must name at least one statistic")
        bad = [s for s in stats if s not in _ALLOWED_POOL_STATS]
        if bad:
            raise ValueError(
                f"pool_stats entries must be in {_ALLOWED_POOL_STATS}; got {bad}"
            )
        if len(set(stats)) != len(stats):
            raise ValueError(f"pool_stats has duplicates: {stats}")
        self.pool_stats = stats
        self._band_ranges = _xyz_band_ranges(self.n_cg)

    @classmethod
    def get_band_ranges(cls, n_cg: int = 400, **_: Any) -> list[tuple[int, int]]:
        return _xyz_band_ranges(int(n_cg))

    @property
    def n_bands(self) -> int:
        return len(self._band_ranges)

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    # ------------------------------------------------------------------
    # Internals: same shape as GlobalUNet1DEmbedder, deliberately, so the
    # bridge.weight_transfer can map an X-channel encoder onto an XYZ one
    # without scope mismatches.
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
        # x: flat (9·n_cg,) per sample. Reshape to (9, n_cg) then transpose
        # to channels-last (n_cg, 9) for Haiku Conv1D.
        n_cg = self.n_cg
        h = x.reshape(self.in_channels, n_cg)        # (9, n_cg)
        h = jnp.transpose(h, (1, 0))                 # (n_cg, 9)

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

        # End: h has shape (n_cg, C[0]). Variant A output stage: per-band
        # feature expansion + per-(band, freq-sub-band) pooling.
        #
        # Step 3 of the docstring architecture: 1x1 conv expands to
        # `project_to * f_per_band` features. Slice the output into
        # `project_to` per-band streams of width `f_per_band` each.
        F = self.f_per_band
        h = hk.Conv1D(
            self.project_to * F, kernel_shape=1, padding="SAME",
            name="output_proj",
        )(h)                                          # (n_cg, project_to * F)

        # Step 4-5: per band, slice the F-wide feature stream, pool over
        # K freq sub-bands with each statistic in `pool_stats`, concatenate
        # the K pooled vectors to (K * n_stats * F,), then Linear to
        # token_dim. Sub-band boundaries are equal-width on the n_cg freq
        # axis; with the divisibility check in __init__ each sub-band has
        # exactly `n_cg // K` bins.
        K = self.n_freq_subbands
        sub_w = self.n_cg // K
        tokens = []
        for ti in range(self.project_to):
            h_band = h[:, ti * F:(ti + 1) * F]        # (n_cg, F)
            pooled = []
            for k in range(K):
                lo = k * sub_w
                hi = lo + sub_w
                for stat in self.pool_stats:
                    if stat == "mean":
                        pool_k = h_band[lo:hi].mean(axis=0)   # (F,)
                    elif stat == "max":
                        pool_k = h_band[lo:hi].max(axis=0)    # (F,)
                    else:  # "std" (validated in __init__)
                        pool_k = h_band[lo:hi].std(axis=0)    # (F,)
                    pooled.append(pool_k)
            pooled_flat = jnp.concatenate(pooled, axis=-1)  # (K * n_stats * F,)
            tok = hk.Linear(self.token_dim, name=f"tok{ti}_proj")(pooled_flat)
            tokens.append(tok)
        return jnp.stack(tokens, axis=0)              # (project_to, token_dim)

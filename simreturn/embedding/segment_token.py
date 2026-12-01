"""`SegmentTokenEmbedder`: one token per chunk (8 h in the segmented configs).

35 data tokens produced by **one shared embedder vmapped over segments**, with
identity carried by two learned embeddings added to each token: which of the 35
chunks, and which of the 5 blocks.

Three design points, all load-bearing:

* **Group identity is the mandatory half of the design.** arXiv:2604.20723
  tokenises exactly this global/local structure and its ablation shows that
  removing the group ID collapses performance. The attention mask derived from
  the simulator's DAG is the optional half.
* **Do NOT use per-segment weights.** A `tok{ti}_proj`-style identity would mean
  35 unshared heads, no weight sharing, and no ability to vary the segment count.
  The trunk here is shared and `vmap`ped; only the additive ID embeddings
  distinguish the chunks.
* **The gap pattern travels inside the data**, so gaps need no signature change
  anywhere. This module makes that literally true by INFERRING presence from the
  data: `pack_device` zeroes every channel of an absent segment exactly (and
  `physics_channels.derived_channels` returns exact zeros when `tr = 0`), so
  `presence = any(|x| > 0)` per segment is exact rather than a heuristic. A
  network trained on 35 present tokens is out of distribution at 34 and would be
  overconfident, so gaps must be trained for: through this flag, not through the
  condition mask, which would cost `35 x Linear(384 -> 22 n_cg)`, ~48M parameters
  of dead weight at `n_cg = 162`.

Input layout, per segment: `(n_cg, 22 + 4)`. The 22 stored scale-free channels
plus four quantities that are CONSTANT per bin and so are added here rather than
stored 35 times over:

```
  22   log10 f                     position on the band
  23   1/sqrt(N_j)                 the coarse bin's DOF, i.e. its noise level
  24   log10(lambda_min/lambda_max) null-validity companion
  25   presence                    1.0 present, 0.0 dropped
```

The validity companion: channel 21 is a null-mode projection that only means
anything below ~3.75 mHz, and this tells the network where rather than leaving
it to infer that from frequency.

The body reuses `XYZGlobalUNet1DEmbedder`'s encoder/bottleneck/decoder topology
and layer names, so `bridge.weight_transfer` and a warm start from a stationary
XYZ checkpoint apply. `encoder_only=True` selects a lighter alternative: the
decoder exists only because the score head needs per-bin outputs, which
posterior-only mode does not, and dropping it is ~2x cheaper, which matters
because the embedder runs `n_seg` times per sample.

Alignment with `FreqSeriesEmbedder` (all OPT-IN)
------------------------------------------------
The segmented embedder is meant to be the stationary frequency-series embedder
applied to each chunk with shared weights. The two classes share the trunk
topology, the stored 9 core channels (both come from
`data.whitening.coherence_channels`) and the model-free + physics channel tiers
(stored here, computed in-embedder or taken from a sidecar there). Three things
differ, and each is a kwarg whose DEFAULT keeps this class's original behaviour
exactly (same parameter tree, same arithmetic):

* `pool_impl="basis"` pools each chunk the way `FreqSeriesEmbedder` pools a
  token: sub-band edges from `freq_series.subband_edges` (no `n_cg % K`
  constraint), statistics from `{mean, std, max, logsumexp}` with a learned
  logsumexp temperature, and `legendre_order` least-squares slope modes per
  sub-band (`embedding/subband_pool.py`, parity-tested against
  `FreqSeriesEmbedder._pool`). Default `"loop"` is the equal-width slice loop.
* `rescale_coords=True` feeds `log10 f` rescaled to [-1, 1] over the band
  (`FreqSeriesEmbedder`'s convention) and `log10 lam_ratio` clipped to
  [-12, 0] and divided by 12 (`simulator.contractions`' `grid_extra` convention),
  instead of the raw values (-4.2 to -1.5 and down to -9).
* `with_attention=True` adds the same 4-head self-attention after every ResNet
  stack that the stationary production configs run (`with_attention: true`).

What stays segmented-specific, and must: the presence channel, the segment and
block ID embeddings, and the stored (pack-time) derived channels. The last one is
not a style choice. `FreqSeriesEmbedder` un-z-scores its input before forming the
invariants, so on this layout an absent chunk's zeros would come back as the
channel MEANS and every derived channel of a gap would carry fabricated typical
data; the packer zeroes the stored channels after the z-score instead.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from ..data.segment_layout import segment_band_ranges  # noqa: F401  (re-export)
from .base import PeriodogramEmbedder, register
from .freq_series import subband_edges
from .subband_pool import (
    ALLOWED_BASIS_POOL_STATS,
    LSE_BETA_INIT,
    build_pool_basis,
    n_pooled_rows,
    pool_basis,
)
from .xyz_global_unet1d import _ResNet1DBlock


N_STORED_CHANNELS: int = 22
N_ADDED_CHANNELS: int = 4          # log10 f, 1/sqrt(N_j), log10 lam_ratio, presence
N_INPUT_CHANNELS: int = N_STORED_CHANNELS + N_ADDED_CHANNELS

DEFAULT_CHANNELS: tuple[int, ...] = (32, 64, 128, 256)
DEFAULT_N_FREQ_SUBBANDS: int = 18   # 162 = 2 * 3^4, so K = 18 gives 9 bins each
DEFAULT_POOL_STATS: tuple[str, ...] = ("mean", "max")
_ALLOWED_POOL_STATS = ("mean", "max", "std")
_ALLOWED_POOL_IMPLS = ("loop", "basis")
_ALLOWED_SUBBAND_SCHEMES = ("index", "log_f", "equal_dof")


# `segment_band_ranges` is re-exported from `data/segment_layout.py`: the band
# layout is a contract between the WRITER and the embedder, and the writer lives
# in the backgrounds env, which has no Haiku. One band per CHUNK, width
# `22 * n_cg`, so `n_bands == n_seg == 35` and the existing `band_ranges`
# contract carries the segment structure without a new concept.


def derive_freq_constants(
    n_cg: int,
    *,
    f_min: float | None = None,
    f_max: float | None = None,
    t_chunk_seconds: float | None = None,
    lam_ratio: np.ndarray | None = None,
    rescale: bool = False,
) -> np.ndarray:
    """`(3, n_cg)` float32: `log10 f`, `1/sqrt(N_j)`, `log10(lam_min/lam_max)`.

    The first two are derived from the partition, which is a pure function of
    `(f_min, f_max, t_chunk, n_cg)`: all JSON-safe scalars, so they round-trip
    through `TokenMetadata.embedder_extra_kwargs`.

    `rescale=True` puts rows 0 and 2 on O(1) scales with the conventions the
    stationary path already uses: row 0 as `freq_series.derive_grid_constants`
    does (`log10 f` mapped linearly to [-1, 1] over the band), row 2 as
    `simulator.contractions` does for its `lam_ratio` coordinate row
    (`clip(log10, -12, 0) / 12`, fixed endpoints). Row 1 is already O(1).
    Default False keeps the raw values.

    `lam_ratio` is NOT derivable without `backgrounds` (it is an eigenvalue of
    `C_noise_ref`), so it must be supplied from the saved `PhysicsChannelBasis`.
    When it is missing the channel is zeroed and a warning fires: the network
    still trains, it just loses the null-validity hint, and silently substituting
    a wrong constant would be worse.
    """
    n_cg = int(n_cg)
    out = np.zeros((3, n_cg), dtype=np.float32)
    if None not in (f_min, f_max, t_chunk_seconds):
        from ..core.segment_grid import build_hybrid_fourier_partition

        part = build_hybrid_fourier_partition(
            float(f_min), float(f_max), float(t_chunk_seconds), n_cg
        )
        lg = np.log10(np.asarray(part.f_rep, dtype=np.float64))
        if rescale:
            half = 0.5 * (float(lg[-1]) - float(lg[0]))
            mid = 0.5 * (float(lg[-1]) + float(lg[0]))
            lg = (lg - mid) / max(half, 1e-12)
        out[0] = lg.astype(np.float32)
        out[1] = (1.0 / np.sqrt(part.n_per_bin.astype(np.float64))).astype(np.float32)
    else:
        warnings.warn(
            "SegmentTokenEmbedder: no (f_min, f_max, t_chunk_seconds) given, so "
            "log10 f and 1/sqrt(N_j) are zeroed. The network loses its only "
            "notion of where a bin sits on the band.",
            stacklevel=2,
        )
    if lam_ratio is not None:
        lr = np.asarray(lam_ratio, dtype=np.float64)
        if lr.shape != (n_cg,):
            raise ValueError(f"lam_ratio must be ({n_cg},); got {lr.shape}")
        if rescale:
            out[2] = (
                np.clip(np.log10(np.maximum(lr, 1e-30)), -12.0, 0.0) / 12.0
            ).astype(np.float32)
        else:
            out[2] = np.log10(np.maximum(lr, 1e-300)).astype(np.float32)
    else:
        warnings.warn(
            "SegmentTokenEmbedder: no lam_ratio given, so the null-validity "
            "channel is zeroed. Channel 21 is a null-mode projection that is "
            "only meaningful below ~3.75 mHz (plan §15.11); without this the "
            "network must infer that from frequency.",
            stacklevel=2,
        )
    return out


@register
class SegmentTokenEmbedder(hk.Module, PeriodogramEmbedder):
    """`(n_seg * 22 * n_cg,)` -> `(n_seg, token_dim)`."""

    def __init__(
        self,
        n_cg: int = 162,
        n_seg: int = 35,
        n_block: int = 5,
        token_dim: int = 384,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        kernel_size: int = 3,
        n_freq_subbands: int = DEFAULT_N_FREQ_SUBBANDS,
        pool_stats: Sequence[str] = DEFAULT_POOL_STATS,
        f_per_band: int = 32,
        encoder_only: bool = False,
        use_segment_id: bool = True,
        use_block_id: bool = True,
        freq_constants: Any = None,
        f_min: float | None = None,
        f_max: float | None = None,
        t_chunk_seconds: float | None = None,
        # `(n_cg,)` lambda_min/lambda_max of C_noise_ref per bin, from the saved
        # `PhysicsChannelBasis`. Feeds the null-VALIDITY companion channel (24),
        # which cannot be derived without `backgrounds`. A plain list is accepted
        # so it round-trips through the checkpoint's JSON `embedder_kwargs` and
        # inference rebuilds the identical network from the checkpoint alone.
        lam_ratio: Any = None,
        # --- alignment with FreqSeriesEmbedder (module docstring) ---
        # Every default keeps the original behaviour exactly.
        pool_impl: str = "loop",
        subband_scheme: str = "index",
        legendre_order: int = 0,
        rescale_coords: bool = False,
        with_attention: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or "segment_token_embedder")
        n_cg, n_seg, n_block = int(n_cg), int(n_seg), int(n_block)
        if n_seg < 1:
            raise ValueError(f"n_seg must be >= 1; got {n_seg}")
        if n_block < 1 or n_seg % n_block != 0:
            raise ValueError(
                f"n_seg={n_seg} must be an exact multiple of n_block={n_block}: "
                "chunk edges must align with noise-block edges (plan §1.1 A3)."
            )
        pool_impl = str(pool_impl)
        if pool_impl not in _ALLOWED_POOL_IMPLS:
            raise ValueError(f"pool_impl must be one of {_ALLOWED_POOL_IMPLS}; got {pool_impl!r}")
        legendre_order = int(legendre_order)
        stats = tuple(str(s) for s in pool_stats)
        if len(set(stats)) != len(stats):
            raise ValueError(f"pool_stats has duplicates: {stats}")
        if pool_impl == "loop":
            # The default path: equal-width slices, so K | n_cg.
            if n_cg % int(n_freq_subbands) != 0:
                raise ValueError(
                    f"n_cg ({n_cg}) must be divisible by n_freq_subbands "
                    f"({n_freq_subbands}) so each sub-band has equal width. "
                    f"At n_cg = 162 the usable K are {[k for k in range(2, 163) if 162 % k == 0]}. "
                    "pool_impl='basis' lifts this constraint."
                )
            bad = [s for s in stats if s not in _ALLOWED_POOL_STATS]
            if bad:
                raise ValueError(
                    f"pool_stats entries must be in {_ALLOWED_POOL_STATS} for "
                    f"pool_impl='loop'; got {bad}. 'logsumexp' needs pool_impl='basis'."
                )
            if legendre_order != 0:
                raise ValueError(
                    f"legendre_order={legendre_order} needs pool_impl='basis'; the "
                    "run50 loop pools order statistics only."
                )
        else:
            bad = [s for s in stats if s not in ALLOWED_BASIS_POOL_STATS]
            if bad:
                raise ValueError(
                    f"pool_stats entries must be in {ALLOWED_BASIS_POOL_STATS}; got {bad}"
                )
            if legendre_order < 0:
                raise ValueError(f"legendre_order must be >= 0; got {legendre_order}")
            if not stats and legendre_order == 0:
                raise ValueError(
                    "the pooling stage would emit nothing: give pool_stats or "
                    "legendre_order >= 1."
                )
            if bool(encoder_only):
                raise ValueError(
                    "pool_impl='basis' pools full-resolution feature maps only; the "
                    "encoder-only pyramid pools downsampled levels. Use "
                    "pool_impl='loop' with encoder_only=True."
                )
            if str(subband_scheme) not in _ALLOWED_SUBBAND_SCHEMES:
                raise ValueError(
                    f"subband_scheme must be one of {_ALLOWED_SUBBAND_SCHEMES}; "
                    f"got {subband_scheme!r}"
                )
            if int(n_freq_subbands) > n_cg:
                raise ValueError(
                    f"n_freq_subbands ({n_freq_subbands}) cannot exceed n_cg ({n_cg})."
                )

        self.n_cg = n_cg
        self.n_seg = n_seg
        self.n_block = n_block
        self.seg_per_block = n_seg // n_block
        self.token_dim = int(token_dim)
        self.channels = tuple(int(c) for c in channels)
        self.kernel_size = int(kernel_size)
        self.n_freq_subbands = int(n_freq_subbands)
        self.pool_stats = stats
        self.f_per_band = int(f_per_band)
        self.encoder_only = bool(encoder_only)
        self.use_segment_id = bool(use_segment_id)
        self.use_block_id = bool(use_block_id)
        self.pool_impl = pool_impl
        self.subband_scheme = str(subband_scheme)
        self.legendre_order = legendre_order
        self.rescale_coords = bool(rescale_coords)
        self.with_attention = bool(with_attention)
        self._band_ranges = segment_band_ranges(n_seg, n_cg)

        if freq_constants is None:
            freq_constants = derive_freq_constants(
                n_cg, f_min=f_min, f_max=f_max, t_chunk_seconds=t_chunk_seconds,
                lam_ratio=lam_ratio, rescale=self.rescale_coords,
            )
        fc_np = np.asarray(freq_constants, dtype=np.float32)
        fc = jnp.asarray(fc_np)
        if fc.shape != (3, n_cg):
            raise ValueError(f"freq_constants must be (3, {n_cg}); got {fc.shape}")
        self._freq_constants = fc

        # Basis pooling constants, built from the NUMPY constants (never from
        # `self._freq_constants`, which is a tracer when the module is built
        # inside a jit; same trap `FreqSeriesEmbedder` documents for `_log_f`).
        # `log_f` and `equal_dof` read rows 0 and 1; a zeroed row (no grid
        # scalars given) makes `subband_edges` fall back to `index` with a
        # warning, exactly as it does for the stationary embedder.
        self._pool_basis = None
        if self.pool_impl == "basis":
            row0 = fc_np[0].astype(np.float64)
            row1 = fc_np[1].astype(np.float64)
            have_grid = bool(np.any(row1 > 0.0))
            edges = subband_edges(
                n_cg, self.n_freq_subbands, self.subband_scheme,
                dof=(1.0 / np.maximum(row1, 1e-30) ** 2) if have_grid else None,
                log_f=row0 if have_grid else None,
            )
            self._subband_edges = tuple(int(e) for e in edges)
            self._pool_basis = build_pool_basis(edges, n_cg, self.legendre_order)
        else:
            w = n_cg // self.n_freq_subbands
            self._subband_edges = tuple(
                [k * w for k in range(self.n_freq_subbands)] + [n_cg]
            )

    @property
    def n_pooled_per_token(self) -> int:
        """Width of the vector `tok_proj` reads, for either pooling path."""
        if self.pool_impl == "basis":
            rows = n_pooled_rows(self.pool_stats, self.legendre_order)
        else:
            rows = len(self.pool_stats)
        return self.n_freq_subbands * rows * self.f_per_band

    # --- contract ------------------------------------------------------

    @classmethod
    def get_band_ranges(
        cls, n_cg: int = 162, n_seg: int = 35, **_: Any
    ) -> list[tuple[int, int]]:
        return segment_band_ranges(int(n_seg), int(n_cg))

    @property
    def n_bands(self) -> int:
        return self.n_seg

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    # --- trunk ---------------------------------------------------------

    def _resnet_stack(self, h: jax.Array, ch: int, tag: str) -> jax.Array:
        h = _ResNet1DBlock(ch, self.kernel_size, name=f"{tag}_blk0")(h)
        h = _ResNet1DBlock(ch, self.kernel_size, name=f"{tag}_blk1")(h)
        if self.with_attention:
            h = self._self_attn(h, ch, tag=f"{tag}_attn")
        return h

    def _self_attn(self, h: jax.Array, ch: int, tag: str) -> jax.Array:
        """The block `FreqSeriesEmbedder` / `XYZGlobalUNet1DEmbedder` run after
        every ResNet stack when `with_attention` is set: pre-LN, 4 heads,
        `key_size = ch // 4`, residual. Copied verbatim, not imported, because it
        is a method there and its layer names are part of those classes'
        checkpoint contract."""
        num_heads = 4
        key_size = max(1, ch // num_heads)
        h_norm = hk.LayerNorm(
            axis=-1, create_scale=True, create_offset=True, name=f"{tag}_ln"
        )(h)
        attn_out = hk.MultiHeadAttention(
            num_heads=num_heads,
            key_size=key_size,
            model_size=ch,
            w_init=hk.initializers.VarianceScaling(1.0),
            name=f"{tag}_mha",
        )(h_norm, h_norm, h_norm)
        return h + attn_out

    def _trunk(self, h: jax.Array) -> jax.Array:
        """`(n_cg, n_in)` -> `(token_dim,)`. SHARED across segments."""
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

        if self.encoder_only:
            # The lighter alternative: multi-scale pyramid pool straight off
            # the encoder. The decoder exists only because the score head
            # needs per-bin outputs, which posterior-only mode does not.
            pooled = [self._pool(s) for s in skips] + [self._pool(h)]
            flat = jnp.concatenate(pooled, axis=-1)
            return hk.Linear(self.token_dim, name="tok_proj")(flat)

        for i in reversed(range(len(C) - 1)):
            h = hk.Conv1DTranspose(
                C[i], kernel_shape=4, stride=2, padding="SAME", name=f"up{i}",
            )(h)
            skip = skips.pop()
            if h.shape[0] != skip.shape[0]:
                h = h[: skip.shape[0]]
            h = jnp.concatenate([h, skip], axis=-1)
            h = self._resnet_stack(h, C[i], tag=f"dec{i}")

        h = hk.Conv1D(
            self.f_per_band, kernel_shape=1, padding="SAME", name="output_proj",
        )(h)                                                # (n_cg, F)
        return hk.Linear(self.token_dim, name="tok_proj")(self._pool(h))

    def _pool(self, h: jax.Array) -> jax.Array:
        """Per-frequency sub-band pooling. NEVER a global mean over the band.

        Collapsing the full band into `project_to` scalars before tokenisation
        throws away the frequency structure the transformer needs; K sub-bands
        with `{mean, max}` (the default statistics) keep it. `K` is applied to
        whatever length this feature map has, so the encoder-only pyramid pools
        each level at its own resolution.

        `pool_impl="basis"` dispatches to `FreqSeriesEmbedder`'s arithmetic
        (`embedding/subband_pool.py`) on the full-resolution map. Its logsumexp
        temperature is ONE parameter shared by every chunk, because the trunk is
        shared: `FreqSeriesEmbedder` has one per token (`lse_beta_{ti}`) and a
        chunk here is one token of one shared head.
        """
        if self.pool_impl == "basis":
            raw_beta = None
            if "logsumexp" in self.pool_stats:
                raw_beta = hk.get_parameter(
                    "lse_beta", shape=(), dtype=h.dtype,
                    init=hk.initializers.Constant(LSE_BETA_INIT),
                )
            return pool_basis(h, self._pool_basis, self.pool_stats, raw_beta=raw_beta)
        n = h.shape[0]
        K = min(self.n_freq_subbands, n)
        w = n // K
        out = []
        for k in range(K):
            seg = h[k * w: (k + 1) * w] if k < K - 1 else h[k * w:]
            for stat in self.pool_stats:
                if stat == "mean":
                    out.append(seg.mean(axis=0))
                elif stat == "max":
                    out.append(seg.max(axis=0))
                else:
                    out.append(seg.std(axis=0))
        return jnp.concatenate(out, axis=-1)

    # --- forward -------------------------------------------------------

    def __call__(self, x: jax.Array) -> jax.Array:
        n_cg, n_seg = self.n_cg, self.n_seg
        expected = n_seg * N_STORED_CHANNELS * n_cg
        if x.shape[-1] != expected:
            raise ValueError(
                f"SegmentTokenEmbedder expects a flat ({expected},) data vector "
                f"= n_seg {n_seg} x 22 x n_cg {n_cg}; got {x.shape[-1]}"
            )
        h = x.reshape(n_seg, N_STORED_CHANNELS, n_cg)
        h = jnp.transpose(h, (0, 2, 1))                      # (n_seg, n_cg, 22)

        # Presence, INFERRED (see the module docstring): an absent segment is
        # exactly zero in every channel, by construction in the packer.
        present = (jnp.abs(h).max(axis=(1, 2)) > 0.0).astype(h.dtype)   # (n_seg,)

        consts = jnp.broadcast_to(
            jnp.transpose(self._freq_constants, (1, 0))[None, :, :],
            (n_seg, n_cg, 3),
        ).astype(h.dtype)
        pres = jnp.broadcast_to(present[:, None, None], (n_seg, n_cg, 1))
        h = jnp.concatenate([h, consts, pres], axis=-1)      # (n_seg, n_cg, 26)

        # ONE shared trunk, vmapped over the segment axis.
        tokens = hk.vmap(self._trunk, in_axes=0, out_axes=0, split_rng=False)(h)

        if self.use_segment_id:
            seg_emb = hk.Embed(
                vocab_size=n_seg, embed_dim=self.token_dim, name="segment_id",
            )(jnp.arange(n_seg))
            tokens = tokens + seg_emb
        if self.use_block_id:
            # `core.metadata.SegmentConfig.block_of_segment()` is the single
            # definition (`arange(n_seg) // seg_per_block`), consumed by the
            # simulator, both reference likelihoods and the DAG. The embedder
            # holds only `n_seg` and `n_block`, so it evaluates the same
            # expression; `TestGroupIdentity` (`tests/test_segment_token_embedder.py`)
            # pins the contiguous grouping: a within-block swap is equivariant,
            # an across-block one is not.
            block_of = jnp.arange(n_seg) // self.seg_per_block
            blk_emb = hk.Embed(
                vocab_size=self.n_block, embed_dim=self.token_dim, name="block_id",
            )(block_of)
            tokens = tokens + blk_emb

        # A dropped segment contributes its IDs but no data, which is what lets
        # the network know WHICH chunk is missing rather than only how many.
        return tokens                                        # (n_seg, token_dim)

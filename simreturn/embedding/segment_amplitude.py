"""`AmplitudeSegmentEmbedder`: the full-Fourier-grid branch.

Wraps `SegmentTokenEmbedder` rather than reimplementing it, so **the pooled path
cannot drift between the two layouts**, which is what makes the controlled
comparison of the two layouts (`TestG10ControlledComparison`) meaningful. The
wrapped instance runs with its ID embeddings OFF; the IDs are added once here,
on the concatenated token.

Per chunk:

```
 pooled 22 x n_cg  --> SegmentTokenEmbedder trunk (IDs off)   --> (token_dim,)
 amp     6 x n_fine --> sinh --> 46-channel fixed front end
                            --> stride-8 stem at C=16 --> pyramid --> (token_dim,)
 concat --> Linear(token_dim)  + segment ID + block ID
```

**The stem is what makes the full grid affordable.** Encoder cost per level is
`n_l C_l^2`, so a naive full-grid UNet pays the whole bin ratio (`n_fine / n_cg`
= 834 / 162 = 5.15x). A three-level stride-8 stem at 16 channels reduces 834
bins to 105 for a small fraction of that, after which the identical pyramid runs
on FEWER bins than the coarse path, so both branches together cost about twice
the coarse path alone. That stem is learned coarse-graining, which is strictly
better than a fixed log grid because it happens where no likelihood is
involved. Dingo (arXiv:2106.12594) is the precedent for a fixed linear
first-layer compression of ~1e4 frequency-domain inputs.

**`n_fine = 834 = 2 . 3 . 139` does not divide by 8**, so the stem pads
(`SAME` padding, reported as `stem_padding`; `TestG17StemDivisibility`) rather
than narrowing the band to 832 = 2^6 . 13: the band is the simulator's. The
padding is at the TOP of the band (the last partial group), where OMS dominates
and the science parameters have no leverage.

**Two NaN sites, handled** (`TestG15Finiteness`): the power channels (7-9,
16-25) divide by `tr`, `log10 tr` needs `tr > 0` and the phase channels (10-15,
26-43) divide by a modulus, while on a dropped segment `z~ = 0` exactly; and the
cross-bin channels reference `z~_{k+1}`, so the last bin of each chunk has no
partner and must not wrap into the next chunk. Both mirror
`data/amplitude_frontend.py`, which is the readable reference implementation and
the parity target.
"""

from __future__ import annotations

from typing import Any, Sequence

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from ..data.amplitude_frontend import N_FRONTEND_CHANNELS
from ..data.segment_layout import (  # noqa: F401  (re-export)
    amplitude_band_ranges,
    flatten_amplitude_layout,
)
from .base import PeriodogramEmbedder, register
from .segment_token import (
    DEFAULT_CHANNELS,
    N_STORED_CHANNELS,
    SegmentTokenEmbedder,
    derive_freq_constants,
)
from .xyz_global_unet1d import _ResNet1DBlock


N_AMPLITUDE_CHANNELS: int = 6
_EPS: float = 1e-100
_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))


# `amplitude_band_ranges` and `flatten_amplitude_layout` are re-exported from
# `data/segment_layout.py` so the WRITER (backgrounds env, no Haiku) can build
# the same layout the embedder reads. The flat vector is
# `[pooled_0, amp_0, pooled_1, amp_1, ...]` so each chunk's band is CONTIGUOUS.


@register
class AmplitudeSegmentEmbedder(hk.Module, PeriodogramEmbedder):
    """`(n_seg * (22*n_cg + 6*n_fine),)` -> `(n_seg, token_dim)`."""

    def __init__(
        self,
        n_cg: int = 162,
        n_fine: int = 834,
        n_seg: int = 35,
        n_block: int = 5,
        token_dim: int = 384,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        stem_stride: int = 8,
        stem_channels: int = 16,
        kernel_size: int = 3,
        n_freq_subbands: int = 18,
        use_segment_id: bool = True,
        use_block_id: bool = True,
        fine_basis: Any = None,
        pooled_kwargs: dict | None = None,
        name: str | None = None,
        **pooled_extra: Any,
    ) -> None:
        super().__init__(name=name or "amplitude_segment_embedder")
        self.n_cg = int(n_cg)
        self.n_fine = int(n_fine)
        self.n_seg = int(n_seg)
        self.n_block = int(n_block)
        self.seg_per_block = self.n_seg // max(self.n_block, 1)
        self.token_dim = int(token_dim)
        self.channels = tuple(int(c) for c in channels)
        self.stem_stride = int(stem_stride)
        self.stem_channels = int(stem_channels)
        self.kernel_size = int(kernel_size)
        self.n_freq_subbands = int(n_freq_subbands)
        self.use_segment_id = bool(use_segment_id)
        self.use_block_id = bool(use_block_id)
        self._band_ranges = amplitude_band_ranges(self.n_seg, self.n_cg, self.n_fine)

        if self.stem_stride < 1:
            raise ValueError(f"stem_stride must be >= 1; got {stem_stride}")
        if self.stem_stride & (self.stem_stride - 1):
            raise ValueError(
                f"stem_stride must be a power of 2 (it is a chain of stride-2 "
                f"convolutions); got {stem_stride}"
            )
        self.stem_levels = int(np.log2(self.stem_stride))
        # Report the padding rather than let it be silent: at n_fine = 834,
        # 834 % 8 = 2, so the stem pads by 6 bins at the top of the band.
        self.stem_out_len = int(np.ceil(self.n_fine / self.stem_stride))
        self.stem_padding = self.stem_out_len * self.stem_stride - self.n_fine

        self._fine_basis = _basis_to_jax(fine_basis, self.n_fine)

        pk = dict(pooled_kwargs or {})
        pk.update(pooled_extra)
        pk.update(
            n_cg=self.n_cg, n_seg=self.n_seg, n_block=self.n_block,
            token_dim=self.token_dim, channels=self.channels,
            kernel_size=self.kernel_size, n_freq_subbands=self.n_freq_subbands,
            # IDs are added ONCE, here, on the concatenated token.
            use_segment_id=False, use_block_id=False,
        )
        self._pooled = SegmentTokenEmbedder(name="pooled", **pk)

    # --- contract ------------------------------------------------------

    @classmethod
    def get_band_ranges(
        cls, n_cg: int = 162, n_seg: int = 35, n_fine: int = 834, **_: Any
    ) -> list[tuple[int, int]]:
        return amplitude_band_ranges(int(n_seg), int(n_cg), int(n_fine))

    @property
    def n_bands(self) -> int:
        return self.n_seg

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    # --- the fixed, parameter-free front end ---------------------------

    def _frontend(self, z: jnp.ndarray) -> jnp.ndarray:
        """`(n_fine, 3)` complex whitened amplitudes -> `(n_fine, 46)`.

        JAX mirror of `data.amplitude_frontend.frontend_channels`; the numpy one
        is the readable definition and the parity target.
        """
        b = self._fine_basis
        p2 = jnp.abs(z) ** 2                                   # (n, 3)
        tr = p2.sum(axis=-1)
        ok = tr > 0.0
        inv_tr = jnp.where(ok, 1.0 / jnp.maximum(tr, _EPS), 0.0)

        chans = []
        for i in range(3):
            chans.append(jnp.where(ok, jnp.arcsinh(jnp.real(z[:, i])), 0.0))
            chans.append(jnp.where(ok, jnp.arcsinh(jnp.imag(z[:, i])), 0.0))
        chans.append(jnp.where(ok, jnp.log10(jnp.maximum(tr, _EPS)), 0.0))
        for i in range(3):
            chans.append(p2[:, i] * inv_tr)
        for i, j in _PAIRS:
            c = z[:, i] * jnp.conjugate(z[:, j])
            mag = jnp.abs(c)
            inv = jnp.where(mag > 0.0, 1.0 / jnp.maximum(mag, _EPS), 0.0)
            chans.append(jnp.real(c) * inv)
            chans.append(jnp.imag(c) * inv)
        for k in range(3):
            q = jnp.real(
                jnp.einsum("ni,nij,nj->n", jnp.conjugate(z), b["B_tilde"][k], z)
            )
            chans.append(q * inv_tr / jnp.maximum(b["B_norm"][k], _EPS))
        proj = jnp.einsum("mni,ni->mn", jnp.conjugate(b["t_tilde"]), z)
        n_mosa = b["t_tilde"].shape[0]
        for m in range(n_mosa):
            chans.append(
                jnp.abs(proj[m]) ** 2 * inv_tr / jnp.maximum(b["t_norm2"][m], _EPS)
            )
        nproj = jnp.einsum("ni,ni->n", jnp.conjugate(b["null_dir"]), z)
        chans.append(jnp.abs(nproj) ** 2 * inv_tr / jnp.maximum(b["null_norm2"], _EPS))

        def _xbin(a):
            """Unit `(a_{k+1} a_k*)`, ZERO-padded at the last bin, never wrapped."""
            c = a[1:] * jnp.conjugate(a[:-1])
            mag = jnp.abs(c)
            inv = jnp.where(mag > 0.0, 1.0 / jnp.maximum(mag, _EPS), 0.0)
            pad = jnp.zeros((1,), dtype=jnp.result_type(jnp.real(c)))
            return (
                jnp.concatenate([jnp.real(c) * inv, pad]),
                jnp.concatenate([jnp.imag(c) * inv, pad]),
            )

        for m in range(n_mosa):
            cs, sn = _xbin(proj[m])
            chans.append(cs)
            chans.append(sn)
        for i in range(3):
            cs, sn = _xbin(z[:, i])
            chans.append(cs)
            chans.append(sn)
        chans.append(b["const"][0])
        chans.append(b["const"][1])

        out = jnp.stack(chans, axis=-1)                        # (n_fine, 46)
        # A dropped segment reads as no data in EVERY channel, constants included.
        return jnp.where(ok[:, None], out, 0.0)

    # --- the amplitude trunk -------------------------------------------

    def _amp_trunk(self, feats: jnp.ndarray) -> jnp.ndarray:
        """`(n_fine, 46)` -> `(token_dim,)` via the stride-8 stem + pyramid."""
        h = hk.Conv1D(
            self.stem_channels, kernel_shape=7, padding="SAME", name="amp_in_conv",
        )(feats)
        for lvl in range(self.stem_levels):
            h = hk.Conv1D(
                self.stem_channels, kernel_shape=4, stride=2, padding="SAME",
                name=f"amp_stem{lvl}",
            )(h)
            h = jax.nn.gelu(h)

        C = self.channels
        h = hk.Conv1D(C[0], kernel_shape=3, padding="SAME", name="amp_proj")(h)
        pooled = []
        for i in range(len(C) - 1):
            h = _ResNet1DBlock(C[i], self.kernel_size, name=f"amp_enc{i}_blk")(h)
            pooled.append(self._pool(h))
            h = hk.Conv1D(
                C[i + 1], kernel_shape=4, stride=2, padding="SAME", name=f"amp_down{i}",
            )(h)
        h = _ResNet1DBlock(C[-1], self.kernel_size, name="amp_bottleneck")(h)
        pooled.append(self._pool(h))
        return hk.Linear(self.token_dim, name="amp_proj_out")(
            jnp.concatenate(pooled, axis=-1)
        )

    def _pool(self, h: jnp.ndarray) -> jnp.ndarray:
        """Sub-band `{mean, max}` pooling. Never a global mean over the band."""
        n = h.shape[0]
        K = max(1, min(self.n_freq_subbands, n))
        w = n // K
        out = []
        for k in range(K):
            seg = h[k * w: (k + 1) * w] if k < K - 1 else h[k * w:]
            out.append(seg.mean(axis=0))
            out.append(seg.max(axis=0))
        return jnp.concatenate(out, axis=-1)

    # --- forward -------------------------------------------------------

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        n_seg, n_cg, n_fine = self.n_seg, self.n_cg, self.n_fine
        w_pool = N_STORED_CHANNELS * n_cg
        w_amp = N_AMPLITUDE_CHANNELS * n_fine
        expected = n_seg * (w_pool + w_amp)
        if x.shape[-1] != expected:
            raise ValueError(
                f"AmplitudeSegmentEmbedder expects a flat ({expected},) vector = "
                f"n_seg {n_seg} x (22*{n_cg} + 6*{n_fine}); got {x.shape[-1]}. "
                "Build it with `flatten_amplitude_layout`."
            )
        per_chunk = x.reshape(n_seg, w_pool + w_amp)
        pooled_flat = per_chunk[:, :w_pool].reshape(-1)
        amp = per_chunk[:, w_pool:].reshape(n_seg, N_AMPLITUDE_CHANNELS, n_fine)

        # Pooled branch: the SAME module the pooled-only layout uses, IDs off.
        pooled_tokens = self._pooled(pooled_flat)              # (n_seg, token_dim)

        # Amplitude branch. Stored channels are `asinh` values, so invert first.
        z = jnp.stack(
            [jnp.sinh(amp[:, 2 * i, :]) + 1j * jnp.sinh(amp[:, 2 * i + 1, :])
             for i in range(3)],
            axis=-1,
        )                                                      # (n_seg, n_fine, 3)
        amp_tokens = hk.vmap(
            lambda zc: self._amp_trunk(self._frontend(zc)),
            in_axes=0, out_axes=0, split_rng=False,
        )(z)

        tokens = hk.Linear(self.token_dim, name="fuse")(
            jnp.concatenate([pooled_tokens, amp_tokens], axis=-1)
        )
        if self.use_segment_id:
            tokens = tokens + hk.Embed(
                vocab_size=n_seg, embed_dim=self.token_dim, name="segment_id",
            )(jnp.arange(n_seg))
        if self.use_block_id:
            tokens = tokens + hk.Embed(
                vocab_size=self.n_block, embed_dim=self.token_dim, name="block_id",
            )(jnp.arange(n_seg) // self.seg_per_block)
        return tokens


def _basis_to_jax(fine_basis: Any, n_fine: int) -> dict[str, Any]:
    """Move a `PhysicsChannelBasis` (or a zeroed stand-in) onto device."""
    if fine_basis is None:
        import warnings

        warnings.warn(
            "AmplitudeSegmentEmbedder: no fine_basis given, so the component, "
            "MOSA-glitch and null projections (front-end channels 16-25) and the "
            "two constants are ZERO. The cross-bin phase channels still work — "
            "they need only `z~` — but the glitch matched filters do not.",
            stacklevel=3,
        )
        return dict(
            B_tilde=jnp.zeros((3, n_fine, 3, 3), dtype=jnp.complex64),
            B_norm=jnp.ones((3, n_fine)),
            t_tilde=jnp.zeros((6, n_fine, 3), dtype=jnp.complex64),
            t_norm2=jnp.ones((6, n_fine)),
            null_dir=jnp.zeros((n_fine, 3), dtype=jnp.complex64),
            null_norm2=jnp.ones((n_fine,)),
            const=jnp.zeros((2, n_fine)),
        )
    if fine_basis.n_bins != n_fine:
        raise ValueError(
            f"fine_basis has {fine_basis.n_bins} bins, embedder expects {n_fine}"
        )
    return dict(
        B_tilde=jnp.asarray(fine_basis.B_tilde),
        B_norm=jnp.asarray(fine_basis.B_norm),
        t_tilde=jnp.asarray(fine_basis.t_tilde),
        t_norm2=jnp.asarray(fine_basis.t_norm2),
        null_dir=jnp.asarray(fine_basis.null_dir_whitened),
        null_norm2=jnp.asarray(fine_basis.null_norm2),
        const=jnp.asarray(fine_basis.embedder_constants()),
    )

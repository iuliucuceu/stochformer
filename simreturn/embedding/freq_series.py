"""`FreqSeriesEmbedder`: one generic frequency-series embedder for 1/3/6/9 tokens.

This is the union of `GlobalUNet1DEmbedder`, `XYZAutoGlobalUNet1DEmbedder` and
`XYZGlobalUNet1DEmbedder`, plus the parts of `SegmentTokenEmbedder`'s front end
that are NOT specific to the segmented layout. One class, three sizes: the
`(in_channels, n_tokens)` pair selects the A / AET-diag / XYZ-full rung and
nothing else changes.

It is a **posterior-mode** embedder. The band layout it declares is still a
contiguous partition of the flat data axis, so `make_node_id`, the z-score
sidecar and the score head all keep working, but nothing here is designed
around per-bin data-score outputs; with `trunk="encoder"` the decoder that only
ever existed to feed those heads is gone.

Exact-parity mode
-----------------
With

    use_coords=False, use_invariants=False, trunk="unet",
    n_freq_subbands=K, subband_scheme="index", pool_stats=("mean",),
    legendre_order=0, pool_weights="uniform", attn_pool_heads=0,
    shared_token_head=False

and `n_cg % K == 0`, the forward pass computes the same function as
`XYZGlobalUNet1DEmbedder` (`XYZAutoGlobalUNet1DEmbedder` for 3 channels into 3
tokens) to float rounding (one pooling matmul here against slice means there;
`test_parity_mode_reproduces_the_existing_embedder`), and every Haiku layer name
matches, so a trained embedder of either class loads into this one under the
same scope name (rename the checkpoint's scope prefix, e.g.
`xyz_global_unet1d_embedder/`, or build this class with that `name`). That is
what makes the Fisher comparison in `inference/embedding_fisher.py` a
measurement of the *change* rather than of two unrelated networks.

What this adds over the three classes it replaces
-------------------------------------------------

1. **Coordinate channels** (`use_coords`). `Conv1D(padding="SAME")` is
   translation-equivariant, so without these the ONLY absolute-frequency
   information reaching a token is which sub-band slot it came from. The
   segmented embedder carries `log10 f` and `1/sqrt(N_j)` too; the XYZ UNet
   embedders do not. Two channels are appended:

       log10 f, rescaled to [-1, 1] over the band
       1/sqrt(N_j)                 the coarse bin's DOF, i.e. its noise level

   Both are pure functions of `(f_min, f_max, t_obs_seconds, n_cg, cg_scheme)`,
   all JSON-safe scalars, so they round-trip through
   `TokenMetadata.embedder_extra_kwargs` and inference rebuilds them exactly.

2. **Rotation invariants** (`use_invariants`). `tr`, `I2/tr^2` and `det/tr^3`
   are properties of any 3x3 spectral matrix, independent of which noise or
   signal model produced it, so unlike the 13 channels of
   `data/physics_channels.py` they carry no model commitment and are always on
   by default. They are fixed nonlinear contractions the network cannot form
   with a 1x1 conv (a determinant is cubic), which is the whole reason to hand
   them over. Requires `zscore_mean` / `zscore_std` to undo the writer's
   per-band z-score first; without them the block is skipped and a warning
   fires, exactly as `SegmentTokenEmbedder` does for `lam_ratio`.

3. **Pluggable template contractions** (`extra_contractions`). The slot where a
   glitch/MOSA or MBHB matched-filter bank goes. Empty by default: a template
   bank IS a model commitment and does not belong in a generic embedder's
   defaults. Passed as an array at build time (like `AmplitudeSegmentEmbedder`'s
   `fine_basis`), not through JSON.

4. **Pooling that is not forced to be an equal-width mean.** See `_pool`.

5. **Optional shared token head** (`shared_token_head`), which replaces
   `n_tokens` unshared `tok{ti}_proj` heads with one shared head plus a learned
   group-identity embedding. That is what makes the 1/3/6/9 family literally the
   same weights at three sizes (the PatchTST / DINGO-T1 / `SegmentTokenEmbedder`
   recipe) instead of three unrelated parameter counts.

Cost note
---------
The embedder dominates the forward FLOPs, because the trunk runs at full
frequency resolution while the transformer only ever sees tens of tokens. So
everything added here that lives in the pooling or the token head is free, and
everything added at full `n_cg` is not. The coordinate/invariant channels cost
`k_init * n_extra * C[0]` MACs per bin in `init_conv` alone (under 1% of the
trunk at n_cg = 500, C[0] = 16 or 32); `trunk="encoder"` gives back roughly 2x.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Sequence

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from ..data.whitening import (  # noqa: F401  (re-exported: callers import it from here)
    WRITER_BAND_GROUPS,
    zscore_channel_stats,
)
from .base import PeriodogramEmbedder, register
from .global_unet1d import _ResNet1DBlock


DEFAULT_CHANNELS: tuple[int, ...] = (32, 64, 128, 256)
_ALLOWED_POOL_STATS: tuple[str, ...] = ("mean", "std", "max", "logsumexp")
_ALLOWED_SUBBAND_SCHEMES: tuple[str, ...] = ("index", "log_f", "equal_dof")
_ALLOWED_TRUNKS: tuple[str, ...] = ("unet", "encoder")
_ALLOWED_CROSS_REPR: tuple[str, ...] = ("coherence", "linear")

# Band-order cross pairs, matching `data/whitening.BAND_PERMUTATION`: channels
# 3..8 are (Re, Im) of XY, XZ, YZ with re/im ADJACENT.
_OFF_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))

# The invariants are computed on a matrix rescaled by `10 ** -max(log_diag)`,
# so only the RELATIVE dynamic range inside a bin can underflow. This clamp
# bounds it at 30 decades below the largest diagonal, far below any spread the
# simulator produces, and `det / tr^3` on a matrix normalised this way stays
# inside [0, 1/27] by construction, so no intermediate can overflow float32
# (which the un-normalised form would: an 8.3-decade diagonal spread cubes to
# 25 decades).
_LOG_DIAG_CLAMP: float = 30.0


# ---------------------------------------------------------------------------
# Channel-group / band layout
# ---------------------------------------------------------------------------

def default_channel_groups(in_channels: int, n_tokens: int) -> tuple[tuple[int, ...], ...]:
    """Which input channels each output token owns, in band order.

    The only non-uniform case is the one the project actually uses: 9 channels
    into 6 tokens is `3 autos + 3 cross`, where each cross token owns the
    adjacent (Re, Im) pair. Everything else is an even split, which requires
    `in_channels % n_tokens == 0`.

    The groups must be CONSECUTIVE and cover `range(in_channels)` so the flat
    data axis partitions into contiguous bands (`make_node_id`, the score head
    and `zscore_stats.npz` all assume that).
    """
    in_channels, n_tokens = int(in_channels), int(n_tokens)
    if in_channels == 9 and n_tokens == 6:
        return ((0,), (1,), (2,), (3, 4), (5, 6), (7, 8))
    if in_channels % n_tokens != 0:
        raise ValueError(
            f"no default channel grouping for in_channels={in_channels} into "
            f"n_tokens={n_tokens}: {in_channels} % {n_tokens} != 0 and the only "
            "special case is (9, 6) = 3 autos + 3 cross pairs. Pass "
            "`channel_groups` explicitly."
        )
    w = in_channels // n_tokens
    return tuple(tuple(range(t * w, (t + 1) * w)) for t in range(n_tokens))


def _normalise_groups(
    in_channels: int, n_tokens: int, channel_groups: Any
) -> tuple[tuple[int, ...], ...]:
    if channel_groups is None:
        groups = default_channel_groups(in_channels, n_tokens)
    else:
        groups = tuple(tuple(int(c) for c in g) for g in channel_groups)
    flat = [c for g in groups for c in g]
    if flat != list(range(int(in_channels))):
        raise ValueError(
            f"channel_groups must be consecutive and cover range({in_channels}) "
            f"exactly once, in order; got {groups}."
        )
    if len(groups) != int(n_tokens):
        raise ValueError(
            f"channel_groups has {len(groups)} groups but n_tokens={n_tokens}."
        )
    return groups


def freq_series_band_ranges(
    n_cg: int, groups: Sequence[Sequence[int]]
) -> list[tuple[int, int]]:
    """Contiguous `(start, end)` slices of the flat `(in_channels * n_cg,)` axis."""
    out: list[tuple[int, int]] = []
    cursor = 0
    for g in groups:
        width = len(tuple(g)) * int(n_cg)
        out.append((cursor, cursor + width))
        cursor += width
    return out


# ---------------------------------------------------------------------------
# Grid constants (coordinate channels)
# ---------------------------------------------------------------------------

def derive_grid_constants(
    n_cg: int,
    *,
    f_min: float | None = None,
    f_max: float | None = None,
    t_obs_seconds: float | None = None,
    cg_scheme: str = "log",
) -> np.ndarray:
    """`(2, n_cg)` float32: rescaled `log10 f` and `1/sqrt(N_j)`.

    `N_j` is the DOF that actually describes the stored data's sampling noise,
    which is NOT the same quantity for the two grid families:

      * `cg_scheme="hybrid_fourier"`: the fine grid IS the chunk's Fourier grid,
        so `N_j` is the partition's `n_per_bin` and the Welch-theoretic and
        counting conventions coincide (`core/segment_grid.py`).
      * `cg_scheme in ("log", "linear")`: the simulator's fine grid is spaced
        like the coarse grid (geomspace for "log", linspace for "linear"), so
        per `simulator/coarse_grain.py` the effective DOF is the COUNT of fine
        bins per coarse bin, not `round(df_cg / df_obs)`. Using the latter
        here would misstate the noise level of the low-frequency bins by the
        ratio of the two conventions, and it is `n_fine_per_cg` that
        `reference/wishart.py` and the SNR code already treat as the DOF.

        A consequence worth stating, because it is easy to read the DOF channel
        as informative when it is not: a geomspace fine grid under a geomspace
        coarse grid puts ~`n_fine / n_cg` fine bins in EVERY coarse bin, so on
        `cg_scheme="log"` this channel is very nearly constant and buys nothing
        beyond a bias. It earns its place on `hybrid_fourier`, where `N_j` runs
        from 1 in the linear head to hundreds in the log tail; that is the
        production grid.

    Everything is derived from JSON-safe scalars, so this round-trips through
    `TokenMetadata.embedder_extra_kwargs`.
    """
    n_cg = int(n_cg)
    out = np.zeros((2, n_cg), dtype=np.float32)
    if None in (f_min, f_max, t_obs_seconds):
        warnings.warn(
            "FreqSeriesEmbedder: no (f_min, f_max, t_obs_seconds) given, so the "
            "coordinate channels are zeroed. The network then has no notion of "
            "absolute frequency beyond which sub-band slot a feature landed in, "
            "and no notion of which bins are noisy.",
            stacklevel=2,
        )
        return out

    f_min, f_max, t_obs = float(f_min), float(f_max), float(t_obs_seconds)
    if str(cg_scheme) == "hybrid_fourier":
        from ..core.segment_grid import build_hybrid_fourier_partition

        part = build_hybrid_fourier_partition(f_min, f_max, t_obs, n_cg)
        f_rep = np.asarray(part.f_rep, dtype=np.float64)
        dof = np.asarray(part.n_per_bin, dtype=np.float64)
    else:
        from ..core.metadata import FreqGrid
        from ..simulator.coarse_grain import fine_bins_per_coarse_bin

        grid = FreqGrid(
            f_min=f_min, f_max=f_max, t_obs_seconds=t_obs,
            n_cg=n_cg, cg_scheme=str(cg_scheme),
        )
        f_rep = np.asarray(grid.coarse_freqs(), dtype=np.float64)
        dof = np.asarray(
            fine_bins_per_coarse_bin(grid.fine_freqs(), f_rep), dtype=np.float64
        )
    dof = np.maximum(dof, 1.0)

    lg = np.log10(f_rep)
    lo, hi = float(lg[0]), float(lg[-1])
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    # Centred and scaled to [-1, 1] rather than raw log10 f (which is ~ -4.5 at
    # the bottom of the LISA band): an O(1) input keeps `init_conv`'s effective
    # learning rate on this channel comparable to the data channels', which are
    # z-scored to unit scale by the writer.
    out[0] = ((lg - mid) / max(half, 1e-12)).astype(np.float32)
    out[1] = (1.0 / np.sqrt(dof)).astype(np.float32)
    return out


def dof_per_bin(
    n_cg: int,
    *,
    f_min: float | None = None,
    f_max: float | None = None,
    t_obs_seconds: float | None = None,
    cg_scheme: str = "log",
) -> np.ndarray | None:
    """`(n_cg,)` float64 DOF, or None when the grid scalars are absent."""
    if None in (f_min, f_max, t_obs_seconds):
        return None
    consts = derive_grid_constants(
        n_cg, f_min=f_min, f_max=f_max, t_obs_seconds=t_obs_seconds,
        cg_scheme=cg_scheme,
    )
    inv = np.asarray(consts[1], dtype=np.float64)
    return 1.0 / np.maximum(inv, 1e-30) ** 2


# ---------------------------------------------------------------------------
# Sub-band edges
# ---------------------------------------------------------------------------

def subband_edges(
    n_cg: int,
    n_freq_subbands: int,
    scheme: str = "index",
    *,
    dof: np.ndarray | None = None,
    log_f: np.ndarray | None = None,
) -> np.ndarray:
    """`(K + 1,)` int64 bin indices splitting `[0, n_cg)` into K sub-bands.

    Three schemes, and the choice matters more than it looks:

      * `"index"`: equal bin count. What every existing embedder does. On a
        hybrid or log grid the resulting slots correspond to nothing physical,
        and no scheme requires `n_cg % K == 0` here (the existing classes do
        only because their slicing loop assumes a constant width).
      * `"log_f"`: equal width in `log10 f`, so a slot is a fixed number of
        octaves regardless of where the grid changes density.
      * `"equal_dof"`: equal cumulative `sum(N_j)`, so every token pools the
        same number of underlying Fourier bins and therefore carries the same
        statistical weight for a broadband amplitude. On the hybrid grid, where
        `N_j` runs from 1 to hundreds inside one band, `"index"` gives the
        low-frequency head far more slots than its information justifies and
        `"equal_dof"` is the honest correction.

    Every scheme is clamped to strictly increasing edges, so no sub-band is
    empty even when K approaches n_cg. That clamp is also the limit of what
    `"equal_dof"` can deliver: DOF comes in whole coarse bins, and when one bin
    already carries more than `sum(N_j) / K` the slots cannot be equalised. At
    n_cg = 500 on the production stationary grid (3e-5 to 2.9e-2 Hz,
    `t_obs_seconds` = 1e6) the residual spread is 1.02x at K = 6 and 1.18x at
    K = 20, against 207x and 324x for `"index"`; at n_cg = 60 the granularity
    dominates and K above ~10 stops helping.
    """
    n_cg, K = int(n_cg), int(n_freq_subbands)
    if K < 1:
        raise ValueError(f"n_freq_subbands must be >= 1; got {K}")
    if K > n_cg:
        raise ValueError(f"n_freq_subbands ({K}) cannot exceed n_cg ({n_cg}).")
    if scheme not in _ALLOWED_SUBBAND_SCHEMES:
        raise ValueError(
            f"subband_scheme must be one of {_ALLOWED_SUBBAND_SCHEMES}; got {scheme!r}"
        )

    if scheme == "index" or (scheme == "log_f" and log_f is None) or (
        scheme == "equal_dof" and dof is None
    ):
        if scheme != "index":
            warnings.warn(
                f"FreqSeriesEmbedder: subband_scheme={scheme!r} needs the grid "
                "constants and they are absent; falling back to 'index'.",
                stacklevel=2,
            )
        edges = np.linspace(0, n_cg, K + 1)
    else:
        w = np.asarray(log_f if scheme == "log_f" else dof, dtype=np.float64)
        if scheme == "log_f":
            # Cumulative arc length in log f, which for a monotone grid is just
            # the rescaled coordinate; use bin-to-bin spacing so the first and
            # last bins get their share.
            d = np.diff(w)
            weights = np.concatenate([[d[0]], 0.5 * (d[:-1] + d[1:]), [d[-1]]])
            weights = np.maximum(weights, 1e-30)
        else:
            weights = np.maximum(w, 1e-30)
        cum = np.concatenate([[0.0], np.cumsum(weights)])
        targets = np.linspace(0.0, float(cum[-1]), K + 1)
        edges = np.interp(targets, cum, np.arange(n_cg + 1, dtype=np.float64))

    idx = np.round(edges).astype(np.int64)
    idx[0], idx[-1] = 0, n_cg
    # Force strict monotonicity forwards then backwards, so a crowded scheme
    # degrades to one-bin sub-bands instead of empty ones. The forward pass
    # touches the INTERIOR only: including `idx[K]` would let it walk past `n_cg`
    # (equal_dof at n_cg=60, K=20 would put the last edge at 64), after which the
    # backward pass would repair against a corrupted anchor and leave trailing
    # empty sub-bands.
    for k in range(1, K):
        idx[k] = max(idx[k], idx[k - 1] + 1)
    for k in range(K - 1, 0, -1):
        idx[k] = min(idx[k], idx[k + 1] - 1)
    if int(idx[0]) != 0 or np.any(np.diff(idx) < 1):
        raise ValueError(
            f"could not build {K} non-empty sub-bands over {n_cg} bins with "
            f"scheme {scheme!r}."
        )
    return idx


# ---------------------------------------------------------------------------
# The embedder
# ---------------------------------------------------------------------------

@register
class FreqSeriesEmbedder(hk.Module, PeriodogramEmbedder):
    """`(in_channels * n_cg,)` -> `(n_tokens, token_dim)`."""

    def __init__(
        self,
        n_cg: int = 500,
        in_channels: int = 9,
        n_tokens: int = 6,
        channel_groups: Any = None,
        # --- trunk ---
        channels: Sequence[int] = DEFAULT_CHANNELS,
        kernel_size: int = 3,
        upsample_kernel: int = 4,
        trunk: str = "unet",
        with_attention: bool = False,
        token_dim: int = 128,
        f_per_band: int | None = None,
        # --- fixed front end ---
        use_coords: bool = True,
        use_invariants: bool = True,
        cross_repr: str = "coherence",
        zscore_mean: Any = None,
        zscore_std: Any = None,
        f_min: float | None = None,
        f_max: float | None = None,
        t_obs_seconds: float | None = None,
        cg_scheme: str = "log",
        grid_constants: Any = None,
        extra_contractions: Any = None,
        extra_contraction_weights: Any = None,
        # --- pooling ---
        n_freq_subbands: int = 20,
        subband_scheme: str = "index",
        subband_bin_edges: Any = None,
        pool_stats: Sequence[str] = ("mean",),
        legendre_order: int = 0,
        pool_weights: str = "uniform",
        attn_pool_heads: int = 0,
        attn_pool_dim: int = 32,
        shared_token_head: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or "freq_series_embedder")
        n_cg = int(n_cg)
        in_channels = int(in_channels)
        n_tokens = int(n_tokens)
        if n_cg < 2:
            raise ValueError(f"n_cg must be >= 2; got {n_cg}")
        if in_channels not in (1, 3, 9):
            raise ValueError(
                f"in_channels must be 1, 3 or 9 (the A / AET-diag / XYZ-full "
                f"rungs of the real decomposition); got {in_channels}."
            )
        if trunk not in _ALLOWED_TRUNKS:
            raise ValueError(f"trunk must be one of {_ALLOWED_TRUNKS}; got {trunk!r}")
        if cross_repr not in _ALLOWED_CROSS_REPR:
            raise ValueError(
                f"cross_repr must be one of {_ALLOWED_CROSS_REPR}; got {cross_repr!r}"
            )
        if pool_weights not in ("uniform", "dof"):
            raise ValueError(
                f"pool_weights must be 'uniform' or 'dof'; got {pool_weights!r}"
            )
        stats = tuple(str(s) for s in pool_stats)
        bad = [s for s in stats if s not in _ALLOWED_POOL_STATS]
        if bad:
            raise ValueError(f"pool_stats entries must be in {_ALLOWED_POOL_STATS}; got {bad}")
        if len(set(stats)) != len(stats):
            raise ValueError(f"pool_stats has duplicates: {stats}")
        legendre_order = int(legendre_order)
        if legendre_order < 0:
            raise ValueError(f"legendre_order must be >= 0; got {legendre_order}")
        if not stats and legendre_order == 0 and int(attn_pool_heads) == 0:
            raise ValueError(
                "the pooling stage would emit nothing: give at least one of "
                "pool_stats, legendre_order >= 1, attn_pool_heads >= 1."
            )

        self.n_cg = n_cg
        self.in_channels = in_channels
        self.n_tokens = n_tokens
        self.groups = _normalise_groups(in_channels, n_tokens, channel_groups)
        self.channels = tuple(int(c) for c in channels)
        self.kernel_size = int(kernel_size)
        self.upsample_kernel = int(upsample_kernel)
        self.trunk = str(trunk)
        self.with_attention = bool(with_attention)
        self.token_dim = int(token_dim)
        self.f_per_band = int(f_per_band) if f_per_band is not None else int(self.channels[0])
        self.use_coords = bool(use_coords)
        self.use_invariants = bool(use_invariants)
        self.cross_repr = str(cross_repr)
        self.pool_stats = stats
        self.legendre_order = legendre_order
        self.pool_weights = str(pool_weights)
        self.attn_pool_heads = int(attn_pool_heads)
        self.attn_pool_dim = int(attn_pool_dim)
        self.shared_token_head = bool(shared_token_head)
        self._band_ranges = freq_series_band_ranges(n_cg, self.groups)

        # --- coordinate channels ------------------------------------------
        if grid_constants is None and self.use_coords:
            grid_constants = derive_grid_constants(
                n_cg, f_min=f_min, f_max=f_max,
                t_obs_seconds=t_obs_seconds, cg_scheme=cg_scheme,
            )
        # `_log_f` is taken from the NUMPY array, before the device transfer.
        # Reading it back off `self._coords` looks equivalent and is not: when
        # the embedder is constructed inside a `jax.jit` trace (which the Fisher
        # harness does), `jnp.asarray` stages a `device_put` and the result is a
        # TRACER, so `np.asarray` on it raises TracerArrayConversionError. The
        # sub-band edges are a cold-path constant and must never touch a tracer.
        self._coords = None
        self._log_f = None
        if grid_constants is not None:
            gc = np.asarray(grid_constants, dtype=np.float32)
            # (2, n_cg) is the canonical pair (rescaled log10 f, 1/sqrt(N_j)).
            # MORE ROWS ARE ALLOWED: any additional row is a further FIXED
            # per-bin scalar that rides along as a coordinate channel, which is
            # how `lam_ratio` (where the null-mode projection means anything at
            # all) and the log10 support of a template weight reach the trunk.
            # Row 0 must stay the rescaled log10 f, because the sub-band `log_f`
            # scheme and `_attn_pool`'s positional conditioning both read it.
            if gc.ndim != 2 or gc.shape[0] < 2 or gc.shape[1] != n_cg:
                raise ValueError(
                    f"grid_constants must be (k, {n_cg}) with k >= 2, row 0 the "
                    f"rescaled log10 f and row 1 the 1/sqrt(N_j); got {gc.shape}"
                )
            self._log_f = gc[0].astype(np.float64)
            self._coords = jnp.asarray(gc)
        self._dof = dof_per_bin(
            n_cg, f_min=f_min, f_max=f_max,
            t_obs_seconds=t_obs_seconds, cg_scheme=cg_scheme,
        )

        # --- z-score inversion, needed by the invariants -------------------
        self._zs_mean = None
        self._zs_std = None
        if zscore_mean is not None and zscore_std is not None:
            zm = np.asarray(zscore_mean, dtype=np.float64).reshape(-1)
            zs = np.asarray(zscore_std, dtype=np.float64).reshape(-1)
            if zm.shape != (in_channels,) or zs.shape != (in_channels,):
                raise ValueError(
                    f"zscore_mean/zscore_std must both be ({in_channels},); got "
                    f"{zm.shape} and {zs.shape}."
                )
            self._zs_mean = jnp.asarray(zm.astype(np.float32))
            self._zs_std = jnp.asarray(zs.astype(np.float32))
        elif (zscore_mean is None) != (zscore_std is None):
            raise ValueError("pass both zscore_mean and zscore_std, or neither.")

        if self.use_invariants and in_channels == 1:
            # tr IS the single channel; the block would duplicate it.
            self.use_invariants = False
        if self.use_invariants and self._zs_mean is None:
            warnings.warn(
                "FreqSeriesEmbedder: use_invariants=True but no zscore_mean / "
                "zscore_std, so the invariant channels are DISABLED. The shard "
                "stores z-scored values and tr / I2 / det are nonlinear, so they "
                "cannot be recovered without the affine constants. Pass them via "
                "`embedding.freq_series.zscore_channel_stats(...)`, or set "
                "use_invariants=False to silence this.",
                stacklevel=2,
            )
            self.use_invariants = False

        # --- pluggable template contractions -------------------------------
        self._extra = None
        if extra_contractions is not None:
            ec = np.asarray(extra_contractions)
            if ec.ndim != 4 or ec.shape[1:] != (n_cg, 3, 3):
                raise ValueError(
                    "extra_contractions must have shape (n_extra, n_cg, 3, 3); "
                    f"got {ec.shape}."
                )
            if in_channels != 9:
                raise ValueError(
                    "extra_contractions need the full 3x3 matrix, so they require "
                    f"in_channels=9; got {in_channels}."
                )
            if self._zs_mean is None:
                raise ValueError(
                    "extra_contractions require zscore_mean / zscore_std for the "
                    "same reason the invariants do."
                )
            self._extra = jnp.asarray(ec.astype(np.complex64))

        # --- optional per-bin weights on the contractions -------------------
        # THE MATCHED-FILTER KNOB. Without weights a contraction channel is
        # `Re tr(B^H S) / (||B||_F tr S)`, in which any frequency envelope in B
        # CANCELS EXACTLY, so the channel carries only the DIRECTION of B in the
        # 9-real-dimensional space of Hermitian 3x3 matrices. With a weight
        # `w_e(f)` it becomes the per-bin INTEGRAND of an incoherent matched
        # filter, so a sub-band mean is a partial `rho^2` up to one constant per
        # channel and the token head's Linear over all K sub-bands can complete
        # the band integral (a fixed per-channel constant is absorbed by the very
        # first conv, so only the SHAPE of `w_e` carries information).
        #
        # That is the best any statistic on the coarse sample covariance can be:
        # the COHERENT matched filter needs phase, and coarse-graining destroys
        # phase by construction (which is also why tau cancels identically for a
        # glitch).
        #
        # The weights are what make a BANK possible over a transient's shape
        # parameter when that parameter does not change the direction: a
        # shapelet glitch on a fixed MOSA has one direction and a beta-dependent
        # envelope, so `E_beta` weights on one direction IS the bank.
        self._extra_w = None
        if extra_contraction_weights is not None:
            if self._extra is None:
                raise ValueError(
                    "extra_contraction_weights given without extra_contractions: "
                    "a weight has nothing to weight."
                )
            ew = np.asarray(extra_contraction_weights, dtype=np.float64)
            if ew.shape != (int(self._extra.shape[0]), n_cg):
                raise ValueError(
                    "extra_contraction_weights must be "
                    f"({int(self._extra.shape[0])}, {n_cg}) to match "
                    f"extra_contractions; got {ew.shape}"
                )
            if not np.all(np.isfinite(ew)) or np.any(ew < 0.0):
                raise ValueError(
                    "extra_contraction_weights must be finite and non-negative: "
                    "they are a matched-filter measure, and a negative weight "
                    "would make the pooled partial sum uninterpretable."
                )
            s = ew.max(axis=1)
            if np.any(s <= 0.0):
                raise ValueError(
                    f"extra_contraction_weights rows must have a positive "
                    f"maximum; rows {list(np.flatnonzero(s <= 0.0))} do not."
                )
            # MAX-normalised, not sum-normalised, and the choice is load-bearing
            # in two ways. (1) A row of ONES then reproduces the unweighted
            # channel EXACTLY, so one array carries both the weighted
            # matched-filter entries and the plain direction entries with no
            # special-casing and no `None` rows. (2) It keeps every weighted
            # channel O(1) where its template has support instead of O(1/n_cg),
            # i.e. 2.7 decades better conditioned at n_cg = 512, and the constant
            # it costs is absorbed by `init_conv` (only the SHAPE of the weight
            # carries information).
            # Normalised HERE rather than trusted from the caller so the property
            # holds however the bank was built.
            self._extra_w = jnp.asarray((ew / s[:, None]).astype(np.float32))

        # --- sub-band edges -------------------------------------------------
        if subband_bin_edges is not None:
            edges = np.asarray(subband_bin_edges, dtype=np.int64).reshape(-1)
            if edges[0] != 0 or edges[-1] != n_cg or np.any(np.diff(edges) < 1):
                raise ValueError(
                    f"subband_bin_edges must start at 0, end at n_cg={n_cg} and be "
                    f"strictly increasing; got {edges}."
                )
        else:
            edges = subband_edges(
                n_cg, n_freq_subbands, str(subband_scheme),
                dof=self._dof, log_f=self._log_f,
            )
        self.subband_scheme = str(subband_scheme)
        self._edges = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
        self.n_freq_subbands = len(self._edges)
        self._pool_basis = self._build_pool_basis()

    # ------------------------------------------------------------------
    # Contract
    # ------------------------------------------------------------------

    @classmethod
    def get_band_ranges(
        cls,
        n_cg: int = 500,
        in_channels: int = 9,
        n_tokens: int = 6,
        channel_groups: Any = None,
        **_: Any,
    ) -> list[tuple[int, int]]:
        groups = _normalise_groups(int(in_channels), int(n_tokens), channel_groups)
        return freq_series_band_ranges(int(n_cg), groups)

    @classmethod
    def shard_channel_selection(
        cls, in_channels: int = 9, **_: Any
    ) -> tuple[int, ...] | None:
        """Which of the 9 band-ordered shard channels this rung consumes.

        9 -> the whole shard; 3 -> the auto diagonals (XX, YY, ZZ); 1 -> the
        first auto alone, which under `channels: AET` is the A channel.
        """
        in_channels = int(in_channels)
        if in_channels == 9:
            return None
        if in_channels == 3:
            return (0, 1, 2)
        if in_channels == 1:
            return (0,)
        raise ValueError(f"in_channels must be 1, 3 or 9; got {in_channels}")

    @property
    def n_bands(self) -> int:
        return self.n_tokens

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        return self._band_ranges

    @property
    def n_input_features(self) -> int:
        """Channels `init_conv` actually sees, after the fixed front end."""
        n = self.in_channels
        if self.use_coords and self._coords is not None:
            n += int(self._coords.shape[0])      # 2 canonical + any extra rows
        if self.use_invariants:
            n += 3 if self.in_channels == 9 else 1
        if self._extra is not None:
            n += int(self._extra.shape[0])
        return n

    # ------------------------------------------------------------------
    # Fixed front end
    # ------------------------------------------------------------------

    def _unzscore(self, h: jax.Array) -> jax.Array:
        """`(n_cg, in_channels)` z-scored -> raw stored representation."""
        return h * self._zs_std[None, :] + self._zs_mean[None, :]

    def _rebuild_matrix(self, raw: jax.Array) -> tuple[jax.Array, jax.Array]:
        """`(n_cg, 9)` raw band-ordered channels -> `(S_hat, log10_scale)`.

        `S = 10**log10_scale * S_hat` with `max_k S_hat_kk == 1` per bin. Mirrors
        `data/whitening.MatrixWhitening.from_scale_free_9channel` (and
        `from_9channel` for `cross_repr="linear"`), which are the writer-side
        definitions this must not drift from, but factors the per-bin scale out
        first: the whitened diagonal spans 8.3 decades over the prior, so a
        determinant of the un-normalised matrix overflows float32.
        """
        log_diag = raw[:, 0:3]
        scale = jnp.max(log_diag, axis=-1)                     # (n_cg,)
        rel = jnp.clip(log_diag - scale[:, None], -_LOG_DIAG_CLAMP, 0.0)
        diag = jnp.power(10.0, rel)                            # (n_cg, 3), max 1
        S = jnp.zeros(raw.shape[:1] + (3, 3), dtype=jnp.complex64)
        for k in range(3):
            S = S.at[:, k, k].set(diag[:, k].astype(jnp.complex64))
        for k, (i, j) in enumerate(_OFF_PAIRS):
            re = raw[:, 3 + 2 * k]
            im = raw[:, 4 + 2 * k]
            val = (re + 1j * im).astype(jnp.complex64)
            if self.cross_repr == "coherence":
                # g_ij is already scale-free, so it multiplies the NORMALISED
                # diagonals and the factored scale carries through unchanged.
                val = val * jnp.sqrt(diag[:, i] * diag[:, j]).astype(jnp.complex64)
            else:
                val = val * jnp.power(10.0, -scale).astype(jnp.complex64)
            S = S.at[:, i, j].set(val)
            S = S.at[:, j, i].set(jnp.conjugate(val))
        return S, scale

    def _front_end(self, h: jax.Array) -> jax.Array:
        """`(n_cg, in_channels)` -> `(n_cg, n_input_features)`."""
        parts = [h]
        if self.use_coords and self._coords is not None:
            parts.append(jnp.transpose(self._coords, (1, 0)).astype(h.dtype))
        if self.use_invariants or self._extra is not None:
            raw = self._unzscore(h)
            if self.in_channels == 9:
                S, scale = self._rebuild_matrix(raw)
                # Every quantity below is computed on the NORMALISED matrix; the
                # ratios are scale-invariant by construction and only `log10 tr`
                # needs the factored scale added back.
                tr = jnp.real(jnp.trace(S, axis1=-2, axis2=-1))        # in (0, 3]
                tr_safe = jnp.maximum(tr, 1e-30)
                if self.use_invariants:
                    # I2 = (tr^2 - tr(S^2)) / 2 and det, both real for HPD S.
                    tr_S2 = jnp.real(jnp.einsum("fij,fji->f", S, S))
                    i2 = 0.5 * (tr ** 2 - tr_S2)
                    det = jnp.real(jnp.linalg.det(S))
                    parts.append(
                        jnp.stack(
                            [
                                scale + jnp.log10(tr_safe),
                                i2 / tr_safe ** 2,      # in [0, 1/3]
                                det / tr_safe ** 3,     # in [0, 1/27]
                            ],
                            axis=-1,
                        ).astype(h.dtype)
                    )
                if self._extra is not None:
                    # Fixed bilinear template projections, normalised the same
                    # way `data/physics_channels.py` normalises its MOSA block:
                    # tr(B^H S) / (||B||_F * tr), so the channel is scale-free
                    # and the factored per-bin scale cancels exactly.
                    B = self._extra                                     # (E, n_cg, 3, 3)
                    num = jnp.real(jnp.einsum("efij,fij->fe", jnp.conjugate(B), S))
                    nrm = jnp.maximum(
                        jnp.sqrt(jnp.real(jnp.einsum("efij,efij->fe", jnp.conjugate(B), B))),
                        1e-30,
                    )
                    ch = num / (nrm * tr_safe[:, None])            # (n_cg, E)
                    if self._extra_w is not None:
                        # -> the per-bin integrand of an incoherent matched
                        # filter: summing over f gives rho^2 up to one
                        # constant per channel. `_extra_w` is (E, n_cg) and
                        # MAX-normalised per row (see `__init__`).
                        ch = ch * jnp.transpose(self._extra_w, (1, 0)).astype(ch.dtype)
                    parts.append(ch.astype(h.dtype))
            elif self.use_invariants:
                # Autos only: tr is the sum of the diagonals and is the only
                # invariant the rung can form. I2 and det need the off-diagonals.
                scale = jnp.max(raw, axis=-1)
                rel = jnp.clip(raw - scale[:, None], -_LOG_DIAG_CLAMP, 0.0)
                tr = jnp.sum(jnp.power(10.0, rel), axis=-1)
                parts.append((scale + jnp.log10(tr))[:, None].astype(h.dtype))
        return jnp.concatenate(parts, axis=-1)

    # ------------------------------------------------------------------
    # Trunk (layer names are a load-bearing contract with
    # `bridge.weight_transfer` and with `XYZGlobalUNet1DEmbedder`)
    # ------------------------------------------------------------------

    def _resnet_stack(self, h: jax.Array, ch: int, tag: str) -> jax.Array:
        h = _ResNet1DBlock(ch, self.kernel_size, name=f"{tag}_blk0")(h)
        h = _ResNet1DBlock(ch, self.kernel_size, name=f"{tag}_blk1")(h)
        if self.with_attention:
            h = self._self_attn(h, ch, tag=f"{tag}_attn")
        return h

    def _self_attn(self, h: jax.Array, ch: int, tag: str) -> jax.Array:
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

    # NOTE: the trunk is written INLINE in `__call__` rather than factored into
    # a `_body` helper. Haiku prefixes every module created inside a method
    # other than `__call__` with `~<method_name>`, so a helper would rename
    # `init_conv` to `~_body/init_conv` and silently break both parity with
    # `XYZGlobalUNet1DEmbedder` and `bridge.weight_transfer`. `_resnet_stack`
    # is kept as a method because the classes being matched also call it from
    # one, so the `~_resnet_stack` prefix is part of the existing contract.

    # ------------------------------------------------------------------
    # Pooling
    # ------------------------------------------------------------------

    def _build_pool_basis(self) -> dict[str, Any]:
        """Cold-path constants: per-sub-band weights and Legendre modes.

        Stored as one dense `(K, n_cg)` weight matrix per mode so the whole pool
        is a single `(n_modes*K, n_cg) @ (n_cg, F)` matmul instead of a Python
        loop over K slices. At K = 20 and n_cg = 500 that is 10k MACs per
        feature, i.e. nothing, and it removes the `n_cg % K == 0` constraint the
        loop-based embedders carry.

        Sub-band positions for the shape modes are taken on the BIN INDEX axis,
        mapped to [-1, 1] inside each sub-band. Not on log f: the sub-band edges
        already carry the frequency-axis choice (`subband_scheme`), and making
        the within-band coordinate depend on the grid as well would mean the
        same `legendre_order` describes a different function on every run.

        Mode 0 is the weighted mean. Modes 1..P are the coefficients of `xi^p`
        in the weighted LEAST-SQUARES polynomial fit over the sub-band, i.e.
        literally slope, curvature and so on. The naive alternative (project
        onto `P_p(xi)` and scale by `sqrt(2p+1)`) is wrong on a discrete grid:
        the Legendre polynomials are orthogonal under the continuous integral,
        not under an n-point sum, so `mean(P_2(xi)) ~ 1/(n-1)` and mode 2 picks
        up a term proportional to the sub-band MEAN. At n = 15 that leak is 7%
        of the mean, which for a log-PSD feature is far larger than the
        curvature being measured. The LS coefficients are exactly zero on any
        polynomial of lower degree, which is the property that makes them
        readable, and they cost the same single matmul.
        """
        K = len(self._edges)
        n_cg = self.n_cg
        if self.pool_weights == "dof" and self._dof is None:
            warnings.warn(
                "FreqSeriesEmbedder: pool_weights='dof' needs the grid constants "
                "and they are absent; falling back to uniform weights.",
                stacklevel=2,
            )
        base = np.ones(n_cg, dtype=np.float64)
        if self.pool_weights == "dof" and self._dof is not None:
            # Precision weighting. A coarse bin's log-power has variance
            # psi'(N_j), so an unweighted mean over a sub-band that mixes N_j = 1
            # with N_j = 100 bins is not the right estimator of anything. Weights
            # proportional to N_j are the linear-power precision weights; the
            # exact log-power ones are 1/psi'(N_j) ~ N_j - 1/2, so N_j over-weights
            # a bin by ~1/(2 N_j) relative (5% at N_j = 10, 18% at N_j = 3).
            base = np.asarray(self._dof, dtype=np.float64)

        n_modes = 1 + self.legendre_order
        W = np.zeros((n_modes, K, n_cg), dtype=np.float64)
        for k, (lo, hi) in enumerate(self._edges):
            w = base[lo:hi].copy()
            w /= max(w.sum(), 1e-300)
            n = hi - lo
            xi = np.zeros(1) if n == 1 else np.linspace(-1.0, 1.0, n)
            W[0, k, lo:hi] = w
            if n_modes == 1:
                continue
            # A sub-band with n bins can support at most degree n-1; higher
            # modes stay exactly zero rather than being fitted from nothing.
            deg = min(self.legendre_order, n - 1)
            X = np.vander(xi, deg + 1, increasing=True)        # (n, deg+1)
            A = X.T * w[None, :]                               # (deg+1, n)
            pinv = np.linalg.pinv(A @ X) @ A                   # (deg+1, n)
            for p in range(1, min(n_modes, deg + 1)):
                W[p, k, lo:hi] = pinv[p]
        # Hard-slice masks for the order statistics (max / logsumexp / std),
        # which are not linear and so cannot ride the matmul.
        M = np.zeros((K, n_cg), dtype=np.float64)
        for k, (lo, hi) in enumerate(self._edges):
            M[k, lo:hi] = 1.0
        # Kept in float64 on the numpy side and handed to `jnp.asarray`, which
        # narrows to float32 when x64 is off. Baking float32 in here would cap
        # the whole pool at ~1e-7 even in an x64 context, which shows up as a
        # spurious parity gap against the embedders this one has to reproduce.
        return {
            "W": jnp.asarray(W),                           # (n_modes, K, n_cg)
            "M": jnp.asarray(M),                           # (K, n_cg)
            "counts": jnp.asarray(M.sum(axis=1)),
        }

    def _pool(self, h_band: jax.Array, ti: int, mods: dict | None = None) -> jax.Array:
        """`(n, F)` features -> `(n_pooled,)`, where `n` may be < n_cg.

        With `trunk="encoder"` the feature map is downsampled, so the constant
        sub-band matrices are resampled by nearest-neighbour on the bin axis
        rather than silently pooling the wrong bins.
        """
        n = h_band.shape[0]
        W, M = self._pool_basis["W"], self._pool_basis["M"]
        if n != self.n_cg:
            idx = jnp.floor(
                jnp.arange(self.n_cg) * (n / float(self.n_cg))
            ).astype(jnp.int32)
            idx = jnp.clip(idx, 0, n - 1)
            # Scatter-add the per-bin weights onto the coarser axis.
            W = jax.vmap(
                jax.vmap(lambda w: jnp.zeros(n, w.dtype).at[idx].add(w))
            )(W)
            M = jax.vmap(lambda m: jnp.zeros(n, m.dtype).at[idx].max(m))(M)
        counts = jnp.maximum(M.sum(axis=1), 1.0)

        # Each entry is (K, F). They are interleaved K-major at the end, so with
        # a single statistic the flat layout is bin-block-then-feature, exactly
        # what `XYZGlobalUNet1DEmbedder`'s Python loop produces, which is what
        # makes a trained `tok{ti}_proj` transferable in parity mode.
        out = []
        modes = jnp.einsum("pkn,nf->pkf", W, h_band)          # (n_modes, K, F)
        wmean = modes[0]
        if "mean" in self.pool_stats:
            out.append(wmean)
        for p in range(1, W.shape[0]):
            out.append(modes[p])
        if "std" in self.pool_stats:
            sq = jnp.einsum("kn,nf->kf", W[0], h_band ** 2)
            out.append(jnp.sqrt(jnp.maximum(sq - wmean ** 2, 1e-12)))
        if "max" in self.pool_stats:
            big = (1.0 - M) * jnp.asarray(1e30, h_band.dtype)
            out.append(jnp.max(M[:, :, None] * h_band[None] - big[:, :, None], axis=1))
        if "logsumexp" in self.pool_stats:
            # A smooth mean-to-max interpolation with a learned per-token
            # temperature: `max` has zero gradient almost everywhere, which is a
            # poor way to feed a score network, while beta -> 0 recovers the mean
            # and beta -> inf the max. softplus keeps beta > 0.
            raw_beta = hk.get_parameter(
                f"lse_beta_{ti}" if not self.shared_token_head else "lse_beta",
                shape=(), dtype=h_band.dtype, init=hk.initializers.Constant(0.5413),
            )
            beta = jax.nn.softplus(raw_beta) + 1e-3
            z = beta * h_band                                  # (n, F)
            zmax = jnp.max(M[:, :, None] * z[None] - (1.0 - M)[:, :, None] * 1e30, axis=1)
            ex = jnp.exp(z[None] - zmax[:, None, :]) * M[:, :, None]
            out.append(zmax / beta + jnp.log(ex.sum(axis=1) / counts[:, None]) / beta)

        # (n_out, K, F) -> (K, n_out, F) -> flat, i.e. K-major.
        flat = [jnp.transpose(jnp.stack(out, axis=0), (1, 0, 2)).reshape(-1)]
        if self.attn_pool_heads > 0:
            flat.append(self._attn_pool(h_band, ti, mods))
        return jnp.concatenate(flat, axis=-1)

    def _attn_pool(self, h_band: jax.Array, ti: int, mods: dict) -> jax.Array:
        """Learned-query cross-attention pool: `(n, F)` -> `(heads*attn_pool_dim,)`.

        The token is a set of learned queries attending over the frequency axis,
        so *where* it reads is learned rather than fixed by the sub-band edges.
        Cost is O(n * F * heads * attn_pool_dim), which at n = 500, F = 16 and
        `heads * attn_pool_dim = 32` is ~0.5 MMAC against the trunk's ~50 at
        `channels = (16, 32, 64, 128)`, i.e. free. The attention weights are also a
        free diagnostic: they say which frequencies this token actually used.

        The `hk.Linear`s arrive prebuilt in `mods` rather than being constructed
        here: Haiku UNIQUIFIES a repeated module name inside one transform
        (`attn_key`, `attn_key_1`, ...), so constructing them per token would
        silently give `shared_token_head=True` six independent copies instead of
        one shared set. `hk.get_parameter` has no such behaviour and is safe to
        call per token, which is why the temperature below stays inline.
        """
        H, dk = self.attn_pool_heads, self.attn_pool_dim
        suffix = "" if self.shared_token_head else f"_{ti}"
        k = mods["attn_key"](h_band)                                 # (n, H*dk)
        v = mods["attn_val"](h_band)
        n = h_band.shape[0]
        k = k.reshape(n, H, dk)
        v = v.reshape(n, H, dk)
        q = hk.get_parameter(
            f"attn_query{suffix}", shape=(H, dk), dtype=h_band.dtype,
            init=hk.initializers.VarianceScaling(1.0),
        )
        if self._coords is not None:
            # Continuous frequency conditioning on the KEYS, not an additive
            # positional code on the tokens: on a non-uniform grid the bin index
            # is not the physical coordinate (Dingo-T1, arXiv:2512.02968, makes
            # the same choice and rejects additive encodings for that reason).
            pos = jnp.transpose(self._coords, (1, 0)).astype(h_band.dtype)
            if pos.shape[0] != n:
                idx = jnp.clip(
                    jnp.floor(jnp.arange(n) * (self.n_cg / float(n))).astype(jnp.int32),
                    0, self.n_cg - 1,
                )
                pos = pos[idx]
            k = k + mods["attn_pos"](pos).reshape(n, H, dk)
        logits = jnp.einsum("nhd,hd->nh", k, q) / math.sqrt(dk)
        w = jax.nn.softmax(logits, axis=0)                            # (n, H)
        return jnp.einsum("nh,nhd->hd", w, v).reshape(-1)

    # ------------------------------------------------------------------
    # Forward (single sample; vmapped externally by the score model)
    # ------------------------------------------------------------------

    def __call__(self, x: jax.Array) -> jax.Array:
        expected = self.in_channels * self.n_cg
        if x.shape[-1] != expected:
            raise ValueError(
                f"FreqSeriesEmbedder expects a flat ({expected},) vector = "
                f"in_channels {self.in_channels} x n_cg {self.n_cg}; got "
                f"{x.shape[-1]}."
            )
        h = x.reshape(self.in_channels, self.n_cg)
        h = jnp.transpose(h, (1, 0))                       # (n_cg, in_channels)
        h = self._front_end(h)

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
        if self.trunk == "unet":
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

        F = self.f_per_band
        h = hk.Conv1D(
            self.n_tokens * F, kernel_shape=1, padding="SAME", name="output_proj",
        )(h)

        # Build every per-token module ONCE, here, outside the loop, and NOT in
        # a helper method: Haiku uniquifies a repeated module name (so building
        # inside the loop would give `shared_token_head=True` six independent
        # copies) and prefixes anything built in a non-`__call__` method with
        # `~<method>` (so a helper would rename `tok0_proj` and break parity
        # with `XYZGlobalUNet1DEmbedder` and `bridge.weight_transfer`).
        if self.shared_token_head:
            _head = hk.Linear(self.token_dim, name="tok_proj")
            heads = [_head] * self.n_tokens
        else:
            heads = [
                hk.Linear(self.token_dim, name=f"tok{ti}_proj")
                for ti in range(self.n_tokens)
            ]
        if self.attn_pool_heads > 0:
            _w = self.attn_pool_heads * self.attn_pool_dim
            _suffixes = [""] if self.shared_token_head else [
                f"_{ti}" for ti in range(self.n_tokens)
            ]
            _built = []
            for sfx in _suffixes:
                m = {
                    "attn_key": hk.Linear(_w, name=f"attn_key{sfx}"),
                    "attn_val": hk.Linear(_w, name=f"attn_val{sfx}"),
                }
                if self._coords is not None:
                    m["attn_pos"] = hk.Linear(_w, name=f"attn_pos{sfx}")
                _built.append(m)
            pool_mods = _built * self.n_tokens if self.shared_token_head else _built
        else:
            pool_mods = [{} for _ in range(self.n_tokens)]
        tokens = [
            heads[ti](self._pool(h[:, ti * F:(ti + 1) * F], ti, pool_mods[ti]))
            for ti in range(self.n_tokens)
        ]
        toks = jnp.stack(tokens, axis=0)                   # (n_tokens, token_dim)

        if self.shared_token_head:
            # Identity has to come from somewhere once the head is shared.
            toks = toks + hk.Embed(
                vocab_size=self.n_tokens, embed_dim=self.token_dim, name="group_id",
            )(jnp.arange(self.n_tokens))
        return toks

"""DEPRECATED (2026-11-06): independent time-domain forward model (gate G9), used only
by the misc/route_alpha_2026-08 study; last used by no run; known issues: none
recorded. See DEPRECATED.md.

Route alpha: the independent time-domain forward model (gate G9).

**The only thing that can falsify the forward model.** SBC/TARP/L-C2ST validate
the posterior against the simulator, and the reference likelihood uses the same
`C(f)`, so both are blind to a wrong `C(f)` or a wrong spectral estimator. Route
alpha generates the data a second, independent way:

```
per block b:  C_b on a LINEAR grid at df = 1/T_block
              cholesky -> complex-normal draw -> irfft -> x_b(t)
x(t) = concat(x_0..x_4)            # dt = T_chunk/1838
x(t) = H_ref * x(t)                # fixed matrix prewhitener (frequency-domain)
per chunk c:  rfft -> periodogram -> coarse-grain -> S_bar
```

and compares against the production `simulate_segmented` draw.

A systematics instrument for a few hundred observations, NOT the production
simulator.

---

## The nine things that would make this silently measure the wrong thing

Each is a reason the code looks the way it does.

1. **The block grid must not move the spline knots.** `backgrounds` pins the
   spline's edge knots to `log(freq[0])` / `log(freq[-1])` of the grid it is
   BUILT on, and `cli/common._resolve_knots` derives the interior knots from the
   same endpoints. Building on the natural block grid
   (`k <= floor(f_max*T_block)`) moves all six knots: a large error in `C_total`
   at a random prior draw, while exactly zero at `theta_spline = 0`, so every
   fiducial smoke test passes and the study is garbage. **Fix: truncate the
   block grid at `7 * k_hi`**, which makes the band edges bit-identical in
   float64 (e.g. `835/28800 == 5845/201600` exactly), hence the knots
   bit-identical. `validate()` asserts this.
2. **Never call `update_freq`.** `FunctionalNoiseModel.update_freq` re-evaluates
   `ref_psd_func(freq)`, but the callables `templates.py` supplies close over an
   analytic model that IGNORES its `freq` argument, so the reference PSD silently
   keeps the OLD grid's values, with no exception and the right output shape.
   Always rebuild via `make_noise_signal_models_on_grid`.
3. **`C` is ONE-SIDED in backgrounds' own periodogram convention**
   (`backgrounds/psd.py:178`: `x_tf = fft(wd*x) * sqrt(2/(k2*fs))`, so with a
   rectangular window `z = sqrt(2/T) * X(f)` where `X = dt * FFT`). A factor 2
   here is frequency-independent, so it survives every shape diagnostic and reads
   exactly like a uniform leakage excess.
4. **The glitch is on a DIFFERENT convention from the noise, deliberately.**
   Production's `delta_z = X_glitch/sqrt(T_chunk)`, which is `sqrt(2)` below the
   noise footing of item 3. Simulator and reference share it, so they agree with
   each other, and the factor is folded into the `log_dv` prior (see
   `glitch.py`). Route alpha must therefore reproduce production's convention
   LITERALLY, not infer it from the noise.
5. **Both leakage kernels are needed.** `E[P] = K+ C + K- C^T`. `K+` alone has
   row sums below 1 (most at low frequency), so a single-kernel formula is a
   low-frequency error on the diagonal. `K+ + K-` has row sums exactly 1 over
   the full band (Parseval).
6. **`N_j` must come from the partition.** Some bins have
   `n_per_bin != round(bin_width/df)`, by one. Re-deriving it from the coarse
   edges shifts those bins' variance by `1/N_j` and looks like MC noise.
7. **`S_bar` is a MEAN over `N_j` fine bins, not a sum.** Many low bins have
   `N_j = 1`, where mean, sum and width-weighted mean coincide, so a low-band
   smoke test cannot tell them apart.
8. **The Cholesky regulariser is part of the forward model.**
   `E[z z^H] = C + max(tr(C)/3 * 1e-12, 1e-100) I`. Only visible in the near-null
   direction, which is exactly what the null-mode channel monitors. Imported from
   `simulate_segmented`, never re-typed.
9. **"The same underlying realisation" is not achievable by sharing a seed.**
   Production draws `n_fine` iid CN vectors per chunk; route alpha draws
   `7 (n_fine - 1) + 1` per block on a 7x finer grid, and the map between them
   IS the operator under test.
   So the comparison is explicitly a MOMENT comparison, with the deterministic
   `K` route as the primary instrument and Monte Carlo only as a check on `K`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .simulate_segmented import SIM_CHOLESKY_ABS_FLOOR, SIM_CHOLESKY_REG_EPS

# 2.2 * f_max * T_chunk = 1837.44 -> 1838, i.e. Nyquist at 1.1 f_max: every
# window correlates the very top bin at Nyquist, so route alpha samples above it.
# N_block = 7 * N_CHUNK and N_total = 35 * N_CHUNK must be integers, which is
# what forces the multiple-of-7 rather than a plain ceil of T_block/dt.
N_CHUNK_DEFAULT: int = 1838
SEVEN: int = 7          # chunks per noise block; hard-wired by the 35 = 5 x 7 nesting


@dataclass(frozen=True)
class RouteAlphaGrid:
    """The time and frequency grids, with the bit-identical-band-edge guarantee.

    `k_lo`/`k_hi` index the CHUNK Fourier grid (`k/T_chunk`); the block grid is
    `k/(7 T_chunk)` and the in-band block sub-grid runs `7*k_lo .. 7*k_hi`, so
    every chunk-grid frequency is exactly a block-grid frequency (item 1).
    """

    t_chunk: float
    n_chunk: int
    n_seg: int
    n_block_groups: int
    k_lo: int
    k_hi: int

    @property
    def seg_per_block(self) -> int:
        return self.n_seg // self.n_block_groups

    @property
    def dt(self) -> float:
        return self.t_chunk / self.n_chunk

    @property
    def n_block(self) -> int:
        return self.seg_per_block * self.n_chunk

    @property
    def t_block(self) -> float:
        return self.seg_per_block * self.t_chunk

    @property
    def f_nyquist(self) -> float:
        return 0.5 / self.dt

    @property
    def chunk_freqs(self) -> np.ndarray:
        """The in-band CHUNK Fourier frequencies: production's fine grid.

        Built as `arange(k) * df` with `df = 1/T`, EXACTLY as
        `core.segment_grid.chunk_fourier_grid` does. `arange(k) / T` is a
        different float64 expression and differs from it by one ULP in some
        bins, which `validate` then rejects. That rejection is correct (the whole
        point of the bit-identity check is that a 1e-16 endpoint shift moves the
        spline knots), so this matches production's arithmetic rather than
        loosening the check.
        """
        return np.arange(self.k_lo, self.k_hi + 1) * (1.0 / self.t_chunk)

    @property
    def block_freqs(self) -> np.ndarray:
        """The in-band BLOCK Fourier frequencies (7x denser, same endpoints)."""
        return np.arange(self.seg_per_block * self.k_lo,
                         self.seg_per_block * self.k_hi + 1) * (1.0 / self.t_block)

    @property
    def n_block_bins(self) -> int:
        return self.seg_per_block * (self.k_hi - self.k_lo) + 1

    def validate(self, fine_freqs: np.ndarray) -> None:
        """Refuse anything that would silently change the forward model."""
        if self.n_seg % self.n_block_groups:
            raise ValueError(
                f"n_seg={self.n_seg} must be a multiple of "
                f"n_block_groups={self.n_block_groups}"
            )
        if self.seg_per_block != SEVEN:
            raise ValueError(
                f"route alpha assumes the 35 = 5 x 7 nesting; got "
                f"seg_per_block={self.seg_per_block}"
            )
        got = self.chunk_freqs
        if got.shape != fine_freqs.shape:
            raise ValueError(
                f"route alpha's chunk grid has {got.size} bins, the production "
                f"fine grid has {fine_freqs.size}"
            )
        # BIT-identical, not close: a 1e-14 endpoint shift moves the spline knots.
        if not np.array_equal(got, np.asarray(fine_freqs, dtype=np.float64)):
            bad = int(np.argmax(np.abs(got - fine_freqs)))
            raise ValueError(
                "route alpha's chunk grid is not BIT-identical to the production "
                f"fine grid (worst bin {bad}: {got[bad]!r} vs {fine_freqs[bad]!r}). "
                "The band edges pin the spline knots (see module note item 1)."
            )
        bf = self.block_freqs
        if not np.array_equal(bf[::SEVEN], got):
            raise ValueError(
                "the block sub-grid does not contain the chunk grid exactly"
            )
        if self.f_nyquist <= fine_freqs[-1]:
            raise ValueError(
                f"Nyquist {self.f_nyquist:g} is inside the band (f_max="
                f"{fine_freqs[-1]:g}); plan A2 wants it above 1.1 f_max"
            )


def build_route_alpha_grid(
    metadata: Any, *, n_chunk: int = N_CHUNK_DEFAULT
) -> RouteAlphaGrid:
    """The grid for a segmented run, with `k_lo`/`k_hi` taken from the partition."""
    part = metadata.freq.hybrid_partition()
    fine = np.asarray(part.fine_freqs, dtype=np.float64)
    t_chunk = float(metadata.t_chunk_seconds)
    k_lo = int(round(fine[0] * t_chunk))
    k_hi = int(round(fine[-1] * t_chunk))
    grid = RouteAlphaGrid(
        t_chunk=t_chunk, n_chunk=int(n_chunk),
        n_seg=int(metadata.segments.n_seg),
        n_block_groups=int(metadata.segments.n_block),
        k_lo=k_lo, k_hi=k_hi,
    )
    grid.validate(fine)
    return grid


# ---------------------------------------------------------------------------
# the deterministic instrument: the leakage kernels
# ---------------------------------------------------------------------------

def dirichlet_power(delta: np.ndarray, n_chunk: int, n_block: int) -> np.ndarray:
    """`|D(delta)|^2 = |sum_{n<n_chunk} exp(2 pi i delta n / n_block)|^2`.

    Closed form `sin^2(pi d/7) / sin^2(pi d/N_B)`, equal to `n_chunk^2` at
    `d = 0` and exactly zero at every other multiple of 7 (a chunk-grid
    frequency is a Dirichlet null of every other chunk-grid frequency, which is
    why the kernel is not simply diagonal-dominant but exactly interpolating on
    the coarse lattice). Checked against the brute-force sum
    (`tests/test_route_alpha.py::TestDirichletKernel`).
    """
    d = np.mod(np.asarray(delta, dtype=np.int64), int(n_block))
    ratio = int(n_block) // int(n_chunk)
    num = np.sin(np.pi * d / ratio) ** 2
    den = np.sin(np.pi * d / int(n_block)) ** 2
    return np.where(d == 0, float(n_chunk) ** 2, num / np.where(den == 0.0, 1.0, den))


def leakage_kernels(
    grid: RouteAlphaGrid, *, full_band: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """`(K_plus, K_minus)`, each `(n_fine, n_columns)`.

    `E[P_k] = sum_m K+_km C_m + sum_m K-_km C_m^T`, the second term coming from
    the negative-frequency image of a REAL time series. Both are needed (item
    5): over the full circle `K+` alone has row sums below 1, so a
    single-kernel formula is a low-frequency error.

    Theta-independent by construction: the kernels depend only on the two grids
    and the rectangular window, and `C` carries every parameter.

    **`full_band` changes what the columns are, and the distinction is physical,
    not cosmetic.**

    * `full_band=False` (default, and what route alpha actually does): columns
      run over the IN-BAND block bins only, `7*k_lo .. 7*k_hi`. Route alpha
      synthesises no power outside the band because the noise model is not
      defined there, so this is the operator that maps the modelled spectrum to
      the measured periodogram. Its row sums are **less than 1**, and the
      deficit is a real BAND-EDGE TRUNCATION loss: power that a chunk bin would
      have received from outside the band, and does not.
    * `full_band=True`: columns run over every positive non-DC, non-Nyquist
      block bin. Row sums are then exactly 1 by Parseval, which is the algebraic
      self-check on the kernel construction, and the only setting in which the
      "a flat spectrum leaks to itself" identity holds.

    Asserting row sums of 1 on the in-band kernel would be asserting that the
    band edge does not exist.
    """
    n_c, n_b = grid.n_chunk, grid.n_block
    k = np.arange(grid.k_lo, grid.k_hi + 1, dtype=np.int64)
    if full_band:
        m = np.arange(1, n_b // 2, dtype=np.int64)
    else:
        m = np.arange(SEVEN * grid.k_lo, SEVEN * grid.k_hi + 1, dtype=np.int64)
    d_plus = m[None, :] - SEVEN * k[:, None]
    d_minus = m[None, :] + SEVEN * k[:, None]
    norm = float(n_b) * float(n_c)
    return (dirichlet_power(d_plus, n_c, n_b) / norm,
            dirichlet_power(d_minus, n_c, n_b) / norm)


def band_edge_truncation(grid: RouteAlphaGrid) -> dict:
    """How much weight the in-band kernel loses to outside the band.

    `1 - (K+ + K-).sum(1)` on the in-band kernel. This is a real term of the
    route-alpha comparison and it is largest at the two band edges, which is
    also where the leakage under test lives, so it must be reported separately
    rather than absorbed into "leakage".
    """
    kp, km = leakage_kernels(grid, full_band=False)
    lost = 1.0 - (kp.sum(1) + km.sum(1))
    f = grid.chunk_freqs
    return {
        "freqs": f,
        "weight_lost": lost,
        "max_lost": float(lost.max()),
        "max_lost_f": float(f[int(np.argmax(lost))]),
        "median_lost": float(np.median(lost)),
        "n_bins_over_1pct": int((lost > 0.01).sum()),
    }


def leaked_mean(
    k_plus: np.ndarray, k_minus: np.ndarray, C_block: np.ndarray
) -> np.ndarray:
    """`E[P]` on the fine chunk grid. `C_block` is `(n_block_bins, 3, 3)`."""
    C = np.asarray(C_block, dtype=np.complex128)
    return (np.einsum("km,mij->kij", k_plus, C)
            + np.einsum("km,mij->kij", k_minus, np.swapaxes(C, -1, -2)))


def leakage_bias(
    metadata: Any, ctx: Any, C_block: np.ndarray, grid: RouteAlphaGrid,
    *, prewhitener: np.ndarray | None = None,
) -> dict:
    """The G9(a) LEAKAGE term, exactly and with no Monte Carlo.

    Compares `E[S_bar_j]` under the rectangular-window chunk FFT against the
    exact bin mean `C_bar_j` the production simulator uses. Coarse-graining goes
    through `coarse_grain_C_jax` so `N_j` and the assignment are production's
    (items 6 and 7).
    """
    import jax.numpy as jnp

    from .simulate_segmented import coarse_grain_C_jax

    # PREWHITENING is mandatory below ~5 mHz, not an optimisation: on the RAW
    # spectrum the rectangular-window bias is huge in the bottom coarse bins,
    # because the TM 1/f^2 tail makes dlnC/dlnf steep. The un-prewhitened
    # comparison is therefore uninformative there: it measures the window, not
    # the model.
    # `H = L_ref^{-1}` from a FIXED reference C flattens the residual, and the
    # bias is then evaluated in the WHITENED basis, which is also the basis the
    # Wishart likelihood is sensitive to.
    C_block = np.asarray(C_block, dtype=np.complex128)
    if prewhitener is not None:
        H = np.asarray(prewhitener, dtype=np.complex128)
        C_block = np.einsum("mij,mjk,mlk->mil", H, C_block, np.conjugate(H))

    kp, km = leakage_kernels(grid)
    P_fine = leaked_mean(kp, km, C_block)
    S_leaked = np.asarray(coarse_grain_C_jax(jnp.asarray(P_fine), ctx))
    # the production target: the exact bin mean of C on the CHUNK grid, in the
    # SAME basis (the prewhitener is already folded into C_block above)
    C_chunk = C_block[::SEVEN]
    C_bar = np.asarray(coarse_grain_C_jax(jnp.asarray(C_chunk), ctx))
    part = ctx.partition
    diag_l = np.real(np.einsum("jii->ji", S_leaked))
    diag_c = np.real(np.einsum("jii->ji", C_bar))
    rel = diag_l / np.where(diag_c == 0.0, 1.0, diag_c) - 1.0
    tr_rel = diag_l.sum(-1) / np.where(diag_c.sum(-1) == 0.0, 1.0, diag_c.sum(-1)) - 1.0
    return {
        "f_rep": np.asarray(part.f_rep),
        "n_per_bin": np.asarray(part.n_per_bin),
        "bias_per_channel": rel,               # (n_cg, 3)
        "bias_trace": tr_rel,                  # (n_cg,)
        "max_abs_bias": float(np.abs(tr_rel).max()),
        "max_abs_bias_f": float(np.asarray(part.f_rep)[np.argmax(np.abs(tr_rel))]),
        "n_bins_over_1pct": int((np.abs(tr_rel) > 0.01).sum()),
        "prewhitened": prewhitener is not None,
        "S_leaked": S_leaked,
        "C_bar": C_bar,
    }


def dirichlet_complex(delta: np.ndarray, n_chunk: int, n_block: int) -> np.ndarray:
    """`D(d) = sum_{n<n_chunk} exp(2 pi i d n / n_block)`, with its PHASE kept.

    `dirichlet_power` returns `|D|^2`, which is all the ordinary covariance
    needs. The PSEUDO-covariance needs the complex value, because it pairs
    `D(m - 7k)` with `D(-m - 7k)` rather than a modulus with itself.

    Closed form `exp(i pi d (n_chunk-1)/n_block) sin(pi d n_chunk/n_block) /
    sin(pi d/n_block)`, verified against the brute-force sum in the tests.

    `d` is reduced modulo `n_block` FIRST: `D` is exactly periodic there, and
    the reduction is what keeps the removable singularity removable: at
    `d = n_block` the denominator evaluates to 1.2e-16 rather than to zero, so
    an unreduced closed form returns 156 where the true value is `n_chunk = 40`.
    The reduction also keeps the phase argument below `pi (n_chunk - 1)`.
    """
    n_c, n_b = float(n_chunk), float(n_block)
    d = np.mod(np.asarray(delta, dtype=np.float64), n_b)
    den = np.sin(np.pi * d / n_b)
    num = np.sin(np.pi * d * n_c / n_b)
    at_peak = d == 0.0
    ratio = np.where(at_peak, n_c, num / np.where(at_peak, 1.0, den))
    return ratio * np.exp(1j * np.pi * d * (n_c - 1.0) / n_b)


def pseudo_kernel(grid: RouteAlphaGrid, *, full_band: bool = False) -> np.ndarray:
    """`Kp[k, m] = D(m - 7k) D(-m - 7k) / (n_block n_chunk)`, `(n_fine, n_columns)`.

    The kernel of the PSEUDO-covariance `E[z_k z_k^T]` (no conjugate), which is
    nonzero for a real time series whenever the window's positive- and
    negative-frequency images overlap, i.e. at the bottom of the band, where
    `f_k` is only a few Dirichlet widths from DC.

    A proper (circularly symmetric) complex Gaussian has `P = 0`. Production
    draws exactly that, one proper `CN(0, C_k)` per fine bin, so `P = 0` holds
    there by construction; a windowed real time series does not, and the
    difference shows up in the VARIANCE of the Wishart statistic while leaving
    its MEAN untouched. See `dof_ratio`.

    `full_band` mirrors `leakage_kernels`: with it the ROW SUMS ARE ZERO to
    roundoff, which is the algebraic self-check and also the mechanism:
    **a flat spectrum has no pseudo-covariance at all**, so the whole term is
    driven by the spectral slope and a prewhitener removes it.
    """
    n_c, n_b = grid.n_chunk, grid.n_block
    k = np.arange(grid.k_lo, grid.k_hi + 1, dtype=np.int64)
    if full_band:
        m = np.arange(1, n_b // 2, dtype=np.int64)
    else:
        m = np.arange(SEVEN * grid.k_lo, SEVEN * grid.k_hi + 1, dtype=np.int64)
    d_plus = m[None, :] - SEVEN * k[:, None]
    d_minus = -m[None, :] - SEVEN * k[:, None]
    return (dirichlet_complex(d_plus, n_c, n_b)
            * dirichlet_complex(d_minus, n_c, n_b)) / (float(n_b) * float(n_c))


def leaked_pseudo(k_pseudo: np.ndarray, C_block: np.ndarray) -> np.ndarray:
    """`P_k = sum_m Kp[k,m] (C_m + C_m^T)` on the fine chunk grid, `(n_fine, 3, 3)`."""
    C = np.asarray(C_block, dtype=np.complex128)
    return np.einsum("km,mij->kij", k_pseudo, C + np.swapaxes(C, -1, -2))


def dof_ratio(
    grid: RouteAlphaGrid, ctx: Any, C_block: np.ndarray,
    *, prewhitener: np.ndarray | None = None,
) -> dict:
    """The G9 VARIANCE term: `Var[N_j tr(S_pred^-1 S_bar_j)] / (3 N_j)`, analytically.

    This is the companion of `leakage_bias`, which measures the MEAN. Both are
    computed, not sampled. Writing `t_j = sum_{k in j} z_k^H A z_k` with
    `A = S_pred_j^-1`, and using the improper-complex-Gaussian identity
    `Var(z^H A z) = tr(A Sigma A Sigma) + Re tr(A P conj(A) conj(P))`,

        Var(t_j) = sum_{k in j} [ tr((A Sigma_k)^2) + Re tr(A P_k A* P_k*) ]

    with `Sigma_k` the leaked per-fine-bin covariance and `P_k` its pseudo-
    covariance. The two terms are returned separately because they are different
    physics:

    * **spread**: `sum_k tr((A Sigma_k)^2) / (3 N_j) >= 1` by Jensen, the
      within-bin variation of the (leaked) model. This is the same quantity
      `simulate_segmented.effective_dof_ratio_jax` computes for the production
      draw, and production is subject to it too.
    * **improper**: the non-circularity, which production is NOT subject to,
      because it draws proper `CN` amplitudes directly on the chunk grid. It is
      therefore a pure route-alpha discrepancy: a real chunked time series
      carries it, the simulated one does not.

    Un-prewhitened, the improper term is large across the low `N_j = 1` bins;
    with the fixed prewhitener it nearly vanishes. So the prewhitener is
    load-bearing for the DOF exactly as for the bias (`leakage_bias`), and
    `nu == N_j` is a statement about PREWHITENED data.

    **What this omits, stated precisely.** The sum above treats the `N_j` fine
    bins of a coarse bin as INDEPENDENT, so it drops the within-bin cross terms
    `sum_{k != k'} [tr(A Sigma_kk' A Sigma_k'k) + Re tr(A P_kk' A* P*_k'k)]`.
    Consequences:

    * at `N_j = 1` there is no cross term and the result is EXACT (Monte Carlo
      agrees);
    * on a PREWHITENED spectrum the inter-bin correlation sits at the
      `1/N_chunk^2 = 3e-7` floor of `inter_bin_correlation_floor`, so the
      omitted term is ~1e-13 and the result is exact there too, which is the
      case the gate is written on;
    * on the RAW spectrum in the leak-dominated transition region the omitted
      term is NOT small, because neighbouring chunk bins share leaked power
      from the same block bins, and this function underestimates the ratio.
      **Do not quote the raw-basis number above `N_j = 1` as anything but a
      lower bound.**
    """
    import jax.numpy as jnp

    from .simulate_segmented import coarse_grain_C_jax

    C = np.asarray(C_block, dtype=np.complex128)
    if prewhitener is not None:
        H = np.asarray(prewhitener, dtype=np.complex128)
        C = np.einsum("mij,mjk,mlk->mil", H, C, np.conjugate(H))

    kp, km = leakage_kernels(grid)
    Sigma = leaked_mean(kp, km, C)                       # (n_fine, 3, 3)
    P = leaked_pseudo(pseudo_kernel(grid), C)            # (n_fine, 3, 3)
    S_pred = np.asarray(coarse_grain_C_jax(jnp.asarray(Sigma), ctx))
    A = np.linalg.inv(S_pred)                            # (n_cg, 3, 3)

    assign = np.asarray(ctx.cg_assignment_jax, dtype=np.int64)
    N_j = np.asarray(ctx.n_fine_per_cg, dtype=np.float64)
    n_cg = int(ctx.n_cg)
    A_k = A[assign]                                      # (n_fine, 3, 3)
    AS = np.einsum("kij,kjl->kil", A_k, Sigma)
    spread_k = np.real(np.einsum("kij,kji->k", AS, AS))
    AP = np.einsum("kij,kjl->kil", A_k, P)
    ApPp = np.einsum("kij,kjl->kil", np.conjugate(A_k), np.conjugate(P))
    improper_k = np.real(np.einsum("kij,kji->k", AP, ApPp))

    denom = 3.0 * N_j
    spread = np.bincount(assign, weights=spread_k, minlength=n_cg) / denom
    improper = np.bincount(assign, weights=improper_k, minlength=n_cg) / denom
    return {
        "f_rep": np.asarray(ctx.partition.f_rep),
        "n_per_bin": N_j,
        "dof_ratio": spread + improper,
        "spread_term": spread,
        "improper_term": improper,
        "max_dof_ratio": float((spread + improper).max()),
        "max_dof_ratio_f": float(np.asarray(ctx.partition.f_rep)[
            int(np.argmax(spread + improper))]),
        "median_dof_ratio": float(np.median(spread + improper)),
        "n_bins_over_10pct": int((spread + improper > 1.10).sum()),
        "prewhitened": prewhitener is not None,
    }


def inter_bin_correlation_floor(n_chunk: int) -> float:
    """`1/n_chunk^2`, the exact flat-residual inter-bin periodogram correlation.

    It comes from the `E[d_k d_k']` pseudo-covariance of a REAL time series and
    is `k`- and `dk`-independent. It is NOT a grid-truncation artefact and cannot
    be reduced by synthesising the DC or Nyquist bins.

    This is why G9's `|rho| <= 1e-5` gate must be ANALYTIC: resolving 1e-5 by
    Monte Carlo needs ~1e10 chunk draws (the error on `rho` falls like
    `1/sqrt(n)`), so any affordable Monte Carlo version would "pass" on pure
    noise.
    """
    return 1.0 / float(n_chunk) ** 2


def inter_chunk_leakage(grid: RouteAlphaGrid) -> dict:
    """The G9(a) INTER-CHUNK term, analytically.

    For non-overlapping rectangular windows the leading cross-chunk term
    `sum_n w_n w_{n+dt}` vanishes identically by disjoint support, so adjacent
    chunks correlate only through the spectral tails. Reported as the total
    off-lattice weight the kernel puts outside a chunk's own coarse bin.
    """
    kp, km = leakage_kernels(grid, full_band=False)
    kpf, kmf = leakage_kernels(grid, full_band=True)
    k = np.arange(grid.k_lo, grid.k_hi + 1)
    rows = np.arange(k.size)
    self_w = kp[rows, SEVEN * k - SEVEN * grid.k_lo]
    total = kp.sum(1) + km.sum(1)
    total_full = kpf.sum(1) + kmf.sum(1)
    return {
        "freqs": grid.chunk_freqs,
        "self_weight": self_w,               # 1/7 exactly
        "row_sum_in_band": total,            # < 1: band-edge truncation
        "row_sum_full": total_full,          # exactly 1 by Parseval
        "off_bin_weight": total - self_w,
        "max_full_row_sum_dev": float(np.abs(total_full - 1.0).max()),
        "inter_bin_floor": inter_bin_correlation_floor(grid.n_chunk),
    }


# ---------------------------------------------------------------------------
# the time-domain path
# ---------------------------------------------------------------------------

def _regularise(C: np.ndarray) -> np.ndarray:
    """Production's Cholesky regulariser, imported not re-typed (item 8)."""
    tr = np.real(np.einsum("...ii->...", C))
    eps = np.maximum(tr / 3.0 * SIM_CHOLESKY_REG_EPS, SIM_CHOLESKY_ABS_FLOOR)
    return C + eps[..., None, None] * np.eye(3)


def synthesise_block(
    rng: np.random.Generator, C_block: np.ndarray, grid: RouteAlphaGrid,
) -> np.ndarray:
    """One noise block's real time series `(3, n_block)` from `C_b` on the block grid.

    `C_block` is `(n_block_bins, 3, 3)` ONE-SIDED (item 3). Out-of-band bins are
    exactly zero, and DC and Nyquist are never populated, so they cannot enter
    the analysis band: every in-band chunk bin is at a Dirichlet null of both.
    """
    n_b = grid.n_block
    n_rf = n_b // 2 + 1
    X = np.zeros((3, n_rf), dtype=np.complex128)
    lo = SEVEN * grid.k_lo
    hi = SEVEN * grid.k_hi
    L = np.linalg.cholesky(_regularise(np.asarray(C_block, dtype=np.complex128)))
    w = (rng.normal(size=(hi - lo + 1, 3)) + 1j * rng.normal(size=(hi - lo + 1, 3)))
    w /= np.sqrt(2.0)
    z = np.einsum("mij,mj->mi", L, w)          # E[z z^H] = C_block
    # z = sqrt(2/T_block) * X  =>  X = sqrt(T_block/2) * z   (item 3)
    X[:, lo:hi + 1] = (np.sqrt(grid.t_block / 2.0) * z).T
    return np.fft.irfft(X / grid.dt, n=n_b, axis=-1)


def chunk_amplitudes(x: np.ndarray, grid: RouteAlphaGrid) -> np.ndarray:
    """`(n_chunks_in_x, 3, n_fine)` complex `z`, in production's convention.

    `z = sqrt(2 dt / n_chunk) FFT(x_chunk) = sqrt(2/T_chunk) X(f)`: backgrounds'
    own `psd.periodogram_matrix` normalisation with a rectangular window
    (item 3).
    """
    n_c = grid.n_chunk
    n_ch = x.shape[-1] // n_c
    seg = x[..., : n_ch * n_c].reshape(3, n_ch, n_c)
    Z = np.fft.rfft(seg, axis=-1) * np.sqrt(2.0 * grid.dt / n_c)
    return np.moveaxis(Z[:, :, grid.k_lo:grid.k_hi + 1], 0, 1)


def coarse_grain_amplitudes(z: np.ndarray, ctx: Any) -> np.ndarray:
    """`(..., 3, n_fine) -> (..., n_cg, 3, 3)` via PRODUCTION's coarse-grainer."""
    import jax.numpy as jnp

    from .simulate_segmented import coarse_grain_C_jax

    import jax

    S_fine = np.einsum("...if,...jf->...fij", z, np.conjugate(z))
    # `coarse_grain_C_jax` takes ONE (n_fine, 3, 3) block; it does not broadcast
    # over leading axes (it would silently try to segment_sum the wrong axis).
    flat = S_fine.reshape(-1, *S_fine.shape[-3:])
    out = jax.vmap(lambda C: coarse_grain_C_jax(C, ctx))(jnp.asarray(flat))
    return np.asarray(out).reshape(*S_fine.shape[:-3], *np.asarray(out).shape[-3:])


def build_prewhitener(C_ref_block: np.ndarray) -> np.ndarray:
    """`H = L_ref^{-1}` per block-grid bin, the 3x3 MATRIX whitener.

    A per-channel scalar prewhitener is not enough: `C` is nearly singular at
    the bottom of the band, so the leakage lands in the near-null direction. A
    scalar version makes every DIAGONAL comparison look excellent while the
    whitened trace the Wishart likelihood actually evaluates is badly wrong.
    Gate on `tr(C^-1 P)/3`, never on the diagonals.
    """
    L = np.linalg.cholesky(_regularise(np.asarray(C_ref_block, dtype=np.complex128)))
    return np.linalg.inv(L)


def block_grid_total_covariance(
    metadata: Any, ctx: Any, block_models: Any, theta: np.ndarray, *, block: int = 0
) -> np.ndarray:
    """`(n_block_bins, 3, 3)` TOTAL `C_b` on the block grid: noise + galaxy + signal.

    **Use this, never `noise_oms + noise_tm`.** Computing the leakage on the
    instrument-noise-only covariance is the single easiest way to get this study
    wrong: the galactic foreground and the cosmological signal add power in
    exactly the mHz decade where the leakage is assessed, so omitting them
    steepens the spectrum and inflates the leakage by orders of magnitude at the
    bottom of the band.

    `ctx` is the PRODUCTION segmented context: `block_thetas_jax` is a pure
    theta -> per-block-theta map and never touches the frequency grid, so
    sharing it is both correct and the thing that guarantees route alpha applies
    the same per-block level deviations `d_b` the simulator does. Only the
    MODELS and the signal response are on the block grid.
    """
    import jax.numpy as jnp

    from .noise import compute_total_covariance, precompute_signal_response
    from .simulate_segmented import block_thetas_jax

    th_b = block_thetas_jax(jnp.asarray(theta, dtype=jnp.float64), ctx)[int(block)]
    sig_ref, _ = precompute_signal_response(block_models)
    return np.asarray(compute_total_covariance(
        block_models, th_b, jnp.asarray(sig_ref), None, metadata.schema,
        alpha=float(metadata.galaxy.alpha), fr2=float(metadata.galaxy.fr2),
        cosmo_f_ref=float(metadata.cosmo.f_ref), jax_mode=True,
    ))

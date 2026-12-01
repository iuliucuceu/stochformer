"""Posterior diagnostics that the block structure makes possible.

Three panels that only a block-structured (segmented) schema has, plus the
corner-plot policy that theta = 27 forces. Every statistic is computed by a pure
function returning numbers, with the plotting layered on top, so the claims are
testable without rendering anything.

**Why a corner-plot policy at all.** One 27x27 corner is 729 panels and is
unreadable, and more importantly it would ASSERT structure that is not there:
the 10 block deviations are a priori independent, so a corner of them is 45
scatter panels of noise. The display splits into four panels, each answering a
stated question:

1. science-5 corner, network against the blocked-eryn reference;
2. global-knots-12 corner;
3. the 10 block deviations as a 5x2 LEVEL LADDER with error bars;
4. the ridge panel and the `c_k + d_b` recovery panel.

The test for whether a panel belongs is whether it answers a question someone
asked.

Figure text avoids em dashes throughout (standing convention for user-facing
output): colons, middots and parentheses instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# parameter-group bookkeeping
# ---------------------------------------------------------------------------

SCIENCE_PARAMS: tuple[str, ...] = (
    "log_Agal", "log_fr1", "log_frk", "log10_omega_cosmo", "n_t_cosmo",
)


@dataclass(frozen=True)
class ThetaGroups:
    """Index groups of a theta = 27 schema. Empty tuples when a group is absent."""

    names: tuple[str, ...]
    science: tuple[int, ...]
    knots_oms: tuple[int, ...]
    knots_tm: tuple[int, ...]
    d_oms: tuple[int, ...]
    d_tm: tuple[int, ...]
    #### PER-LINK NOISE: 6 per link and component, Model A or B ####
    perlink_oms: tuple[int, ...] = ()
    perlink_tm: tuple[int, ...] = ()

    @property
    def knots(self) -> tuple[int, ...]:
        return self.knots_oms + self.knots_tm

    @property
    def blocks(self) -> tuple[int, ...]:
        return self.d_oms + self.d_tm

    @property
    def n_block(self) -> int:
        return len(self.d_oms) or len(self.d_tm)

    @property
    def is_segmented(self) -> bool:
        return bool(self.blocks)

    #### PER-LINK NOISE ####
    @property
    def perlink(self) -> tuple[int, ...]:
        """All per-link slots. 12 dimensions, so corner panels must chunk on
        this group rather than draw one full corner (theta = 39 would be 1521
        panels)."""
        return self.perlink_oms + self.perlink_tm

    @property
    def is_per_link(self) -> bool:
        return bool(self.perlink)


def theta_groups(schema: Any) -> ThetaGroups:
    """Split a schema's parameter names into the display groups.

    Keyed on the name prefixes the schema builder uses (`c_oms_`, `d_tm_blk`,
    ...) rather than on positions, so a schema that gains a parameter does not
    silently shift a group.
    """
    names = tuple(schema.names)

    def pick(pred) -> tuple[int, ...]:
        return tuple(i for i, n in enumerate(names) if pred(n))

    return ThetaGroups(
        names=names,
        science=pick(lambda n: n in SCIENCE_PARAMS),
        knots_oms=pick(lambda n: n.startswith("c_oms_")),
        knots_tm=pick(lambda n: n.startswith("c_tm_")),
        d_oms=pick(lambda n: n.startswith("d_oms_blk")),
        d_tm=pick(lambda n: n.startswith("d_tm_blk")),
        ################################################################
        ###  PER-LINK NOISE                                          ###
        ###  Model A names them `a_<comp>_<mosa>` (linear amplitudes) ###
        ###  and Model B `e_<comp>_<mosa>` (log-level offsets). Both  ###
        ###  end in a two-digit MOSA label, which is what separates   ###
        ###  `a_oms_12` from the single-amplitude `a_oms` of the      ###
        ###  equal-link analytic schema.                              ###
        ################################################################
        perlink_oms=pick(
            lambda n: (n.startswith("a_oms_") or n.startswith("e_oms_"))
            and n.rsplit("_", 1)[-1].isdigit()
        ),
        perlink_tm=pick(
            lambda n: (n.startswith("a_tm_") or n.startswith("e_tm_"))
            and n.rsplit("_", 1)[-1].isdigit()
        ),
    )


def ridge_direction(groups: ThetaGroups) -> np.ndarray:
    """Unit vector along the knot / block-level degeneracy: `+1` on knots, `-1`
    on block levels.

    Raising the whole spline by `eps` while lowering every block level by `eps`
    leaves the model prediction unchanged, so this is the flat direction the
    block parametrisation introduces.
    """
    u = np.zeros(len(groups.names))
    if not groups.knots or not groups.blocks:
        raise ValueError("ridge_direction needs both knot and block-level groups")
    u[list(groups.knots)] = 1.0
    u[list(groups.blocks)] = -1.0
    return u / np.linalg.norm(u)


# ---------------------------------------------------------------------------
# 1. per-block SBC
# ---------------------------------------------------------------------------

def per_block_sbc_statistics(
    ranks: np.ndarray, param_names: Sequence[str], n_post: int
) -> dict:
    """Per-block-level SBC uniformity, and the ends-versus-middle comparison.

    The question: *are the end blocks (0 and `n_blk - 1`, at the ends of the
    record) as calibrated as the middle ones?* That is a genuinely new failure
    mode (the end blocks have a one-sided neighbourhood, so a model that leans
    on neighbouring chunks to pin a block level has less to lean on there) and
    it has a natural null, which is what makes it worth plotting.

    Returns per-parameter KS p-values (rank midpoints `(r + 0.5)/(n_post + 1)`
    against the continuous uniform), plus an
    `ends_vs_middle` block holding a two-sample KS test of the pooled end-block
    ranks against the pooled middle-block ranks. That comparison is the one that
    matters: both groups can be individually non-uniform for a shared reason
    (a global miscalibration) without the ENDS being special, and only the
    two-sample test separates those.
    """
    from scipy import stats

    names = list(param_names)
    ranks = np.asarray(ranks)
    idx = {n: i for i, n in enumerate(names)}
    out: dict = {"per_param": {}, "n_post": int(n_post)}

    blocks = [n for n in names if n.startswith(("d_oms_blk", "d_tm_blk"))]
    if not blocks:
        return out

    # Rank -> u in [0, 1]. There are n_post + 1 attainable ranks (0..n_post).
    def to_u(r):
        return (np.asarray(r, dtype=np.float64) + 0.5) / (float(n_post) + 1.0)

    for n in blocks:
        u = to_u(ranks[:, idx[n]])
        ks = stats.kstest(u, "uniform")
        out["per_param"][n] = {
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "mean_rank_u": float(u.mean()),
            "n_trials": int(u.size),
        }

    n_blk = len([n for n in blocks if n.startswith("d_oms_blk")]) or len(blocks)
    end_ids, mid_ids = (0, n_blk - 1), tuple(range(1, max(1, n_blk - 1)))
    for fam in ("d_oms", "d_tm"):
        fam_names = [n for n in blocks if n.startswith(f"{fam}_blk")]
        if len(fam_names) < 3:
            continue
        ends = np.concatenate([
            to_u(ranks[:, idx[f"{fam}_blk{b}"]]) for b in end_ids
        ])
        mids = np.concatenate([
            to_u(ranks[:, idx[f"{fam}_blk{b}"]]) for b in mid_ids
        ])
        ks2 = stats.ks_2samp(ends, mids)
        out.setdefault("ends_vs_middle", {})[fam] = {
            "ks_stat": float(ks2.statistic),
            "ks_pvalue": float(ks2.pvalue),
            "end_blocks": list(end_ids),
            "middle_blocks": list(mid_ids),
            # Reported alongside the test because a significant p on a large
            # n_trials can accompany a difference too small to matter.
            "ends_mean_u": float(ends.mean()),
            "middle_mean_u": float(mids.mean()),
        }
    return out


def plot_per_block_sbc(
    ranks: np.ndarray, param_names: Sequence[str], n_post: int, stats_dict: dict | None = None
):
    """Block-level rank histograms, one row per family and one column per
    block, ends highlighted."""
    import matplotlib.pyplot as plt

    names = list(param_names)
    stats_dict = stats_dict or per_block_sbc_statistics(ranks, names, n_post)
    idx = {n: i for i, n in enumerate(names)}
    fams = [f for f in ("d_oms", "d_tm")
            if any(n.startswith(f"{f}_blk") for n in names)]
    n_blk = len([n for n in names if n.startswith(f"{fams[0]}_blk")])

    fig, axes = plt.subplots(
        len(fams), n_blk, figsize=(2.3 * n_blk, 2.4 * len(fams)),
        sharex=True, sharey=True, squeeze=False,
    )
    for r, fam in enumerate(fams):
        for b in range(n_blk):
            ax = axes[r][b]
            name = f"{fam}_blk{b}"
            u = (ranks[:, idx[name]] + 0.5) / (n_post + 1.0)
            is_end = b in (0, n_blk - 1)
            ax.hist(u, bins=20, range=(0, 1), histtype="stepfilled",
                    color="#c44e52" if is_end else "#4c72b0", alpha=0.75)
            ax.axhline(len(u) / 20.0, color="k", lw=0.8, ls="--")
            p = stats_dict["per_param"][name]["ks_pvalue"]
            ax.set_title(f"{name}\nKS p = {p:.3f}", fontsize=8)
            ax.set_xlim(0, 1)
            if r == len(fams) - 1:
                ax.set_xlabel("rank / n_post", fontsize=8)
    axes[0][0].set_ylabel("count", fontsize=8)
    sub = []
    for fam, d in (stats_dict.get("ends_vs_middle") or {}).items():
        sub.append(f"{fam}: ends vs middle KS p = {d['ks_pvalue']:.3f}")
    fig.suptitle(
        "Per-block SBC (red: end blocks 0 and "
        f"{n_blk - 1})" + ("   ·   " + "   ·   ".join(sub) if sub else ""),
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# ---------------------------------------------------------------------------
# 2. the ridge panel
# ---------------------------------------------------------------------------

def ridge_statistics(
    theta_post: np.ndarray,
    schema: Any,
    *,
    theta_prior: np.ndarray | None = None,
    predicted_sd: float = 0.088,
    reference_sd_over_prior: float | None = 0.57,
) -> dict:
    """Measured posterior sd along the ridge, against the reference.

    `theta_prior` (prior draws) is what makes the number convention-free: the
    default `predicted_sd = 0.088` is quoted against "a prior sd of 1.33",
    which is a DIFFERENT normalisation of the same direction, so the
    dimensionless `sd_over_prior_sd` is what compares safely.

    **Do not read `sd_over_prior_sd` against `predicted_over_prior_sd`.** The
    0.088 is a per-`eps` CONDITIONAL Fisher width for one noise component
    (`1/sqrt(6/1.33^2 + 5/0.2^2)`), whereas this function reports the MARGINAL
    sd along a unit vector spanning both components: two different
    normalisations AND conditional-vs-marginal, together a factor ~6. The eryn
    reference likelihood itself sits about that far above it, so reading the
    panel against 0.088 makes a network that matches the reference look 6x
    broken. `reference_sd_over_prior` carries the reference value (default
    0.57, the eryn reference on the segmented design's first observation) so
    the panel can plot the right line; `None` omits it.
    """
    g = theta_groups(schema)
    u = ridge_direction(g)
    post = np.asarray(theta_post, dtype=np.float64)
    sd = float((post @ u).std())
    out = {
        "sd_along_ridge": sd,
        "predicted_sd": float(predicted_sd),
        "n_samples": int(post.shape[0]),
    }
    if theta_prior is not None:
        prior_sd = float((np.asarray(theta_prior, dtype=np.float64) @ u).std())
        out["prior_sd_along_ridge"] = prior_sd
        if prior_sd > 0:
            out["sd_over_prior_sd"] = sd / prior_sd
            out["predicted_over_prior_sd"] = float(predicted_sd) / prior_sd
            if reference_sd_over_prior is not None:
                out["reference_sd_over_prior"] = float(reference_sd_over_prior)
                out["over_reference"] = (sd / prior_sd) / float(reference_sd_over_prior)
    # The ridge anisotropy: the ratio of the ridge sd to the sd along the
    # ORTHOGONAL-to-ridge part of the same subspace. Reported because it is the
    # quantity the design predicts (about 15:1), and it needs no normalisation.
    sub = list(g.knots) + list(g.blocks)
    resid = post[:, sub] - np.outer(post @ u, u[sub])
    perp_sd = float(np.sqrt(np.mean(np.var(resid, axis=0))))
    out["perp_sd"] = perp_sd
    if perp_sd > 0:
        out["ridge_anisotropy"] = sd / perp_sd
    return out


def plot_ridge_panel(
    theta_post: np.ndarray,
    schema: Any,
    *,
    theta_prior: np.ndarray | None = None,
    theta_true: np.ndarray | None = None,
    predicted_sd: float = 0.088,
):
    """Posterior projected onto the ridge direction and its orthogonal complement."""
    import matplotlib.pyplot as plt

    g = theta_groups(schema)
    u = ridge_direction(g)
    post = np.asarray(theta_post, dtype=np.float64)
    st = ridge_statistics(post, schema, theta_prior=theta_prior,
                          predicted_sd=predicted_sd)
    proj = post @ u
    # A concrete orthogonal companion: the mean block level, which is the
    # direction the ridge trades AGAINST.
    v = np.zeros(len(g.names))
    v[list(g.blocks)] = 1.0 / len(g.blocks)
    perp = post @ v

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ax = axes[0]
    ax.hist(proj, bins=50, histtype="stepfilled", color="#4c72b0", alpha=0.8,
            density=True, label="posterior")
    if theta_prior is not None:
        ax.hist(np.asarray(theta_prior, dtype=np.float64) @ u, bins=50,
                histtype="step", color="k", lw=1.0, density=True, label="prior")
    if theta_true is not None:
        ax.axvline(float(np.asarray(theta_true).reshape(-1) @ u), color="#c44e52",
                   lw=1.4, label="truth")
    lbl = f"sd = {st['sd_along_ridge']:.4f}"
    if "sd_over_prior_sd" in st:
        lbl += f"    sd / prior sd = {st['sd_over_prior_sd']:.3f}"
    # Against the eryn reference value, not the predicted 0.088: see
    # `ridge_statistics` for why that number is not comparable to this one.
    if "over_reference" in st:
        lbl += (f"\nvs eryn reference {st['reference_sd_over_prior']:.2f}: "
                f"{st['over_reference']:.2f}x")
    ax.set_xlabel("projection onto ridge: (+1 knots, -1 block levels), unit norm")
    ax.set_ylabel("density")
    ax.set_title(lbl, fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(proj, perp, ".", ms=1.5, alpha=0.3, color="#4c72b0")
    ax.set_xlabel("ridge projection")
    ax.set_ylabel("mean block level")
    ax.set_title(
        f"anisotropy sd_ridge / sd_perp = {st.get('ridge_anisotropy', float('nan')):.2f}"
        "   (§3.3 predicts ~15)", fontsize=9,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. the level ladder, and c_k + d_b recovery
# ---------------------------------------------------------------------------

def plot_block_level_ladder(
    theta_post: np.ndarray,
    schema: Any,
    *,
    theta_true: np.ndarray | None = None,
    prior_sd: float = 0.2,
):
    """The block deviations as a level ladder with error bars, NOT a corner.

    One panel per family (OMS, TM), one point per block. The deviations are a
    priori INDEPENDENT, so a corner would be scatter panels asserting structure
    that is not there (45 of them for 10 deviations). The ladder shows what is
    actually being asked: is each block's level recovered, and is any block's
    posterior still sitting at the prior?
    """
    import matplotlib.pyplot as plt

    g = theta_groups(schema)
    post = np.asarray(theta_post, dtype=np.float64)
    fams = [("d_oms", g.d_oms), ("d_tm", g.d_tm)]
    truth = None if theta_true is None else np.asarray(theta_true).reshape(-1)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, (fam, ids) in zip(axes, fams):
        if not ids:
            ax.set_visible(False)
            continue
        b = np.arange(len(ids))
        mu = post[:, list(ids)].mean(axis=0)
        sd = post[:, list(ids)].std(axis=0)
        ax.axhspan(-prior_sd, prior_sd, color="0.88",
                   label=f"prior ±1σ ({prior_sd:g})")
        ax.axhline(0.0, color="k", lw=0.7)
        ax.errorbar(b, mu, yerr=sd, fmt="o", color="#4c72b0", capsize=3,
                    label="posterior mean ±1σ")
        if truth is not None:
            ax.plot(b, truth[list(ids)], "x", color="#c44e52", ms=9, mew=2,
                    label="truth")
        ax.set_xticks(b)
        ax.set_xticklabels([f"blk{i}" for i in b])
        ax.set_title(f"{fam}: per-block log-level deviation", fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("deviation (ln amplitude)")
    fig.tight_layout()
    return fig


def ck_plus_db_statistics(
    theta_post: np.ndarray, schema: Any, theta_true: np.ndarray
) -> dict:
    """Recovery of `c_k + d_b`, the physically meaningful combination.

    The ridge inflates the reported GLOBAL-knot marginals while leaving
    `c_k + d_b` unaffected, because that sum is what the data actually
    constrains. So a run where the knot marginals look disappointing and this
    combination is tight is behaving exactly as designed, and the two numbers
    have to be shown together or the knot panel will be misread.

    Returns, per (family, block), the posterior sd of the mean over knots of
    `c_k + d_b` and the standardised residual against truth.
    """
    g = theta_groups(schema)
    post = np.asarray(theta_post, dtype=np.float64)
    truth = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    out: dict = {}
    for fam, knots, ds in (("oms", g.knots_oms, g.d_oms), ("tm", g.knots_tm, g.d_tm)):
        if not knots or not ds:
            continue
        # mean over knots: the LEVEL of the spline, which is what d_b shifts
        c_bar = post[:, list(knots)].mean(axis=1)
        c_bar_true = truth[list(knots)].mean()
        fam_out = {
            "knot_level_sd": float(c_bar.std()),
            "per_block": {},
        }
        for b, i_d in enumerate(ds):
            comb = c_bar + post[:, i_d]
            comb_true = c_bar_true + truth[i_d]
            sd = float(comb.std())
            fam_out["per_block"][f"blk{b}"] = {
                "sd": sd,
                "mean": float(comb.mean()),
                "truth": float(comb_true),
                "z": float((comb.mean() - comb_true) / sd) if sd > 0 else float("nan"),
            }
        # The headline: the combination should be TIGHTER than the global level.
        sds = [v["sd"] for v in fam_out["per_block"].values()]
        fam_out["tightening_vs_knot_level"] = (
            float(fam_out["knot_level_sd"] / np.mean(sds)) if np.mean(sds) > 0
            else float("nan")
        )
        out[fam] = fam_out
    return out


def plot_ck_plus_db_recovery(
    theta_post: np.ndarray, schema: Any, theta_true: np.ndarray
):
    """`c_k + d_b` against truth, beside the inflated global-knot marginal."""
    import matplotlib.pyplot as plt

    g = theta_groups(schema)
    post = np.asarray(theta_post, dtype=np.float64)
    truth = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    st = ck_plus_db_statistics(post, schema, truth)
    fams = [f for f in ("oms", "tm") if f in st]

    fig, axes = plt.subplots(1, len(fams) or 1, figsize=(4.6 * max(1, len(fams)), 3.6),
                             squeeze=False)
    for ax, fam in zip(axes[0], fams):
        knots = g.knots_oms if fam == "oms" else g.knots_tm
        ds = g.d_oms if fam == "oms" else g.d_tm
        c_bar = post[:, list(knots)].mean(axis=1)
        c_bar_true = truth[list(knots)].mean()
        b = np.arange(len(ds))
        mu = np.array([c_bar.mean() + post[:, i].mean() for i in ds])
        sd = np.array([(c_bar + post[:, i]).std() for i in ds])
        tru = np.array([c_bar_true + truth[i] for i in ds])
        ax.axhspan(c_bar.mean() - c_bar.std(), c_bar.mean() + c_bar.std(),
                   color="0.88", label=f"global knot level ±1σ ({c_bar.std():.3f})")
        ax.errorbar(b, mu, yerr=sd, fmt="o", color="#4c72b0", capsize=3,
                    label="c_k + d_b, ±1σ")
        ax.plot(b, tru, "x", color="#c44e52", ms=9, mew=2, label="truth")
        ax.set_xticks(b)
        ax.set_xticklabels([f"blk{i}" for i in b])
        ax.set_title(
            f"{fam}: c_k + d_b is {st[fam]['tightening_vs_knot_level']:.1f}x tighter "
            "than the global level", fontsize=9,
        )
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("ln amplitude")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. the corner policy
# ---------------------------------------------------------------------------

def segment_corner_groups(schema: Any) -> dict[str, list[int]]:
    """The two corners the display policy allows, as name -> parameter indices.

    Deliberately does NOT include the block deviations: they get the ladder.
    """
    g = theta_groups(schema)
    out: dict[str, list[int]] = {}
    if g.science:
        out["science5"] = list(g.science)
    if g.knots:
        out["knots12"] = list(g.knots)
    return out

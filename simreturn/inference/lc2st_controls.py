"""PAUSED (2026-11-06): L-C2ST v2, out of the paper since 2026-10-09 (localised SBC
replaced it); last used by pass 1 on runs 55-62 and 68-75 (2026-09-23); known issues:
design A reuses design B's whitened class-Q draws, so only its null is analytic (it
is not L-C2ST-NF); the `corr` control rung is a no-op in whitened base space; resume:
pass 2 is built and was never submitted (cluster/submit_lc2st2_test.sh). See
DEPRECATED.md.

Positive and negative controls for L-C2ST v2, with an exactly known effect size.

Why this module is the point of v2, not an extra. `sample_compare`'s v1 docstring
already says it: the `saturated` guard catches an OVER-fitting classifier and is
blind to an UNDER-fitting one, because "no signal" and "no classifier" look
identical from the statistic alone. Separating them needs a POSITIVE CONTROL:
corrupt q by a known amount and check that the test rejects. Without one, a
non-rejection is uninterpretable, which is v1's situation.

Assert a rejection RATE over seeds (12 by default), never a single p-value, and
never quote an effect size without its null.

CORRUPT IN BASE SPACE, NOT THETA SPACE
--------------------------------------
`q_c = T_x #( N(b, c^2 I) )` is a genuine, self-consistent alternative posterior:
push a perturbed base Gaussian through the same map and you get a valid
distribution over theta. Three consequences, all of them good:

1. ZERO extra ODE solves. A theta-space ladder would have to re-invert every
   corrupted draw, 2 x n_cal solves per rung and per (run, route) pair, against
   nothing here.
2. THE EFFECT SIZE IS EXACT, in nats, with no estimation step:

       isotropic width   KL( N(0, c^2 I_m) || N(0, I_m) ) = (m/2)(c^2 - 1 - 2 ln c)
       one-axis width    the same with m = 1
       location shift    KL( N(b, I_m)     || N(0, I_m) ) = m b^2 / 2

   so the power curve is power-against-nats rather than power-against-a-knob.
3. The same corruption applies to the evaluation draws at `x_o` for free, which
   matters because q is ONE OBJECT: a corruption applied at the calibration
   points but not at the observation is not a posterior at all.

The one thing base-space corruption cannot do is emulate a defect that is
x-dependent in theta space; this ladder has no theta-space rung to cross-check
it.

READING THE ARMS
----------------
* `H0` replaces the true theta by another held-out q-draw, so `q == p` by
  construction. **That column IS the type I error and must be ~0.05.**
* `real` is the network's actual posterior. It is NOT a null: any excess over H0
  is real miscalibration.
* every other arm is `H0` plus a known corruption, so its column is power at a
  known number of nats.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from .lc2st_clf import ClfConfig, binary_test


# ---------------------------------------------------------------------------
# the corruptions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Corruption:
    """A named perturbation of q, with its exact KL where one exists."""

    name: str
    kind: str                      # width | width1 | shift | corr | tails | none
    value: float = 1.0
    axis: int = 0

    def kl_nats(self, m: int) -> float | None:
        """KL(q_c || q) in the base space, exactly, or None when not closed-form."""
        c, b = float(self.value), float(self.value)
        if self.kind == "none":
            return 0.0
        if self.kind == "width":
            return 0.5 * m * (c ** 2 - 1.0 - 2.0 * np.log(c))
        if self.kind == "width1":
            return 0.5 * (c ** 2 - 1.0 - 2.0 * np.log(c))
        if self.kind == "shift":
            return 0.5 * m * b ** 2
        return None                # tails: no closed form; corr: see `apply`

    def apply(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Corrupt whitened draws. `z` is (..., d); the last axis is theta."""
        z = np.asarray(z, dtype=np.float32)
        if self.kind == "none":
            return z
        if self.kind == "width":
            return (z * float(self.value)).astype(np.float32)
        if self.kind == "width1":
            out = z.copy()
            out[..., int(self.axis)] *= float(self.value)
            return out
        if self.kind == "shift":
            return (z + float(self.value)).astype(np.float32)
        if self.kind == "corr":
            # Permute each coordinate independently across the sample, which in
            # theta space destroys the dependence structure while keeping every
            # marginal EXACTLY (the failure marginal diagnostics are blind to).
            # In whitened base space it is a no-op under H0: q's images are
            # already independent N(0, 1) coordinates, independent of x, so the
            # permuted draws have the same law and this rung measures type I,
            # not power.
            flat = z.reshape(-1, z.shape[-1]).copy()
            for j in range(flat.shape[1]):
                flat[:, j] = flat[rng.permutation(flat.shape[0]), j]
            return flat.reshape(z.shape)
        if self.kind == "tails":
            # Heavy tails at fixed variance: a multivariate t with nu degrees of
            # freedom rescaled to unit variance. Symmetric, so it adds no skew.
            nu = max(2.5, float(self.value))
            g = rng.standard_gamma(nu / 2.0, size=z.shape[:-1] + (1,))
            scale = np.sqrt((nu / 2.0) / np.maximum(g, 1e-12))
            scale = scale / np.sqrt(nu / (nu - 2.0))     # keep unit variance
            return (z * scale).astype(np.float32)
        raise ValueError(f"unknown corruption kind {self.kind!r}")


def reduced_ladder(theta_dim: int) -> list[Corruption]:  # noqa: ARG001
    """H0 plus three width rungs: the cheap ladder for pairs that do not need the
    full curve.

    H0 is never optional (it IS the type I error) and the three rungs straddling
    1 are enough to say whether the test has power at all on that pair, at 4 of
    `default_ladder`'s 25 rungs. The full power-vs-nats curve and the detection
    floor come from `default_ladder`.
    """
    return [Corruption("H0", "none"),
            Corruption("width_0.9", "width", 0.9),
            Corruption("width_0.95", "width", 0.95),
            Corruption("width_1.05", "width", 1.05)]


def default_ladder(theta_dim: int) -> list[Corruption]:
    """The full ladder. Widths straddle 1 so both over- and under-confidence
    are measured."""
    out = [Corruption("H0", "none")]
    # The FINE rungs are not decoration. At a large n_cal, c = 0.95 (0.043 nats
    # at theta_dim 17) is already detected at near-full power, so a ladder whose
    # smallest rung is 0.95 cannot resolve the detection floor at all: it only
    # shows that the floor is somewhere below 0.043 nats. 0.99 / 0.98 / 0.97
    # fill the range below it (0.0017 / 0.0068 / 0.0155 nats at theta_dim 17),
    # which is where the 80%-power crossing lives.
    # The LARGE rungs (0.6, 1.5) are what let a badly broken network be PLACED
    # on its own calibration curve rather than only lower-bounded: a statistic
    # near the 0.25 ceiling sits far above the 0.8 rung, and without them the
    # effect size of exactly the arms that matter most is only "more than 0.7
    # nats" (the 0.8 rung's KL at theta_dim 17).
    out += [Corruption(f"width_{c}", "width", c)
            for c in (0.6, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99,
                      1.01, 1.02, 1.05, 1.1, 1.25, 1.5)]
    out += [Corruption(f"width1_{c}", "width1", c, axis=0) for c in (0.7, 1.3)]
    out += [Corruption(f"shift_{b}", "shift", b)
            for b in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)]
    out += [Corruption("corr", "corr"), Corruption("tails", "tails", 4.0)]
    return out


# ---------------------------------------------------------------------------
# the harness
# ---------------------------------------------------------------------------

def run_controls(
    feat,
    *,
    clf: ClfConfig | None = None,
    ladder: list[Corruption] | None = None,
    seeds: int = 12,
    alpha: float = 0.05,
    include_real: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Rejection rate per ladder rung over `seeds` seeds, plus the real posterior.

    `feat` is an `lc2st2.Lc2st2Features` carrying `z_h0` (the H0 arm's second
    q-draw). Every arm reuses the SAME whitened arrays, so the whole ladder costs
    classifier time only: no sampling, no ODE solves.

    Blinding rule: classifier hyperparameters are chosen on the H0 arm and the
    synthetic rungs, never on the `real` column.
    """
    clf = clf or ClfConfig()
    m = int(feat.theta_dim)
    ladder = ladder or default_ladder(m)
    if feat.z_h0 is None:
        raise ValueError(
            "the controls need `z_h0`, the H0 arm's second whitened q-draw. "
            "Rebuild with build_features(..., with_h0=True)."
        )

    rows: dict[str, dict[str, Any]] = {}
    for corr in ladder:
        rej, med, stat, per_obs = [], [], [], []
        for s in range(int(seeds)):
            rng = np.random.default_rng(9000 + s)
            # class JOINT is an UNCORRUPTED q-draw, so p == q by construction and
            # the only difference between the classes is the corruption itself.
            zj = feat.z_h0
            zq = corr.apply(feat.z_q, rng)
            zo = corr.apply(feat.z_obs, rng)
            out = binary_test(zj, zq, feat.s_cal, zo, feat.s_obs,
                              cfg=replace(clf, seed=int(clf.seed) + 100 * s),
                              null="paired")
            rej.append(float(np.mean(out["p_value"] < alpha)))
            med.append(float(np.median(out["null_median"])))
            stat.append(float(np.median(out["stat"])))
            per_obs.append(np.asarray(out["stat"], dtype=float))
        kl = corr.kl_nats(m)
        rows[corr.name] = {
            "kind": corr.kind, "value": float(corr.value),
            "kl_nats": kl, "rejection_rate": float(np.mean(rej)),
            "rejection_sd": float(np.std(rej)), "per_seed": rej,
            "null_median": float(np.mean(med)), "stat_median": float(np.mean(stat)),
            # EFFECT-SIZE PLUMBING. The per-seed statistic is what gives an
            # effect size its null band (the H0 row's spread across seeds), and
            # the per-observation statistic is what separates a GLOBAL defect
            # (every observation shifted) from a LOCALISED one (a few observations
            # far out, the rest calibrated).
            "stat_per_seed": stat,
            "stat_per_obs": np.mean(np.stack(per_obs), axis=0).tolist(),
            "seeds": int(seeds),
        }
        log(f"[controls] {corr.name:<12} "
            f"KL={'   n/a' if kl is None else f'{kl:6.3f}'} nats  "
            f"reject={np.mean(rej):.3f} +- {np.std(rej):.3f}  "
            f"null_med={np.mean(med):.5f}")

    if include_real:
        rej, med, stat, per_obs = [], [], [], []
        for s in range(int(seeds)):
            out = binary_test(feat.z_joint, feat.z_q, feat.s_cal,
                              feat.z_obs, feat.s_obs,
                              cfg=replace(clf, seed=int(clf.seed) + 100 * s),
                              null="paired")
            rej.append(float(np.mean(out["p_value"] < alpha)))
            med.append(float(np.median(out["null_median"])))
            stat.append(float(np.median(out["stat"])))
            per_obs.append(np.asarray(out["stat"], dtype=float))
        rows["real"] = {
            "kind": "real", "value": 1.0, "kl_nats": None,
            "rejection_rate": float(np.mean(rej)), "rejection_sd": float(np.std(rej)),
            "per_seed": rej, "null_median": float(np.mean(med)),
            # The real posterior's statistic over the SAME seeds as every ladder
            # rung, so the effect size compares like with like.
            "stat_median": float(np.mean(stat)), "stat_per_seed": stat,
            "stat_per_obs": np.mean(np.stack(per_obs), axis=0).tolist(),
            "seeds": int(seeds),
        }
        log(f"[controls] {'real':<12} {'   n/a':>6} nats  "
            f"reject={np.mean(rej):.3f} +- {np.std(rej):.3f}   "
            f"(NOT a null: any excess over H0 is real miscalibration)")

    return {"rows": rows, "theta_dim": m, "seeds": int(seeds), "alpha": float(alpha),
            "provenance": getattr(feat, "provenance", {})}


def kl_to_width_pct(kl: float, m: int, *, side: str = "narrow") -> float:
    """The isotropic width error |1 - c| (in %) whose KL in m dims equals `kl`.

    Inverts `KL(c) = (m/2)(c^2 - 1 - 2 ln c)` by bisection on the requested side
    (`narrow` = over-confident, c < 1; `wide` = under-confident, c > 1). The two
    sides differ: the same KL is a smaller |1 - c| when narrow.
    """
    if kl <= 0:
        return 0.0
    f = lambda c: 0.5 * m * (c * c - 1.0 - 2.0 * np.log(c)) - kl
    lo, hi = (1e-9, 1.0) if side == "narrow" else (1.0, 1e3)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        # f is decreasing on (0, 1) and increasing on (1, inf)
        if (f(mid) > 0) == (side == "narrow"):
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    return float(100.0 * abs(1.0 - c))


def effect_size(
    rows: dict[str, Any], m: int, *, real_key: str = "real", k_sigma: float = 2.0,
    ceiling: float = 0.25,
) -> dict[str, Any]:
    """THE PRIMARY OUTPUT: how far off is the real posterior, in nats.

    The rejection rate cannot answer this. At a large n_cal the test detects a
    few hundredths of a nat at 80% power, so every trained network rejects, and
    the binary verdict carries no information about WHICH network is good; the
    statistic does.

    Method: place the real statistic on THIS pair's own width ladder. Each width
    rung has an exact KL, so interpolating the excess statistic (over the H0 arm)
    against KL in log-log converts the statistic into an
    ISOTROPIC-WIDTH-EQUIVALENT KL. Done separately on the narrow (c < 1) and wide
    (c > 1) branches, because at equal KL an over-confident posterior produces a
    LARGER statistic than an under-confident one. The two branches bracket the
    translation, and the spread between them is the honest systematic of calling
    a defect of unknown shape "isotropic width".

    Every number comes with its null:
      * `excess_sigma`: the real excess in units of the H0 arm's seed-to-seed
        spread. Below `k_sigma` the effect is NOT resolved and only an upper
        bound is reported.
      * `lower_bound`: the real statistic exceeds the largest rung on a branch,
        so the KL is at LEAST that rung's.
      * `saturated`: the statistic is near its hard ceiling (0.25), so the test
        cannot tell "very broken" from "extremely broken" and every larger number
        is a lower bound.
    """
    h0 = rows.get("H0")
    real = rows.get(real_key)
    if h0 is None or real is None or real.get("stat_median") is None:
        return {"available": False,
                "reason": "needs the H0 and real rows with a stat_median; rerun "
                          "Stage T with the 2026-09-23 controls"}
    s_h0 = float(h0["stat_median"])
    s_real = float(real["stat_median"])
    sd_h0 = (float(np.std(h0["stat_per_seed"])) if h0.get("stat_per_seed") else None)
    sd_real = (float(np.std(real["stat_per_seed"])) if real.get("stat_per_seed") else None)
    excess = s_real - s_h0
    out: dict[str, Any] = {
        "available": True, "theta_dim": int(m),
        "stat_real": s_real, "stat_real_sd": sd_real,
        "stat_h0": s_h0, "stat_h0_sd": sd_h0,
        "excess": excess,
        "excess_sigma": (excess / sd_h0) if sd_h0 else None,
        "saturated": bool(s_real > 0.9 * ceiling),
    }
    resolved = (sd_h0 is None) or (excess > k_sigma * sd_h0)
    out["resolved"] = bool(resolved)

    for side, sel in (("narrow", lambda c: c < 1.0), ("wide", lambda c: c > 1.0)):
        pts = sorted(
            (float(r["kl_nats"]), float(r["stat_median"]) - s_h0)
            for r in rows.values()
            if r.get("kind") == "width" and r.get("kl_nats") and sel(float(r["value"]))
            and r.get("stat_median") is not None
        )
        if len(pts) < 2:
            out[f"kl_{side}"] = None
            continue
        kls = np.array([p[0] for p in pts])
        exc = np.maximum.accumulate(np.array([p[1] for p in pts]))   # monotone
        exc = np.maximum(exc, 1e-12)
        bound = None
        if excess >= exc[-1]:
            kl, bound = float(kls[-1]), "lower"
        elif excess <= exc[0]:
            kl, bound = float(kls[0]), "upper"
        else:
            kl = float(np.exp(np.interp(np.log(max(excess, 1e-12)),
                                        np.log(exc), np.log(kls))))
        out[f"kl_{side}"] = kl
        out[f"kl_{side}_bound"] = bound
        out[f"width_pct_{side}"] = kl_to_width_pct(kl, m, side=side)

    ks = [out.get(f"kl_{s}") for s in ("narrow", "wide") if out.get(f"kl_{s}")]
    if ks:
        out["kl_lo"], out["kl_hi"] = float(min(ks)), float(max(ks))
        out["kl_mid"] = float(np.sqrt(out["kl_lo"] * out["kl_hi"]))
        out["lower_bound"] = any(out.get(f"kl_{s}_bound") == "lower" for s in ("narrow", "wide"))
        out["upper_bound"] = (not resolved) or all(
            out.get(f"kl_{s}_bound") == "upper" for s in ("narrow", "wide"))
    return out


def detection_floor(controls: dict[str, Any], *, power: float = 0.8) -> dict[str, Any]:
    """The deliverable sentence: how many nats does the test actually see?

    Interpolates the width ladder's rejection rate against its exact KL and
    reports the KL at which power crosses `power`. That converts "L-C2ST passed"
    into a bounded claim, which is the whole point of building the controls.
    """
    pts = sorted(
        (r["kl_nats"], r["rejection_rate"])
        for r in controls["rows"].values()
        if r["kind"] == "width" and r["kl_nats"] is not None
    )
    pts = [(k, v) for k, v in pts if k > 0]
    out = {
        "target_power": float(power),
        "type_i": controls["rows"].get("H0", {}).get("rejection_rate"),
        "real": controls["rows"].get("real", {}).get("rejection_rate"),
        "ladder": pts,
    }
    hit = [k for k, v in pts if v >= power]
    out["kl_at_power_nats"] = float(min(hit)) if hit else None
    if hit:
        # a width error c with the same KL, for a readable statement
        m = controls["theta_dim"]
        kl = float(min(hit))
        cs = np.linspace(0.5, 0.999, 2000)
        kls = 0.5 * m * (cs ** 2 - 1.0 - 2.0 * np.log(cs))
        out["equivalent_width_error"] = float(1.0 - cs[int(np.argmin(np.abs(kls - kl)))])
    return out

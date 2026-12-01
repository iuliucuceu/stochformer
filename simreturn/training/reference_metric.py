"""Posterior-vs-reference width metric, and the stopping rule built on it.

The metric is the posterior's width against the eryn/Wishart reference, on the
observations whose chains pass their own convergence gate, measured in the
reference-whitened frame and normalised by a null built from the reference
against itself. It is the quantity that matters, where the val loss is a weak
proxy: a plateau test on the EMA-smoothed val loss has little power over its own
window and, with `plateau_min_delta = 0`, degenerates into a record-renewal
process driven by noise.

**The rule is a TARGET, not a stall test.** That is the load-bearing design
choice. The excess width follows a clean power law in the step count with no
knee, so there is no plateau to detect in the science metric either: a "has it
stopped improving" rule on a power law only fires where its threshold happens to
cut the curve, and the probe noise then smears that crossing. A target fires in a
much tighter window and cannot fail to fire. It also makes a ladder of arms a
comparison at *matched posterior quality* rather than at matched luck, and an arm
that cannot reach the target says so explicitly (the loop's cooldown backstop
fires and the run records that the target was missed), which is itself a result
rather than a silent truncation.

`mode: rate` is kept because it is the right rule if a future run's metric really
does flatten, but it must be justified against a measured curve, not assumed.

**STANDING POLICY: this metric is LOGGED, never a TRIGGER.** Keep
`posterior_stop.mode: "off"` (the default); the loop then still builds the
whiteners and emits `post_width_ratio` as a free column on the corner-snapshot
draws. The reasoning is not about this implementation:

  * a reference-stopped run has its horizon set by the quality of the eryn chain
    it will later be compared against, so the shipped model is a function of its
    own baseline. That makes the comparison partly circular, and it makes two
    rungs incomparable whenever their references differ in convergence quality;
  * the rungs that most need a stopping rule have NO usable reference. The
    segmented/glitch configs set `eryn.enabled: false` (with glitches the central
    Wishart is biased, and a glitch-free observation is vanishingly unlikely
    under the production population), so a reference-based rule cannot cover
    them. A rule that exists only on the easy rungs is not a rule.

What this module is FOR is the logged trace: it is the only way a future
stopping rule gets calibrated against the truth on the rungs that have one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# eryn convergence gate, matching the values the reference driver records in the
# chain's own `extras_json` (`gate_min_ess`, `gate_min_tau_ratio`). A chain that
# fails its gate is EXCLUDED, not down-weighted: an unconverged chain is not a
# posterior, and averaging it into a stopping statistic would let a bad chain
# set the training horizon.
GATE_MIN_ESS = 20_000.0
GATE_MIN_TAU_RATIO = 50.0

CACHE_NAME = "reference_metric_cache.npz"


def reference_gate_ok(extras: dict) -> tuple[bool, str]:
    """`(passed, reason)` for one reference chain's `extras_json` payload.

    Prefers the driver's own verdict when present; falls back to the raw
    diagnostics for chains written before the gate existed.
    """
    if "converged" in extras:
        ok = bool(extras["converged"])
        return ok, "" if ok else "; ".join(extras.get("gate_reasons") or ["not converged"])
    ess = float(extras.get("ess", 0.0))
    tau = float(extras.get("tau_max", np.inf))
    n_steps = float(extras.get("n_steps", 0.0))
    ratio = (n_steps / tau) if tau > 0 else 0.0
    if ess < GATE_MIN_ESS:
        return False, f"ESS {ess:.0f} < {GATE_MIN_ESS:.0f}"
    if n_steps > 0 and ratio < GATE_MIN_TAU_RATIO:
        return False, f"only {ratio:.1f} autocorrelation times, need >= {GATE_MIN_TAU_RATIO:.0f}"
    if n_steps <= 0 and tau >= GATE_MIN_TAU_RATIO:
        return False, f"tau_max {tau:.1f} with no n_steps to normalise it"
    return True, ""


@dataclass
class ObsWhitener:
    """Everything needed to score one observation, with the chain itself dropped.

    `mu` and `Li` are `p` and `p x p`, so the long reference chains are read once
    at build time and never held during training.
    """

    obs_idx: int
    mu: np.ndarray
    Li: np.ndarray
    null_mean: float
    null_sd: float


def _geometric_width(theta: np.ndarray, wh: ObsWhitener) -> float:
    """`exp(logdet(Cov)/2p)` of the reference-whitened samples: 1.0 == reference.

    The geometric mean of the whitened standard deviations, so it is invariant to
    the parameter units and to any fixed linear reparameterisation, and a single
    near-degenerate direction cannot dominate it the way `||Cov - I||_F` does.
    """
    z = (np.asarray(theta, dtype=np.float64) - wh.mu) @ wh.Li.T
    S = np.cov(z.T)
    p = S.shape[0]
    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0 or not np.isfinite(logdet):
        return float("nan")
    return float(np.exp(logdet / (2 * p)))


def build_whiteners(
    obs_idxs, *, data_root: Path, save_dir: Path, n_samples: int,
    n_null: int = 40, seed: int = 0, verbose: bool = True,
) -> list[ObsWhitener]:
    """Read the reference chains once, keep only `(mu, Li, null)` per observation.

    The null is the same statistic computed on two disjoint `n_samples` subsets of
    the reference itself, which is what turns "the posterior is 1.29x too wide"
    into a statement with a scale. It depends on `n_samples`, so the cache is
    keyed on it.
    """
    from ..core.reference_obs import load_reference_posterior_samples

    cache = Path(save_dir) / CACHE_NAME
    key = f"{n_samples}|{sorted(int(i) for i in obs_idxs)}"
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as z:
                if str(z["key"]) == key:
                    return [
                        ObsWhitener(int(o), z[f"mu_{o}"], z[f"Li_{o}"],
                                    float(z[f"nm_{o}"]), float(z[f"ns_{o}"]))
                        for o in z["obs"]
                    ]
        except Exception:
            pass

    rng = np.random.default_rng(seed)
    out: list[ObsWhitener] = []
    for i in obs_idxs:
        loaded = load_reference_posterior_samples(
            int(i), data_root=Path(data_root), save_dir=Path(save_dir),
        )
        if loaded is None:
            continue
        ref = np.asarray(loaded[0], dtype=np.float64)
        extras = _reference_extras(int(i), data_root=Path(data_root), save_dir=Path(save_dir))
        ok, why = reference_gate_ok(extras)
        if not ok:
            if verbose:
                print(f"[metric] obs{i} EXCLUDED: reference chain failed its gate ({why})",
                      flush=True)
            continue
        if len(ref) < 4 * n_samples:
            if verbose:
                print(f"[metric] obs{i} EXCLUDED: only {len(ref)} reference samples "
                      f"for a null at n={n_samples}", flush=True)
            continue
        mu = ref.mean(0)
        Li = np.linalg.inv(np.linalg.cholesky(np.cov(ref.T)))
        wh = ObsWhitener(int(i), mu, Li, 1.0, 0.0)
        vals = []
        for _ in range(int(n_null)):
            idx = rng.choice(len(ref), n_samples, replace=False)
            vals.append(_geometric_width(ref[idx], wh))
        wh.null_mean = float(np.mean(vals))
        wh.null_sd = float(np.std(vals, ddof=1))
        out.append(wh)
        if verbose:
            print(f"[metric] obs{i}: null width {wh.null_mean:.4f} +- {wh.null_sd:.4f} "
                  f"at n={n_samples}", flush=True)

    try:
        payload: dict[str, Any] = {"key": np.asarray(key),
                                   "obs": np.asarray([w.obs_idx for w in out])}
        for w in out:
            payload[f"mu_{w.obs_idx}"] = w.mu
            payload[f"Li_{w.obs_idx}"] = w.Li
            payload[f"nm_{w.obs_idx}"] = np.asarray(w.null_mean)
            payload[f"ns_{w.obs_idx}"] = np.asarray(w.null_sd)
        np.savez(cache, **payload)
    except Exception:
        pass
    return out


def _reference_extras(obs_idx: int, *, data_root: Path, save_dir: Path) -> dict:
    """The chain's `extras_json`, from wherever `load_reference_posterior_samples`
    would have found it. Returns `{}` when there is nothing to read, which the
    gate treats as a pass (a chain with no diagnostics cannot be refuted)."""
    for base in (Path(data_root) / "reference", Path(save_dir) / "reference"):
        p = base / f"posterior_mcmc_obs{int(obs_idx)}.npz"
        if not p.exists():
            continue
        try:
            with np.load(p, allow_pickle=True) as z:
                if "extras_json" in z.files:
                    return json.loads(str(z["extras_json"]))
        except Exception:
            return {}
    return {}


def score_snapshot(
    thetas: dict[int, np.ndarray], whiteners,
) -> dict[str, float]:
    """Null-normalised width ratio per observation plus the median over them.

    `W == 1` means "the same width as the reference, to the resolution the null
    sets"; `W - 1` is the excess the stopping rule reads.
    """
    per: dict[str, float] = {}
    vals = []
    for wh in whiteners:
        th = thetas.get(int(wh.obs_idx))
        if th is None or len(th) < 8:
            continue
        w = _geometric_width(th, wh)
        if not np.isfinite(w) or wh.null_mean <= 0:
            continue
        w /= wh.null_mean
        per[f"post_width_obs{wh.obs_idx}"] = float(w)
        vals.append(w)
    out = dict(per)
    if vals:
        out["post_width_ratio"] = float(np.median(vals))
        out["post_width_n_obs"] = float(len(vals))
    return out


@dataclass
class PosteriorStopTracker:
    """DEPRECATED (2026-11-06): the `posterior_stop` cooldown trigger, never enabled by
    a run config (it also needs the `wsd` LR schedule); the `post_width_ratio`
    logging in this module is live; last used by no run; known issues: none recorded.
    See DEPRECATED.md.

    Decides when the constant phase has bought what it is going to buy.

    `mode="target"` (recommended, see the module docstring): fire once
    `W - 1 <= target` on `patience` consecutive probes.

    `mode="rate"`: fire once the fitted `d ln(W-1) / d(10k steps)` over the last
    `window` probes is slower than `min_rate`, `patience` times in a row. Only
    defensible against a metric curve that actually flattens; on a power law it is
    looser than the target rule and can fail to fire.

    `min_steps` guards the early phase, where the metric moves by tens of percent
    per probe and any rule is meaningless.
    """

    mode: str = "target"
    target: float = 0.35
    window: int = 8
    min_rate: float = 0.015
    patience: int = 2
    min_steps: int = 100_000

    steps: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    wait: int = 0
    fired_step: int | None = None
    last_reason: str = ""

    def update(self, step: int, width_ratio: float | None) -> bool:
        """Feed one probe; return True the first time the criterion is met."""
        if width_ratio is None or not np.isfinite(width_ratio):
            return False
        self.steps.append(int(step))
        self.values.append(float(width_ratio))
        if self.fired_step is not None or int(step) < int(self.min_steps):
            return False

        excess = float(width_ratio) - 1.0
        if str(self.mode) == "target":
            met = excess <= float(self.target)
            detail = (f"width ratio {width_ratio:.4f} (excess {excess:+.4f}) "
                      f"vs target {self.target:.4f}")
        else:
            met, detail = self._rate_met()
            if met is None:
                return False
        self.wait = self.wait + 1 if met else 0
        if self.wait >= int(self.patience):
            self.fired_step = int(step)
            self.last_reason = (
                f"posterior metric [{self.mode}]: {detail}, met on "
                f"{self.wait} consecutive probes"
            )
            return True
        return False

    def _rate_met(self):
        if len(self.values) < int(self.window):
            return None, ""
        s = np.asarray(self.steps[-int(self.window):], dtype=float) / 1e4
        y = np.log(np.maximum(np.asarray(self.values[-int(self.window):]) - 1.0, 1e-6))
        slope = float(np.polyfit(s, y, 1)[0])
        return (slope > -float(self.min_rate),
                f"d ln(W-1)/d10k = {slope*100:+.2f}%/10k vs threshold "
                f"{-self.min_rate*100:.2f}%/10k")

    # --- resume ------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"steps": list(self.steps), "values": list(self.values),
                "wait": int(self.wait), "fired_step": self.fired_step}

    def load_state_dict(self, d: dict) -> None:
        if not d:
            return
        self.steps = [int(x) for x in d.get("steps", [])]
        self.values = [float(x) for x in d.get("values", [])]
        self.wait = int(d.get("wait", 0))
        fs = d.get("fired_step")
        self.fired_step = None if fs is None else int(fs)

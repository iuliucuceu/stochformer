"""PAUSED (2026-11-06): L-C2ST v2, out of the paper since 2026-10-09 (localised SBC
replaced it); last used by pass 1 on runs 55-62 and 68-75 (2026-09-23); known issues:
design A reuses design B's whitened class-Q draws, so only its null is analytic (it
is not L-C2ST-NF); the `corr` control rung is a no-op in whitened base space; resume:
pass 2 is built and was never submitted (cluster/submit_lc2st2_test.sh). See
DEPRECATED.md.

L-C2ST v2 driver: assemble the features, run design B, probe with design A.

Puts together the three pieces built separately:
  `sweep_draws`   the cached q-draws and the disjoint slice discipline
  `lc2st_whiten`  `T_x^{-1}` (the conditional whitening) and `mu_hat`
  `lc2st_clf`     the vmapped classifier, the three nulls, the statistic

THE TEST (design B)

    class JOINT   z_i^+ = ( T_{x_i}^{-1}( theta_true,i ) - base_mean ) / base_std
    class Q       z_i^- = ( T_{x_i}^{-1}( theta'_i     ) - base_mean ) / base_std
    conditioning  s_i   = [ mu_hat(x_i) , log sd_k64(x_i) , PCA8(emb(x_i)) ]
    null          per-pair Bernoulli swap

Both classes go through the SAME map, so under H0 their images are iid from the
same law WHATEVER the map does: integrator error, the `sigma_min` blur, f32 and
the SDE-vs-ODE mismatch cost POWER ONLY, never type I error. Design A is run
alongside as a FALSIFICATION PROBE, not as a test:

    A rejects and B does not  ->  map error, not miscalibration.
    A and B agree             ->  the map error is below the test's resolution.

A costs no extra ODE solves: it reuses B's features (the whitened truth AND the
whitened class-Q draws) and swaps only the null for the analytic one, which
redraws class JOINT from N(0, I). So, as wired, design A is not L-C2ST-NF (whose
class Q is analytic base draws too); only its null is analytic.

THE TWO TRAPS, both enforced here rather than documented

1. DISJOINTNESS. `log sd_k64` is built from draws that must never also serve as
   class Q or as evaluation draws. Violating it breaks class exchangeability and
   drives the type I error far above the nominal 0.05.
   `sweep_draws.draw_slices` asserts it.
2. THE EVALUATION DRAWS MUST BE INVERTED TOO. It is tempting to use the
   generating noise of the draws at `x_o`, which is free and exactly
   base-distributed. That is design A's treatment of the evaluation set against a
   design B calibration set, and the asymmetry is precisely the type I inflation
   design B exists to avoid.

Standardisation: the theta side is standardised by the ANALYTIC base Gaussian
(`BaseWhitener.inverse(..., standardise=True)`), never empirically, so "departure
from N(0, I)" is directly readable across observations and design A's analytic
null is exactly `N(0, I)`. Each `s` block is standardised prior-wide on the
CALIBRATION set only and the same transform is applied at `x_o`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.contracts import ModelCheckpoint
from .lc2st_clf import ClfConfig, binary_test, projected_panel, slot_test
from .sweep_draws import SweepDraws, draw_slices, load_sweep_draws, summary_width_block


@dataclass(frozen=True)
class Lc2st2Config:
    """Everything the v2 test needs. Frozen on the H0 arm; never on the real q."""

    n_cal: int = 16384
    n_eval_obs: int = 64
    n_obs_draws: int = 200
    n_summary: int = 64          # draws behind `log sd_k64`
    n_slots: int = 15            # the appendix arm's M
    pca_dim: int = 8             # the x-ONLY block of s(x)
    n_eps_mu: int = 4            # noise draws averaged into mu_hat
    obs_chunk: int = 32          # vmap width for the CALIBRATION roles
    # Separate width for the evaluation draws, because that phase is the memory
    # peak and the calibration phase is not: calibration runs 3 draws per
    # observation (network batch = 3 x obs_chunk) while evaluation runs up to
    # n_obs_draws (176 at n_post 256: the draws no other role claimed), so at a
    # shared chunk of 32 the evaluation batch is 5632 against 96. The
    # calibration width wants to go UP (better utilisation) and the evaluation
    # width DOWN (memory), which one knob cannot do.
    obs_chunk_eval: int = 8
    # The per-parameter panel's own null size: its Holm floor is m/(n_null + 1),
    # so it must be at least 20 m to be able to reject at 0.05 (see run_test).
    panel_n_null: int = 999
    seed: int = 0
    use_embedder: bool = True
    clf: ClfConfig = field(default_factory=ClfConfig)


@dataclass
class Lc2st2Features:
    """Finished feature matrices, plus the provenance needed to read them."""

    z_joint: np.ndarray          # (n_cal, d) whitened truth
    z_q: np.ndarray              # (n_cal, d) whitened class-Q draw
    z_h0: np.ndarray | None      # (n_cal, d) a SECOND whitened q-draw: the H0 arm
    s_cal: np.ndarray            # (n_cal, ds)
    z_obs: np.ndarray            # (K, M, d) whitened q-draws at the eval obs
    s_obs: np.ndarray            # (K, ds)
    theta_joint: np.ndarray      # (n_cal, d) PHYSICAL truth, for the panel
    theta_q: np.ndarray          # (n_cal, d) PHYSICAL class-Q draw
    theta_obs: np.ndarray        # (K, M, d) PHYSICAL eval draws
    mu_ref: np.ndarray           # (n_cal, d) mu_hat at the calibration points
    sd_ref: np.ndarray           # (n_cal, d) exp(log sd_k64)
    mu_obs: np.ndarray           # (K, d)
    sd_obs: np.ndarray           # (K, d)
    z_slots: np.ndarray | None   # (n_cal, M, d) for the appendix arm
    param_names: tuple[str, ...]
    provenance: dict[str, Any]

    @property
    def n_cal(self) -> int:
        return int(self.z_joint.shape[0])

    @property
    def theta_dim(self) -> int:
        return int(self.z_joint.shape[1])

    # -- persistence -------------------------------------------------------
    # The whitening is the expensive stage (3 ODE solves per calibration point)
    # and the classifier is seconds, so they are split: whiten once, then re-run
    # the test and the whole control ladder as often as needed. The arrays are
    # small (~10 MB at n_cal 16384), so this is a cache, not an archive.

    _ARRAYS = (
        "z_joint", "z_q", "z_h0", "s_cal", "z_obs", "s_obs",
        "theta_joint", "theta_q", "theta_obs",
        "mu_ref", "sd_ref", "mu_obs", "sd_obs", "z_slots",
    )

    def save(self, path) -> None:
        import json

        payload = {k: getattr(self, k) for k in self._ARRAYS
                   if getattr(self, k) is not None}
        payload["param_names"] = np.array(list(self.param_names))
        payload["provenance_json"] = np.array(json.dumps(self.provenance, default=str))
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path) -> "Lc2st2Features":
        import json

        with np.load(path, allow_pickle=False) as z:
            kw = {k: np.asarray(z[k]) for k in cls._ARRAYS if k in z.files}
            for k in cls._ARRAYS:
                kw.setdefault(k, None)
            return cls(
                param_names=tuple(str(s) for s in np.asarray(z["param_names"]).tolist()),
                provenance=json.loads(str(z["provenance_json"])),
                **kw,
            )


def eval_draw_indices(n_post: int, slices, n_obs_draws: int) -> np.ndarray:
    """Draw indices for the EVALUATION set: whatever no other role claimed.

    Extends the slice discipline to the evaluation draws. It would be easy to
    reuse the class-Q or summary indices here (at n_post 256 the default slices
    claim only 80), and it would be wrong for the same reason: the evaluation
    statistic must be computed on draws that did not help build the conditioning
    summary, or the two classes stop being exchangeable given `s`.
    """
    used = set(np.asarray(slices.summary).tolist()) | {int(slices.class_q)} \
        | set(np.asarray(slices.slots).tolist())
    free = np.array([i for i in range(int(n_post)) if i not in used], dtype=int)
    k = int(min(int(n_obs_draws), free.size))
    if k < 8:
        raise ValueError(
            f"only {free.size} draws left for the evaluation set after the "
            f"summary ({np.asarray(slices.summary).size}), class Q (1) and slots "
            f"({np.asarray(slices.slots).size}) slices; n_post is {n_post}"
        )
    return free[:k]


def _standardise_blocks(blocks_cal, blocks_obs):
    """Standardise each s block prior-wide on the CALIBRATION set only.

    Fitting on the calibration x's and applying the same transform at `x_o` is the
    requirement (the summary must be computed identically at both), and using the
    calibration set to fit is fine because the transform never sees a theta.
    """
    out_cal, out_obs = [], []
    for bc, bo in zip(blocks_cal, blocks_obs):
        m, s = bc.mean(0), bc.std(0)
        s = np.where(s == 0, 1.0, s)
        out_cal.append(((bc - m) / s).astype(np.float32))
        out_obs.append(((bo - m) / s).astype(np.float32))
    return np.concatenate(out_cal, 1), np.concatenate(out_obs, 1)


def build_features(
    ckpt: ModelCheckpoint,
    run_dir,
    route: str,
    *,
    cfg: Lc2st2Config | None = None,
    sweep: SweepDraws | None = None,
    whitener=None,
    with_slots: bool = False,
    with_h0: bool = True,
    log=print,
) -> Lc2st2Features:
    """Assemble the design-B feature matrices from cached draws only.

    NO SAMPLING. The calibration points and the evaluation observations are
    disjoint rows of the same held-out test shard, and both already carry the
    sweep's cached posterior draws. The only network work is the inverse map,
    the one-forward `mu_hat` and the embedder pass behind the PCA block.
    """
    from .embedding_extract import data_embedding
    from .lc2st_whiten import BaseWhitener

    cfg = cfg or Lc2st2Config()
    sd = sweep if sweep is not None else load_sweep_draws(
        run_dir, route, with_x=True,
        n_max=cfg.n_cal + cfg.n_eval_obs, require_complete=False)
    wh = whitener if whitener is not None else BaseWhitener(ckpt)

    n_avail = sd.n_trials
    n_cal = int(min(cfg.n_cal, n_avail - cfg.n_eval_obs))
    if n_cal < 2:
        raise ValueError(
            f"only {n_avail} cached trials, which leaves {n_cal} calibration "
            f"points after holding out {cfg.n_eval_obs} evaluation observations"
        )
    rng = np.random.default_rng(int(cfg.seed))
    perm = rng.permutation(n_avail)
    cal, ev = perm[:n_cal], perm[n_cal:n_cal + cfg.n_eval_obs]

    sl = draw_slices(sd.n_post, seed=int(cfg.seed),
                     n_summary=int(cfg.n_summary), n_slots=int(cfg.n_slots))
    sl.assert_disjoint()
    eval_idx = eval_draw_indices(sd.n_post, sl, cfg.n_obs_draws)
    n_obs_draws = int(eval_idx.size)

    x_cal = [sd.x[i] for i in cal]
    x_ev = [sd.x[i] for i in ev]
    log(f"[lc2st2] n_cal={n_cal} n_eval_obs={len(ev)} n_obs_draws={n_obs_draws} "
        f"theta_dim={sd.theta_dim} route={route}")

    # ---- the theta side: everything through the SAME map --------------------
    th_joint = np.asarray(sd.theta_true)[cal]
    th_q = sd.draws[cal, sl.class_q, :]
    th_obs = sd.draws[ev][:, eval_idx, :]

    # ONE call for all three calibration roles, not three calls of one draw each.
    # The map vmaps over observations and batches the draws INSIDE, so a 1-draw
    # call runs the network at batch 1 per observation, which is slower per
    # solve than a batched call. Stacking the roles is free.
    #
    # The H0 arm replaces the true theta by ANOTHER held-out q-draw, which makes
    # q == p by construction, so its rejection rate IS the type I error. It is not
    # optional: it is also the uncorrupted class JOINT of every control rung
    # (`lc2st_controls.run_controls` refuses without it), so without it a
    # non-rejection is uninterpretable, as it is for v1. `eval_idx[0]` is safe
    # even though it also serves the evaluation set: the evaluation draws live at
    # the HELD-OUT rows `ev` and this one is taken at the CALIBRATION rows `cal`,
    # which are disjoint. What matters is that it is disjoint from `summary` and
    # `class_q` WITHIN a row, and `eval_draw_indices` guarantees that.
    roles = [th_joint, th_q]
    if with_h0:
        roles.append(sd.draws[cal, int(eval_idx[0]), :])
    log(f"[lc2st2] inverting {len(roles)} calibration roles "
        f"({n_cal * len(roles)} solves, batched together)")
    z_roles = wh.inverse(np.stack(roles, axis=1), x_cal, obs_chunk=cfg.obs_chunk)
    z_joint, z_q = z_roles[:, 0, :], z_roles[:, 1, :]
    z_h0 = z_roles[:, 2, :] if with_h0 else None
    ev_chunk = max(1, min(cfg.obs_chunk_eval, len(ev)))
    log(f"[lc2st2] inverting the evaluation draws "
        f"({len(ev)} x {n_obs_draws} solves, obs_chunk={ev_chunk})")
    z_obs = wh.inverse(th_obs, x_ev, obs_chunk=ev_chunk)

    z_slots = None
    if with_slots:
        log(f"[lc2st2] inverting {cfg.n_slots} slot draws ({n_cal * cfg.n_slots} solves)")
        z_slots = wh.inverse(sd.draws[cal][:, sl.slots, :], x_cal,
                             obs_chunk=cfg.obs_chunk)

    # ---- the summary side ---------------------------------------------------
    log("[lc2st2] mu_hat (one forward per observation)")
    mu_cal = wh.tweedie_mean(x_cal, n_eps=cfg.n_eps_mu, seed=cfg.seed,
                             obs_chunk=cfg.obs_chunk)
    mu_ev = wh.tweedie_mean(x_ev, n_eps=cfg.n_eps_mu, seed=cfg.seed,
                            obs_chunk=ev_chunk)
    logsd_all = summary_width_block(sd.draws, sl)
    logsd_cal, logsd_ev = logsd_all[cal], logsd_all[ev]

    log("[lc2st2] embedder tokens + PCA")
    emb_cal = data_embedding(ckpt, x_cal, use_embedder=cfg.use_embedder)["embedding"]
    emb_ev = data_embedding(ckpt, x_ev, use_embedder=cfg.use_embedder)["embedding"]
    # PCA fitted on the calibration x's ONLY and applied at x_o, which is what
    # "computed identically at both" requires. It never sees a theta.
    mu_e = emb_cal.mean(0)
    _u, _s, vt = np.linalg.svd(emb_cal - mu_e, full_matrices=False)
    k = int(min(cfg.pca_dim, vt.shape[0]))
    pc_cal = (emb_cal - mu_e) @ vt[:k].T
    pc_ev = (emb_ev - mu_e) @ vt[:k].T

    s_cal, s_obs = _standardise_blocks(
        [mu_cal, logsd_cal, pc_cal], [mu_ev, logsd_ev, pc_ev])

    prov = {
        **dict(sd.provenance),
        "n_cal": int(n_cal), "n_eval_obs": int(len(ev)),
        "n_obs_draws": int(n_obs_draws),
        "slice_summary": sl.summary.tolist(), "slice_class_q": int(sl.class_q),
        "slice_slots": sl.slots.tolist(), "slice_eval": eval_idx.tolist(),
        "whitener": wh.describe(), "cfg_seed": int(cfg.seed),
        "pca_dim": int(k), "d_s": int(s_cal.shape[1]),
        "solves_per_cal_point": 2 + int(with_h0) + int(with_slots) * int(cfg.n_slots),
    }
    return Lc2st2Features(
        z_joint=z_joint.astype(np.float32), z_q=z_q.astype(np.float32),
        z_h0=None if z_h0 is None else z_h0.astype(np.float32),
        s_cal=s_cal, z_obs=z_obs.astype(np.float32), s_obs=s_obs,
        theta_joint=th_joint, theta_q=th_q, theta_obs=th_obs,
        mu_ref=mu_cal, sd_ref=np.exp(logsd_cal),
        mu_obs=mu_ev, sd_obs=np.exp(logsd_ev),
        z_slots=None if z_slots is None else z_slots.astype(np.float32),
        param_names=sd.param_names, provenance=prov,
    )


def run_test(
    feat: Lc2st2Features, *, cfg: Lc2st2Config | None = None,
    with_design_a: bool = True, with_panel: bool = True,
    with_slots: bool = False, log=print,
) -> dict[str, Any]:
    """Design B, the design-A probe, and the theta-space projected panel."""
    cfg = cfg or Lc2st2Config()
    out: dict[str, Any] = {"provenance": feat.provenance}

    log("[lc2st2] design B (both classes whitened, paired-swap null)")
    b = binary_test(feat.z_joint, feat.z_q, feat.s_cal, feat.z_obs, feat.s_obs,
                    cfg=cfg.clf, null="paired")
    out["design_b"] = b
    log(f"[lc2st2]   stat med={np.median(b['stat']):.5f} "
        f"null med={np.median(b['null_median']):.5f} "
        f"reject@0.05={np.mean(b['p_value'] < 0.05):.3f}")
    if bool(np.any(b["saturated"])):
        # THE READING RULE. Under permuted labels there is no signal by
        # construction, so a healthy classifier outputs ~0.5 and the null
        # statistic sits near 0. A null median near the 0.25 ceiling cannot be
        # the posterior's fault: it means the classifier memorised its rows. The
        # p-value stays honest (type I survives) but the test has NO POWER, so a
        # non-rejection means nothing at all.
        log(f"[lc2st2]   *** SATURATED: null median "
            f"{float(np.max(b['null_median'])):.4f} against a ceiling of 0.25. "
            f"The classifier has memorised its {2 * feat.n_cal} rows "
            f"({feat.theta_dim + feat.s_cal.shape[1]} features). Raise n_cal, "
            f"shrink the net, or cut the step budget. Every rejection rate below "
            f"is uninterpretable until this is fixed.")

    if with_design_a:
        # FREE: design B's features (whitened truth and whitened class-Q draws)
        # under the analytic null.
        log("[lc2st2] design A probe (analytic base null)")
        a = binary_test(feat.z_joint, feat.z_q, feat.s_cal, feat.z_obs, feat.s_obs,
                        cfg=replace(cfg.clf, seed=int(cfg.clf.seed) + 1),
                        null="analytic")
        out["design_a"] = a
        rb = float(np.mean(b["p_value"] < 0.05))
        ra = float(np.mean(a["p_value"] < 0.05))
        # TWO-SIDED. Map error lands on design A's class JOINT, which suggests
        # a one-sided alarm on `A > B`, but the gap runs either way: design A
        # tests p against the ODE pushforward and design B against the sampler
        # actually deployed, so on SDE routes the SDE-vs-ODE excess width makes
        # B reject MORE than A. Any large gap between them is the map/sampler
        # mismatch, whichever sign.
        out["design_ab_gap"] = float(ra - rb)
        out["map_error_alarm"] = bool(abs(ra - rb) > 0.25)
        log(f"[lc2st2]   A reject={ra:.3f} vs B reject={rb:.3f}  "
            f"gap={ra - rb:+.3f}  map_error_alarm={out['map_error_alarm']}")

    if with_panel:
        # THETA space, not base space: base coordinates carry no physical
        # meaning, so a per-z_j panel cannot localise a defect to `log_A_gal`.
        log("[lc2st2] projected panel (theta space, Holm-corrected)")
        r_j = (feat.theta_joint - feat.mu_ref) / feat.sd_ref
        r_q = (feat.theta_q - feat.mu_ref) / feat.sd_ref
        r_o = ((feat.theta_obs - feat.mu_obs[:, None, :])
               / feat.sd_obs[:, None, :])
        # The panel needs its OWN n_null. With a permutation p-value the smallest
        # achievable p is 1/(n_null + 1), and Holm's first step multiplies it by
        # m. At n_null 100 that floor is m/101 = 0.168 (m = 17) and 0.238
        # (m = 24), so the corrected panel cannot reject anything by
        # construction. n_null must exceed 20 m - 1; 999 covers m <= 49 and the
        # line below raises it to 20 m beyond that. One replica, because the
        # panel localises and the variance reduction of a second replica buys
        # little there.
        pan_n_null = max(int(cfg.panel_n_null), 20 * int(feat.theta_dim))
        out["panel"] = projected_panel(
            r_j.astype(np.float32), r_q.astype(np.float32), feat.s_cal,
            r_o.astype(np.float32), feat.s_obs,
            cfg=replace(cfg.clf, seed=int(cfg.clf.seed) + 2, n_null=pan_n_null,
                        n_replicas=1, fit_chunk=min(int(cfg.clf.fit_chunk), 256)),
            null="paired", names=feat.param_names)
        out["panel"]["n_null"] = pan_n_null
        out["panel"]["holm_floor"] = float(feat.theta_dim / (pan_n_null + 1.0))

    if with_slots:
        if feat.z_slots is None:
            raise ValueError(
                "with_slots=True but the features carry no slot draws; rebuild "
                "with build_features(..., with_slots=True)"
            )
        log(f"[lc2st2] appendix slot arm (M={feat.z_slots.shape[1]})")
        S = feat.z_slots.shape[1] + 1
        T = feat.z_obs.shape[1] // S
        tuples = feat.z_obs[:, : T * S, :].reshape(
            feat.z_obs.shape[0], T, S, feat.theta_dim)
        out["slots"] = slot_test(
            feat.z_joint, feat.z_slots, feat.s_cal, tuples, feat.s_obs,
            cfg=replace(cfg.clf, seed=int(cfg.clf.seed) + 3))
    return out

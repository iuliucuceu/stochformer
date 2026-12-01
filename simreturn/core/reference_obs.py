"""Canonical fiducial parameter vectors + deterministic obs seeds.

The five hardcoded fiducials test posterior recovery across distinct noise /
signal regimes (fiducial SNR, quieter / louder noise, weaker / brighter signal
at the prior edges).

Two writer modes (see `simulator/offline_writer.py:_write_test_shards_and_obs_bundle`
and its XYZ / segmented siblings):

  - **Hardcoded references** (`n_hardcoded` files): one obs per entry in
    `REFERENCE_PRESET_ORDER` (or the run's `test_shards.presets`), with θ
    pulled from `_PRESETS` by name. Values are stable across runs and across
    `seed` changes: these are the fixed test events.
  - **Prior-draw references** (`n_prior_draws` files): θ drawn from
    `sample_prior(schema, ...)` with an RNG keyed on the run's master
    `seed`. Re-running the same config gives byte-identical files;
    changing `seed` (or schema bounds) gives fresh draws.

The `obs_seed(i)` convention (= 42 + i, plus `test_shards.obs_seed_offset`)
controls only the noise realisation key passed to `simulate_batch_jax`; θ is
decided per the dispatch above. Every reference obs gets one Gaussian draw at
its own θ (one noise realisation per covariance).
"""

from __future__ import annotations

import numpy as np

from .parameters import ParameterSchema


# Observations drawn with `obs_seed(i)` are byte-equal when regenerated with the
# same simulator config.
_OBS_SEED_BASE = 42


def obs_seed(index: int) -> int:
    return _OBS_SEED_BASE + int(index)


# RNG seed offset for the prior-draw block. Pinned so re-runs are
# byte-identical at fixed master `seed`. Prime offset to keep this stream
# disjoint from `seed` (shards), `seed + 17` (jax bootstrap key), and
# `seed + 31` (raw test shard key).
_PRIOR_DRAW_SEED_OFFSET = 1009


# ---------------------------------------------------------------------------
# Hardcoded reference set (the first five: stochastic's _REFERENCE_PARAMS)
# ---------------------------------------------------------------------------
#
# Stochastic param order: [log_Agal, log_f1, log_ft, A_noise=a_tm, P_noise=a_oms].
# simreturn's analytic schema uses [log_Agal, log_fr1, log_frk, a_oms, a_tm]
# (oms before tm), but the by-name lookup in `fiducial_theta` makes the
# physical-axis ordering irrelevant. Naming map:
#
#   stochastic              simreturn (preset key)
#   log_Agal             →  log_Agal
#   log_f1               →  log_fr1
#   log_ft               →  log_frk
#   A_noise (= a_tm)     →  a_tm    (group: inst_tm_analytic)
#   P_noise (= a_oms)    →  a_oms   (group: inst_oms_analytic)

_LISA_LINEAR_OMS_FIDUCIAL = 15.0   # P_noise / a_oms LISA L3 spec
_LISA_LINEAR_TM_FIDUCIAL = 3.0     # A_noise / a_tm  LISA L3 spec

# obs index → preset name. Order locked: changing it changes the meaning of
# `reference/obs{i}.npz` for every downstream reader (posterior monitor,
# corner snapshots, diagnostics driver).
REFERENCE_PRESET_ORDER: tuple[str, ...] = (
    "fiducial",                  # obs 0: fiducial
    "quiet_noise_mod_signal",    # obs 1: quieter noise, moderate signal
    "loud_noise_mod_signal",     # obs 2: louder  noise, moderate signal
    "weak_signal_low_edge",      # obs 3: weaker signal (near prior low edge)
    "bright_signal_high_edge",   # obs 4: brighter signal (near prior high edge)
)


_PRESETS: dict[str, dict[str, dict[str, float]]] = {
    # obs 0 = stochastic obs 1 (FIDUCIAL_PARAMS = [-41.8, -2.9, -2.72, 3.0, 15.0])
    "fiducial": {
        "galactic": {
            "log_Agal": -41.8,
            "log_fr1":  -2.90,
            "log_frk":  -2.72,
        },
        "inst_oms_analytic": {"a_oms": _LISA_LINEAR_OMS_FIDUCIAL},
        "inst_tm_analytic":  {"a_tm":  _LISA_LINEAR_TM_FIDUCIAL},
    },
    # obs 1 = stochastic obs 2: quieter noise, moderate signal
    # stochastic [-43.5, -2.90, -2.50, 2.0, 10.0]  →  a_tm=2, a_oms=10
    "quiet_noise_mod_signal": {
        "galactic": {
            "log_Agal": -43.5,
            "log_fr1":  -2.90,
            "log_frk":  -2.50,
        },
        "inst_oms_analytic": {"a_oms": 10.0},
        "inst_tm_analytic":  {"a_tm":   2.0},
    },
    # obs 2 = stochastic obs 3: louder noise, moderate signal
    # stochastic [-43.5, -2.90, -2.50, 4.0, 20.0]  →  a_tm=4, a_oms=20
    "loud_noise_mod_signal": {
        "galactic": {
            "log_Agal": -43.5,
            "log_fr1":  -2.90,
            "log_frk":  -2.50,
        },
        "inst_oms_analytic": {"a_oms": 20.0},
        "inst_tm_analytic":  {"a_tm":   4.0},
    },
    # obs 3 = stochastic obs 4: weaker signal (near prior low edge), fiducial noise
    # stochastic [-43.8, -3.00, -2.70, 3.0, 15.0]
    "weak_signal_low_edge": {
        "galactic": {
            "log_Agal": -43.8,
            "log_fr1":  -3.00,
            "log_frk":  -2.70,
        },
        "inst_oms_analytic": {"a_oms": _LISA_LINEAR_OMS_FIDUCIAL},
        "inst_tm_analytic":  {"a_tm":  _LISA_LINEAR_TM_FIDUCIAL},
    },
    # obs 4 = stochastic obs 5: brighter signal (near prior high edge), fiducial noise
    # stochastic [-42.5, -2.70, -2.00, 3.0, 15.0]
    "bright_signal_high_edge": {
        "galactic": {
            "log_Agal": -42.5,
            "log_fr1":  -2.70,
            "log_frk":  -2.00,
        },
        "inst_oms_analytic": {"a_oms": _LISA_LINEAR_OMS_FIDUCIAL},
        "inst_tm_analytic":  {"a_tm":  _LISA_LINEAR_TM_FIDUCIAL},
    },
    ####################################################################
    ####################################################################
    ###  NOT in REFERENCE_PRESET_ORDER: a run opts in through        ###
    ###  `test_shards.presets`.                                      ###
    ###                                                              ###
    ###  The paper reference observation, on the GAUGED Model B      ###
    ###  schema. The per-MOSA log-level draw is the twelve `e_*`     ###
    ###  entries; the ten `u_*` contrasts are exactly                ###
    ###  `perlink_contrast_basis().T @ e[component]`.                ###
    ###                                                              ###
    ###  Under `per_link_tm_grouping: link` all ten contrasts are    ###
    ###  ordinary theta entries, so this preset pins the observation ###
    ###  COMPLETELY and no latent is drawn. Under `arm` the three    ###
    ###  `u_tm_d*` keys are not in the schema (the loop is over      ###
    ###  `schema.specs`), and the three arm-antisymmetric directions ###
    ###  are drawn as latents.                                       ###
    ###                                                              ###
    ###  The spline knots (`c_*_0..7`, enough for up to 8 per        ###
    ###  component) are written out rather than left to the          ###
    ###  prior-midpoint fallback: they are 0 because 0 IS the LISA   ###
    ###  reference spectrum, not because the bounds happen to be     ###
    ###  symmetric, and an asymmetric `spline_bounds` must not move  ###
    ###  a hardcoded reference observation.                          ###
    ####################################################################
    ###  BOTH PARAMETRISATIONS.                                      ###
    ###                                                              ###
    ###  The twelve `e_<comp>_<mosa>` entries below are the SAME     ###
    ###  physical draw as the ten `u_*`. They coexist in one preset  ###
    ###  because `fiducial_theta` loops over `schema.specs`, so a    ###
    ###  schema only ever finds the names it actually carries:       ###
    ###                                                              ###
    ###    per_link_gauge: sum_zero  ->  `u_*` found, `e_*` ignored  ###
    ###    per_link_gauge: none      ->  `e_*` found, `u_*` ignored  ###
    ###                                                              ###
    ###  Without the `e_*` entries an ungauged schema would find     ###
    ###  none of the `u_*` names and fall through to the prior       ###
    ###  midpoint: all twelve offsets at zero, the exactly-equal-    ###
    ###  link point, not this observation. One preset name is one    ###
    ###  physical observation; the parametrisation it is expressed   ###
    ###  in is the schema's business.                                ###
    ###                                                              ###
    ###  `sum_k e_k = 0` per component (to float64 rounding) is a    ###
    ###  PROPERTY OF THE DRAW (it was made in the gauged basis), not ###
    ###  a constraint of the ungauged prior: under `gauge: none` the ###
    ###  six offsets are iid `N(0, sigma^2)`, and this obs sits at   ###
    ###  `mean(e) = 0`, the prior median of the one direction the    ###
    ###  likelihood is exactly flat along. Prior-draw observations   ###
    ###  carry no such property.                                     ###
    ####################################################################
    ####################################################################
    "paper_reference_observation": {
        "galactic": {
            "log_Agal": -43.709,   # = Karnesis A x 1.70
            "log_fr1":  -2.765,    # Karnesis fit at T_sub = 2 yr
            "log_frk":  -2.601,
        },
        "cosmo": {
            "log10_omega_cosmo": -11.70,   # Omega(1 mHz) = 2.0e-12, flat
            "n_t_cosmo": 0.0,              # scale invariant
        },
        "inst_oms_spline": {f"c_oms_{i}": 0.0 for i in range(8)},
        "inst_tm_spline":  {f"c_tm_{i}":  0.0 for i in range(8)},
        "perlink_oms": {
            # GAUGED (`per_link_gauge: sum_zero`): the five contrasts.
            "u_oms_s1":      -0.4547828699,
            "u_oms_s2":       0.3631909711,
            "u_oms_d12_21":   0.0136519710,
            "u_oms_d23_32":   0.1135904731,
            "u_oms_d31_13":  -0.0962876802,
            # UNGAUGED (`per_link_gauge: none`): the six raw log-level offsets,
            # in `PERLINK_MOSAS` = (12, 23, 31, 13, 21, 32) order.
            "e_oms_12":      -0.11289383118796312,
            "e_oms_23":       0.41255623120720536,
            "e_oms_31":      -0.27777407652488306,
            "e_oms_13":      -0.14160273332854334,
            "e_oms_21":      -0.13220063378679590,
            "e_oms_32":       0.25191504362097994,
        },
        "perlink_tm": {
            "u_tm_s1":        0.5047303894,
            "u_tm_s2":       -0.0867069648,
            "u_tm_d12_21":   -0.2441244802,
            "u_tm_d23_32":    0.0525322096,
            "u_tm_d31_13":    0.3916818279,
            "e_tm_12":        0.05471297457421746,
            "e_tm_23":       -0.24024945781458512,
            "e_tm_31":        0.32702116609520854,
            "e_tm_13":       -0.22690058712393363,
            "e_tm_21":        0.39995712537476313,
            "e_tm_32":       -0.31454122110567050,
        },
    },
}


def fiducial_theta(
    schema: ParameterSchema,
    preset: str = "fiducial",
    overrides: dict[str, float] | None = None,
    fill_missing: float | None = None,
) -> np.ndarray:
    """Build a (theta_dim,) fiducial parameter vector against `schema`.

    - `preset` picks a named bundle of group-wise defaults from `_PRESETS`.
      Default `"fiducial"` matches stochastic's `FIDUCIAL_PARAMS`.
    - `overrides` maps individual parameter names to specific values and wins
      over preset values.
    - For parameters not covered by the preset or the overrides, falls back to
      `fill_missing` (if provided) or the midpoint of the parameter's prior
      bounds (default behaviour).

    For schemas that mix analytic AND spline noise groups (not currently
    standard), the preset's `inst_*_analytic` entries flow only into the
    analytic-amplitude params; spline coeffs that aren't named in the preset
    fall back to the prior midpoint (= 0 = LISA spec for the default
    ±ln(10) bounds).

    Raises KeyError if the preset is unknown.
    """
    if preset not in _PRESETS:
        raise KeyError(f"Unknown fiducial preset {preset!r}; known: {list(_PRESETS)}")

    group_defaults = _PRESETS[preset]
    overrides = overrides or {}
    theta = np.empty(schema.theta_dim, dtype=np.float32)

    for i, spec in enumerate(schema.specs):
        if spec.name in overrides:
            theta[i] = overrides[spec.name]
            continue
        group_vals = group_defaults.get(spec.group, {})
        if spec.name in group_vals:
            theta[i] = group_vals[spec.name]
            continue
        if fill_missing is not None:
            theta[i] = fill_missing
        else:
            theta[i] = 0.5 * (spec.low + spec.high)
    return theta


def hardcoded_obs_theta(
    schema: ParameterSchema,
    obs_idx: int,
    order: tuple[str, ...] | None = None,
) -> np.ndarray:
    """θ for the `obs_idx`-th hardcoded reference (`REFERENCE_PRESET_ORDER`).

    `order` overrides the preset order for one run (the writer passes
    `test_shards.presets`); `None` is `REFERENCE_PRESET_ORDER`.

    Raises IndexError if `obs_idx` is outside the order.
    """
    names = REFERENCE_PRESET_ORDER if order is None else tuple(order)
    if not (0 <= int(obs_idx) < len(names)):
        raise IndexError(
            f"hardcoded_obs_theta: obs_idx={obs_idx} outside the "
            f"{len(names)} hardcoded references ({names!r})"
        )
    return fiducial_theta(schema, preset=names[int(obs_idx)])


def prior_draw_obs_thetas(
    schema: ParameterSchema, n_draws: int, master_seed: int,
) -> np.ndarray:
    """`n_draws` thetas drawn from `sample_prior` with a seed derived from `master_seed`.

    Determinism contract: re-calling with the same `(schema, n_draws, master_seed)`
    returns byte-identical thetas. The seed offset (`_PRIOR_DRAW_SEED_OFFSET`)
    is pinned so this stream stays disjoint from the bootstrap / shard /
    test-shard RNG streams.

    Returns a `(n_draws, theta_dim)` float32 array.
    """
    from .priors import sample_prior

    n = max(0, int(n_draws))
    if n == 0:
        return np.empty((0, schema.theta_dim), dtype=np.float32)
    rng = np.random.default_rng(int(master_seed) + _PRIOR_DRAW_SEED_OFFSET)
    return sample_prior(schema, n, rng).astype(np.float32)


def list_presets() -> list[str]:
    return list(_PRESETS.keys())


def n_hardcoded_presets() -> int:
    """Number of hardcoded reference presets (= length of REFERENCE_PRESET_ORDER)."""
    return len(REFERENCE_PRESET_ORDER)


# ---------------------------------------------------------------------------
# Obs-array selector (shared by training probes + cli/diagnostics)
# ---------------------------------------------------------------------------

def obs_array_for_network(npz) -> np.ndarray:
    """The obs array `sample_posterior` wants, given an open obs `npz`.

    ONE definition, used by `training.probes.corner_snapshot_probe` and by
    `cli.diagnostics`, so the probe and the driver cannot disagree on the
    layout dispatch.

    - `x_raw` for the unsegmented layouts: XYZ obs files store it as
      `(n_cg, 3, 3)` complex128 (the eryn input format) and `sample_posterior`
      dispatches on dtype + shape. Casting it would be wrong twice over:
      float32 silently drops the imaginary part of the off-diagonals, and
      complex64 quantisation at LISA TDI magnitude ~1e-42 is ~1e-49, above the
      null eigenvalue of the rank-deficient low-frequency bins (~3e-51), which
      can flip the smallest eigenvalue negative.
    - `x` for the SEGMENTED layouts, where the obs file carries BOTH: the
      packed `(n_seg, 22, n_cg)` network input as `x` and the covariance the
      reference likelihood wants as `x_raw`. Handing `x_raw` to the network path
      there would mean re-implementing the device packer (whitener + 22 physics
      channels + z-score, in that order) inside the inference env, i.e. a second
      packing path free to drift from the writer's, so
      `_preprocess_x_obs_segmented` refuses it outright rather than guessing.
      That function also inverts the packer's z-score, because the segmented
      `x` is stored z-scored while scoresbibm z-scores `x_o` again.
    """
    layout = str(npz["data_layout"]) if "data_layout" in npz.files else ""
    key = "x" if (layout.endswith("_seg") and "x" in npz.files) else "x_raw"
    return np.asarray(npz[key])


# ---------------------------------------------------------------------------
# Reference-posterior loader (shared by training probes + cli/diagnostics)
# ---------------------------------------------------------------------------

def load_reference_posterior_samples(
    obs_idx: int,
    *,
    data_root=None,
    save_dir=None,
):
    """Best-effort loader for a cached reference posterior on obs `i`.

    Probes (in priority order) and returns `(samples, label)` of the first
    file found, or `None`. Both `data_root` and `save_dir` may be passed;
    either is allowed to be `None`.

      1. `<data_root>/reference/posterior_mcmc_obs<i>.npz`  ->  label `"MCMC"`
         (the eryn output of `offline_writer._run_eryn_reference` or
         `cli.reference_mcmc`).
      2. `<save_dir>/reference/posterior_mcmc_obs<i>.npz`   ->  label `"MCMC"`
         (a copy next to the training run).
      3. `<data_root>/reference/ns_obs<i>.npz`, then
         `<save_dir>/reference/ns_obs<i>.npz`               ->  label `"NS"`
         (legacy nested-sampling cache).

    For (1) and (2) the file follows the `PosteriorSamples` schema (the
    `theta` key carries the samples; a file without it is skipped). For (3)
    any of the historical keys (`samples` / `theta` / `posterior`) is accepted.

    Returned samples are `float32` for plotting/C2ST consumption.
    """
    from pathlib import Path

    candidates: list = []
    if data_root is not None:
        candidates.append(
            (Path(data_root) / "reference" / f"posterior_mcmc_obs{int(obs_idx)}.npz", "MCMC"),
        )
    if save_dir is not None:
        candidates.append(
            (Path(save_dir) / "reference" / f"posterior_mcmc_obs{int(obs_idx)}.npz", "MCMC"),
        )
    for p, label in candidates:
        if p.exists():
            with np.load(p, allow_pickle=False) as npz:
                if "theta" in npz.files:
                    return np.asarray(npz["theta"], dtype=np.float32), label
    # Legacy NS bundle: search both data_root/ and save_dir/ (symmetric with the
    # MCMC candidates above) so an `ns_obs<i>.npz` dropped next to the data is
    # found just like the sim-side eryn output.
    legacy_candidates = []
    if data_root is not None:
        legacy_candidates.append(Path(data_root) / "reference" / f"ns_obs{int(obs_idx)}.npz")
    if save_dir is not None:
        legacy_candidates.append(Path(save_dir) / "reference" / f"ns_obs{int(obs_idx)}.npz")
    for legacy in legacy_candidates:
        if legacy.exists():
            with np.load(legacy, allow_pickle=False) as npz:
                for key in ("samples", "theta", "posterior"):
                    if key in npz.files:
                        return np.asarray(npz[key], dtype=np.float32), "NS"
    return None

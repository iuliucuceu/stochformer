"""Shared CLI helpers: YAML loading and config materialisation."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    """Load a YAML config by path.

    If the path is relative and doesn't resolve from CWD, fall back to
    interpreting it relative to the repo root (derived from this file's
    location). This matters on SLURM compute nodes where CWD is the
    spool directory, not the repo root, so a bare relative config path
    would otherwise fail there.
    """
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        # common.py sits at simreturn/cli/common.py → repo root = parents[2].
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / p
        if candidate.exists():
            p = candidate
        else:
            raise FileNotFoundError(
                f"Config not found at {p} (CWD={Path.cwd()}) "
                f"or at {candidate} (REPO_ROOT={repo_root})"
            )
    return yaml.safe_load(p.read_text())


def materialise_schema(cfg: dict):
    """Build a ParameterSchema from a "schema" block in YAML.

    `noise.kind` (top-level YAML, default "spline") selects the noise
    parametrisation: spline coefficients (5+5 default) or a single linear
    amplitude per component (1+1; OMS fiducial 15, TM fiducial 3).

    `spline_bounds` and `analytic_noise_bounds` accept either a flat
    `{low, high}` (shared across OMS and TM) or a nested
    `{oms: {low, high}, tm: {low, high}}` for per-component priors; they
    pass straight through to `default_schema`.

    Accepted shapes:
        schema: default                # uses default_schema(noise_kind=...)
        schema:
            n_spline_oms: 5            # spline-only
            n_spline_tm: 5             # spline-only
            galactic_bounds:           # optional; overrides CR prior
                low_A: -44.0
                high_A: -41.0
                low_fr1: -3.5
                high_fr1: -2.0
                low_frk: -3.5
                high_frk: -2.0
            spline_bounds:             # spline-only; ±ln(10) by default
                low: -2.3              # shared form (applies to both)
                high:  2.3
                # OR per-component:
                # oms: {low: -2.3, high: 2.3}
                # tm:  {low: -1.0, high: 1.0}
            analytic_noise_bounds:     # analytic-only; OMS [0, 25], TM [0, 6] by default
                oms: {low: 5.0, high: 25.0}   # per-component form
                tm:  {low: 1.0, high: 6.0}
                # OR a flat {low, high} shared by both components

    Optional theta groups, documented at their blocks below: `mbhb_in_theta`,
    `glitch_in_theta` (+ `glitch_bounds`), `cosmo` / `cosmo_bounds`,
    `block_levels`, `per_link` (+ `per_link_sigma`, `per_link_gauge`,
    `per_link_tm_grouping`).
    """
    from ..core.parameters import (
        ParameterSchema,
        cosmo_group,
        default_schema,
        glitch_group,
        with_block_level_group,
        with_cosmo_group,
        with_glitch_group,
    )

    noise_kind = cfg.get("noise", {}).get("kind", "spline")
    s = cfg.get("schema", "default")
    if s == "default" or s is None:
        return default_schema(noise_kind=noise_kind)
    if isinstance(s, dict):
        galactic_bounds = s.get("galactic_bounds")
        spline_bounds = s.get("spline_bounds")
        analytic_noise_bounds = s.get("analytic_noise_bounds")
        schema = default_schema(
            noise_kind=noise_kind,
            n_spline_oms=int(s.get("n_spline_oms", 5)),
            n_spline_tm=int(s.get("n_spline_tm", 5)),
            galactic_bounds=(dict(galactic_bounds) if galactic_bounds else None),
            spline_bounds=(dict(spline_bounds) if spline_bounds else None),
            analytic_noise_bounds=(
                dict(analytic_noise_bounds) if analytic_noise_bounds else None
            ),
        )
        # Opt-in EXPLICIT-MBHB group (3 params: log10_Mc, log10_DL, u_merger).
        # Mirrors the glitch block below. The mass box is DERIVED from the MBHB
        # duration cap, so it is read from the `mbhb.prior` block rather than
        # duplicated in `schema:`; a hard-coded override there would silently
        # disagree with what the injector actually samples.
        if bool(s.get("mbhb_in_theta", False)):
            from ..simulator.mbhb import MBHBPriors as _MBHBPriors
            from .. core.parameters import mbhb_group as _mbhb_group
            from ..core.parameters import with_mbhb_group as _with_mbhb_group

            _mp = _MBHBPriors.from_dict(cfg.get("mbhb", {}).get("prior", {}))
            _pri = _mp.resolved()
            _mc = _pri["log10_Mc"]
            _dl = _pri["log10_DL"]
            schema = _with_mbhb_group(schema, _mbhb_group(
                log10_mc_low=float(_mc.fixed if _mc.is_fixed else _mc.low),
                log10_mc_high=float(_mc.fixed if _mc.is_fixed else _mc.high),
                log10_dl_low=float(_dl.fixed if _dl.is_fixed else _dl.low),
                log10_dl_high=float(_dl.fixed if _dl.is_fixed else _dl.high),
            ))

        # Opt-in EXPLICIT-glitch group: adds the 2 glitch params to theta ONLY
        # when `glitch_in_theta: true`; by default glitches stay simulator-only
        # (implicitly marginalised).
        gl_bounds = s.get("glitch_bounds")
        if bool(s.get("glitch_in_theta", False)):
            schema = with_glitch_group(schema, glitch_group(**dict(gl_bounds or {})))
        elif gl_bounds:
            raise ValueError(
                "schema.glitch_bounds is set but schema.glitch_in_theta is not true: "
                "this would silently NOT add the glitch group to theta. Set "
                "glitch_in_theta: true to run the explicit-glitch (theta=15) case, "
                "or remove glitch_bounds for the default marginalisation run."
            )
        # Opt-in cosmo group: `cosmo: true` or `cosmo_bounds: {...}`.
        cosmo_bounds = s.get("cosmo_bounds")
        if bool(s.get("cosmo", False)) or cosmo_bounds:
            schema = with_cosmo_group(schema, cosmo_group(**dict(cosmo_bounds or {})))
        # Opt-in per-block noise-LEVEL deviations. Explicit
        # `schema.block_levels: true`, with the count and width read from the
        # `segments:` block so n_block cannot disagree between the two.
        if bool(s.get("block_levels", False)):
            seg_block = cfg.get("segments") or {}
            n_block = int(seg_block.get("n_block", 1))
            if n_block < 2:
                raise ValueError(
                    "schema.block_levels is true but segments.n_block "
                    f"= {n_block}: there is nothing to deviate between. Set "
                    "segments.n_block >= 2 or drop schema.block_levels."
                )
            schema = with_block_level_group(
                schema,
                n_block=n_block,
                sigma=float(seg_block.get("sigma_block_level", 0.2)),
            )
        ################################################################
        ################################################################
        ###  PER-LINK NOISE                                          ###
        ###                                                          ###
        ###  `schema.per_link` selects between the two unequal-link  ###
        ###  models of arXiv:2303.15929, or disables both:           ###
        ###                                                          ###
        ###    false | null      equal links (default, unchanged)    ###
        ###    "analytic"        MODEL A: 12 per-link amplitudes,    ###
        ###                      fixed analytic shapes, no spline.   ###
        ###                      Requires noise.kind == "analytic".  ###
        ###    "spline_offsets"  MODEL B: the shared spline plus 12  ###
        ###                      per-link log-level offsets.         ###
        ###                      Requires noise.kind == "spline".    ###
        ###                                                          ###
        ###  `schema.per_link_sigma` overrides the prior width; the  ###
        ###  defaults live in core/parameters.py so retuning is a    ###
        ###  one-line edit there. 0.0 drops the group (all per-link  ###
        ###  deviations pinned to zero, theta shrinks accordingly).  ###
        ###                                                          ###
        ###  Applied LAST so the schema without per-link noise is    ###
        ###  an exact PREFIX of the extended one: every other        ###
        ###  parameter keeps its theta index.                        ###
        ################################################################
        ################################################################
        ################################################################
        ###  GAUGE AND TM ARM RESTRICTION                            ###
        ###                                                          ###
        ###    schema.per_link_gauge:        none | sum_zero         ###
        ###    schema.per_link_tm_grouping:  link | arm              ###
        ###                                                          ###
        ###  Both default to the ungauged per-link model (`none`,    ###
        ###  `link`).                                                ###
        ###  `sum_zero` swaps MODEL B's six offsets per component    ###
        ###  for five orthonormal sum-zero contrasts, removing the   ###
        ###  exactly-flat offset/knot direction; `arm` additionally  ###
        ###  keeps only TM's two arm-MEAN contrasts in theta and     ###
        ###  hands the three arm-ANTISYMMETRIC ones to the           ###
        ###  simulator as per-sample latents. See the GAUGED PER-    ###
        ###  LINK NOISE banner in core/parameters.py for the         ###
        ###  details.                                                ###
        ################################################################
        per_link = s.get("per_link", False)
        per_link_sigma = s.get("per_link_sigma")
        per_link_gauge = str(s.get("per_link_gauge", "none"))
        per_link_tm_grouping = str(s.get("per_link_tm_grouping", "link"))
        if per_link is False or per_link is None:
            if per_link_gauge != "none" or per_link_tm_grouping != "link":
                raise ValueError(
                    "schema.per_link_gauge / per_link_tm_grouping are set but "
                    "schema.per_link is not enabled: they would be silently "
                    "ignored. Set per_link: spline_offsets, or remove them."
                )
            if per_link_sigma is not None:
                raise ValueError(
                    "schema.per_link_sigma is set but schema.per_link is not "
                    "enabled: this would silently NOT add the per-link group "
                    "to theta. Set per_link: analytic | spline_offsets, or "
                    "remove per_link_sigma."
                )
        else:
            from ..core.parameters import with_perlink_group

            per_link = str(per_link)
            if per_link not in ("analytic", "spline_offsets"):
                raise ValueError(
                    f"schema.per_link must be one of 'analytic' (Model A, "
                    f"Muratore 12-parameter), 'spline_offsets' (Model B, "
                    f"shared spline + 12 offsets) or false; got {per_link!r}."
                )
            expected_noise_kind = "analytic" if per_link == "analytic" else "spline"
            if noise_kind != expected_noise_kind:
                raise ValueError(
                    f"schema.per_link={per_link!r} requires "
                    f"noise.kind={expected_noise_kind!r}, but noise.kind is "
                    f"{noise_kind!r}. Model A replaces the analytic amplitudes "
                    "with 12 per-link ones; Model B adds 12 offsets to the "
                    "shared spline. They are not interchangeable."
                )
            if per_link == "analytic":
                # Model A supersedes the single amplitude per component: keeping
                # both would make `a_<comp>` exactly degenerate with the mean of
                # the six `a_<comp>_<mosa>`.
                dropped = {"inst_oms_analytic", "inst_tm_analytic"}
                schema = ParameterSchema(
                    specs=tuple(sp for sp in schema.specs if sp.group not in dropped)
                )
            schema = with_perlink_group(
                schema,
                kind=per_link,
                sigma=(None if per_link_sigma is None else float(per_link_sigma)),
                gauge=per_link_gauge,
                tm_grouping=per_link_tm_grouping,
            )
        ################################################################
        ###  END PER-LINK NOISE                                      ###
        ################################################################
        return schema
    raise ValueError(f"Unsupported schema spec {s!r}")


def _resolve_knots(noise_cfg: dict, freq) -> dict:
    """Resolve the `knots_hz` / `knots_hz_oms` / `knots_hz_tm` NoiseConfig kwargs.

    Three mutually exclusive spellings, in precedence order:

      1. explicit `knots_hz_oms` / `knots_hz_tm` (per component), and/or the
         legacy shared `knots_hz`;
      2. `knot_placement: {warp_p: 1.4}`: derive the interior knots from the
         log-warp `f_i = f_min (f_max/f_min)^{u_i^p}` over the MODEL grid's band.
         Accepts an optional per-component `oms: {warp_p: ...}` /
         `tm: {warp_p: ...}` override;
      3. nothing: backgrounds places `n_coeffs - 2` log-uniform interior knots.

    The band the warp runs over is the FINE grid's first and last frequency,
    because that is what backgrounds pins the two edge knots to
    (`SplineNoiseModel.x_min/x_max = log(freq[0]/freq[-1])`). Deriving it from
    `freq.f_min/f_max` instead would put the edge knots in the wrong place on
    the segmented grid, whose Fourier band ends at `floor(f_max·T)/T`.
    """
    from ..core.parameters import warped_log_knots_hz

    explicit = {
        "knots_hz": (
            tuple(float(x) for x in noise_cfg["knots_hz"])
            if noise_cfg.get("knots_hz") is not None else None
        ),
        "knots_hz_oms": (
            tuple(float(x) for x in noise_cfg["knots_hz_oms"])
            if noise_cfg.get("knots_hz_oms") is not None else None
        ),
        "knots_hz_tm": (
            tuple(float(x) for x in noise_cfg["knots_hz_tm"])
            if noise_cfg.get("knots_hz_tm") is not None else None
        ),
    }
    placement = noise_cfg.get("knot_placement")
    if placement is None:
        return explicit
    if any(v is not None for v in explicit.values()):
        raise ValueError(
            "noise.knot_placement cannot be combined with explicit knots_hz / "
            "knots_hz_oms / knots_hz_tm — pick one source of truth."
        )
    if not isinstance(placement, dict):
        raise ValueError(f"noise.knot_placement must be a mapping; got {placement!r}")

    fine = freq.fine_freqs()
    f_lo, f_hi = float(fine[0]), float(fine[-1])
    n_coeffs = int(noise_cfg.get("n_coeffs", 5))
    shared_p = float(placement.get("warp_p", 1.0))
    out: dict = {"knots_hz": None}
    for comp in ("oms", "tm"):
        sub = placement.get(comp) or {}
        p = float(sub.get("warp_p", shared_p))
        out[f"knots_hz_{comp}"] = warped_log_knots_hz(f_lo, f_hi, n_coeffs, p)
    return out


def materialise_metadata(cfg: dict):
    """Build a SimulationMetadata from a YAML blob."""
    from ..core.metadata import (
        CosmoConfig,
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
    MBHBConfig,
        NoiseConfig,
        OrbitsConfig,
        PreprocessingConfig,
        ReferenceConfig,
        SegmentConfig,
        SimulationMetadata,
    )

    schema = materialise_schema(cfg)
    freq_cfg = cfg.get("freq", {})
    nf_raw = freq_cfg.get("n_fine")
    freq = FreqGrid(
        f_min=float(freq_cfg.get("f_min", 1e-4)),
        f_max=float(freq_cfg.get("f_max", 2.8e-2)),
        t_obs_seconds=float(freq_cfg.get("t_obs_seconds", 3.15576e7)),
        n_fine=None if nf_raw is None else int(nf_raw),
        n_cg=int(freq_cfg.get("n_cg", 400)),
        cg_scheme=freq_cfg.get("cg_scheme", "log"),
    )
    segments = SegmentConfig.from_dict(cfg.get("segments", {}))
    noise_cfg = cfg.get("noise", {})
    nm = NoiseConfig(
        kind=noise_cfg.get("kind", "spline"),
        n_coeffs=int(noise_cfg.get("n_coeffs", 5)),
        fixed_knots=bool(noise_cfg.get("fixed_knots", True)),
        spline_type=noise_cfg.get("spline_type", "akima"),
        **_resolve_knots(noise_cfg, freq),
    )
    if nm.kind == "spline":
        for comp in ("oms", "tm"):
            n_from_schema = len(schema.indices_of_group(f"inst_{comp}_spline"))
            if n_from_schema and n_from_schema != nm.n_coeffs:
                raise ValueError(
                    f"noise.n_coeffs={nm.n_coeffs} disagrees with the schema's "
                    f"n_spline_{comp}={n_from_schema}. backgrounds' SplineNoiseModel "
                    "expects exactly n_coeffs amplitudes, so a mismatch silently "
                    "mis-slices theta."
                )
    gal_cfg = cfg.get("galaxy", {})
    gm = GalaxyConfig(
        kind=gal_cfg.get("kind", "cornish_robson"),
        tobs_yrs=float(gal_cfg.get("tobs_yrs", 1.0)),
        snr_thresh=float(gal_cfg.get("snr_thresh", 7.0)),
        alpha=float(gal_cfg.get("alpha", 1.56)),
        fr2=float(gal_cfg.get("fr2", 6.7e-4)),
    )
    cosmo_cfg = cfg.get("cosmo", {})
    cosmo = CosmoConfig(
        kind=cosmo_cfg.get("kind", "power_law"),
        f_ref=float(cosmo_cfg.get("f_ref", 1.0e-3)),
    )
    # DELEGATED to `GlitchConfig.from_dict`, like `mbhb` and `preprocessing`
    # below: re-listing a dataclass's fields here silently drops every key added
    # to it later.
    gl = GlitchConfig.from_dict(cfg.get("glitch", {}) or {})
    # DELEGATED to `MBHBConfig.from_dict` for the same reason: a new mbhb key must
    # reach metadata without a second edit in this file.
    mbhb = MBHBConfig.from_dict(cfg.get("mbhb", {}))
    orbits_cfg = cfg.get("orbits", {})
    orbits = OrbitsConfig(
        kind=orbits_cfg.get("kind", "keplerian"),
        duration_years=float(orbits_cfg.get("duration_years", 1.5)),
        dt_seconds=float(orbits_cfg.get("dt_seconds", 8640.0)),
        T_arm_override_seconds=(
            None if orbits_cfg.get("T_arm_override_seconds") is None
            else float(orbits_cfg["T_arm_override_seconds"])
        ),
    )
    # DELEGATED to `PreprocessingConfig.from_dict` for the same reason (the
    # writer reads metadata, not the YAML, so a dropped key is silently ignored).
    # `from_dict` also validates `zscore_kind`.
    pp = PreprocessingConfig.from_dict(cfg.get("preprocessing", {}))

    # Reference (eryn/dynesty) MCMC likelihood selector. Config-facing names
    # (background / background_with_glitch / background_with_glitch_marginalized);
    # see ReferenceConfig. Default "background" is the central Wishart
    # reference. Validated by ReferenceConfig.from_dict.
    reference = ReferenceConfig.from_dict(cfg.get("reference", {}))

    # Simulator-side knob: which hot path to use. Accept either the nested
    # `simulator: { draw_method: ... }` form (the canonical spelling) or a
    # top-level `simulator_draw_method:` shortcut, not both.
    sim_cfg = cfg.get("simulator", {})
    if "simulator_draw_method" in cfg and "draw_method" in sim_cfg:
        raise ValueError(
            "Specify either top-level `simulator_draw_method:` or "
            "nested `simulator: { draw_method: ... }`, not both."
        )
    draw_method = sim_cfg.get(
        "draw_method",
        cfg.get("simulator_draw_method", "fine_cholesky_coarse_grain"),
    )

    # Consistency: the explicit-glitch theta-driven sim path needs BOTH the
    # schema glitch group AND glitch.in_theta; a mismatch is a config error
    # (the writer would build glitch-from-theta but theta lacks the group, or
    # theta carries unfed glitch params). Keep them in lockstep.
    has_glitch_group = "glitch" in schema.groups
    if has_glitch_group != bool(gl.in_theta):
        raise ValueError(
            f"glitch config inconsistent: schema has glitch group={has_glitch_group} "
            f"but glitch.in_theta={gl.in_theta}. For the explicit-glitch (theta=15) "
            "run set BOTH (schema.glitch_in_theta: true AND glitch.in_theta: true); "
            "for the default marginalisation run set NEITHER."
        )

    # Segmented run: the schema must carry the per-block level group iff the
    # config asks for >1 block, exactly as the glitch group / glitch.in_theta
    # pair above. Silence here would mean a 5-block simulator feeding a theta
    # with nowhere to put the block levels.
    from ..core.parameters import BLOCK_LEVEL_GROUP

    has_block_group = any(
        g.startswith(f"{BLOCK_LEVEL_GROUP}_") for g in schema.groups
    )
    ####################################################################
    ###  BLOCK LEVELS (prior zeroing)                                ###
    ###  `segments.sigma_block_level: 0.0` configures a segmented    ###
    ###  run with every block at the same noise level                ###
    ###  (`with_block_level_group` drops the group). The error       ###
    ###  below is for a non-zero width whose group was never         ###
    ###  requested, which is the real config mistake.                ###
    ####################################################################
    _sigma_block = float((cfg.get("segments") or {}).get("sigma_block_level", 0.2))
    if segments.enabled and not has_block_group and _sigma_block != 0.0:
        raise ValueError(
            f"segments.n_seg={segments.n_seg} (n_block={segments.n_block}) but the "
            "schema has no block-level group. Set `schema.block_levels: true` "
            "(the per-block noise levels are inference parameters, not sim-only "
            "nuisances), or set `segments.sigma_block_level: 0.0` to pin every "
            "block to the same level, or drop the `segments:` block."
        )
    if has_block_group and not segments.enabled:
        raise ValueError(
            "schema.block_levels added per-block level parameters but "
            f"segments.n_seg={segments.n_seg}: nothing would ever vary them."
        )
    # `glitch.clean_fraction` is consumed by the SEGMENTED glitch sampler only.
    # On the stationary path P(>=1) is set by the rate itself, and the knob would
    # be parsed and silently ignored, which is worse than refusing it.
    if float(gl.clean_fraction) > 0.0 and not segments.enabled:
        raise ValueError(
            f"glitch.clean_fraction={gl.clean_fraction} is a segmented-run knob "
            "(records with no glitch in any chunk); this config has no segments. "
            "Set the per-record glitch occupancy with glitch.rate_hz instead."
        )

    metadata = SimulationMetadata(
        schema=schema, freq=freq,
        channels=cfg.get("channels", "X"),
        tdi_gen=cfg.get("tdi_gen", "2.0"),
        t0_seconds=float(cfg.get("t0_seconds", 0.0)),
        noise=nm, galaxy=gm, cosmo=cosmo, glitch=gl, mbhb=mbhb, orbits=orbits,
        preprocessing=pp,
        reference=reference, segments=segments,
        simulator_draw_method=draw_method,
    )
    metadata.validate_segments()
    metadata.validate_mbhb()
    return metadata

# Configuration keys

Every key the two configs accept, with its default and what it does. The keys and defaults
are read from the parsers; nothing here is a recommendation. Two YAML files drive a run:

- the **sim config**, read by `python -m simreturn.cli.simulate` (backgrounds env) and by
  `python -m simreturn.cli.reference_mcmc` (its `run_id`, `data_root` and `eryn` keys);
- the **train config**, read by `python -m simreturn.cli.train` (simformer env).

`tests/fixtures/configs/quickstart_sim.yaml` and `quickstart_train.yaml` are small working
examples. A key left out takes its default; "unset" means the key is absent or `null`, and
the meaning says what that does. A meaning that starts with `deprecated:` selects code listed
in `DEPRECATED.md`; `alias of X:` is an older spelling that still works.

## Contents

- Sim config
  - [Run](#sim-run)
  - [`schema`](#sim-schema)
  - [`schema.galactic_bounds`](#sim-schemagalactic_bounds)
  - [`schema.cosmo_bounds`](#sim-schemacosmo_bounds)
  - [`schema.glitch_bounds`](#sim-schemaglitch_bounds)
  - [`freq`](#sim-freq)
  - [`segments`](#sim-segments)
  - [`noise`](#sim-noise)
  - [`noise.knot_placement`](#sim-noiseknot_placement)
  - [`galaxy`](#sim-galaxy)
  - [`cosmo`](#sim-cosmo)
  - [`orbits`](#sim-orbits)
  - [`simulator`](#sim-simulator)
  - [`preprocessing`](#sim-preprocessing)
  - [`reference`](#sim-reference)
  - [`glitch`](#sim-glitch)
  - [`glitch.params`](#sim-glitchparams)
  - [`glitch.params.prior`](#sim-glitchparamsprior)
  - [`mbhb`](#sim-mbhb)
  - [`mbhb.prior`](#sim-mbhbprior)
  - [`mbhb.snr_target`](#sim-mbhbsnr_target)
  - [`logging`](#sim-logging)
  - [`contractions`](#sim-contractions)
  - [`checks`](#sim-checks)
  - [`checks.whitened_gaussianity`](#sim-checkswhitened_gaussianity)
  - [`checks.zscore_convergence`](#sim-checkszscore_convergence)
  - [`checks.thresholds`](#sim-checksthresholds)
  - [`test_shards`](#sim-test_shards)
  - [`test_shards.designed` entries](#sim-test_shardsdesigned)
  - [`eryn`](#sim-eryn)
  - [`online`](#sim-online)
  - [`online.pack_integrity`](#sim-onlinepack_integrity)
- Train config
  - [Run](#train-run)
  - [`training`](#train-training)
  - [`training.conditioning_kwargs`](#train-trainingconditioning_kwargs)
  - [`training.sampler`](#train-trainingsampler)
  - [`training.validation`](#train-trainingvalidation)
  - [`training.stopping`](#train-trainingstopping)
  - [`training.tarp`](#train-trainingtarp)
  - [`training.posterior_stop`](#train-trainingposterior_stop)
  - [`training.posterior_monitor`](#train-trainingposterior_monitor)
  - [`training.resume`](#train-trainingresume)
  - [`training.online`](#train-trainingonline)
  - [`training.gaps`](#train-traininggaps)
  - [`training.logging`](#train-traininglogging)
  - [`training.embedder_kwargs` (FreqSeriesEmbedder)](#train-trainingembedder_kwargs)
  - [`training.probes`](#train-trainingprobes)
  - [`training.probes.score_residual_by_t_bucket`](#train-trainingprobesscore_residual_by_t_bucket)
  - [`training.probes.score_magnitude`](#train-trainingprobesscore_magnitude)
  - [`training.probes.mini_sbc`](#train-trainingprobesmini_sbc)
  - [`training.probes.mini_tarp`](#train-trainingprobesmini_tarp)
  - [`training.probes.corner_snapshot`](#train-trainingprobescorner_snapshot)
  - [`training.diagnostics`](#train-trainingdiagnostics)
  - [`training.diagnostics.sbc`](#train-trainingdiagnosticssbc)
  - [`training.diagnostics.tarp`](#train-trainingdiagnosticstarp)
  - [`training.diagnostics.c2st`](#train-trainingdiagnosticsc2st)
  - [`training.diagnostics.corners`](#train-trainingdiagnosticscorners)
  - [`training.diagnostics.divergences`](#train-trainingdiagnosticsdivergences)
  - [`training.diagnostics.lc2st`](#train-trainingdiagnosticslc2st)
  - [`training.diagnostics.segment_count_panel`](#train-trainingdiagnosticssegment_count_panel)
  - [`training.diagnostics.glitch_multiplicity_panel`](#train-trainingdiagnosticsglitch_multiplicity_panel)

## Sim config

### sim run

**Run.** Top-level keys of the sim YAML (`python -m simreturn.cli.simulate --config <sim.yaml>`, backgrounds env).

| key | default | meaning |
|---|---|---|
| `channels` | `X` | TDI channels: `X` or `A` (one channel), `XYZ` or `AET` (the 3x3 spectral matrix). |
| `data_root` | `./runs/<run_id>` | Output directory: `metadata.json`, the z-score and reference sidecars, `shards/<split>/`, and the test shards and reference observations when enabled. |
| `max_pending_shards` | `32` | alias of `online.max_pending_train`: the legacy spelling, used when that key is unset. |
| `n_samples` | required | Number of (theta, x) pairs written under `shards/<split>/` (offline runs; ignored by the online producer). |
| `run_id` | required | Run name, used in banners and as the default `data_root`. |
| `seed` | `0` | Master RNG seed; a given (seed, n_samples, shard_size) is deterministic. |
| `shard_size` | `256` | Samples per shard file; usually the trainer's `batch_size`. |
| `sim_chunk_size` | unset | Simulator batch per JIT call; must divide `shard_size`. Unset: `shard_size`. |
| `simulator_draw_method` | `fine_cholesky_coarse_grain` | alias of `simulator.draw_method`: top-level shortcut; setting both is an error. |
| `split` | `train` | Shard sub-directory: `train`, `val` or `test`. |
| `t0_seconds` | `0.0` | Mission epoch of the record start, in seconds. |
| `tdi_gen` | `"2.0"` | TDI generation, `"1.5"` or `"2.0"` (quote it). |

### sim schema

**`schema`.** The parameter vector theta and its prior box. `schema: default` (or omitting the block) gives the default schema for `noise.kind`.

| key | default | meaning |
|---|---|---|
| `analytic_noise_bounds` | unset | Prior of the analytic noise amplitudes `a_oms`, `a_tm`: `{low, high}` shared, or per component. Unset: OMS [0, 25], TM [0, 6]. |
| `block_levels` | `false` | Add one noise-level deviation per noise block (needs `segments.n_block >= 2`; width `segments.sigma_block_level`). |
| `cosmo` | `false` | Add the power-law SGWB group (`log10_omega_cosmo`, `n_t_cosmo`) to theta. |
| `glitch_in_theta` | `false` | Add the explicit glitch group (`log_dv`, `log_beta`) to theta; requires `glitch.in_theta: true`. Off: glitches are marginalised. |
| `mbhb_in_theta` | `false` | Add the explicit MBHB group (`log10_Mc`, `log10_DL`, `u_merger`) to theta; its box comes from `mbhb.prior`. |
| `n_spline_oms` | `5` | Spline knots of the OMS noise component (`noise.kind: spline`); must equal `noise.n_coeffs`. |
| `n_spline_tm` | `5` | Spline knots of the test-mass noise component (`noise.kind: spline`); must equal `noise.n_coeffs`. |
| `per_link` | `false` | Unequal-link noise: `false` (equal links), `analytic` (12 per-link amplitudes, needs `noise.kind: analytic`) or `spline_offsets` (shared spline plus 12 per-link log offsets, needs `noise.kind: spline`). |
| `per_link_gauge` | `none` | `none` or `sum_zero` (`spline_offsets` only): replace each component's six offsets by five sum-zero contrasts. |
| `per_link_sigma` | unset | Prior width of the per-link group (relative amplitude for `analytic`, natural-log PSD for `spline_offsets`); 0.0 drops the group. Unset: the model's default. |
| `per_link_tm_grouping` | `link` | `link` or `arm`: with `arm`, theta keeps only the test-mass arm-mean contrasts and the simulator draws the arm-antisymmetric ones. |
| `spline_bounds` | unset | Prior of the spline log-deviation coefficients: `{low, high}` shared, or `{oms: {low, high}, tm: {low, high}}`. Unset: plus or minus ln(10). |

### sim schema.galactic_bounds

**`schema.galactic_bounds`.** Uniform prior box of the three Cornish-Robson galactic parameters (log10 amplitude, log10 break and knee frequencies in Hz).

| key | default | meaning |
|---|---|---|
| `high_A` | `-41.0` | Upper bound of `log_Agal`. |
| `high_fr1` | `-2.0` | Upper bound of `log_fr1` (log10 Hz). |
| `high_frk` | `-2.0` | Upper bound of `log_frk` (log10 Hz). |
| `low_A` | `-44.0` | Lower bound of `log_Agal`. |
| `low_fr1` | `-3.5` | Lower bound of `log_fr1` (log10 Hz). |
| `low_frk` | `-3.5` | Lower bound of `log_frk` (log10 Hz). |

### sim schema.cosmo_bounds

**`schema.cosmo_bounds`.** Uniform prior box of the power-law SGWB group, read when `schema.cosmo` is true or this block is given.

| key | default | meaning |
|---|---|---|
| `log10_omega_high` | `-8.0` | Upper bound of `log10_omega_cosmo`. |
| `log10_omega_low` | `-13.0` | Lower bound of `log10_omega_cosmo` (Omega_GW at `cosmo.f_ref`). |
| `nt_high` | `4.0` | Upper bound of the spectral tilt `n_t_cosmo`. |
| `nt_low` | `-4.0` | Lower bound of the spectral tilt `n_t_cosmo`. |

### sim schema.glitch_bounds

**`schema.glitch_bounds`.** Uniform prior box of the explicit glitch group; only with `schema.glitch_in_theta: true`.

| key | default | meaning |
|---|---|---|
| `log_beta_high` | `5.0` | Upper bound of `log_beta`. |
| `log_beta_low` | `0.0` | Lower bound of `log_beta` (log10 of the shapelet decay time in seconds). |
| `log_dv_high` | `-24.0` | Upper bound of `log_dv`. |
| `log_dv_low` | `-32.0` | Lower bound of `log_dv` (natural log of the shapelet amplitude). |

### sim freq

**`freq`.** The frequency grid: the band, the observation (or chunk) length and the coarse grid the data live on.

| key | default | meaning |
|---|---|---|
| `cg_scheme` | `log` | Coarse-grid spacing: `log`, `linear`, or `hybrid_fourier` (the chunk's Fourier grid, single bins at low frequency; required on segmented runs). |
| `f_max` | `0.028` | Upper edge of the band, Hz. |
| `f_min` | `0.0001` | Lower edge of the band, Hz. |
| `n_cg` | `400` | Number of coarse-grid bins the data are averaged onto. |
| `n_fine` | unset | Override of the fine-grid size. Unset: every physical Fourier bin; refused with `hybrid_fourier`. |
| `t_obs_seconds` | `31557600.0` | Observation length in seconds (the chunk length on a segmented run); sets the Fourier resolution 1/T. |

### sim segments

**`segments`.** Chunk and noise-block structure of a nonstationary (segmented) run. The defaults are the stationary single-segment case.

| key | default | meaning |
|---|---|---|
| `n_block` | `1` | Number of constant-noise-level blocks; must divide `n_seg`. |
| `n_seg` | `1` | Number of chunks (one data token each); the record is `n_seg * freq.t_obs_seconds` long. |
| `sigma_block_level` | `0.2` | Prior sd of the per-block log-level deviations (natural-log PSD; 0.2 = 20% in PSD); 0.0 pins every block to one level. |
| `t_chunk_seconds` | unset | Optional cross-check of the chunk length; must equal `freq.t_obs_seconds`. |

### sim noise

**`noise`.** Instrument noise model (OMS and test-mass components).

| key | default | meaning |
|---|---|---|
| `fixed_knots` | `true` | Keep the knot frequencies fixed (`spline` only). |
| `kind` | `spline` | `spline` (log-PSD deviation knots per component) or `analytic` (one linear amplitude per component, `a_oms` and `a_tm`). |
| `knots_hz` | unset | Explicit interior knot frequencies (Hz) for both components. Unset: log-uniform. |
| `knots_hz_oms` | unset | Explicit interior knots for the OMS component; overrides `knots_hz`. |
| `knots_hz_tm` | unset | Explicit interior knots for the test-mass component; overrides `knots_hz`. |
| `n_coeffs` | `5` | Spline coefficients per component (`spline` only). |
| `spline_type` | `akima` | Interpolant through the knots (`spline` only), e.g. `akima`. |

### sim noise.knot_placement

**`noise.knot_placement`.** Warped placement of the spline knots over the model band; exclusive with explicit `knots_hz*`. Also accepts per-component `oms: {warp_p: ...}` and `tm: {warp_p: ...}`.

| key | default | meaning |
|---|---|---|
| `warp_p` | `1.0` | Knot warp exponent p in `f_i = f_min (f_max/f_min)^(u_i^p)`; 1.0 is log-uniform, p > 1 moves knots to low frequency. |

### sim galaxy

**`galaxy`.** Galactic foreground model; its shape parameters here stay fixed during inference.

| key | default | meaning |
|---|---|---|
| `alpha` | `1.56` | Exponential-cutoff exponent of the Cornish-Robson shape. |
| `fr2` | `0.00067` | Width of the tanh taper (Hz). |
| `kind` | `cornish_robson` | Galactic model; only `cornish_robson`. |
| `snr_thresh` | `7.0` | Resolvable-source SNR threshold of the galaxy model. |
| `tobs_yrs` | `1.0` | Mission duration (years) the confusion level is computed for. |

### sim cosmo

**`cosmo`.** Cosmological SGWB model, used when the schema carries the cosmo group.

| key | default | meaning |
|---|---|---|
| `f_ref` | `0.001` | Pivot frequency (Hz) of the power law. |
| `kind` | `power_law` | SGWB spectral model; only `power_law`, Omega_GW(f) = 10^log10_omega (f / f_ref)^n_t. |

### sim orbits

**`orbits`.** LISA orbits; the orbit file is generated into the run directory when missing.

| key | default | meaning |
|---|---|---|
| `dt_seconds` | `8640.0` | Time step of the generated orbit file. |
| `duration_years` | `1.5` | Length of the generated orbit file. |
| `kind` | `keplerian` | `keplerian` (unequal arms), `equal_arm`, or `esa_trailing` (the ESA file that `SIMRETURN_ESA_ORBITS` points at). |
| `T_arm_override_seconds` | unset | Pin the arm light-travel time (tests). |

### sim simulator

**`simulator`.** Simulator hot path.

| key | default | meaning |
|---|---|---|
| `draw_method` | `fine_cholesky_coarse_grain` | `fine_cholesky_coarse_grain` (fine-grid draw, then coarse-grained; needed for glitches and MBHBs), `segmented_fine_cholesky` (segmented runs), or deprecated: `direct_coarse_wishart`. |

### sim preprocessing

**`preprocessing`.** What the writer applies before saving: parameter normalisation, whitening, cross-channel representation and z-scoring. The trainer and the sampler invert the same transforms from the sidecars.

| key | default | meaning |
|---|---|---|
| `coherence_diag_floor` | `1.0e-06` | Relative floor on the diagonals the coherence divides by. |
| `cross_channel_repr` | `linear` | Off-diagonal representation of the 3-channel matrix: `linear` or `coherence` (normalised by the diagonals). |
| `n_bootstrap` | `2048` | Simulations in the bootstrap pass that fits the z-score statistics. |
| `normalize_by_ref_psd` | `true` | Single-channel runs: subtract the reference log PSD from x. |
| `normalize_params` | `true` | Map theta to [-1, 1] with the prior box before z-scoring. |
| `store_amplitudes` | `false` | Segmented runs: also store the fine-grid amplitudes (the `amplitude6_xyz_seg` layout). |
| `whitening_components` | `[noise]` | Components in the reference covariance the matrix is whitened by; must include `noise`, may add `galaxy` and `cosmo`. |
| `whitening_factorisation` | `cholesky` | `cholesky` or `diagonal` factor of the reference covariance. |
| `whitening_values` | unset | Parameter values of the whitening reference per component, e.g. `{noise: {a_oms: 15.0}, galaxy: {log_A: -42.5}}`. Unset: the fiducials. |
| `z_score_data` | `true` | Z-score every token with statistics from the bootstrap pass (`zscore_stats.npz`). |
| `zscore_kind` | `moment` | `moment` (mean, std) or `robust` (median, 1.4826 MAD; for runs with rare bright glitches or MBHBs). |
| `zscore_min_std` | `0.01` | Floor on the fitted z-score scale. |

### sim reference

**`reference`.** Which likelihood the reference (eryn / dynesty) posterior assumes.

| key | default | meaning |
|---|---|---|
| `blocks` | unset | Partition of the channel axis into independent likelihood blocks, e.g. `[[0]]` for A alone. Unset: all channels jointly. |
| `glitch_mode` | `exact` | Method for `background_with_glitch`: `exact`, `series` or `central_augmented`. |
| `likelihood` | `background` | `background` (central Wishart), `background_with_glitch` (explicit glitch, non-central Wishart) or `background_with_glitch_marginalized` (glitch integrated out). |

### sim glitch

**`glitch`.** Glitch injection. By default glitches are a simulator feature the network marginalises; `in_theta` (with `schema.glitch_in_theta`) puts one glitch's parameters in theta.

| key | default | meaning |
|---|---|---|
| `clean_fraction` | `0.0` | Segmented runs: fraction of records with no glitch in any chunk; in [0, 1). |
| `count_mode` | `poisson` | `poisson` (rate-driven count) or `exact` (`n_max` glitches in every sample). |
| `family` | unset | Glitch family: `null` (none), `muratore_shapelet` (link 12, equal arms) or `muratore_shapelet_general` (any MOSA, unequal arms). |
| `in_theta` | `false` | The explicit-glitch run: one glitch per sample whose parameters are in theta; requires `schema.glitch_in_theta: true`. |
| `n_max` | `0` | Maximum glitches per sample; 0 disables injection. |
| `p_glitch` | unset | deprecated: per-sample Bernoulli probability, converted to `rate_hz` when `rate_hz` is 0. |
| `rate_hz` | `0.0` | Poisson rate of glitches per second of record; P(at least one) = 1 - exp(-rate_hz T). |

### sim glitch.params

**`glitch.params`.** Family-specific glitch settings.

| key | default | meaning |
|---|---|---|
| `count_mode` | `poisson` | Count mode forwarded to the general-link injector. |
| `mosa_set` | `[12]` | MOSAs a glitch can sit on, e.g. `[12]` or all six. |
| `priors` | unset | alias of `glitch.params.prior`. |

### sim glitch.params.prior

**`glitch.params.prior`.** Prior of the shapelet glitch parameters (alias spelling: `glitch.params.priors`).

| key | default | meaning |
|---|---|---|
| `beta_high` | `100000.0` | Upper bound of the decay time beta (s). |
| `beta_log_uniform` | `false` | Draw beta log-uniformly instead of uniformly. |
| `beta_low` | `1.0` | Lower bound of the decay time beta (s). |
| `log_dv_high` | `-20.0` | Upper bound of `log_dv`. |
| `log_dv_low` | `-35.0` | Lower bound of `log_dv` (natural log of the shapelet amplitude). |
| `tau_high` | unset | Upper bound of tau (s). Unset: the record length. |
| `tau_low` | `0.0` | Lower bound of the glitch onset time tau (s). |
| `tau_low_beta_multiple` | unset | Set the tau lower bound to this multiple of beta (replaces `tau_low`). |

### sim mbhb

**`mbhb`.** Massive black hole binary injection (phentax IMRPhenomTHM).

| key | default | meaning |
|---|---|---|
| `count_mode` | `poisson` | `poisson` or `exact` (`n_max` in every sample). |
| `dt_seconds` | `10.0` | Time step of the waveform and response evaluation. |
| `family` | unset | MBHB family: `null` (none) or `phentax_imrphenomthm`. |
| `in_theta` | `false` | The explicit-MBHB run: one MBHB per sample with its parameters in theta (with `schema.mbhb_in_theta: true`). |
| `modes` | `[]` | Harmonic modes to include. Unset: the (2,2) mode only. |
| `n_max` | `0` | Maximum MBHBs per sample (the count under `exact`). Injection is on when `family` is set and `rate_hz > 0` or `count_mode: exact`. |
| `rate_hz` | `0.0` | Poisson rate of MBHBs per second of record. |
| `response` | `exact_links` | `exact_links` (link-by-link response) or `frozen_kernel` (cheaper approximation). |
| `shape_quantum` | `64` | Batch shapes are rounded up to a multiple of this to avoid recompiles. |
| `sub_chunk_size` | `256` | MBHBs per jitted kernel call. |
| `tail_taper_seconds` | `0.0` | Length of the taper at the waveform's end (s); 0 for none. |
| `taper_seconds` | `5000.0` | Length of the taper at the waveform's start (s). |

### sim mbhb.prior

**`mbhb.prior`.** MBHB parameter prior and the duration budget that bounds the chirp mass.

| key | default | meaning |
|---|---|---|
| `duration_cap_seconds` | `691200.0` | Longest MBHB signal allowed above `f_low_hz`; it sets the lower edge of the chirp mass. |
| `f_low_hz` | `0.0001` | Frequency the duration budget is measured from (Hz). |
| `log10_mc_high` | `7.0` | Upper bound of log10 chirp mass (solar masses). |
| `log10_mc_low` | unset | Override of the derived lower bound of log10 chirp mass. |
| `params` | the built-in priors (`DEFAULT_PRIORS`, `simulator/mbhb.py`) | Per-parameter priors `{name: {low, high}}` or `{name: {fixed: v}}` (or a bare number), e.g. `log10_q`, `chi1`, `chi2`, `log10_DL`, sky and orientation angles. |
| `post_factor_m` | `350.0` | Post-merger record kept, in units of the total mass in seconds. |
| `pre_safety` | `1.4` | Safety factor on the inspiral duration. |

### sim mbhb.snr_target

**`mbhb.snr_target`.** Optional SNR-targeted amplitude: when `low` and `high` are set, each MBHB is rescaled to a drawn matched-filter SNR and `log10_DL` is only a reference distance.

| key | default | meaning |
|---|---|---|
| `high` | required | Upper edge of the target SNR box. |
| `kind` | `log_uniform` | `log_uniform` or `uniform` draw of the target SNR. |
| `low` | required | Lower edge of the target SNR box. |

### sim logging

**`logging`.** Runtime logging of the simulation.

| key | default | meaning |
|---|---|---|
| `free_disk_check` | `true` | Print free disk against the estimated output size at start. |
| `nan_inf_guard` | `true` | Raise on the first non-finite simulator output, before it reaches a shard. |
| `pacer_every_seconds` | `10.0` | Minimum seconds between progress lines; 0 prints every chunk. |
| `print_chunk_memory` | `true` | Print the per-chunk Cholesky tensor size at start. |
| `print_jit_compile_time` | `true` | Print a line before and after the first JIT compile. |

### sim contractions

**`contractions`.** Physics contraction block for the embedder (component shapes, glitch matched filters and an MBHB sky bank); off unless `enabled: true`.

| key | default | meaning |
|---|---|---|
| `beta_mosa` | `[12]` | MOSAs of the glitch decay-time bank: an int, a list or `all`. |
| `beta_range` | `[1.0, 1000.0]` | Range `[low, high]` (s) of the bank's decay times. |
| `betas` | unset | Explicit decay-time grid; overrides `n_beta` and `beta_range`. |
| `cos_inc` | `0.5` | Fixed cos(inclination) of the MBHB basis. |
| `enabled` | `false` | Build the contraction block (`contractions.npz`) for the embedder. |
| `mosa_ids` | `[12, 23, 31, 13, 21, 32]` | MOSAs of the glitch matched-filter channels. |
| `n_beta` | `6` | Log-spaced decay times in the glitch bank. |
| `n_epoch` | `3` | Constellation epochs sampled to build the MBHB basis. |
| `n_mbhb_bank` | `4` | Size of the MBHB sky basis. |
| `n_sky` | `96` | Sky positions sampled to build the MBHB basis. |
| `seed` | `0` | Seed of the sky sampling. |

### sim checks

**`checks`.** Post-simulation sanity checks; nothing runs unless `enabled: true`. Outputs go to `<data_root>/figs/` and `<data_root>/checks/`.

| key | default | meaning |
|---|---|---|
| `coarse_grain_dof_plot` | `false` | Simulator count against the physical degrees of freedom per coarse bin. |
| `enabled` | `false` | Master switch for every check below. |
| `fiducial_simulation_plot` | `false` | One realisation at the fiducial theta against the theory PSD. |
| `mbhb_injection` | `false` | MBHB gate: duration budget over the prior box, band containment, injected-SNR distribution. |
| `on_failure` | `block_structural_warn_statistical` | Gate policy; only `block_structural_warn_statistical`. |
| `per_bin_snr_plot` | `false` | Per-bin and total SNR at the fiducial. |
| `shard_checksum_manifest` | `false` | sha256 of each shard into `checks/checksums.jsonl`. |
| `theta_marginal_histograms` | `false` | Histograms of theta over the written shards against the prior box. |
| `whittle_likelihood_at_fiducial` | `false` | Whittle log-likelihood at the fiducial and at 1% perturbations of each parameter. |

### sim checks.whitened_gaussianity

**`checks.whitened_gaussianity`.** KS test of the whitened log residuals against N(0, 1). `true` takes the defaults below.

| key | default | meaning |
|---|---|---|
| `at_fiducial` | `true` | Test one population at the fiducial theta. |
| `at_random` | `true` | Test one draw per random prior theta, pooled. |
| `n_samples` | `1000` | Draws per population. |

### sim checks.zscore_convergence

**`checks.zscore_convergence`.** Running mean and std of the bootstrap pass. `true` takes the defaults below.

| key | default | meaning |
|---|---|---|
| `every` | `1024` | Record the running statistics every this many bootstrap samples; 0 disables. |
| `plot` | `true` | Write the convergence figure. |

### sim checks.thresholds

**`checks.thresholds`.** Bounds of the segmented-run gate. Structural checks block the run; statistical checks warn.

| key | default | meaning |
|---|---|---|
| `a5_bias_sigma_max` | `0.05` | Accepted, but no check reads it. |
| `cbar_bitequal` | `true` | The coarse-bin mean covariance is reproducible and equals an independent bin mean, to a tight tolerance (structural). |
| `diag_clip_rate_max` | `0.0001` | Accepted, but no check reads it. |
| `diag_clip_rate_min` | `1.0e-09` | Accepted, but no check reads it. |
| `dtype_saturation_max` | `0` | Saturated float16 values allowed (structural). |
| `effective_dof_band_excess_max` | `0.01` | Largest allowed band-summed excess degrees of freedom (statistical). |
| `effective_dof_ratio_max` | `1.15` | Largest allowed per-bin ratio of effective to nominal degrees of freedom (statistical). |
| `nan_inf_max` | `0` | Non-finite values allowed in a shard (structural). |
| `partition_exact` | `true` | The hybrid grid partitions the band exactly (structural). |
| `reg_floor_over_nulleig` | `100.0` | Largest allowed ratio of the regulariser floor to the noise null eigenvalue, worst bin (statistical). |
| `z_abs_max` | `24.0` | Largest allowed absolute z-scored value (statistical). |

### sim test_shards

**`test_shards`.** Raw test pairs (`shards/test/test_000.npz`) and the reference observations (`reference/obs<i>.npz`) that diagnostics, probes and the reference MCMC read.

| key | default | meaning |
|---|---|---|
| `designed` | unset | List of designed observations; fields in the next table. |
| `enabled` | `false` | Write the test shard and the reference observations. |
| `gap_n_chunks` | `2` | Segmented runs: one extra observation at obs 0's theta with this many chunks removed from a block boundary; 0 disables. |
| `glitch_on_prior_draws` | `true` | Prior-draw observations get the training glitch process (presets stay clean). |
| `mbhb_on_prior_draws` | `true` | Prior-draw observations get the training MBHB process (presets stay clean). |
| `n_hardcoded` | `5` | Reference observations at the fixed presets (0 to 5), first in index order. |
| `n_obs` | unset | deprecated: `n_obs: K` means `n_hardcoded: K, n_prior_draws: 0`; cannot be mixed with them. |
| `n_prior_draws` | `5` | Reference observations with theta drawn from the prior, after the presets. |
| `n_samples` | `256` | Raw (theta, x) pairs in `shards/test/test_000.npz`. |
| `obs_seed_offset` | `0` | Offset added to every observation's noise seed. |
| `presets` | unset | Order of the preset observations. Unset: `fiducial`, `quiet_noise_mod_signal`, `loud_noise_mod_signal`, `weak_signal_low_edge`, `bright_signal_high_edge`. |
| `theta_file` | unset | File of theta values for the prior-draw block (in place of prior draws). |

### sim test_shards.designed[]

**`test_shards.designed` entries.** Each list entry is one explicitly designed observation, written after the presets and the prior draws. Unknown keys are refused.

| key | default | meaning |
|---|---|---|
| `exclude_from_aggregate` | `false` | Mark the observation (in its file) as excluded from pooled scores. |
| `force_glitched_chunks` | unset | Redraw glitches until exactly this many chunks carry one. Unset: the ordinary draw. |
| `gap_n_chunks` | `0` | Remove this many chunks, starting on a block boundary. |
| `name` | required | Unique name of the observation. |
| `theta_from` | unset | Copy another designed entry's theta (then apply `theta_overrides`). |
| `theta_overrides` | `{}` | Parameter values set on top of a prior draw, `{name: value}`. |

### sim eryn

**`eryn`.** Reference posteriors with eryn (parallel-tempered MCMC) on the reference observations, run by the sim after writing (`enabled`) or by `cli.reference_mcmc` (`concurrent`).

| key | default | meaning |
|---|---|---|
| `backend_compression` | `gzip` | Compression of the saved backend. |
| `burn_in` | `1000` | Burn-in steps, discarded. |
| `concurrent` | `false` | Leave eryn to the standalone `cli.reference_mcmc` run, alongside training. |
| `enabled` | `false` | Run eryn after the dataset is written, in the same job. |
| `init_at_truth` | `false` | Start the walkers near the true theta instead of from the prior. |
| `init_scale` | `0.1` | Spread of the truth start, in units of each coordinate's prior sd. |
| `moves` | unset | eryn move specification. Unset: eryn's default. |
| `n_obs` | `7` | Number of reference observations to sample, in index order. |
| `n_steps` | `5000` | Steps per chain after burn-in. |
| `n_temps` | `10` | Temperatures in the ladder. |
| `n_walkers` | `32` | Walkers per temperature. |
| `obs_indices` | unset | Explicit observation indices (length `n_obs`). |
| `save_backend` | `false` | Keep eryn's full HDF5 backend per observation (gigabytes). |
| `seed` | `0` | Sampler seed. |
| `tempering_kwargs` | unset | Passed to eryn's temperature control (`adaptive`, `Tmax`, `betas`, ...). Unset: eryn's defaults. |
| `thin` | `1` | Keep one step in this many. |

### sim online

**`online`.** The online producer (`cli.simulate --online`): never-repeated shards streamed to a trainer through `stream_root`.

| key | default | meaning |
|---|---|---|
| `device_pack` | `true` | Pack `coherence` shards on the producer's device instead of the host. |
| `max_integrity_resim` | `2` | Re-simulations of one shard index after the integrity gate fires. |
| `max_pending_train` | `max_pending_shards` (32) | Train shards buffered ahead of the trainer. |
| `max_pending_train_gb` | unset | Byte cap on the train buffer; replaces `max_pending_train` when set. |
| `max_pending_val` | `8` | Val shards buffered ahead of the trainer. |
| `poll_interval` | `0.25` | Back-pressure poll period (s). |
| `ready_shards` | `2` | Shards written before the trainer is told to start. |
| `stream_root` | unset | Directory of the train and val streams, normally node-local tmpfs (also `--stream-root`). |
| `telemetry` | `true` | Write producer telemetry. |
| `train_seed_offset` | `1000003` | Seed offset of the train stream. |
| `val_fraction` | `0.0` | Greater than 0 enables the separate val stream. |
| `val_seed_offset` | `2000029` | Seed offset of the val stream. |
| `writer_threads` | `0` | Background shard-writer threads; 0 writes synchronously. |

### sim online.pack_integrity

**`online.pack_integrity`.** Integrity gate on packed `coherence` shards; a shard that fails is re-simulated.

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | `false` disables the gate. |
| `max_abs_coherence` | `1.00001` | Largest allowed absolute coherence. |
| `max_log10_diag` | `12.0` | Largest allowed log10 diagonal. |

## Train config

### train run

**Run.** Top-level keys of the train YAML (`python -m simreturn.cli.train --config <train.yaml>`, simformer env). Everything else lives under `training:`.

| key | default | meaning |
|---|---|---|
| `data_root` | required | Dataset directory written by the sim config (sidecars and shards). |
| `save_dir` | `<data_root>/checkpoints` | Checkpoint and log directory. |

### train training

**`training`.** Data source, optimisation, network, diffusion or flow objective, preprocessing flags and checkpointing.

| key | default | meaning |
|---|---|---|
| `anneal_shape` | `one_minus_sqrt` | `hold_anneal`: `one_minus_sqrt`, `cosine` or `linear`. |
| `anneal_steps` | `0` | `hold_anneal`: length of the anneal (usually `num_steps - hold_steps`). |
| `attention_mask_mode` | `full` | `full`, `block_theta_data`, `band_local`, `derived` or `derived_min`. |
| `attn_size` | `32` | Per-head query, key and value width. |
| `batch_size` | `256` | Gradient batch size; usually the sim's `shard_size`. |
| `beta_max` | `10.0` | VPSDE upper rate. |
| `beta_min` | `0.01` | VPSDE lower rate. |
| `calib_metric` | `tarp` | `calib_tracker`: `tarp` (mean of the 50% and 90% TARP excesses), `tarp90` or `sbc` (1 - mean KS p-value). |
| `calib_min_step` | `0` | `calib_tracker`: ignore steps before this. |
| `calib_tracker` | `false` | Keep the best-calibrated checkpoint (`checkpoint_calib.pkl`) from the mini SBC / TARP probes. |
| `checkpoint_every` | `2000` | Write `checkpoint_step<N>.pkl` and `checkpoint_latest.pkl` every this many steps. |
| `clip_max_norm` | `1.0` | Clip threshold: the global norm, or the unit-wise ratio for `adaptive`. |
| `condition_token_dim` | `16` | Width of the condition-flag embedding. |
| `conditioning_mode` | `posterior` | Which tokens are conditioned on during training: `posterior` (x given, theta generated), `likelihood`, `joint`, `structured_random` (a mixture; alias `all_conditional`) or `random`. Options: `training.conditioning_kwargs`. |
| `cooldown_start_step` | unset | `wsd`: step of the cooldown. Unset: triggered by the validation plateau. |
| `cooldown_steps` | `0` | `wsd`: cooldown length; 0 picks max(30000, 0.15 x the trigger step). |
| `dual_loss_balance` | `ema_norm` | `dual`: `ema_norm` (each term divided by its running magnitude) or `static` (`L_v + w L_s`). |
| `dual_loss_ema_decay` | `0.99` | `dual`, `ema_norm`: decay of the running magnitudes. |
| `dual_score_weight` | `1.0` | `dual`: weight of the score term. |
| `dual_velocity_weight` | `1.0` | `dual`: weight of the velocity term; 0.0 trains the denoiser alone. |
| `embedder_cls_name` | `GlobalUNet1DEmbedder` | Data embedder class; `FreqSeriesEmbedder` is the maintained one (its arguments: `training.embedder_kwargs`). The others are listed in `DEPRECATED.md`. |
| `emit_data_score_heads` | unset | Output heads on the data tokens. Unset: only when `conditioning_mode` is not `posterior`. |
| `grad_clip_kind` | `global_norm` | `global_norm`, `adaptive` (unit-wise gradient to weight norm ratio, as in the Simformer) or `none`. |
| `hold_steps` | `0` | `hold_anneal`: step at which the anneal begins. |
| `karras_p_mean` | `-1.2` | `karras_lognormal`: mean of log sigma. |
| `karras_p_std` | `1.2` | `karras_lognormal`: sd of log sigma. |
| `keep_checkpoints` | `5` | Periodic checkpoints kept; `_best`, `_latest`, `_final` and `_calib` are never pruned. |
| `learning_rate` | `0.0003` | Peak learning rate (AdamW). |
| `log_every` | `100` | Log line and history row every this many steps. |
| `log_uniform_t` | `false` | deprecated: `true` with `t_sampling_kind: uniform` means `log_uniform`. |
| `logit_normal_mean` | `0.0` | `logit_normal`: mean of the logit of t. |
| `logit_normal_std` | `1.0` | `logit_normal`: sd of the logit of t. |
| `lr_schedule_kind` | `cosine` | `cosine`, `hold_anneal` (flat, then anneal over `anneal_steps`), `wsd` (warmup, constant, cooldown) or `constant`. |
| `min_learning_rate` | `1.0e-05` | Learning-rate floor: the warmup start and the end of the decay. |
| `min_snr_gamma` | `5.0` | `min_snr_gamma`: the gamma. |
| `minibatch_ot` | `false` | deprecated: minibatch optimal-transport coupling of FM pairs. |
| `n_bootstrap` | `2048` | Training pairs drawn at start for the empirical statistics the sampler starts from. |
| `normalize_by_ref_psd` | `true` | Single-channel data carry the reference-PSD subtraction; must match the dataset. |
| `normalize_params` | `true` | theta is normalised to [-1, 1]; must match the dataset. |
| `num_heads` | `4` | Attention heads. |
| `num_layers` | `4` | Transformer layers. |
| `num_steps` | `30000` | Total optimisation steps (the horizon). |
| `objective` | `dsm` | `dsm` (denoising score matching), `fm_velocity` (flow matching) or `dual` (velocity and score heads). |
| `online_mode` | `false` | `true` reads the producer's streams (`online`, `--stream-root`); `false` reads a finite dataset from `data_root/shards/` (the quickstart). |
| `ot_sigma_min` | `0.0001` | deprecated: the bounded std of the `ot` path. |
| `param_ema_decay` | unset | Decay of the parameter EMA stored on every checkpoint. Unset: no EMA. |
| `param_ema_warmup_steps` | `0` | Step at which the EMA starts averaging. |
| `path_kind` | `vp_equiv` | FM and dual probability path: `vp_equiv` (the DSM marginals), `stochastic_interpolant`, `trig`, or deprecated: `ot`. |
| `rebalance_loss` | `true` | Reweight the loss per token so the conditioned tokens do not dominate. |
| `sampler_kind` | unset | deprecated: alias of `sampler.kind`. |
| `scale_min` | unset | Smallest marginal scale. Unset: 0 for VPSDE, 1e-3 for VESDE. |
| `score_parameterization` | `denoiser` | `dual` score head: `denoiser`, or deprecated: `raw` (alias `score`). |
| `sde_name` | `vpsde` | `vesde` or `vpsde` (DSM; FM and dual carry their path in `path_kind`). |
| `seed` | `0` | Training RNG seed. |
| `sigma_max` | `10.0` | VESDE noise ceiling. |
| `sigma_min` | `0.01` | VESDE noise floor. |
| `split_train` | `train` | Offline training: shard sub-directory to train on. |
| `split_val` | unset | Offline training: a separate validation sub-directory. Unset: `validation.validation_fraction` of the train shards. |
| `T_max` | `1.0` | Upper end of the diffusion time window. |
| `T_min` | `1.0e-05` | Lower end of the diffusion time window. |
| `t_sampling_kind` | `uniform` | How t is drawn per step: `uniform`, `log_uniform` or `karras_lognormal` (DSM), `logit_normal` (FM and dual). |
| `time_embedding_dim` | `128` | Width of the diffusion-time embedding. |
| `token_dim` | `128` | Transformer token width. |
| `use_cosine_lr` | `true` | `cosine` schedule only: `false` holds `learning_rate` constant. |
| `use_ema_for_sampling` | `false` | Validation, probes and posterior sampling use the EMA weights. |
| `warmup_steps` | `500` | Linear warmup from `min_learning_rate` to `learning_rate`. |
| `weight_decay` | `0.0` | Decoupled (AdamW) weight decay. |
| `weight_fn_kind` | `default` | Per-t weighting of the DSM loss: `default`, `min_snr_gamma`, `edm` or `sigmoid`. |
| `widening_factor` | `4` | Feed-forward expansion factor. |
| `z_score_data` | `true` | Data are z-scored; must match the dataset's `preprocessing.z_score_data`. |

### train training.conditioning_kwargs

**`training.conditioning_kwargs`.** Options of the conditioning mask; `p_*` and `rnd*_prob` for `structured_random`, `alpha` and `beta` for `random`. The `p_*` weights must sum to 1.

| key | default | meaning |
|---|---|---|
| `alpha` | `1.0` | `random`: Beta(alpha, beta) distribution of the per-sample conditioning rate. |
| `beta` | `4.0` | `random`: see `alpha`. |
| `p_joint` | `0.2` | Weight of the joint mask (nothing conditioned). |
| `p_likelihood` | `0.2` | Weight of the likelihood mask (theta conditioned). |
| `p_posterior` | `0.2` | Weight of the posterior mask (x conditioned). |
| `p_rnd1` | `0.2` | Weight of the first random mask. |
| `p_rnd2` | `0.2` | Weight of the second random mask. |
| `rnd1_prob` | `0.3` | Per-token conditioning probability of the first random mask. |
| `rnd2_prob` | `0.7` | Per-token conditioning probability of the second random mask. |

### train training.sampler

**`training.sampler`.** The posterior sampler used by validation probes, diagnostics and `cli.sample_posterior`.

| key | default | meaning |
|---|---|---|
| `batch_size` | `256` | Draws per sampler call (bounds memory). |
| `epsilon_level` | `1.0` | `epsilon_interpolant`: noise level of eps(t). |
| `epsilon_taper` | `gamma2` | `epsilon_interpolant`: endpoint taper of eps(t). |
| `extras` | `{}` | Extra keyword arguments passed to the sampler. |
| `gamma_min` | unset | `epsilon_interpolant`: floor on the interpolant std. |
| `kind` | unset | Sampler family: `score_sde`, `velocity_ode`, or deprecated: `epsilon_interpolant`. Unset: the objective's default. |
| `method` | `sde` | `score_sde` only: `sde` (reverse SDE), `ode` (probability-flow ODE), `repaint` or `generalized_guidance`. |
| `num_steps` | `200` | Integration steps. |
| `resampling_steps` | `0` | `repaint` only: re-noising passes per step. |
| `stop_delta` | `0.0` | `epsilon_interpolant`: stop this far before the endpoint. |
| `time_grid` | `uniform` | `velocity_ode` time grid: `uniform` or `lnsigma` (uniform in ln sigma). |

### train training.validation

**`training.validation`.** Validation loss, best-checkpoint selection and the legacy early stops.

| key | default | meaning |
|---|---|---|
| `best_select_on_ema` | `false` | Select the best checkpoint on the EMA-smoothed val loss instead of the raw one. |
| `plateau_ema_decay` | `0.9` | Decay of the smoothed val loss. |
| `plateau_min_delta` | `0.0` | Plateau stop: smallest improvement that counts. |
| `plateau_patience` | `0` | Plateau stop (cooldown trigger under `wsd`): validations without improvement of the smoothed val loss; 0 disables. |
| `save_best_checkpoint` | `true` | Keep `checkpoint_best.pkl` at each new validation minimum. |
| `stop_early_count` | `10` | Overfit stop: consecutive counts that stop the run. |
| `val_anchor_n` | `0` | Samples of the deterministic anchor monitor (fixed set, t, noise and masks); 0 disables. |
| `val_anchor_split` | `test` | Shard split that supplies the anchor set. |
| `val_decision_source` | `online` | Series that feeds best-checkpoint selection and the divergence guard: `online` or `anchor`. |
| `val_error_ratio` | `1.1` | Overfit stop: count validations with val / train above this ratio. |
| `val_n_batches` | `10` | Batches averaged per validation. |
| `val_strat_column` | `true` | Also log the stratified-t val loss on the same batches. |
| `val_t_grid` | `random` | Validation t values: `random` per sample, or `stratified` (a fixed quantile grid, so validations are paired). |
| `validation_every` | `500` | Validate every this many steps. |
| `validation_fraction` | `0.0` | Offline training without `split_val`: hold out the first `max(1, int(fraction x n_shards))` train shards; 0.0 means no validation. |

### train training.stopping

**`training.stopping`.** The validation divergence guard (`hold_anneal` schedule): stop when the val loss rises above its own noise scale for `val_guard_patience` validations. The retired keys `patience_steps`, `tail_window_steps`, `tail_min_rate`, `tail_min_rate_sigma`, `tail_rate_mode` and `tail_window_guard` are refused.

| key | default | meaning |
|---|---|---|
| `val_guard_column` | `ema` | `ema` or `live`: which weights' val loss the guard reads. |
| `val_guard_k_sigma` | `2.0` | Threshold, in multiples of the val series' noise scale. |
| `val_guard_min_rel_delta` | `0.0` | Optional relative floor on the rise, e.g. 0.02. |
| `val_guard_min_steps` | `0` | Never stop before this step. |
| `val_guard_patience` | `20` | Consecutive validations above the threshold that stop the run. |
| `val_guard_window` | `40` | Validations used to estimate the noise scale. |

### train training.tarp

**`training.tarp`.** In-training calibration probe at fixed steps (rank-variance SBC and TARP on the test shard); it reports, it never stops the run.

| key | default | meaning |
|---|---|---|
| `k_sigma` | `1.0` | Width of the reported verdict, in standard errors. |
| `max_seconds` | `0.0` | Wall-clock budget; inert (the budget is not enforced). |
| `n_post` | `64` | Posterior draws per pair. |
| `n_trials` | `64` | Test pairs per probe. |
| `obs_chunk` | `32` | Pairs per sampler call. |
| `statistic` | `var` | `var` (rank variance) or `area`. |
| `steps` | unset | Steps at which the probe runs. Unset: never. |
| `tol` | `0.1` | Half-width of the band in which the width factor reads as calibrated. |

### train training.posterior_stop

**`training.posterior_stop`.** deprecated: the posterior-width cooldown trigger (needs the `wsd` schedule). Quote `"off"`: YAML reads a bare off as false.

| key | default | meaning |
|---|---|---|
| `min_rate` | `0.015` | `rate`: smallest improvement rate before triggering. |
| `min_steps` | `100000` | Never trigger before this step. |
| `mode` | `"off"` | `off`, `target` or `rate`. |
| `patience` | `2` | Consecutive probes required. |
| `target` | `0.35` | `target`: width ratio that triggers the cooldown. |
| `window` | `8` | `rate`: probes in the rate window. |

### train training.posterior_monitor

**`training.posterior_monitor`.** Periodic posterior-width check on a reference observation.

| key | default | meaning |
|---|---|---|
| `every` | `0` | Run every this many steps; 0 disables. |
| `n_samples` | `50` | Posterior draws per check. |
| `obs_idx` | `0` | Reference observation index (`reference/obs<i>.npz`), or a list of them. |

### train training.resume

**`training.resume`.** Resuming from a checkpoint.

| key | default | meaning |
|---|---|---|
| `auto` | `false` | Without `from`, resume from `<save_dir>/checkpoint_latest.pkl` when it exists. |
| `from` | unset | Checkpoint to resume from (path from the working directory). |
| `optimizer` | `true` | Also restore the optimiser and tracker state (false: weights only). |

### train training.online

**`training.online`.** Online mode (`online_mode: true`): reading the producer's streams.

| key | default | meaning |
|---|---|---|
| `max_acquire_shards` | `8` | Shards loaded per read. |
| `poll_interval` | `0.1` | Stream poll period (s). |
| `replay_k` | `1` | Times each sample is used; 1 is pure online. |
| `replay_reservoir_gb` | `32.0` | Byte cap on the replay reservoir. |
| `setup_timeout` | `3600.0` | Longest wait for the producer's setup to finish (s). |
| `stable_for_seconds` | `0.5` | A shard must be unchanged this long before it is read. |
| `stream_root` | unset | Directory of the producer's streams (also `--stream-root`). |
| `telemetry` | `true` | Write trainer stream telemetry. |
| `val_stream` | `true` | Validate on the producer's separate val stream. |
| `watchdog_timeout` | `600.0` | Fail when no new shard arrives for this many seconds. |

### train training.gaps

**`training.gaps`.** Segmented runs: random data-gap augmentation (dropped chunks) during training.

| key | default | meaning |
|---|---|---|
| `block_boundary_fraction` | `0.5` | Fraction of gaps that start on a noise-block boundary. |
| `enabled` | `false` | Apply gap augmentation. |
| `max_run` | `3` | Longest gap, in chunks (lengths uniform in 1..max_run). |
| `p_gap` | `0.3` | Fraction of samples that carry a gap. |
| `seed` | `0` | Salt of the deterministic validation gap patterns. |

### train training.logging

**`training.logging`.** Runtime logging of training.

| key | default | meaning |
|---|---|---|
| `boot_summary` | `true` | Print the configuration summary at start. |
| `gpu_mem_every` | `0` | Log device memory every this many steps; 0 disables. |
| `grad_norm` | `true` | Log the gradient norm. |
| `nan_inf_guard` | `true` | Stop on the first non-finite loss. |
| `print_jit_compile_time` | `true` | Print a line before and after the first JIT compile. |
| `replot_every` | `0` | Redraw the training-history figure every this many steps; 0 disables. |
| `update_norm` | `true` | Log the update norm. |

### train training.embedder_kwargs

**`training.embedder_kwargs` (FreqSeriesEmbedder).** Constructor arguments of `FreqSeriesEmbedder`. The trainer fills the grid keys (`n_cg`, `f_min`, `f_max`, `t_obs_seconds`, `cg_scheme`) and the z-score statistics from the dataset unless the config sets them.

| key | default | meaning |
|---|---|---|
| `attn_pool_dim` | `32` | Attention-pooling width. |
| `attn_pool_heads` | `0` | Attention-pooling heads; 0 off. |
| `cg_scheme` | `log` | Coarse-grid scheme (filled by the trainer). |
| `channel_groups` | unset | Explicit grouping of input channels into tokens. Unset: an even split, or 3 autos + 3 cross pairs for 9 into 6. |
| `channels` | `[32, 64, 128, 256]` | Widths of the 1D convolutional trunk. |
| `cross_repr` | `coherence` | Must match the dataset's `preprocessing.cross_channel_repr`. |
| `extra_contraction_weights` | unset | Per-template frequency weights of the bank (loaded with it). |
| `extra_contractions` | unset | Template contraction bank. Unset: loaded from `<data_root>/contractions.npz` when the sim wrote one. |
| `f_max` | unset | Band upper edge (filled by the trainer). |
| `f_min` | unset | Band lower edge for the coordinates (filled by the trainer). |
| `f_per_band` | unset | Features per sub-band before the token head. Unset: `channels[0]`. |
| `grid_constants` | unset | Grid-derived coordinate constants; derived from the grid when unset. |
| `in_channels` | `9` | Input channels taken from the shard: 1 (A), 3 (the autos) or 9 (the full matrix). |
| `kernel_size` | `3` | Convolution kernel size. |
| `legendre_order` | `0` | Also pool Legendre moments up to this order within each sub-band; 0 off. |
| `n_cg` | `500` | Coarse bins per channel (filled by the trainer). |
| `n_freq_subbands` | `20` | Sub-bands pooled per channel. |
| `n_tokens` | `6` | Data tokens produced (1, 3, 6 or 9). |
| `pool_stats` | `[mean]` | Statistics pooled per sub-band, from `mean`, `std`, `max`, `logsumexp`. |
| `pool_weights` | `uniform` | `uniform` or `dof` (weight bins by their degrees of freedom). |
| `shared_token_head` | `false` | One shared token head plus a group embedding instead of one head per token. |
| `subband_bin_edges` | unset | Explicit sub-band bin edges; overrides `subband_scheme`. |
| `subband_scheme` | `index` | Sub-band edges: `index` (equal bin counts), `log_f` or `equal_dof`. |
| `t_obs_seconds` | unset | Record length (filled by the trainer). |
| `token_dim` | `128` | Always overwritten by `training.token_dim`. |
| `trunk` | `unet` | `unet` (full resolution out) or `encoder` (8x downsampled, about 2x cheaper). |
| `upsample_kernel` | `4` | Kernel of the U-Net upsampling layers. |
| `use_coords` | `true` | Append two coordinate channels: log10 f and 1/sqrt(N) of each bin. |
| `use_invariants` | `true` | Append the rotation invariants of the 3x3 matrix (needs the 9-channel input); set false for one channel. |
| `with_attention` | `false` | Self-attention in the trunk. |
| `zscore_mean` | unset | Per-channel z-score means (filled by the trainer). |
| `zscore_std` | unset | Per-channel z-score scales (filled by the trainer). |

### train training.probes

**`training.probes`.** In-training probes. Each scheduled probe takes a block, or an int (its `every`); `every: 0` disables it. The legacy key `loss_by_t_bucket` is read as `score_residual_by_t_bucket`.

| key | default | meaning |
|---|---|---|
| `cond_mask_realised_distribution` | `false` | Print the realised conditioning-mask distribution once at start. |
| `loss_by_t_bucket` | unset | deprecated: alias of `score_residual_by_t_bucket` (different units from the old probe). |
| `sigma_min_margin_warning` | `false` | Warn at start when `sigma_min` is large against the expected posterior width. |
| `t_distribution_histogram` | `false` | Histogram of the drawn t once at start. |
| `val_loss_ci` | `false` | Log the spread (std, 5% and 95%) of the per-batch val losses. |

### train training.probes.score_residual_by_t_bucket

**`training.probes.score_residual_by_t_bucket`.** Score residual per diffusion-time bucket, on a unit scale (zero network = 1).

| key | default | meaning |
|---|---|---|
| `every` | `0` | Run every this many steps; 0 disables. |
| `n_buckets` | `10` | Number of t buckets. |

### train training.probes.score_magnitude

**`training.probes.score_magnitude`.** Magnitude of the predicted score.

| key | default | meaning |
|---|---|---|
| `every` | `0` | Run every this many steps; 0 disables. |

### train training.probes.mini_sbc

**`training.probes.mini_sbc`.** Small SBC on the test shard.

| key | default | meaning |
|---|---|---|
| `apply_gaps` | `false` | Segmented runs: draw gap patterns on the test pairs as in training. |
| `every` | `0` | Run every this many steps; 0 disables. |
| `max_seconds` | `0.0` | Wall-clock budget; the probe stops early and records the trials done; 0 unbounded. |
| `n_post` | `64` | Posterior draws per pair. |
| `n_trials` | `64` | Test pairs. |

### train training.probes.mini_tarp

**`training.probes.mini_tarp`.** Small TARP on the test shard.

| key | default | meaning |
|---|---|---|
| `apply_gaps` | `false` | Segmented runs: draw gap patterns on the test pairs as in training. |
| `every` | `0` | Run every this many steps; 0 disables. |
| `max_seconds` | `0.0` | Wall-clock budget; 0 unbounded. |
| `n_post` | `64` | Posterior draws per pair. |
| `n_trials` | `64` | Test pairs. |

### train training.probes.corner_snapshot

**`training.probes.corner_snapshot`.** Corner plots on reference observations, with the reference MCMC posterior overlaid when present.

| key | default | meaning |
|---|---|---|
| `every` | `0` | Run every this many steps; 0 disables. |
| `max_seconds` | `0.0` | Wall-clock budget; 0 unbounded. |
| `n_samples` | `500` | Posterior draws per corner. |
| `obs_idxs` | `[0, 1, 2]` | Reference observations to plot. |
| `params` | `science` | `science` (the galaxy and SGWB parameters only) or `all`. |

### train training.diagnostics

**`training.diagnostics`.** End-of-training diagnostics (`cli.diagnostics`): SBC, TARP, C2ST, corners, divergences and the report. Nothing runs unless `enabled: true`.

| key | default | meaning |
|---|---|---|
| `attention_mask_preview` | `false` | Appendix: one heatmap per attention-mask mode. |
| `enabled` | `false` | Master switch. |
| `forward_process_plot` | `false` | Appendix: the forward process at four t values. |
| `n_obs` | `5` | Reference observations evaluated. |
| `obs_chunk` | `32` | Observations per sampler call in the shared sweep. |
| `run_after_training` | `true` | Run in the training process when training ends. |
| `save_report_pdf` | `true` | Compose `figs/report.pdf`. |
| `sweep_mode` | `legacy` | `legacy` (independent SBC and TARP loops) or `shared` (one batched sweep feeds both and the width table, at half the cost). |
| `use_reference_if_present` | `true` | Fold cached reference posteriors into the corners and C2ST. |

### train training.diagnostics.sbc

**`training.diagnostics.sbc`.** Simulation-based calibration on the test shard.

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | Run SBC (otherwise reuse saved ranks). |
| `families` | `{}` | Parameter families for the per-family verdict, `{family: [params]}`. Unset: the schema's groups. |
| `n_post` | `300` | Posterior draws per pair. |
| `n_trials` | `500` | Test pairs. |
| `radius_statistic` | `true` | Also rank the joint radius statistic. |
| `statistic` | `[var, ks, chi2, outer]` | Rank statistics reported, from `var`, `ks`, `chi2`, `outer`. |

### train training.diagnostics.tarp

**`training.diagnostics.tarp`.** TARP coverage test (an independent sweep).

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | Run TARP. |
| `n_post` | `300` | Posterior draws per pair. |
| `n_trials` | `500` | Test pairs. |

### train training.diagnostics.c2st

**`training.diagnostics.c2st`.** Classifier two-sample tests: self-guardrail, against the prior, and against the reference posterior when one is cached.

| key | default | meaning |
|---|---|---|
| `n_folds` | `5` | Cross-validation folds. |
| `n_samples` | `2000` | Draws per side. |
| `vs_reference` | `true` | Include the rows against the reference posterior. |

### train training.diagnostics.corners

**`training.diagnostics.corners`.** Corner plots of the reference observations.

| key | default | meaning |
|---|---|---|
| `n_samples` | `10000` | Posterior draws per corner. |

### train training.diagnostics.divergences

**`training.diagnostics.divergences`.** Divergences against the reference posterior (kNN KL and per-parameter JSD). `false` is `{enabled: false}`.

| key | default | meaning |
|---|---|---|
| `bins` | `50` | Histogram bins of the per-parameter JSD. |
| `enabled` | `true` | Compute the divergences. |
| `k` | `5` | Neighbours of the kNN KL estimate. |

### train training.diagnostics.lc2st

**`training.diagnostics.lc2st`.** Local C2ST on the reference observations.

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | Run L-C2ST. |
| `max_obs` | `16` | Most reference observations evaluated. |
| `n_cal` | `2048` | Calibration pairs. |
| `n_null` | `100` | Null-distribution repetitions. |
| `n_obs_draws` | `400` | Posterior draws per observation. |
| `reuse_sbc_draws` | `true` | Take the posterior class from the SBC pass (skipped when SBC kept no draws). |
| `use_embedder` | `true` | Classify on the trained embedder's features. |
| `x_dim` | `16` | Width of the data features given to the classifier. |

### train training.diagnostics.segment_count_panel

**`training.diagnostics.segment_count_panel`.** Segmented runs: calibration against the number of present chunks.

| key | default | meaning |
|---|---|---|
| `enabled` | `false` | Draw the panel. |
| `n_post` | `64` | Posterior draws per pair. |
| `n_present` | `[35, 34, 33, 32]` | Present-chunk counts tested. |
| `n_present_extrapolation` | `[30, 25]` | Counts tested as labelled extrapolation. |
| `n_trials` | `512` | Test pairs per count. |

### train training.diagnostics.glitch_multiplicity_panel

**`training.diagnostics.glitch_multiplicity_panel`.** Segmented runs: calibration against the number of glitched chunks.

| key | default | meaning |
|---|---|---|
| `bins` | `[[0, 0], [1, 12], [13, 18], [19, 24], [25, 35]]` | Glitched-chunk count bins, `[[low, high], ...]`. |
| `enabled` | `false` | Draw the panel. |

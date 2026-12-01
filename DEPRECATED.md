# Deprecated and paused code

Nothing listed here has been removed. Old configs still run and old checkpoints still load;
the markers say what is maintained.

- **`DEPRECATED (date): ...`** archive-only: no current configuration reaches it. Kept for
  reproducibility, not maintained.
- **`PAUSED (date): ...`** a research thread stopped midway. Kept working, with its resume
  point recorded in the marker.

A marker is the first paragraph of the unit's docstring, or a `# DEPRECATED` comment above the
config branch that selects the code. Markers are text only: no runtime warning. To list them:

```bash
grep -rn "DEPRECATED (20\|PAUSED (20" simreturn scripts
```

## DEPRECATED

| unit | what | known issues |
|---|---|---|
| `bridge/` (`weight_transfer.py`) | PyTorch <-> Haiku weight bridge for an NPE warm start | no test covers it |
| `inference/engine.py` | `InferenceEngine`, `SimformerEngine`, `NPEEngine`: nothing instantiates them | `NPEEngine` is a stub that raises `NotImplementedError` |
| `data/convert.py` | numpy / jax / torch conversion helpers; nothing imports them | |
| `embedding/xyz_global_unet1d.py` (`XYZGlobalUNet1DEmbedder`) | superseded by `FreqSeriesEmbedder` (its parity mode reproduces this class) | |
| `embedding/xyz_auto_global_unet1d.py` (`XYZAutoGlobalUNet1DEmbedder`) | auto-spectra-only variant of the above | |
| `embedding/multiband_cnn.py` (`MultiBandCNNEmbedder`) | per-band CNN; tutorials and tests only | |
| `embedding/xyz_channel_token.py` (`XYZChannelTokenEmbedder`) | one token per channel; tests only | |
| `embedding/xyz_freq_token.py` (`XYZFreqTokenEmbedder`) | one token per frequency bin, a skeleton | `__call__` raises `NotImplementedError` |
| `simulator/simulate_direct_wishart.py` | `simulator.draw_method: direct_coarse_wishart`, superseded by the fine-grid Cholesky draw | no glitch support (raises on a glitch rate) |
| `simulator/route_alpha.py` | independent time-domain forward model (gate G9), used only by a stand-alone study | |
| `inference/embedding_fisher.py`; `fisher_bundle.build_fisher_bundle`, `information_ratio`, `marginal_sigma` | Fisher information of a learned embedding, used only by stand-alone studies | |
| `model/objectives.py`: `minibatch_ot_assignment` | `minibatch_ot: true` | the coupling is x-agnostic across a batch of distinct conditioning x, so it only reduces variance (unbiased at the optimum) |
| `inference/sampling.py`: `_epsilon_interpolant_sample` | the dual eps(t) SDE sampler (`sampler.kind: epsilon_interpolant`, the dual objective's class default) | not batched over observations |
| `training/reference_metric.py`: `PosteriorStopTracker` | the `posterior_stop` cooldown trigger; it needs the `wsd` LR schedule | |

Config branches marked with a `# DEPRECATED` comment:

| file | branch | selected by |
|---|---|---|
| `model/objectives.py` (`build_fm_path`) | the two-sided OT path (objective `dual` refuses it) | `path_kind: ot` |
| `model/objectives.py` (`_FMObjectiveBase._resolve_score_param`) | a configured raw dual score head | `score_parameterization: raw` (alias `score`) |
| `model/objectives.py` (`DualHeadObjective.sampler_kind`) | the class default sampler; dual runs set `sampler.kind: velocity_ode` | `objective: dual` without `sampler.kind` |
| `inference/sampling.py` (`_build_scoresbibm_model`) | dual score-SDE reuse | `objective: dual` + `sampler.kind: score_sde` |
| `training/loop.py` (`train`) | the posterior-stop trigger | `training.posterior_stop.mode` other than `off` |
| `simulator/offline_writer.py` (`generate_and_save_dataset`), `simulator/online_producer.py` | the direct-Wishart dispatch | `simulator.draw_method: direct_coarse_wishart` |

## PAUSED

| thread | units | known issues | resume |
|---|---|---|---|
| L-C2ST v2 (replaced by localised SBC) | `inference/lc2st2.py`, `lc2st_clf.py`, `lc2st_controls.py`, `lc2st_whiten.py`, `sweep_draws.py` | design A reuses design B's whitened class-Q draws, so only its null is analytic (it is not L-C2ST-NF); the `corr` control rung is a no-op in whitened base space | pass 2 is built and was never run |
| prior guidance (post-hoc prior narrowing by interval guidance) | `inference/prior_guidance.py` | each `sample_posterior` chunk recompiles the guidance, so use large batches | a launcher is ready and was never run |
| likelihood correction (guided probability-flow ODE with exact reweighting) | `inference/guided_flow.py`; `reference/wishart.build_force_loglikelihood`, `reference/marginal_wishart.build_l2_force_loglikelihood` | the negative verdict on guidance is not settled; the Heun map was never combined with guidance | its stand-alone driver |
| IS / MCMC refinement against a reference likelihood (same thread) | `inference/refine.py`, `cli/refine.py` | | with `inference/guided_flow.py` |

L-C2ST **v1** is live, so it is not on this list: `inference.sbi_checks.lc2st_diagnostic` and
`inference.sample_compare.lc2st_local` run in the end-of-training diagnostics (`--lc2st`, or the
`diagnostics.lc2st` block of a train config).

## Index only (no marker in the code)

### Legacy, still selectable

The single-channel X / A pipeline (`channels: X` or `A`): `GlobalUNet1DEmbedder`, the 1-channel
writer `offline_writer._generate_and_save_dataset_fine_cholesky` and its helpers,
`inference.sampling._sample_posterior_x_channel`, `preprocessing.normalize_by_ref_psd: true`.
It is still the `TrainConfig` default and many CPU tests use `GlobalUNet1DEmbedder`, so it stays
selectable by config on purpose.

### Archive-only config values inside live code

- `lr_schedule_kind: cosine` (`use_cosine_lr: true`), `lr_schedule_kind: wsd`
- `grad_clip_kind: global_norm`
- `sde_name: vpsde`
- `conditioning_mode: structured_random`
- `weight_fn_kind: min_snr_gamma` or `sigmoid`
- `t_sampling_kind: karras_lognormal`, `log_uniform_t: true`
- `freq.cg_scheme: log`
- `orbits.kind: equal_arm`
- `glitch.family: muratore_shapelet` (its class is the base of the live general-link family)
- `reference.likelihood: background_with_glitch`
- `mbhb.count_mode: exact`, `mbhb.in_theta: true`

### Research tools with no production run (unmarked by decision)

- The amplitude branch: `data/amplitude_channels.py`, `data/amplitude_frontend.py`,
  `embedding/segment_amplitude.py`. No production run sets
  `preprocessing.store_amplitudes: true`; tests only.
- `inference/data_space_check.py`, `reference/whittle_segmented.py`, `viz/segment_figures.py`:
  tests only.

### Tutorial use only (unmarked)

`viz/playground.py`, `core/task.py`, `embedding/bands.py`, `simulator/tdi_bands.py`,
`training/bootstrap.py`, `cli/sample_posterior.py` (no launcher calls it),
`inference.sbi_checks.compute_rank_statistics` and `expected_coverage`.

### Unreferenced helpers inside live modules

Functions of ten lines or more that nothing on the main path reaches.

- Reached by nothing: `reference.runners.run_dynesty_ns`, `inference.sbi_checks.expected_coverage_random_ref`,
  `simulator.snr.simulate_expected_snr_per_bin`, `simulator.simulate.simulate_batch_numpy`,
  `simulator.segment_grid.coarse_grain_exact_jax`, `model.sde.sde_init_params_for`,
  `training.tarp_probe.decide`, `viz.diagnostics.plot_simulator_check`.
- Tests only: `core.contracts.TemplateBundle`, `core.priors.unit_cube_to_theta` (its only other
  caller is `run_dynesty_ns`), `model.dag.edge_mask_summary`, `simulator.pack_device.pack_segmented_jax`,
  `simulator.mbhb.u_merger_from_t_merger`, `viz.xyz_periodogram.plot_whitened_9channel` and
  `plot_C_noise_ref_diagonal`, `reference.wishart_segmented.blocked_proposal_groups` and
  `single_chunk_loglikelihood`, `data.physics_channels.to_22channel`,
  `data.segment_layout.split_amplitude_layout`.

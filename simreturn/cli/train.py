"""CLI: train a simformer on a previously generated (or online-producing) dataset.

Usage:
    python -m simreturn.cli.train --config <train.yaml>    (keys: CONFIG.md)

Runs in the simformer conda env. With `training.diagnostics.enabled` and
`run_after_training`, the end-of-training diagnostics (`cli.diagnostics`) run in
the same process afterwards.
"""

from __future__ import annotations

from typing import Any

import argparse
import sys
from pathlib import Path

import numpy as np

from ..core.contracts import read_metadata_sidecar
from ..data.shards import OfflineShardReader, OnlineTmpfsShardReader
from ..data.gaps import GapAugmentConfig
from ..training.config import LoggingConfig, SamplerConfig, TrainConfig
from .common import load_yaml


def _load_reference_log_psd(path: Path) -> np.ndarray:
    """Minimal numpy-only loader for the ref-PSD sidecar.

    Duplicates `simulator.templates.load_reference_log_psd` intentionally:
    importing from `simulator.templates` in the training CLI would pull in
    the whole sim-side module graph, which requires JAX x64 (needed by
    backgrounds) and corrupts haiku's Conv1D init dtype in the training
    process. The training env only needs the array.
    """
    return np.asarray(np.load(path), dtype=np.float32)


def _build_logging_config(block: dict | None) -> LoggingConfig:
    if not block:
        return LoggingConfig()
    return LoggingConfig(
        grad_norm=bool(block.get("grad_norm", True)),
        update_norm=bool(block.get("update_norm", True)),
        nan_inf_guard=bool(block.get("nan_inf_guard", True)),
        boot_summary=bool(block.get("boot_summary", True)),
        print_jit_compile_time=bool(block.get("print_jit_compile_time", True)),
        replot_every=int(block.get("replot_every", 0)),
        gpu_mem_every=int(block.get("gpu_mem_every", 0)),
    )


def _build_sampler_config(block: dict | None) -> SamplerConfig:
    # Delegate to the single SamplerConfig parser so the YAML path and the
    # checkpoint-dict path can never drift as the eps(t) knobs evolve.
    from ..training.config import sampler_config_from_dict
    return sampler_config_from_dict(block)


def _parse_obs_idx(value: Any) -> tuple[int, ...] | int:
    """`obs_idx` may be a scalar or a list of observation indices.

    A scalar stays a scalar, which keeps the monitor's JSONL column names
    unprefixed. A list of length 1 also collapses to a scalar, so `[0]` and `0`
    are the same run. Duplicates are dropped, order kept.
    """
    if isinstance(value, (list, tuple)):
        idxs = tuple(dict.fromkeys(int(v) for v in value))   # de-dup, keep order
        if not idxs:
            raise ValueError("posterior_monitor.obs_idx is an empty list")
        return idxs[0] if len(idxs) == 1 else idxs
    return int(value)


def _resolve_resume_from(resume: dict, cfg: dict) -> str | None:
    """Explicit `resume.from`, else `<save_dir>/checkpoint_latest.pkl` if `auto`.

    Without this a requeued job restarts from step 0, silently: the launcher
    invokes `cli.train --config ...` with no `--resume-from`, and `resume.from`
    is null in the shipped configs. When the cluster wall clock is shorter than
    the step budget, a requeue is the expected path, not a corner case.

    `auto` deliberately looks only for `checkpoint_latest.pkl` (not `_best` or
    `_calib`): resuming training from a val-selected checkpoint would rewind the
    optimiser to a different point in the schedule than the one its state was
    saved at.
    """
    explicit = resume.get("from")
    if explicit:
        return str(explicit)
    if not bool(resume.get("auto", False)):
        return None
    from pathlib import Path as _Path

    save_dir = _Path(cfg.get("save_dir", f"{cfg['data_root']}/checkpoints"))
    latest = save_dir / "checkpoint_latest.pkl"
    if latest.exists():
        print(f"[resume] auto: found {latest}", flush=True)
        return str(latest)
    print(f"[resume] auto: no {latest}; starting fresh", flush=True)
    return None


# Retired stopping knobs, mapped to why. A `stopping:` block that still carries
# one is REFUSED at parse time rather than silently ignored: it encodes a horizon
# rule that no longer exists, and a run launched from it would not stop where its
# author expects.
_RETIRED_STOPPING_KEYS = {
    "patience_steps":
        "the loose val-patience tier is gone. [measured, run54 post-mortem "
        "section 5] at its own 30-validation decision window it had 0.37 sigma "
        "of power over the drift it was meant to detect, and a residual "
        "bootstrap put its firing step inside a 143000-step 90% interval. The "
        "cap is the horizon now.",
    "tail_window_steps": "the tail rate test is gone; see `tail_min_rate`.",
    "tail_min_rate":
        "the tail rate test is gone. [measured 2026-08-26] over the final 60000 "
        "steps of runs 55-58 the excess posterior width halved in every arm "
        "while the val loss moved -2.6 to +0.35 sigma, so a val rate test stops "
        "the run in the middle of the phase that does the work.",
    "tail_min_rate_sigma": "the tail rate test is gone; see `tail_min_rate`.",
    "tail_rate_mode": "the tail rate test is gone; see `tail_min_rate`.",
    "tail_window_guard":
        "the tail rate test is gone, so its anneal-window guard has nothing to "
        "guard.",
}


def _parse_val_guard_column(value: Any) -> str:
    """`stopping.val_guard_column`: "ema" (default) or "live". Refused at parse
    time so a typo cannot silently leave the guard on the EMA column."""
    col = str(value).lower()
    if col not in ("ema", "live"):
        raise ValueError(f"stopping.val_guard_column must be 'ema' or 'live'; got {value!r}")
    return col


def _reject_retired_stopping_keys(stopb: dict) -> None:
    found = [k for k in stopb if k in _RETIRED_STOPPING_KEYS]
    if not found:
        return
    detail = "\n".join(f"  - {k}: {_RETIRED_STOPPING_KEYS[k]}" for k in found)
    raise ValueError(
        "training.stopping carries knobs retired on 2026-08-26:\n" + detail +
        "\n\nThe schedule owns the horizon: set `num_steps` (and `hold_steps` / "
        "`anneal_steps` so the anneal ends at the cap). The only remaining "
        "val-based stop is the divergence guard: val_guard_k_sigma, "
        "val_guard_patience, val_guard_window, val_guard_min_rel_delta, "
        "val_guard_min_steps. Delete the retired keys to launch."
    )


def _build_train_config(cfg: dict) -> TrainConfig:
    tk = cfg.get("training", {})
    val = tk.get("validation", {})
    post = tk.get("posterior_monitor", {})
    resume = tk.get("resume", {})
    onl = tk.get("online", {})
    pstop = tk.get("posterior_stop", {}) or {}
    tarp = tk.get("tarp", {}) or {}
    stopb = tk.get("stopping", {}) or {}
    _reject_retired_stopping_keys(stopb)
    return TrainConfig(
        data_root=cfg["data_root"],
        split_train=tk.get("split_train", "train"),
        split_val=tk.get("split_val"),
        online_mode=bool(tk.get("online_mode", False)),
        save_dir=cfg.get("save_dir", f"{cfg['data_root']}/checkpoints"),

        # online streaming (online_mode=True)
        online_stream_root=onl.get("stream_root"),
        online_val_stream=bool(onl.get("val_stream", True)),
        online_watchdog_timeout=float(onl.get("watchdog_timeout", 600.0)),
        online_poll_interval=float(onl.get("poll_interval", 0.1)),
        online_stable_for_seconds=float(onl.get("stable_for_seconds", 0.5)),
        online_setup_timeout=float(onl.get("setup_timeout", 3600.0)),
        online_telemetry=bool(onl.get("telemetry", True)),
        online_replay_k=int(onl.get("replay_k", 1)),
        online_replay_reservoir_gb=float(onl.get("replay_reservoir_gb", 32.0)),
        online_max_acquire_shards=int(onl.get("max_acquire_shards", 8)),

        # optimization
        num_steps=int(tk.get("num_steps", 30000)),
        batch_size=int(tk.get("batch_size", 256)),
        learning_rate=float(tk.get("learning_rate", 3e-4)),
        min_learning_rate=float(tk.get("min_learning_rate", 1e-5)),
        warmup_steps=int(tk.get("warmup_steps", 500)),
        use_cosine_lr=bool(tk.get("use_cosine_lr", True)),
        lr_schedule_kind=str(tk.get("lr_schedule_kind", "cosine")),
        cooldown_start_step=(
            None if tk.get("cooldown_start_step") is None
            else int(tk["cooldown_start_step"])
        ),
        cooldown_steps=int(tk.get("cooldown_steps", 0)),
        # "hold_anneal" geometry + its stopping block.
        hold_steps=int(tk.get("hold_steps", 0)),
        anneal_steps=int(tk.get("anneal_steps", 0)),
        anneal_shape=str(tk.get("anneal_shape", "one_minus_sqrt")),
        # `stopping:` is the val DIVERGENCE guard (hold_anneal only) and nothing
        # else; the retired keys are refused by `_reject_retired_stopping_keys`.
        val_guard_k_sigma=float(stopb.get("val_guard_k_sigma", 2.0)),
        val_guard_patience=int(stopb.get("val_guard_patience", 20)),
        val_guard_window=int(stopb.get("val_guard_window", 40)),
        val_guard_min_rel_delta=float(stopb.get("val_guard_min_rel_delta", 0.0)),
        val_guard_min_steps=int(stopb.get("val_guard_min_steps", 0)),
        val_guard_column=_parse_val_guard_column(stopb.get("val_guard_column", "ema")),
        tarp_steps=[int(x) for x in (tarp.get("steps") or [])],
        tarp_n_trials=int(tarp.get("n_trials", 64)),
        tarp_n_post=int(tarp.get("n_post", 64)),
        tarp_obs_chunk=int(tarp.get("obs_chunk", 32)),
        tarp_tol=float(tarp.get("tol", 0.10)),
        tarp_k_sigma=float(tarp.get("k_sigma", 1.0)),
        tarp_max_seconds=float(tarp.get("max_seconds", 0.0)),
        tarp_statistic=str(tarp.get("statistic", "var")),
        # `posterior_stop:` block: the posterior-vs-reference cooldown trigger.
        # YAML 1.1 parses a bare `mode: off` as the BOOLEAN False, and
        # `str(False).lower()` is "false", which fails loop.py's `== "off"` test
        # and silently costs the free `post_width_ratio` column. Normalise it.
        posterior_stop_mode=("off" if pstop.get("mode", "off") is False
                             else str(pstop.get("mode", "off"))),
        posterior_stop_target=float(pstop.get("target", 0.35)),
        posterior_stop_window=int(pstop.get("window", 8)),
        posterior_stop_min_rate=float(pstop.get("min_rate", 0.015)),
        posterior_stop_patience=int(pstop.get("patience", 2)),
        posterior_stop_min_steps=int(pstop.get("min_steps", 100000)),
        clip_max_norm=float(tk.get("clip_max_norm", 1.0)),
        grad_clip_kind=str(tk.get("grad_clip_kind", "global_norm")),
        weight_decay=float(tk.get("weight_decay", 0.0)),
        seed=int(tk.get("seed", 0)),

        # parameter (Polyak) weight EMA (collapse guardrail)
        param_ema_decay=(
            float(tk["param_ema_decay"]) if tk.get("param_ema_decay") is not None else None
        ),
        param_ema_warmup_steps=int(tk.get("param_ema_warmup_steps", 0)),
        use_ema_for_sampling=bool(tk.get("use_ema_for_sampling", False)),

        # architecture
        embedder_cls_name=tk.get("embedder_cls_name", "GlobalUNet1DEmbedder"),
        embedder_kwargs=dict(tk.get("embedder_kwargs", {})),
        token_dim=int(tk.get("token_dim", 128)),
        condition_token_dim=int(tk.get("condition_token_dim", 16)),
        time_embedding_dim=int(tk.get("time_embedding_dim", 128)),
        num_heads=int(tk.get("num_heads", 4)),
        num_layers=int(tk.get("num_layers", 4)),
        attn_size=int(tk.get("attn_size", 32)),
        widening_factor=int(tk.get("widening_factor", 4)),

        # SDE
        sde_name=tk.get("sde_name", "vpsde"),
        beta_min=float(tk.get("beta_min", 0.01)),
        beta_max=float(tk.get("beta_max", 10.0)),
        sigma_min=float(tk.get("sigma_min", 0.01)),
        sigma_max=float(tk.get("sigma_max", 10.0)),
        scale_min=(float(tk["scale_min"]) if "scale_min" in tk else None),
        T_min=float(tk.get("T_min", 1e-5)),
        T_max=float(tk.get("T_max", 1.0)),
        log_uniform_t=bool(tk.get("log_uniform_t", False)),
        t_sampling_kind=str(tk.get("t_sampling_kind", "uniform")),
        karras_p_mean=float(tk.get("karras_p_mean", -1.2)),
        karras_p_std=float(tk.get("karras_p_std", 1.2)),
        logit_normal_mean=float(tk.get("logit_normal_mean", 0.0)),
        logit_normal_std=float(tk.get("logit_normal_std", 1.0)),

        # loss + masks
        rebalance_loss=bool(tk.get("rebalance_loss", True)),
        attention_mask_mode=str(tk.get("attention_mask_mode", "full")),
        conditioning_mode=str(tk.get("conditioning_mode", "posterior")),
        conditioning_kwargs=dict(tk.get("conditioning_kwargs", {})),
        # None = auto (heads only when conditioning_mode != "posterior").
        emit_data_score_heads=(
            bool(tk["emit_data_score_heads"])
            if tk.get("emit_data_score_heads") is not None else None
        ),

        # loss weighting
        weight_fn_kind=str(tk.get("weight_fn_kind", "default")),
        min_snr_gamma=float(tk.get("min_snr_gamma", 5.0)),

        # objectives (defaults: the DSM objective on the `sde_name` SDE)
        objective=str(tk.get("objective", "dsm")),
        path_kind=str(tk.get("path_kind", "vp_equiv")),
        score_parameterization=str(tk.get("score_parameterization", "denoiser")),
        sampler_kind=(str(tk["sampler_kind"]) if tk.get("sampler_kind") else None),
        ot_sigma_min=float(tk.get("ot_sigma_min", 1e-4)),
        dual_score_weight=float(tk.get("dual_score_weight", 1.0)),
        dual_velocity_weight=float(tk.get("dual_velocity_weight", 1.0)),
        dual_loss_balance=str(tk.get("dual_loss_balance", "ema_norm")),
        dual_loss_ema_decay=float(tk.get("dual_loss_ema_decay", 0.99)),
        minibatch_ot=bool(tk.get("minibatch_ot", False)),

        # preprocessing
        z_score_data=bool(tk.get("z_score_data", True)),
        normalize_by_ref_psd=bool(tk.get("normalize_by_ref_psd", True)),
        # Default True to match `core.metadata.PreprocessingConfig`; see the
        # note on TrainConfig.normalize_params.
        normalize_params=bool(tk.get("normalize_params", True)),
        n_bootstrap=int(tk.get("n_bootstrap", 2048)),

        # validation / early stopping
        validation_every=int(val.get("validation_every", 500)),
        val_n_batches=int(val.get("val_n_batches", 10)),
        val_error_ratio=float(val.get("val_error_ratio", 1.1)),
        stop_early_count=int(val.get("stop_early_count", 10)),
        save_best_checkpoint=bool(val.get("save_best_checkpoint", True)),
        validation_fraction=float(val.get("validation_fraction", 0.0)),
        val_plateau_patience=int(val.get("plateau_patience", 0)),
        val_plateau_min_delta=float(val.get("plateau_min_delta", 0.0)),
        val_plateau_ema_decay=float(val.get("plateau_ema_decay", 0.9)),
        best_select_on_ema=bool(val.get("best_select_on_ema", False)),
        # the validation ESTIMATOR; see TrainConfig for the rationale
        val_t_grid=str(val.get("val_t_grid", "random")),
        val_strat_column=bool(val.get("val_strat_column", True)),
        val_anchor_n=int(val.get("val_anchor_n", 0)),
        val_anchor_split=str(val.get("val_anchor_split", "test")),
        val_decision_source=str(val.get("val_decision_source", "online")),

        # posterior width monitor
        posterior_check_every=int(post.get("every", 0)),
        posterior_check_n_samples=int(post.get("n_samples", 50)),
        # Accepts `obs_idx: 9` or `obs_idx: [0, 9]`. A scalar is preserved AS a
        # scalar (not wrapped), which keeps the column names unprefixed; see
        # TrainConfig.posterior_check_obs_idx.
        posterior_check_obs_idx=_parse_obs_idx(post.get("obs_idx", 0)),

        # resume. `auto: true` (off unless the config sets it) picks up
        # `<save_dir>/checkpoint_latest.pkl` when it exists and `from` is unset,
        # which makes a Slurm requeue resume instead of silently restarting
        # from step 0. An explicit `from` always wins.
        resume_from=_resolve_resume_from(resume, cfg),
        resume_optimizer=bool(resume.get("optimizer", True)),

        # sampler config (used by posterior monitor + inference)
        sampler=_build_sampler_config(tk.get("sampler")),
        # Delegated to the one parser (which also rejects unknown keys), for
        # the reason given in `cli/common.py`'s preprocessing block: re-listing
        # the fields here would silently drop every key added later.
        gaps=GapAugmentConfig.from_dict(tk.get("gaps")),

        # logging
        log_every=int(tk.get("log_every", 100)),
        checkpoint_every=int(tk.get("checkpoint_every", 2000)),
        keep_checkpoints=int(tk.get("keep_checkpoints", 5)),

        # calibration-based checkpoint capture
        calib_tracker=bool(tk.get("calib_tracker", False)),
        calib_metric=str(tk.get("calib_metric", "tarp")),
        calib_min_step=int(tk.get("calib_min_step", 0)),

        # runtime visibility
        logging=_build_logging_config(tk.get("logging")),
    )


def _wait_for_producer_sentinel(tcfg: TrainConfig) -> dict:
    """Block until the producer's `<data_root>/.online_setup_done` sentinel exists.

    Online mode only. The producer writes ALL persistent sidecars (metadata.json,
    zscore_stats.npz, matrix_whitening.npz, reference/obs, the test shard) during
    its Phase A and writes this sentinel only afterwards (once
    `online.ready_shards` train shards have landed). The trainer therefore MUST
    wait for it before reading ANY sidecar (metadata.json included): otherwise it
    races the producer and dies on a missing file. Returns the parsed sentinel dict (carries `"val"`).
    """
    import json
    import time

    sentinel = Path(tcfg.data_root) / ".online_setup_done"
    deadline = time.time() + float(tcfg.online_setup_timeout)
    waited = False
    while True:
        if sentinel.exists():
            try:
                return dict(json.loads(sentinel.read_text()))
            except Exception:
                return {}
        if time.time() > deadline:
            raise TimeoutError(
                f"online_mode: producer sentinel {sentinel} did not appear within "
                f"{tcfg.online_setup_timeout}s. Is the producer running and pointed "
                f"at data_root={tcfg.data_root}?"
            )
        if not waited:
            print(f"[online] waiting for producer setup sentinel {sentinel} ...", flush=True)
            waited = True
        time.sleep(1.0)


def _build_online_readers(
    tcfg: TrainConfig,
    sentinel: dict | None = None,
) -> tuple[OnlineTmpfsShardReader, OnlineTmpfsShardReader | None]:
    """Build the train (and optional val) online readers for `online_mode`.

    `sentinel` is the parsed `.online_setup_done` dict (from
    `_wait_for_producer_sentinel`); if None, this waits for it first. Train
    shards stream from `<stream_root>/train`; the never-repeating val stream (if
    the producer enabled it) streams from `<stream_root>/val`. Both are
    deleted-on-read; persistent sidecars are read from `data_root`.
    """
    if sentinel is None:
        sentinel = _wait_for_producer_sentinel(tcfg)

    data_root = Path(tcfg.data_root)
    stream_root = (
        Path(tcfg.online_stream_root)
        if tcfg.online_stream_root is not None
        else data_root / "stream"
    )
    val_available = bool(sentinel.get("val", False))

    reader = OnlineTmpfsShardReader(
        data_root,
        shard_dir=stream_root / "train",
        poll_interval=tcfg.online_poll_interval,
        stable_for_seconds=tcfg.online_stable_for_seconds,
        watchdog_timeout=tcfg.online_watchdog_timeout,
        # Bounded replay is a TRAIN-stream-only feature; the val reader below
        # keeps the default replay_k=1 so validation stays never-repeating.
        replay_k=tcfg.online_replay_k,
        replay_reservoir_gb=tcfg.online_replay_reservoir_gb,
        max_acquire_shards=tcfg.online_max_acquire_shards,
    )
    replay_str = (
        f" (replay k={tcfg.online_replay_k}, "
        f"reservoir {tcfg.online_replay_reservoir_gb:g}GB)"
        if tcfg.online_replay_k > 1 else ""
    )
    print(f"[online] train stream: {stream_root / 'train'}{replay_str}", flush=True)

    val_reader: OnlineTmpfsShardReader | None = None
    if tcfg.online_val_stream and val_available and tcfg.validation_every > 0:
        val_reader = OnlineTmpfsShardReader(
            data_root,
            shard_dir=stream_root / "val",
            poll_interval=tcfg.online_poll_interval,
            stable_for_seconds=tcfg.online_stable_for_seconds,
            watchdog_timeout=tcfg.online_watchdog_timeout,
            # One shard per pass: `validation_step` abandons its generator
            # after `val_n_batches`, so anything acquired beyond the current
            # need would be deleted UNREAD (simulated, then thrown away). With
            # a 1-shard cap the reader fetches exactly on demand.
            max_acquire_shards=1,
        )
        print(f"[online] val stream: {stream_root / 'val'} (never-repeating)", flush=True)
    elif tcfg.online_val_stream and tcfg.validation_every > 0 and not val_available:
        # FATAL: the train config asks for validation but the producer created no
        # val stream. Carrying on would silently select `checkpoint_best` on the raw
        # single-batch train loss (`BestTracker`'s fallback when no val arrives),
        # i.e. on the minimum of a noisy series, and the end-of-training
        # diagnostics would run on that checkpoint.
        #
        # The usual cause is a config split: the trainer's `online.val_stream` is in
        # the TRAIN yaml, but the producer's `online.val_fraction` is in the SIM
        # yaml (default 0 when its `online:` block is missing).
        raise RuntimeError(
            "[online] the train config requests validation "
            f"(online.val_stream=True, validation_every={tcfg.validation_every}) but "
            f"the producer created no val stream at {stream_root / 'val'}.\n"
            "  Cause: `online.val_fraction` in the SIM config is 0 or its `online:` "
            "block is missing entirely. Set `online.val_fraction: 0.05` there.\n"
            "  Refusing to continue: without validation, `checkpoint_best` is selected "
            "on the raw single-batch train loss, which for the DSM objective is pure "
            "noise (measured batch scatter 0.64 nats against a 0.47-nat drift over the "
            "second half of run46) and parked run46's shipping checkpoint at 36% of "
            "training.\n"
            "  To train deliberately without validation, set "
            "`training.online.val_stream: false` in the train config; then "
            "`save_best_checkpoint` is understood to mean the train-loss proxy."
        )
    else:
        print(
            "[online] validation disabled (producer val stream "
            f"{'present' if val_available else 'absent'}, "
            f"online_val_stream={tcfg.online_val_stream}, "
            f"validation_every={tcfg.validation_every})",
            flush=True,
        )
    return reader, val_reader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a simformer.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from", default=None,
                        help="Optional path to a checkpoint to resume from (overrides config).")
    parser.add_argument("--stream-root", default=None,
                        help="Online mode: node-local tmpfs root shared with the "
                             "producer (overrides training.online.stream_root). The "
                             "trainer reads <stream-root>/train and <stream-root>/val.")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    tcfg = _build_train_config(cfg)
    if args.stream_root:
        from dataclasses import replace as _replace
        tcfg = _replace(tcfg, online_stream_root=args.stream_root)
    # Probes block, parsed late since `probes:` lives at the same
    # nesting level as logging/sampler/etc. inside `training:`.
    from ..training.probes import parse_probes_config
    tk = cfg.get("training", {})
    tcfg.probes = parse_probes_config(tk.get("probes"))
    # End-of-training diagnostics block.
    from .diagnostics import parse_diagnostics_config
    tcfg.diagnostics = parse_diagnostics_config(tk.get("diagnostics"))
    if args.resume_from:
        from dataclasses import replace
        tcfg = replace(tcfg, resume_from=args.resume_from)

    # Online mode: the producer writes metadata.json + the other sidecars during
    # its Phase A, concurrently with this process. Wait for its setup-done
    # sentinel BEFORE reading any sidecar, or we race it and die on a missing
    # metadata.json (the launcher starts both jobs together).
    online_sentinel = _wait_for_producer_sentinel(tcfg) if tcfg.online_mode else None

    metadata = read_metadata_sidecar(tcfg.data_root)
    ref_log_psd = None
    ref_path = Path(tcfg.data_root) / "ref_log_psd.npy"
    if ref_path.exists():
        ref_log_psd = _load_reference_log_psd(ref_path)

    val_reader = None
    if tcfg.online_mode:
        reader, val_reader = _build_online_readers(tcfg, online_sentinel)
    else:
        # Offline training (`online_mode: false`): a finite dataset on disk, as in
        # the README quickstart.
        full = OfflineShardReader(
            tcfg.data_root, split=tcfg.split_train, shuffle=True, repeat=True,
        )
        if tcfg.split_val:
            # Explicit pre-split val directory takes precedence over the
            # in-trainer fractional split.
            reader = full
            val_reader = OfflineShardReader(
                tcfg.data_root, split=tcfg.split_val, shuffle=True, repeat=True,
            )
        elif tcfg.validation_fraction > 0.0:
            # In-trainer split (`validation_fraction > 0`): carve off the first
            # `validation_fraction` of shards as a held-out val set.
            reader, val_reader = full.train_val_split(tcfg.validation_fraction)
            n_val = len(val_reader._shard_paths)
            n_train = len(reader._shard_paths)
            print(
                f"[split] in-trainer val: {n_val} val shards / {n_train} train shards "
                f"(validation_fraction={tcfg.validation_fraction})",
                flush=True,
            )
        else:
            reader = full

    # Lazy import: `training.loop` needs the simformer-env-only packages
    # (haiku, probjax, scoresbibm).
    from ..training.loop import train

    ckpt = train(tcfg, reader, metadata, ref_log_psd=ref_log_psd, val_reader=val_reader)
    print(f"Training complete at step {ckpt.step}; checkpoints in {tcfg.save_dir}")

    # Optional end-of-training diagnostics in the same process.
    diag_cfg = getattr(tcfg, "diagnostics", None)
    if diag_cfg is not None and diag_cfg.enabled and diag_cfg.run_after_training:
        from .diagnostics import run_diagnostics
        try:
            # `sweep_mode` / `obs_chunk` come from the diagnostics block; both
            # default to the legacy two-loop path.
            run_diagnostics(
                tcfg.save_dir, diag_cfg, data_root=tcfg.data_root,
                sweep_mode=getattr(diag_cfg, "sweep_mode", "legacy"),
                obs_chunk=int(getattr(diag_cfg, "obs_chunk", 32)),
            )
        except Exception as exc:
            print(f"[train] diagnostics driver failed: {exc!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

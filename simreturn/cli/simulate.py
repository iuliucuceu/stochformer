"""CLI: generate a dataset. Run in the backgrounds conda env.

Writes a finite offline dataset, or with `--online` runs the online producer
(`simulator.online_producer.run_producer`) for a concurrent trainer.

Usage:
    python -m simreturn.cli.simulate --config <sim.yaml>             (keys: CONFIG.md)
    python -m simreturn.cli.simulate --config <sim.yaml> --online

YAML keys: the run keys read here (run_id, data_root, n_samples, split,
shard_size, seed, sim_chunk_size, logging, contractions, checks, test_shards,
eryn, online) and the physics blocks read by `common.materialise_metadata`
(schema, freq, noise, galaxy, cosmo, glitch, mbhb, orbits, preprocessing,
reference, segments, simulator, channels, tdi_gen, t0_seconds).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# backgrounds' jit'd noise PSDs underflow to zero in float32 (LISA PSDs
# live around 1e-40; `psd_hertz / central_freq²` with central_freq≈2.8e14
# falls below float32's ~1e-38 normal range). Enable x64 BEFORE any other
# jax-using import so every jit compiled downstream runs in float64.
import jax
jax.config.update("jax_enable_x64", True)

from .common import load_yaml, materialise_metadata


def _build_sim_run_options(block: dict | None, contractions: dict | None = None):
    """Parse the YAML `logging:` sub-block into a SimRunOptions dataclass.

    `contractions` comes from the config's own top-level `contractions:` block:
    `None` or `{enabled: false}` (the default) leaves the physics contraction
    block unbuilt.

    `beta_mosa` takes an int, a list of ints, or the string "all";
    `betas` takes an explicit grid that overrides `n_beta`/`beta_range`. Both are
    normalised HERE rather than deep in the builder so a typo fails at config
    parse time, before a multi-hour producer run starts. The selection itself is
    validated against the block's own `mosa_ids` by
    `data.contractions.resolve_beta_mosas`, which needs the built basis and
    therefore cannot run here.
    """
    from ..simulator.offline_writer import SimRunOptions

    c = None
    if contractions and bool(contractions.get("enabled", False)):
        c = {k: v for k, v in contractions.items() if k != "enabled"}
        if "beta_range" in c:
            c["beta_range"] = tuple(float(x) for x in c["beta_range"])
        if "mosa_ids" in c:
            c["mosa_ids"] = tuple(int(x) for x in c["mosa_ids"])
        if "betas" in c and c["betas"] is not None:
            c["betas"] = tuple(float(x) for x in c["betas"])
        bm = c.get("beta_mosa", None)
        if isinstance(bm, str):
            if bm.lower() != "all":
                raise ValueError(
                    f"contractions.beta_mosa as a string must be 'all'; got {bm!r}."
                )
            c["beta_mosa"] = "all"
        elif isinstance(bm, (list, tuple)):
            c["beta_mosa"] = tuple(int(x) for x in bm)
        elif bm is not None:
            c["beta_mosa"] = int(bm)
    if not block:
        return SimRunOptions(contractions=c)
    return SimRunOptions(
        pacer_every_seconds=float(block.get("pacer_every_seconds", 10.0)),
        print_jit_compile_time=bool(block.get("print_jit_compile_time", True)),
        print_chunk_memory=bool(block.get("print_chunk_memory", True)),
        free_disk_check=bool(block.get("free_disk_check", True)),
        nan_inf_guard=bool(block.get("nan_inf_guard", True)),
        contractions=c,
    )


def _parse_presets(block: Any) -> tuple[str, ...] | None:
    """`test_shards.presets` -> a validated preset-order tuple, or None.

    `None` / absent / empty keeps the package order
    (`core.reference_obs.REFERENCE_PRESET_ORDER`).

    Validated here, at config parse time, rather than in the writer, where an
    unknown name would raise only deep inside Phase A, after the shards are
    already being produced. Duplicates are refused too: each hardcoded obs index
    must name a distinct preset.
    """
    from ..core.reference_obs import list_presets

    if block is None:
        return None
    if isinstance(block, str):
        block = [block]
    names = tuple(str(x) for x in block)
    if not names:
        return None
    known = set(list_presets())
    bad = [n for n in names if n not in known]
    if bad:
        raise ValueError(
            f"test_shards.presets names unknown preset(s) {bad}; known: "
            f"{sorted(known)}. Add it to `core/reference_obs.py:_PRESETS`."
        )
    if len(set(names)) != len(names):
        raise ValueError(
            f"test_shards.presets has duplicates ({names}); each hardcoded obs "
            "index must name a distinct preset."
        )
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate an offline simreturn dataset.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--online", action="store_true",
                        help="Run as a tmpfs producer instead of a finite offline writer.")
    parser.add_argument("--max-shards", type=int, default=None,
                        help="Upper bound on TRAIN shards produced (online mode only).")
    parser.add_argument("--stream-root", default=None,
                        help="Online mode: node-local tmpfs root for the deleted-on-read "
                             "train/val streams (overrides the `online.stream_root` YAML key). "
                             "Train -> <stream-root>/train, val -> <stream-root>/val.")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    metadata = materialise_metadata(cfg)
    root = Path(cfg.get("data_root", f"./runs/{cfg['run_id']}"))
    root.mkdir(parents=True, exist_ok=True)

    sim_chunk_size_raw = cfg.get("sim_chunk_size")
    sim_chunk_size = int(sim_chunk_size_raw) if sim_chunk_size_raw is not None else None
    opts = _build_sim_run_options(cfg.get("logging"), cfg.get("contractions"))
    from ..simulator.checks import parse_checks_config
    from ..simulator.designed_obs import parse_designed_obs
    from ..simulator.offline_writer import EryRunConfig, TestShardsConfig
    checks_cfg = parse_checks_config(cfg.get("checks"))
    ts_block = cfg.get("test_shards") or {}
    # Backward-compat: the legacy `n_obs: K` key meant "K hardcoded fiducial
    # obs, no prior draws". Treat it as `n_hardcoded=K, n_prior_draws=0` so
    # old YAMLs keep working bit-identically. New YAMLs should use the
    # explicit `n_hardcoded` / `n_prior_draws` keys.
    if "n_obs" in ts_block and (
        "n_hardcoded" in ts_block or "n_prior_draws" in ts_block
    ):
        raise ValueError(
            "test_shards: cannot mix legacy `n_obs` with `n_hardcoded` / "
            "`n_prior_draws`. Drop `n_obs` and use the explicit pair."
        )
    if "n_obs" in ts_block:
        ts_n_hardcoded = int(ts_block["n_obs"])
        ts_n_prior_draws = 0
    else:
        ts_n_hardcoded = int(ts_block.get("n_hardcoded", 5))
        ts_n_prior_draws = int(ts_block.get("n_prior_draws", 5))
    test_shards_cfg = TestShardsConfig(
        enabled=bool(ts_block.get("enabled", False)),
        n_samples=int(ts_block.get("n_samples", 256)),
        n_hardcoded=ts_n_hardcoded,
        n_prior_draws=ts_n_prior_draws,
        glitch_on_prior_draws=bool(ts_block.get("glitch_on_prior_draws", True)),
        mbhb_on_prior_draws=bool(ts_block.get("mbhb_on_prior_draws", True)),
        gap_n_chunks=int(ts_block.get("gap_n_chunks", 2)),
        # Explicitly designed observations. `parse_designed_obs` REJECTS
        # unknown keys rather than ignoring them, because a typo in
        # `force_glitched_chunks` would silently yield an ordinary rate-driven draw
        # and turn the multiplicity ladder into a ladder of identical rungs.
        designed=parse_designed_obs(ts_block.get("designed")),
        # Per-run preset ORDER, validated against `_PRESETS` at parse time (see
        # `_parse_presets`). Absent -> None -> the package order.
        presets=_parse_presets(ts_block.get("presets")),
        # An explicit theta file for the prior-draw block (tilted SBC), and a
        # noise-seed offset. Absent -> None / 0: theta from the prior, default
        # seeds. See `TestShardsConfig`.
        theta_file=(str(ts_block["theta_file"]) if ts_block.get("theta_file") else None),
        obs_seed_offset=int(ts_block.get("obs_seed_offset", 0) or 0),
    )

    ery_block = cfg.get("eryn") or {}
    eryn_cfg = EryRunConfig(
        enabled=bool(ery_block.get("enabled", False)),
        concurrent=bool(ery_block.get("concurrent", False)),
        n_obs=int(ery_block.get("n_obs", 7)),
        n_walkers=int(ery_block.get("n_walkers", 32)),
        n_temps=int(ery_block.get("n_temps", 10)),
        n_steps=int(ery_block.get("n_steps", 5000)),
        burn_in=int(ery_block.get("burn_in", 1000)),
        seed=int(ery_block.get("seed", 0)),
        # Persisting eryn's whole HDF5 backend is OPT-IN: it runs to gigabytes per
        # observation. The per-move acceptance that goes into every posterior npz
        # needs no knob (reference.runners._eryn_sampler_diagnostics).
        save_backend=bool(ery_block.get("save_backend", False)),
        backend_compression=ery_block.get("backend_compression", "gzip"),
        # Both default to None = eryn's own defaults. See
        # `reference.runners.run_eryn_mcmc` for why they exist and
        # `build_eryn_moves` for the `moves` spec grammar.
        tempering_kwargs=(
            dict(ery_block["tempering_kwargs"])
            if ery_block.get("tempering_kwargs") else None
        ),
        moves=(list(ery_block["moves"]) if ery_block.get("moves") else None),
        # Defaults: prior start, no thinning. See EryRunConfig for why
        # truth-start is what makes the ladder work here, and what it costs in
        # what the chain can testify to.
        init_at_truth=bool(ery_block.get("init_at_truth", False)),
        init_scale=float(ery_block.get("init_scale", 0.1)),
        thin=int(ery_block.get("thin", 1)),
        # None = the first-`n_obs` rule. See
        # EryRunConfig for why "the first five" is the wrong five on a spline
        # noise schema. `_run_eryn_reference` refuses a length that disagrees
        # with `n_obs`.
        obs_indices=(
            tuple(int(i) for i in ery_block["obs_indices"])
            if ery_block.get("obs_indices") else None
        ),
    )

    if args.online:
        from ..simulator.online_producer import (
            DEFAULT_TRAIN_SEED_OFFSET,
            DEFAULT_VAL_SEED_OFFSET,
            run_producer,
        )
        onl = cfg.get("online") or {}
        stream_root = args.stream_root or onl.get("stream_root")
        run_producer(
            root=root, metadata=metadata,
            stream_root=stream_root,
            shard_size=int(cfg.get("shard_size", 256)),
            seed=int(cfg.get("seed", 0)),
            sim_chunk_size=sim_chunk_size,
            opts=opts,
            val_fraction=float(onl.get("val_fraction", 0.0)),
            # Back-compat: legacy `max_pending_shards` maps to the train buffer.
            max_pending_train=int(
                onl.get("max_pending_train", cfg.get("max_pending_shards", 32))
            ),
            # Byte-based train bank; overrides the shard count when set.
            max_pending_train_gb=(
                float(onl["max_pending_train_gb"])
                if onl.get("max_pending_train_gb") is not None else None
            ),
            max_pending_val=int(onl.get("max_pending_val", 8)),
            ready_shards=int(onl.get("ready_shards", 2)),
            poll_interval=float(onl.get("poll_interval", 0.25)),
            max_shards=args.max_shards,
            test_shards_cfg=test_shards_cfg,
            eryn_cfg=eryn_cfg,
            checks_cfg=checks_cfg,
            train_seed_offset=int(onl.get("train_seed_offset", DEFAULT_TRAIN_SEED_OFFSET)),
            val_seed_offset=int(onl.get("val_seed_offset", DEFAULT_VAL_SEED_OFFSET)),
            telemetry=bool(onl.get("telemetry", True)),
            orbits_root=root,
            # Overlap the host pack+write half of each shard with the GPU sim
            # of the next one (0 = synchronous producer).
            writer_threads=int(onl.get("writer_threads", 0)),
            # Whiten + decompose matrix9_xyz on the producer GPU, as the
            # segmented layouts do. `online.device_pack: false` keeps the host
            # path.
            device_pack=bool(onl.get("device_pack", True)),
            # Physics gate on the packed block before publish. ON by
            # default; `online.pack_integrity: {enabled: false}` disables it,
            # and `max_abs_coherence` / `max_log10_diag` override the bounds.
            pack_integrity=onl.get("pack_integrity"),
            max_integrity_resim=int(onl.get("max_integrity_resim", 2)),
        )
    else:
        from ..simulator.offline_writer import generate_and_save_dataset
        total = generate_and_save_dataset(
            root=root, metadata=metadata,
            n_samples=int(cfg["n_samples"]),
            split=cfg.get("split", "train"),
            shard_size=int(cfg.get("shard_size", 1024)),
            seed=int(cfg.get("seed", 0)),
            orbits_root=root,
            sim_chunk_size=sim_chunk_size,
            opts=opts,
            checks_cfg=checks_cfg,
            test_shards_cfg=test_shards_cfg,
            eryn_cfg=eryn_cfg,
        )
        print(f"Wrote {total} samples to {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

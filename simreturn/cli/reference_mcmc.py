"""CLI: standalone eryn reference-posterior pass (CPU-only by default).

Runs the SAME eryn PT-MCMC stage the offline writer runs
(`offline_writer._run_eryn_reference`), but as its OWN process so an online
producer/trainer pair never blocks on it. Intended use: the launcher starts
this as a third, CPU-only process next to the GPU producer and GPU trainer;
it waits for the producer's Phase-A sentinel (which guarantees the
full `reference/obs*.npz` bundle is on disk), then writes
`<data_root>/reference/posterior_mcmc_obs<i>.npz` one obs at a time. The
in-training corner-snapshot probe re-resolves references on every invocation,
so the MCMC overlays appear on the corner plots as each posterior lands
mid-training. Existing posteriors are skipped (resume-safe), matching the
offline writer's behaviour.

Gating: runs only when the sim YAML sets `eryn.concurrent: true` (or with
`--force`); exits 0 immediately otherwise, so a launcher can invoke it
unconditionally. `eryn.enabled` (the BLOCKING pass inside Phase A) is ignored
here.

Run in the backgrounds env. CPU is forced via JAX_PLATFORMS unless the caller
explicitly set it: the GPUs belong to the producer and the trainer.

Usage:
    python -m simreturn.cli.reference_mcmc --config <sim.yaml>
    python -m simreturn.cli.reference_mcmc --config <sim.yaml> --no-wait   # offline data_root, post-hoc
    # Fill in specific missing posteriors on a finished run (existing ones
    # are skipped by default; add --no-skip-existing to redo them):
    python -m simreturn.cli.reference_mcmc --config <sim.yaml> --no-wait --obs 2,3,13
"""

from __future__ import annotations

import os

# MUST precede any jax import: this process shares a node with two GPU-owning
# processes and must never touch a CUDA device.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import time
from pathlib import Path

# Same convention as cli/simulate.py: backgrounds needs x64 (LISA PSDs
# underflow float32); flip it before anything jit-compiles.
import jax
jax.config.update("jax_enable_x64", True)

from .common import load_yaml, materialise_metadata

SETUP_SENTINEL_FILENAME = ".online_setup_done"  # producer's Phase-A-done marker


def _wait_for_obs_bundle(root: Path, timeout: float) -> None:
    """Block until the producer's setup sentinel appears (Phase A complete).

    The sentinel is written only after ALL Phase-A sidecars (including the
    complete `reference/obs*.npz` bundle) are on disk, so waiting on it (and
    not on the obs files themselves) avoids racing a half-written bundle and
    silently clamping `n_obs` to the files that happened to exist.
    """
    sentinel = root / SETUP_SENTINEL_FILENAME
    deadline = time.time() + float(timeout)
    waited = False
    while not sentinel.exists():
        if time.time() > deadline:
            raise TimeoutError(
                f"reference_mcmc: producer sentinel {sentinel} did not appear "
                f"within {timeout}s. Is the online producer running on this "
                "data_root? For an offline/post-hoc pass use --no-wait."
            )
        if not waited:
            print(f"[reference_mcmc] waiting for {sentinel} ...", flush=True)
            waited = True
        time.sleep(2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone (CPU) eryn reference-posterior pass.")
    parser.add_argument("--config", required=True, help="Path to the SIM YAML config.")
    parser.add_argument("--wait-timeout", type=float, default=7200.0,
                        help="Max seconds to wait for the producer's Phase-A "
                             "sentinel (default 7200).")
    parser.add_argument("--no-wait", action="store_true",
                        help="Skip the sentinel wait (post-hoc pass on an "
                             "offline/finished data_root).")
    parser.add_argument("--force", action="store_true",
                        help="Run even if the config lacks `eryn.concurrent: true`.")
    parser.add_argument("--n-obs", type=int, default=None,
                        help="Override eryn.n_obs from the config (first n_obs "
                             "obs in NUMERIC index order). Ignored when --obs is given.")
    parser.add_argument("--obs", type=str, default=None,
                        help="Explicit comma-separated obs indices to run, e.g. "
                             "'2,3,4,5,6,7,8,9,13,14'. Default: the first n_obs "
                             "obs files in numeric order.")
    parser.add_argument("--n-steps", type=int, default=None,
                        help="Override eryn.n_steps from the config. Intended for "
                             "re-running a chain that FAILED the convergence gate "
                             "(n_steps/tau_max >= 50 and ESS >= 20000), which is "
                             "reported in each posterior npz's extras as "
                             "`converged` / `gate_reasons`.")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Skip obs whose posterior_mcmc_obs<i>.npz already "
                             "exists (default: on; --no-skip-existing overwrites).")
    args = parser.parse_args(argv)

    obs_indices: list[int] | None = None
    if args.obs is not None:
        try:
            obs_indices = [int(tok) for tok in args.obs.split(",") if tok.strip()]
        except ValueError:
            parser.error(f"--obs must be a comma-separated list of integers, got {args.obs!r}")
        if not obs_indices:
            parser.error("--obs was given but contained no indices")

    cfg = load_yaml(args.config)
    ery_block = cfg.get("eryn") or {}
    if not (bool(ery_block.get("concurrent", False)) or args.force):
        print("[reference_mcmc] eryn.concurrent is not set; nothing to do "
              "(pass --force to run anyway)", flush=True)
        return 0

    # Deferred: importing offline_writer pulls the full sim-side module graph.
    from ..simulator.offline_writer import EryRunConfig, _run_eryn_reference

    ery_cfg = EryRunConfig(
        enabled=True,  # the caller-side gate; _run_eryn_reference doesn't read it
        concurrent=True,
        n_obs=int(args.n_obs if args.n_obs is not None else ery_block.get("n_obs", 7)),
        n_walkers=int(ery_block.get("n_walkers", 32)),
        n_temps=int(ery_block.get("n_temps", 10)),
        # `--n-steps` exists for the convergence gate's remedy: a chain that fails
        # `n_steps/tau_max >= 50` or the ESS floor is re-run LONGER on its own,
        # rather than the whole bundle being re-run or the observation written off.
        n_steps=int(args.n_steps if args.n_steps is not None
                    else ery_block.get("n_steps", 5000)),
        burn_in=int(ery_block.get("burn_in", 1000)),
        seed=int(ery_block.get("seed", 0)),
        # Persisting eryn's whole HDF5 backend is OPT-IN: it runs to gigabytes per
        # observation. The per-move acceptance that goes into every posterior npz
        # needs no knob (reference.runners._eryn_sampler_diagnostics).
        save_backend=bool(ery_block.get("save_backend", False)),
        backend_compression=ery_block.get("backend_compression", "gzip"),
        # The five keys below mirror `cli/simulate`'s eryn block. Both entry points
        # must read the same keys: a key that only one of them reads silently runs
        # the other with eryn's defaults (e.g. the default temperature ladder).
        tempering_kwargs=(
            dict(ery_block["tempering_kwargs"])
            if ery_block.get("tempering_kwargs") else None
        ),
        moves=(list(ery_block["moves"]) if ery_block.get("moves") else None),
        init_at_truth=bool(ery_block.get("init_at_truth", False)),
        init_scale=float(ery_block.get("init_scale", 0.1)),
        thin=int(ery_block.get("thin", 1)),
        # The YAML spelling of `--obs`, so a launcher that invokes this CLI with
        # nothing but `--config` (as a batch launcher does) can still pick the
        # observations.
        # BOTH command-line overrides drop it rather than fight it: `--obs`
        # because it names the observations itself, and `--n-obs` because it
        # asks for the first-n rule, which is what `obs_indices` replaces.
        # `_run_eryn_reference` would otherwise refuse the n_obs mismatch.
        obs_indices=(
            tuple(int(i) for i in ery_block["obs_indices"])
            if (ery_block.get("obs_indices")
                and args.obs is None and args.n_obs is None)
            else None
        ),
    )
    if ery_block.get("obs_indices") and (args.obs is not None or args.n_obs is not None):
        print(
            f"[reference_mcmc] eryn.obs_indices="
            f"{list(ery_block['obs_indices'])} OVERRIDDEN by the command line "
            f"(--obs={args.obs!r}, --n-obs={args.n_obs!r})", flush=True,
        )
    metadata = materialise_metadata(cfg)
    root = Path(cfg.get("data_root", f"./runs/{cfg['run_id']}"))

    t0 = time.time()
    if not args.no_wait:
        _wait_for_obs_bundle(root, args.wait_timeout)
    _sel = obs_indices if obs_indices is not None else ery_cfg.obs_indices
    obs_desc = (
        f"obs={','.join(str(i) for i in _sel)}"
        if _sel else f"n_obs={ery_cfg.n_obs}"
    )
    print(f"[reference_mcmc] starting eryn pass on {root} "
          f"({obs_desc}, skip_existing={bool(args.skip_existing)}, "
          f"walkers={ery_cfg.n_walkers}, "
          f"temps={ery_cfg.n_temps}, steps={ery_cfg.n_steps}, "
          f"devices={jax.devices()})", flush=True)
    _run_eryn_reference(
        root, metadata, ery_cfg, sim_t0=t0, orbits_root=root,
        obs_indices=obs_indices, skip_existing=bool(args.skip_existing),
    )
    print(f"[reference_mcmc] done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

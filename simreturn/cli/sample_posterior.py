"""CLI: draw posterior samples from a trained checkpoint.

Usage:
    python -m simreturn.cli.sample_posterior --checkpoint runs/X/checkpoint_final.pkl \
        --obs-file runs/X/reference/obs0.npz --n-samples 1000 --out runs/X/posterior.npz
    python -m simreturn.cli.sample_posterior --checkpoint runs/X/checkpoint_final.pkl \
        --obs-index 0 --n-samples 1000 --out runs/X/posterior.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from ..core.reference_obs import fiducial_theta, obs_seed
from ..training.checkpoint import load_checkpoint


def _load_obs_file(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """`(x_obs, theta_true)` from a `.npy` array or a `.npz` archive.

    An archive written by the simulator's reference bundle (`reference/obs<i>.npz`)
    supplies its raw observation `x_raw` and its `theta_true`; any other archive
    must hold exactly one array.
    """
    data = np.load(path)
    if not hasattr(data, "files"):
        return data, None
    with data:
        if "x_raw" in data.files:
            theta = data["theta_true"] if "theta_true" in data.files else None
            return data["x_raw"], theta
        if len(data.files) == 1:
            return data[data.files[0]], None
        raise ValueError(
            f"{path}: an .npz observation needs an `x_raw` array (as in the "
            f"simulator's reference/obs<i>.npz) or exactly one array; found {data.files}."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample posterior from a simformer checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--obs-file", help="Observation: a .npy array, or a .npz archive such as the simulator's "
                                           "reference/obs<i>.npz (its x_raw and theta_true are used).")
    parser.add_argument("--obs-index", type=int, default=None,
                        help="Alternative to --obs-file: generate observation from the simulator at the fiducial theta.")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--num-steps", type=int, default=500)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    ckpt = load_checkpoint(args.checkpoint)
    if args.obs_file is not None:
        x_obs, theta_true = _load_obs_file(args.obs_file)
    else:
        # Requires the backgrounds env: the simulator lives there.
        from ..simulator.offline_writer import build_simulator_context_from_models
        from ..simulator.simulate import simulate_batch_jax
        from ..simulator.templates import make_noise_signal_models
        import jax

        md = ckpt.simulation_metadata
        models = make_noise_signal_models(md, orbits_root=Path(args.checkpoint).parent)
        ctx = build_simulator_context_from_models(models, md)
        theta_true = fiducial_theta(md.schema)
        seed = obs_seed(args.obs_index or 0)
        x_obs = np.asarray(simulate_batch_jax(
            jax.random.PRNGKey(seed), theta_true[None, :], ctx,
            perlink_latents="zero",
        ))[0]

    from ..inference.sampling import sample_posterior
    ps = sample_posterior(
        ckpt, x_obs=x_obs, n_samples=args.n_samples,
        num_steps=args.num_steps, theta_true=theta_true,
    )
    ps.save(args.out)
    print(f"Saved {args.n_samples} posterior samples → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

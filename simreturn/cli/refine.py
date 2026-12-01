#!/usr/bin/env python
"""PAUSED (2026-11-06): post-hoc IS / MCMC refinement against a reference likelihood
(likelihood-correction thread); last used by runs 29-44 (2026-07, via
scripts/science_is_agreement.py and science_guided_is.py); known issues: none
recorded; resume: with inference/guided_flow.py. See DEPRECATED.md.

CLI: refine a simformer posterior against a reference likelihood (backgrounds env).

Post-hoc refinement. Given a simformer `PosteriorSamples` npz and the matching
observation, build the reference likelihood from a run's metadata and either
IS-reweight or MCMC-refine the draws.

    python -m simreturn.cli.refine \
        --posterior runs/<run>/.../posterior_simformer_obs3.npz \
        --obs       runs/<run>/.../obs3.npz \
        --run-dir   runs/<run> \
        --mode is --glitch-mode exact \
        --out       refined_obs3.npz

`--likelihood` is the config-facing selector (matches the sim config's
`reference.likelihood`): `background` (central Wishart), `background_with_glitch`
(L1 non-central, explicit glitch in θ), or `background_with_glitch_marginalized`
(L2; built separately, not here). Default `auto` keeps the legacy `--glitch-mode`
behaviour: `exact`/`series`/`central_augmented` select the L1 sub-method, `none`
uses the plain central Wishart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# x64 before any jax-touching import (backgrounds LISA PSDs underflow in float32).
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--posterior", required=True, help="simformer PosteriorSamples npz")
    p.add_argument("--obs", required=True, help="obs npz with 'x_raw' (n_cg,3,3) complex")
    p.add_argument("--run-dir", required=True, help="run dir with metadata.json + orbits.h5")
    p.add_argument("--mode", choices=["is", "mcmc"], default="is")
    p.add_argument(
        "--likelihood",
        choices=["auto", "background", "background_with_glitch",
                 "background_with_glitch_marginalized"],
        default="auto",
        help="config-facing reference likelihood; 'auto' defers to --glitch-mode (legacy).",
    )
    p.add_argument("--glitch-mode", choices=["none", "exact", "series", "central_augmented"],
                   default="exact",
                   help="L1 sub-method (or 'none' for central Wishart) when --likelihood=auto.")
    p.add_argument("--out", default=None, help="output npz (default: alongside --posterior)")
    p.add_argument("--n-resample", type=int, default=None, help="IS: resample size (default: weighted)")
    p.add_argument("--use-kde", action="store_true",
                   help="IS: force the Gaussian-KDE proposal fallback even if the posterior "
                        "carries an exact PF-ODE log_q (default: use log_q when present).")
    p.add_argument("--n-walkers", type=int, default=64)
    p.add_argument("--n-steps", type=int, default=2000)
    p.add_argument("--burn-in", type=int, default=200)
    p.add_argument("--n-temps", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from simreturn.core.contracts import PosteriorSamples, read_metadata_sidecar
    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.inference.refine import refine

    run_dir = Path(args.run_dir)
    metadata = read_metadata_sidecar(run_dir)
    ps = PosteriorSamples.load(args.posterior)
    with np.load(args.obs, allow_pickle=False) as z:
        x_obs = np.asarray(z["x_raw"])
        theta_true = np.asarray(z["theta_true"], dtype=np.float32) if "theta_true" in z.files else None

    if args.likelihood != "auto":
        # Explicit config-facing selector wins; --glitch-mode is the L1 sub-method.
        sub = args.glitch_mode if args.glitch_mode != "none" else "exact"
        loglik, _ = build_reference_loglikelihood(
            metadata, run_dir, likelihood=args.likelihood,
            glitch_mode=(sub if args.likelihood == "background_with_glitch" else None),
        )
        likelihood_label = args.likelihood
    else:
        # Legacy: --glitch-mode drives it (exact => L1; none => central Wishart).
        glitch_mode = None if args.glitch_mode == "none" else args.glitch_mode
        loglik, _ = build_reference_loglikelihood(metadata, run_dir, glitch_mode=glitch_mode)
        likelihood_label = f"glitch_mode={args.glitch_mode}"

    if ps.theta.shape[1] != metadata.schema.theta_dim:
        raise SystemExit(
            f"[refine] posterior theta dim {ps.theta.shape[1]} != run schema "
            f"{metadata.schema.theta_dim}; posterior/run mismatch."
        )

    print(f"[refine] mode={args.mode} likelihood={likelihood_label} "
          f"theta_dim={metadata.schema.theta_dim} n_input={ps.theta.shape[0]}")
    kwargs = dict(theta_true=theta_true, seed=args.seed)
    if args.mode == "is":
        kwargs["n_resample"] = args.n_resample
        # Canonical NPE-IS proposal = the posterior's exact PF-ODE log_q
        # (`inference.log_prob.log_prob_posterior`). The Gaussian KDE is used when
        # asked for, or (with a warning) when the posterior carries no log_q.
        if args.use_kde or getattr(ps, "log_q", None) is None:
            if not args.use_kde:
                print("[refine] WARNING posterior has no log_q (exact PF-ODE density); "
                      "falling back to Gaussian-KDE proposal. Attach log_q with "
                      "inference.log_prob.log_prob_posterior for canonical NPE-IS.")
            kwargs["use_kde"] = True
        else:
            kwargs["log_q"] = np.asarray(ps.log_q)
    else:
        kwargs.update(n_walkers=args.n_walkers, n_steps=args.n_steps,
                      burn_in=args.burn_in, n_temps=args.n_temps, progress=True)
    res = refine(ps.theta.astype(np.float64), loglik, metadata.schema, x_obs,
                 mode=args.mode, **kwargs)

    out = Path(args.out) if args.out else Path(args.posterior).with_name(
        Path(args.posterior).stem + f"_refined_{args.mode}.npz")
    res.posterior.save(out)
    print(f"[refine] report: {json.dumps(res.report, indent=2)}")
    print(f"[refine] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

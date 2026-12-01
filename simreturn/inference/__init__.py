"""simreturn.inference: posterior sampling, SBI calibration and refinement.

Mixed-env package. `sampling` (and `sbi_checks`, which imports it) needs the
simformer env (haiku / scoresbibm) at import, so the second tier is imported
best-effort and the package still loads in the backgrounds env, where the
likelihood-based refinement (`refine`) and the framework-agnostic
sample-comparison metrics (`sample_compare`) live. Anything unavailable in the
current env is simply absent from the namespace (import the submodule directly
to get the real ImportError).
"""

# Framework-agnostic (numpy / sklearn / scipy): available in both envs.
from .sample_compare import (  # noqa: F401
    c2st_auroc,
    c2st_self_consistency,
    coordinate_parity_report,
    jsd_per_param,
    kl_divergence_knn,
    lc2st_local,
    posterior_divergences,
    symmetric_kl_knn,
)
from .refine import (  # noqa: F401
    RefinementResult,
    importance_reweight,
    kde_log_density,
    mcmc_refine,
    refine,
)
# L-C2ST v2 cached-draw loader: numpy only, so it belongs in the eager tier.
# The v2 classifier (`lc2st_clf`) is not re-exported: import that submodule
# directly. It imports anywhere (its jax / optax imports are function-local);
# a fit needs both.
from .sweep_draws import (  # noqa: F401
    DrawSlices,
    SweepDraws,
    draw_slices,
    list_cached_sweeps,
    load_sweep_draws,
    summary_width_block,
)

# Best-effort, so the backgrounds env (refinement, reference likelihoods) can
# still `import simreturn.inference`: `sampling`, and `sbi_checks` through it,
# need the simformer env (haiku / scoresbibm) at import. Names bound before the
# first failure stay in the namespace.
try:
    from .engine import InferenceEngine, NPEEngine, SimformerEngine  # noqa: F401
    from .log_prob import log_prob_posterior  # noqa: F401
    from .prior_guidance import (  # noqa: F401
        NarrowedBox,
        guidance_report,
        guided_samples,
        rejection_baseline,
        resolve_narrowed_box,
    )
    from .sampling import sample_posterior  # noqa: F401
    from .sbi_checks import (  # noqa: F401
        compute_rank_statistics,
        cross_observation_divergences,
        expected_coverage,
        lc2st_diagnostic,
        posterior_summary,
    )
except ImportError:  # pragma: no cover - env-dependent
    pass

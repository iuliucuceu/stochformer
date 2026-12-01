"""simreturn.reference: backgrounds-side reference (likelihood) posteriors.

The canonical entry point is `build_reference_loglikelihood` (coarse-grid
Wishart, jit/vmap-friendly). `run_eryn_mcmc` runs eryn parallel-tempered
MCMC on it; `run_dynesty_ns` runs dynesty nested sampling on it.
"""

from .wishart import (  # noqa: F401
    ReferenceLikelihoodBundle,
    build_reference_loglikelihood,
)
from .runners import run_dynesty_ns, run_eryn_mcmc  # noqa: F401

# Segmented references. The Wishart one evaluates the EXACT bin mean C_bar
# shared with the simulator; the Whittle one is the full-Fourier-grid Gaussian,
# exact by construction and cross-checked against the Wishart at N_j = 1
# (`tests/test_whittle_segmented.py::TestG13WhittleEqualsWishart`).
from .wishart_segmented import (  # noqa: F401
    SegmentedReferenceBundle,
    blocked_proposal_groups,
    build_segmented_wishart_loglikelihood,
    single_chunk_loglikelihood,
)
from .whittle_segmented import (  # noqa: F401
    SegmentedWhittleBundle,
    build_segmented_whittle_loglikelihood,
    degenerate_partition_metadata,
)

"""Module reserved for likelihood-based reference posteriors.

It re-exports nothing. The coarse-grid likelihood lives in
`simreturn.reference.wishart.build_reference_loglikelihood`, which follows the
canonical backgrounds recipe (JIT-compiled, model evaluated per coarse bin); its
single-channel branch is the Whittle form (Wishart with p=1).

This module is kept as a stable entry point for any future likelihood-shape
variants we may want to expose separately (e.g. windowed Whittle on linear
grids).
"""

from __future__ import annotations

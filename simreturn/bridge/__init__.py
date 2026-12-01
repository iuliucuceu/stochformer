"""DEPRECATED (2026-11-06): PyTorch <-> Haiku weight bridge for an NPE warm start that
was never wired in; last used by no run; known issues: no test covers it. See
DEPRECATED.md.

simreturn.bridge · PyTorch <-> Haiku weight conversion utilities.

Meant for warm-starting the simformer's GlobalUNet1DEmbedder from a PyTorch
NPE checkpoint (and vice versa). It only reads and writes pickle files and
converts tensors through numpy, but `weight_transfer.py` imports `torch` and
`embeddings_npe` at the top, and `embeddings_npe` lives in the
`stochastic_sbi_toolbox` repo: importing this package needs that repo on the
path.

NOTE: any change to `GlobalUNet1DEmbedder`'s Haiku layer naming breaks this
bridge. Nothing records a version, so a stale checkpoint is not detected at
load time.
"""

# Eager import: `import simreturn.bridge` imports `weight_transfer`, and with it
# torch and `embeddings_npe`.
from . import weight_transfer  # noqa: F401

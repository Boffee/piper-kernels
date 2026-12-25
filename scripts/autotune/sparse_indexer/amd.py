"""AMD RDNA4 V2 autotuning stages for ``sparse_indexer``."""

from __future__ import annotations

from piper_kernels.attention._sparse_indexer._amd import backend as amd_backend
from piper_kernels.attention._sparse_indexer._amd import tuning as amd_tuning

from ._harness import register_shared_stages

SCORE, SCORE_HIST, RADIX_SCAN, RADIX_FINALIZE = register_shared_stages(
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    vendor_label="AMD RDNA4",
)

__all__ = ["RADIX_FINALIZE", "RADIX_SCAN", "SCORE", "SCORE_HIST"]

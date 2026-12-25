"""NVIDIA SM8x/SM12x V2 autotuning stages for ``sparse_indexer``."""

from __future__ import annotations

from piper_kernels.attention._sparse_indexer._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_indexer._nvidia import tuning as nv_tuning

from ._harness import register_shared_stages

SCORE, SCORE_HIST, RADIX_SCAN, RADIX_FINALIZE = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
)

__all__ = ["RADIX_FINALIZE", "RADIX_SCAN", "SCORE", "SCORE_HIST"]

"""AMD RDNA4 V2 autotuning stages for ``moe_router``."""

from __future__ import annotations

from piper_kernels.ops._moe_router._amd import backend as amd_backend
from piper_kernels.ops._moe_router._amd import tuning as amd_tuning

from ._harness import register_shared_stages

TC, SIMT, TOPK, TC_MAX_ROWS, SIMT_MAX_ROWS, FUSED_SIMT_MAX_ROWS = register_shared_stages(
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    vendor_label="AMD RDNA4",
)

__all__ = ["FUSED_SIMT_MAX_ROWS", "SIMT", "SIMT_MAX_ROWS", "TC", "TC_MAX_ROWS", "TOPK"]

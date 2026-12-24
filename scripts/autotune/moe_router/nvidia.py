"""NVIDIA SM8x/SM12x V2 autotuning stages for ``moe_router``."""

from __future__ import annotations

from piper_kernels.ops._moe_router._nvidia import backend as nv_backend
from piper_kernels.ops._moe_router._nvidia import tuning as nv_tuning

from ._harness import register_shared_stages

TC, SIMT, TOPK, TC_MAX_ROWS, SIMT_MAX_ROWS, FUSED_SIMT_MAX_ROWS = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
)

__all__ = ["FUSED_SIMT_MAX_ROWS", "SIMT", "SIMT_MAX_ROWS", "TC", "TC_MAX_ROWS", "TOPK"]

"""Pure AMD RDNA4 GPU compute kernels for ConvRot Trellis MoE."""

from __future__ import annotations

from .gemv_batched import (
    BATCHED_GENERAL_WARPS,
    BATCHED_SHORT_ROWS_PER_WARP,
    BATCHED_SHORT_WARPS,
    trellis_moe_int8_batched_kernel,
)
from .gemv_int8 import (
    FUSED_DOWN_COOP_ROWS_PER_CTA,
    FUSED_DOWN_COOP_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    trellis_moe_int8_dot4_down_fused_coop_kernel,
    trellis_moe_int8_dot4_down_fused_kernel,
    trellis_moe_int8_dot4_gemv_kernel,
    trellis_moe_int8_dot4_up_swiglu_kernel,
)
from .gluon import amd_trellis_moe_gluon_w8a8_kernel

__all__ = [
    "BATCHED_GENERAL_WARPS",
    "BATCHED_SHORT_ROWS_PER_WARP",
    "BATCHED_SHORT_WARPS",
    "FUSED_DOWN_COOP_ROWS_PER_CTA",
    "FUSED_DOWN_COOP_WARPS_K",
    "FUSED_UP_SWIGLU_WARPS",
    "amd_trellis_moe_gluon_w8a8_kernel",
    "trellis_moe_int8_batched_kernel",
    "trellis_moe_int8_dot4_down_fused_coop_kernel",
    "trellis_moe_int8_dot4_down_fused_kernel",
    "trellis_moe_int8_dot4_gemv_kernel",
    "trellis_moe_int8_dot4_up_swiglu_kernel",
]

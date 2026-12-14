"""Pure AMD RDNA4 GPU compute kernels for ConvRot Trellis MoE."""

from __future__ import annotations

from .gemm_w8a8 import moe_trellis_w8a8_gemm_amd_kernel
from .gemv_batched import (
    BATCHED_GENERAL_WARPS,
    BATCHED_SHORT_ROWS_PER_WARP,
    BATCHED_SHORT_WARPS,
    moe_trellis_int8_batched_amd_kernel,
)
from .gemv_int8 import (
    FUSED_DOWN_COOP_ROWS_PER_CTA,
    FUSED_DOWN_COOP_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    moe_trellis_int8_dot4_down_fused_amd_kernel,
    moe_trellis_int8_dot4_down_fused_coop_amd_kernel,
    moe_trellis_int8_dot4_gemv_amd_kernel,
    moe_trellis_int8_dot4_up_swiglu_amd_kernel,
)

__all__ = [
    "BATCHED_GENERAL_WARPS",
    "BATCHED_SHORT_ROWS_PER_WARP",
    "BATCHED_SHORT_WARPS",
    "FUSED_DOWN_COOP_ROWS_PER_CTA",
    "FUSED_DOWN_COOP_WARPS_K",
    "FUSED_UP_SWIGLU_WARPS",
    "moe_trellis_int8_batched_amd_kernel",
    "moe_trellis_int8_dot4_down_fused_amd_kernel",
    "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
    "moe_trellis_int8_dot4_gemv_amd_kernel",
    "moe_trellis_int8_dot4_up_swiglu_amd_kernel",
    "moe_trellis_w8a8_gemm_amd_kernel",
]

"""Pure NVIDIA SM80+ GPU compute kernels for ConvRot Trellis MoE."""

from __future__ import annotations

from .gemm_w8a8 import moe_trellis_w8a8_gemm_nvidia_kernel
from .gemv_w8a8 import (
    FUSED_DOWN_ROWS_PER_WARP,
    FUSED_DOWN_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel,
    moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
    moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel,
)

__all__ = [
    "FUSED_DOWN_ROWS_PER_WARP",
    "FUSED_DOWN_WARPS_K",
    "FUSED_UP_SWIGLU_WARPS",
    "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
    "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
    "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
    "moe_trellis_w8a8_gemm_nvidia_kernel",
]

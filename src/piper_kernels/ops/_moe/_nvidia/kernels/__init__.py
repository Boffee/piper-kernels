"""Pure NVIDIA SM80+ GPU compute kernels for ConvRot Trellis MoE."""

from __future__ import annotations

from .gemv_w8a8 import (
    FUSED_DOWN_ROWS_PER_WARP,
    FUSED_DOWN_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    trellis_moe_dp4a_w8a8_down_fused_kernel,
    trellis_moe_dp4a_w8a8_gemv_kernel,
    trellis_moe_dp4a_w8a8_up_swiglu_kernel,
)
from .gluon import trellis_moe_gluon_w8a8_kernel

__all__ = [
    "FUSED_DOWN_ROWS_PER_WARP",
    "FUSED_DOWN_WARPS_K",
    "FUSED_UP_SWIGLU_WARPS",
    "trellis_moe_dp4a_w8a8_down_fused_kernel",
    "trellis_moe_dp4a_w8a8_gemv_kernel",
    "trellis_moe_dp4a_w8a8_up_swiglu_kernel",
    "trellis_moe_gluon_w8a8_kernel",
]

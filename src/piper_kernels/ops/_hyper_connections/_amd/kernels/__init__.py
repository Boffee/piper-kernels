"""Pure-Triton AMD RDNA4 ``M=1`` ConvRot INT8 ``v_dot4_i32_i8`` kernels for ``hc_prepare``."""

from __future__ import annotations

from .hc_prepare_int8 import hc_down_int8_m1_amd_kernel, hc_up_mix_int8_m1_amd_kernel

__all__ = [
    "hc_down_int8_m1_amd_kernel",
    "hc_up_mix_int8_m1_amd_kernel",
]

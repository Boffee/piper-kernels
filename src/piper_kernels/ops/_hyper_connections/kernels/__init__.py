"""Pure-Triton kernels for low-rank Hyper-Connections preparation.

File map:
- ``hc_prepare.py``: Fused dense ``M=1`` GEMV and small-batch Tensor-Core/WMMA kernels and
  host launcher for ``hc_prepare``.
- ``hc_prepare_int8.py``: Shared ConvRot INT8 small-batch TC/WMMA kernels and host dispatch.
"""

from __future__ import annotations

from .hc_prepare import (
    can_launch_hc_prepare,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_prepare_triton,
    hc_reduce_act_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)
from .hc_prepare_int8 import (
    hc_down_int8_tc_kernel,
    hc_prep_int8_streams_kernel,
    hc_prepare_int8_triton,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
)

__all__ = [
    "can_launch_hc_prepare",
    "hc_down_int8_tc_kernel",
    "hc_down_m1_kernel",
    "hc_down_tc_kernel",
    "hc_prep_int8_streams_kernel",
    "hc_prepare_int8_triton",
    "hc_prepare_triton",
    "hc_reduce_act_kernel",
    "hc_reduce_rot_quant_kernel",
    "hc_up_mix_int8_tc_kernel",
    "hc_up_mix_m1_kernel",
    "hc_up_mix_packed_tc_kernel",
]

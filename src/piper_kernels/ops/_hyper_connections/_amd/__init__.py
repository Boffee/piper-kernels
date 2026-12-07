"""AMD RDNA4 tuning policies and ConvRot INT8 ``M=1`` kernels for Hyper-Connections.

File map:
- ``policy.py``: Triton-free launch schedule selection for dense and ConvRot INT8 ``hc_prepare``.
- ``hc_prepare_int8.py``: RDNA4 ``M=1`` ConvRot INT8 ``v_dot4_i32_i8`` down/up_mix kernels.
"""

from __future__ import annotations

from .policy import (
    select_hc_prepare_int8_m1_schedule,
    select_hc_prepare_int8_tc_schedule,
    select_hc_prepare_m1_schedule,
    select_hc_prepare_tc_schedule,
)

__all__ = [
    "select_hc_prepare_int8_m1_schedule",
    "select_hc_prepare_int8_tc_schedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]

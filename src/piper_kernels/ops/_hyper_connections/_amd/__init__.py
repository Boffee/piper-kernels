"""AMD RDNA4 tuning policies for Hyper-Connections operators.

File map:
- ``policy.py``: Triton-free launch schedule selection for dense and ConvRot INT8 ``hc_prepare``.
"""

from __future__ import annotations

from .policy import (
    select_hc_prepare_int8_tc_schedule,
    select_hc_prepare_m1_schedule,
    select_hc_prepare_tc_schedule,
)

__all__ = [
    "select_hc_prepare_int8_tc_schedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]

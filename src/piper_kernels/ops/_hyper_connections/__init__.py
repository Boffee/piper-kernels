"""Reusable multi-stream residual and Hyper-Connections operators.

File map:
- ``ops.py``: Triton-free public ``hc_gate_mix``, ``hc_prepare``, ``mhc_prepare``,
  ``stream_combine``, and ``stream_step`` entry points.
- ``validation.py``: Pure-Python metadata, scalar, mutability, and aliasing checks.
- ``reference.py``: Authoritative FP32-accumulated PyTorch references.
- ``contracts.py``: Triton-free plan/input/operand contracts and backend protocol.
- ``_planning.py``: Shared Triton-free V2 occupancy and Split-K planners.
- ``dispatch.py`` / ``_hc_int8_dispatch.py`` / ``_stream_dispatch.py``: Shared host orchestration
  and vendor routing.
- ``kernels/``: Pure ``@triton.jit`` shared kernels (``hc_prepare``, ``hc_prepare_int8``,
  ``hc_prologue``, ``mhc``, ``stream``).
- ``_nvidia/``, ``_amd/``: Vendor ``tuning.json``, ``tuning.py``, ``launch.py``, ``backend.py``,
  and ``kernels/`` for per-GPU plans and ``M=1`` INT8 compute kernels.
"""

from __future__ import annotations

from .ops import hc_gate_mix, hc_prepare, mhc_prepare, stream_combine, stream_step
from .validation import ResidualScaleMode, SinkhornMode

__all__ = [
    "ResidualScaleMode",
    "SinkhornMode",
    "hc_gate_mix",
    "hc_prepare",
    "mhc_prepare",
    "stream_combine",
    "stream_step",
]

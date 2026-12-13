"""Reusable multi-stream Hyper-Connections residual operators.

File map:
- ``ops.py``: Triton-free public ``hc_gate_mix``, ``hc_prepare``, ``mhc_prepare``, and
  ``mhc_combine`` entry points.
- ``validation.py``: Pure-Python metadata, scalar, mutability, and aliasing checks.
- ``reference.py``: Authoritative FP32-accumulated PyTorch references.
- ``contracts.py``: Triton-free plan/input/operand contracts and backend protocol.
- ``_tuning.py``: Shared pure-Python tuning schemas and math helpers.
- ``dispatch.py`` / ``_hc_int8_dispatch.py``: Shared host orchestration and vendor routing.
- ``kernels/``: Pure ``@triton.jit`` shared kernels (``hc_prepare``, ``hc_prepare_int8``, ``mhc``).
- ``_nvidia/``, ``_amd/``: Vendor ``tuning.json``, ``tuning.py``, ``launch.py``, ``backend.py``,
  and ``kernels/`` for per-GPU plans and ``M=1`` INT8 compute kernels.
"""

from __future__ import annotations

from .ops import hc_gate_mix, hc_prepare, mhc_combine, mhc_prepare

__all__ = [
    "hc_gate_mix",
    "hc_prepare",
    "mhc_combine",
    "mhc_prepare",
]

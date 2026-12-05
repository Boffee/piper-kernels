"""Reusable multi-stream Hyper-Connections residual operators.

File map:
- ``_ops.py``: Public ``hc_gate_mix``, ``mhc_prepare``, and ``mhc_combine`` entry points.
- ``validation.py``: Pure-Python metadata, scalar, mutability, and aliasing checks.
- ``reference.py``: Authoritative FP32-accumulated PyTorch references.
- ``triton.py``: Pure-Triton GPU kernels and launchers wrapped in ``device_context``.
"""

from __future__ import annotations

from ._ops import hc_gate_mix, mhc_combine, mhc_prepare

__all__ = [
    "hc_gate_mix",
    "mhc_combine",
    "mhc_prepare",
]

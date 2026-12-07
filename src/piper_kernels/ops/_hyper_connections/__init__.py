"""Reusable multi-stream Hyper-Connections residual operators.

File map:
- ``_ops.py``: Public ``hc_gate_mix``, ``hc_prepare``, ``mhc_prepare``, and ``mhc_combine``
  entry points.
- ``validation.py``: Pure-Python metadata, scalar, mutability, and aliasing checks.
- ``reference.py``: Authoritative FP32-accumulated PyTorch references.
- ``policy.py``: Triton-free launch schedule dataclasses and vendor dispatch.
- ``_nvidia/policy.py``, ``_amd/policy.py``: Per-accelerator launch schedules.
- ``_nvidia/hc_prepare_int8.py``: NVIDIA SM80+ ``M=1`` fused ConvRot INT8 ``dp4a`` + PDL kernels.
- ``kernels/hc_prepare.py``: Fused dense ``M=1`` GEMV and small-batch Tensor-Core/WMMA kernels.
- ``kernels/hc_prepare_int8.py``: Shared ConvRot INT8 small-batch TC/WMMA kernels and host dispatch.
- ``triton.py``: Pure-Triton ``hc_gate_mix`` and ``mhc_*`` kernels wrapped in ``device_context``.
"""

from __future__ import annotations

from ._ops import HCActivation, hc_gate_mix, hc_prepare, mhc_combine, mhc_prepare

__all__ = [
    "HCActivation",
    "hc_gate_mix",
    "hc_prepare",
    "mhc_combine",
    "mhc_prepare",
]

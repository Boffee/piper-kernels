"""Fused MoE router projection, scoring (softmax/sigmoid), and top-k selection.

Module map:
- ``ops.py``: Public :func:`moe_router` API, ``piper_kernels::moe_router`` custom op,
  and fake-tensor registration.
- ``validation.py``: Pure-Python metadata, shape, dtype, device, and scalar checks.
- ``reference.py``: Authoritative FP32 PyTorch reference math for parity tests.
- ``policy.py``: Triton-free per-target launch schedules for single-kernel ``M=1`` routing.
- ``kernels.py``: Single-kernel Split-K ``M=1`` router, split-expert small-batch GEMV,
  BLAS prefill projection, and fused register-resident top-k Triton kernel.
"""

from __future__ import annotations

from .ops import MoERouterScoring, moe_router

__all__ = [
    "MoERouterScoring",
    "moe_router",
]

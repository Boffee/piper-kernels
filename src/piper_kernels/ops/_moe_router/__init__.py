"""Fused MoE router projection, scoring (softmax/sigmoid), and top-k selection.

Module map:
- ``ops.py``: Public :func:`moe_router` API, ``piper_kernels::moe_router`` custom op,
  and fake-tensor registration.
- ``validation.py``: Pure-Python metadata, shape, dtype, device, and scalar checks.
- ``contracts.py``: Triton-free ABI caps, plan dataclasses, and vendor backend protocol.
- ``_tuning.py``: Shared Split-K/top-k tuning helpers and validation invariants.
- ``_nvidia/`` & ``_amd/``: Per-GPU declarative ``tuning.json`` tables and 1-shot planners.
- ``dispatch.py``: Shared host orchestration, BLAS/reference fallback, and GPU kernel launches.
- ``reference.py``: Authoritative FP32 PyTorch reference math for parity tests.
- ``kernels.py``: Pure Triton JIT Split-K TC/WMMA, Split-K SIMT, and Stage-2 top-k kernels.
"""

from __future__ import annotations

from .ops import MoERouterScoring, moe_router

__all__ = [
    "MoERouterScoring",
    "moe_router",
]

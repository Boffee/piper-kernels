"""Unified K64 dense and sparse Piper Attention plus multi-wave LSE merging.

Module map:
- ``ops.py``: Public ``piper_attention``, ``merge_attention_lse``, ``SparsePiperConfig``,
  ``sparse_piper_attention``, ``sparse_piper_coarse_residual``, and
  ``piper_kernels::{piper_attention,sparse_piper_attention}`` custom_op registrations.
- ``validation.py``: Pure-Python metadata, window, LSE, budget, route, coarse, and
  block-length validation.
- ``contracts.py``: Pure-CPU (runtime ``torch``-free) plans, stage vocabulary, and protocols.
- ``dispatch.py``: Host orchestration, quantized-operand dispatch, and lazy vendor backend doors.
- ``reference.py``: Portable K64+V64 quantized, exact sparse, coarse, and LSE-merge references.
- ``_tuning.py``: Shared Triton-free min/max score and paired-K128 rule validators.
- ``_budget.py``, ``_coarse.py``, ``_prepared.py``, ``_routing.py``, ``_launch.py``:
  Acyclic internal budget, pooling, operand storage, routing, and shared Triton launchers.
- ``kernels/``: Pure shared Triton LSE-merge, route, score, summary, and preparation kernels.
- ``_nvidia/``: NVIDIA SM8x/SM12x ``cp.async`` direct-MMA tuning, backend, launch, and kernels.
- ``_amd/``: AMD RDNA4 (``gfx1200``/``gfx1201``) pinned-VOPD tuning, backend, launch, and kernels.
"""

from __future__ import annotations

from .contracts import SparseRouting
from .ops import (
    SparsePiperConfig,
    merge_attention_lse,
    piper_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)

__all__ = [
    "SparsePiperConfig",
    "SparseRouting",
    "merge_attention_lse",
    "piper_attention",
    "sparse_piper_attention",
    "sparse_piper_coarse_residual",
]

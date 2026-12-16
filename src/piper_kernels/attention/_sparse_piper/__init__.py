"""Internal implementation of Sparse Piper Attention.

Module map:
- ``ops.py``: Public ``SparsePiperConfig``, ``sparse_piper_attention``,
  ``sparse_piper_coarse_residual``, and ``piper_kernels::sparse_piper_attention``
  custom_op registration.
- ``validation.py``: Pure-Python metadata, budget, route, coarse, and block-length validation.
- ``contracts.py``: Pure-CPU (runtime ``torch``-free) plans, stage vocabulary, and protocols.
- ``dispatch.py``: Host orchestration, quantized-operand dispatch, and lazy vendor backend doors.
- ``reference.py``: Portable quantized and exact PyTorch references.
- ``_tuning.py``: Shared Triton-free min/max score rule types and validators.
- ``_budget.py``, ``_coarse.py``, ``_prepared.py``, ``_routing.py``, ``_launch.py``:
  Acyclic internal budget, pooling, operand storage, routing, and shared Triton launchers.
- ``kernels/``: Pure shared Triton route, score, summary, and preparation kernels.
- ``_nvidia/``: NVIDIA SM8x (``cp.async``) and SM12x (TMA) tuning, backend, launch, and kernels.
- ``_amd/``: AMD RDNA4 (``gfx1200``/``gfx1201``) tuning, backend, launch, and Gluon kernels.
"""

from __future__ import annotations

from .contracts import SparseRouting
from .ops import SparsePiperConfig, sparse_piper_attention, sparse_piper_coarse_residual

__all__ = [
    "SparsePiperConfig",
    "SparseRouting",
    "sparse_piper_attention",
    "sparse_piper_coarse_residual",
]

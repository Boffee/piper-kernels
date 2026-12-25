"""Block-pooled sparse indexer scoring, deterministic top-k, and block-key compression.

Module map:
- ``_cache.py``: ``SparseIndexerKeyCache`` storage wrapper and open-tail metadata.
- ``validation.py``: Triton-free boundary validation and device target checks.
- ``ops.py``: ``custom_op`` registration, fake/autograd impls, and public entry points.
- ``contracts.py``: vendor-neutral planner inputs, launch plans, backend protocol, and ABI helpers.
- ``_planning.py``: shared Triton-free tiling, occupancy, and radix plan builders.
- ``_nvidia/``: NVIDIA (``sm80``/``sm86``/``sm89``/``sm120``/``sm121``) JSON tuning and planner.
- ``_amd/``: AMD RDNA4 (``gfx1200``/``gfx1201``) JSON tuning and planner.
- ``dispatch.py``: query chunking, transient workspace sizing, and GPU launch orchestration.
- ``kernels/``: pure shared Triton compute kernels split by stage (``score``, ``radix``,
  ``compress``).
- ``reference.py``: Triton-free FP32 mathematical oracle for parity tests.
"""

from __future__ import annotations

from ._cache import SparseIndexerKeyCache, sparse_indexer_storage_specs
from .ops import sparse_indexer_topk, update_sparse_indexer_keys_

__all__ = [
    "SparseIndexerKeyCache",
    "sparse_indexer_storage_specs",
    "sparse_indexer_topk",
    "update_sparse_indexer_keys_",
]

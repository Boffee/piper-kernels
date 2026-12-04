"""Block-pooled sparse indexer scoring, deterministic top-k, and Qwen4 key compression.

Module map:
- ``_cache.py``: ``SparseIndexerKeyCache`` storage wrapper and open-tail metadata.
- ``_ops.py``: boundary validation, ``custom_op`` registration, and public entry points.
- ``reference.py``: Triton-free FP32 mathematical oracle for parity tests.
- ``policy.py``: shared Triton-free schedule dataclasses and portable defaults.
- ``_amd/policy.py``: AMD ROCm / RDNA4 score tiling (float/INT8) and 10-bit radix overrides.
- ``_nvidia/policy.py``: NVIDIA SM80+ score tiling (float/INT8) and 11-bit radix overrides.
- ``driver.py``: query chunking, transient workspace sizing, and GPU launch orchestration.
- ``kernels/``: shared Triton compute kernels split by stage (``score``, ``radix``, ``compress``).
"""

from __future__ import annotations

from ._cache import SparseIndexerKeyCache
from ._ops import sparse_indexer_topk, update_sparse_indexer_keys_

__all__ = [
    "SparseIndexerKeyCache",
    "sparse_indexer_topk",
    "update_sparse_indexer_keys_",
]

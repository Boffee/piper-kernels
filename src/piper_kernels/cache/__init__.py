"""GPU-driven pinned-host <-> device fixed-slot caches for experts, KV blocks, and tables.

Module map:
- ``_cache.py``: Caller-owned ``TieredSlab`` and ``SlotCache`` storage containers and specs.
- ``_validation.py``: Compile-safe metadata, alignment, pinning, target, and overlap checks.
- ``_transport.py``: Policy-agnostic GPU Triton UVA byte-slab movers (gather, swap, and put).
- ``_ewma.py``: Single-launch GPU Triton EWMA fetch and rebalance directory kernels.
- ``_s3_fifo.py``: Single-launch O(K) GPU Triton S3-FIFO (Small/Main/Ghost) fetch and put kernels.
- ``_ops.py``: Public ``cache_fetch_`` / ``cache_put_`` / ``cache_rebalance_`` APIs, ops, and fakes.
- ``_reference.py``: Pure-PyTorch reference oracles for parity testing.
"""

from __future__ import annotations

from ._cache import (
    CacheMode,
    CachePolicy,
    SlotCache,
    SlotCacheSpecs,
    TieredSlab,
    slot_cache_storage_specs,
)
from ._ops import cache_fetch_, cache_put_, cache_rebalance_

__all__ = [
    "CacheMode",
    "CachePolicy",
    "SlotCache",
    "SlotCacheSpecs",
    "TieredSlab",
    "cache_fetch_",
    "cache_put_",
    "cache_rebalance_",
    "slot_cache_storage_specs",
]

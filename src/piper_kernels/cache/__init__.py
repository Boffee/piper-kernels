"""GPU-driven pinned-host <-> device fixed-slot caches for experts, KV blocks, and tables.

Module map:
- ``_cache.py``: Caller-owned ``TieredSlab`` and ``SlotCache`` storage containers and specs.
- ``_slot_cache/ops.py``: Public ``cache_fetch_`` / ``cache_put_`` / ``cache_rebalance_`` and wave
  APIs, ``WavePlan``, and ``torch.library.custom_op`` schemas.
- ``_slot_cache/validation.py``: Compile-safe metadata, alignment, pinning, target, and overlap
  checks.
- ``_slot_cache/contracts.py``: Triton-free ABI constants, operand/plan dataclasses, and backend
  protocol.
- ``_slot_cache/_tuning.py``: Shared stage tuning dataclasses, validators, and transfer geometry.
- ``_slot_cache/_planning.py``: Shared pure-Python stage-plan builders bridging tuning to contracts.
- ``_slot_cache/_nvidia/`` & ``_slot_cache/_amd/``: Declarative per-GPU ``tuning.json`` tables and
  pure-CPU 1-shot planner backends.
- ``_slot_cache/dispatch.py``: Lazy vendor backend routing and ``device_context`` host launchers.
- ``_slot_cache/kernels/``: Pure Triton JIT EWMA, S3-FIFO, wave, and UVA transport compute kernels.
- ``_slot_cache/reference.py``: Pure-PyTorch reference oracles for parity testing.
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
from ._slot_cache.ops import (
    WavePlan,
    cache_fetch_,
    cache_plan_waves_,
    cache_put_,
    cache_rebalance_,
    cache_stage_wave_,
)

__all__ = [
    "CacheMode",
    "CachePolicy",
    "SlotCache",
    "SlotCacheSpecs",
    "TieredSlab",
    "WavePlan",
    "cache_fetch_",
    "cache_plan_waves_",
    "cache_put_",
    "cache_rebalance_",
    "cache_stage_wave_",
    "slot_cache_storage_specs",
]

"""GPU-driven inclusive UVA slot caches (S3-FIFO) and host-less slot directories (EWMA).

Module map:
- ``_cache.py``: Caller-owned ``TieredSlab``, ``SlotCache`` (inclusive S3-FIFO), and host-less
  ``SlotDirectory`` (EWMA) storage containers and specs.
- ``_slot_cache/ops.py``: Public ``cache_fetch_`` / ``cache_put_`` (``SlotCache``),
  ``cache_plan_fetch_`` / ``cache_plan_waves_`` / ``cache_build_wave_map_`` (``SlotDirectory``),
  ``cache_scatter_slabs_``, ``FetchPlan`` / ``WavePlan``, and ``torch.library.custom_op`` schemas.
- ``_slot_cache/validation.py``: Compile-safe metadata, alignment, pinning, target, and overlap
  checks.
- ``_slot_cache/contracts.py``: Triton-free ABI constants, operand/plan dataclasses, and backend
  protocol.
- ``_slot_cache/_tuning.py``: Shared stage tuning dataclasses, validators, and transfer geometry.
- ``_slot_cache/_planning.py``: Shared pure-Python stage-plan builders bridging tuning to contracts.
- ``_slot_cache/_nvidia/`` & ``_slot_cache/_amd/``: Declarative per-GPU ``tuning.json`` tables and
  pure-CPU 1-shot planner backends.
- ``_slot_cache/dispatch.py``: Lazy vendor backend routing and ``device_context`` host launchers.
- ``_slot_cache/kernels/``: Pure Triton JIT S3-FIFO, directory, scatter, and UVA transport kernels.
- ``_slot_cache/reference.py``: Pure-PyTorch reference oracles for parity testing.
"""

from __future__ import annotations

from ._cache import (
    CachePolicy,
    SlotCache,
    SlotCacheSpecs,
    SlotDirectory,
    SlotDirectorySpecs,
    TieredSlab,
    slot_cache_storage_specs,
    slot_directory_storage_specs,
)
from ._slot_cache.ops import (
    FetchPlan,
    WavePlan,
    cache_build_wave_map_,
    cache_fetch_,
    cache_plan_fetch_,
    cache_plan_waves_,
    cache_put_,
    cache_scatter_slabs_,
)

__all__ = [
    "CachePolicy",
    "FetchPlan",
    "SlotCache",
    "SlotCacheSpecs",
    "SlotDirectory",
    "SlotDirectorySpecs",
    "TieredSlab",
    "WavePlan",
    "cache_build_wave_map_",
    "cache_fetch_",
    "cache_plan_fetch_",
    "cache_plan_waves_",
    "cache_put_",
    "cache_scatter_slabs_",
    "slot_cache_storage_specs",
    "slot_directory_storage_specs",
]

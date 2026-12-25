"""Reusable GPU slot-residency directories and bidirectional host-mailbox byte movers.

Public surface:

- :class:`SlotDirectory` — host-less GPU slot-residency directory handle supporting
  ``policy="ewma"`` (multi-tier EWMA + persistent scratch + wave streaming) and
  ``policy="s3_fifo"`` (scan-resistant S3-FIFO with Small/Main/Ghost queues + ``put`` planning).
- :class:`SlotDirectorySpecs` and :func:`slot_directory_storage_specs` — exact metadata tensor
  shapes and dtypes for caller-managed ``SlotDirectory`` allocation.
- :class:`ExchangePlan` — unified GPU transfer plan returned by :func:`cache_plan_fetch_`,
  :func:`cache_plan_put_`, and :func:`cache_plan_waves_` and accepted directly by
  :func:`cache_exchange_slabs_`.
- :class:`HostMailbox`, :class:`HostMailboxSpecs`, and :func:`host_mailbox_specs` — validated
  GPU handle and 64-byte-aligned binary ring layout for bidirectional GPU<->Host exchanges.
- :func:`cache_plan_fetch_` — single-launch GPU fetch planner (EWMA or S3-FIFO) with optional
  1-to-1 aligned ``evict_items`` for 1-RTT exclusive swaps.
- :func:`cache_plan_put_` — single-launch GPU S3-FIFO put planner with last-write-wins dedup,
  resident admission/eviction, and direct-D2H spill IDs.
- :func:`cache_plan_waves_` and :func:`cache_build_wave_map_` — single-launch EWMA wave
  planning and double-buffered transient wave-map builders.
- :func:`cache_exchange_slabs_` — 2-stage bidirectional GPU<->Host byte-slab mover over
  :class:`HostMailbox` (H2D, D2H, 1-RTT full-duplex swap, GPU-source ``put`` swap, and
  arbitrary ``N`` slabs in one doorbell RTT with 128-bit vectorized copies).
- :class:`PendingExchange`, :func:`cache_exchange_submit_`, and :func:`cache_exchange_complete_`
  — non-blocking single-stream submit/complete split over :class:`HostMailbox` so host RAM/NVMe
  preparation overlaps GPU compute on one stream without side streams or cross-stream events.
"""

from ._cache import (
    CachePolicy,
    HostMailbox,
    HostMailboxSpecs,
    SlotDirectory,
    SlotDirectorySpecs,
    host_mailbox_specs,
    slot_directory_storage_specs,
)
from ._slot_cache.ops import (
    ExchangePlan,
    PendingExchange,
    cache_build_wave_map_,
    cache_exchange_complete_,
    cache_exchange_slabs_,
    cache_exchange_submit_,
    cache_plan_fetch_,
    cache_plan_put_,
    cache_plan_waves_,
)

__all__ = [
    "CachePolicy",
    "ExchangePlan",
    "HostMailbox",
    "HostMailboxSpecs",
    "PendingExchange",
    "SlotDirectory",
    "SlotDirectorySpecs",
    "cache_build_wave_map_",
    "cache_exchange_complete_",
    "cache_exchange_slabs_",
    "cache_exchange_submit_",
    "cache_plan_fetch_",
    "cache_plan_put_",
    "cache_plan_waves_",
    "host_mailbox_specs",
    "slot_directory_storage_specs",
]

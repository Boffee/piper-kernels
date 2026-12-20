"""Pure Triton JIT compute kernels for ``SlotDirectory`` (EWMA/S3-FIFO) and ``HostMailbox``."""

from __future__ import annotations

from .directory import (
    slot_cache_build_wave_map_kernel,
    slot_cache_directory_plan_fetch_kernel,
    slot_cache_directory_plan_waves_kernel,
)
from .exchange import (
    slot_cache_exchange_slabs_u32_kernel,
    slot_cache_mailbox_doorbell_kernel,
)
from .s3_fifo import (
    slot_cache_s3_fifo_plan_fetch_kernel,
    slot_cache_s3_fifo_plan_put_kernel,
)

__all__ = [
    "slot_cache_build_wave_map_kernel",
    "slot_cache_directory_plan_fetch_kernel",
    "slot_cache_directory_plan_waves_kernel",
    "slot_cache_exchange_slabs_u32_kernel",
    "slot_cache_mailbox_doorbell_kernel",
    "slot_cache_s3_fifo_plan_fetch_kernel",
    "slot_cache_s3_fifo_plan_put_kernel",
]

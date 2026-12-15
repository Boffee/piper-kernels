"""Pure Triton JIT compute kernels for ``SlotCache`` (S3-FIFO) and ``SlotDirectory`` (EWMA)."""

from __future__ import annotations

from .directory import (
    slot_cache_build_wave_map_kernel,
    slot_cache_directory_plan_fetch_kernel,
    slot_cache_directory_plan_waves_kernel,
)
from .s3_fifo import slot_cache_s3_fifo_fetch_kernel, slot_cache_s3_fifo_put_kernel
from .scatter import slot_cache_scatter_slabs_u32_kernel
from .transport import slot_cache_uva_put_u32_kernel, slot_cache_uva_transfer_u32_kernel

__all__ = [
    "slot_cache_build_wave_map_kernel",
    "slot_cache_directory_plan_fetch_kernel",
    "slot_cache_directory_plan_waves_kernel",
    "slot_cache_s3_fifo_fetch_kernel",
    "slot_cache_s3_fifo_put_kernel",
    "slot_cache_scatter_slabs_u32_kernel",
    "slot_cache_uva_put_u32_kernel",
    "slot_cache_uva_transfer_u32_kernel",
]

"""Shared Triton-free contracts, ABI constants, and backend protocol for ``cache``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

SHARED_STAGES: frozenset[str] = frozenset({"ewma", "s3_fifo", "transfer"})

EWMA_META_LEN = 3
EWMA_RENORM_THRESH = float(1 << 24)
EWMA_SAMPLE_K = 32
S3_FIFO_META_LEN = 11


@dataclass(frozen=True, slots=True)
class UvaSlabOperands:
    """Per-slab metadata bundle for single- or fused multi-slab H2D UVA transfers."""

    host: torch.Tensor
    device: torch.Tensor
    host_offsets: torch.Tensor | None
    device_offsets: torch.Tensor | None
    slot_bytes: int | torch.SymInt
    host_stride: int
    dev_stride: int


@dataclass(frozen=True, slots=True)
class ScatterSlabOperands:
    """Per-slab metadata bundle for predicated pinned-host -> device slab scatters."""

    src: torch.Tensor
    dst: torch.Tensor
    dst_offsets: torch.Tensor | None
    slot_bytes: int | torch.SymInt
    src_stride: int
    dst_stride: int
    item_bytes: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class SlotCacheInputs:
    """Pure CPU shape and mode facts needed to plan cache GPU launches."""

    num_requested: int = 0
    max_copies: int = 0
    max_slot_bytes: int = 4
    use_pdl: bool = False


@dataclass(frozen=True, slots=True)
class SlotCacheEwmaPlan:
    """Resolved EWMA ``SlotDirectory`` fetch, wave-plan, and wave-map launch configuration."""

    fetch_block_q: int
    fetch_block_scan: int
    fetch_multi_tile: bool
    fetch_num_warps: int
    fetch_cache_modifier: str
    wave_map_block: int
    wave_map_num_warps: int
    wave_map_cache_modifier: str
    use_pdl: bool = False


@dataclass(frozen=True, slots=True)
class SlotCacheS3FifoPlan:
    """Resolved S3-FIFO fetch and put directory planner launch configuration."""

    block_w: int
    num_warps: int
    cache_modifier: str
    use_pdl: bool


@dataclass(frozen=True, slots=True)
class SlotCacheTransferPlan:
    """Resolved UVA byte-slab transfer, write-through, and scatter launch configuration."""

    block_words: int
    tiles_per_item: int
    num_warps: int
    max_grid: int
    use_pdl: bool
    scatter_max_grid: int = 16


@dataclass(frozen=True, slots=True)
class SlotCachePlan:
    """Complete execution plan for ``SlotCache`` and ``SlotDirectory`` stages on a target GPU."""

    ewma: SlotCacheEwmaPlan
    s3_fifo: SlotCacheS3FifoPlan
    transfer: SlotCacheTransferPlan
    use_pdl: bool = False


class SlotCacheBackend(Protocol):
    """Vendor planner protocol resolving shape/mode metadata into stage or full plans."""

    def plan_ewma(
        self,
        target: AcceleratorTarget,
        inputs: SlotCacheInputs,
    ) -> SlotCacheEwmaPlan: ...

    def plan_s3_fifo(
        self,
        target: AcceleratorTarget,
        inputs: SlotCacheInputs,
    ) -> SlotCacheS3FifoPlan: ...

    def plan_transfer(
        self,
        target: AcceleratorTarget,
        inputs: SlotCacheInputs,
    ) -> SlotCacheTransferPlan: ...

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: SlotCacheInputs,
    ) -> SlotCachePlan: ...


__all__ = [
    "EWMA_META_LEN",
    "EWMA_RENORM_THRESH",
    "EWMA_SAMPLE_K",
    "S3_FIFO_META_LEN",
    "SHARED_STAGES",
    "ScatterSlabOperands",
    "SlotCacheBackend",
    "SlotCacheEwmaPlan",
    "SlotCacheInputs",
    "SlotCachePlan",
    "SlotCacheS3FifoPlan",
    "SlotCacheTransferPlan",
    "UvaSlabOperands",
]

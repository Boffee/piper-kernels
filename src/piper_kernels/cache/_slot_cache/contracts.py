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

# HostMailbox binary wire ABI constants (64-byte cacheline-aligned per slot).
HOST_MAILBOX_ALIGNMENT = 64
HOST_MAILBOX_STATE_ELEMENTS = 4  # [seq, arrive, status, active_seq]
HOST_MAILBOX_MAX_SLABS = 16
HOST_MAILBOX_MIN_SLOTS = 2
HOST_MAILBOX_MAX_SLOTS = 64
HOST_MAILBOX_MIN_ITEMS = 16
HOST_MAILBOX_MAX_ITEMS = 256
HOST_MAILBOX_LINUX_DEFAULT_TIMEOUT_NS = 5_000_000_000
HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS = 500_000_000

HOST_MAILBOX_OFF_REQ_SEQ = 0
HOST_MAILBOX_OFF_NUM_FETCH = 8
HOST_MAILBOX_OFF_NUM_EVICT = 12
HOST_MAILBOX_OFF_NUM_SLABS = 16
HOST_MAILBOX_OFF_TAG = 20
HOST_MAILBOX_OFF_FLAGS = 24
HOST_MAILBOX_OFF_PROMOTED_MASK = 32  # uint64[4] = 256 bits (requires HOST_MAILBOX_MAX_ITEMS == 256)
HOST_MAILBOX_OFF_ACK_SEQ = 64
HOST_MAILBOX_OFF_STATUS = 72
HOST_MAILBOX_OFF_DONE_SEQ = 128
HOST_MAILBOX_OFF_FREE_GEN = 192
HOST_MAILBOX_OFF_FETCH_ITEMS = 256


@dataclass(frozen=True, slots=True)
class ExchangeSlabOperands:
    """Per-slab metadata bundle for bidirectional ``HostMailbox`` slab exchanges."""

    slab: torch.Tensor
    slot_offsets: torch.Tensor | None
    slot_bytes: int | torch.SymInt
    slab_stride: int
    item_bytes: torch.Tensor | None = None
    put_source: torch.Tensor | None = None
    put_stride: int = 0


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
    """Resolved S3-FIFO ``SlotDirectory`` fetch and put planner launch configuration."""

    block_w: int
    num_warps: int
    cache_modifier: str
    use_pdl: bool


@dataclass(frozen=True, slots=True)
class SlotCacheTransferPlan:
    """Resolved bidirectional ``HostMailbox`` byte-slab exchange launch configuration."""

    block_words: int
    tiles_per_item: int
    num_warps: int
    exchange_max_grid: int
    use_pdl: bool


@dataclass(frozen=True, slots=True)
class SlotCachePlan:
    """Complete execution plan for ``SlotDirectory`` and ``HostMailbox`` stages on a target GPU."""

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
    "HOST_MAILBOX_ALIGNMENT",
    "HOST_MAILBOX_LINUX_DEFAULT_TIMEOUT_NS",
    "HOST_MAILBOX_MAX_ITEMS",
    "HOST_MAILBOX_MAX_SLABS",
    "HOST_MAILBOX_MAX_SLOTS",
    "HOST_MAILBOX_MIN_ITEMS",
    "HOST_MAILBOX_MIN_SLOTS",
    "HOST_MAILBOX_OFF_ACK_SEQ",
    "HOST_MAILBOX_OFF_DONE_SEQ",
    "HOST_MAILBOX_OFF_FETCH_ITEMS",
    "HOST_MAILBOX_OFF_FLAGS",
    "HOST_MAILBOX_OFF_FREE_GEN",
    "HOST_MAILBOX_OFF_NUM_EVICT",
    "HOST_MAILBOX_OFF_NUM_FETCH",
    "HOST_MAILBOX_OFF_NUM_SLABS",
    "HOST_MAILBOX_OFF_PROMOTED_MASK",
    "HOST_MAILBOX_OFF_REQ_SEQ",
    "HOST_MAILBOX_OFF_STATUS",
    "HOST_MAILBOX_OFF_TAG",
    "HOST_MAILBOX_STATE_ELEMENTS",
    "HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS",
    "S3_FIFO_META_LEN",
    "SHARED_STAGES",
    "ExchangeSlabOperands",
    "SlotCacheBackend",
    "SlotCacheEwmaPlan",
    "SlotCacheInputs",
    "SlotCachePlan",
    "SlotCacheS3FifoPlan",
    "SlotCacheTransferPlan",
]

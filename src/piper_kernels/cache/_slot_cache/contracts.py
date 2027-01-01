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
# Single-CTA EWMA query tile compile buckets; requests above the max bucket use multi-tile mode.
EWMA_QUERY_BUCKETS: tuple[int, ...] = (16, 64, 512)
S3_FIFO_META_LEN = 11

# Bidirectional slab-exchange geometry constants (64-word floor, 32-CTA upper ceiling).
TRANSFER_MIN_BLOCK_WORDS = 64
TRANSFER_EXCHANGE_MAX_GRID = 32

# Bidirectional HostMailbox exchange execution phases.
EXCHANGE_PHASE_SYNC = 0
EXCHANGE_PHASE_SUBMIT = 1
EXCHANGE_PHASE_COMPLETE = 2

# HostMailbox binary wire ABI constants (64-byte cacheline-aligned per slot + 64B fault trailer).
HOST_MAILBOX_ALIGNMENT = 64
HOST_MAILBOX_STATE_ELEMENTS = 3  # [seq, arrive, active_seq]
HOST_MAILBOX_MAX_SLABS = 16
HOST_MAILBOX_MIN_SLOTS = 2
HOST_MAILBOX_MAX_SLOTS = 64
HOST_MAILBOX_MIN_ITEMS = 16
HOST_MAILBOX_MAX_ITEMS = 2048
HOST_MAILBOX_LINUX_DEFAULT_TIMEOUT_NS = 5_000_000_000
HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS = 500_000_000

# Packed int64 fault trailer encoding at ring[specs.off_fault]: (seq << 8) | fault_code (0 = OK).
HOST_MAILBOX_FAULT_SEQ_SHIFT = 8
HOST_MAILBOX_FAULT_ACK_TIMEOUT = 1
HOST_MAILBOX_FAULT_FREE_GEN_TIMEOUT = 2
HOST_MAILBOX_FAULT_HOST_STATUS = 3
HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT = 4
HOST_MAILBOX_FAULT_INVALID_PENDING = 5

HOST_MAILBOX_OFF_REQ_SEQ = 0
HOST_MAILBOX_OFF_NUM_FETCH = 8
HOST_MAILBOX_OFF_NUM_EVICT = 12
HOST_MAILBOX_OFF_NUM_SLABS = 16
HOST_MAILBOX_OFF_TAG = 20
HOST_MAILBOX_OFF_FLAGS = 24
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
    has_host: bool = True
    num_multiprocessors: int = 0


@dataclass(frozen=True, slots=True)
class SlotCacheEwmaPlan:
    """Resolved EWMA ``SlotDirectory`` fetch, wave-plan, and wave-map launch configuration."""

    block_q: int
    block_scan: int
    multi_tile: bool
    num_warps: int
    cache_modifier: str
    use_pdl: bool = False
    maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class SlotCacheS3FifoPlan:
    """Resolved S3-FIFO ``SlotDirectory`` fetch and put planner launch configuration."""

    block_w: int
    num_warps: int
    cache_modifier: str
    use_pdl: bool
    maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class SlotCacheTransferPlan:
    """Resolved bidirectional ``HostMailbox`` byte-slab exchange launch configuration."""

    block_words: int
    num_warps: int
    max_grid: int
    use_pdl: bool


class SlotCacheBackend(Protocol):
    """Vendor planner protocol resolving shape/mode metadata into per-stage plans."""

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


__all__ = [
    "EWMA_META_LEN",
    "EWMA_QUERY_BUCKETS",
    "EWMA_RENORM_THRESH",
    "EWMA_SAMPLE_K",
    "EXCHANGE_PHASE_COMPLETE",
    "EXCHANGE_PHASE_SUBMIT",
    "EXCHANGE_PHASE_SYNC",
    "HOST_MAILBOX_ALIGNMENT",
    "HOST_MAILBOX_FAULT_ACK_TIMEOUT",
    "HOST_MAILBOX_FAULT_ACTIVE_IN_FLIGHT",
    "HOST_MAILBOX_FAULT_FREE_GEN_TIMEOUT",
    "HOST_MAILBOX_FAULT_HOST_STATUS",
    "HOST_MAILBOX_FAULT_INVALID_PENDING",
    "HOST_MAILBOX_FAULT_SEQ_SHIFT",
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
    "HOST_MAILBOX_OFF_REQ_SEQ",
    "HOST_MAILBOX_OFF_STATUS",
    "HOST_MAILBOX_OFF_TAG",
    "HOST_MAILBOX_STATE_ELEMENTS",
    "HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS",
    "S3_FIFO_META_LEN",
    "SHARED_STAGES",
    "TRANSFER_EXCHANGE_MAX_GRID",
    "TRANSFER_MIN_BLOCK_WORDS",
    "ExchangeSlabOperands",
    "SlotCacheBackend",
    "SlotCacheEwmaPlan",
    "SlotCacheInputs",
    "SlotCacheS3FifoPlan",
    "SlotCacheTransferPlan",
]

"""Shared Triton-free contracts and ABI constants for vocabulary sampling and verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from piper_kernels._triton.targets import AcceleratorTarget

SHARED_STAGES: frozenset[str] = frozenset({"pipeline", "fallback"})

# Register-resident top-k cap verified zero-spill across supported NVIDIA and AMD GPUs.
FAST_TOP_K = 64
# Compacted candidate buffer capacity per row before falling back to exact radix binary search.
COMPACT_CAP = 256
# Uniform 0.25-nat shift-mergeable gap histogram (63 x 0.25 = 15.75 nats + overflow bin 63).
HIST_BINS = 64
HIST_BIN_SCALE = 4.0
# Stage-5 fallback radix histogram width (8-bit slices of sortable uint32 -> <= 4 passes).
RADIX_BINS = 256
# Maximum chunk splits per row so vectorized Stage-1b reduction stays tiny and L2-hot.
MAX_VOCAB_CHUNKS = 64
MIN_CHUNK_ELEMS = 2048
REDUCE_CHUNK_TILE = 8


@dataclass(frozen=True, slots=True)
class SamplingInputs:
    """CPU shape metadata needed to plan vocabulary sampling and verify launches."""

    num_rows: int
    vocab_size: int


@dataclass(frozen=True, slots=True)
class SamplingPlan:
    """Resolved chunking and warp schedule for sampling and speculative verification."""

    block_v: int
    num_chunks: int
    stage1_warps: int
    compact_warps: int
    reduce_warps: int
    fallback_block_v: int
    fallback_warps: int


class SamplingBackend(Protocol):
    """Vendor planner protocol resolving shape/occupancy metadata into ``SamplingPlan``."""

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: SamplingInputs,
        *,
        sm_count: int = 0,
    ) -> SamplingPlan: ...


__all__ = [
    "COMPACT_CAP",
    "FAST_TOP_K",
    "HIST_BINS",
    "HIST_BIN_SCALE",
    "MAX_VOCAB_CHUNKS",
    "MIN_CHUNK_ELEMS",
    "RADIX_BINS",
    "REDUCE_CHUNK_TILE",
    "SHARED_STAGES",
    "SamplingBackend",
    "SamplingInputs",
    "SamplingPlan",
]

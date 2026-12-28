"""Shared Triton-free contracts, ABI constants, and chunk planning for vocabulary sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_compute_unit_count,
    resolve_max_warps_per_cu,
)

SHARED_STAGES: frozenset[str] = frozenset({"stats", "compact", "reduce", "fallback"})

# Register-resident top-k cap verified zero-spill across supported NVIDIA and AMD GPUs.
FAST_TOP_K = 64
# Compacted candidate buffer capacity per row before falling back to exact radix binary search.
COMPACT_CAP = 256
# Uniform 0.25-nat shift-mergeable gap histogram (63 x 0.25 = 15.75 nats + overflow bin 63).
HIST_BINS = 64
HIST_BIN_SCALE = 4.0
# Fallback radix histogram width (8-bit slices of sortable uint32 -> <= 4 passes).
RADIX_BINS = 256
# Maximum chunk splits per row so vectorized chunk reduction stays tiny and L2-hot.
MAX_VOCAB_CHUNKS = 64
MIN_CHUNK_ELEMS = 2048
REDUCE_CHUNK_TILE = 8
# Latency-hiding warp ceiling per CU/SM (4x 4-warp CTAs/CU), capped at half hardware slots.
_MAX_TARGET_WARPS_PER_CU = 16


def compute_num_chunks(
    target: AcceleratorTarget,
    *,
    num_rows: int,
    vocab_size: int,
    num_multiprocessors: int = 0,
    stats_warps: int = 4,
) -> int:
    """Choose per-row chunk count to saturate SMs/CUs while keeping chunks >= MIN_CHUNK_ELEMS."""
    eff_rows = max(1, num_rows)
    eff_cus = resolve_compute_unit_count(target, num_multiprocessors)
    target_warps = min(_MAX_TARGET_WARPS_PER_CU, resolve_max_warps_per_cu(target) // 2)
    waves_per_cu = max(1, target_warps // max(1, stats_warps))
    max_by_vocab = max(1, (vocab_size + MIN_CHUNK_ELEMS - 1) // MIN_CHUNK_ELEMS)
    target_chunks = max(1, (waves_per_cu * eff_cus + eff_rows - 1) // eff_rows)
    return min(MAX_VOCAB_CHUNKS, max_by_vocab, target_chunks)


@dataclass(frozen=True, slots=True)
class SamplingInputs:
    """CPU shape metadata needed to plan vocabulary sampling and verify launches."""

    num_rows: int
    vocab_size: int


@dataclass(frozen=True, slots=True)
class SamplingPlan:
    """Resolved chunking and per-kernel launch configs for sampling and speculative verify."""

    num_chunks: int
    stats_block_v: int
    stats_warps: int
    compact_block_v: int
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
        num_multiprocessors: int = 0,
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
    "compute_num_chunks",
]

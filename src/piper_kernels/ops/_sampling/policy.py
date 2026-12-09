"""Adaptive Triton launch policy for histogram-pruned vocabulary sampling and verify."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget

# Register-resident top-k cap verified zero-spill across SM80-SM121 and gfx1200/gfx1201.
FAST_TOP_K = 64
# Compacted candidate buffer capacity per row before falling back to exact binary search.
COMPACT_CAP = 256
# Piecewise logit-gap histogram bins (48 fine 0.125-nat + 15 coarse 1-nat + 1 overflow).
HIST_BINS = 64
# Maximum chunk splits per row so Stage-1b scalar reduction stays tiny and L2-hot.
MAX_VOCAB_CHUNKS = 64
MIN_CHUNK_ELEMS = 2048


@dataclass(frozen=True, slots=True)
class SamplingSchedule:
    """Resolved chunking and warp schedule across B=1..96+."""

    block_v: int
    fallback_block_v: int
    num_chunks: int
    stage1_warps: int
    compact_warps: int
    reduce_warps: int
    fallback_warps: int


def select_sampling_schedule(
    target: AcceleratorTarget,
    *,
    num_rows: int,
    vocab_size: int,
    sm_count: int,
) -> SamplingSchedule:
    """Choose chunk count and warp config to saturate SMs across B=1..96+."""
    del target  # Same zero-spill Triton tile geometry generalizes across SM8x, SM12x, and gfx120x.
    block_v = 2048
    eff_rows = max(1, num_rows)
    eff_sms = max(1, sm_count)

    # Cap chunk count by vocab size so every chunk processes at least MIN_CHUNK_ELEMS.
    max_by_vocab = max(1, (vocab_size + MIN_CHUNK_ELEMS - 1) // MIN_CHUNK_ELEMS)
    # Target ~2 CTAs/SM overall: high parallelism at B=1, minimal scratch at B=64..96.
    target_chunks = max(1, (2 * eff_sms + eff_rows - 1) // eff_rows)
    num_chunks = min(MAX_VOCAB_CHUNKS, max_by_vocab, target_chunks)

    return SamplingSchedule(
        block_v=block_v,
        fallback_block_v=256,
        num_chunks=num_chunks,
        stage1_warps=4,
        compact_warps=8,
        reduce_warps=4,
        fallback_warps=8,
    )


__all__ = [
    "COMPACT_CAP",
    "FAST_TOP_K",
    "HIST_BINS",
    "MAX_VOCAB_CHUNKS",
    "SamplingSchedule",
    "select_sampling_schedule",
]

"""Adaptive Triton launch policy for 2-pass histogram-pruned vocabulary sampling and verify."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget

# Register-resident top-k cap verified zero-spill across SM80-SM121 and gfx1200/gfx1201.
FAST_TOP_K = 64
# Compacted candidate buffer capacity per row before falling back to exact binary search.
COMPACT_CAP = 256
# Uniform 0.25-nat shift-mergeable gap histogram (63 x 0.25 = 15.75 nats + overflow bin 63).
HIST_BINS = 64
HIST_BIN_SCALE = 4.0
# Stage 5 fallback radix histogram width (8-bit slices of sortable uint32 -> <= 4 passes).
RADIX_BINS = 256
# Maximum chunk splits per row so vectorized Stage-1b reduction stays tiny and L2-hot.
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
    """Choose chunk count and warp config to saturate SMs/CUs across B=1..96+."""
    block_v = 2048
    eff_rows = max(1, num_rows)
    eff_sms = max(1, sm_count)

    # Cap chunk count by vocab size so every chunk processes at least MIN_CHUNK_ELEMS.
    max_by_vocab = max(1, (vocab_size + MIN_CHUNK_ELEMS - 1) // MIN_CHUNK_ELEMS)
    # On AMD RDNA4, multi_processor_count reports WGPs (2 CUs/WGP), so target 8 CTAs/WGP
    # (4 CTAs/CU) to keep wave occupancy high across B=1..64 and avoid the 1-CTA/CU cliff;
    # on NVIDIA, target 2 CTAs/SM.
    ctas_per_sm = 8 if target.is_amd_hip else 2
    target_chunks = max(1, (ctas_per_sm * eff_sms + eff_rows - 1) // eff_rows)
    num_chunks = min(MAX_VOCAB_CHUNKS, max_by_vocab, target_chunks)

    return SamplingSchedule(
        block_v=block_v,
        fallback_block_v=1024 if target.is_amd_hip else 2048,
        num_chunks=num_chunks,
        stage1_warps=4,
        compact_warps=4,
        reduce_warps=4,
        fallback_warps=4 if target.is_amd_hip else 8,
    )


__all__ = [
    "COMPACT_CAP",
    "FAST_TOP_K",
    "HIST_BINS",
    "HIST_BIN_SCALE",
    "MAX_VOCAB_CHUNKS",
    "RADIX_BINS",
    "SamplingSchedule",
    "select_sampling_schedule",
]

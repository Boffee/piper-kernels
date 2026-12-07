"""Shared Triton-free schedule dataclasses and portable defaults for sparse indexing.

Kept Triton-free so scheduling decisions can be inspected and unit-tested without
importing Triton. NVIDIA SM80+ overrides live in ``_nvidia/policy.py`` and AMD
ROCm / RDNA4 overrides live in ``_amd/policy.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Maximum top_k handled by Stage 3 in-register tl.sort on compacted candidates.
PARALLEL_HIST_MAX_TOP_K = 2048
# Maximum K_blocks handled by single-tile 4x8-bit in-register radix (zero candidate workspace).
SINGLE_TILE_MAX_K = 4096
_PORTABLE_CAND_WORKSPACE_MAX_BYTES = 16 * 1024 * 1024


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def resolve_single_cta_block_n(k_blocks: int) -> int:
    """Return ``BLOCK_N`` for 1-CTA radix (full row up to ``SINGLE_TILE_MAX_K``, else 2048)."""
    if k_blocks <= SINGLE_TILE_MAX_K:
        return max(256, next_power_of_2(k_blocks))
    return 2048


def resolve_single_cta_cand_cap(
    max_chunk_rows: int,
    k_blocks: int,
    top_k: int,
    *,
    max_bytes: int,
) -> int:
    """Resolve bounded per-row candidate capacity for 2-pass 1-CTA radix (0 when single-tile)."""
    if k_blocks <= SINGLE_TILE_MAX_K:
        return 0
    mem_cap = max_bytes // (8 * max(1, max_chunk_rows))
    desired_cap = max(4096, 4 * top_k)
    cand_cap = min(k_blocks, desired_cap, mem_cap)
    return 0 if cand_cap < top_k else cand_cap


def resolve_qh_tiling(q_chunk: int, h_idx: int) -> tuple[int, int]:
    """Choose ``(block_q, block_h)`` tile sizes for query rows and indexer heads."""
    if h_idx <= 4:
        return (4 if q_chunk <= 4 else 16), 4
    if h_idx <= 8:
        return (2 if q_chunk <= 2 else 8), 8
    if h_idx <= 16:
        return (1 if q_chunk == 1 else 4), 16
    if h_idx <= 32:
        return (1 if q_chunk == 1 else 2), 32
    return 1, 64


@dataclass(frozen=True, slots=True)
class SparseIndexerScoreSchedule:
    """Resolved launch schedule for ``_sparse_indexer_score_kernel``."""

    block_q: int
    block_h: int
    block_k: int
    block_d: int
    num_warps: int
    num_stages: int
    swap_grid: bool
    q_subs: int = 1


@dataclass(frozen=True, slots=True)
class SparseIndexerRadixSchedule:
    """Resolved launch schedule for sparse indexer radix selection."""

    use_parallel_hist: bool
    num_splits: int
    cand_cap: int
    block_n: int
    finalize_block_n: int
    finalize_reg_cap: int
    hist_warps: int
    filter_warps: int
    finalize_warps: int
    single_cta_block_n: int
    single_cta_reg_cap: int
    single_cta_warps: int
    hist_bits: int = 10
    fused_score_hist_splits: int = 0
    fused_score_hist_max_h: int = 0
    fused_score_hist_block_k: int = 128


def select_portable_score_schedule(
    q_chunk: int,
    h_idx: int,
    d_idx: int,
    dtype: torch.dtype,
    *,
    key_dtype: torch.dtype | None = None,
) -> SparseIndexerScoreSchedule:
    """Select portable score tiling defaults (safe across CUDA and ROCm targets)."""
    block_q, block_h = resolve_qh_tiling(q_chunk, h_idx)
    is_int8 = key_dtype is torch.int8
    is_fp32 = not is_int8 and dtype is torch.float32
    if is_int8:
        # Minimum BLOCK_D=32 ensures native INT8 MMA/WMMA on both CUDA and ROCm.
        block_d = 64 if d_idx >= 64 else 32
    else:
        max_bd = 32 if is_fp32 else 64
        block_d = max_bd if d_idx >= max_bd else max(16, next_power_of_2(d_idx))
    return SparseIndexerScoreSchedule(
        block_q=block_q,
        block_h=block_h,
        block_k=64,
        block_d=block_d,
        num_warps=8 if is_fp32 else 4,
        num_stages=2,
        swap_grid=False,
    )


def select_portable_radix_schedule(
    max_chunk_rows: int,
    k_blocks: int,
    top_k: int,
) -> SparseIndexerRadixSchedule:
    """Select portable radix schedule defaults (validated across CUDA and ROCm)."""
    single_cta_bn = resolve_single_cta_block_n(k_blocks)
    use_parallel = top_k <= PARALLEL_HIST_MAX_TOP_K and max_chunk_rows <= 16 and k_blocks >= 8192
    num_splits = 1
    if use_parallel:
        by_rows = max(1, 32 // max_chunk_rows)
        by_k = k_blocks // 2048
        num_splits = min(32, by_rows, by_k)
    if num_splits < 2:
        cand_cap = resolve_single_cta_cand_cap(
            max_chunk_rows, k_blocks, top_k, max_bytes=_PORTABLE_CAND_WORKSPACE_MAX_BYTES
        )
        return SparseIndexerRadixSchedule(
            use_parallel_hist=False,
            num_splits=1,
            cand_cap=cand_cap,
            block_n=2048,
            finalize_block_n=1024,
            finalize_reg_cap=1024,
            hist_warps=4,
            filter_warps=4,
            finalize_warps=4,
            single_cta_block_n=single_cta_bn,
            single_cta_reg_cap=2048,
            single_cta_warps=8,
            hist_bits=10,
        )
    cand_cap = min(k_blocks, max(8192, 4 * top_k))
    return SparseIndexerRadixSchedule(
        use_parallel_hist=True,
        num_splits=num_splits,
        cand_cap=cand_cap,
        block_n=2048,
        finalize_block_n=1024,
        finalize_reg_cap=1024,
        hist_warps=4,
        filter_warps=4,
        finalize_warps=4,
        single_cta_block_n=single_cta_bn,
        single_cta_reg_cap=2048,
        single_cta_warps=8,
        hist_bits=10,
    )


__all__ = [
    "PARALLEL_HIST_MAX_TOP_K",
    "SINGLE_TILE_MAX_K",
    "SparseIndexerRadixSchedule",
    "SparseIndexerScoreSchedule",
    "next_power_of_2",
    "resolve_qh_tiling",
    "resolve_single_cta_block_n",
    "resolve_single_cta_cand_cap",
    "select_portable_radix_schedule",
    "select_portable_score_schedule",
]

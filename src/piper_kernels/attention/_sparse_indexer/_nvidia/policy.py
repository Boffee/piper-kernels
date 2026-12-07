"""NVIDIA SM80+ execution schedules for sparse indexer scoring and radix top-k.

Kept Triton-free so schedule selection can be inspected and unit-tested without
importing Triton. Shared dataclasses live in ``_sparse_indexer/policy.py``, host
orchestration lives in ``_sparse_indexer/driver.py``, and parameterized Triton
kernels live in ``_sparse_indexer/kernels/``.
"""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from ..policy import (
    PARALLEL_HIST_MAX_TOP_K,
    SINGLE_TILE_MAX_K,
    SparseIndexerRadixSchedule,
    SparseIndexerScoreSchedule,
    next_power_of_2,
    resolve_qh_tiling,
    resolve_single_cta_block_n,
    resolve_single_cta_cand_cap,
)

# Cap transient candidate workspace (cand_u + cand_ids = 8 bytes/entry) to 32 MiB so
# signed and positive-weight DSA (top_k=2048, Q_chunk=128 -> 32K cap/row) avoid overflow.
_CAND_WORKSPACE_MAX_BYTES = 32 * 1024 * 1024


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses the NVIDIA SM80+ sparse indexer schedules."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def select_score_schedule(
    target: AcceleratorTarget,
    *,
    q_chunk: int,
    k_blocks: int,
    h_idx: int,
    d_idx: int,
    dtype: torch.dtype,
    key_dtype: torch.dtype | None = None,
) -> SparseIndexerScoreSchedule:
    """Resolve zero-spill SM80+ score tiling, pipelining, K-reuse, and L2 grid order.

    ``swap_grid=True`` maps ``pid_q`` to ``program_id(0)`` and ``pid_k`` to
    ``program_id(1)`` so concurrent CTAs share each K tile in L2 across all query
    tiles in the chunk instead of re-streaming long-context K from DRAM.
    """
    block_q, block_h = resolve_qh_tiling(q_chunk, h_idx)
    single_h_chunk = h_idx <= block_h
    is_int8 = key_dtype is torch.int8
    is_fp32 = not is_int8 and dtype is torch.float32
    if is_int8:
        # INT8 MMA (m16n8k32) on SM80/89/120 requires BLOCK_D >= 32 and stays zero-spill
        # across all Q/H/D tiles with BLOCK_D=64 (32 when d_idx < 64).
        block_d = 64 if d_idx >= 64 else 32
    else:
        block_d = 32 if d_idx >= 32 else max(16, next_power_of_2(d_idx))

    if is_fp32 or not single_h_chunk:
        # FP32 and multi-H reduction (which keeps row_score live across the h0 loop)
        # stay zero-spill across SM80/89/120/121 at K=64, 4 warps, 2 stages.
        return SparseIndexerScoreSchedule(
            block_q=block_q,
            block_h=block_h,
            block_k=64,
            block_d=block_d,
            num_warps=4,
            num_stages=2,
            swap_grid=True,
        )

    # Single-H BF16/FP16/INT8 on SM80+: K=128 keeps high Tensor Core efficiency;
    # keep K=64 for tiny K_blocks <= 64 to avoid half-masked tiles.
    block_k = 64 if k_blocks <= 64 else 128

    # Single-D-tile INT8 K-reuse (Q_SUBS > 1): load one [BLOCK_D, BLOCK_K] int8 K tile
    # once and sweep Q_SUBS consecutive BLOCK_Q sub-tiles, eliminating redundant K reads.
    # Verified 0-spill across SM80/86/89/120/121 at 4 warps, 2 stages:
    # - DSA (H=64, BQ=1): up to Q_SUBS=16 -> ~99.5% of SM120 empirical INT8 TC peak.
    # - Qwen4 (H=4, BQ=16): Q_SUBS=2 -> ~10% faster prefill score with 0 spills on SM80-121.
    if is_int8 and block_k == 128 and d_idx <= 128:
        if block_h == 64 and q_chunk >= 2:
            q_subs = 16 if q_chunk >= 16 else (8 if q_chunk >= 8 else (4 if q_chunk >= 4 else 2))
            return SparseIndexerScoreSchedule(
                block_q=1,
                block_h=64,
                block_k=128,
                block_d=max(32, next_power_of_2(d_idx)),
                num_warps=4,
                num_stages=2,
                swap_grid=True,
                q_subs=q_subs,
            )
        if block_h == 4 and block_q == 16 and q_chunk >= 32:
            return SparseIndexerScoreSchedule(
                block_q=16,
                block_h=4,
                block_k=128,
                block_d=max(32, next_power_of_2(d_idx)),
                num_warps=4,
                num_stages=2,
                swap_grid=True,
                q_subs=2,
            )

    if is_int8 and block_h == 16 and q_chunk >= 8:
        # INT8 MMA uses ~half the registers of BF16 on SM120, so BLOCK_Q=8 (M=128) at
        # 8 warps doubles K reuse in L2 with 0 spills across SM80/89/120/121.
        block_q = 8
    if is_int8:
        # M=64 INT8 tiles run faster at 4 warps with 0 spills;
        # M=128 tiles (H=16 prefill Q=8) and SM89 H=32 prefill use 8 warps.
        use_8_warps = (block_q * block_h) > 64 or (
            target.is_cuda_capability(8, 9) and block_h == 32 and block_q >= 2
        )
    else:
        # Use 8 warps when BLOCK_Q >= 8 (large [BLOCK_Q, BLOCK_K] row_score epilogue) or on
        # SM89 H=32 prefill (where ptxas spills 20B at 4 warps) so every target stays 0-spill.
        use_8_warps = block_q >= 8 or (
            target.is_cuda_capability(8, 9) and block_h == 32 and block_q >= 2
        )
    return SparseIndexerScoreSchedule(
        block_q=block_q,
        block_h=block_h,
        block_k=block_k,
        block_d=block_d,
        num_warps=8 if use_8_warps else 4,
        num_stages=3,
        swap_grid=True,
    )


def select_radix_schedule(
    target: AcceleratorTarget,
    *,
    max_chunk_rows: int,
    k_blocks: int,
    top_k: int,
    num_sms: int,
    q_chunk: int = 1,
) -> SparseIndexerRadixSchedule:
    """Resolve zero-spill SM80+ radix, fused decode score, and SM100+ PDL schedules."""
    # 10-bit (1024-bin) histograms stay 0-spill across SM80/86/89/120/121 and minimize
    # SMEM/atomics for top_k <= 512 (Qwen4/FlashNext); top_k > 512 (DSA top_k=2048) uses
    # 11-bit (2048-bin) to keep candidate counts inside Stage 3's in-register REG_CAP=4096.
    # For small-row decode/MTP (rows <= 8) up to K_blocks <= 8192 (32K ctx at k_group=4),
    # single-tile 4x8-bit in-register radix at 16 warps (0B spills across SM80-121) replaces
    # the 4-op parallel pipeline with 2 kernels and zero scratch.
    small_rows = max_chunk_rows <= 8
    rows = max(1, max_chunk_rows)
    single_tile_max_k = 8192 if small_rows else SINGLE_TILE_MAX_K
    single_cta_bn = resolve_single_cta_block_n(k_blocks, max_single_tile_k=single_tile_max_k)
    single_tile_8bit = k_blocks <= single_cta_bn
    single_cta_warps = (
        16
        if (single_tile_8bit and single_cta_bn >= 8192)
        else (8 if (single_tile_8bit and single_cta_bn > 2048) else 4)
    )
    eff_sms = max(32, num_sms)

    use_parallel = top_k <= PARALLEL_HIST_MAX_TOP_K and (
        (small_rows and k_blocks >= 16384)
        or (max_chunk_rows < eff_sms and k_blocks >= 32768)
        or k_blocks >= 131072
    )
    block_n = 1024 if (small_rows and k_blocks <= 65536) else 2048
    num_splits = 1
    if use_parallel:
        split_cap = 128 if max_chunk_rows <= 1 else (64 if small_rows else 16)
        target_ctas = max(128, eff_sms * 6)
        by_sms = max(2, (target_ctas + rows - 1) // rows)
        num_splits = min(split_cap, k_blocks // block_n, by_sms)

    is_parallel = num_splits >= 2
    can_fuse_q1 = q_chunk == 1 and small_rows
    num_k_tiles = (k_blocks + 127) // 128

    if is_parallel:
        mem_cap = _CAND_WORKSPACE_MAX_BYTES // (8 * rows)
        cand_cap = min(k_blocks, max(2 * top_k, min(max(16384, 16 * top_k), mem_cap)))
        # Target ~2 full SM waves (e.g. 340 CTAs on 170-SM RTX 5090), dividing tiles cleanly
        # so 64K-1M saturate GDDR7 while batched B>1 avoids excess histogram atomic contention.
        total_target = eff_sms * 2
        tiles_per_cta = max(1, (num_k_tiles * rows + total_target - 1) // total_target)
        fused_splits = (
            min(512, max(1, (num_k_tiles + tiles_per_cta - 1) // tiles_per_cta))
            if can_fuse_q1
            else 0
        )
    else:
        cand_cap = resolve_single_cta_cand_cap(
            max_chunk_rows,
            k_blocks,
            top_k,
            max_bytes=_CAND_WORKSPACE_MAX_BYTES,
            max_single_tile_k=single_tile_max_k,
        )
        per_row_cap = min(128, max(1, eff_sms // rows))
        fused_splits = min(per_row_cap, max(1, num_k_tiles)) if can_fuse_q1 else 0

    return SparseIndexerRadixSchedule(
        use_parallel_hist=is_parallel,
        num_splits=num_splits if is_parallel else 1,
        cand_cap=cand_cap,
        block_n=block_n,
        finalize_block_n=2048,
        finalize_reg_cap=4096 if (top_k > 512 or (small_rows and k_blocks >= 32768)) else 2048,
        hist_warps=8,
        filter_warps=8 if small_rows else 4,
        finalize_warps=8 if (top_k > 512 or small_rows) else 4,
        single_cta_block_n=single_cta_bn,
        single_cta_reg_cap=2048,
        single_cta_warps=single_cta_warps,
        hist_bits=11 if (is_parallel and top_k > 512) else 10,
        fused_score_hist_splits=fused_splits,
        fused_score_hist_max_h=64 if fused_splits > 0 else 0,
        fused_score_hist_block_k=128,
        use_pdl=target.supports_pdl and small_rows,
    )


__all__ = [
    "select_radix_schedule",
    "select_score_schedule",
    "supports_target",
]

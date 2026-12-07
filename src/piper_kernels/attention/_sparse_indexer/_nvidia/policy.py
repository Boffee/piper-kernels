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
    """Resolve zero-spill SM80+ radix and fused decode score schedules."""
    _ = target
    # 10-bit (1024-bin) histograms stay 0-spill across SM80/86/89/120/121 at BLOCK_N=2048,
    # halve histogram SMEM (4 KiB vs 8 KiB) for higher occupancy, and beat 11-bit across
    # Qwen4 and DSA decode/MTP/prefill shapes. For K_blocks <= 4096, single-tile 4x8-bit
    # in-register radix eliminates candidate workspace and extra u_buf scans (0B spills).
    single_cta_bn = resolve_single_cta_block_n(k_blocks)
    single_cta_warps = 8 if (k_blocks <= SINGLE_TILE_MAX_K and single_cta_bn > 2048) else 4
    eff_sms = max(32, num_sms)

    # Use parallel global 10-bit histogram + compact + in-register Stage 3 when:
    # - top_k fits in Stage 3's in-register tl.sort (<= 2048, covering Qwen4=512 & DSA=2048)
    # - Small-Q decode/MTP (rows <= 8) with K_blocks >= 8192 (eliminates 1-SM cliff at 32K/64K
    #   and enables fused score+inline-Q-quant+hist to drop 2 kernel launches), OR
    # - Mid-Q rows < eff_sms with K_blocks >= 32768 (e.g. 1M prefill Q_chunk=64), OR
    # - K_blocks >= 131072 (DSA 128K prefill) where multi-CTA filtering saturates bandwidth.
    use_parallel_hist = top_k <= PARALLEL_HIST_MAX_TOP_K and (
        (max_chunk_rows <= 8 and k_blocks >= 8192)
        or (max_chunk_rows < eff_sms and k_blocks >= 32768)
        or k_blocks >= 131072
    )

    num_splits = 1
    if use_parallel_hist:
        by_k = k_blocks // 2048
        if max_chunk_rows <= 1:
            split_cap = 128
        elif max_chunk_rows <= 8:
            split_cap = 64
        else:
            split_cap = 16
        rows = max(1, max_chunk_rows)
        target_ctas = max(128, eff_sms * 6)
        by_sms = max(2, (target_ctas + rows - 1) // rows)
        num_splits = min(split_cap, by_k, by_sms)

    # Stage 3 finalize config: 0-spill across SM80/86/89/120/121.
    # For top_k > 512 (e.g. DSA top_k=2048), REG_CAP=4096 at 8 warps captures 99%+ of
    # signed rows in one register load with 0B spills on SM80-121.
    fin_reg_cap = 4096 if top_k > 512 else 2048
    fin_warps = 8 if top_k > 512 else 4

    # Fused INT8 decode score + inline Q quant (+ Pass-0 hist when parallel): Q=1 only (covers
    # both B=1 and batched B>1 decode where each batch row has its own K; multi-row MTP uses
    # BLOCK_Q>=4 to share K across queries). Verified 0B spills across SM80-121 for H<=64, D<=256.
    can_fuse_q1 = q_chunk == 1 and max_chunk_rows <= 8

    if num_splits < 2:
        cand_cap = resolve_single_cta_cand_cap(
            max_chunk_rows, k_blocks, top_k, max_bytes=_CAND_WORKSPACE_MAX_BYTES
        )
        fused_splits = 0
        if can_fuse_q1:
            num_k_tiles = (k_blocks + 127) // 128
            per_row_cap = min(128, max(1, eff_sms // max(1, max_chunk_rows)))
            fused_splits = min(per_row_cap, max(1, num_k_tiles))
        return SparseIndexerRadixSchedule(
            use_parallel_hist=False,
            num_splits=1,
            cand_cap=cand_cap,
            block_n=2048,
            finalize_block_n=2048,
            finalize_reg_cap=fin_reg_cap,
            hist_warps=8,
            filter_warps=4,
            finalize_warps=fin_warps,
            single_cta_block_n=single_cta_bn,
            single_cta_reg_cap=2048,
            single_cta_warps=single_cta_warps,
            hist_bits=10,
            fused_score_hist_splits=fused_splits,
            fused_score_hist_max_h=64 if fused_splits > 0 else 0,
            fused_score_hist_block_k=128,
        )

    mem_cap = _CAND_WORKSPACE_MAX_BYTES // (8 * max(1, max_chunk_rows))
    desired_cap = max(16384, 16 * top_k)
    cand_cap = min(k_blocks, max(2 * top_k, min(desired_cap, mem_cap)))

    fused_splits = 0
    if can_fuse_q1:
        num_k_tiles = (k_blocks + 127) // 128
        tiles_per_cta = 2 if k_blocks <= 32768 else 4
        per_row_cap = min(256, max(1, (eff_sms * 4) // max(1, max_chunk_rows)))
        fused_splits = min(per_row_cap, max(1, num_k_tiles // tiles_per_cta))

    return SparseIndexerRadixSchedule(
        use_parallel_hist=True,
        num_splits=num_splits,
        cand_cap=cand_cap,
        block_n=2048,
        finalize_block_n=2048,
        finalize_reg_cap=fin_reg_cap,
        hist_warps=8,
        filter_warps=4,
        finalize_warps=fin_warps,
        single_cta_block_n=single_cta_bn,
        single_cta_reg_cap=2048,
        single_cta_warps=single_cta_warps,
        hist_bits=10,
        fused_score_hist_splits=fused_splits,
        fused_score_hist_max_h=64 if fused_splits > 0 else 0,
        fused_score_hist_block_k=128,
    )


__all__ = [
    "select_radix_schedule",
    "select_score_schedule",
    "supports_target",
]

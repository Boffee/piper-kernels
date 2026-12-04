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
    SparseIndexerRadixSchedule,
    SparseIndexerScoreSchedule,
    next_power_of_2,
    resolve_qh_tiling,
)

_CAND_WORKSPACE_MAX_BYTES = 16 * 1024 * 1024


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
    """Resolve zero-spill SM80+ score tiling, pipelining, and L2-friendly grid order.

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

    # Single-H BF16/FP16/INT8 on SM80+: K=128, 3-stage cp.async pipeline keeps high
    # occupancy and hits ~96-100% of SM120 BF16->FP32 peak and ~86% of SM120 INT8 GEMM peak.
    # For tiny K_blocks <= 64, keep K=64 to avoid half-masked tiles.
    block_k = 64 if k_blocks <= 64 else 128
    if is_int8 and block_h == 16 and q_chunk >= 8:
        # INT8 MMA uses ~half the registers of BF16 on SM120, so BLOCK_Q=8 (M=128) at
        # 8 warps doubles K reuse in L2 with 0 spills across SM80/89/120/121.
        block_q = 8
    if is_int8:
        # M=64 INT8 tiles (including H=4 prefill Q=16) run faster at 4 warps with 0 spills;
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
) -> SparseIndexerRadixSchedule:
    """Resolve SM80+ radix selection mode (2-pass parallel 11-bit hist vs 1-CTA 11-11-10)."""
    # SM89 ptxas spills 16B on 1-CTA 11-11-10 at BLOCK_N=4096; BLOCK_N=2048 is 0-spill.
    max_1cta_bn = 2048 if target.is_cuda_capability(8, 9) else 4096
    single_cta_bn = min(max_1cta_bn, max(256, next_power_of_2(k_blocks)))

    # Use 2-pass parallel global 11-bit histogram + compact + Stage 3 when:
    # - top_k fits in Stage 3's in-register tl.sort (<= 2048, covering Qwen4=512 & DSA=2048)
    # - K_blocks >= 32768 (below 32K blocks, 1-CTA 11-11-10 finishes in <= 4 iterations
    #   and beats 3-kernel parallel overhead in both eager and CUDA-graphed decode)
    # - Either 1-CTA under-saturates SMs (decode, MTP, 1M prefill Q_chunk=64) or K >= 128K
    #   where cutting u_buf reads from 4 passes to 2 passes beats 1-CTA even at full SM count.
    eff_sms = max(32, num_sms)
    use_parallel_hist = (
        top_k <= PARALLEL_HIST_MAX_TOP_K
        and k_blocks >= 32768
        and (max_chunk_rows < eff_sms or k_blocks >= 131072)
    )

    num_splits = 1
    if use_parallel_hist:
        # Size splits so every split processes at least 2048 elements while keeping total CTAs
        # near ~6x SM count (bounded at 128 splits for decode and 64 for MTP to limit atomics).
        # Ceiling division avoids odd split counts (e.g. 16 instead of 15 at Q_chunk=64 on 170 SMs).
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

    if num_splits < 2:
        return SparseIndexerRadixSchedule(
            use_parallel_hist=False,
            use_11bit_1cta=True,
            num_splits=1,
            cand_cap=0,
            block_n=2048,
            finalize_block_n=1024,
            hist_warps=8,
            filter_warps=4,
            finalize_warps=4,
            single_cta_block_n=single_cta_bn,
            single_cta_warps=8,
            hist_bits=11,
        )

    # Bound transient candidate buffer (cand_u + cand_ids = 8 bytes/entry) to <= 16 MiB
    # while keeping >= max(16384, 8 * top_k) per row whenever memory allows so signed-weight
    # DSA top_k=2048 rows avoid overflowing into the slow 1-CTA fallback scan.
    mem_cap = _CAND_WORKSPACE_MAX_BYTES // (8 * max(1, max_chunk_rows))
    desired_cap = max(16384, 8 * top_k)
    cand_cap = min(k_blocks, max(2 * top_k, min(desired_cap, mem_cap)))

    return SparseIndexerRadixSchedule(
        use_parallel_hist=True,
        use_11bit_1cta=True,
        num_splits=num_splits,
        cand_cap=cand_cap,
        block_n=2048,
        finalize_block_n=1024,
        hist_warps=8,
        filter_warps=4,
        finalize_warps=4,
        single_cta_block_n=single_cta_bn,
        single_cta_warps=8,
        hist_bits=11,
    )


__all__ = [
    "select_radix_schedule",
    "select_score_schedule",
    "supports_target",
]

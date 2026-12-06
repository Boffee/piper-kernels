"""AMD ROCm / RDNA4 execution schedules for sparse indexer scoring and radix top-k.

Kept Triton-free so schedule selection can be inspected and unit-tested without
importing Triton. Shared dataclasses live in ``_sparse_indexer/policy.py``, host
orchestration lives in ``_sparse_indexer/driver.py``, and parameterized Triton
kernels live in ``_sparse_indexer/kernels/``.
"""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from ..policy import (
    PARALLEL_HIST_MAX_TOP_K,
    SparseIndexerRadixSchedule,
    SparseIndexerScoreSchedule,
    next_power_of_2,
    resolve_qh_tiling,
    resolve_single_cta_cand_cap,
)

_CAND_WORKSPACE_MAX_BYTES = 16 * 1024 * 1024
# RDNA4 has an 8 MiB L2 cache: when pooled keys fit in L2, standard (K, Q) grid order
# avoids extra wave dispatch overhead; above 8 MiB, swapped (Q, K) grid order shares K
# tiles across concurrent CUs in L2 / Infinity Cache (~1.6-2x faster 1M prefill).
_SWAP_GRID_KEY_BYTES_THRESHOLD = 8 * 1024 * 1024


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses the AMD RDNA4 sparse indexer schedules."""
    return target.is_hip_architecture(*GFX120X_ARCHITECTURES)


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
    """Resolve zero-spill AMD RDNA4 score tiling and L2/Infinity-Cache grid order."""
    _ = target
    block_q, block_h = resolve_qh_tiling(q_chunk, h_idx)
    resolved_key_dtype = dtype if key_dtype is None else key_dtype
    is_int8 = resolved_key_dtype is torch.int8
    is_fp32 = not is_int8 and dtype is torch.float32
    swap_grid = k_blocks * d_idx * resolved_key_dtype.itemsize > _SWAP_GRID_KEY_BYTES_THRESHOLD
    if is_int8:
        # Pre-quantized BLOCK_K=64 WMMA tiles stay <=256 VGPRs (0 spills) across all shapes.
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
        swap_grid=swap_grid,
    )


def select_radix_schedule(
    target: AcceleratorTarget,
    *,
    max_chunk_rows: int,
    k_blocks: int,
    top_k: int,
    num_cus: int,
) -> SparseIndexerRadixSchedule:
    """Resolve zero-spill AMD RDNA4 10-bit radix schedule (parallel vs 2-pass 1-CTA).

    On RDNA4 (``gfx1200``/``gfx1201``), 10-bit (1024-bin) LDS histograms stay 0-VGPR/0-SGPR
    spill across both single-CTA 2-pass compaction (``BLOCK_N=2048, REG_CAP=2048, 8 warps``)
    and parallel Stage 3 finalize (``BLOCK_N=1024, REG_CAP=1024, 4 warps``).
    - Small contexts (``K_blocks < 32768``) and high-row prefill (``rows > 16``) use
      single-CTA 2-pass 10-bit radix (cutting full ``u_buf`` scans from 5 passes to 2).
    - Long-context decode / MTP (``K_blocks >= 32768``, ``rows <= 16``, ``top_k <= 2048``)
      uses parallel 10-bit histogram + filter + in-register finalize, with fused decode
      ``score+inline_q+hist`` enabled for ``H <= 16`` at ``BLOCK_K=64`` (0 VGPR/SGPR spills).
    """
    _ = target
    single_cta_bn = min(2048, max(256, next_power_of_2(k_blocks)))
    eff_cus = max(32, num_cus)

    use_parallel = top_k <= PARALLEL_HIST_MAX_TOP_K and max_chunk_rows <= 16 and k_blocks >= 32768
    block_n = 2048
    num_splits = 1
    if use_parallel:
        by_k = k_blocks // block_n
        if max_chunk_rows <= 1:
            split_cap = min(64, eff_cus)
        elif max_chunk_rows <= 4:
            split_cap = min(32, max(8, eff_cus // max_chunk_rows))
        else:
            split_cap = min(16, max(4, eff_cus // max_chunk_rows))
        num_splits = min(split_cap, by_k)

    if num_splits < 2:
        cand_cap = resolve_single_cta_cand_cap(
            max_chunk_rows, k_blocks, top_k, max_bytes=_CAND_WORKSPACE_MAX_BYTES
        )
        return SparseIndexerRadixSchedule(
            use_parallel_hist=False,
            num_splits=1,
            cand_cap=cand_cap,
            block_n=block_n,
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

    mem_cap = _CAND_WORKSPACE_MAX_BYTES // (8 * max(1, max_chunk_rows))
    desired_cap = max(16384, 8 * top_k)
    cand_cap = min(k_blocks, max(2 * top_k, min(desired_cap, mem_cap)))

    fused_splits = 0
    if max_chunk_rows == 1:
        num_k_tiles = (k_blocks + 63) // 64
        fused_splits = min(64, eff_cus, max(1, num_k_tiles // 4))

    return SparseIndexerRadixSchedule(
        use_parallel_hist=True,
        num_splits=num_splits,
        cand_cap=cand_cap,
        block_n=block_n,
        finalize_block_n=1024,
        finalize_reg_cap=1024,
        hist_warps=4,
        filter_warps=4,
        finalize_warps=4,
        single_cta_block_n=single_cta_bn,
        single_cta_reg_cap=2048,
        single_cta_warps=8,
        hist_bits=10,
        fused_score_hist_splits=fused_splits,
        fused_score_hist_max_h=16,
        fused_score_hist_block_k=64,
    )


__all__ = [
    "select_radix_schedule",
    "select_score_schedule",
    "supports_target",
]

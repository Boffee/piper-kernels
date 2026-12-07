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
    SINGLE_TILE_MAX_K,
    SparseIndexerRadixSchedule,
    SparseIndexerScoreSchedule,
    next_power_of_2,
    resolve_qh_tiling,
    resolve_single_cta_block_n,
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
    q_chunk: int = 1,
) -> SparseIndexerRadixSchedule:
    """Resolve zero-spill AMD RDNA4 radix and fused decode score schedules.

    Matches the unified 3-regime layout used on NVIDIA:
    - Short contexts (``K_blocks <= 4096``, up to 16K ctx at ``k_group=4``): 1-load
      in-register 4x8-bit radix (``BLOCK_N <= 4096, 8 warps``) with zero workspace;
      ``Q=1`` INT8 decode fuses inline Q quant into multi-CU scoring (2 kernels).
    - Medium/long decode & MTP (``K_blocks >= 8192``, ``rows <= 16``, ``top_k <= 2048``):
      parallel 10-bit filter + in-register finalize (``REG_CAP=2048, 8 warps``, 0 spills),
      with fused ``score+hist`` for ``Q=1`` INT8 (``H <= 16, D <= 256``).
    - High-row prefill (``rows > 16``): 2-pass 1-CTA 10-bit radix.
    """
    _ = target
    # ROCm reports WGP count in multi_processor_count on RDNA4 (2 CUs per WGP; e.g., 32 WGPs
    # = 64 CUs on RX 9070 XT). Scale by 2x so single-row decode saturates all CUs.
    eff_cus = max(32, num_cus * 2)
    single_tile = k_blocks <= SINGLE_TILE_MAX_K
    single_cta_bn = resolve_single_cta_block_n(k_blocks)

    use_parallel = top_k <= PARALLEL_HIST_MAX_TOP_K and max_chunk_rows <= 16 and k_blocks >= 8192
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

    can_fuse_q1 = q_chunk == 1 and max_chunk_rows <= 16
    per_row_cu_cap = min(64, max(1, eff_cus // max(1, max_chunk_rows)))

    if num_splits < 2:
        cand_cap = resolve_single_cta_cand_cap(
            max_chunk_rows, k_blocks, top_k, max_bytes=_CAND_WORKSPACE_MAX_BYTES
        )
        fused_bk = 64 if single_tile else 128
        fused_splits = (
            min(per_row_cu_cap, max(1, (k_blocks + fused_bk - 1) // fused_bk)) if can_fuse_q1 else 0
        )
        return SparseIndexerRadixSchedule(
            use_parallel_hist=False,
            num_splits=1,
            cand_cap=cand_cap,
            block_n=block_n,
            finalize_block_n=1024,
            finalize_reg_cap=2048,
            hist_warps=4,
            filter_warps=4,
            finalize_warps=8,
            single_cta_block_n=single_cta_bn,
            single_cta_reg_cap=2048,
            single_cta_warps=8,
            hist_bits=10,
            fused_score_hist_splits=fused_splits,
            fused_score_hist_max_h=16 if fused_splits > 0 else 0,
            fused_score_hist_block_k=fused_bk,
        )

    mem_cap = _CAND_WORKSPACE_MAX_BYTES // (8 * max(1, max_chunk_rows))
    desired_cap = max(16384, 8 * top_k)
    cand_cap = min(k_blocks, max(2 * top_k, min(desired_cap, mem_cap)))

    fused_splits = 0
    if can_fuse_q1:
        num_k_tiles = (k_blocks + 127) // 128
        # At <=128K (K<=32768), 32 splits avoids hist_buf atomic contention; >=256K uses all 64 CUs.
        long_cap = (
            min(32, per_row_cu_cap)
            if (max_chunk_rows == 1 and k_blocks <= 32768)
            else per_row_cu_cap
        )
        fused_splits = min(long_cap, max(1, num_k_tiles // 2))

    return SparseIndexerRadixSchedule(
        use_parallel_hist=True,
        num_splits=num_splits,
        cand_cap=cand_cap,
        block_n=block_n,
        finalize_block_n=1024,
        finalize_reg_cap=2048,
        hist_warps=4,
        filter_warps=4,
        finalize_warps=8,
        single_cta_block_n=single_cta_bn,
        single_cta_reg_cap=2048,
        single_cta_warps=8,
        hist_bits=10,
        fused_score_hist_splits=fused_splits,
        fused_score_hist_max_h=16 if fused_splits > 0 else 0,
        fused_score_hist_block_k=128,
    )


__all__ = [
    "select_radix_schedule",
    "select_score_schedule",
    "supports_target",
]

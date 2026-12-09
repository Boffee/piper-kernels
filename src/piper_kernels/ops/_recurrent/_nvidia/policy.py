"""NVIDIA SM80+ launch schedules for Gated DeltaNet Triton kernels.

Kept Triton-free so target scheduling can be inspected and tested without
importing Triton. Shared host orchestration and parameterized Triton kernel
loops live in ``triton_gdn.py``.
"""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from .._schedule import GdnChunkSchedule, GdnRecurrentSchedule, GdnRecurrentWorkload, next_pow2


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses the NVIDIA SM80+ GDN schedules."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def select_gdn_recurrent_schedule(
    target: AcceleratorTarget,
    workload: GdnRecurrentWorkload,
) -> GdnRecurrentSchedule:
    """Return zero-spill ``GdnRecurrentSchedule`` for ``gdn_recurrent_kernel`` on SM80+."""
    if workload.has_rms_norm and workload.block_k <= 64 and 0 < workload.d_v <= 64:
        # Hold full d_v <= 64 heads in-register (0 spills across SM80-SM121).
        full_v = max(16, next_pow2(workload.d_v))
        return GdnRecurrentSchedule(block_v=full_v, num_warps=8 if full_v > 32 else 2)
    if workload.block_k <= 64:
        return GdnRecurrentSchedule(block_v=32, num_warps=2)
    if workload.block_k <= 128:
        # On SM8x, 32-wide V tiles (2 warps) halve redundant Q/K/conv1d work while staying
        # 0-spill across SM80..SM89 for read-only verify (commit=False) and wider head counts
        # (batch * h_v >= 48 with 16-aligned contiguous state for vectorized stores).
        if (
            not target.is_sm12x
            and workload.d_v >= 64
            and (not workload.commit or (workload.total_heads >= 48 and workload.state_contiguous))
        ):
            return GdnRecurrentSchedule(block_v=32, num_warps=2)
        # 16-wide FP32 V tiles (64B coalesced) double CTA parallelism across 82-170 SMs.
        return GdnRecurrentSchedule(block_v=16, num_warps=2)
    return GdnRecurrentSchedule(block_v=16, num_warps=4)


def select_gdn_chunk_schedule(
    target: AcceleratorTarget,
    *,
    dtype: torch.dtype,
    block_k: int,
    d_v: int,
) -> GdnChunkSchedule:
    """Resolve zero-spill SM80+ chunked GDN prefill tiling, warps, and pipelining."""
    if dtype is torch.float32:
        return GdnChunkSchedule(prep_block_t=16, wy_warps=4, out_block_v=32)

    is_bf16 = dtype is torch.bfloat16
    # SM80 ptxas needs num_stages=2 to avoid register spills at block_k=128;
    # SM86/SM89/SM12x stay 0-spill and ~20% faster at num_stages=1 (higher occupancy).
    scan_stages = 2 if (block_k <= 64 or target.is_cuda_capability(8, 0)) else 1
    return GdnChunkSchedule(
        prep_block_t=16,
        scan_block_v=32 if block_k <= 64 else 16,
        scan_warps=4,
        scan_stages=scan_stages,
        out_pre_decay_q=is_bf16,
        out_block_k=32,
        out_block_v=128 if (is_bf16 and d_v > 64) else 64,
        out_stages=3 if is_bf16 else 2,
    )

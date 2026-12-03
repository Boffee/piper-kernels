"""NVIDIA SM80+ launch schedules for Gated DeltaNet Triton kernels.

Kept Triton-free so target scheduling can be inspected and tested without
importing Triton. Shared host orchestration and parameterized Triton kernel
loops live in ``triton_gdn.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget


@dataclass(frozen=True, slots=True)
class GdnChunkSchedule:
    """Target-aware launch schedule for chunked GDN prefill kernels."""

    prep_block_t: int
    prep_warps: int
    tril_warps: int
    wy_block_d: int
    wy_warps: int
    wy_stages: int
    scan_block_v: int
    scan_warps: int
    scan_stages: int
    out_pre_decay_q: bool
    out_block_k: int
    out_block_v: int
    out_warps: int
    out_stages: int


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses the NVIDIA SM80+ GDN schedules."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def select_gdn_recurrent_schedule(target: AcceleratorTarget, block_k: int) -> tuple[int, int]:
    """Return ``(block_v, num_warps)`` for ``gdn_recurrent_kernel`` on SM80+ ``target``."""
    del target
    if block_k <= 64:
        return 32, 2
    if block_k <= 128:
        # 16-wide FP32 V tiles (64B coalesced) double CTA parallelism across 82-170 SMs.
        return 16, 2
    return 16, 4


def select_gdn_chunk_schedule(
    target: AcceleratorTarget,
    *,
    dtype: torch.dtype,
    block_k: int,
    d_v: int,
) -> GdnChunkSchedule:
    """Resolve zero-spill SM80+ chunked GDN prefill tiling, warps, and pipelining."""
    is_fp32 = dtype is torch.float32
    is_bf16 = dtype is torch.bfloat16

    if is_fp32:
        return GdnChunkSchedule(
            prep_block_t=16,
            prep_warps=4,
            tril_warps=2,
            wy_block_d=64,
            wy_warps=4,
            wy_stages=1,
            scan_block_v=16,
            scan_warps=8,
            scan_stages=1,
            out_pre_decay_q=False,
            out_block_k=64,
            out_block_v=32,
            out_warps=8,
            out_stages=1,
        )

    if block_k <= 64:
        scan_block_v = 32
        scan_warps = 4
        scan_stages = 2
    else:
        scan_block_v = 16
        scan_warps = 4
        # SM80 ptxas needs num_stages=2 to avoid register spills at block_k=128;
        # SM86/SM89/SM12x stay 0-spill and ~20% faster at num_stages=1 (higher occupancy).
        scan_stages = 2 if target.is_cuda_capability(8, 0) else 1

    if is_bf16:
        out_pre_decay_q = True
        out_block_k = 32
        out_block_v = 128 if d_v > 64 else 64
        out_stages = 3
    else:
        out_pre_decay_q = False
        out_block_k = 32
        out_block_v = 64
        out_stages = 2

    return GdnChunkSchedule(
        prep_block_t=16,
        prep_warps=4,
        tril_warps=2,
        wy_block_d=64,
        wy_warps=8,
        wy_stages=1,
        scan_block_v=scan_block_v,
        scan_warps=scan_warps,
        scan_stages=scan_stages,
        out_pre_decay_q=out_pre_decay_q,
        out_block_k=out_block_k,
        out_block_v=out_block_v,
        out_warps=8,
        out_stages=out_stages,
    )

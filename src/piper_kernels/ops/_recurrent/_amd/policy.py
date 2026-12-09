"""AMD RDNA4 (gfx120x) launch schedules for Gated DeltaNet Triton kernels.

Kept Triton-free so target scheduling can be inspected and tested without
importing Triton. Shared host orchestration and parameterized Triton kernel
loops live in ``triton_gdn.py``.
"""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from .._schedule import GdnChunkSchedule, GdnRecurrentSchedule, GdnRecurrentWorkload, next_pow2


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses the AMD RDNA4 (gfx120x) GDN schedules."""
    return target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def select_gdn_recurrent_schedule(
    target: AcceleratorTarget,
    workload: GdnRecurrentWorkload,
) -> GdnRecurrentSchedule:
    """Return zero-spill RDNA4 launch parameters for ``gdn_recurrent_kernel``."""
    del target
    if workload.block_k <= 64:
        if workload.has_rms_norm and 0 < workload.d_v <= 128:
            full_v = max(16, next_pow2(workload.d_v))
            num_warps = 8 if full_v > 64 else (4 if full_v > 32 else 2)
            return GdnRecurrentSchedule(block_v=full_v, num_warps=num_warps, lds_only_fences=True)
        return GdnRecurrentSchedule(block_v=32, num_warps=2, lds_only_fences=True)
    if workload.block_k <= 128:
        # For M >= 4 speculative steps, 32-wide FP32 V tiles (128B RDNA4 cache lines, 4 warps)
        # cut barrier/tail-wave overhead enough to beat full-head RMSNorm fusion and 64-wide V.
        if workload.seq_len >= 4 and not (workload.has_rms_norm and 0 < workload.d_v <= 32):
            return GdnRecurrentSchedule(block_v=32, num_warps=4, lds_only_fences=True)
        if workload.has_rms_norm and 0 < workload.d_v <= 128:
            full_v = max(16, next_pow2(workload.d_v))
            return GdnRecurrentSchedule(
                block_v=full_v, num_warps=16 if full_v > 64 else 8, lds_only_fences=True
            )
        # 64-wide FP32 V tiles (256B coalesced) maximize GDDR6 streaming for short steps (M <= 3).
        return GdnRecurrentSchedule(block_v=64, num_warps=8, lds_only_fences=True)
    return GdnRecurrentSchedule(block_v=32, num_warps=8, lds_only_fences=True)


def select_gdn_chunk_schedule(
    target: AcceleratorTarget,
    *,
    dtype: torch.dtype,
    block_k: int,
    d_v: int,
) -> GdnChunkSchedule:
    """Resolve zero-spill RDNA4 chunked GDN prefill tiling, warps, and fences."""
    del target
    if dtype is torch.float32:
        return GdnChunkSchedule(
            wy_warps=4,
            out_block_k=32,
            out_block_v=64 if d_v > 32 else 32,
            lds_only_fences=True,
        )

    # Single-pass WY (block_d=128) and output (block_v=128, pre_decay_q=False) avoid
    # redundant Q/K/T reloads for both BF16 and FP16 while preserving exact FP32 decay
    # scaling. Larger state-scan V tiles (64 at D_k=128) cut redundant W/K reads 4x.
    wide_k = block_k > 64
    wide_v = d_v > 64
    return GdnChunkSchedule(
        wy_block_d=128 if max(block_k, d_v) > 64 else 64,
        scan_block_v=64 if wide_k else 16,
        scan_warps=8 if wide_k else 4,
        out_block_v=128 if wide_v else 64,
        out_warps=8 if wide_v else 4,
        lds_only_fences=True,
    )

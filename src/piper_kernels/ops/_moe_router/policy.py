"""Triton-free launch schedule policies for ``moe_router``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from piper_kernels._triton.targets import AcceleratorTarget


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _floor_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1) if n > 1 else 1


@dataclass(frozen=True, slots=True)
class MoERouterSplitKSchedule:
    """Resolved Stage-1 Split-K TC/WMMA or SIMT launch configuration."""

    mode: Literal["tc", "simt"]
    block_m: int
    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class MoERouterTopKSchedule:
    """Resolved register-resident Stage-2 scoring and ``tl.topk`` launch configuration."""

    block_e: int
    block_k: int
    block_s: int
    num_warps: int


def select_moe_router_splitk_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    rows: int,
    num_experts: int,
    hidden_size: int,
    use_tc: bool,
    is_fp32_weight: bool,
    num_shared_gates: int,
) -> MoERouterSplitKSchedule:
    """Select per-target Stage-1 Split-K TC/WMMA or SIMT schedule for decode / small-batch."""
    is_hip = target.is_amd_hip
    is_sm8x = target.is_nvidia_cuda and not target.is_sm12x
    eff_sms = num_sms if num_sms > 0 else (32 if is_hip else (170 if target.is_sm12x else 80))
    if use_tc:
        mode: Literal["tc", "simt"] = "tc"
        if is_hip:
            block_m = 32
            block_n = 32
            block_k = 64
            target_ctas = eff_sms * 8
            max_sk = (
                8
                if (rows > 32 or num_experts >= 512 or (num_experts >= 256 and hidden_size <= 2048))
                else 16
            )
        else:
            block_m = 16
            block_k = 64 if hidden_size < 512 else 128
            # Keep E=256, H<=2048 at 1 wave on SM12x (8*16=128 CTAs) while giving
            # wide-H (4096/7168) and smaller E (128/160) finer N parallelism.
            block_n = (
                32 if (num_experts >= 256 and (hidden_size <= 2048 or num_experts >= 512)) else 16
            )
            target_ctas = eff_sms * 2
            max_sk = 8 if rows > 32 else 16
        # Stage-1 TC is routed-only; shared-gate dot products fuse into Stage 2.
        num_n_tiles = (num_experts + block_n - 1) // block_n
    else:
        mode = "simt"
        block_m = 1 if rows == 1 else min(16, _next_pow2(rows))
        block_n = 1
        # Cap SM8x SIMT block_k=512 to block_m<=4; block_m=8 uses block_k=256 so [8, block_k]
        # FP32 staging + piggybacked ConvRot prep avoids register-driven occupancy drops.
        max_block_k = (
            (512 if is_fp32_weight else 1024)
            if rows == 1
            else (512 if (is_hip or (is_sm8x and block_m <= 4 and not is_fp32_weight)) else 256)
        )
        block_k = min(max_block_k, max(64, _next_pow2(hidden_size)))
        # Cap HIP CTAs <= cu_count * 4 so total waves stay below the 2048-wave cliff on gfx1201.
        target_ctas = eff_sms * (8 if is_hip else 6)
        num_n_tiles = num_experts + num_shared_gates
        max_sk = 8 if (hidden_size >= 4096 and rows <= 16) else (4 if rows <= 16 else 2)

    total_k_tiles = max(1, (hidden_size + block_k - 1) // block_k)
    num_m_tiles = (rows + block_m - 1) // block_m
    base_ctas = max(1, num_n_tiles * num_m_tiles)
    raw_sk = max(1, (target_ctas + base_ctas - 1) // base_ctas)
    split_k = _floor_pow2(min(max_sk, raw_sk, total_k_tiles))
    num_stages = 2 if (use_tc and not is_sm8x and total_k_tiles > split_k) else 1
    return MoERouterSplitKSchedule(
        mode=mode,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        split_k=split_k,
        num_warps=4,
        num_stages=num_stages,
    )


def select_moe_router_topk_schedule(
    num_experts: int,
    top_k: int,
    num_shared_experts: int,
) -> MoERouterTopKSchedule:
    """Select register-resident Stage-2 scoring and ``tl.topk`` block sizes."""
    block_e = max(16, _next_pow2(num_experts))
    # Minimum block_k/block_s=2 avoids size-1 arange/vector edge cases when k == 1.
    block_k = max(2, _next_pow2(top_k))
    block_s = max(2, _next_pow2(max(1, num_shared_experts)))
    num_warps = 8 if block_e >= 2048 else 4
    return MoERouterTopKSchedule(
        block_e=block_e,
        block_k=block_k,
        block_s=block_s,
        num_warps=num_warps,
    )


__all__ = [
    "MoERouterSplitKSchedule",
    "MoERouterTopKSchedule",
    "select_moe_router_splitk_schedule",
    "select_moe_router_topk_schedule",
]

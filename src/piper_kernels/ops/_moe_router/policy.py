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
class MoERouterM1Schedule:
    """Resolved single-kernel Split-K ``M=1`` MoE router launch configuration."""

    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int
    piggyback_single_sg: bool


@dataclass(frozen=True, slots=True)
class MoERouterSmallBatchSchedule:
    """Resolved 2-stage Split-K ``M >= 2`` MoE router Stage-1 launch configuration."""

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


def _select_hip_grid(
    *,
    num_sms: int,
    num_experts: int,
    hidden_size: int,
    block_k: int,
    block_e: int,
    max_k_splits: int,
    is_fp32_weight: bool,
    piggyback_single_sg: bool,
) -> tuple[int, int]:
    """Select ``(block_n, split_k)`` for AMD RDNA4 HIP."""
    # ROCm/RDNA4 reports WGPs (2 CUs per WGP). Cap CTAs <= cu_count * 4 so total
    # waves stay cleanly below the 2048-wave occupancy cliff on gfx1201.
    target_ctas = (num_sms if num_sms > 0 else 32) * 8
    if num_experts > target_ctas:
        block_n = _next_pow2((num_experts + target_ctas - 1) // target_ctas)
        if block_e >= 2048 and max_k_splits >= 2 and block_n * 2 <= 16:
            return block_n * 2, 2
        return block_n, 1
    split_k = _floor_pow2(min(8, max(1, target_ctas // max(1, num_experts)), max_k_splits))
    if (
        piggyback_single_sg
        and not is_fp32_weight
        and split_k == 1
        and num_experts >= target_ctas // 2
        and max_k_splits == 2
        and hidden_size == 2 * block_k
    ):
        return 2, 2
    return 1, split_k


def _select_cuda_grid(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    num_experts: int,
    block_e: int,
    max_k_splits: int,
    piggyback_single_sg: bool,
) -> tuple[int, int]:
    """Select ``(block_n, split_k)`` for NVIDIA SM12x and SM8x CUDA."""
    if target.is_sm12x:
        eff_sms = num_sms if num_sms > 0 else 170
        target_ctas = eff_sms * 3
        if num_experts > target_ctas * 2:
            return _next_pow2((num_experts + target_ctas - 1) // target_ctas), 1
        raw_sk = max(1, (target_ctas + num_experts - 1) // max(1, num_experts))
        split_k = _floor_pow2(min(8, raw_sk, max_k_splits))
        if piggyback_single_sg and split_k == 2 and num_experts >= eff_sms:
            # Pairing 2 experts/CTA avoids overflowing SM12x's 3-wave target on E=256+1sg
            # while halving finishing-counter atomic contention and input-vector reads.
            return 2, split_k
        return 1, split_k

    # SM8x: without shared-gate piggybacking, block_n=1 at block_k=1024/512 uses <=40
    # regs/thread (12 CTAs/SM), so keep block_n=1 up to 10 CTAs/SM instead of over-packing
    # into high-register block_n=4/8 tiles; only split K below 2 CTAs/SM.
    eff_sms = num_sms if num_sms > 0 else 80
    max_bn1_ctas = eff_sms * 10
    if num_experts > max_bn1_ctas:
        max_bn = 8 if block_e >= 2048 else 4
        block_n = min(max_bn, _next_pow2((num_experts + max_bn1_ctas - 1) // max_bn1_ctas))
        return block_n, 1
    target_ctas = eff_sms * 2
    raw_sk = max(1, (target_ctas + num_experts - 1) // max(1, num_experts))
    return 1, _floor_pow2(min(8, raw_sk, max_k_splits))


def select_moe_router_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    num_experts: int,
    hidden_size: int,
    is_fp32_weight: bool,
    num_shared_gates: int,
) -> MoERouterM1Schedule:
    """Select per-target single-kernel Split-K ``M=1`` ``moe_router`` schedule."""
    is_hip = target.is_amd_hip
    max_block_k = 512 if is_fp32_weight else 1024
    block_k = min(max_block_k, max(64, _next_pow2(hidden_size)))
    block_e = max(16, _next_pow2(num_experts))
    num_warps = 8 if block_e >= 2048 else 4
    # On SM8x, piggybacking a single shared gate into CTA 0 adds a runtime branch inside the
    # K-loop, inflates registers across all CTAs, and creates a straggler CTA; launching a
    # dedicated shared-gate CTA is faster (+11-18% on +1sg workloads).
    piggyback_single_sg = num_shared_gates == 1 and (is_hip or target.is_sm12x)
    max_k_splits = max(1, hidden_size // block_k)

    if is_hip:
        block_n, split_k = _select_hip_grid(
            num_sms=num_sms,
            num_experts=num_experts,
            hidden_size=hidden_size,
            block_k=block_k,
            block_e=block_e,
            max_k_splits=max_k_splits,
            is_fp32_weight=is_fp32_weight,
            piggyback_single_sg=piggyback_single_sg,
        )
    else:
        block_n, split_k = _select_cuda_grid(
            target,
            num_sms=num_sms,
            num_experts=num_experts,
            block_e=block_e,
            max_k_splits=max_k_splits,
            piggyback_single_sg=piggyback_single_sg,
        )

    return MoERouterM1Schedule(
        block_n=block_n,
        block_k=block_k,
        split_k=split_k,
        num_warps=num_warps,
        num_stages=1 if is_hip else 2,
        piggyback_single_sg=piggyback_single_sg,
    )


def select_moe_router_small_batch_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    rows: int,
    num_experts: int,
    hidden_size: int,
    use_tc: bool,
    num_shared_gates: int,
) -> MoERouterSmallBatchSchedule:
    """Select per-target Stage-1 Split-K TC/WMMA or SIMT schedule for ``M >= 2``."""
    is_hip = target.is_amd_hip
    if use_tc:
        block_m = 16
        block_k = 64 if (is_hip or hidden_size < 512) else 128
        if is_hip:
            block_n = 32 if num_experts >= 512 else 16
            target_ctas = (num_sms if num_sms > 0 else 32) * 4
        else:
            # Keep E=256, H<=2048 at 1 wave on SM12x (9*16=144 CTAs) while giving
            # wide-H (4096/7168) and smaller E (128/160) finer N parallelism.
            block_n = (
                32 if (num_experts >= 256 and (hidden_size <= 2048 or num_experts >= 512)) else 16
            )
            eff_sms = num_sms if num_sms > 0 else (170 if target.is_sm12x else 80)
            target_ctas = eff_sms * 2
        total_k_tiles = max(1, (hidden_size + block_k - 1) // block_k)
        num_n_tiles = (num_experts + block_n - 1) // block_n + (
            (num_shared_gates + block_n - 1) // block_n if num_shared_gates > 0 else 0
        )
        num_m_tiles = (rows + block_m - 1) // block_m
        base_ctas = max(1, num_n_tiles * num_m_tiles)
        max_sk = 8 if (is_hip or rows > 32) else 16
        raw_sk = max(1, (target_ctas + base_ctas - 1) // base_ctas)
        split_k = _floor_pow2(min(max_sk, raw_sk, total_k_tiles))
        num_stages = 1 if (is_hip or total_k_tiles <= split_k) else 2
        return MoERouterSmallBatchSchedule(
            mode="tc",
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            split_k=split_k,
            num_warps=4,
            num_stages=num_stages,
        )

    block_m = min(16, max(2, _next_pow2(rows)))
    max_block_k = 512 if is_hip else 256
    block_k = min(max_block_k, max(64, _next_pow2(hidden_size)))
    total_k_tiles = max(1, (hidden_size + block_k - 1) // block_k)
    total_cols = num_experts + num_shared_gates
    num_m_tiles = (rows + block_m - 1) // block_m
    base_ctas = max(1, total_cols * num_m_tiles)
    if is_hip:
        target_ctas = (num_sms if num_sms > 0 else 32) * 8
    elif target.is_sm12x:
        target_ctas = (num_sms if num_sms > 0 else 170) * 6
    else:
        target_ctas = (num_sms if num_sms > 0 else 80) * 4
    max_sk = 8 if (hidden_size >= 4096 and rows <= 16) else (4 if rows <= 16 else 2)
    raw_sk = max(1, (target_ctas + base_ctas - 1) // base_ctas)
    split_k = _floor_pow2(min(max_sk, raw_sk, total_k_tiles))
    num_stages = 1 if (is_hip or total_k_tiles <= split_k) else 2
    return MoERouterSmallBatchSchedule(
        mode="simt",
        block_m=block_m,
        block_n=1,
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
    "MoERouterM1Schedule",
    "MoERouterSmallBatchSchedule",
    "MoERouterTopKSchedule",
    "select_moe_router_m1_schedule",
    "select_moe_router_small_batch_schedule",
    "select_moe_router_topk_schedule",
]

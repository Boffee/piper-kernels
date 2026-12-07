"""Triton-free launch schedule policies for ``moe_router``."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget

_HIGH_SM_COUNT = 100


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
    max_block_k = (
        (512 if is_fp32_weight else 1024)
        if (is_hip or target.is_sm12x)
        else (256 if is_fp32_weight else 512)
    )
    block_k = min(max_block_k, max(64, _next_pow2(hidden_size)))
    block_e = max(16, _next_pow2(num_experts))
    num_warps = 8 if block_e >= 2048 else 4
    piggyback_single_sg = num_shared_gates == 1
    max_k_splits = max(1, hidden_size // block_k)

    if is_hip:
        # ROCm/RDNA4 reports WGPs (2 CUs per WGP). Cap CTAs <= cu_count * 4 so total
        # waves stay cleanly below the 2048-wave occupancy cliff on gfx1201.
        target_ctas = (num_sms if num_sms > 0 else 32) * 8
        if num_experts > target_ctas:
            block_n = _next_pow2((num_experts + target_ctas - 1) // target_ctas)
            if block_e >= 2048 and max_k_splits >= 2 and block_n * 2 <= 16:
                block_n, split_k = block_n * 2, 2
            else:
                split_k = 1
        else:
            block_n = 1
            split_k = _floor_pow2(min(8, max(1, target_ctas // max(1, num_experts)), max_k_splits))
            if (
                piggyback_single_sg
                and not is_fp32_weight
                and split_k == 1
                and num_experts >= target_ctas // 2
                and max_k_splits == 2
                and hidden_size == 2 * block_k
            ):
                block_n, split_k = 2, 2
    else:
        eff_sms = num_sms if num_sms > 0 else (170 if target.is_sm12x else 80)
        target_ctas = eff_sms * (3 if (target.is_sm12x or eff_sms >= _HIGH_SM_COUNT) else 2)
        if num_experts > target_ctas * 2:
            block_n = _next_pow2((num_experts + target_ctas - 1) // target_ctas)
            split_k = 1
        else:
            block_n = 1
            raw_sk = max(1, (target_ctas + num_experts - 1) // max(1, num_experts))
            split_k = _floor_pow2(min(8, raw_sk, max_k_splits))
            if target.is_sm12x and piggyback_single_sg and split_k == 2 and num_experts >= eff_sms:
                # Pairing 2 experts/CTA avoids overflowing SM12x's 3-wave target on E=256+1sg
                # while halving finishing-counter atomic contention and input-vector reads.
                block_n = 2

    return MoERouterM1Schedule(
        block_n=block_n,
        block_k=block_k,
        split_k=split_k,
        num_warps=num_warps,
        num_stages=1 if is_hip else 2,
        piggyback_single_sg=piggyback_single_sg,
    )


__all__ = [
    "MoERouterM1Schedule",
    "select_moe_router_m1_schedule",
]

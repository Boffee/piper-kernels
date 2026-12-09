"""NVIDIA SM8x/SM12x Triton-free schedule policies for ``hc_prepare``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    HcPrepareInt8M1Schedule,
    HcPrepareM1Schedule,
    HcPrepareTcSchedule,
    snap_stream_aligned_split_k,
)

_HIGH_SM_COUNT = 100


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _select_tc_split_k(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    total_rows: int | None,
    flat_dim: int,
    n_down: int,
    block_m: int,
    block_n: int,
    block_k: int,
    round_up: bool,
) -> int:
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    mn_tiles = m_tiles * n_tiles
    target_ctas = max(1, num_sms * 3) if num_sms > 0 else (512 if target.is_sm12x else 256)
    max_sk = 32 if (target.is_sm12x or num_sms >= _HIGH_SM_COUNT) else 16
    raw_sk = max(
        1, (target_ctas + mn_tiles - 1) // mn_tiles if round_up else target_ctas // mn_tiles
    )
    split_k = min(max_sk, raw_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    return 1 << (split_k.bit_length() - 1)


def select_hc_prepare_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareM1Schedule:
    """Select NVIDIA SM8x/SM12x 2-kernel dense ``M=1`` ``hc_prepare`` launch schedule."""
    flat_dim = num_streams * hidden_dim
    block_k = 256
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    if target.is_sm12x or num_sms >= _HIGH_SM_COUNT:
        desired_sk = 8 if n_down <= 512 else 4
    else:
        desired_sk = 4 if n_down <= 512 else 2
    split_k = min(desired_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    split_k = 1 << (split_k.bit_length() - 1)

    block_r = min(256, max(16, _next_pow2(rank)))
    block_h = 4 if hidden_dim >= 512 else 2
    return HcPrepareM1Schedule(
        split_k=split_k,
        down_block_n=1,
        down_block_k=block_k,
        down_num_warps=1,
        down_num_stages=2,
        up_block_h=block_h,
        up_block_r=block_r,
        up_num_warps=4,
        up_num_stages=2,
    )


def select_hc_prepare_tc_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    total_rows: int | None,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareTcSchedule:
    """Select NVIDIA SM8x/SM12x 3-kernel dense Tensor-Core ``hc_prepare`` schedule."""
    flat_dim = num_streams * hidden_dim
    block_m = 32 if (total_rows is not None and total_rows > 16) else 16
    block_n = 16
    block_k = 128 if flat_dim >= 512 else 64
    split_k = _select_tc_split_k(
        target,
        num_sms=num_sms,
        total_rows=total_rows,
        flat_dim=flat_dim,
        n_down=n_down,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        round_up=False,
    )
    down_num_warps = 2 if (target.is_sm12x and block_m == 16 and split_k >= 16) else 4

    block_g = _next_pow2(num_streams)
    up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    up_block_r = min(256, max(16, _next_pow2(rank)))
    up_num_warps = 4 if (up_block_r >= 256 or block_m > 16 or up_block_h * block_g > 16) else 2
    return HcPrepareTcSchedule(
        max_fused_rows=32,
        split_k=split_k,
        block_m=block_m,
        down_block_n=block_n,
        down_block_k=block_k,
        down_num_warps=down_num_warps,
        down_num_stages=2,
        reduce_block_n=256,
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up_num_warps,
        up_num_stages=2,
    )


def select_hc_prepare_int8_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_streams: int,
    hidden_dim: int,
    rank: int,
) -> HcPrepareInt8M1Schedule:
    """Select NVIDIA SM80+ 3-kernel ``M=1`` ConvRot INT8 ``hc_prepare`` launch schedule."""
    flat_dim = num_streams * hidden_dim
    if flat_dim <= 8192:
        down_block_k, down_block_n = 256, 4
    elif flat_dim <= 16384:
        down_block_k, down_block_n = 512, 4
    else:
        down_block_k, down_block_n = 1024, 2

    k_chunks = max(1, (flat_dim + down_block_k - 1) // down_block_k)
    active_split_k = min(32, k_chunks)
    reduce_split_k = _next_pow2(active_split_k)
    # Keep packed gh = block_g * up_block_h <= 16 for 0B spills across SM80..SM121.
    up_block_h = 2 if num_streams > 4 else (4 if hidden_dim >= 512 else 2)
    return HcPrepareInt8M1Schedule(
        active_split_k=active_split_k,
        reduce_split_k=reduce_split_k,
        down_block_n=down_block_n,
        down_block_k=down_block_k,
        down_num_warps=down_block_k // 256,
        down_one_shot=active_split_k == k_chunks,
        reduce_block_r=min(1024, max(256, _next_pow2(rank))),
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r_u32=min(64, max(4, _next_pow2(max(4, rank // 4)))),
        up_num_warps=4,
        use_pdl=target.supports_pdl,
    )


def select_hc_prepare_int8_tc_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    total_rows: int | None,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareTcSchedule:
    """Select NVIDIA SM8x/SM12x small-batch ConvRot INT8 Tensor-Core ``hc_prepare`` schedule."""
    flat_dim = num_streams * hidden_dim
    is_sm8x = not target.is_sm12x
    block_m = 32 if (total_rows is not None and total_rows > 16) else 16
    can_one_shot_k256 = flat_dim >= 4096 and hidden_dim % 256 == 0 and flat_dim // 256 <= 40
    # Single-tile M=17..32 on SM8x can use one-shot K=256 (0B spills across SM80..SM89);
    # multi-step block_m=32, block_k=256 spills on SM80 so gate strictly on one-shot bounds.
    sm8x_m32_one_shot = (
        is_sm8x and total_rows is not None and 16 < total_rows <= 32 and can_one_shot_k256
    )
    if (block_m == 16 and flat_dim >= 1024) or sm8x_m32_one_shot:
        block_k = 256
    elif flat_dim >= 512:
        block_k = 128
    else:
        block_k = 64
    while block_k > 64 and hidden_dim % block_k != 0:
        block_k //= 2
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    if (block_m == 16 or sm8x_m32_one_shot) and can_one_shot_k256:
        split_k = max_k_splits
    else:
        split_k = _select_tc_split_k(
            target,
            num_sms=num_sms,
            total_rows=total_rows,
            flat_dim=flat_dim,
            n_down=n_down,
            block_m=block_m,
            block_n=16,
            block_k=block_k,
            round_up=True,
        )
    split_k = snap_stream_aligned_split_k(
        split_k, num_streams=num_streams, hidden_dim=hidden_dim, block_k=block_k
    )
    # One-shot K=256 tiles keep register pressure low enough for block_n=32 with 0B spills
    # across SM80..SM89, halving Stage-2 CTA count for M<=16 without altering SM12x.
    # Gate on rank % 32 == 0 so dense-inject tiles in hc_down_int8_tc_kernel never straddle rank.
    is_one_shot = flat_dim % block_k == 0 and split_k == max_k_splits
    block_n = (
        32
        if (
            is_sm8x
            and block_m == 16
            and block_k == 256
            and is_one_shot
            and rank >= 128
            and rank % 32 == 0
        )
        else 16
    )
    down_num_warps = 2 if (target.is_sm12x and block_m == 16 and split_k >= 16) else 4

    block_g = _next_pow2(num_streams)
    if block_m > 16 and hidden_dim >= 512 and block_g <= 4:
        up_block_h = 32 // block_g
    else:
        up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    up_block_r = min(256, max(32, _next_pow2(rank)))
    # 32x16x256 one-shot tiles spill at 4 warps on SM80/SM12x; gh=32 or 8 warps is 0B.
    up_num_warps = 8 if (block_m > 16 and up_block_h * block_g <= 16 and up_block_r >= 256) else 4
    return HcPrepareTcSchedule(
        max_fused_rows=128,
        split_k=split_k,
        block_m=block_m,
        down_block_n=block_n,
        down_block_k=block_k,
        down_num_warps=down_num_warps,
        down_num_stages=2,
        reduce_block_n=min(1024, max(16, _next_pow2(rank))),
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up_num_warps,
        up_num_stages=2,
        use_pdl=target.supports_pdl,
    )


__all__ = [
    "select_hc_prepare_int8_m1_schedule",
    "select_hc_prepare_int8_tc_schedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]

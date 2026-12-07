"""NVIDIA SM8x/SM12x Triton-free schedule policies for ``hc_prepare``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..policy import (
    HcPrepareInt8M1Schedule,
    HcPrepareInt8TcSchedule,
    HcPrepareM1Schedule,
    HcPrepareTcSchedule,
)

_HIGH_SM_COUNT = 100


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def select_hc_prepare_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareM1Schedule:
    """Select NVIDIA SM8x/SM12x 2-kernel ``M=1`` ``hc_prepare`` launch schedule."""
    flat_dim = num_streams * hidden_dim
    block_k = 256
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    # 1-warp zero-SMEM down GEMV saturates high-SM GPUs (e.g. 170-SM SM120) at sk=8
    # (1,169 GB/s on Qwen4 260x8192) and mid-SM GPUs (SM8x) at sk=4.
    if target.is_sm12x or num_sms >= _HIGH_SM_COUNT:
        desired_sk = 8 if n_down <= 512 else 4
    else:
        desired_sk = 4 if n_down <= 512 else 2
    # Keep at least 2 K-blocks per split so K-loop amortization beats partial-reduction work.
    split_k = min(desired_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    # Snap split_k to power of 2 for clean register unrolling in up_mix.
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
    """Select NVIDIA SM8x/SM12x 3-kernel Tensor-Core ``hc_prepare`` schedule."""
    flat_dim = num_streams * hidden_dim
    block_m = 32 if (total_rows is not None and total_rows > 16) else 16
    block_n = 16
    block_k = 128 if flat_dim >= 512 else 64
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

    # For small batch (M<=32), down_proj has few M*N tiles (e.g. 17 tiles for N=260, bn=16).
    # Splitting K up to 32 on high-SM GPUs launches ~544 CTAs and hits ~4.1 us cold DRAM.
    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    mn_tiles = m_tiles * n_tiles
    target_ctas = max(1, num_sms * 3) if num_sms > 0 else (512 if target.is_sm12x else 256)
    max_sk = 32 if (target.is_sm12x or num_sms >= _HIGH_SM_COUNT) else 16
    raw_sk = max(1, target_ctas // mn_tiles)
    split_k = min(max_sk, raw_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    split_k = 1 << (split_k.bit_length() - 1)

    # SM12x compiles zero-spill at 2 warps (bk=128) for peak M<=16 down_proj bandwidth;
    # SM86/SM89 stay zero-spill at 4 warps.
    down_num_warps = 2 if (target.is_sm12x and block_m == 16 and split_k >= 16) else 4

    block_g = _next_pow2(num_streams)
    # Pack G streams * BLOCK_H channels into >=16 rows for one-shot tl.dot (512 CTAs at H=2048).
    up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    up_block_r = min(256, max(16, _next_pow2(rank)))
    # 4 warps keeps R=256 one-shot tiles strictly zero-spill across SM80-SM121.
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
    """Select NVIDIA SM80+ 3-kernel ``M=1`` ConvRot INT8 ``hc_prepare`` launch schedule.

    Sizes ``down_block_k`` as a multiple of 256 so each 1-to-4-warp CTA overlaps cold
    weight streaming with in-register ``rotate_hadamard_warp32`` + ``dp4a.s32.s32``,
    and enables SM100+/SM12x PDL across ``down -> reduce_rot_quant -> up_mix``.
    """
    flat_dim = num_streams * hidden_dim
    if flat_dim <= 8192:
        down_block_k = 256
        down_block_n = 4
    elif flat_dim <= 16384:
        down_block_k = 512
        down_block_n = 4
    else:
        down_block_k = 1024
        down_block_n = 2

    k_chunks = max(1, (flat_dim + down_block_k - 1) // down_block_k)
    active_split_k = min(32, k_chunks)
    reduce_split_k = _next_pow2(active_split_k)
    down_one_shot = active_split_k == k_chunks
    down_num_warps = down_block_k // 256

    reduce_block_r = min(1024, max(256, _next_pow2(rank)))
    up_block_h = 4 if hidden_dim >= 512 else 2
    rank_u32 = max(4, rank // 4)
    up_block_r_u32 = min(64, max(4, _next_pow2(rank_u32)))
    return HcPrepareInt8M1Schedule(
        active_split_k=active_split_k,
        reduce_split_k=reduce_split_k,
        down_block_n=down_block_n,
        down_block_k=down_block_k,
        down_num_warps=down_num_warps,
        down_one_shot=down_one_shot,
        reduce_block_r=reduce_block_r,
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r_u32=up_block_r_u32,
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
) -> HcPrepareInt8TcSchedule:
    """Select NVIDIA SM8x/SM12x small-batch ConvRot INT8 Tensor-Core ``hc_prepare`` schedule."""
    flat_dim = num_streams * hidden_dim
    block_m = 32 if (total_rows is not None and total_rows > 16) else 16
    block_n = 16
    block_k = 128 if flat_dim >= 512 else 64
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    mn_tiles = m_tiles * n_tiles
    target_ctas = max(1, num_sms * 3) if num_sms > 0 else (512 if target.is_sm12x else 256)
    max_sk = 32 if (target.is_sm12x or num_sms >= _HIGH_SM_COUNT) else 16
    raw_sk = max(1, (target_ctas + mn_tiles - 1) // mn_tiles)
    split_k = min(max_sk, raw_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    split_k = 1 << (split_k.bit_length() - 1)

    # SM12x compiles zero-spill at 2 warps (bk=128) for peak M<=16 down_proj bandwidth;
    # SM8x and larger M tiles stay zero-spill at 4 warps.
    down_num_warps = 2 if (target.is_sm12x and block_m == 16 and split_k >= 16) else 4

    block_g = _next_pow2(num_streams)
    if block_m > 16 and hidden_dim >= 512 and block_g <= 4:
        up_block_h = 32 // block_g
    else:
        up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    up_block_r = min(256, max(32, _next_pow2(rank)))
    # 32x16x256 one-shot tiles spill at 4 warps on SM80/SM12x; 32x32x256 (gh=32) or 8 warps is 0B.
    up_num_warps = 8 if (block_m > 16 and up_block_h * block_g <= 16 and up_block_r >= 256) else 4
    reduce_block_r = min(1024, max(16, _next_pow2(rank)))
    return HcPrepareInt8TcSchedule(
        max_fused_rows=128,
        split_k=split_k,
        block_m=block_m,
        down_block_n=block_n,
        down_block_k=block_k,
        down_num_warps=down_num_warps,
        down_num_stages=2,
        reduce_block_r=reduce_block_r,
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

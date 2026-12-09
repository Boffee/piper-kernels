"""AMD RDNA4 (``gfx1200``/``gfx1201``) Triton-free schedule policies for ``hc_prepare``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    HcPrepareInt8M1Schedule,
    HcPrepareM1Schedule,
    HcPrepareTcSchedule,
    snap_stream_aligned_split_k,
)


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
    """Select AMD RDNA4 2-kernel ``M=1`` ``hc_prepare`` launch schedule.

    Uses ``num_stages=1`` to avoid VGPR software-pipelining pressure on RDNA4 wave32.
    On ROCm/RDNA4, ``num_sms`` reports WGPs (2 CUs per WGP).
    """
    del target
    flat_dim = num_streams * hidden_dim
    large_k = flat_dim >= 4096
    block_k = 1024 if large_k else 256
    down_num_warps = 4 if large_k else 1
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    cu_count = (num_sms if num_sms > 0 else 32) * 2
    desired_sk = 4 if n_down <= cu_count * 8 else 2
    split_k = min(desired_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    split_k = 1 << (split_k.bit_length() - 1)

    block_r = min(256, max(16, _next_pow2(rank)))
    block_h = 8 if hidden_dim >= 1024 else (4 if hidden_dim >= 512 else 2)
    return HcPrepareM1Schedule(
        split_k=split_k,
        down_block_n=1,
        down_block_k=block_k,
        down_num_warps=down_num_warps,
        down_num_stages=1,
        up_block_h=block_h,
        up_block_r=block_r,
        up_num_warps=4,
        up_num_stages=1,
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
    """Select AMD RDNA4 3-kernel WMMA ``hc_prepare`` schedule."""
    del target
    flat_dim = num_streams * hidden_dim
    block_m = 32 if (total_rows is not None and total_rows > 16) else 16
    block_n = 16
    block_k = 128 if flat_dim >= 512 else 64
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

    # PyTorch reports WGPs on RDNA4 (2 CUs per WGP: 32 WGPs = 64 CUs on gfx1201,
    # 16 WGPs = 32 CUs on gfx1200). Round up CTAs/tile so small +inject row counts
    # (e.g. n_down=260 -> 17 tiles) do not fall off a power-of-2 Split-K cliff.
    cu_count = (num_sms if num_sms > 0 else 32) * 2
    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    mn_tiles = m_tiles * n_tiles
    target_ctas = max(1, cu_count * 4)
    raw_sk = max(1, (target_ctas + mn_tiles - 1) // mn_tiles)
    split_k = min(8, raw_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    split_k = 1 << (split_k.bit_length() - 1)

    block_g = _next_pow2(num_streams)
    if hidden_dim >= 512:
        up_block_h = min(16, max(64 // block_g, 2))
    else:
        up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    # Capping up_block_r at 64 keeps RDNA4 VGPRs/LDS low so packed gh=64 compiles zero-spill.
    up_block_r = min(64, max(16, _next_pow2(rank)))
    up_num_warps = 4 if (up_block_r >= 64 or block_m > 16 or up_block_h * block_g > 16) else 2
    return HcPrepareTcSchedule(
        max_fused_rows=32,
        split_k=split_k,
        block_m=block_m,
        down_block_n=block_n,
        down_block_k=block_k,
        down_num_warps=4 if (block_k >= 128 or block_m > 16) else 2,
        down_num_stages=1,
        reduce_block_n=256,
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up_num_warps,
        up_num_stages=1,
    )


def select_hc_prepare_int8_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_streams: int,
    hidden_dim: int,
    rank: int,
) -> HcPrepareInt8M1Schedule:
    """Select AMD RDNA4 2-kernel zero-LDS ``M=1`` ConvRot INT8 ``hc_prepare`` schedule."""
    del target
    flat_dim = num_streams * hidden_dim
    down_block_k = (
        2048
        if flat_dim >= 4096
        else (1024 if flat_dim >= 1024 else (512 if flat_dim >= 512 else 256))
    )
    down_block_n = (
        4
        if (rank >= 256 and flat_dim >= 4096)
        else (2 if (rank >= 128 and flat_dim >= 1024) else 1)
    )
    up_block_r = min(1024, max(256, _next_pow2(rank)))
    block_g = _next_pow2(num_streams)
    target_gh = 32 if (up_block_r == 256 and hidden_dim >= 512) else 16
    up_block_h = max(1, min(16, target_gh // block_g))

    return HcPrepareInt8M1Schedule(
        down_block_n=down_block_n,
        down_block_k=down_block_k,
        down_num_warps=down_block_k // 256,
        up_block_h=up_block_h,
        up_block_r_u32=up_block_r // 4,
        up_num_warps=up_block_r // 256,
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
    """Select AMD RDNA4 small-batch ConvRot INT8 WMMA ``hc_prepare`` schedule."""
    del target
    flat_dim = num_streams * hidden_dim
    block_m = 32 if (total_rows is not None and total_rows > 16) else 16
    # hc_down_int8_tc_kernel handles dense inject only for whole tiles starting at >= rank.
    if block_m == 16 and rank % 64 == 0:
        block_n = 64
    elif rank >= 64 and rank % 32 == 0:
        block_n = 32
    else:
        block_n = 16
    # Keep 16x64 WMMA tiles at block_k <= 128 so dense-inject (16-bit) tiles stay 0-spill on RDNA4.
    block_k = 128 if block_n == 64 else (256 if flat_dim >= 512 else 64)
    while block_k > 64 and hidden_dim % block_k != 0:
        block_k //= 2
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

    cu_count = (num_sms if num_sms > 0 else 32) * 2
    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    # Cap split_k <= 32 so next_pow2(split_k) * block_r stays in hc_reduce's single-load path.
    max_sk = 32 if block_m == 16 else 16
    desired_sk = min(max_sk, max(1, (cu_count * 4) // (m_tiles * n_tiles)), max_k_splits)
    split_k = snap_stream_aligned_split_k(
        desired_sk, num_streams=num_streams, hidden_dim=hidden_dim, block_k=block_k
    )

    block_g = _next_pow2(num_streams)
    if hidden_dim >= 512:
        up_block_h = min(16, max(64 // block_g, 2))
    else:
        up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    up_block_r = (
        min(256, max(32, _next_pow2(rank)))
        if (block_m == 16 and block_g <= 4)
        else min(128, max(32, _next_pow2(rank)))
    )
    return HcPrepareTcSchedule(
        max_fused_rows=128,
        split_k=split_k,
        block_m=block_m,
        down_block_n=block_n,
        down_block_k=block_k,
        down_num_warps=4,
        down_num_stages=1,
        reduce_block_n=min(1024, max(16, _next_pow2(rank))),
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=4,
        up_num_stages=1,
        use_pdl=False,
    )


__all__ = [
    "select_hc_prepare_int8_m1_schedule",
    "select_hc_prepare_int8_tc_schedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]

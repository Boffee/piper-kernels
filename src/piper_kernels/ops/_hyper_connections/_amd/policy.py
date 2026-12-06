"""AMD RDNA4 (``gfx1200``/``gfx1201``) Triton-free schedule policies for ``hc_prepare``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..policy import HcPrepareM1Schedule, HcPrepareTcSchedule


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

    Uses ``num_stages=1`` to avoid VGPR software-pipelining pressure on RDNA4 wave32
    and modest Split-K sized for 32-CU devices.
    """
    del target
    flat_dim = num_streams * hidden_dim
    block_k = 256
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    cu_count = num_sms if num_sms > 0 else 32
    desired_sk = 4 if n_down < cu_count * 4 else 2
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
    block_k = 64
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

    cu_count = num_sms if num_sms > 0 else 32
    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    mn_tiles = m_tiles * n_tiles
    target_ctas = max(1, cu_count * 4)
    raw_sk = max(1, target_ctas // mn_tiles)
    split_k = min(8, raw_sk, max(1, max_k_splits // 2))
    if flat_dim < 2 * block_k:
        split_k = 1
    split_k = 1 << (split_k.bit_length() - 1)

    block_g = _next_pow2(num_streams)
    up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
    # R=256 one-shot compiles zero-spill at 4 warps on RDNA4 wave32 (num_stages=1).
    up_block_r = min(256, max(16, _next_pow2(rank)))
    up_num_warps = 4 if (up_block_r >= 256 or block_m > 16 or up_block_h * block_g > 16) else 2
    return HcPrepareTcSchedule(
        max_fused_rows=32,
        split_k=split_k,
        block_m=block_m,
        down_block_n=block_n,
        down_block_k=block_k,
        down_num_warps=2 if block_m == 16 else 4,
        down_num_stages=1,
        reduce_block_n=256,
        reduce_num_warps=4,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up_num_warps,
        up_num_stages=1,
    )


__all__ = [
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]

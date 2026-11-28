"""NVIDIA SM12x Trellis A16 GEMV launch schedules."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import select_split_k

from .._policy import (
    TRELLIS_A16_MAX_BLOCK_M,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    TrellisLinearSchedule,
    select_default_schedule,
    trellis_block_m,
)

_SM120_SPLITK_MIN_WEIGHT_BYTES = 4 * 1024 * 1024
_SM120_SPLITK_MAX = 16
_SM120_FP32_WORKSPACE_BYTES = 64 * 1024 * 1024


def select_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    """Resolve the NVIDIA Trellis A16 GEMV schedule for ``target`` and workload dimensions."""
    if not target.is_sm12x:
        return select_default_schedule(
            num_sms, rows, out_features, blocks_per_row, weight_bytes, use_dp4a=True
        )
    block_m = trellis_block_m(rows)
    if rows > TRELLIS_A16_MAX_BLOCK_M:
        return TrellisLinearSchedule(
            block_m=block_m,
            num_warps=2,
            split_k=1,
            unroll_k=1,
            use_dp4a=True,
        )
    max_split_k = min(
        _SM120_SPLITK_MAX,
        max(1, _SM120_FP32_WORKSPACE_BYTES // max(1, rows * out_features * 4)),
    )
    output_tiles = out_features * ((rows + block_m - 1) // block_m)
    min_weight_bytes = (
        TRELLIS_SPLITK_MIN_WEIGHT_BYTES
        if output_tiles <= num_sms
        else _SM120_SPLITK_MIN_WEIGHT_BYTES
    )
    split_k = (
        select_split_k(
            num_sms,
            output_tiles=output_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=weight_bytes,
            min_weight_bytes=min_weight_bytes,
            max_split_k=max_split_k,
            cta_multiplier=100,
            min_k_tiles=8,
            min_tiles_per_split=8,
            round_up=False,
        )
        if max_split_k > 1
        else 1
    )
    return TrellisLinearSchedule(
        block_m=block_m,
        num_warps=1,
        split_k=split_k,
        unroll_k=2 if block_m <= 2 else 1,
        use_dp4a=True,
    )


__all__ = ["select_schedule"]

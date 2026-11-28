"""Triton-free launch schedules and W8A8 scratch budgets for ConvRot Trellis linear."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.linear._splitk import select_split_k

TRELLIS_A16_MAX_BLOCK_M = 8
TRELLIS_DEFAULT_GEMV_MAX_ROWS = 4
TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES = 64 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_MIN_ROWS = 1024
TRELLIS_SPLITK_MIN_WEIGHT_BYTES = 2 * 1024 * 1024
_TRELLIS_SPLITK_MAX = 8

_SM120_SPLITK_MIN_WEIGHT_BYTES = 4 * 1024 * 1024
_SM120_SPLITK_MAX = 16
_SM120_FP32_WORKSPACE_BYTES = 64 * 1024 * 1024

_RDNA4_GEMV_MAX_ROWS = 8
_RDNA4_LARGE_SCRATCH_MIN_ROWS = 256
_RDNA4_LARGE_SCRATCH_MIN_IN_FEATURES = 8192


@dataclass(frozen=True, slots=True)
class TrellisLinearSchedule:
    """Resolved ConvRot Trellis A16 GEMV execution schedule for one target and workload."""

    block_m: int
    num_warps: int
    split_k: int
    unroll_k: int
    use_dp4a: bool
    block_n: int = 1
    use_sad_u8: bool = False
    split_x_loads: bool = False
    num_stages: int = 1


def trellis_block_m(rows: int) -> int:
    """Return the padded GEMV row tile covering ``rows``."""
    if rows == 1:
        return 1
    if rows == 2:
        return 2
    if rows <= 4:
        return 4
    return TRELLIS_A16_MAX_BLOCK_M


def _select_generic_split_k(
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
    block_m: int,
    *,
    block_n: int = 1,
) -> int:
    """Compute generic Split-K factor for bounded small-batch Trellis A16 GEMV."""
    if rows > TRELLIS_A16_MAX_BLOCK_M:
        # Large-M fallback (devices without an optimized W8A8 backend) already fills SMs on M x N.
        return 1
    output_tiles = ((out_features + block_n - 1) // block_n) * ((rows + block_m - 1) // block_m)
    return select_split_k(
        num_sms,
        output_tiles=output_tiles,
        k_tiles=blocks_per_row,
        weight_bytes=weight_bytes,
        min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
        max_split_k=_TRELLIS_SPLITK_MAX,
        cta_multiplier=4,
        min_k_tiles=4,
        min_tiles_per_split=2,
    )


def _select_default_schedule(
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
    *,
    use_dp4a: bool = False,
) -> TrellisLinearSchedule:
    """Build the default conservative Trellis A16 GEMV schedule."""
    block_m = trellis_block_m(rows)
    split_k = _select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m
    )
    return TrellisLinearSchedule(
        block_m=block_m,
        num_warps=1,
        split_k=split_k,
        unroll_k=1,
        use_dp4a=use_dp4a,
    )


def _default_w8a8_scratch_budget(rows: int) -> int:
    """Return default bounded INT8 scratch decode budget for ``rows``."""
    return (
        TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
        if rows >= TRELLIS_LARGE_SCRATCH_MIN_ROWS
        else TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
    )


def gemv_max_rows(target: AcceleratorTarget) -> int:
    """Return the small-batch continuous Trellis A16 row cutoff for ``target``."""
    if target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return _RDNA4_GEMV_MAX_ROWS
    return TRELLIS_DEFAULT_GEMV_MAX_ROWS


def w8a8_scratch_budget(target: AcceleratorTarget, rows: int, in_features: int) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget matching target cache capacity."""
    if target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        # gfx1201 carries 64 MB Infinity Cache (use 64 MiB for wide-K prefill); gfx1200 has 32 MB.
        use_large = (
            target.is_hip_architecture("gfx1201")
            and rows >= _RDNA4_LARGE_SCRATCH_MIN_ROWS
            and in_features > _RDNA4_LARGE_SCRATCH_MIN_IN_FEATURES
        )
        return (
            TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
            if use_large
            else TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
        )
    return _default_w8a8_scratch_budget(rows)


def _select_nvidia_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    if not target.is_cuda_capability(12):
        return _select_default_schedule(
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


def _select_amd_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return _select_default_schedule(
            num_sms, rows, out_features, blocks_per_row, weight_bytes, use_dp4a=False
        )
    block_m = trellis_block_m(rows)
    block_n = 2 if block_m >= 2 else 1
    split_k = _select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m, block_n=block_n
    )
    return TrellisLinearSchedule(
        block_m=block_m,
        num_warps=2 if block_m >= 8 else 1,
        split_k=split_k,
        unroll_k=1,
        use_dp4a=False,
        block_n=block_n,
        use_sad_u8=True,
        split_x_loads=True,
    )


def select_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    """Resolve the Trellis A16 GEMV schedule for ``target`` and workload dimensions."""
    if target.is_nvidia_cuda:
        return _select_nvidia_schedule(
            target, num_sms, rows, out_features, blocks_per_row, weight_bytes
        )
    if target.is_amd_hip:
        return _select_amd_schedule(
            target, num_sms, rows, out_features, blocks_per_row, weight_bytes
        )
    return _select_default_schedule(num_sms, rows, out_features, blocks_per_row, weight_bytes)


__all__ = [
    "TRELLIS_A16_MAX_BLOCK_M",
    "TRELLIS_DEFAULT_GEMV_MAX_ROWS",
    "TrellisLinearSchedule",
    "gemv_max_rows",
    "select_schedule",
    "trellis_block_m",
    "w8a8_scratch_budget",
]

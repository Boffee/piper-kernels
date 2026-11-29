"""AMD RDNA4 Trellis A16 GEMV, Gluon W8A8 WMMA, and scratch-budget schedules."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from .._policy import (
    TRELLIS_DEFAULT_GEMV_MAX_ROWS,
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TrellisLinearSchedule,
    default_w8a8_scratch_budget,
    select_default_schedule,
    select_generic_split_k,
    trellis_block_m,
)

RDNA4_GLUON_W8A8_MAX_ROWS = 256
_RDNA4_LARGE_SCRATCH_MIN_ROWS = 256
_RDNA4_LARGE_SCRATCH_MIN_IN_FEATURES = 8192


@dataclass(frozen=True, slots=True)
class Rdna4Fp16GemvSchedule:
    """Resolved RDNA4 FP16x2 continuous A16 GEMV launch configuration."""

    block_m: int
    block_n: int
    num_warps: int
    split_k: int


def select_fp16_gemv_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    input_dtype: torch.dtype,
    variable_rows: bool,
) -> Rdna4Fp16GemvSchedule | None:
    """Select the fused RDNA4 FP16x2 A16 GEMV schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or input_dtype not in (torch.float16, torch.bfloat16)
        or num_sms <= 0
        or rows <= 0
        or out_features <= 0
        or in_features <= 0
        or block_size < 16
        or block_size % 4 != 0
        or in_features % block_size != 0
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
        or rows * (in_features // 2) >= 2**31
    ):
        return None
    block_m = min(rows, 4)
    block_n = 1 if (variable_rows or out_features <= 1) else 2
    blocks_per_row = in_features // block_size
    effective_bytes = ((4 * block_size + 31) // 32) * 4 + 4 if variable_rows else bytes_per_block
    weight_bytes = out_features * blocks_per_row * effective_bytes
    split_k = select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m, block_n=block_n
    )
    return Rdna4Fp16GemvSchedule(block_m=block_m, block_n=block_n, num_warps=1, split_k=split_k)


@dataclass(frozen=True, slots=True)
class Rdna4GluonW8A8Schedule:
    """Resolved RDNA4 1-stage Gluon LDS W8A8 WMMA launch configuration."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int


def select_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
) -> Rdna4GluonW8A8Schedule | None:
    """Select the fused RDNA4 Gluon LDS W8A8 WMMA schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or not TRELLIS_DEFAULT_GEMV_MAX_ROWS < rows <= RDNA4_GLUON_W8A8_MAX_ROWS
        or variable_rows
        or block_size <= 0
        or block_size % 64 != 0
        or bytes_per_block <= 0
        or bytes_per_block % 4 != 0
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
    ):
        return None
    blocks_per_row = in_features // block_size
    if (
        out_features * blocks_per_row * bytes_per_block >= 2**31
        or rows * in_features >= 2**31
        or rows * out_features >= 2**31
    ):
        return None
    if rows <= 16:
        return Rdna4GluonW8A8Schedule(block_m=16, block_n=64, warps_m=1, num_warps=4)
    if rows <= 32:
        return Rdna4GluonW8A8Schedule(block_m=32, block_n=64, warps_m=2, num_warps=4)
    if rows <= 64:
        return Rdna4GluonW8A8Schedule(block_m=64, block_n=64, warps_m=4, num_warps=8)
    return Rdna4GluonW8A8Schedule(block_m=128, block_n=64, warps_m=4, num_warps=8)


def w8a8_scratch_budget(target: AcceleratorTarget, rows: int, in_features: int) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget matching AMD cache capacity."""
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
    return default_w8a8_scratch_budget(rows)


def select_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    """Resolve the AMD Trellis A16 GEMV schedule for ``target`` and workload dimensions."""
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return select_default_schedule(
            num_sms, rows, out_features, blocks_per_row, weight_bytes, use_dp4a=False
        )
    block_m = trellis_block_m(rows)
    block_n = 2 if block_m >= 2 else 1
    split_k = select_generic_split_k(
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


__all__ = [
    "RDNA4_GLUON_W8A8_MAX_ROWS",
    "Rdna4Fp16GemvSchedule",
    "Rdna4GluonW8A8Schedule",
    "select_fp16_gemv_schedule",
    "select_gluon_w8a8_schedule",
    "select_schedule",
    "w8a8_scratch_budget",
]

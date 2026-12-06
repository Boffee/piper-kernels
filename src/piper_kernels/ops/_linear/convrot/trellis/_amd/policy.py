"""AMD RDNA4 Trellis INT8 W8A8 GEMV, Gluon W8A8 WMMA, and scratch-budget schedules."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import (
    GFX120X_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.ops._linear._splitk import INT8_MIN_SPLITK_WEIGHT_BYTES, select_split_k
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES, stored_bytes_bounds

from .._policy import (
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    select_generic_split_k,
)

RDNA4_INT8_GEMV_MAX_ROWS = 8
RDNA4_FUSED_ROTQUANT_MAX_ROWS = 4
RDNA4_FUSED_ROTQUANT_IN_FEATURES = (1024, 2048, 4096)
_RDNA4_FUSED_ROTQUANT_MAX_OUT_FEATURES = 16384
_GFX1201_WAVE_GRID_PERIOD = 2048
RDNA4_GLUON_W8A8_MAX_ROWS = 512
_RDNA4_LARGE_SCRATCH_MIN_ROWS = 256
_RDNA4_LARGE_SCRATCH_MIN_IN_FEATURES = 8192
_GLUON_SPLITK_MAX_ROWS = 32
_GLUON_SPLITK_MIN_IN_FEATURES = 8192
_GLUON_SPLITK_MIN_BLOCKS_PER_ROW = 8
_GLUON_SPLITK_TARGET_WARPS_PER_SM = 16
_GLUON_SPLITK_MAX = 4


@dataclass(frozen=True, slots=True)
class Rdna4Int8GemvSchedule:
    """Resolved RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 GEMV launch configuration."""

    block_m: int
    split_k: int = 1
    block_n: int = 1
    num_warps: int = 1
    unroll_k: int = 2


def _int8_gemv_max_rows(
    *,
    out_features: int,
    in_features: int,
    block_size: int,
) -> int:
    """Resolve the RDNA4 INT8 GEMV vs Gluon W8A8 batch-size boundary."""
    # bs=256 fills all 32 lanes with 2 v_dot4 per block and wins up to M = 8 once
    # K is deep enough to amortize the 8-row epilogue; shallow K (<= 1024) with
    # wide N (>= 1024) hands off to Gluon WMMA at M = 5.
    if block_size == 256:
        return 4 if (in_features <= 1024 and out_features >= 1024) else RDNA4_INT8_GEMV_MAX_ROWS
    # bs=128 runs 1 v_dot4 per block: wins M = 1..4 on wide N > 2048, WMMA wins at M = 5+.
    if block_size == 128:
        return 4 if out_features > 2048 else RDNA4_INT8_GEMV_MAX_ROWS
    # bs=64 leaves half of wave32 idle: hand off to WMMA on wide N > 2048 starting at M = 2.
    if block_size == 64:
        return 1 if out_features > 2048 else RDNA4_INT8_GEMV_MAX_ROWS
    return RDNA4_INT8_GEMV_MAX_ROWS


def select_int8_gemv_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    stream_bytes: int | None = None,
) -> Rdna4Int8GemvSchedule | None:
    """Select the fused RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 GEMV schedule when eligible."""
    max_rows = _int8_gemv_max_rows(
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
    )
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or input_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or num_sms <= 0
        or not 1 <= rows <= max_rows
        or out_features <= 0
        or in_features <= 0
        or block_size not in VALID_BLOCK_SIZES
        or in_features % block_size != 0
        or rows * (in_features // 4) >= 2**31
        or rows * out_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    if stream_bytes is not None:
        if stream_bytes < 4 or stream_bytes % 4 != 0 or (stream_bytes >> 2) >= 2**31:
            return None
        weight_bytes = stream_bytes
    else:
        effective_bytes = block_size // 2
        weight_bytes = out_features * blocks_per_row * effective_bytes
        if weight_bytes < 4 or (weight_bytes >> 2) >= 2**31:
            return None

    block_m = 1 if rows == 1 else (2 if rows == 2 else (4 if rows <= 4 else 8))
    # Variable-rate rows run block_n=1 for zero-divergence scalar outer tier dispatch.
    split_k = select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m, block_n=1
    )
    return Rdna4Int8GemvSchedule(block_m=block_m, split_k=split_k)


@dataclass(frozen=True, slots=True)
class Rdna4FusedRotQuantGemvSchedule:
    """Resolved RDNA4 single-launch ConvRot H4(256) + INT8 quant + Trellis GEMV schedule."""

    block_m: int
    num_warps: int
    rows_per_warp: int
    grid_n: int


def select_fused_rotquant_gemv_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    group_size: int,
    input_dtype: torch.dtype,
    stream_bytes: int | None = None,
) -> Rdna4FusedRotQuantGemvSchedule | None:
    """Select the RDNA4 single-launch fused rotate+quant+Trellis GEMV schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or input_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or num_sms <= 0
        or not 1 <= rows <= RDNA4_FUSED_ROTQUANT_MAX_ROWS
        or not 1 <= out_features <= _RDNA4_FUSED_ROTQUANT_MAX_OUT_FEATURES
        or block_size != 256
        or group_size != 256
        or in_features not in RDNA4_FUSED_ROTQUANT_IN_FEATURES
        or rows * in_features >= 2**31
        or rows * out_features >= 2**31
    ):
        return None
    if stream_bytes is not None and (
        stream_bytes < 4 or stream_bytes % 4 != 0 or (stream_bytes >> 2) >= 2**31
    ):
        return None

    block_m = 1 if rows == 1 else (2 if rows == 2 else 4)
    num_wgps = max(1, num_sms // 2)
    num_warps = 16 if (in_features == 1024 or (in_features == 4096 and block_m == 1)) else 32
    if in_features == 4096 and block_m == 1:
        rows_per_warp = 1
    else:
        target_ctas = (
            num_wgps
            if (in_features == 4096 and out_features <= 2 * num_warps * num_wgps)
            else 2 * num_wgps
        )
        rows_per_warp = max(
            1, (out_features + num_warps * target_ctas - 1) // (num_warps * target_ctas)
        )

    ctas = (out_features + num_warps * rows_per_warp - 1) // (num_warps * rows_per_warp)
    waves = ctas * num_warps
    # Pad exact 2048-wave multiples on gfx120x so empty CTAs break occupancy-multiple stalls.
    grid_n = (
        ctas + 2
        if (waves >= _GFX1201_WAVE_GRID_PERIOD and waves % _GFX1201_WAVE_GRID_PERIOD == 0)
        else ctas
    )
    return Rdna4FusedRotQuantGemvSchedule(
        block_m=block_m,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        grid_n=grid_n,
    )


@dataclass(frozen=True, slots=True)
class Rdna4GluonW8A8Schedule:
    """Resolved RDNA4 Gluon LDS W8A8 WMMA launch configuration."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int = 64
    split_k: int = 1
    group_m: int = 0
    num_stages: int = 1
    evict_b: bool = False


def _resolve_gluon_w8a8_tile(
    rows: int, block_size: int, out_features: int
) -> tuple[int, int, int, int, int, int, bool, int]:
    """Resolve RDNA4 Gluon W8A8 tile, warp, stage, eviction, and L2 swizzle config."""
    div128 = block_size % 128 == 0
    if rows <= 16:
        return (16, 32, 1, 4, 128, 2, True, 0) if div128 else (16, 64, 1, 4, 64, 2, True, 0)
    if rows <= 32:
        return (32, 32, 2, 4, 128, 2, True, 0) if div128 else (32, 64, 2, 4, 64, 2, True, 0)
    if rows <= 64:
        return (64, 64, 4, 8, 128 if div128 else 64, 2, True, 0)
    if rows <= 128 or 256 < rows <= 384:
        return (128, 64, 4, 8, 128, 1, False, 4) if div128 else (128, 64, 4, 8, 64, 2, False, 4)
    if rows <= 256:
        return (256, 64, 8, 16, 128, 1, False, 4) if div128 else (256, 64, 4, 8, 64, 1, False, 4)
    return (
        (256, 128, 8, 16, 128, 1, False, 8)
        if (div128 and out_features < 4096)
        else (512, 128, 16, 32, 64, 1, False, 8)
    )


def select_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    num_sms: int = 32,
    stream_bytes: int | None = None,
) -> Rdna4GluonW8A8Schedule | None:
    """Select the fused RDNA4 Gluon LDS W8A8 WMMA schedule when eligible."""
    gemv_max_rows = _int8_gemv_max_rows(
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
    )
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or not gemv_max_rows < rows <= RDNA4_GLUON_W8A8_MAX_ROWS
        or block_size not in (64, 128, 256)
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
        or rows * in_features >= 2**31
        or rows * out_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    min_stored, _ = stored_bytes_bounds(block_size)
    min_bytes = out_features * blocks_per_row * min_stored
    if stream_bytes is not None:
        if stream_bytes < min_bytes or stream_bytes % 4 != 0 or stream_bytes >= 2**31:
            return None
        weight_bytes = stream_bytes
    else:
        effective_bytes = block_size // 2
        weight_bytes = out_features * blocks_per_row * effective_bytes
    if weight_bytes >= 2**31:
        return None

    (
        block_m,
        block_n,
        warps_m,
        num_warps,
        block_k,
        num_stages,
        evict_b,
        group_m,
    ) = _resolve_gluon_w8a8_tile(rows, block_size, out_features)

    output_tiles = ((rows + block_m - 1) // block_m) * ((out_features + block_n - 1) // block_n)
    split_k = (
        select_split_k(
            num_sms,
            output_tiles=output_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=weight_bytes,
            min_weight_bytes=INT8_MIN_SPLITK_WEIGHT_BYTES,
            max_split_k=_GLUON_SPLITK_MAX,
            cta_multiplier=_GLUON_SPLITK_TARGET_WARPS_PER_SM // num_warps,
            min_k_tiles=_GLUON_SPLITK_MIN_BLOCKS_PER_ROW,
            min_tiles_per_split=4,
            round_up=True,
        )
        if (
            rows <= _GLUON_SPLITK_MAX_ROWS
            and num_sms > 0
            and in_features >= _GLUON_SPLITK_MIN_IN_FEATURES
        )
        else 1
    )
    if split_k > 1:
        group_m = 0
    return Rdna4GluonW8A8Schedule(
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps=num_warps,
        block_k=block_k,
        split_k=split_k,
        group_m=group_m,
        num_stages=num_stages,
        evict_b=evict_b,
    )


def w8a8_scratch_budget(target: AcceleratorTarget, rows: int, in_features: int) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget matching RDNA4 cache capacity."""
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


__all__ = [
    "RDNA4_FUSED_ROTQUANT_IN_FEATURES",
    "RDNA4_FUSED_ROTQUANT_MAX_ROWS",
    "RDNA4_GLUON_W8A8_MAX_ROWS",
    "RDNA4_INT8_GEMV_MAX_ROWS",
    "Rdna4FusedRotQuantGemvSchedule",
    "Rdna4GluonW8A8Schedule",
    "Rdna4Int8GemvSchedule",
    "select_fused_rotquant_gemv_schedule",
    "select_gluon_w8a8_schedule",
    "select_int8_gemv_schedule",
    "w8a8_scratch_budget",
]

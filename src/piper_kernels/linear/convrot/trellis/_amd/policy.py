"""AMD RDNA4 Trellis INT8 W8A8 GEMV, Gluon W8A8 WMMA, and scratch-budget schedules."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import (
    GFX120X_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.linear._splitk import INT8_MIN_SPLITK_WEIGHT_BYTES, select_split_k
from piper_kernels.trellis._layout import MAX_BLOCK_SIZE, stored_bytes_bounds

from .._policy import (
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TrellisLinearSchedule,
    default_w8a8_scratch_budget,
    select_default_schedule,
    select_generic_split_k,
    trellis_block_m,
)

RDNA4_INT8_GEMV_MAX_ROWS = 8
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
    block_n: int
    num_warps: int
    split_k: int
    unroll_k: int


def _int8_gemv_max_rows(
    *,
    variable_rows: bool,
    out_features: int,
    in_features: int,
    block_size: int,
) -> int:
    """Resolve the RDNA4 INT8 GEMV vs Gluon W8A8 batch-size boundary."""
    # Variable-rate N >= K projections (up/gate/qkv/o) win on Gluon's CTA-level 3-tier
    # WMMA path starting at M = 5; uniform and deep-K (N < K) projections win on GEMV up to M = 8.
    if variable_rows and block_size % 64 == 0 and out_features >= in_features:
        return 4
    return RDNA4_INT8_GEMV_MAX_ROWS


def select_int8_gemv_schedule(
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
    stream_bytes: int | None = None,
) -> Rdna4Int8GemvSchedule | None:
    """Select the fused RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 GEMV schedule when eligible."""
    max_rows = _int8_gemv_max_rows(
        variable_rows=variable_rows,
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
        or block_size < 16
        or block_size > MAX_BLOCK_SIZE
        or block_size % 4 != 0
        or in_features % block_size != 0
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
        or rows * (in_features // 4) >= 2**31
        or rows * out_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    if stream_bytes is not None:
        if stream_bytes < 8 or stream_bytes % 4 != 0 or (stream_bytes >> 2) >= 2**31:
            return None
        weight_bytes = stream_bytes
    else:
        effective_bytes = (
            ((4 * block_size + 31) // 32) * 4 + 4 if variable_rows else bytes_per_block
        )
        weight_bytes = out_features * blocks_per_row * effective_bytes
        if weight_bytes < 8 or (weight_bytes >> 2) >= 2**31:
            return None

    block_m = 1 if rows == 1 else (2 if rows == 2 else (4 if rows <= 4 else 8))
    block_n = (
        2 if (out_features >= 2 and (not variable_rows or out_features >= num_sms * 256)) else 1
    )
    # Variable-rate blocks >128 hold >32 4-step groups; 2 wave32 warps halve per-lane VGPRs.
    num_warps = 2 if (variable_rows and block_size > 128) else 1
    unroll_k = 2 if (block_n == 1 or block_m <= 4) else 1
    split_k = select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m, block_n=block_n
    )
    return Rdna4Int8GemvSchedule(
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        split_k=split_k,
        unroll_k=unroll_k,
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
    b_threads_m: int = 2
    decode_pos: int = 0
    evict_b: bool = False


def _resolve_gluon_w8a8_tile(
    rows: int, block_size: int
) -> tuple[int, int, int, int, int, int, int, bool, int]:
    """Resolve RDNA4 Gluon W8A8 tile, warp, decode position, eviction, and L2 swizzle config."""
    div128 = block_size % 128 == 0
    if rows <= 16:
        cfg = (
            (16, 32, 1, 4, block_size, 1, 0, True, 0)
            if block_size in (128, 256)
            else (16, 64, 1, 4, 64, 2, 0, True, 0)
        )
    elif rows <= 32:
        cfg = (
            (32, 32, 2, 4, 256, 1, 0, True, 0)
            if block_size == 256
            else (
                (32, 64, 2, 8, 128, 2, 0, True, 0)
                if block_size == 128
                else (32, 64, 2, 4, 64, 2, 0, True, 0)
            )
        )
    elif rows <= 64:
        cfg = (64, 64, 4, 8, 128 if div128 else 64, 2, 0, True, 0)
    elif rows <= 128:
        cfg = (128, 64, 4, 8, 128 if div128 else 64, 2, 0 if div128 else 1, False, 4)
    elif rows <= 256:
        cfg = (
            (256, 64, 8, 16, 128, 2, 0, False, 4) if div128 else (256, 64, 4, 8, 64, 2, 1, False, 4)
        )
    else:
        cfg = (512, 128, 16, 32, 64, 2, 1, False, 4)
    return cfg


def select_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
    num_sms: int = 32,
    stream_bytes: int | None = None,
) -> Rdna4GluonW8A8Schedule | None:
    """Select the fused RDNA4 Gluon LDS W8A8 WMMA schedule when eligible."""
    gemv_max_rows = _int8_gemv_max_rows(
        variable_rows=variable_rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
    )
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or not gemv_max_rows < rows <= RDNA4_GLUON_W8A8_MAX_ROWS
        or block_size <= 0
        or block_size > MAX_BLOCK_SIZE
        or block_size % 64 != 0
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
        or rows * in_features >= 2**31
        or rows * out_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    if variable_rows:
        min_stored, _ = stored_bytes_bounds(block_size)
        min_bytes = out_features * blocks_per_row * min_stored
        if stream_bytes is not None:
            if stream_bytes < min_bytes or stream_bytes % 4 != 0 or stream_bytes >= 2**31:
                return None
            weight_bytes = stream_bytes
        else:
            effective_bytes = ((4 * block_size + 31) // 32) * 4 + 4
            weight_bytes = out_features * blocks_per_row * effective_bytes
    else:
        if bytes_per_block <= 0 or bytes_per_block % 4 != 0:
            return None
        weight_bytes = out_features * blocks_per_row * bytes_per_block
    if weight_bytes >= 2**31:
        return None

    (
        block_m,
        block_n,
        warps_m,
        num_warps,
        block_k,
        b_threads_m,
        decode_pos,
        evict_b,
        group_m,
    ) = _resolve_gluon_w8a8_tile(rows, block_size)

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
        b_threads_m=b_threads_m,
        decode_pos=decode_pos,
        evict_b=evict_b,
    )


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
    "RDNA4_INT8_GEMV_MAX_ROWS",
    "Rdna4GluonW8A8Schedule",
    "Rdna4Int8GemvSchedule",
    "select_gluon_w8a8_schedule",
    "select_int8_gemv_schedule",
    "select_schedule",
    "w8a8_scratch_budget",
]

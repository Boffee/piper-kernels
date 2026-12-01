"""NVIDIA SM12x Trellis A16, ``dp4a`` W8A8 GEMV, Gluon ``mma_v2``, and scratch schedules."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import select_split_k
from piper_kernels.trellis._layout import stored_bytes_bounds

from .._policy import (
    TRELLIS_A16_MAX_BLOCK_M,
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_MIN_ROWS,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    TrellisLinearSchedule,
    default_w8a8_scratch_budget,
    select_default_schedule,
    trellis_block_m,
    w8a8_chunk_rows,
)

NVIDIA_W8A8_GEMV_MAX_ROWS = 8
NVIDIA_GLUON_W8A8_MAX_ROWS = 256
_SM12X_GLUON_SUB256_MAX_ROWS = 128
_SM12X_GLUON_M16_SPLITK_PARTIAL_BYTES = 16 * 1024 * 1024
_SM12X_GLUON_M32_SPLITK_PARTIAL_BYTES = 16 * 1024 * 1024
_SM12X_GLUON_M64_SPLITK_PARTIAL_BYTES = 32 * 1024 * 1024
_SM12X_GLUON_M128_SPLITK_PARTIAL_BYTES = 16 * 1024 * 1024

_SM120_SPLITK_MIN_WEIGHT_BYTES = 4 * 1024 * 1024
_SM120_SPLITK_MAX = 16
_SM120_FP32_WORKSPACE_BYTES = 64 * 1024 * 1024
_SM120_LARGE_WEIGHT_DECODED_BYTES = 128 * 1024 * 1024
_SM120_LARGE_WEIGHT_MAX_SMALL_BATCH = 128
_SM120_GLUON_TMA_MIN_PRODUCT = 128 * 72


def _sm120_chunk_uses_gluon_tma(rows: int, chunk_rows: int) -> bool:
    return (
        rows > 32
        and chunk_rows > 64
        and rows * ((chunk_rows + 255) // 256) >= _SM120_GLUON_TMA_MIN_PRODUCT
    )


def w8a8_scratch_budget(
    target: AcceleratorTarget,
    rows: int,
    in_features: int,
    out_features: int | None = None,
) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget for NVIDIA targets."""
    if target.is_cuda_capability(12, 0):
        if rows >= TRELLIS_LARGE_SCRATCH_MIN_ROWS:
            return TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
        if out_features is None or in_features <= 0:
            return TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
        decoded_bytes = out_features * in_features
        if (
            decoded_bytes > _SM120_LARGE_WEIGHT_DECODED_BYTES
            and rows <= _SM120_LARGE_WEIGHT_MAX_SMALL_BATCH
        ):
            return TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
        if (
            decoded_bytes <= TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
            or decoded_bytes > _SM120_LARGE_WEIGHT_DECODED_BYTES
        ):
            chunk_32 = w8a8_chunk_rows(
                TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES, out_features, in_features
            )
            chunk_64 = w8a8_chunk_rows(
                TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES, out_features, in_features
            )
            if not _sm120_chunk_uses_gluon_tma(rows, chunk_32) and _sm120_chunk_uses_gluon_tma(
                rows, chunk_64
            ):
                return TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
        return TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
    return default_w8a8_scratch_budget(rows)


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
    block_n = 2 if block_m in (1, 4) else 1
    max_split_k = min(
        _SM120_SPLITK_MAX,
        max(1, _SM120_FP32_WORKSPACE_BYTES // max(1, rows * out_features * 4)),
    )
    output_tiles = ((out_features + block_n - 1) // block_n) * ((rows + block_m - 1) // block_m)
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
            cta_multiplier=100 // block_n,
            min_k_tiles=8,
            min_tiles_per_split=8,
            round_up=False,
        )
        if max_split_k > 1
        else 1
    )
    return TrellisLinearSchedule(
        block_m=block_m,
        num_warps=2 if block_m == 4 else 1,
        split_k=split_k,
        unroll_k=2 if block_m <= 4 else 1,
        use_dp4a=True,
        block_n=block_n,
    )


@dataclass(frozen=True, slots=True)
class NvidiaW8A8GemvSchedule:
    """Resolved NVIDIA SM12x zero-SMEM Gluon ``dp4a`` W8A8 GEMV launch configuration."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    split_k: int
    maxnreg: int | None = None

    @property
    def block_n(self) -> int:
        """Output rows computed per CTA."""
        return self.num_warps * self.rows_per_warp


def select_w8a8_gemv_schedule(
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
) -> NvidiaW8A8GemvSchedule | None:
    """Select the fused SM12x zero-SMEM Gluon ``dp4a`` W8A8 GEMV schedule when eligible."""
    if (
        not target.is_sm12x
        or input_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not 1 <= rows <= NVIDIA_W8A8_GEMV_MAX_ROWS
        or num_sms <= 0
        or out_features <= 0
        or in_features <= 0
        or block_size not in (64, 128, 192, 256)
        or in_features % block_size != 0
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
        or rows * out_features >= 2**31
        or rows * in_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    if variable_rows:
        max_width = (6 * block_size) // 8 + 4
        if out_features * max_width >= 2**31 or out_features * blocks_per_row * max_width >= 2**33:
            return None
    block_k = 128
    low_n = ((out_features + 3) // 4) <= max(1, num_sms) * 8
    maxnreg: int | None = None
    if rows >= 5:
        num_warps, rows_per_warp = (1, 2)
    elif variable_rows and rows == 4 and block_size == 256:
        # Cap at 80 regs so variable-row M=4 holds 24 warps/SM with zero spills.
        num_warps, rows_per_warp, maxnreg = (1, 4, 80)
    elif variable_rows and block_size == 192 and rows >= 3:
        num_warps, rows_per_warp = (1, 2)
    else:
        num_warps, rows_per_warp = (1, 4)

    if low_n:
        block_n = num_warps * rows_per_warp
        n_tiles = (out_features + block_n - 1) // block_n
        effective_bytes = (
            ((4 * block_size + 31) // 32) * 4 + 4 if variable_rows else bytes_per_block
        )
        max_sk = min(
            4 if rows == 1 else 8,
            max(1, (32 * 1024 * 1024) // max(1, rows * out_features * 4)),
            max(1, (2**31 - 1) // max(1, rows * out_features)),
        )
        raw_sk = (
            select_split_k(
                num_sms,
                output_tiles=n_tiles,
                k_tiles=blocks_per_row,
                weight_bytes=out_features * blocks_per_row * effective_bytes,
                min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
                max_split_k=max_sk,
                cta_multiplier=32,
                min_k_tiles=8,
                min_tiles_per_split=2,
                round_up=False,
            )
            if max_sk > 1
            else 1
        )
        split_k = 1 << (max(1, raw_sk).bit_length() - 1)
    else:
        split_k = 1
    return NvidiaW8A8GemvSchedule(
        block_m=rows,
        block_k=block_k,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        split_k=split_k,
        maxnreg=maxnreg,
    )


@dataclass(frozen=True, slots=True)
class NvidiaGluonW8A8Schedule:
    """Resolved NVIDIA SM12x Gluon SMEM W8A8 ``mma_v2`` launch configuration."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    split_k: int

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


_SM12X_GLUON_REGIMES: tuple[tuple[int, int, int, int, int, int, int, int, int], ...] = (
    (16, 16, 32, 1, 4, 48, 8, 512, _SM12X_GLUON_M16_SPLITK_PARTIAL_BYTES),
    (32, 32, 32, 2, 2, 24, 4, 1024, _SM12X_GLUON_M32_SPLITK_PARTIAL_BYTES),
    (64, 64, 64, 4, 2, 12, 4, 1024, _SM12X_GLUON_M64_SPLITK_PARTIAL_BYTES),
    (
        NVIDIA_GLUON_W8A8_MAX_ROWS,
        128,
        64,
        4,
        4,
        1,
        2,
        1024,
        _SM12X_GLUON_M128_SPLITK_PARTIAL_BYTES,
    ),
)


def select_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
    stream_bytes: int | None = None,
) -> NvidiaGluonW8A8Schedule | None:
    """Select the fused SM12x Gluon SMEM W8A8 ``mma_v2`` schedule when eligible."""
    if (
        not target.is_sm12x
        or not NVIDIA_W8A8_GEMV_MAX_ROWS < rows <= NVIDIA_GLUON_W8A8_MAX_ROWS
        or block_size not in (64, 128, 192, 256)
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
    ):
        return None
    if rows > _SM12X_GLUON_SUB256_MAX_ROWS and block_size < 256:
        return None
    block_k = 128 if block_size in (128, 256) else 64
    (
        _,
        block_m,
        block_n,
        warps_m,
        warps_n,
        cta_mult,
        max_sk,
        min_k_per_split,
        max_part_bytes,
    ) = next(entry for entry in _SM12X_GLUON_REGIMES if rows <= entry[0])
    blocks_per_row = in_features // block_size
    if variable_rows:
        min_stored, max_stored = stored_bytes_bounds(block_size)
        min_bytes = out_features * blocks_per_row * min_stored
        if (
            out_features * max_stored >= 2**31
            or (stream_bytes is not None and (stream_bytes < min_bytes or stream_bytes >= 2**33))
            or (stream_bytes is None and out_features * blocks_per_row * max_stored >= 2**33)
        ):
            return None
        weight_bytes = (
            stream_bytes
            if stream_bytes is not None
            else out_features * blocks_per_row * (((4 * block_size + 31) // 32) * 4 + 4)
        )
    else:
        weight_bytes = out_features * blocks_per_row * bytes_per_block
        if weight_bytes >= 2**31:
            return None
    padded_rows = ((rows + block_m - 1) // block_m) * block_m
    if padded_rows * in_features >= 2**31 or padded_rows * out_features >= 2**31:
        return None

    output_tiles = ((out_features + block_n - 1) // block_n) * ((rows + block_m - 1) // block_m)
    max_sk_i32 = 1 + max(
        0,
        (2**31 - 1 - padded_rows * out_features) // max(1, rows * out_features),
    )
    max_sk_l2 = min(
        max_sk,
        max_part_bytes // max(1, rows * out_features * 4),
        max_sk_i32,
    )
    min_blocks_per_split = max(2, (min_k_per_split + block_size - 1) // block_size)
    min_weight_bytes = (
        TRELLIS_SPLITK_MIN_WEIGHT_BYTES
        if output_tiles <= max(1, num_sms)
        else _SM120_SPLITK_MIN_WEIGHT_BYTES
    )
    raw_sk = (
        select_split_k(
            num_sms,
            output_tiles=output_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=weight_bytes,
            min_weight_bytes=min_weight_bytes,
            max_split_k=max_sk_l2,
            cta_multiplier=cta_mult,
            min_k_tiles=min_blocks_per_split * 2,
            min_tiles_per_split=min_blocks_per_split,
            round_up=False,
        )
        if max_sk_l2 > 1
        else 1
    )
    split_k = 1 << (raw_sk.bit_length() - 1)
    return NvidiaGluonW8A8Schedule(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        warps_n=warps_n,
        split_k=split_k,
    )


__all__ = [
    "NVIDIA_GLUON_W8A8_MAX_ROWS",
    "NVIDIA_W8A8_GEMV_MAX_ROWS",
    "NvidiaGluonW8A8Schedule",
    "NvidiaW8A8GemvSchedule",
    "select_gluon_w8a8_schedule",
    "select_schedule",
    "select_w8a8_gemv_schedule",
    "w8a8_scratch_budget",
]

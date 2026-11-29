"""NVIDIA SM12x Trellis A16 GEMV and W8A8 scratch-budget schedules."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import select_split_k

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


__all__ = ["select_schedule", "w8a8_scratch_budget"]

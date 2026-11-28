"""NVIDIA SM12x NVFP4 W4A16 launch schedules and Split-K sizing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import select_split_k

W4A16_GEMV_MAX_ROWS = 16
W4A16_GEMV_BLOCK_N = 32
W4A16_NARROW_BLOCK_N = 16
W4A16_GEMV_BLOCK_K = 256
W4A16_DOT_BLOCK_N = 64
W4A16_DOT_BLOCK_K = 128
W4A16_REDUCE_BLOCK_N = 64
W4A16_FP32_WORKSPACE_BYTES = 32 * 1024 * 1024
W4A16_MAX_REDUCE_ROWS = 65_535
W4A16_MAX_SPLIT_K = 32
W4A16_MIN_SPLITK_WEIGHT_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class W4A16Schedule:
    """Resolved NVIDIA SM12x NVFP4 W4A16 execution schedule for one workload."""

    mode: Literal["gemv", "dequant"]
    block_m: int = 1
    block_n: int = W4A16_GEMV_BLOCK_N
    block_k: int = W4A16_GEMV_BLOCK_K
    num_warps: int = 4
    num_stages: int | None = None
    use_dot: bool = False
    single_dot: bool = False
    split_k: int = 1
    group_m: int = 0


SM120_DEQUANT_SCHEDULE = W4A16Schedule(
    mode="dequant",
    block_n=64,
    block_k=256,
    num_warps=8,
)


def _cdiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _select_w4a16_split_k(  # noqa: PLR0913
    num_sms: int,
    out_features: int,
    input_features: int,
    *,
    block_n: int,
    block_k: int,
    rows: int = 1,
    block_m: int = 1,
    cta_multiplier: int = 8,
    min_k_tiles: int = 8,
    min_tiles_per_split: int = 4,
    max_split_k: int = W4A16_MAX_SPLIT_K,
    round_up: bool = True,
    power_of_two: bool = False,
) -> int:
    """Select bounded Split-K count for a W4A16 workload within the FP32 workspace cap."""
    if rows > W4A16_MAX_REDUCE_ROWS:
        return 1
    max_split_k = min(
        max_split_k,
        max(1, W4A16_FP32_WORKSPACE_BYTES // max(1, rows * out_features * 4)),
    )
    if max_split_k <= 1:
        return 1
    output_tiles = _cdiv(rows, block_m) * _cdiv(out_features, block_n)
    split_k = select_split_k(
        num_sms,
        output_tiles=output_tiles,
        k_tiles=_cdiv(input_features, block_k),
        weight_bytes=out_features * (input_features // 2),
        min_weight_bytes=W4A16_MIN_SPLITK_WEIGHT_BYTES,
        max_split_k=max_split_k,
        cta_multiplier=cta_multiplier,
        min_k_tiles=min_k_tiles,
        min_tiles_per_split=min_tiles_per_split,
        round_up=round_up,
    )
    if power_of_two and split_k > 1:
        return 1 << (split_k.bit_length() - 1)
    return split_k


def _sm120_w4a16_fp32_schedule(
    num_sms: int,
    rows: int,
    out_features: int,
    input_features: int,
) -> W4A16Schedule:
    if rows > W4A16_GEMV_MAX_ROWS:
        return SM120_DEQUANT_SCHEDULE
    block_m = 4 if rows <= 4 else (8 if rows <= 8 else W4A16_GEMV_MAX_ROWS)
    split_k = _select_w4a16_split_k(
        num_sms,
        out_features,
        input_features,
        rows=rows,
        block_m=block_m,
        block_n=W4A16_GEMV_BLOCK_N,
        block_k=W4A16_GEMV_BLOCK_K,
        cta_multiplier=4,
        power_of_two=True,
    )
    return W4A16Schedule(
        mode="gemv",
        block_m=block_m,
        block_n=W4A16_GEMV_BLOCK_N,
        block_k=W4A16_GEMV_BLOCK_K,
        num_warps=4,
        num_stages=2,
        use_dot=False,
        split_k=split_k,
    )


def _sm120_w4a16_large_m_schedule(
    num_sms: int,
    rows: int,
    input_dtype: torch.dtype,
    out_features: int,
    input_features: int,
) -> W4A16Schedule:
    # Float16 above M=256 is compute-bound: cuBLAS on pre-dequantized weights beats Triton.
    if input_dtype is torch.float16 and rows > 256:
        return SM120_DEQUANT_SCHEDULE
    tiles_64x128 = _cdiv(rows, 64) * _cdiv(out_features, 128)
    group_m = 8 if rows > 64 else 0
    # Use 64x128 split_k=1 above 60% SM occupancy (5/3 ratio); hand off tall deep-K wave
    # tails below 80% full-wave fill (5/4 ratio) to dequantize + cuBLAS.
    if tiles_64x128 * 5 >= max(1, num_sms) * 3:
        waves = _cdiv(tiles_64x128, max(1, num_sms))
        if (
            num_sms > 0
            and rows >= 1024
            and input_features >= 8192
            and tiles_64x128 * 5 < waves * num_sms * 4
        ):
            return SM120_DEQUANT_SCHEDULE
        return W4A16Schedule(
            mode="gemv",
            block_m=64,
            block_n=128,
            block_k=64,
            num_warps=8,
            num_stages=3,
            use_dot=True,
            single_dot=False,
            split_k=1,
            group_m=group_m,
        )
    split_k = _select_w4a16_split_k(
        num_sms,
        out_features,
        input_features,
        rows=rows,
        block_m=64,
        block_n=W4A16_DOT_BLOCK_N,
        block_k=W4A16_DOT_BLOCK_K,
        cta_multiplier=1,
        max_split_k=8,
        round_up=False,
        power_of_two=True,
    )
    return W4A16Schedule(
        mode="gemv",
        block_m=64,
        block_n=W4A16_DOT_BLOCK_N,
        block_k=W4A16_DOT_BLOCK_K,
        num_warps=8,
        num_stages=3,
        use_dot=True,
        single_dot=True,
        split_k=split_k,
        group_m=group_m,
    )


def _sm120_w4a16_schedule(
    num_sms: int,
    rows: int,
    input_dtype: torch.dtype,
    out_features: int,
    input_features: int,
) -> W4A16Schedule:
    if rows == 1:
        output_tiles = _cdiv(out_features, W4A16_NARROW_BLOCK_N)
        underfilled = output_tiles < num_sms
        split_k = (
            _select_w4a16_split_k(
                num_sms,
                out_features,
                input_features,
                block_m=1,
                block_n=W4A16_NARROW_BLOCK_N,
                block_k=512,
                cta_multiplier=6 if underfilled else 5,
                min_k_tiles=4 if underfilled else 20,
                min_tiles_per_split=2,
                power_of_two=True,
            )
            if (num_sms > 0 and output_tiles < 3 * num_sms)
            else 1
        )
        return W4A16Schedule(
            mode="gemv",
            block_m=1,
            block_n=W4A16_NARROW_BLOCK_N,
            block_k=512,
            num_warps=4,
            num_stages=2,
            use_dot=False,
            split_k=split_k,
        )
    if input_dtype is torch.float32:
        return _sm120_w4a16_fp32_schedule(num_sms, rows, out_features, input_features)
    if rows <= 32:
        # 16x128 uses 6x CTA oversubscription and exact split_k for low-M latency;
        # 32x128 backs off to 2x / power-of-two so larger batches avoid reduce overhead.
        small_batch = rows <= W4A16_GEMV_MAX_ROWS
        block_m = W4A16_GEMV_MAX_ROWS if small_batch else 32
        split_k = _select_w4a16_split_k(
            num_sms,
            out_features,
            input_features,
            rows=rows,
            block_m=block_m,
            block_n=W4A16_DOT_BLOCK_N,
            block_k=W4A16_DOT_BLOCK_K,
            cta_multiplier=6 if small_batch else 2,
            max_split_k=16 if small_batch else 8,
            round_up=False,
            power_of_two=not small_batch,
        )
        return W4A16Schedule(
            mode="gemv",
            block_m=block_m,
            block_n=W4A16_DOT_BLOCK_N,
            block_k=W4A16_DOT_BLOCK_K,
            num_warps=4,
            num_stages=3,
            use_dot=True,
            single_dot=False,
            split_k=split_k,
        )
    return _sm120_w4a16_large_m_schedule(num_sms, rows, input_dtype, out_features, input_features)


def select_w4a16_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    input_dtype: torch.dtype,
    out_features: int,
    input_features: int,
) -> W4A16Schedule:
    """Resolve the NVIDIA SM12x W4A16 schedule for ``target``."""
    if not target.supports_nvfp4_w4a16:
        raise ValueError(
            "NVFP4 W4A16 requires NVIDIA SM12x (use ConvRot INT8 or ConvRot Trellis on other GPUs)"
        )
    schedule = _sm120_w4a16_schedule(num_sms, rows, input_dtype, out_features, input_features)
    if schedule.mode == "gemv" and schedule.group_m == 0 and rows > schedule.block_m:
        raise ValueError(
            f"W4A16 schedule requires group_m > 0 when rows ({rows}) > block_m ({schedule.block_m})"
        )
    return schedule

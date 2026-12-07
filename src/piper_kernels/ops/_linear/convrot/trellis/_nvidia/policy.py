"""NVIDIA SM80+ Trellis ``dp4a`` W8A8 GEMV, Gluon ``mma_v2``, and scratch schedules."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import select_split_k
from piper_kernels.weights.trellis._layout import stored_bytes_bounds
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_maxnreg

from .._policy import (
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_MIN_ROWS,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    default_w8a8_scratch_budget,
    w8a8_chunk_rows,
)

NVIDIA_W8A8_GEMV_MAX_ROWS = 8
NVIDIA_GLUON_W8A8_MAX_ROWS = 256
NVIDIA_SM89_GLUON_W8A8_MAX_ROWS = 128
NVIDIA_SM89_GLUON_W8A8_L2_WEIGHT_BYTES = 32 * 1024 * 1024
_GLUON_MIN_K_PER_SPLIT = 1024
_GLUON_M16_SPLITK_PARTIAL_BYTES = 16 * 1024 * 1024
_GLUON_M32_SPLITK_PARTIAL_BYTES = 16 * 1024 * 1024
_GLUON_M64_SPLITK_PARTIAL_BYTES = 32 * 1024 * 1024
_GLUON_M128_SPLITK_PARTIAL_BYTES = 16 * 1024 * 1024

_SM120_SPLITK_MIN_WEIGHT_BYTES = 4 * 1024 * 1024
_SM120_LARGE_WEIGHT_DECODED_BYTES = 128 * 1024 * 1024
_SM120_LARGE_WEIGHT_MAX_SMALL_BATCH = 128
_SM120_GLUON_TMA_MIN_PRODUCT = 128 * 72
_GEMV_MIN_CTAS_PER_SM = 12
_GEMV_WARPS_K_MAX_ROWS_PER_SM = 16
_GEMV_WARPS_K_TARGET_WARPS_PER_SM = 24
_GEMV_WARPS_N2_MAX_ROWS_PER_SM = 32
_GEMV_TINY_N_SPLITK_MIN_WEIGHT_BYTES = 512 * 1024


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


@dataclass(frozen=True, slots=True)
class NvidiaW8A8GemvSchedule:
    """Resolved NVIDIA SM80+ Gluon ``dp4a`` W8A8 GEMV launch configuration."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    split_k: int
    warps_k: int = 1
    maxnreg: int | None = None

    @property
    def warps_n(self) -> int:
        """Row-parallel warps per CTA."""
        return self.num_warps // self.warps_k

    @property
    def block_n(self) -> int:
        """Output rows computed per CTA."""
        return self.warps_n * self.rows_per_warp


def _select_w8a8_gemv_warps_k(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    blocks_per_row: int,
) -> int:
    """Select intra-CTA ``warps_k`` to saturate low-N shapes without global Split-K reduce."""
    sms = max(1, num_sms)
    low_n_cap = sms * (_GEMV_WARPS_K_MAX_ROWS_PER_SM if rows <= 4 else _GEMV_MIN_CTAS_PER_SM)
    if out_features >= low_n_cap or blocks_per_row < 4:
        return 1

    target_warps = sms * (_GEMV_WARPS_K_TARGET_WARPS_PER_SM if rows <= 4 else _GEMV_MIN_CTAS_PER_SM)
    if out_features < sms and rows <= 4:
        wk_cap = 16
    elif target.is_sm12x or rows <= 4:
        wk_cap = 8
    else:
        # Keeps M=8 at 0B spills on SM86/SM89 while saturating low-N shapes.
        wk_cap = 4

    max_wk = min(wk_cap, blocks_per_row // 2)
    warps_k = 1
    while warps_k * 2 <= max_wk and out_features * warps_k < target_warps:
        warps_k *= 2
    if warps_k <= 1:
        return 1

    # Prefer exact power-of-2 divisors of blocks_per_row to keep the zero-remainder fast path;
    # only fall back to the remainder pass on very low-N odd-block shapes.
    pow2_div = blocks_per_row & -blocks_per_row
    if pow2_div >= 2:
        warps_k = min(warps_k, pow2_div)
    elif out_features >= sms * 4:
        return 1
    return warps_k


def _select_warps_k_split_k(
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    blocks_per_row: int,
    block_size: int,
    warps_k: int,
) -> int:
    """Layer inter-CTA Split-K only when ``warps_k`` alone still under-fills SMs on deep K."""
    sms = max(1, num_sms)
    eff_warps = out_features * warps_k
    eff_k_tiles = blocks_per_row // warps_k
    max_sk = min(
        4 if rows == 1 else 8,
        max(1, (32 * 1024 * 1024) // max(1, rows * out_features * 4)),
        max(1, (2**31 - 1) // max(1, rows * out_features)),
    )
    if eff_warps >= sms * 8 or max_sk <= 1 or eff_k_tiles < 16:
        return 1
    raw_sk = select_split_k(
        num_sms,
        output_tiles=eff_warps,
        k_tiles=eff_k_tiles,
        weight_bytes=out_features * blocks_per_row * (block_size // 2),
        min_weight_bytes=_GEMV_TINY_N_SPLITK_MIN_WEIGHT_BYTES,
        max_split_k=max_sk,
        cta_multiplier=16,
        min_k_tiles=16,
        min_tiles_per_split=4,
        round_up=False,
    )
    return 1 << (max(1, raw_sk).bit_length() - 1)


def _select_w8a8_gemv_rpw_and_split_k(
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    blocks_per_row: int,
    block_size: int,
    max_rpw: int,
    warps_k: int = 1,
) -> tuple[int, int]:
    """Select ``(rows_per_warp, split_k)`` preferring intra-CTA parallelism over Split-K.

    When ``warps_k > 1`` is active, each CTA computes ``rows_per_warp=1`` output row across
    ``warps_k`` warps and only layers inter-CTA Split-K if total warp occupancy stays very
    low on extreme tiny-N / deep-K shapes. At ``block_size=256`` with ``warps_k == 1``, each
    row block is a full 128B coalesced load, so shrinking ``rows_per_warp`` down to 1 avoids
    ``int8_splitk_reduce`` overhead while keeping bandwidth high.
    """
    if warps_k > 1:
        return 1, _select_warps_k_split_k(
            num_sms,
            rows,
            out_features=out_features,
            blocks_per_row=blocks_per_row,
            block_size=block_size,
            warps_k=warps_k,
        )

    sms = max(1, num_sms)

    min_ctas = sms * _GEMV_MIN_CTAS_PER_SM
    if (out_features + max_rpw - 1) // max_rpw >= min_ctas:
        return max_rpw, 1
    if max_rpw >= 4 and (out_features + 1) // 2 >= min_ctas:
        return 2, 1

    if block_size == 256:
        rows_per_warp = 1
        if out_features >= min_ctas:
            return rows_per_warp, 1
    else:
        rows_per_warp = max_rpw

    n_tiles = (out_features + rows_per_warp - 1) // rows_per_warp
    max_sk = min(
        4 if rows == 1 else 8,
        max(1, (32 * 1024 * 1024) // max(1, rows * out_features * 4)),
        max(1, (2**31 - 1) // max(1, rows * out_features)),
    )
    if max_sk <= 1:
        raw_sk = 1
    elif block_size == 256:
        very_low_n = n_tiles < sms * 4
        raw_sk = select_split_k(
            num_sms,
            output_tiles=n_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=out_features * blocks_per_row * (block_size // 2),
            min_weight_bytes=(
                _GEMV_TINY_N_SPLITK_MIN_WEIGHT_BYTES
                if n_tiles < sms * 2
                else TRELLIS_SPLITK_MIN_WEIGHT_BYTES
            ),
            max_split_k=max_sk,
            cta_multiplier=16,
            min_k_tiles=16 if very_low_n else 32,
            min_tiles_per_split=4 if very_low_n else 16,
            round_up=False,
        )
    else:
        raw_sk = select_split_k(
            num_sms,
            output_tiles=n_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=out_features * blocks_per_row * (block_size // 2),
            min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
            max_split_k=max_sk,
            cta_multiplier=32,
            min_k_tiles=8,
            min_tiles_per_split=2,
            round_up=False,
        )
    split_k = 1 << (max(1, raw_sk).bit_length() - 1)
    if block_size != 256 and split_k == 1 and n_tiles < sms * 2:
        rows_per_warp = 1
    return rows_per_warp, split_k


def select_w8a8_gemv_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    input_dtype: torch.dtype,
) -> NvidiaW8A8GemvSchedule | None:
    """Select the fused SM80+ Gluon ``dp4a`` W8A8 GEMV schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or input_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not 1 <= rows <= NVIDIA_W8A8_GEMV_MAX_ROWS
        or num_sms <= 0
        or out_features <= 0
        or in_features <= 0
        or block_size not in (64, 128, 256)
        or in_features % block_size != 0
        or rows * out_features >= 2**31
        or rows * in_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    _, max_width = stored_bytes_bounds(block_size)
    if out_features * max_width >= 2**31 or out_features * blocks_per_row * max_width >= 2**33:
        return None
    block_k = 128
    is_sm89 = target.is_cuda_capability(8, 9)
    if is_sm89 and block_size in (128, 256):
        # On SM89 (24 CTAs/SM), 2 rows/warp keeps M=1..5 <=80 regs (0 spills, full 24 CTAs/SM)
        # and avoids the M=4/M=8 register cliff without requiring maxnreg caps.
        max_rpw = 2
    else:
        max_rpw = (
            4 if (rows <= 4 or block_size == 128 or (target.is_sm12x and block_size == 256)) else 2
        )

    warps_k = _select_w8a8_gemv_warps_k(
        target,
        num_sms,
        rows,
        out_features=out_features,
        blocks_per_row=blocks_per_row,
    )
    sms = max(1, num_sms)
    use_sm12x_warps_n2 = (
        warps_k == 1
        and target.is_sm12x
        and block_size == 256
        and rows <= 2
        and sms * _GEMV_WARPS_K_MAX_ROWS_PER_SM
        <= out_features
        <= sms * _GEMV_WARPS_N2_MAX_ROWS_PER_SM
    )
    if use_sm12x_warps_n2:
        # 2 row-parallel warps/CTA at maxnreg=64 lifts SM12x past its 24-CTA/SM cap to
        # 32 warps/SM in one wave with zero SMEM and zero barriers.
        return NvidiaW8A8GemvSchedule(
            block_m=rows,
            block_k=block_k,
            num_warps=2,
            rows_per_warp=1,
            split_k=1,
            warps_k=1,
            maxnreg=64,
        )

    rows_per_warp, split_k = _select_w8a8_gemv_rpw_and_split_k(
        num_sms,
        rows,
        out_features=out_features,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        max_rpw=max_rpw,
        warps_k=warps_k,
    )
    num_warps = warps_k
    maxnreg: int | None = None
    if target.is_sm12x:
        if block_size == 256:
            if warps_k > 1:
                maxnreg = 64 if rows == 1 else 80
            else:
                maxnreg = 80 if rows <= 3 else (96 if rows == 4 else None)
        elif block_size == 128:
            maxnreg = 80 if rows <= 4 else 96

    return NvidiaW8A8GemvSchedule(
        block_m=rows,
        block_k=block_k,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        split_k=split_k,
        warps_k=warps_k,
        maxnreg=maxnreg,
    )


@dataclass(frozen=True, slots=True)
class NvidiaGluonW8A8Schedule:
    """Resolved NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` launch configuration."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    split_k: int
    maxnreg: int | None = None

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


_GLUON_REGIMES: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
    (16, 16, 32, 1, 4, 8, 8, _GLUON_M16_SPLITK_PARTIAL_BYTES),
    (32, 32, 32, 2, 2, 4, 4, _GLUON_M32_SPLITK_PARTIAL_BYTES),
    (64, 64, 64, 4, 2, 3, 4, _GLUON_M64_SPLITK_PARTIAL_BYTES),
    (NVIDIA_GLUON_W8A8_MAX_ROWS, 128, 64, 4, 4, 1, 2, _GLUON_M128_SPLITK_PARTIAL_BYTES),
)


def gluon_w8a8_max_rows(
    target: AcceleratorTarget,
    *,
    out_features: int | None = None,
    in_features: int | None = None,
) -> int:
    """Return the maximum batch rows routed to fused Gluon SMEM W8A8 on ``target``.

    On SM89 (48 MiB L2), weights whose dequantized INT8 footprint fits comfortably in L2
    (``<= 32 MiB``) cross over to dequantize+INT8 GEMM above 128 rows, while larger
    dense FFN weights (``> 32 MiB``) spill L2 on dequantization and stay faster on fused
    Gluon W8A8 up to 256 rows.
    """
    if target.is_cuda_capability(8, 9) and (
        out_features is None
        or in_features is None
        or out_features * in_features <= NVIDIA_SM89_GLUON_W8A8_L2_WEIGHT_BYTES
    ):
        return NVIDIA_SM89_GLUON_W8A8_MAX_ROWS
    return NVIDIA_GLUON_W8A8_MAX_ROWS


def select_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
) -> NvidiaGluonW8A8Schedule | None:
    """Select the fused SM80+ Gluon SMEM W8A8 ``mma_v2`` schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or not NVIDIA_W8A8_GEMV_MAX_ROWS
        < rows
        <= gluon_w8a8_max_rows(target, out_features=out_features, in_features=in_features)
        or block_size not in (64, 128, 256)
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
    ):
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
        max_part_bytes,
    ) = next(entry for entry in _GLUON_REGIMES if rows <= entry[0])
    blocks_per_row = in_features // block_size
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
        else out_features * blocks_per_row * (block_size // 2)
    )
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
    min_blocks_per_split = max(2, (_GLUON_MIN_K_PER_SPLIT + block_size - 1) // block_size)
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
        maxnreg=gluon_w8a8_maxnreg(target, block_size),
    )


__all__ = [
    "NVIDIA_GLUON_W8A8_MAX_ROWS",
    "NVIDIA_SM89_GLUON_W8A8_L2_WEIGHT_BYTES",
    "NVIDIA_SM89_GLUON_W8A8_MAX_ROWS",
    "NVIDIA_W8A8_GEMV_MAX_ROWS",
    "NvidiaGluonW8A8Schedule",
    "NvidiaW8A8GemvSchedule",
    "gluon_w8a8_max_rows",
    "select_gluon_w8a8_schedule",
    "select_w8a8_gemv_schedule",
    "w8a8_scratch_budget",
]

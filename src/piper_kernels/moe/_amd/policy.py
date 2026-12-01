"""AMD HIP MoE launch schedules for ConvRot INT8 and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.trellis._layout import MAX_BLOCK_SIZE, stored_bytes_bounds

from .._schedule import (
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_GFX120X_SPARSE_BLOCK_M,
    TRELLIS_GEMV_NUM_WARPS,
    Int8LaunchSchedule,
    Int8PrefillSchedule,
    TrellisMoeSchedule,
    build_int8_prefill_schedule,
    cdiv,
)

RDNA4_INT8_PREFILL_SPARSE_MAX_AVG_M = 64
RDNA4_INT8_PREFILL_MID_MAX_AVG_M = 144
RDNA4_MOE_INT8_GEMV_SPARSE_MAX_AVG_M = 3
RDNA4_MOE_INT8_GEMV_MAX_AVG_M = 8
RDNA4_MOE_GLUON_W8A8_MAX_AVG_M = 512


@dataclass(frozen=True, slots=True)
class Rdna4MoeInt8GemvSchedule:
    """Resolved RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV configuration."""

    block_m: int
    block_n: int
    num_warps: int
    unroll_k: int


@dataclass(frozen=True, slots=True)
class Rdna4MoeGluonW8A8Schedule:
    """Resolved RDNA4 Gluon LDS W8A8 WMMA MoE grouped GEMM configuration."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int = 64
    b_threads_m: int = 2
    decode_pos: int = 0
    evict_b: bool = False


@dataclass(frozen=True, slots=True)
class Rdna4MoeGluonPrefillPlan:
    """Resolved RDNA4 Gluon W8A8 prefill schedules and shared bucket row height."""

    bucket_block_m: int
    up_schedule: Rdna4MoeGluonW8A8Schedule | None
    down_schedule: Rdna4MoeGluonW8A8Schedule | None


def select_int8_launch_schedule(target: AcceleratorTarget) -> Int8LaunchSchedule:
    """Resolve AMD ConvRot INT8 MoE K-tiling and LDS-only fence options."""
    is_gfx120x = target.is_hip_architecture(*GFX120X_ARCHITECTURES)
    return Int8LaunchSchedule(
        block_k=256 if is_gfx120x else 64,
        num_stages=2 if is_gfx120x else 1,
        lds_only_fences=is_gfx120x,
    )


def select_int8_prefill_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillSchedule:
    """Resolve AMD ConvRot INT8 MoE grouped prefill schedule."""
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return build_int8_prefill_schedule(
            select_int8_launch_schedule(target),
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
        )
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(chunk_rows * top_k, max(1, eff_slots))
    if avg_m <= RDNA4_INT8_PREFILL_SPARSE_MAX_AVG_M:
        return Int8PrefillSchedule(
            block_m=16,
            block_n=64,
            block_k=256,
            num_warps=4,
            num_stages=2,
            lds_only_fences=True,
            use_iterative_ilp=True,
        )
    if avg_m <= RDNA4_INT8_PREFILL_MID_MAX_AVG_M:
        return Int8PrefillSchedule(
            block_m=32,
            block_n=128,
            block_k=128,
            num_warps=4,
            num_stages=2,
            lds_only_fences=True,
            use_iterative_ilp=True,
        )
    return Int8PrefillSchedule(
        block_m=128,
        block_n=128,
        block_k=128,
        num_warps=8,
        num_stages=2,
        lds_only_fences=True,
        use_iterative_ilp=True,
    )


def select_trellis_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
) -> TrellisMoeSchedule:
    """Resolve AMD ConvRot Trellis MoE GEMV schedule for gfx120x and fallback targets."""
    is_gfx120x = target.is_hip_architecture(*GFX120X_ARCHITECTURES)
    if not batched:
        block_m, block_n = 1, 1
    elif is_gfx120x:
        block_m = (
            TRELLIS_GEMV_GFX120X_SPARSE_BLOCK_M
            if num_pairs * 2 <= 3 * max(1, expected_slots)
            else TRELLIS_GEMV_BATCH_BLOCK_M
        )
        block_n = 2
    else:
        block_m, block_n = TRELLIS_GEMV_BATCH_BLOCK_M, 1
    return TrellisMoeSchedule(
        block_m=block_m,
        block_n=block_n,
        num_warps=TRELLIS_GEMV_NUM_WARPS,
        unroll_k=1,
        use_dp4a=False,
        use_sad_u8=is_gfx120x,
        split_x_loads=is_gfx120x,
        use_subtile_splitk=is_gfx120x,
    )


def select_trellis_int8_gemv_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
) -> Rdna4MoeInt8GemvSchedule | None:
    """Select the fused RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or block_size < 16
        or block_size > MAX_BLOCK_SIZE
        or block_size % 4 != 0
        or in_features % block_size != 0
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
    ):
        return None
    eff_slots = max(1, expected_slots)
    avg_m = cdiv(num_pairs, eff_slots)
    if batched and avg_m > RDNA4_MOE_INT8_GEMV_MAX_AVG_M:
        return None
    if not batched:
        block_m = 1
    elif avg_m <= RDNA4_MOE_INT8_GEMV_SPARSE_MAX_AVG_M:
        block_m = TRELLIS_GEMV_BATCH_BLOCK_M
    else:
        block_m = RDNA4_MOE_INT8_GEMV_MAX_AVG_M
    # Variable-rate rows run block_n=1 for zero-divergence scalar outer tier dispatch.
    block_n = 1 if variable_rows else (2 if out_features >= 2 else 1)
    num_warps = 1
    unroll_k = (
        2 if (block_m == 1 or (variable_rows and block_m <= TRELLIS_GEMV_BATCH_BLOCK_M)) else 1
    )
    return Rdna4MoeInt8GemvSchedule(
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        unroll_k=unroll_k,
    )


def _resolve_gluon_w8a8_tier(tier: int, block_size: int) -> Rdna4MoeGluonW8A8Schedule | None:
    """Resolve RDNA4 Gluon W8A8 MoE tile, K-chunk, and cache policy for ``(tier, block_size)``."""
    div128 = block_size % 128 == 0
    if tier == 16:
        cfg = (
            (16, 32, 1, 4, block_size, 1, 0)
            if block_size in (128, 256)
            else (16, 64, 1, 4, 64, 2, 0)
        )
    elif tier == 32:
        cfg = (
            (32, 32, 2, 4, 256, 1, 0)
            if block_size == 256
            else ((32, 64, 2, 8, 128, 2, 0) if block_size == 128 else (32, 64, 2, 4, 64, 2, 0))
        )
    elif tier == 64:
        cfg = (64, 64, 4, 8, 128 if div128 else 64, 2, 0)
    elif tier == 128:
        cfg = (128, 64, 4, 8, 128 if div128 else 64, 2, 0 if div128 else 1)
    elif tier == 256:
        cfg = (256, 64, 4, 8, 64, 2, 1)
    elif tier == 512:
        cfg = (512, 128, 16, 32, 64, 2, 1)
    else:
        return None
    block_m, block_n, warps_m, num_warps, block_k, b_threads_m, decode_pos = cfg
    return Rdna4MoeGluonW8A8Schedule(
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps=num_warps,
        block_k=block_k,
        b_threads_m=b_threads_m,
        decode_pos=decode_pos,
        evict_b=True,
    )


def select_trellis_gluon_w8a8_schedule(  # noqa: PLR0913 - mirrors MoE prefill eligibility inputs
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
    bucket_block_m: int | None = None,
    stream_bytes: int | None = None,
) -> Rdna4MoeGluonW8A8Schedule | None:
    """Select the fused RDNA4 Gluon LDS W8A8 MoE WMMA schedule when eligible."""
    num_pairs = chunk_rows * top_k
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or block_size <= 0
        or block_size > MAX_BLOCK_SIZE
        or block_size % 64 != 0
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
        or num_slots <= 0
        or chunk_rows <= 0
        or top_k <= 0
        or num_pairs * in_features >= 2**31
        or num_pairs * out_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    if variable_rows:
        min_stored, _ = stored_bytes_bounds(block_size)
        min_bytes = out_features * blocks_per_row * min_stored
        if stream_bytes is not None and (stream_bytes < min_bytes or stream_bytes >= 2**33):
            return None
    elif (
        bytes_per_block <= 0
        or bytes_per_block % 4 != 0
        or out_features * blocks_per_row * bytes_per_block >= 2**31
    ):
        return None
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(num_pairs, max(1, eff_slots))
    if avg_m > RDNA4_MOE_GLUON_W8A8_MAX_AVG_M:
        return None

    if bucket_block_m is not None:
        return _resolve_gluon_w8a8_tier(bucket_block_m, block_size)
    tier = (
        16
        if avg_m <= 16
        else (
            32
            if avg_m <= 32
            else (64 if avg_m <= 64 else (128 if avg_m <= 128 else (256 if avg_m <= 256 else 512)))
        )
    )
    return _resolve_gluon_w8a8_tier(tier, block_size)


def select_trellis_gluon_prefill_pair(  # noqa: PLR0913 - pairs up/down prefill eligibility
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    fallback_block_m: int,
    hidden_size: int,
    intermediate_size: int,
    up_gate_out: int,
    up_block_size: int,
    down_block_size: int,
    up_bytes_per_block: int,
    down_bytes_per_block: int,
    up_variable_rows: bool,
    down_variable_rows: bool,
    up_eligible: bool = True,
    down_eligible: bool = True,
    up_stream_bytes: int | None = None,
    down_stream_bytes: int | None = None,
) -> Rdna4MoeGluonPrefillPlan:
    """Resolve aligned RDNA4 Gluon W8A8 schedules and bucket tile height for one chunk."""
    up_gluon = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=up_gate_out,
            in_features=hidden_size,
            block_size=up_block_size,
            bytes_per_block=up_bytes_per_block,
            variable_rows=up_variable_rows,
            stream_bytes=up_stream_bytes,
        )
        if up_eligible
        else None
    )
    dn_gluon = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=hidden_size,
            in_features=intermediate_size,
            block_size=down_block_size,
            bytes_per_block=down_bytes_per_block,
            variable_rows=down_variable_rows,
            stream_bytes=down_stream_bytes,
        )
        if down_eligible
        else None
    )
    if up_gluon is not None and dn_gluon is not None:
        return Rdna4MoeGluonPrefillPlan(
            bucket_block_m=up_gluon.block_m,
            up_schedule=up_gluon,
            down_schedule=dn_gluon,
        )
    up_aligned = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=up_gate_out,
            in_features=hidden_size,
            block_size=up_block_size,
            bytes_per_block=up_bytes_per_block,
            variable_rows=up_variable_rows,
            bucket_block_m=fallback_block_m,
            stream_bytes=up_stream_bytes,
        )
        if up_gluon is not None
        else None
    )
    dn_aligned = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=hidden_size,
            in_features=intermediate_size,
            block_size=down_block_size,
            bytes_per_block=down_bytes_per_block,
            variable_rows=down_variable_rows,
            bucket_block_m=fallback_block_m,
            stream_bytes=down_stream_bytes,
        )
        if dn_gluon is not None
        else None
    )
    return Rdna4MoeGluonPrefillPlan(
        bucket_block_m=fallback_block_m,
        up_schedule=up_aligned,
        down_schedule=dn_aligned,
    )


__all__ = [
    "RDNA4_INT8_PREFILL_MID_MAX_AVG_M",
    "RDNA4_INT8_PREFILL_SPARSE_MAX_AVG_M",
    "RDNA4_MOE_GLUON_W8A8_MAX_AVG_M",
    "RDNA4_MOE_INT8_GEMV_MAX_AVG_M",
    "RDNA4_MOE_INT8_GEMV_SPARSE_MAX_AVG_M",
    "Rdna4MoeGluonPrefillPlan",
    "Rdna4MoeGluonW8A8Schedule",
    "Rdna4MoeInt8GemvSchedule",
    "select_int8_launch_schedule",
    "select_int8_prefill_schedule",
    "select_trellis_gluon_prefill_pair",
    "select_trellis_gluon_w8a8_schedule",
    "select_trellis_int8_gemv_schedule",
    "select_trellis_schedule",
]

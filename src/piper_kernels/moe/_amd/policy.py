"""AMD HIP MoE launch schedules for ConvRot INT8 and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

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
RDNA4_MOE_GLUON_W8A8_MAX_AVG_M = 192


@dataclass(frozen=True, slots=True)
class Rdna4MoeFp16GemvSchedule:
    """Resolved RDNA4 FP16x2 continuous A16 MoE GEMV configuration."""

    block_m: int
    block_n: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class Rdna4MoeGluonW8A8Schedule:
    """Resolved RDNA4 1-stage Gluon LDS W8A8 WMMA MoE grouped GEMM configuration."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int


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


def select_trellis_fp16_gemv_schedule(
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
) -> Rdna4MoeFp16GemvSchedule | None:
    """Select the fused RDNA4 FP16x2 A16 MoE GEMV schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or logical_dtype not in (torch.float16, torch.bfloat16)
        or out_features <= 0
        or in_features <= 0
        or block_size < 16
        or block_size % 4 != 0
        or in_features % block_size != 0
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
    ):
        return None
    if not batched:
        block_m = 1
    elif num_pairs * 2 <= 3 * max(1, expected_slots):
        block_m = TRELLIS_GEMV_GFX120X_SPARSE_BLOCK_M
    else:
        block_m = TRELLIS_GEMV_BATCH_BLOCK_M
    block_n = 1 if (variable_rows or out_features <= 1) else 2
    return Rdna4MoeFp16GemvSchedule(
        block_m=block_m,
        block_n=block_n,
        num_warps=1,
    )


_GLUON_W8A8_TIERS: dict[int, Rdna4MoeGluonW8A8Schedule] = {
    16: Rdna4MoeGluonW8A8Schedule(block_m=16, block_n=64, warps_m=1, num_warps=4),
    32: Rdna4MoeGluonW8A8Schedule(block_m=32, block_n=64, warps_m=2, num_warps=4),
    64: Rdna4MoeGluonW8A8Schedule(block_m=64, block_n=128, warps_m=2, num_warps=8),
    128: Rdna4MoeGluonW8A8Schedule(block_m=128, block_n=128, warps_m=4, num_warps=8),
}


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
) -> Rdna4MoeGluonW8A8Schedule | None:
    """Select the fused RDNA4 Gluon LDS W8A8 MoE WMMA schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or variable_rows
        or block_size <= 0
        or block_size % 64 != 0
        or bytes_per_block <= 0
        or bytes_per_block % 4 != 0
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
        or num_slots <= 0
        or chunk_rows <= 0
        or top_k <= 0
    ):
        return None
    blocks_per_row = in_features // block_size
    num_pairs = chunk_rows * top_k
    if (
        out_features * blocks_per_row * bytes_per_block >= 2**31
        or num_pairs * in_features >= 2**31
        or num_pairs * out_features >= 2**31
    ):
        return None
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(num_pairs, max(1, eff_slots))
    if avg_m > RDNA4_MOE_GLUON_W8A8_MAX_AVG_M:
        return None

    if bucket_block_m is not None:
        return _GLUON_W8A8_TIERS.get(bucket_block_m)
    tier = 16 if avg_m <= 16 else (32 if avg_m <= 32 else (64 if avg_m <= 64 else 128))
    return _GLUON_W8A8_TIERS[tier]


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
    "Rdna4MoeFp16GemvSchedule",
    "Rdna4MoeGluonPrefillPlan",
    "Rdna4MoeGluonW8A8Schedule",
    "select_int8_launch_schedule",
    "select_int8_prefill_schedule",
    "select_trellis_fp16_gemv_schedule",
    "select_trellis_gluon_prefill_pair",
    "select_trellis_gluon_w8a8_schedule",
    "select_trellis_schedule",
]

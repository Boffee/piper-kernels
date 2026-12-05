"""AMD HIP MoE launch schedules for ConvRot INT8 and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES, stored_bytes_bounds

from .._schedule import (
    BATCH_BLOCK_M,
    TRELLIS_GEMV_BATCH_BLOCK_M,
    Int8GemvPlan,
    Int8GemvSchedule,
    Int8LaunchSchedule,
    Int8PrefillSchedule,
    cdiv,
)

RDNA4_INT8_PREFILL_SPARSE_MAX_AVG_M = 64
RDNA4_INT8_PREFILL_MID_MAX_AVG_M = 144
_RDNA4_MOE_UNBATCHED_MAX_ROWS = 2
RDNA4_MOE_RAW_INT8_GEMV_MAX_ROWS = 4
_RDNA4_MOE_RAW_INT8_FUSED_DOWN_MAX_PAIR_RATIO_DENOM = 4
RDNA4_MOE_INT8_GEMV_SPARSE_MAX_AVG_M = 3
RDNA4_MOE_INT8_GEMV_MAX_AVG_M = 8
RDNA4_MOE_GLUON_W8A8_MAX_AVG_M = 512


def _use_rdna4_moe_unbatched(
    *,
    batched: bool,
    chunk_rows: int,
    num_pairs: int,
    expected_slots: int,
) -> bool:
    """Return True when sparse RDNA4 decode skips token bucketing (M=1 or sparse M=2)."""
    return (not batched) or (
        chunk_rows <= _RDNA4_MOE_UNBATCHED_MAX_ROWS and num_pairs <= max(1, expected_slots)
    )


def _use_rdna4_int8_fused_down(
    *,
    chunk_rows: int,
    num_pairs: int,
    expected_slots: int,
) -> bool:
    """Return True when RDNA4 ConvRot INT8 decode uses fused ``down_proj`` + weighted reduce."""
    return (chunk_rows == 1) or (
        num_pairs * _RDNA4_MOE_RAW_INT8_FUSED_DOWN_MAX_PAIR_RATIO_DENOM <= max(1, expected_slots)
    )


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


def select_int8_launch_schedule(_target: AcceleratorTarget) -> Int8LaunchSchedule:
    """Resolve RDNA4 ConvRot INT8 MoE K-tiling and LDS-only fence options."""
    return Int8LaunchSchedule(block_k=256, num_stages=2, lds_only_fences=True)


def select_int8_prefill_schedule(
    _target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillSchedule:
    """Resolve RDNA4 ConvRot INT8 MoE grouped prefill schedule."""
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


@dataclass(frozen=True, slots=True)
class Rdna4MoeInt8DecodePlan:
    """Resolved paired RDNA4 Trellis INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV decode plan."""

    batched: bool
    up_schedule: Rdna4MoeInt8GemvSchedule
    down_schedule: Rdna4MoeInt8GemvSchedule
    use_fused_down: bool = False

    @property
    def bucket_block_m(self) -> int:
        """Bucket tile row height shared by token bucketing and both GEMV projections."""
        return (
            max(self.up_schedule.block_m, self.down_schedule.block_m)
            if self.batched
            else BATCH_BLOCK_M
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
) -> Rdna4MoeInt8GemvSchedule | None:
    """Select the fused RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or block_size not in VALID_BLOCK_SIZES
        or in_features % block_size != 0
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
    block_n = 1
    num_warps = 1
    # Keep 3-tier variable-row kernels compact so the HSACO fits inside RDNA4's 32 KB I-cache.
    unroll_k = 1
    return Rdna4MoeInt8GemvSchedule(
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        unroll_k=unroll_k,
    )


def select_trellis_int8_decode_plan(  # noqa: PLR0913 - pairs up/down decode eligibility
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
    up_block_size: int,
    down_block_size: int,
    chunk_rows: int = 1,
    up_aligned: bool = True,
    down_aligned: bool = True,
) -> Rdna4MoeInt8DecodePlan | None:
    """Select the paired RDNA4 Trellis INT8 ``v_dot4_i32_i8`` GEMV decode plan when eligible."""
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES) or not (up_aligned and down_aligned):
        return None
    eff_batched = not _use_rdna4_moe_unbatched(
        batched=batched,
        chunk_rows=chunk_rows,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
    )
    use_fused_down = (not eff_batched) or (num_pairs <= max(1, expected_slots))
    up_sched = select_trellis_int8_gemv_schedule(
        target,
        batched=eff_batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=gate_up_out,
        in_features=hidden_size,
        block_size=up_block_size,
    )
    down_sched = select_trellis_int8_gemv_schedule(
        target,
        batched=eff_batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=hidden_size,
        in_features=intermediate_size,
        block_size=down_block_size,
    )
    if up_sched is None or down_sched is None:
        return None
    return Rdna4MoeInt8DecodePlan(
        batched=eff_batched,
        up_schedule=up_sched,
        down_schedule=down_sched,
        use_fused_down=use_fused_down,
    )


def _select_rdna4_int8_gemv_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    chunk_rows: int,
    logical_dtype: torch.dtype,
    out_features: int,
    in_features: int,
    is_down: bool,
    use_fused_down: bool,
) -> Int8GemvSchedule | None:
    """Select the RDNA4 wave32 ``v_dot4_i32_i8`` ConvRot INT8 MoE GEMV schedule when eligible."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or in_features % 4 != 0
        or (batched and chunk_rows > RDNA4_MOE_RAW_INT8_GEMV_MAX_ROWS)
    ):
        return None
    block_m = RDNA4_MOE_RAW_INT8_GEMV_MAX_ROWS if batched else 1
    warps_n = 4
    rows_per_warp = 2 if (is_down and use_fused_down and out_features >= 2 * warps_n) else 1
    return Int8GemvSchedule(block_m=block_m, warps_n=warps_n, rows_per_warp=rows_per_warp)


def select_rdna4_int8_decode_plan(
    target: AcceleratorTarget,
    *,
    regime: str,
    chunk_rows: int,
    num_pairs: int,
    num_slots: int,
    active_slots_hint: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
) -> Int8GemvPlan | None:
    """Select the paired RDNA4 ConvRot INT8 ``v_dot4_i32_i8`` MoE GEMV decode plan when eligible."""
    if regime == "prefill" or not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return None
    expected_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    eff_batched = not _use_rdna4_moe_unbatched(
        batched=(regime == "batched"),
        chunk_rows=chunk_rows,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
    )
    use_fused_down = _use_rdna4_int8_fused_down(
        chunk_rows=chunk_rows,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
    )
    up_sched = _select_rdna4_int8_gemv_schedule(
        target,
        batched=eff_batched,
        chunk_rows=chunk_rows,
        logical_dtype=logical_dtype,
        out_features=gate_up_out,
        in_features=hidden_size,
        is_down=False,
        use_fused_down=False,
    )
    dn_sched = _select_rdna4_int8_gemv_schedule(
        target,
        batched=eff_batched,
        chunk_rows=chunk_rows,
        logical_dtype=logical_dtype,
        out_features=hidden_size,
        in_features=intermediate_size,
        is_down=True,
        use_fused_down=use_fused_down,
    )
    if up_sched is None or dn_sched is None:
        return None
    return Int8GemvPlan(
        batched=eff_batched,
        up_schedule=up_sched,
        down_schedule=dn_sched,
        use_fused_down=use_fused_down,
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


def select_trellis_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> Rdna4MoeGluonW8A8Schedule | None:
    """Select the fused RDNA4 Gluon LDS W8A8 MoE WMMA schedule when eligible."""
    num_pairs = chunk_rows * top_k
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or block_size not in (64, 128, 256)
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
    _, max_stored = stored_bytes_bounds(block_size)
    if out_features * max_stored >= 2**31 or out_features * blocks_per_row * max_stored >= 2**33:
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
    gate_up_out: int,
    up_block_size: int,
    down_block_size: int,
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
            out_features=gate_up_out,
            in_features=hidden_size,
            block_size=up_block_size,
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
            out_features=gate_up_out,
            in_features=hidden_size,
            block_size=up_block_size,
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
    "RDNA4_MOE_INT8_GEMV_MAX_AVG_M",
    "RDNA4_MOE_INT8_GEMV_SPARSE_MAX_AVG_M",
    "RDNA4_MOE_RAW_INT8_GEMV_MAX_ROWS",
    "Rdna4MoeGluonPrefillPlan",
    "Rdna4MoeGluonW8A8Schedule",
    "Rdna4MoeInt8DecodePlan",
    "Rdna4MoeInt8GemvSchedule",
    "select_int8_launch_schedule",
    "select_int8_prefill_schedule",
    "select_rdna4_int8_decode_plan",
    "select_trellis_gluon_prefill_pair",
    "select_trellis_gluon_w8a8_schedule",
    "select_trellis_int8_decode_plan",
    "select_trellis_int8_gemv_schedule",
]

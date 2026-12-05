"""NVIDIA MoE launch schedules for ConvRot INT8 and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from .._schedule import (
    BATCH_BLOCK_M,
    BATCH_MAX_ROWS,
    BUCKET_MAX_PAIRS,
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_SPARSE_BLOCK_M,
    TRELLIS_LARGE_SCRATCH_BYTES,
    TRELLIS_SCRATCH_BYTES,
    Int8GemvSchedule,
    Int8PrefillSchedule,
    cdiv,
)

NVIDIA_INT8_PREFILL_SPARSE_MAX_AVG_M = 16
NVIDIA_INT8_PREFILL_MID_MAX_AVG_M = 32
NVIDIA_MOE_RAW_INT8_GEMV_MAX_AVG_M = 8
NVIDIA_MOE_RAW_INT8_GEMV_BLOCK_M = 8


def select_int8_prefill_schedule(
    _target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillSchedule:
    """Resolve NVIDIA SM80+ ConvRot INT8 MoE grouped prefill schedule."""
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(chunk_rows * top_k, max(1, eff_slots))
    if avg_m <= NVIDIA_INT8_PREFILL_SPARSE_MAX_AVG_M:
        return Int8PrefillSchedule(
            block_m=16,
            block_n=64,
            block_k=128,
            num_warps=4,
            num_stages=3,
        )
    if avg_m <= NVIDIA_INT8_PREFILL_MID_MAX_AVG_M:
        return Int8PrefillSchedule(
            block_m=32,
            block_n=64,
            block_k=128,
            num_warps=4,
            num_stages=3,
        )
    return Int8PrefillSchedule(
        block_m=64,
        block_n=128,
        block_k=128,
        num_warps=8,
        num_stages=3,
    )


def select_nvidia_int8_gemv_schedule(
    target: AcceleratorTarget,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    top_k: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    out_features: int,
    in_features: int,
) -> Int8GemvSchedule | None:
    """Select SM80+ zero-SMEM Gluon ``dp4a`` ConvRot INT8 MoE GEMV schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or in_features % 4 != 0
        or rows <= 0
        or chunk_rows <= 0
        or top_k <= 0
    ):
        return None
    if regime == "m1":
        return Int8GemvSchedule(block_m=1, warps_n=4)
    if regime == "prefill" and chunk_rows != rows:
        return None
    num_pairs = chunk_rows * top_k
    if num_pairs > BUCKET_MAX_PAIRS:
        return None
    if cdiv(num_pairs, max(1, expected_slots)) > NVIDIA_MOE_RAW_INT8_GEMV_MAX_AVG_M:
        return None
    return Int8GemvSchedule(block_m=NVIDIA_MOE_RAW_INT8_GEMV_BLOCK_M, warps_n=4)


_SM12X_W8A8_GEMV_BLOCK_SIZES = (64, 128, 256)
_SM12X_W8A8_GEMV_BLOCK_K = 128


@dataclass(frozen=True, slots=True)
class NvidiaMoeW8A8GemvSchedule:
    """Resolved NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV configuration."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    maxnreg: int | None = None

    @property
    def block_n(self) -> int:
        """Number of output rows computed by one CTA."""
        return self.rows_per_warp * self.num_warps


def select_trellis_w8a8_gemv_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    out_features: int,
    in_features: int,
    block_size: int,
) -> NvidiaMoeW8A8GemvSchedule | None:
    """Select the fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or block_size not in _SM12X_W8A8_GEMV_BLOCK_SIZES
        or in_features % block_size != 0
    ):
        return None
    blocks_per_row = in_features // block_size
    _, max_width = stored_bytes_bounds(block_size)
    # Keep per-slot row_offsets (int32) and per-slot word offsets (< 2^31 words) in bounds.
    if out_features * max_width >= 2**31 or out_features * blocks_per_row * max_width >= 2**33:
        return None
    is_consumer_sm8x = target.is_cuda_capability(8) and not target.is_cuda_capability(8, 0)
    if not batched:
        block_m = 1
        # Consumer SM8x (SM86/SM87/SM89) caps at 16 CTAs/SM (vs 32 on SM80 and 24 on SM12x);
        # 2 warps/CTA doubles warp occupancy (32 vs 16 warps/SM) and eliminates ptxas spills.
        num_warps = 2 if is_consumer_sm8x else 1
        rows_per_warp = 4
    else:
        block_m = (
            TRELLIS_GEMV_SPARSE_BLOCK_M
            if num_pairs < max(1, expected_slots)
            else TRELLIS_GEMV_BATCH_BLOCK_M
        )
        # Single-warp sparse bs=256 CTAs unlock the zero-SMEM 2-stage whole-block pipeline
        # (wpb <= 32) on SM80/SM12x while keeping dense bm=4 at 4 warps.
        use_single_warp_batched = (
            not is_consumer_sm8x and block_size == 256 and block_m == TRELLIS_GEMV_SPARSE_BLOCK_M
        )
        num_warps = 1 if use_single_warp_batched else 4
        rows_per_warp = 4
    maxnreg = 96 if (target.is_sm12x and num_warps == 1 and block_size == 256) else None
    return NvidiaMoeW8A8GemvSchedule(
        block_m=block_m,
        block_k=_SM12X_W8A8_GEMV_BLOCK_K,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        maxnreg=maxnreg,
    )


def _max_batched_pairs_for_block_size(block_size: int, expected_slots: int) -> int:
    slots = max(1, expected_slots)
    return slots if block_size == 128 else 2 * slots


def use_trellis_w8a8_batched_decode(
    *,
    rows: int,
    top_k: int,
    expected_slots: int,
    up_block_size: int,
    down_block_size: int,
) -> bool:
    """Return True when SM80+ Trellis should use bucketed ``dp4a`` W8A8 GEMV over Gluon prefill."""
    num_pairs = rows * top_k
    if rows <= 1 or num_pairs > BUCKET_MAX_PAIRS:
        return False
    if rows <= BATCH_MAX_ROWS:
        return True
    max_pairs = min(
        _max_batched_pairs_for_block_size(up_block_size, expected_slots),
        _max_batched_pairs_for_block_size(down_block_size, expected_slots),
    )
    return num_pairs <= max_pairs


@dataclass(frozen=True, slots=True)
class NvidiaMoeW8A8DecodePlan:
    """Resolved paired NVIDIA SM80+ Trellis ``dp4a`` W8A8 MoE GEMV decode plan."""

    batched: bool
    up_schedule: NvidiaMoeW8A8GemvSchedule
    down_schedule: NvidiaMoeW8A8GemvSchedule

    @property
    def bucket_block_m(self) -> int:
        """Bucket tile row height shared by token bucketing and both GEMV projections."""
        return (
            max(self.up_schedule.block_m, self.down_schedule.block_m)
            if self.batched
            else BATCH_BLOCK_M
        )


def select_trellis_w8a8_decode_plan(  # noqa: PLR0913 - pairs up/down decode eligibility
    target: AcceleratorTarget,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    top_k: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
    up_block_size: int,
    down_block_size: int,
    up_aligned: bool = True,
    down_aligned: bool = True,
) -> NvidiaMoeW8A8DecodePlan | None:
    """Select the paired SM80+ Trellis W8A8 ``dp4a`` GEMV decode plan when eligible."""
    if not target.cuda_capability_at_least(8, 0) or not (up_aligned and down_aligned):
        return None
    use_w8a8_decode = regime != "prefill" or (
        chunk_rows == rows
        and use_trellis_w8a8_batched_decode(
            rows=rows,
            top_k=top_k,
            expected_slots=expected_slots,
            up_block_size=up_block_size,
            down_block_size=down_block_size,
        )
    )
    if not use_w8a8_decode:
        return None
    batched = regime != "m1"
    num_pairs = chunk_rows * top_k
    up_sched = select_trellis_w8a8_gemv_schedule(
        target,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=gate_up_out,
        in_features=hidden_size,
        block_size=up_block_size,
    )
    down_sched = select_trellis_w8a8_gemv_schedule(
        target,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=hidden_size,
        in_features=intermediate_size,
        block_size=down_block_size,
    )
    if up_sched is None or down_sched is None:
        return None
    return NvidiaMoeW8A8DecodePlan(
        batched=batched,
        up_schedule=up_sched,
        down_schedule=down_sched,
    )


NVIDIA_MOE_GLUON_W8A8_MAX_AVG_M = 512


@dataclass(frozen=True, slots=True)
class NvidiaMoeGluonW8A8Schedule:
    """Resolved NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` MoE grouped GEMM configuration."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


@dataclass(frozen=True, slots=True)
class NvidiaMoeGluonPrefillPlan:
    """Resolved NVIDIA SM80+ Gluon W8A8 prefill schedules and shared bucket row height."""

    bucket_block_m: int
    up_schedule: NvidiaMoeGluonW8A8Schedule | None
    down_schedule: NvidiaMoeGluonW8A8Schedule | None


def _resolve_nvidia_gluon_w8a8_tier(
    tier: int, block_size: int
) -> NvidiaMoeGluonW8A8Schedule | None:
    block_k = 128 if block_size in (128, 256) else 64
    if tier == 16:
        cfg = (16, 32, 1, 4)
    elif tier == 32:
        cfg = (32, 32, 2, 2)
    elif tier == 64:
        cfg = (64, 64, 4, 2)
    elif tier == 128:
        cfg = (128, 64, 4, 4)
    else:
        return None
    block_m, block_n, warps_m, warps_n = cfg
    return NvidiaMoeGluonW8A8Schedule(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        warps_n=warps_n,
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
) -> NvidiaMoeGluonW8A8Schedule | None:
    """Select the fused SM80+ Gluon SMEM W8A8 ``mma_v2`` MoE schedule when eligible."""
    num_pairs = chunk_rows * top_k
    if (
        not target.cuda_capability_at_least(8, 0)
        or block_size not in _SM12X_W8A8_GEMV_BLOCK_SIZES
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
    if avg_m > NVIDIA_MOE_GLUON_W8A8_MAX_AVG_M:
        return None
    if bucket_block_m is not None:
        return _resolve_nvidia_gluon_w8a8_tier(bucket_block_m, block_size)
    tier = 16 if avg_m <= 16 else (32 if avg_m <= 32 else (64 if avg_m <= 64 else 128))
    return _resolve_nvidia_gluon_w8a8_tier(tier, block_size)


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
) -> NvidiaMoeGluonPrefillPlan:
    """Resolve aligned SM80+ Gluon W8A8 schedules and bucket tile height for one prefill chunk."""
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
        return NvidiaMoeGluonPrefillPlan(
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
    return NvidiaMoeGluonPrefillPlan(
        bucket_block_m=fallback_block_m,
        up_schedule=up_aligned,
        down_schedule=dn_aligned,
    )


def trellis_prefill_scratch_bytes(target: AcceleratorTarget) -> int:
    """Return bounded Trellis MoE prefill INT8 scratch budget matching target cache capacity."""
    return (
        TRELLIS_LARGE_SCRATCH_BYTES if target.is_cuda_capability(12, 0) else TRELLIS_SCRATCH_BYTES
    )

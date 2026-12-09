"""AMD HIP MoE launch schedules for ConvRot INT8 and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES

from .._schedule import (
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_SPARSE_BLOCK_M,
    Int8GemvPlan,
    Int8GemvSchedule,
    Int8PrefillSchedule,
    MoeGemvPlan,
    cdiv,
)

RDNA4_INT8_PREFILL_SPARSE_MAX_AVG_M = 48
_RDNA4_MOE_UNBATCHED_MAX_ROWS = 2
RDNA4_MOE_RAW_INT8_GEMV_MAX_ROWS = 4
_RDNA4_MOE_RAW_INT8_FUSED_DOWN_MAX_PAIR_RATIO_DENOM = 4
RDNA4_MOE_INT8_GEMV_MAX_AVG_M = 8
RDNA4_MOE_GLUON_W8A8_MAX_AVG_M = 512
FUSED_DOWN_COOP_WARPS_K = 4
FUSED_DOWN_COOP_ROWS_PER_CTA = 4
FUSED_UP_SWIGLU_WARPS = 4
_FUSED_DOWN_COOP_MIN_TOP_K = 4
_FUSED_DOWN_COOP_MAX_BLOCKS_PER_ROW = 3
_FUSED_UP_SWIGLU_SUPPORTED_BPR = (4, 8, 12, 16)
_BATCHED_SHORT_SUPPORTED_BPR = (1, 2, 3)
_BATCHED_LDS_SUPPORTED_BPR = (4, 8, 12, 16)
_BATCHED_GENERAL_BLOCK_SIZES = (64, 128, 256)
BATCHED_SHORT_WARPS = 4
BATCHED_SHORT_ROWS_PER_WARP = 4
BATCHED_GENERAL_WARPS = 4
_GFX1201_WAVE_GRID_PERIOD = 2048
_GFX1201_WAVE_GRID_CLIFF_LO = 2033
_GFX1201_COOP_GRID_PAD_CTAS = 4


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
    kind: Literal["1w", "batched_short", "batched_lds", "batched_general"] = "1w"


@dataclass(frozen=True, slots=True)
class Rdna4MoeGluonW8A8Schedule:
    """Resolved RDNA4 Gluon LDS W8A8 WMMA MoE grouped GEMM configuration."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int = 64
    num_stages: int = 1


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
    return Int8PrefillSchedule(
        block_m=128,
        block_n=128,
        block_k=128,
        num_warps=8,
        num_stages=2,
        lds_only_fences=True,
        use_iterative_ilp=True,
    )


type Rdna4MoeInt8DecodePlan = MoeGemvPlan[Rdna4MoeInt8GemvSchedule]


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
    chunk_rows: int = 1,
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
        # Unbatched M=1 stays on 1-warp scalar outer tier dispatch unless fused up/down applies.
        return Rdna4MoeInt8GemvSchedule(
            block_m=1,
            block_n=1,
            num_warps=1,
            unroll_k=1,
            kind="1w",
        )
    block_m = (
        TRELLIS_GEMV_SPARSE_BLOCK_M
        if chunk_rows <= TRELLIS_GEMV_SPARSE_BLOCK_M
        else TRELLIS_GEMV_BATCH_BLOCK_M
    )
    bpr = in_features // block_size
    if block_size == 256 and bpr in _BATCHED_SHORT_SUPPORTED_BPR:
        kind: Literal["1w", "batched_short", "batched_lds", "batched_general"] = "batched_short"
        num_warps = BATCHED_SHORT_WARPS
        block_n = BATCHED_SHORT_WARPS * BATCHED_SHORT_ROWS_PER_WARP
    elif block_size == 256 and bpr in _BATCHED_LDS_SUPPORTED_BPR:
        kind = "batched_lds"
        num_warps = 4 if bpr == 4 else 8
        block_n = num_warps
    elif block_size in _BATCHED_GENERAL_BLOCK_SIZES:
        kind = "batched_general"
        num_warps = BATCHED_GENERAL_WARPS
        block_n = BATCHED_GENERAL_WARPS
    else:
        kind = "1w"
        num_warps = 1
        block_n = 1
    return Rdna4MoeInt8GemvSchedule(
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        unroll_k=1,
        kind=kind,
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
    activation_fn: str = "swiglu",
    up_aligned: bool = True,
    down_aligned: bool = True,
) -> Rdna4MoeInt8DecodePlan | None:
    """Select the paired RDNA4 Trellis INT8 ``v_dot4_i32_i8`` GEMV decode plan when eligible."""
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES) or not (up_aligned and down_aligned):
        return None
    eff_batched = batched
    use_fused_down = not eff_batched
    use_fused_up_swiglu = (not eff_batched) and use_trellis_up_swiglu(
        activation_fn=activation_fn,
        gate_up_out=gate_up_out,
        intermediate_size=intermediate_size,
        block_size=up_block_size,
        hidden_size=hidden_size,
    )
    up_sched = select_trellis_int8_gemv_schedule(
        target,
        batched=eff_batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=gate_up_out,
        in_features=hidden_size,
        block_size=up_block_size,
        chunk_rows=chunk_rows,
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
        chunk_rows=chunk_rows,
    )
    if up_sched is None or down_sched is None:
        return None
    return MoeGemvPlan(
        batched=eff_batched,
        up_schedule=up_sched,
        down_schedule=down_sched,
        use_fused_down=use_fused_down,
        use_fused_up_swiglu=use_fused_up_swiglu,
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
    return MoeGemvPlan(
        batched=eff_batched,
        up_schedule=up_sched,
        down_schedule=dn_sched,
        use_fused_down=use_fused_down,
    )


# (block_size % 128 == 0, tier) -> (block_n, warps_m, num_warps, block_k, num_stages)
_RDNA4_TRELLIS_GLUON_TIERS: dict[tuple[bool, int], tuple[int, int, int, int, int]] = {
    (True, 16): (32, 1, 4, 128, 2),
    (False, 16): (64, 1, 4, 64, 2),
    (True, 32): (32, 2, 4, 128, 2),
    (False, 32): (64, 2, 4, 64, 2),
    (True, 128): (64, 4, 8, 128, 1),
    (False, 128): (64, 4, 8, 64, 2),
    (True, 256): (64, 8, 16, 128, 1),
    (False, 256): (64, 8, 16, 64, 1),
}


def resolve_trellis_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    *,
    avg_m: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> Rdna4MoeGluonW8A8Schedule | None:
    """Resolve RDNA4 Gluon LDS W8A8 MoE tile schedule for ``(avg_m, block_size)``."""
    if (
        not target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        or avg_m > RDNA4_MOE_GLUON_W8A8_MAX_AVG_M
    ):
        return None
    # Pick bucket tile heights above avg_m to absorb routing skew without overflowing into extra
    # weight-decode tiles; trellis_moe_gluon_w8a8_kernel adapts down on partial tiles.
    tier = (
        bucket_block_m
        if bucket_block_m is not None
        else (32 if avg_m <= 24 else (128 if avg_m <= 192 else 256))
    )
    cfg = _RDNA4_TRELLIS_GLUON_TIERS.get((block_size % 128 == 0, tier))
    if cfg is None:
        return None
    block_n, warps_m, num_warps, block_k, num_stages = cfg
    return Rdna4MoeGluonW8A8Schedule(
        block_m=tier,
        block_n=block_n,
        warps_m=warps_m,
        num_warps=num_warps,
        block_k=block_k,
        num_stages=num_stages,
    )


def use_trellis_up_swiglu(
    *,
    activation_fn: str,
    gate_up_out: int,
    intermediate_size: int,
    block_size: int,
    hidden_size: int,
) -> bool:
    """Return True when the 4-warp LDS-cached RDNA4 fused ``up_proj`` + SwiGLU kernel applies.

    Requires ``block_size == 256`` with ``blocks_per_row in (4, 8, 12, 16)``
    (``hidden_size in (1024, 2048, 3072, 4096)``) so ``x_q`` fits in ``1..4 KiB`` LDS,
    block scales bulk-load as ``1..4 x uint32``, and 3-block-ahead weight prefetch
    overlaps cleanly across ``gate -> up`` without draining ``s_wait_loadcnt``.
    """
    return (
        activation_fn == "swiglu"
        and gate_up_out == 2 * intermediate_size
        and intermediate_size > 0
        and block_size == 256
        and hidden_size % 256 == 0
        and (hidden_size // 256) in _FUSED_UP_SWIGLU_SUPPORTED_BPR
    )


def _dodge_gfx1201_wave_cliff(ctas: int, waves_per_cta: int, *, pad_ctas: int) -> int:
    """Pad ``ctas`` past gfx1201's 2048-wave stall cliffs (``[2033..2048] mod 2048``)."""
    waves = ctas * waves_per_cta
    lead = _GFX1201_WAVE_GRID_PERIOD - _GFX1201_WAVE_GRID_CLIFF_LO
    shifted = waves + lead
    if waves >= _GFX1201_WAVE_GRID_CLIFF_LO and (
        shifted % _GFX1201_WAVE_GRID_PERIOD < lead + pad_ctas * waves_per_cta
    ):
        cliff_waves = (shifted // _GFX1201_WAVE_GRID_PERIOD) * _GFX1201_WAVE_GRID_PERIOD
        return cdiv(cliff_waves, waves_per_cta) + pad_ctas
    return ctas


def resolve_trellis_batched_grid_n(
    out_features: int,
    block_n: int,
    grid_tiles: int,
    num_warps: int,
) -> int:
    """Resolve batched multi-warp ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    raw = cdiv(out_features, block_n)
    tile_waves = max(1, grid_tiles) * num_warps
    cand = _dodge_gfx1201_wave_cliff(raw, tile_waves, pad_ctas=max(1, cdiv(16, tile_waves)))
    return _dodge_gfx1201_wave_cliff(cand, num_warps, pad_ctas=_GFX1201_COOP_GRID_PAD_CTAS)


def resolve_trellis_up_swiglu_grid_n(inter_size: int, num_pairs: int) -> int:
    """Resolve 4-warp fused ``up_proj`` ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    raw = cdiv(inter_size, FUSED_UP_SWIGLU_WARPS)
    pair_waves = max(1, num_pairs) * FUSED_UP_SWIGLU_WARPS
    cand = _dodge_gfx1201_wave_cliff(raw, pair_waves, pad_ctas=max(1, cdiv(16, pair_waves)))
    return _dodge_gfx1201_wave_cliff(
        cand, FUSED_UP_SWIGLU_WARPS, pad_ctas=_GFX1201_COOP_GRID_PAD_CTAS
    )


def use_trellis_down_fused_coop(
    *,
    top_k: int,
    block_size: int,
    blocks_per_row: int,
) -> bool:
    """Return True when cooperative 4-warp x 4-row ``down_fused`` beats the 1-warp kernel.

    Sharing ``x_q`` and expert metadata across 4 output rows hits full 32 waves/CU occupancy
    (bypassing RDNA4's 16-CTA/CU cap on 1-warp CTAs) and handles ``top_k % 4 in (1, 2)``
    cooperatively at runtime. Short-K ``bs=256`` shapes (``blocks_per_row in 1..3``, i.e.
    ``K in (256, 512, 768)``) with ``top_k >= 4`` benefit strongly, while ``top_k < 4``,
    ``bs in (64, 128)``, and longer ``K >= 1024`` stay on the 1-warp 3-tier kernel.
    """
    return (
        block_size == 256
        and top_k >= _FUSED_DOWN_COOP_MIN_TOP_K
        and 1 <= blocks_per_row <= _FUSED_DOWN_COOP_MAX_BLOCKS_PER_ROW
    )


def resolve_trellis_down_fused_coop_grid_n(out_features: int) -> int:
    """Resolve cooperative 4-warp x 4-row ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    raw = cdiv(out_features, FUSED_DOWN_COOP_ROWS_PER_CTA)
    return _dodge_gfx1201_wave_cliff(
        raw, FUSED_DOWN_COOP_WARPS_K, pad_ctas=_GFX1201_COOP_GRID_PAD_CTAS
    )


__all__ = [
    "BATCHED_GENERAL_WARPS",
    "BATCHED_SHORT_ROWS_PER_WARP",
    "BATCHED_SHORT_WARPS",
    "FUSED_DOWN_COOP_ROWS_PER_CTA",
    "FUSED_DOWN_COOP_WARPS_K",
    "FUSED_UP_SWIGLU_WARPS",
    "RDNA4_INT8_PREFILL_SPARSE_MAX_AVG_M",
    "RDNA4_MOE_GLUON_W8A8_MAX_AVG_M",
    "RDNA4_MOE_INT8_GEMV_MAX_AVG_M",
    "RDNA4_MOE_RAW_INT8_GEMV_MAX_ROWS",
    "Rdna4MoeGluonW8A8Schedule",
    "Rdna4MoeInt8DecodePlan",
    "Rdna4MoeInt8GemvSchedule",
    "resolve_trellis_batched_grid_n",
    "resolve_trellis_down_fused_coop_grid_n",
    "resolve_trellis_gluon_w8a8_schedule",
    "resolve_trellis_up_swiglu_grid_n",
    "select_int8_prefill_schedule",
    "select_rdna4_int8_decode_plan",
    "select_trellis_int8_decode_plan",
    "select_trellis_int8_gemv_schedule",
    "use_trellis_down_fused_coop",
    "use_trellis_up_swiglu",
]

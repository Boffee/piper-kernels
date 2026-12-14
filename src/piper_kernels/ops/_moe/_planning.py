"""Shared Triton-free, torch-free MoE planning helpers bridging ``_tuning`` to ``contracts``."""

from __future__ import annotations

from ._tuning import (
    EpilogueConfig,
    Int8PrefillTuning,
    match_int8_prefill_config,
)
from .contracts import (
    EpiloguePlan,
    Int8PrefillInputs,
    Int8PrefillPlan,
    cdiv,
    effective_active_slots,
    select_prefill_block_m,
)


def resolve_epilogue_plan(cfg: EpilogueConfig | None, *, default: EpiloguePlan) -> EpiloguePlan:
    """Convert an optional tuning ``EpilogueConfig`` into a contract ``EpiloguePlan``."""
    if cfg is None:
        return default
    return EpiloguePlan(
        weighted_reduce_prefill_warps=cfg.weighted_reduce_prefill_warps,
        activate_prefill_narrow_warps=cfg.activate_prefill_narrow_warps,
    )


def default_int8_prefill_plan(
    *, chunk_rows: int, top_k: int, num_slots: int, active_slots_hint: int
) -> Int8PrefillPlan:
    """Return the portable baseline ConvRot INT8 MoE grouped prefill schedule."""
    bm = select_prefill_block_m(
        chunk_rows, top_k, num_slots, active_slots_hint, sparse_m=16, dense_m=64
    )
    return Int8PrefillPlan(16, 64, 64, 4, 1) if bm == 16 else Int8PrefillPlan(64, 128, 64, 8, 1)


def resolve_int8_prefill_plan(
    inp: Int8PrefillInputs, tuning: Int8PrefillTuning | None
) -> Int8PrefillPlan:
    """Resolve ConvRot INT8 MoE grouped prefill tiling from ``tuning`` or portable fallback."""
    if tuning is None:
        return default_int8_prefill_plan(
            chunk_rows=inp.chunk_rows,
            top_k=inp.top_k,
            num_slots=inp.num_slots,
            active_slots_hint=inp.active_slots_hint,
        )
    avg_m = cdiv(
        inp.chunk_rows * inp.top_k,
        max(1, effective_active_slots(inp.num_slots, inp.active_slots_hint)),
    )
    cfg = match_int8_prefill_config(tuning, avg_m=avg_m)
    return Int8PrefillPlan(
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        block_k=cfg.block_k,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        lds_only_fences=cfg.lds_only_fences,
        use_iterative_ilp=cfg.use_iterative_ilp,
    )


__all__ = [
    "default_int8_prefill_plan",
    "resolve_epilogue_plan",
    "resolve_int8_prefill_plan",
]

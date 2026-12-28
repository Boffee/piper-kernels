"""Shared Triton-free, torch-free MoE planning helpers bridging V2 ``_tuning`` to ``contracts``."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from piper_kernels._triton.targets import resolve_multiprocessor_count
from piper_kernels._tuning import (
    DispatchThreshold,
    TileConfig,
    WarpTileConfig,
    WaveSchedule,
    select_paired_tiles,
)

from .contracts import (
    Int8GemvPlan,
    Int8GemvTilePlan,
    Int8MoEPlan,
    Int8MoEPlanInputs,
    Int8PrefillInputs,
    Int8PrefillPlan,
    TrellisGluonLaunchFn,
    TrellisGluonPrefillInputs,
    TrellisGluonPrefillPlan,
    TrellisGluonProjPlan,
    cdiv,
    effective_active_slots,
    expected_skewed_m_tiles,
    is_trellis_gluon_proj_eligible,
    resolve_quantized_moe_regime,
    select_prefill_block_m,
)

# Skip single-CTA expert bucketing (and fuse down_proj+reduce directly per token) until
# expected cross-token duplicate slot hits C(M, 2) * top_k^2 / slots >= 4.
_MIN_BUCKET_DUPLICATE_HITS = 4


def _default_int8_prefill_plan(
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    lds_only_fences: bool = False,
    use_iterative_ilp: bool = False,
) -> Int8PrefillPlan:
    """Return the portable baseline ConvRot INT8 MoE grouped prefill schedule."""
    bm = select_prefill_block_m(
        chunk_rows, top_k, num_slots, active_slots_hint, sparse_m=16, dense_m=64
    )
    return (
        Int8PrefillPlan(
            16, 64, 64, 4, 1, lds_only_fences=lds_only_fences, use_iterative_ilp=use_iterative_ilp
        )
        if bm == 16
        else Int8PrefillPlan(
            64, 128, 64, 8, 1, lds_only_fences=lds_only_fences, use_iterative_ilp=use_iterative_ilp
        )
    )


def resolve_int8_prefill_plan(
    inp: Int8PrefillInputs,
    schedule: WaveSchedule[TileConfig] | None,
    *,
    lds_only_fences: bool = False,
    use_iterative_ilp: bool = False,
) -> Int8PrefillPlan:
    """Resolve ConvRot INT8 MoE grouped prefill tiling from V2 ``WaveSchedule`` or fallback."""
    if schedule is None or not schedule.tiles:
        return _default_int8_prefill_plan(
            chunk_rows=inp.chunk_rows,
            top_k=inp.top_k,
            num_slots=inp.num_slots,
            active_slots_hint=inp.active_slots_hint,
            lds_only_fences=lds_only_fences,
            use_iterative_ilp=use_iterative_ilp,
        )
    num_pairs = max(1, inp.chunk_rows * inp.top_k)
    eff_slots = max(1, effective_active_slots(inp.num_slots, inp.active_slots_hint))
    active_slots = max(1, min(num_pairs, eff_slots))
    mps = resolve_multiprocessor_count(inp.target, inp.num_sms)
    _, tile, _ = select_paired_tiles(
        schedule,
        m_tiles_for_bm=lambda bm: expected_skewed_m_tiles(num_pairs, active_slots, bm),
        up_shape=(inp.gate_up_out, inp.hidden_size),
        down_shape=(inp.hidden_size, inp.intermediate_size),
        num_multiprocessors=mps,
        shared_tile=True,
    )
    assert tile is not None
    return Int8PrefillPlan(
        block_m=tile.block_m,
        block_n=tile.block_n,
        block_k=tile.block_k,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
        lds_only_fences=lds_only_fences,
        use_iterative_ilp=use_iterative_ilp,
    )


def plan_trellis_gemm_tiles(
    schedule: WaveSchedule[WarpTileConfig],
    inp: TrellisGluonPrefillInputs,
    *,
    max_avg_m: DispatchThreshold,
) -> tuple[int, WarpTileConfig | None, WarpTileConfig | None]:
    """Select K-weighted paired up/down Trellis grouped GEMM tiles sharing ``bucket_block_m``."""
    num_pairs = inp.chunk_rows * inp.top_k
    eff_slots = max(1, effective_active_slots(inp.num_slots, inp.active_slots_hint))
    up_ok = is_trellis_gluon_proj_eligible(inp, is_down=False)
    dn_ok = is_trellis_gluon_proj_eligible(inp, is_down=True)
    if not max_avg_m.allows(cdiv(num_pairs, eff_slots), min_value=0) or not (up_ok or dn_ok):
        return inp.fallback_block_m, None, None
    active_slots = max(1, min(max(1, num_pairs), eff_slots))
    mps = resolve_multiprocessor_count(inp.target, inp.num_sms)
    return select_paired_tiles(
        schedule,
        m_tiles_for_bm=lambda bm: expected_skewed_m_tiles(max(1, num_pairs), active_slots, bm),
        up_shape=(inp.gate_up_out, inp.hidden_size),
        down_shape=(inp.hidden_size, inp.intermediate_size),
        num_multiprocessors=mps,
        up_eligible=up_ok,
        down_eligible=dn_ok,
        fallback_block_m=inp.fallback_block_m,
    )


def build_trellis_gluon_prefill_plan[SpecT](
    bucket_bm: int,
    up_spec: SpecT | None,
    dn_spec: SpecT | None,
    *,
    shape_of: Callable[[SpecT], tuple[int, int]],
    launch_fn: Callable[..., None],
) -> TrellisGluonPrefillPlan:
    """Wrap vendor Gluon launch specs into a paired ``TrellisGluonPrefillPlan``."""

    def _wrap(spec: SpecT | None) -> TrellisGluonProjPlan | None:
        if spec is None:
            return None
        bm, bn = shape_of(spec)
        bound: TrellisGluonLaunchFn = partial(launch_fn, spec=spec)
        return TrellisGluonProjPlan(bm, bn, bound)

    return TrellisGluonPrefillPlan(
        bucket_block_m=bucket_bm, up_plan=_wrap(up_spec), down_plan=_wrap(dn_spec)
    )


def _select_int8_gemv_tile(
    *,
    int8_gemv: WarpTileConfig,
    int8_down_fused: WarpTileConfig,
    eff_batched: bool,
    logical_dtype_supported: bool,
    out_features: int,
    in_features: int,
    is_down: bool,
    use_fused_down: bool,
    batch_x_loads: bool = False,
) -> Int8GemvTilePlan | None:
    if not logical_dtype_supported or out_features <= 0 or in_features <= 0 or in_features % 4 != 0:
        return None
    if is_down and use_fused_down:
        rpw = (
            int8_down_fused.block_n // int8_down_fused.warps_n
            if out_features >= int8_down_fused.block_n
            else 1
        )
        return Int8GemvTilePlan(1, int8_down_fused.warps_n, rpw)
    bm = int8_gemv.block_m if eff_batched else 1
    return Int8GemvTilePlan(bm, int8_gemv.warps_n, 1, batch_x_loads=batch_x_loads and bm == 4)


def resolve_int8_moe_plan(
    inp: Int8MoEPlanInputs,
    *,
    int8_gemv: WarpTileConfig | None,
    int8_down_fused: WarpTileConfig | None,
    max_avg_m: DispatchThreshold,
    batch_x_loads: bool = False,
) -> Int8MoEPlan:
    """Resolve ConvRot INT8 MoE GEMV vs grouped prefill execution plan across vendors."""
    regime, chunk_rows, prefill_rows, expected_slots = resolve_quantized_moe_regime(inp)
    if (
        int8_gemv is not None
        and int8_down_fused is not None
        and inp.weights_aligned
        and regime != "prefill"
    ):
        eff_chunk = min(inp.rows, chunk_rows)
        num_pairs = eff_chunk * inp.top_k
        slots = max(1, expected_slots)
        if regime == "m1" or (num_pairs > 0 and max_avg_m.allows(cdiv(num_pairs, slots))):
            eff_batched = (regime == "batched") and (
                eff_chunk * (eff_chunk - 1) * inp.top_k * inp.top_k
                >= 2 * _MIN_BUCKET_DUPLICATE_HITS * slots
            )
            use_fused_down = not eff_batched
            up = _select_int8_gemv_tile(
                int8_gemv=int8_gemv,
                int8_down_fused=int8_down_fused,
                eff_batched=eff_batched,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.gate_up_out,
                in_features=inp.hidden_size,
                is_down=False,
                use_fused_down=False,
                batch_x_loads=batch_x_loads,
            )
            dn = _select_int8_gemv_tile(
                int8_gemv=int8_gemv,
                int8_down_fused=int8_down_fused,
                eff_batched=eff_batched,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.hidden_size,
                in_features=inp.intermediate_size,
                is_down=True,
                use_fused_down=use_fused_down,
                batch_x_loads=batch_x_loads,
            )
            if up is not None and dn is not None:
                return Int8MoEPlan(
                    "gemv", chunk_rows, Int8GemvPlan(eff_batched, up, dn, use_fused_down)
                )
    return Int8MoEPlan("prefill", prefill_rows)


__all__ = [
    "build_trellis_gluon_prefill_plan",
    "plan_trellis_gemm_tiles",
    "resolve_int8_moe_plan",
    "resolve_int8_prefill_plan",
]

"""W8A8 decode / small-batch GEMV chunk orchestration and Split-K sizing for MoE dispatch."""

from __future__ import annotations

from collections.abc import Callable

import torch

from piper_kernels._input_activations import Activation
from piper_kernels._triton.targets import device_multiprocessor_count
from piper_kernels._tuning import plan_split_k

from . import _launch
from .contracts import (
    BATCH_BLOCK_M,
    ChunkRoutingOperands,
    Int8GemvPlan,
    Int8InputPreparer,
    MoERunOperands,
    TrellisDecodePlan,
    TrellisDownFusedOperands,
    TrellisProjLaunchOperands,
    TrellisUpSwigluOperands,
    expected_bucket_tiles,
    max_bucket_tiles,
)

_DECODE_SPLITK_MIN_WEIGHT_BYTES = 1024 * 1024
_DECODE_SPLITK_MAX_SPLITS = 8
_DECODE_SPLITK_TARGET_WAVES = 4
_DECODE_SPLITK_MIN_K_TILES = 2

_ProjLaunchFn = Callable[
    [bool, torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor, int],
    None,
]
_FusedUpLaunchFn = Callable[
    [torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor],
    None,
]
_FusedDownLaunchFn = Callable[
    [torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor, torch.Tensor],
    None,
]


def select_decode_split_k(
    num_sms: int,
    active_tiles: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> int:
    """Select wave-capped Split-K count for ConvRot INT8 and Trellis MoE decode projections."""
    if num_sms <= 0 or weight_bytes < _DECODE_SPLITK_MIN_WEIGHT_BYTES:
        return 1
    return plan_split_k(
        (1, 1, 1),
        rows=active_tiles,
        cols=out_features,
        k=blocks_per_row,
        num_multiprocessors=num_sms,
        target_waves=_DECODE_SPLITK_TARGET_WAVES,
        min_k_per_split=_DECODE_SPLITK_MIN_K_TILES,
        max_splits=_DECODE_SPLITK_MAX_SPLITS,
    )


def _build_chunk_routing(
    topk_ids_chunk: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
    *,
    batched: bool,
    bucket_block_m: int = BATCH_BLOCK_M,
    bucket_pdl: bool = False,
) -> ChunkRoutingOperands:
    chunk_rows, top_k = topk_ids_chunk.shape
    topk_ids_flat = topk_ids_chunk.reshape(-1)
    tile_slots, tile_pair_ids = (
        _launch.launch_moe_bucket(
            topk_ids_flat,
            expert_to_slot,
            num_slots,
            block_m=bucket_block_m,
            use_pdl=bucket_pdl,
        )[:2]
        if batched
        else (None, None)
    )
    return ChunkRoutingOperands(
        topk_ids_flat=topk_ids_flat,
        expert_to_slot=expert_to_slot,
        tile_slots=tile_slots,
        tile_pair_ids=tile_pair_ids,
        num_experts=expert_to_slot.shape[0] if expert_to_slot is not None else num_slots,
        num_pairs=chunk_rows * top_k,
        top_k=top_k,
        has_slot_map=expert_to_slot is not None,
    )


def _run_w8a8_chunk(  # noqa: PLR0913 - shared W8A8 MoE chunk driver
    ctx: MoERunOperands,
    input_q_chunk: torch.Tensor,
    input_s_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    batched: bool,
    split_k_up: int,
    split_k_down: int,
    launch_proj: _ProjLaunchFn,
    bucket_block_m: int = BATCH_BLOCK_M,
    bucket_pdl: bool = False,
    reduce_pdl: bool = False,
    launch_fused_up: _FusedUpLaunchFn | None = None,
    launch_fused_down: _FusedDownLaunchFn | None = None,
) -> None:
    """Shared W8A8 MoE chunk driver: route -> up -> reduce -> act quant -> down -> reduce."""
    device = input_q_chunk.device
    w = ctx.weights
    routing = _build_chunk_routing(
        topk_ids_chunk,
        ctx.expert_to_slot,
        ctx.num_slots,
        batched=batched,
        bucket_block_m=bucket_block_m,
        bucket_pdl=bucket_pdl,
    )

    if split_k_up == 1 and launch_fused_up is not None:
        mid = torch.empty(
            (routing.num_pairs, ctx.intermediate_size), device=device, dtype=torch.float32
        )
        launch_fused_up(input_q_chunk, input_s_chunk, routing, mid)
        act_spec: Activation | None = None
    else:
        mid = torch.empty(
            (routing.num_pairs, ctx.gate_up_out), device=device, dtype=out_chunk.dtype
        )
        launch_proj(False, input_q_chunk, input_s_chunk, routing, mid, split_k_up)
        act_spec = ctx.activation

    act_q = torch.empty((routing.num_pairs, ctx.intermediate_size), device=device, dtype=torch.int8)
    act_s = torch.empty((routing.num_pairs,), device=device, dtype=torch.float32)
    act_plan = _launch.resolve_int8_activate_plan(
        ctx.target,
        intermediate_size=ctx.intermediate_size,
        num_pairs=routing.num_pairs,
        group_size=w.group_size,
        use_compact_map=False,
        allow_pdl=ctx.backend.use_pdl(ctx.target),
        lds_only_fences=ctx.backend.lds_only_fences(ctx.target),
        num_wgps=device_multiprocessor_count(device),
    )
    _launch.launch_int8_activate_quant(
        mid,
        routing.topk_ids_flat,
        routing.expert_to_slot,
        act_q,
        act_s,
        intermediate_size=ctx.intermediate_size,
        group_size=w.group_size,
        num_experts=routing.num_experts,
        num_slots=ctx.num_slots,
        activation=act_spec,
        has_slot_map=routing.has_slot_map,
        use_compact_map=False,
        target=ctx.target,
        plan=act_plan,
    )
    del mid
    if launch_fused_down is not None:
        launch_fused_down(act_q, act_s, routing, topk_weights_chunk.reshape(-1), out_chunk)
        return
    down_partial = torch.empty(
        (split_k_down, routing.num_pairs, ctx.hidden_size), device=device, dtype=torch.int32
    )
    launch_proj(True, act_q, act_s, routing, down_partial, split_k_down)
    del act_q
    reduce_warps = ctx.backend.weighted_reduce_warps(ctx.target)
    _launch.launch_weighted_reduce(
        down_partial,
        act_s,
        w.down_scale,
        routing.topk_ids_flat,
        routing.expert_to_slot,
        topk_weights_chunk.reshape(-1),
        out_chunk,
        hidden_size=ctx.hidden_size,
        num_experts=routing.num_experts,
        num_slots=ctx.num_slots,
        num_pairs=routing.num_pairs,
        top_k=routing.top_k,
        split_k=split_k_down,
        is_int8=True,
        has_slot_map=routing.has_slot_map,
        accumulate=ctx.accumulate,
        max_grid_x=ctx.backend.max_grid_x(reduce_warps),
        num_warps=reduce_warps,
        use_pdl=reduce_pdl,
    )


def int8_gemv_weights_aligned(ctx: MoERunOperands) -> bool:
    """Return whether INT8 3-D weight tensors meet Gluon GEMV alignment requirements."""
    w = ctx.weights
    assert w.gate_up_scale is not None
    assert w.down_scale is not None
    return all(
        qdata.stride(2) == 1
        and qdata.stride(1) == in_f
        and qdata.stride(0) % 4 == 0
        and qdata.data_ptr() % 4 == 0
        and scale.stride(1) == 1
        for qdata, scale, in_f in (
            (w.gate_up_qdata, w.gate_up_scale, ctx.hidden_size),
            (w.down_qdata, w.down_scale, ctx.intermediate_size),
        )
    )


def dispatch_w8a8_gemv_chunks(  # noqa: PLR0913 - shared GEMV input-prep and chunk loop
    ctx: MoERunOperands,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    prepare_input: Int8InputPreparer,
    chunk_rows: int,
    batched: bool,
    bucket_block_m: int,
    up_geom: tuple[int, int, int],
    down_geom: tuple[int, int, int],
    launch_proj: _ProjLaunchFn,
    fused_down_cb: _FusedDownLaunchFn | None,
    fused_up_cb: _FusedUpLaunchFn | None = None,
    bucket_pdl: bool = False,
    reduce_pdl: bool = False,
) -> None:
    """Shared ConvRot INT8 / Trellis W8A8 GEMV input-prep and chunk dispatch loop."""
    rows = input_2d.shape[0]
    top_k = ids_2d.shape[1]
    num_sms = device_multiprocessor_count(input_2d.device)
    up_n_tiles, up_k_iters, up_tile_bytes = up_geom
    down_n_tiles, down_k_iters, down_tile_bytes = down_geom
    prep_s_full = None if prepared_scale is None else prepared_scale.reshape(rows)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        inp_q_chunk, inp_s_chunk = prepare_input(
            input_2d[start:end],
            None if prep_s_full is None else prep_s_full[start:end],
        )
        num_pairs = (end - start) * top_k
        if batched:
            active_tiles = min(
                max_bucket_tiles(num_pairs, ctx.num_slots, bucket_block_m),
                expected_bucket_tiles(
                    num_pairs,
                    ctx.num_slots,
                    ctx.active_slots_hint,
                    block_m=bucket_block_m,
                    batched=True,
                ),
            )
        else:
            active_tiles = expected_bucket_tiles(
                num_pairs, ctx.num_slots, ctx.active_slots_hint, batched=False
            )
        split_k_up = select_decode_split_k(
            num_sms,
            active_tiles,
            up_n_tiles,
            up_k_iters,
            max(1, active_tiles * up_tile_bytes),
        )
        split_k_down = select_decode_split_k(
            num_sms,
            (end - start) if fused_down_cb is not None else active_tiles,
            down_n_tiles,
            down_k_iters,
            max(1, active_tiles * down_tile_bytes),
        )
        _run_w8a8_chunk(
            ctx,
            inp_q_chunk,
            inp_s_chunk,
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
            batched=batched,
            split_k_up=split_k_up,
            split_k_down=split_k_down,
            bucket_block_m=bucket_block_m,
            bucket_pdl=bucket_pdl,
            reduce_pdl=reduce_pdl,
            launch_proj=launch_proj,
            launch_fused_up=fused_up_cb if split_k_up == 1 else None,
            launch_fused_down=fused_down_cb if split_k_down == 1 else None,
        )


def build_int8_gemv_launchers(
    ctx: MoERunOperands,
    gemv_plan: Int8GemvPlan,
    *,
    use_pdl: bool,
    up_pdl_wait: bool,
) -> tuple[_ProjLaunchFn, _FusedDownLaunchFn | None]:
    """Bind ConvRot INT8 GEMV and optional fused-down launch callbacks for one decode call."""
    w = ctx.weights
    assert w.gate_up_scale is not None
    assert w.down_scale is not None
    gate_up_scale = w.gate_up_scale
    down_scale = w.down_scale
    eff_batched = gemv_plan.batched
    up_sched, down_sched = gemv_plan.up_schedule, gemv_plan.down_schedule

    def _launch_step(
        per_expert_input: bool,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        routing: ChunkRoutingOperands,
        output: torch.Tensor,
        split_k: int,
    ) -> None:
        _launch.launch_int8_gemv(
            x_q,
            x_s,
            w.down_qdata if per_expert_input else w.gate_up_qdata,
            down_scale if per_expert_input else gate_up_scale,
            routing,
            output,
            out_features=ctx.hidden_size if per_expert_input else ctx.gate_up_out,
            in_features=ctx.intermediate_size if per_expert_input else ctx.hidden_size,
            num_slots=ctx.num_slots,
            split_k=split_k,
            batched=eff_batched,
            per_expert_input=per_expert_input,
            is_splitk=split_k > 1,
            target=ctx.target,
            max_grid_x=ctx.backend.max_grid_x(up_sched.warps_n),
            schedule=up_sched,
            pdl_wait=use_pdl if per_expert_input else up_pdl_wait,
            pdl_launch_dependents=use_pdl,
        )

    def _launch_fused_down(
        act_q: torch.Tensor,
        act_s: torch.Tensor,
        routing: ChunkRoutingOperands,
        topk_weights_flat: torch.Tensor,
        out_chunk: torch.Tensor,
    ) -> None:
        _launch.launch_int8_down_fused(
            act_q,
            act_s,
            w.down_qdata,
            down_scale,
            routing,
            topk_weights_flat,
            out_chunk,
            out_features=ctx.hidden_size,
            in_features=ctx.intermediate_size,
            num_slots=ctx.num_slots,
            accumulate=ctx.accumulate,
            target=ctx.target,
            schedule=down_sched,
            pdl_wait=use_pdl,
        )

    return _launch_step, (_launch_fused_down if gemv_plan.use_fused_down else None)


def build_trellis_decode_callbacks(
    ctx: MoERunOperands,
    decode_plan: TrellisDecodePlan,
    logical_dtype: torch.dtype,
    *,
    up_pdl_wait: bool,
) -> tuple[_ProjLaunchFn, _FusedUpLaunchFn | None, _FusedDownLaunchFn | None]:
    """Bind Trellis W8A8 decode projection and fused up/down callbacks for one decode call."""
    w = ctx.weights
    batched = decode_plan.batched
    use_pdl = decode_plan.use_pdl

    def _launch_step(
        per_expert_input: bool,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        routing: ChunkRoutingOperands,
        output: torch.Tensor,
        split_k: int,
    ) -> None:
        proj = w.trellis_proj(is_down=per_expert_input)
        assert proj is not None
        operands = TrellisProjLaunchOperands(
            x_q=x_q,
            x_scale=x_s,
            weight=proj,
            routing=routing,
            output=output,
            out_features=ctx.hidden_size if per_expert_input else ctx.gate_up_out,
            num_slots=ctx.num_slots,
            split_k=split_k,
            batched=batched,
            per_expert_input=per_expert_input,
            is_splitk=split_k > 1,
            write_raw_int32=per_expert_input,
            pdl_wait=use_pdl if per_expert_input else up_pdl_wait,
            pdl_launch_dependents=use_pdl,
        )
        if per_expert_input:
            decode_plan.launch_down(operands)
        else:
            decode_plan.launch_up(operands)

    fused_up_fn = decode_plan.launch_fused_up

    def _launch_fused_up(
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        routing: ChunkRoutingOperands,
        output: torch.Tensor,
    ) -> None:
        assert fused_up_fn is not None
        proj = w.trellis_proj(is_down=False)
        assert proj is not None
        fused_up_fn(
            TrellisUpSwigluOperands(
                x_q=x_q,
                x_scale=x_s,
                weight=proj,
                routing=routing,
                output=output,
                inter_size=ctx.intermediate_size,
                num_slots=ctx.num_slots,
                logical_dtype=logical_dtype,
                activation=ctx.activation,
                pdl_wait=up_pdl_wait,
                pdl_launch_dependents=use_pdl,
            )
        )

    fused_down_fn = decode_plan.launch_fused_down

    def _launch_fused_down(
        act_q: torch.Tensor,
        act_s: torch.Tensor,
        routing: ChunkRoutingOperands,
        topk_weights_flat: torch.Tensor,
        out_slice: torch.Tensor,
    ) -> None:
        assert fused_down_fn is not None
        proj = w.trellis_proj(is_down=True)
        assert proj is not None
        fused_down_fn(
            TrellisDownFusedOperands(
                x_q=act_q,
                x_scale=act_s,
                weight=proj,
                routing=routing,
                topk_weights_flat=topk_weights_flat,
                output=out_slice,
                out_features=ctx.hidden_size,
                num_slots=ctx.num_slots,
                accumulate=ctx.accumulate,
                pdl_wait=use_pdl,
            )
        )

    return (
        _launch_step,
        _launch_fused_up if fused_up_fn is not None else None,
        _launch_fused_down if fused_down_fn is not None else None,
    )


__all__ = [
    "build_int8_gemv_launchers",
    "build_trellis_decode_callbacks",
    "dispatch_w8a8_gemv_chunks",
    "int8_gemv_weights_aligned",
    "select_decode_split_k",
]

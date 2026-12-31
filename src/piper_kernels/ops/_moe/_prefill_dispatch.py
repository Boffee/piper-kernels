"""Prefill pipeline and INT8/Trellis grouped GEMM orchestration for MoE dispatch."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton

from piper_kernels._triton.targets import (
    device_last_level_cache_bytes,
    device_multiprocessor_count,
)
from piper_kernels.ops._linear.convrot.trellis.contracts import default_w8a8_scratch_budget
from piper_kernels.weights.trellis._decode.dispatch import decode_slots_int8_out

from . import _launch
from .contracts import (
    Int8InputPreparer,
    Int8PrefillInputs,
    Int8PrefillPlan,
    MoERunOperands,
    PrefillBucketOperands,
    TrellisGluonOperands,
    TrellisGluonPrefillInputs,
    TrellisGluonProjPlan,
    expected_bucket_tiles,
    prefill_bytes_per_pair,
    select_prefill_chunk_rows,
    select_unquantized_prefill_plan,
)
from .validation import is_trellis_qdata_aligned


def _run_prefill_pipeline[TAct](
    ctx: MoERunOperands,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    block_m: int,
    mid_dtype: torch.dtype,
    run_up: Callable[[PrefillBucketOperands, torch.Tensor], None],
    activate: Callable[[torch.Tensor, PrefillBucketOperands], TAct],
    run_down: Callable[[TAct, PrefillBucketOperands, torch.Tensor], None],
) -> None:
    """Shared bucket -> up -> activate -> down -> weighted_reduce prefill driver."""
    device = out_chunk.device
    top_k = topk_ids_chunk.shape[1]
    num_pairs = out_chunk.shape[0] * top_k
    buckets = _launch.launch_moe_prefill_bucket(
        topk_ids_chunk.reshape(-1), ctx.expert_to_slot, ctx.num_slots, block_m
    )
    mid = torch.empty((num_pairs, ctx.gate_up_out), device=device, dtype=mid_dtype)
    run_up(buckets, mid)
    act = activate(mid, buckets)
    del mid
    down_out = torch.empty((num_pairs, ctx.hidden_size), device=device, dtype=torch.float32)
    run_down(act, buckets, down_out)
    del act
    reduce_warps = ctx.backend.weighted_reduce_warps(ctx.target)
    _launch.launch_weighted_reduce(
        down_out,
        None,
        None,
        buckets.pair_to_compact,
        None,
        topk_weights_chunk.reshape(-1),
        out_chunk,
        hidden_size=ctx.hidden_size,
        num_experts=1,
        num_slots=1,
        num_pairs=num_pairs,
        top_k=top_k,
        split_k=1,
        is_int8=False,
        has_slot_map=False,
        accumulate=ctx.accumulate,
        max_grid_x=ctx.backend.max_grid_x(reduce_warps),
        num_warps=reduce_warps,
        use_compact_map=True,
    )


def _run_prefill_int8_proj(  # noqa: PLR0913 - executes one INT8/Trellis prefill projection
    ctx: MoERunOperands,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    buckets: PrefillBucketOperands,
    output: torch.Tensor,
    *,
    is_down: bool,
    schedule: Int8PrefillPlan,
    compiler_options: dict[str, object],
    accumulator_seed: int,
    gluon_proj: TrellisGluonProjPlan | None = None,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    w = ctx.weights
    qdata = w.down_qdata if is_down else w.gate_up_qdata
    scale = w.down_scale if is_down else w.gate_up_scale
    assert scale is not None
    trellis = w.trellis_proj(is_down=is_down)
    out_features = ctx.hidden_size if is_down else ctx.gate_up_out
    in_features = ctx.intermediate_size if is_down else ctx.hidden_size

    if trellis is None:
        _launch.launch_int8_grouped_gemm(
            x_q,
            qdata,
            buckets,
            x_scale,
            scale,
            output,
            out_features=out_features,
            in_features=in_features,
            schedule=schedule,
            compiler_options=compiler_options,
            aligned_nk=(
                out_features % schedule.block_n == 0 and in_features % schedule.block_k == 0
            ),
            accumulator_seed=accumulator_seed,
            top_k=top_k,
            gather_free=gather_free,
        )
        return

    if gluon_proj is not None:
        gluon_proj.launch(
            TrellisGluonOperands(
                x_q=x_q,
                x_scale=x_scale,
                weight=trellis,
                buckets=buckets,
                output=output,
                accumulator_seed=accumulator_seed,
                top_k=top_k,
                gather_free=gather_free,
            )
        )
        return

    scratch_bytes = default_w8a8_scratch_budget(
        target=ctx.target, last_level_cache_bytes=device_last_level_cache_bytes(x_q.device)
    )
    if ctx.workspace_bytes is not None:
        scratch_bytes = min(scratch_bytes, ctx.workspace_bytes)
    slot_decoded_bytes = out_features * in_features
    if slot_decoded_bytes <= scratch_bytes:
        max_chunk_slots = min(ctx.num_slots, scratch_bytes // max(1, slot_decoded_bytes))
        n_chunk = out_features
    else:
        max_chunk_slots = 1
        raw_chunk_rows = max(1, scratch_bytes // max(1, in_features))
        n_chunk = min(
            out_features,
            max(schedule.block_n, (raw_chunk_rows // schedule.block_n) * schedule.block_n),
        )

    scratch = torch.empty(
        (max_chunk_slots, n_chunk, in_features), device=x_q.device, dtype=torch.int8
    )
    block_scales_u8 = trellis.block_scales
    for slot_start in range(0, ctx.num_slots, max_chunk_slots):
        slot_end = min(slot_start + max_chunk_slots, ctx.num_slots)
        window_slots = slot_end - slot_start
        window_counts = buckets.slot_counts[slot_start:slot_end]
        if trellis.row_offsets is None:
            window_qdata = qdata[slot_start:slot_end]
            window_slot_offsets = None
            window_offsets = None
        else:
            assert trellis.slot_offsets is not None
            window_qdata = qdata
            window_slot_offsets = trellis.slot_offsets[slot_start:slot_end]
            window_offsets = trellis.row_offsets[slot_start:slot_end]
        for n_start in range(0, out_features, n_chunk):
            n_end = min(n_start + n_chunk, out_features)
            n_rows = n_end - n_start
            q_view = scratch[:window_slots, :n_rows]
            decode_slots_int8_out(
                window_qdata,
                block_scales_u8[slot_start:slot_end, n_start:n_end],
                q_view,
                block_size=trellis.block_size,
                row_offsets=window_offsets,
                slot_offsets=window_slot_offsets,
                active_counts=window_counts,
                row_start=n_start,
            )
            _launch.launch_int8_grouped_gemm(
                x_q,
                q_view,
                buckets,
                x_scale,
                scale,
                output,
                out_features=out_features,
                in_features=in_features,
                schedule=schedule,
                compiler_options=compiler_options,
                aligned_nk=(n_rows % schedule.block_n == 0 and in_features % schedule.block_k == 0),
                accumulator_seed=accumulator_seed,
                slot_start=slot_start,
                slot_end=slot_end,
                n_start=n_start,
                n_rows=n_rows,
                slot_window=True,
                top_k=top_k,
                gather_free=gather_free,
            )


def _run_int8_prefill_chunk(
    ctx: MoERunOperands,
    input_q_chunk: torch.Tensor,
    input_s_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
) -> None:
    device = input_q_chunk.device
    chunk_rows = input_q_chunk.shape[0]
    top_k = topk_ids_chunk.shape[1]
    num_pairs = chunk_rows * top_k
    num_sms = device_multiprocessor_count(device)
    schedule = ctx.backend.plan_int8_prefill(
        Int8PrefillInputs(
            target=ctx.target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=ctx.num_slots,
            active_slots_hint=ctx.active_slots_hint,
            hidden_size=ctx.hidden_size,
            intermediate_size=ctx.intermediate_size,
            gate_up_out=ctx.gate_up_out,
            num_sms=num_sms,
        )
    )
    compiler_options = _launch.int8_prefill_compiler_options(schedule)
    bucket_block_m = schedule.block_m
    up_block_n = down_block_n = schedule.block_n
    up_gluon: TrellisGluonProjPlan | None = None
    dn_gluon: TrellisGluonProjPlan | None = None
    if ctx.weights.gate_up_block_scales is not None:
        w = ctx.weights
        up_align, up_min_bytes, _ = ctx.backend.trellis_qdata_alignment(w.gate_up_block_size)
        down_align, down_min_bytes, _ = ctx.backend.trellis_qdata_alignment(w.down_block_size)
        gluon_plan = ctx.backend.plan_trellis_gluon_prefill(
            TrellisGluonPrefillInputs(
                target=ctx.target,
                chunk_rows=chunk_rows,
                top_k=top_k,
                num_slots=ctx.num_slots,
                active_slots_hint=ctx.active_slots_hint,
                fallback_block_m=schedule.block_m,
                hidden_size=ctx.hidden_size,
                intermediate_size=ctx.intermediate_size,
                gate_up_out=ctx.gate_up_out,
                up_block_size=w.gate_up_block_size,
                down_block_size=w.down_block_size,
                up_eligible=(
                    input_q_chunk.data_ptr() % 16 == 0
                    and is_trellis_qdata_aligned(
                        w.gate_up_qdata, min_bytes=up_min_bytes, align_bytes=up_align
                    )
                ),
                down_eligible=is_trellis_qdata_aligned(
                    w.down_qdata, min_bytes=down_min_bytes, align_bytes=down_align
                ),
                num_sms=num_sms,
            )
        )
        if gluon_plan is not None:
            bucket_block_m = gluon_plan.bucket_block_m
            up_gluon = gluon_plan.up_plan
            dn_gluon = gluon_plan.down_plan
            if up_gluon is not None:
                up_block_n = up_gluon.block_n
            if dn_gluon is not None:
                down_block_n = dn_gluon.block_n

    expected_tiles = expected_bucket_tiles(
        num_pairs, ctx.num_slots, ctx.active_slots_hint, block_m=bucket_block_m, batched=True
    )
    up_seed = ctx.backend.int8_accumulator_seed(
        ctx.target, ctx.hidden_size, expected_tiles * triton.cdiv(ctx.gate_up_out, up_block_n)
    )
    down_seed = ctx.backend.int8_accumulator_seed(
        ctx.target,
        ctx.intermediate_size,
        expected_tiles * triton.cdiv(ctx.hidden_size, down_block_n),
    )

    def _up(buckets: PrefillBucketOperands, mid: torch.Tensor) -> None:
        _run_prefill_int8_proj(
            ctx,
            input_q_chunk,
            input_s_chunk,
            buckets,
            mid,
            is_down=False,
            schedule=schedule,
            compiler_options=compiler_options,
            accumulator_seed=up_seed,
            gluon_proj=up_gluon,
            top_k=top_k,
            gather_free=True,
        )

    def _activate(
        mid: torch.Tensor, buckets: PrefillBucketOperands
    ) -> tuple[torch.Tensor, torch.Tensor]:
        act_q = torch.empty((num_pairs, ctx.intermediate_size), device=device, dtype=torch.int8)
        act_s = torch.empty((num_pairs,), device=device, dtype=torch.float32)
        act_plan = _launch.resolve_int8_activate_plan(
            ctx.target,
            intermediate_size=ctx.intermediate_size,
            num_pairs=num_pairs,
            group_size=ctx.weights.group_size,
            use_compact_map=True,
            allow_pdl=ctx.backend.use_pdl(ctx.target),
            lds_only_fences=ctx.backend.lds_only_fences(ctx.target),
            num_wgps=device_multiprocessor_count(device),
        )
        _launch.launch_int8_activate_quant(
            mid,
            buckets.compact_to_pair,
            None,
            act_q,
            act_s,
            intermediate_size=ctx.intermediate_size,
            group_size=ctx.weights.group_size,
            num_experts=num_pairs,
            num_slots=num_pairs,
            activation=ctx.activation,
            has_slot_map=False,
            use_compact_map=True,
            target=ctx.target,
            plan=act_plan,
        )
        return act_q, act_s

    def _down(
        act: tuple[torch.Tensor, torch.Tensor],
        buckets: PrefillBucketOperands,
        down_out: torch.Tensor,
    ) -> None:
        _run_prefill_int8_proj(
            ctx,
            act[0],
            act[1],
            buckets,
            down_out,
            is_down=True,
            schedule=schedule,
            compiler_options=compiler_options,
            accumulator_seed=down_seed,
            gluon_proj=dn_gluon,
        )

    _run_prefill_pipeline(
        ctx,
        topk_ids_chunk,
        topk_weights_chunk,
        out_chunk,
        block_m=bucket_block_m,
        mid_dtype=out_chunk.dtype,
        run_up=_up,
        activate=_activate,
        run_down=_down,
    )


def dispatch_int8_prefill_chunks(
    ctx: MoERunOperands,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    prepare_input: Int8InputPreparer,
    chunk_rows: int,
) -> None:
    """Prepare and dispatch ConvRot INT8 or Trellis MoE prefill chunks."""
    rows = input_2d.shape[0]
    prep_s_full = None if prepared_scale is None else prepared_scale.reshape(rows)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        inp_q_chunk, inp_s_chunk = prepare_input(
            input_2d[start:end],
            None if prep_s_full is None else prep_s_full[start:end],
        )
        _run_int8_prefill_chunk(
            ctx,
            inp_q_chunk,
            inp_s_chunk,
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
        )


def _run_unquantized_chunk(
    ctx: MoERunOperands,
    input_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
) -> None:
    device = input_chunk.device
    chunk_rows = input_chunk.shape[0]
    top_k = topk_ids_chunk.shape[1]
    num_pairs = chunk_rows * top_k
    schedule = select_unquantized_prefill_plan(
        chunk_rows=chunk_rows,
        top_k=top_k,
        num_slots=ctx.num_slots,
        active_slots_hint=ctx.active_slots_hint,
        elem_bytes=input_chunk.dtype.itemsize,
    )
    w = ctx.weights

    def _up(buckets: PrefillBucketOperands, mid: torch.Tensor) -> None:
        _launch.launch_unquantized_grouped_gemm(
            input_chunk,
            w.gate_up_qdata,
            buckets,
            mid,
            out_features=ctx.gate_up_out,
            in_features=ctx.hidden_size,
            schedule=schedule,
            top_k=top_k,
            gather_free=True,
        )

    def _activate(mid: torch.Tensor, buckets: PrefillBucketOperands) -> torch.Tensor:
        act = torch.empty((num_pairs, ctx.intermediate_size), device=device, dtype=out_chunk.dtype)
        _launch.launch_activate(
            mid,
            act,
            buckets.compact_to_pair,
            intermediate_size=ctx.intermediate_size,
            num_pairs=num_pairs,
            activation=ctx.activation,
            target=ctx.target,
            max_grid_x=ctx.backend.max_grid_x(_launch.ACTIVATE_NUM_WARPS),
        )
        return act

    def _down(act: torch.Tensor, buckets: PrefillBucketOperands, down_out: torch.Tensor) -> None:
        _launch.launch_unquantized_grouped_gemm(
            act,
            w.down_qdata,
            buckets,
            down_out,
            out_features=ctx.hidden_size,
            in_features=ctx.intermediate_size,
            schedule=schedule,
        )

    _run_prefill_pipeline(
        ctx,
        topk_ids_chunk,
        topk_weights_chunk,
        out_chunk,
        block_m=schedule.block_m,
        mid_dtype=torch.float32,
        run_up=_up,
        activate=_activate,
        run_down=_down,
    )


def dispatch_unquantized_moe(
    ctx: MoERunOperands,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    out_2d: torch.Tensor,
) -> None:
    """Chunk and dispatch unquantized FP16/BF16/FP32 MoE prefill execution."""
    bytes_per_pair = prefill_bytes_per_pair(
        is_int8=False,
        hidden_size=ctx.hidden_size,
        intermediate_size=ctx.intermediate_size,
        gate_up_out=ctx.gate_up_out,
        logical_elem_bytes=out_2d.element_size(),
    )
    rows = input_2d.shape[0]
    chunk_rows = select_prefill_chunk_rows(
        rows, ids_2d.shape[1], bytes_per_pair, workspace_bytes=ctx.workspace_bytes
    )
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        _run_unquantized_chunk(
            ctx,
            input_2d[start:end].contiguous(),
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
        )


__all__ = [
    "dispatch_int8_prefill_chunks",
    "dispatch_unquantized_moe",
]

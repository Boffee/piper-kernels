"""Triton GPU dispatcher and chunk orchestration for quantized MoE decode and prefill."""

# This host orchestrator launches Triton routing kernels and mirrors their
# runtime tensor argument lists.
# pyright: reportCallIssue=false, reportArgumentType=false, reportIndexIssue=false

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import (
    GFX120X_ARCHITECTURES,
    AcceleratorTarget,
    rdna4_int8_accumulator_seed,
)
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.int8 import _backend as int8_backend_mod
from piper_kernels.ops._linear.convrot.int8.triton import splitk_accumulator_seed
from piper_kernels.weights._convrot.int8._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot.triton import rotate_input
from piper_kernels.weights.trellis._triton import decode_slots_int8_out

from . import _int8_triton, _ops, _policy, _schedule, _trellis_triton, _unquantized_triton
from ._compile import compile_moe_kernels
from ._nvidia import policy as _nvidia_policy
from ._routing_triton import (
    ChunkRouting,
    PrefillBuckets,
    moe_2d_tile_grid,
    moe_bucket_tokens_kernel,
    moe_m1_activate_rotate_kernel,
    moe_m1_weighted_reduce_kernel,
    moe_prefill_bucket_count_kernel,
    moe_prefill_bucket_scatter_kernel,
    moe_prefill_gather_kernel,
    moe_splitk_reduce_kernel,
)
from .reference import _ActivationConfig

if TYPE_CHECKING:
    from piper_kernels.ops._linear.convrot.int8._backend import LinearBackend, LinearExecutionPlan

    from ._amd.policy import Rdna4MoeGluonW8A8Schedule, Rdna4MoeInt8GemvSchedule
    from ._nvidia.policy import NvidiaMoeGluonW8A8Schedule, NvidiaMoeW8A8GemvSchedule


@dataclass(frozen=True, slots=True)
class _MoERunContext:
    weights: _ops._MoEWeightStorage
    expert_to_slot: torch.Tensor | None
    target: AcceleratorTarget
    accumulate: bool
    active_slots_hint: int
    num_slots: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    activation: _ActivationConfig


@dataclass(frozen=True, slots=True)
class _Int8ChunkPlan:
    batched: bool
    launch_schedule: _schedule.Int8LaunchSchedule
    compiler_options: dict[str, object]
    split_k_up: int
    split_k_down: int
    up_seed: int
    down_seed: int
    up_aligned_nk: bool
    down_aligned_nk: bool
    up_tiles: int
    down_tiles: int


def _launch_moe_prefill_bucket(
    topk_ids_flat: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
    block_m: int,
) -> PrefillBuckets:
    """Group arbitrary prefill pairs into compacted slot order and ``block_m`` tile descriptors."""
    device = topk_ids_flat.device
    num_pairs = topk_ids_flat.shape[0]
    max_tiles = _schedule.max_bucket_tiles(num_pairs, num_slots, block_m)
    has_slot_map = expert_to_slot is not None
    num_experts = expert_to_slot.shape[0] if expert_to_slot is not None else num_slots

    slot_counts = torch.zeros((num_slots,), device=device, dtype=torch.int32)
    pair_slots = torch.empty((num_pairs,), device=device, dtype=torch.int32)
    pair_pos = torch.empty((num_pairs,), device=device, dtype=torch.int32)
    tile_slots = torch.full((max_tiles,), -1, device=device, dtype=torch.int32)
    tile_m_start = torch.zeros((max_tiles,), device=device, dtype=torch.int32)
    tile_m_len = torch.zeros((max_tiles,), device=device, dtype=torch.int32)
    compact_to_pair = torch.full((num_pairs,), -1, device=device, dtype=torch.int32)
    pair_to_compact = torch.full((num_pairs,), -1, device=device, dtype=torch.int32)
    grid = (triton.cdiv(num_pairs, _schedule.PREFILL_BUCKET_BLOCK_P),)

    with device_context(device):
        moe_prefill_bucket_count_kernel[grid](
            topk_ids_flat,
            expert_to_slot,
            slot_counts,
            pair_slots,
            pair_pos,
            num_experts,
            num_slots,
            num_pairs,
            block_p=_schedule.PREFILL_BUCKET_BLOCK_P,
            has_slot_map=has_slot_map,
            num_warps=4,
        )
        slot_offsets = torch.cumsum(slot_counts, dim=0, dtype=torch.int32) - slot_counts
        tiles_per_slot = (slot_counts + (block_m - 1)) // block_m
        slot_tile_base = torch.cumsum(tiles_per_slot, dim=0, dtype=torch.int32) - tiles_per_slot
        moe_prefill_bucket_scatter_kernel[grid](
            pair_slots,
            pair_pos,
            slot_counts,
            slot_offsets,
            slot_tile_base,
            compact_to_pair,
            pair_to_compact,
            tile_slots,
            tile_m_start,
            tile_m_len,
            num_pairs,
            block_p=_schedule.PREFILL_BUCKET_BLOCK_P,
            block_m=block_m,
            num_warps=4,
        )
    return PrefillBuckets(
        tile_slots=tile_slots,
        tile_m_start=tile_m_start,
        tile_m_len=tile_m_len,
        compact_to_pair=compact_to_pair,
        pair_to_compact=pair_to_compact,
        max_tiles=max_tiles,
        slot_counts=slot_counts,
    )


def _launch_moe_prefill_gather(
    input_chunk: torch.Tensor,
    input_scale_chunk: torch.Tensor | None,
    compact_to_pair: torch.Tensor,
    out_compact: torch.Tensor,
    out_scale_compact: torch.Tensor | None,
    hidden_size: int,
    top_k: int,
    *,
    has_scale: bool,
) -> None:
    num_pairs = compact_to_pair.shape[0]
    with device_context(input_chunk.device):
        moe_prefill_gather_kernel[
            (triton.cdiv(hidden_size, _schedule.PREFILL_GATHER_BLOCK_K), num_pairs)
        ](
            input_chunk,
            input_scale_chunk,
            compact_to_pair,
            out_compact,
            out_scale_compact,
            hidden_size,
            top_k,
            block_k=_schedule.PREFILL_GATHER_BLOCK_K,
            has_scale=has_scale,
            num_warps=4,
        )


def _launch_moe_bucket(
    topk_ids_flat: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
    *,
    block_m: int = _schedule.BATCH_BLOCK_M,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Group ``topk_ids_flat`` hits into fixed ``block_m`` slot tiles on GPU."""
    device = topk_ids_flat.device
    num_pairs = topk_ids_flat.shape[0]
    max_tiles = _schedule.max_bucket_tiles(num_pairs, num_slots, block_m)
    block_p = triton.next_power_of_2(max(16, num_pairs))
    has_slot_map = expert_to_slot is not None
    num_experts = expert_to_slot.shape[0] if expert_to_slot is not None else num_slots
    tile_slots = torch.empty((max_tiles,), device=device, dtype=torch.int32)
    tile_pair_ids = torch.empty((max_tiles, block_m), device=device, dtype=torch.int32)
    with device_context(device):
        moe_bucket_tokens_kernel[(1,)](
            topk_ids_flat,
            expert_to_slot,
            tile_slots,
            tile_pair_ids,
            num_experts,
            num_slots,
            num_pairs,
            max_tiles,
            block_p=block_p,
            block_m=block_m,
            has_slot_map=has_slot_map,
            num_warps=4,
        )
    return tile_slots, tile_pair_ids, max_tiles


def _build_chunk_routing(
    topk_ids_chunk: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
    *,
    batched: bool,
    bucket_block_m: int = _schedule.BATCH_BLOCK_M,
) -> ChunkRouting:
    chunk_rows, top_k = topk_ids_chunk.shape
    topk_ids_flat = topk_ids_chunk.reshape(-1)
    tile_slots, tile_pair_ids = (
        _launch_moe_bucket(topk_ids_flat, expert_to_slot, num_slots, block_m=bucket_block_m)[:2]
        if batched
        else (None, None)
    )
    return ChunkRouting(
        topk_ids_flat=topk_ids_flat,
        expert_to_slot=expert_to_slot,
        tile_slots=tile_slots,
        tile_pair_ids=tile_pair_ids,
        num_experts=expert_to_slot.shape[0] if expert_to_slot is not None else num_slots,
        num_pairs=chunk_rows * top_k,
        top_k=top_k,
        has_slot_map=expert_to_slot is not None,
    )


def _launch_activate_rotate(
    ctx: _MoERunContext,
    mid: torch.Tensor,
    act: torch.Tensor,
    logical_ref: torch.Tensor,
    routing_ids: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    *,
    num_experts: int,
    num_slots: int,
    num_pairs: int,
    has_slot_map: bool,
    block_size: int = _schedule.ACTIVATE_BLOCK_SIZE,
) -> None:
    activate_grid = moe_2d_tile_grid(
        triton.cdiv(ctx.intermediate_size, block_size),
        num_pairs,
        num_warps=4,
        is_amd_hip=ctx.target.is_amd_hip,
    )
    with device_context(mid.device):
        moe_m1_activate_rotate_kernel[activate_grid](
            mid,
            act,
            logical_ref,
            routing_ids,
            expert_to_slot,
            ctx.intermediate_size,
            num_experts,
            num_slots,
            num_pairs,
            ctx.activation.gate_bound_value,
            ctx.activation.up_bound_value,
            block_size=block_size,
            group_size=ctx.weights.group_size,
            is_gated=ctx.activation.is_gated,
            up_first=ctx.activation.up_first,
            has_gate_bound=ctx.activation.gate_bound is not None,
            has_up_bound=ctx.activation.up_bound is not None,
            accelerator_backend=ctx.target.backend,
            has_slot_map=has_slot_map,
            num_warps=4,
        )


def _launch_splitk_reduce(
    ctx: _MoERunContext,
    partial: torch.Tensor,
    input_scale: torch.Tensor | None,
    weight_scale: torch.Tensor | None,
    routing: ChunkRouting,
    output: torch.Tensor,
    *,
    split_k: int,
    is_int8: bool,
    has_row_scale: bool = False,
) -> None:
    block_n = _schedule.SPLITK_REDUCE_BLOCK_N
    reduce_grid = moe_2d_tile_grid(
        triton.cdiv(ctx.gate_up_out, block_n),
        routing.num_pairs,
        num_warps=4,
        is_amd_hip=ctx.target.is_amd_hip,
    )
    with device_context(partial.device):
        moe_splitk_reduce_kernel[reduce_grid](
            partial,
            input_scale,
            weight_scale,
            routing.topk_ids_flat,
            routing.expert_to_slot,
            output,
            ctx.gate_up_out,
            0 if weight_scale is None else weight_scale.stride(0),
            routing.num_experts,
            ctx.num_slots,
            routing.num_pairs,
            routing.top_k,
            split_k,
            block_n=block_n,
            is_int8=is_int8,
            has_slot_map=routing.has_slot_map,
            has_row_scale=has_row_scale,
            num_warps=4,
        )


def _launch_weighted_reduce(
    ctx: _MoERunContext,
    down_partial: torch.Tensor,
    input_scale: torch.Tensor | None,
    weight_scale: torch.Tensor | None,
    routing_ids: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    topk_weights_flat: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    num_experts: int,
    num_slots: int,
    num_pairs: int,
    top_k: int,
    split_k: int,
    is_int8: bool,
    has_slot_map: bool,
    use_compact_map: bool = False,
    has_row_scale: bool = False,
) -> None:
    vec_k_block = _schedule.select_weighted_reduce_vec_k(top_k)
    with device_context(down_partial.device):
        moe_m1_weighted_reduce_kernel[
            (triton.cdiv(ctx.hidden_size, _schedule.WEIGHTED_REDUCE_BLOCK_N), out_chunk.shape[0])
        ](
            down_partial,
            input_scale,
            weight_scale,
            routing_ids,
            topk_weights_flat,
            expert_to_slot,
            out_chunk,
            ctx.hidden_size,
            out_chunk.stride(0),
            0 if weight_scale is None else weight_scale.stride(0),
            num_experts,
            num_slots,
            num_pairs,
            top_k,
            split_k,
            block_n=_schedule.WEIGHTED_REDUCE_BLOCK_N,
            is_int8=is_int8,
            has_slot_map=has_slot_map,
            accumulate=ctx.accumulate,
            use_compact_map=use_compact_map,
            has_row_scale=has_row_scale,
            vec_k_block=vec_k_block,
            is_splitk=split_k > 1,
            num_warps=4,
        )


def _run_prefill_pipeline[TIn, TAct](
    ctx: _MoERunContext,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    block_m: int,
    mid_dtype: torch.dtype,
    gather_up_input: Callable[[PrefillBuckets], TIn],
    run_up: Callable[[TIn, PrefillBuckets, torch.Tensor], None],
    activate: Callable[[torch.Tensor, PrefillBuckets], TAct],
    run_down: Callable[[TAct, PrefillBuckets, torch.Tensor], None],
) -> None:
    """Shared bucket -> gather -> up -> activate -> down -> weighted_reduce prefill driver."""
    device = out_chunk.device
    top_k = topk_ids_chunk.shape[1]
    num_pairs = out_chunk.shape[0] * top_k
    buckets = _launch_moe_prefill_bucket(
        topk_ids_chunk.reshape(-1), ctx.expert_to_slot, ctx.num_slots, block_m
    )
    up_input = gather_up_input(buckets)
    mid = torch.empty((num_pairs, ctx.gate_up_out), device=device, dtype=mid_dtype)
    run_up(up_input, buckets, mid)
    del up_input
    act = activate(mid, buckets)
    del mid
    down_out = torch.empty((num_pairs, ctx.hidden_size), device=device, dtype=torch.float32)
    run_down(act, buckets, down_out)
    del act
    _launch_weighted_reduce(
        ctx,
        down_out,
        None,
        None,
        buckets.pair_to_compact,
        None,
        topk_weights_chunk.reshape(-1),
        out_chunk,
        num_experts=1,
        num_slots=1,
        num_pairs=num_pairs,
        top_k=top_k,
        split_k=1,
        is_int8=False,
        has_slot_map=False,
        use_compact_map=True,
    )


def _run_a16_chunk(
    ctx: _MoERunContext,
    active_x_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    batched: bool,
    split_k_up: int,
    split_k_down: int,
    launch_proj: Callable[[bool, torch.Tensor, ChunkRouting, torch.Tensor, int], None],
) -> None:
    device = active_x_chunk.device
    w = ctx.weights
    routing = _build_chunk_routing(
        topk_ids_chunk, ctx.expert_to_slot, ctx.num_slots, batched=batched
    )
    mid = torch.empty((routing.num_pairs, ctx.gate_up_out), device=device, dtype=torch.float32)
    up_target = (
        torch.empty(
            (split_k_up, routing.num_pairs, ctx.gate_up_out), device=device, dtype=torch.float32
        )
        if split_k_up > 1
        else mid
    )
    down_partial = torch.empty(
        (split_k_down, routing.num_pairs, ctx.hidden_size), device=device, dtype=torch.float32
    )

    launch_proj(False, active_x_chunk, routing, up_target, split_k_up)
    if split_k_up > 1:
        _launch_splitk_reduce(
            ctx,
            up_target,
            None,
            w.gate_up_scale,
            routing,
            mid,
            split_k=split_k_up,
            is_int8=False,
            has_row_scale=True,
        )
    act_dtype = torch.float32 if w.group_size > 0 else out_chunk.dtype
    act = torch.empty((routing.num_pairs, ctx.intermediate_size), device=device, dtype=act_dtype)
    _launch_activate_rotate(
        ctx,
        mid,
        act,
        out_chunk,
        routing.topk_ids_flat,
        routing.expert_to_slot,
        num_experts=routing.num_experts,
        num_slots=ctx.num_slots,
        num_pairs=routing.num_pairs,
        has_slot_map=routing.has_slot_map,
    )
    launch_proj(True, act, routing, down_partial, split_k_down)
    _launch_weighted_reduce(
        ctx,
        down_partial,
        None,
        w.down_scale,
        routing.topk_ids_flat,
        routing.expert_to_slot,
        topk_weights_chunk.reshape(-1),
        out_chunk,
        num_experts=routing.num_experts,
        num_slots=ctx.num_slots,
        num_pairs=routing.num_pairs,
        top_k=routing.top_k,
        split_k=split_k_down,
        is_int8=False,
        has_slot_map=routing.has_slot_map,
        has_row_scale=True,
    )


def _prepare_a16_input_gpu(
    input_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    if prepared_data is not None:
        return prepared_data.reshape(input_2d.shape[0], input_2d.shape[1]).contiguous()
    input_c = input_2d.contiguous()
    if group_size == 0:
        return input_c
    rows, hidden_size = input_c.shape
    rotated = torch.empty((rows, hidden_size), device=input_c.device, dtype=torch.float32)
    rotate_input(input_c, rotated, group_size, num_warps=4)
    return rotated


def _iter_a16_chunks(
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    out_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    group_size: int,
    chunk_rows: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    rows, hidden_size = input_2d.shape
    prep_full = None if prepared_data is None else prepared_data.reshape(rows, hidden_size)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        active_chunk = _prepare_a16_input_gpu(
            input_2d[start:end],
            None if prep_full is None else prep_full[start:end],
            group_size,
        )
        yield active_chunk, ids_2d[start:end], weights_2d[start:end], out_2d[start:end]


def _run_w8a8_chunk(
    ctx: _MoERunContext,
    input_q_chunk: torch.Tensor,
    input_s_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    batched: bool,
    split_k_up: int,
    split_k_down: int,
    launch_proj: Callable[
        [bool, torch.Tensor, torch.Tensor, ChunkRouting, torch.Tensor, int], None
    ],
    bucket_block_m: int = _schedule.BATCH_BLOCK_M,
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
    )

    mid = torch.empty((routing.num_pairs, ctx.gate_up_out), device=device, dtype=out_chunk.dtype)
    up_target = (
        torch.empty(
            (split_k_up, routing.num_pairs, ctx.gate_up_out), device=device, dtype=torch.int32
        )
        if split_k_up > 1
        else mid
    )
    launch_proj(False, input_q_chunk, input_s_chunk, routing, up_target, split_k_up)
    if split_k_up > 1:
        _launch_splitk_reduce(
            ctx,
            up_target,
            input_s_chunk,
            w.gate_up_scale,
            routing,
            mid,
            split_k=split_k_up,
            is_int8=True,
        )

    act_q = torch.empty((routing.num_pairs, ctx.intermediate_size), device=device, dtype=torch.int8)
    act_s = torch.empty((routing.num_pairs,), device=device, dtype=torch.float32)
    _int8_triton.launch_int8_activate_quant(
        mid,
        routing.topk_ids_flat,
        routing.expert_to_slot,
        act_q,
        act_s,
        intermediate_size=ctx.intermediate_size,
        group_size=w.group_size,
        num_experts=routing.num_experts,
        num_slots=ctx.num_slots,
        activation=ctx.activation,
        has_slot_map=routing.has_slot_map,
        use_compact_map=False,
        accelerator_backend=ctx.target.backend,
    )
    del mid
    down_partial = torch.empty(
        (split_k_down, routing.num_pairs, ctx.hidden_size), device=device, dtype=torch.int32
    )
    launch_proj(True, act_q, act_s, routing, down_partial, split_k_down)
    _launch_weighted_reduce(
        ctx,
        down_partial,
        act_s,
        w.down_scale,
        routing.topk_ids_flat,
        routing.expert_to_slot,
        topk_weights_chunk.reshape(-1),
        out_chunk,
        num_experts=routing.num_experts,
        num_slots=ctx.num_slots,
        num_pairs=routing.num_pairs,
        top_k=routing.top_k,
        split_k=split_k_down,
        is_int8=True,
        has_slot_map=routing.has_slot_map,
    )


def _run_int8_chunk(
    ctx: _MoERunContext,
    input_q_chunk: torch.Tensor,
    input_s_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    plan: _Int8ChunkPlan,
) -> None:
    w = ctx.weights
    block_m = _schedule.BATCH_BLOCK_M if plan.batched else _schedule.INT8_GEMM_BLOCK_M

    def _launch_int8_step(
        per_expert_input: bool,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        routing: ChunkRouting,
        output: torch.Tensor,
        split_k: int,
    ) -> None:
        _int8_triton.launch_int8_proj(
            x_q,
            w.down_qdata if per_expert_input else w.gate_up_qdata,
            x_s,
            w.down_scale if per_expert_input else w.gate_up_scale,
            routing,
            output,
            out_tiles=plan.down_tiles if per_expert_input else plan.up_tiles,
            out_features=ctx.hidden_size if per_expert_input else ctx.gate_up_out,
            in_features=ctx.intermediate_size if per_expert_input else ctx.hidden_size,
            num_slots=ctx.num_slots,
            split_k=split_k,
            block_m=block_m,
            schedule=plan.launch_schedule,
            compiler_options=plan.compiler_options,
            per_expert_input=per_expert_input,
            is_splitk=per_expert_input or split_k > 1,
            aligned_nk=plan.down_aligned_nk if per_expert_input else plan.up_aligned_nk,
            accumulator_seed=plan.down_seed if per_expert_input else plan.up_seed,
            is_amd_hip=ctx.target.is_amd_hip,
        )

    _run_w8a8_chunk(
        ctx,
        input_q_chunk,
        input_s_chunk,
        topk_ids_chunk,
        topk_weights_chunk,
        out_chunk,
        batched=plan.batched,
        split_k_up=plan.split_k_up,
        split_k_down=plan.split_k_down,
        launch_proj=_launch_int8_step,
    )


def _run_prefill_int8_proj(
    ctx: _MoERunContext,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    buckets: PrefillBuckets,
    output: torch.Tensor,
    *,
    is_down: bool,
    schedule: _schedule.Int8PrefillSchedule,
    compiler_options: dict[str, object],
    accumulator_seed: int,
    gluon_schedule: Rdna4MoeGluonW8A8Schedule | NvidiaMoeGluonW8A8Schedule | None = None,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    w = ctx.weights
    qdata = w.down_qdata if is_down else w.gate_up_qdata
    scale = w.down_scale if is_down else w.gate_up_scale
    trellis = w.trellis_proj(is_down=is_down)
    out_features = ctx.hidden_size if is_down else ctx.gate_up_out
    in_features = ctx.intermediate_size if is_down else ctx.hidden_size

    if trellis is None:
        _int8_triton.launch_int8_grouped_gemm(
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

    if gluon_schedule is not None:
        if ctx.target.is_amd_hip:
            from ._amd import gluon as _amd_gluon  # noqa: PLC0415

            _amd_gluon.launch_moe_gluon_w8a8(
                x_q,
                x_scale,
                qdata,
                trellis.block_scales,
                scale,
                buckets,
                output,
                block_size=trellis.block_size,
                schedule=gluon_schedule,  # type: ignore[arg-type]
                accumulator_seed=accumulator_seed,
                row_offsets=trellis.row_offsets,
                slot_offsets=trellis.slot_offsets,
                top_k=top_k,
                gather_free=gather_free,
            )
            return
        from ._nvidia import gluon as _nvidia_gluon  # noqa: PLC0415

        _nvidia_gluon.launch_moe_gluon_w8a8(
            x_q,
            x_scale,
            qdata,
            trellis.block_scales,
            scale,
            buckets,
            output,
            block_size=trellis.block_size,
            schedule=gluon_schedule,  # type: ignore[arg-type]
            row_offsets=trellis.row_offsets,
            slot_offsets=trellis.slot_offsets,
            top_k=top_k,
            gather_free=gather_free,
        )
        return

    scratch_bytes = _policy.trellis_prefill_scratch_bytes(ctx.target)
    slot_decoded_bytes = out_features * in_features
    if slot_decoded_bytes <= scratch_bytes:
        max_chunk_slots = min(ctx.num_slots, scratch_bytes // max(1, slot_decoded_bytes))
        n_chunk = out_features
    else:
        max_chunk_slots = 1
        raw_chunk_rows = max(1, scratch_bytes // max(1, in_features))
        n_chunk = (
            (raw_chunk_rows // schedule.block_n) * schedule.block_n
            if raw_chunk_rows >= schedule.block_n
            else raw_chunk_rows
        )

    scratch = torch.empty(
        (max_chunk_slots, n_chunk, in_features), device=x_q.device, dtype=torch.int8
    )
    block_scales_u8 = trellis.block_scales
    for slot_start in range(0, ctx.num_slots, max_chunk_slots):
        slot_end = min(slot_start + max_chunk_slots, ctx.num_slots)
        window_slots = slot_end - slot_start
        window_counts = buckets.slot_counts[slot_start:slot_end]
        window_slot_offsets = (
            None if trellis.slot_offsets is None else trellis.slot_offsets[slot_start:slot_end]
        )
        window_offsets = (
            None if trellis.row_offsets is None else trellis.row_offsets[slot_start:slot_end]
        )
        for n_start in range(0, out_features, n_chunk):
            n_end = min(n_start + n_chunk, out_features)
            n_rows = n_end - n_start
            q_view = scratch[:window_slots, :n_rows]
            if trellis.row_offsets is None:
                chunk_streams = (
                    qdata[slot_start:slot_end, n_start:n_end].contiguous()
                    if n_rows < out_features
                    else qdata[slot_start:slot_end]
                )
            elif trellis.slot_offsets is None:
                chunk_streams = qdata[slot_start:slot_end]
            else:
                chunk_streams = qdata
            decode_slots_int8_out(
                chunk_streams,
                block_scales_u8[slot_start:slot_end, n_start:n_end],
                q_view,
                block_size=trellis.block_size,
                row_offsets=window_offsets,
                slot_offsets=window_slot_offsets,
                active_counts=window_counts,
                row_start=n_start,
            )
            _int8_triton.launch_int8_grouped_gemm(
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


def _is_trellis_qdata_u32_aligned(
    qdata: torch.Tensor,
    *,
    has_slot_offsets: bool,
    require_div4_stride: bool,
    min_bytes: int = 4,
    require_div4_total: bool = False,
) -> bool:
    if has_slot_offsets:
        if not qdata.is_contiguous():
            return False
    elif not _ops._is_slot_contiguous(qdata) or (
        require_div4_stride and qdata.shape[0] > 1 and qdata.stride(0) % 4 != 0
    ):
        return False
    backing = _ops._slot_backing_numel(qdata)
    if qdata.data_ptr() % 4 != 0 or backing < min_bytes:
        return False
    return (not require_div4_total) or (backing % 4 == 0)


def _run_int8_prefill_chunk(
    ctx: _MoERunContext,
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
    schedule = _policy.select_int8_prefill_schedule(
        ctx.target,
        chunk_rows=chunk_rows,
        top_k=top_k,
        num_slots=ctx.num_slots,
        active_slots_hint=ctx.active_slots_hint,
    )
    compiler_options = _int8_triton.int8_prefill_compiler_options(schedule)
    bucket_block_m = schedule.block_m
    up_block_n = down_block_n = schedule.block_n
    up_gluon: Rdna4MoeGluonW8A8Schedule | NvidiaMoeGluonW8A8Schedule | None = None
    dn_gluon: Rdna4MoeGluonW8A8Schedule | NvidiaMoeGluonW8A8Schedule | None = None
    if ctx.weights.gate_up_block_scales is not None and (
        ctx.target.is_amd_hip or ctx.target.cuda_capability_at_least(8, 0)
    ):
        w = ctx.weights
        assert w.down_block_scales is not None
        up_bpb = (
            w.gate_up_qdata.shape[3]
            if (w.gate_up_row_offsets is None and w.gate_up_qdata.ndim == 4)
            else 0
        )
        dn_bpb = (
            w.down_qdata.shape[3] if (w.down_row_offsets is None and w.down_qdata.ndim == 4) else 0
        )
        if ctx.target.is_amd_hip:
            from ._amd import policy as _amd_policy  # noqa: PLC0415

            up_slot_bytes = (
                w.gate_up_qdata.shape[1]
                if (w.gate_up_row_offsets is not None and w.gate_up_slot_offsets is None)
                else _ops._slot_backing_numel(w.gate_up_qdata)
            )
            dn_slot_bytes = (
                w.down_qdata.shape[1]
                if (w.down_row_offsets is not None and w.down_slot_offsets is None)
                else _ops._slot_backing_numel(w.down_qdata)
            )
            amd_plan = _amd_policy.select_trellis_gluon_prefill_pair(
                ctx.target,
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
                up_bytes_per_block=up_bpb,
                down_bytes_per_block=dn_bpb,
                up_variable_rows=w.gate_up_row_offsets is not None,
                down_variable_rows=w.down_row_offsets is not None,
                up_eligible=(
                    input_q_chunk.data_ptr() % 16 == 0
                    and _is_trellis_qdata_u32_aligned(
                        w.gate_up_qdata,
                        has_slot_offsets=w.gate_up_slot_offsets is not None,
                        require_div4_stride=True,
                        require_div4_total=True,
                    )
                    and (
                        w.gate_up_row_offsets is None
                        or w.gate_up_slot_offsets is not None
                        or (w.gate_up_qdata.shape[1] % 4 == 0 and w.gate_up_qdata.shape[1] < 2**31)
                    )
                ),
                down_eligible=(
                    _is_trellis_qdata_u32_aligned(
                        w.down_qdata,
                        has_slot_offsets=w.down_slot_offsets is not None,
                        require_div4_stride=True,
                        require_div4_total=True,
                    )
                    and (
                        w.down_row_offsets is None
                        or w.down_slot_offsets is not None
                        or (w.down_qdata.shape[1] % 4 == 0 and w.down_qdata.shape[1] < 2**31)
                    )
                ),
                up_stream_bytes=up_slot_bytes,
                down_stream_bytes=dn_slot_bytes,
            )
            bucket_block_m = amd_plan.bucket_block_m
            up_gluon = amd_plan.up_schedule
            dn_gluon = amd_plan.down_schedule
        else:
            up_slot_bytes_opt = (
                w.gate_up_qdata.shape[1]
                if (w.gate_up_row_offsets is not None and w.gate_up_slot_offsets is None)
                else None
            )
            dn_slot_bytes_opt = (
                w.down_qdata.shape[1]
                if (w.down_row_offsets is not None and w.down_slot_offsets is None)
                else None
            )
            nv_plan = _nvidia_policy.select_trellis_gluon_prefill_pair(
                ctx.target,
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
                up_bytes_per_block=up_bpb,
                down_bytes_per_block=dn_bpb,
                up_variable_rows=w.gate_up_row_offsets is not None,
                down_variable_rows=w.down_row_offsets is not None,
                up_eligible=(
                    input_q_chunk.data_ptr() % 16 == 0
                    and _is_trellis_qdata_u32_aligned(
                        w.gate_up_qdata,
                        has_slot_offsets=w.gate_up_slot_offsets is not None,
                        require_div4_stride=w.gate_up_row_offsets is None,
                    )
                ),
                down_eligible=_is_trellis_qdata_u32_aligned(
                    w.down_qdata,
                    has_slot_offsets=w.down_slot_offsets is not None,
                    require_div4_stride=w.down_row_offsets is None,
                ),
                up_stream_bytes=up_slot_bytes_opt,
                down_stream_bytes=dn_slot_bytes_opt,
            )
            bucket_block_m = nv_plan.bucket_block_m
            up_gluon = nv_plan.up_schedule
            dn_gluon = nv_plan.down_schedule
        if up_gluon is not None:
            up_block_n = up_gluon.block_n
        if dn_gluon is not None:
            down_block_n = dn_gluon.block_n

    expected_tiles = _schedule.expected_bucket_tiles(
        num_pairs, ctx.num_slots, ctx.active_slots_hint, block_m=bucket_block_m, batched=True
    )
    up_seed = rdna4_int8_accumulator_seed(
        ctx.target, ctx.hidden_size, expected_tiles * triton.cdiv(ctx.gate_up_out, up_block_n)
    )
    down_seed = rdna4_int8_accumulator_seed(
        ctx.target,
        ctx.intermediate_size,
        expected_tiles * triton.cdiv(ctx.hidden_size, down_block_n),
    )

    def _gather(_buckets: PrefillBuckets) -> tuple[torch.Tensor, torch.Tensor]:
        return input_q_chunk, input_s_chunk

    def _up(
        x_compact: tuple[torch.Tensor, torch.Tensor], buckets: PrefillBuckets, mid: torch.Tensor
    ) -> None:
        _run_prefill_int8_proj(
            ctx,
            x_compact[0],
            x_compact[1],
            buckets,
            mid,
            is_down=False,
            schedule=schedule,
            compiler_options=compiler_options,
            accumulator_seed=up_seed,
            gluon_schedule=up_gluon,
            top_k=top_k,
            gather_free=True,
        )

    def _activate(mid: torch.Tensor, buckets: PrefillBuckets) -> tuple[torch.Tensor, torch.Tensor]:
        act_q = torch.empty((num_pairs, ctx.intermediate_size), device=device, dtype=torch.int8)
        act_s = torch.empty((num_pairs,), device=device, dtype=torch.float32)
        _int8_triton.launch_int8_activate_quant(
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
            accelerator_backend=ctx.target.backend,
        )
        return act_q, act_s

    def _down(
        act: tuple[torch.Tensor, torch.Tensor], buckets: PrefillBuckets, down_out: torch.Tensor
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
            gluon_schedule=dn_gluon,
        )

    _run_prefill_pipeline(
        ctx,
        topk_ids_chunk,
        topk_weights_chunk,
        out_chunk,
        block_m=bucket_block_m,
        mid_dtype=out_chunk.dtype,
        gather_up_input=_gather,
        run_up=_up,
        activate=_activate,
        run_down=_down,
    )


def _prepare_int8_input_gpu(
    input_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    group_size: int,
    *,
    target: AcceleratorTarget,
    int8_backend: LinearBackend,
    up_prep_plan: LinearExecutionPlan | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prepared_data is not None:
        rows, hidden_size = input_2d.shape
        prep_2d = prepared_data.reshape(rows, hidden_size).contiguous()
        if prepared_scale is not None:
            return prep_2d, prepared_scale.reshape(rows).contiguous()
        inp_q, inp_s = dynamic_quantize_rows(prep_2d)
        return inp_q, inp_s.squeeze(-1).contiguous()
    assert up_prep_plan is not None
    return int8_backend.prepare_input_with_plan(
        input_2d.contiguous(),
        input_2d.shape[1],
        group_size,
        activation_fn=None,
        execution_plan=up_prep_plan,
        target=target,
    )


def _dispatch_int8_prefill_chunks(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    int8_backend: LinearBackend,
    chunk_rows: int,
) -> None:
    rows = input_2d.shape[0]
    prep_q_full = None if prepared_data is None else prepared_data.reshape(rows, ctx.hidden_size)
    prep_s_full = None if prepared_scale is None else prepared_scale.reshape(rows)
    up_prep_plan = (
        None
        if prepared_data is not None
        else int8_backend.policy.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        inp_q_chunk, inp_s_chunk = _prepare_int8_input_gpu(
            input_2d[start:end],
            None if prep_q_full is None else prep_q_full[start:end],
            None if prep_s_full is None else prep_s_full[start:end],
            ctx.weights.group_size,
            target=ctx.target,
            int8_backend=int8_backend,
            up_prep_plan=up_prep_plan,
        )
        _run_int8_prefill_chunk(
            ctx,
            inp_q_chunk,
            inp_s_chunk,
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
        )


def _dispatch_int8_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    device = input_2d.device
    rows = input_2d.shape[0]
    top_k = ids_2d.shape[1]
    int8_backend = int8_backend_mod.select_linear_backend_for_target(ctx.target)
    assert int8_backend is not None
    bytes_per_pair = _schedule.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=ctx.hidden_size,
        intermediate_size=ctx.intermediate_size,
        gate_up_out=ctx.gate_up_out,
        logical_elem_bytes=out_2d.element_size(),
        group_size=ctx.weights.group_size,
        gather_up=False,
    )
    regime, chunk_rows = _schedule.select_moe_execution_regime(rows, top_k, bytes_per_pair)

    if regime == "prefill":
        _dispatch_int8_prefill_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_data,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            chunk_rows=chunk_rows,
        )
        return

    up_prep_plan = (
        None
        if prepared_data is not None
        else int8_backend.policy.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )
    batched = regime == "batched"
    expected_tiles = _schedule.expected_bucket_tiles(
        chunk_rows * top_k, ctx.num_slots, ctx.active_slots_hint, batched=batched
    )
    launch_schedule = _policy.select_int8_launch_schedule(ctx.target)
    block_k = launch_schedule.block_k
    num_sms = device_sm_count(device)
    split_k_up = _schedule.select_int8_split_k(
        num_sms, expected_tiles, ctx.gate_up_out, ctx.hidden_size, block_k
    )
    split_k_down = _schedule.select_int8_split_k(
        num_sms, expected_tiles, ctx.hidden_size, ctx.intermediate_size, block_k
    )
    seed_rows = expected_tiles * _schedule.INT8_GEMM_BLOCK_M
    plan = _Int8ChunkPlan(
        batched=batched,
        launch_schedule=launch_schedule,
        compiler_options=amd_compiler_workarounds.lds_only_fence_options(
            launch_schedule.lds_only_fences
        ),
        split_k_up=split_k_up,
        split_k_down=split_k_down,
        up_seed=splitk_accumulator_seed(
            ctx.target,
            rows=seed_rows,
            out_features=ctx.gate_up_out,
            in_features=ctx.hidden_size,
            block_m=_schedule.INT8_GEMM_BLOCK_M,
            block_n=_schedule.INT8_GEMM_BLOCK_N,
            block_k=block_k,
            paired=False,
            split_k=split_k_up,
        ),
        down_seed=splitk_accumulator_seed(
            ctx.target,
            rows=seed_rows,
            out_features=ctx.hidden_size,
            in_features=ctx.intermediate_size,
            block_m=_schedule.INT8_GEMM_BLOCK_M,
            block_n=_schedule.INT8_GEMM_BLOCK_N,
            block_k=block_k,
            paired=False,
            split_k=split_k_down,
        ),
        up_aligned_nk=(
            ctx.gate_up_out % _schedule.INT8_GEMM_BLOCK_N == 0 and ctx.hidden_size % block_k == 0
        ),
        down_aligned_nk=(
            ctx.hidden_size % _schedule.INT8_GEMM_BLOCK_N == 0
            and ctx.intermediate_size % block_k == 0
        ),
        up_tiles=triton.cdiv(ctx.gate_up_out, _schedule.INT8_GEMM_BLOCK_N),
        down_tiles=triton.cdiv(ctx.hidden_size, _schedule.INT8_GEMM_BLOCK_N),
    )

    inp_q_2d, inp_s_1d = _prepare_int8_input_gpu(
        input_2d,
        prepared_data,
        prepared_scale,
        ctx.weights.group_size,
        target=ctx.target,
        int8_backend=int8_backend,
        up_prep_plan=up_prep_plan,
    )
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        _run_int8_chunk(
            ctx,
            inp_q_2d[start:end],
            inp_s_1d[start:end],
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
            plan,
        )


def _select_rdna4_trellis_int8_schedule(
    ctx: _MoERunContext,
    *,
    is_down: bool,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
) -> Rdna4MoeInt8GemvSchedule | None:
    if not ctx.target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return None
    w = ctx.weights
    proj = w.trellis_proj(is_down=is_down)
    assert proj is not None
    qdata = w.down_qdata if is_down else w.gate_up_qdata
    if not _is_trellis_qdata_u32_aligned(
        qdata,
        has_slot_offsets=proj.slot_offsets is not None,
        require_div4_stride=proj.row_offsets is None,
        min_bytes=8,
    ):
        return None
    out_features = ctx.hidden_size if is_down else ctx.gate_up_out
    in_features = ctx.intermediate_size if is_down else ctx.hidden_size
    from ._amd import policy as _amd_policy  # noqa: PLC0415

    return _amd_policy.select_trellis_int8_gemv_schedule(
        ctx.target,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=out_features,
        in_features=in_features,
        block_size=proj.block_size,
        bytes_per_block=0 if proj.row_offsets is not None else qdata.shape[3],
        variable_rows=proj.row_offsets is not None,
    )


def _select_trellis_int8_pair(
    ctx: _MoERunContext,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
) -> tuple[Rdna4MoeInt8GemvSchedule, Rdna4MoeInt8GemvSchedule] | None:
    up_sched = _select_rdna4_trellis_int8_schedule(
        ctx,
        is_down=False,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
    )
    dn_sched = _select_rdna4_trellis_int8_schedule(
        ctx,
        is_down=True,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
    )
    if up_sched is None or dn_sched is None:
        return None
    return up_sched, dn_sched


def _run_trellis_int8_chunk(
    ctx: _MoERunContext,
    input_q_chunk: torch.Tensor,
    input_s_chunk: torch.Tensor,
    ids_chunk: torch.Tensor,
    weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    batched: bool,
    split_k_up: int,
    split_k_down: int,
    up_sched: Rdna4MoeInt8GemvSchedule,
    down_sched: Rdna4MoeInt8GemvSchedule,
) -> None:
    from ._amd import gemv_int8 as _amd_gemv_int8  # noqa: PLC0415

    w = ctx.weights

    def _launch_trellis_int8_step(
        per_expert_input: bool,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        routing: ChunkRouting,
        output: torch.Tensor,
        split_k: int,
    ) -> None:
        proj = w.trellis_proj(is_down=per_expert_input)
        assert proj is not None
        _amd_gemv_int8.launch_trellis_int8_proj(
            x_q,
            x_s,
            w.down_qdata if per_expert_input else w.gate_up_qdata,
            proj.block_scales,
            w.down_scale if per_expert_input else w.gate_up_scale,
            proj.row_offsets,
            proj.slot_offsets,
            proj.block_size,
            routing,
            output,
            out_features=ctx.hidden_size if per_expert_input else ctx.gate_up_out,
            num_slots=ctx.num_slots,
            split_k=split_k,
            batched=batched,
            per_expert_input=per_expert_input,
            is_splitk=per_expert_input or split_k > 1,
            schedule=down_sched if per_expert_input else up_sched,
        )

    _run_w8a8_chunk(
        ctx,
        input_q_chunk,
        input_s_chunk,
        ids_chunk,
        weights_chunk,
        out_chunk,
        batched=batched,
        split_k_up=split_k_up,
        split_k_down=split_k_down,
        bucket_block_m=up_sched.block_m if batched else _schedule.BATCH_BLOCK_M,
        launch_proj=_launch_trellis_int8_step,
    )


def _run_trellis_a16_chunk(
    ctx: _MoERunContext,
    input_chunk: torch.Tensor,
    prep_slice: torch.Tensor | None,
    ids_chunk: torch.Tensor,
    weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    batched: bool,
    split_k_up: int,
    split_k_down: int,
    schedule: _schedule.TrellisMoeSchedule,
) -> None:
    w = ctx.weights
    active_chunk = _prepare_a16_input_gpu(input_chunk, prep_slice, w.group_size)

    def _launch_trellis_step(
        per_expert_input: bool,
        x: torch.Tensor,
        routing: ChunkRouting,
        output: torch.Tensor,
        split_k: int,
    ) -> None:
        proj = w.trellis_proj(is_down=per_expert_input)
        assert proj is not None
        q = w.down_qdata if per_expert_input else w.gate_up_qdata
        rs = w.down_scale if per_expert_input else w.gate_up_scale
        n_out = ctx.hidden_size if per_expert_input else ctx.gate_up_out
        n_in = ctx.intermediate_size if per_expert_input else ctx.hidden_size
        _trellis_triton.launch_trellis_proj(
            x,
            q,
            proj.block_scales,
            rs,
            proj.row_offsets,
            proj.slot_offsets,
            proj.block_size,
            routing,
            output,
            out_features=n_out,
            in_features=n_in,
            num_slots=ctx.num_slots,
            split_k=split_k,
            batched=batched,
            per_expert_input=per_expert_input,
            is_splitk=per_expert_input or split_k > 1,
            schedule=schedule,
            is_amd_hip=ctx.target.is_amd_hip,
        )

    _run_a16_chunk(
        ctx,
        active_chunk,
        ids_chunk,
        weights_chunk,
        out_chunk,
        batched=batched,
        split_k_up=split_k_up,
        split_k_down=split_k_down,
        launch_proj=_launch_trellis_step,
    )


def _try_dispatch_rdna4_trellis_int8(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    int8_backend: LinearBackend,
    batched: bool,
    chunk_rows: int,
    expected_slots: int,
    num_sms: int,
    up_blocks: int,
    down_blocks: int,
    up_slot_bytes: int,
    down_slot_bytes: int,
) -> bool:
    """Run RDNA4 low-M INT8 ``v_dot4_i32_i8`` Trellis MoE chunks when eligible."""
    rows = input_2d.shape[0]
    top_k = ids_2d.shape[1]
    int8_pair = _select_trellis_int8_pair(
        ctx,
        batched=batched,
        num_pairs=min(rows, chunk_rows) * top_k,
        expected_slots=expected_slots,
        logical_dtype=out_2d.dtype,
    )
    if int8_pair is None:
        return False

    up_prep_plan = (
        None
        if prepared_data is not None
        else int8_backend.policy.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )
    inp_q_2d, inp_s_1d = _prepare_int8_input_gpu(
        input_2d,
        prepared_data,
        prepared_scale,
        ctx.weights.group_size,
        target=ctx.target,
        int8_backend=int8_backend,
        up_prep_plan=up_prep_plan,
    )
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        num_pairs = (end - start) * top_k
        if batched:
            chunk_pair = _select_trellis_int8_pair(
                ctx,
                batched=True,
                num_pairs=num_pairs,
                expected_slots=expected_slots,
                logical_dtype=out_2d.dtype,
            )
            assert chunk_pair is not None
            up_sched, down_sched = chunk_pair
            weight_buckets = min(
                _schedule.max_bucket_tiles(num_pairs, ctx.num_slots, up_sched.block_m),
                _schedule.expected_bucket_tiles(
                    num_pairs,
                    ctx.num_slots,
                    ctx.active_slots_hint,
                    block_m=up_sched.block_m,
                    batched=True,
                ),
            )
            active_proj_tiles = weight_buckets
        else:
            up_sched, down_sched = int8_pair
            weight_buckets = _schedule.expected_bucket_tiles(
                top_k, ctx.num_slots, ctx.active_slots_hint, batched=False
            )
            active_proj_tiles = weight_buckets
        split_k_up = _schedule.select_trellis_split_k(
            num_sms,
            active_proj_tiles,
            triton.cdiv(ctx.gate_up_out, up_sched.block_n),
            up_blocks,
            max(1, up_slot_bytes * weight_buckets),
        )
        split_k_down = _schedule.select_trellis_split_k(
            num_sms,
            active_proj_tiles,
            triton.cdiv(ctx.hidden_size, down_sched.block_n),
            down_blocks,
            max(1, down_slot_bytes * weight_buckets),
        )
        _run_trellis_int8_chunk(
            ctx,
            inp_q_2d[start:end],
            inp_s_1d[start:end],
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
            batched=batched,
            split_k_up=split_k_up,
            split_k_down=split_k_down,
            up_sched=up_sched,
            down_sched=down_sched,
        )
    return True


def _select_nvidia_trellis_w8a8_decode_pair(
    ctx: _MoERunContext,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
) -> tuple[NvidiaMoeW8A8GemvSchedule, NvidiaMoeW8A8GemvSchedule] | None:
    if not ctx.target.cuda_capability_at_least(8, 0):
        return None
    w = ctx.weights
    schedules: list[NvidiaMoeW8A8GemvSchedule] = []
    for is_down, qdata, out_f, in_f in (
        (False, w.gate_up_qdata, ctx.gate_up_out, ctx.hidden_size),
        (True, w.down_qdata, ctx.hidden_size, ctx.intermediate_size),
    ):
        proj = w.trellis_proj(is_down=is_down)
        assert proj is not None
        if not _is_trellis_qdata_u32_aligned(
            qdata,
            has_slot_offsets=proj.slot_offsets is not None,
            require_div4_stride=proj.row_offsets is None,
        ):
            return None
        sched = _nvidia_policy.select_trellis_w8a8_gemv_schedule(
            ctx.target,
            batched=batched,
            num_pairs=num_pairs,
            expected_slots=expected_slots,
            logical_dtype=logical_dtype,
            out_features=out_f,
            in_features=in_f,
            block_size=proj.block_size,
            bytes_per_block=0 if proj.row_offsets is not None else qdata.shape[3],
            variable_rows=proj.row_offsets is not None,
        )
        if sched is None:
            return None
        schedules.append(sched)
    return schedules[0], schedules[1]


def _dispatch_nvidia_trellis_w8a8_decode(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    int8_backend: LinearBackend,
    batched: bool,
    chunk_rows: int,
    up_sched: NvidiaMoeW8A8GemvSchedule,
    down_sched: NvidiaMoeW8A8GemvSchedule,
    up_blocks: int,
    down_blocks: int,
    num_sms: int,
) -> None:
    from ._nvidia import gemv_w8a8 as _nvidia_gemv_w8a8  # noqa: PLC0415

    w = ctx.weights
    rows = input_2d.shape[0]
    top_k = ids_2d.shape[1]
    up_slot_bytes = w.gate_up_qdata.numel() // max(1, ctx.num_slots)
    down_slot_bytes = w.down_qdata.numel() // max(1, ctx.num_slots)
    up_prep_plan = (
        None
        if prepared_data is not None
        else int8_backend.policy.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )
    inp_q_2d, inp_s_1d = _prepare_int8_input_gpu(
        input_2d,
        prepared_data,
        prepared_scale,
        w.group_size,
        target=ctx.target,
        int8_backend=int8_backend,
        up_prep_plan=up_prep_plan,
    )
    bucket_block_m = (
        max(up_sched.block_m, down_sched.block_m) if batched else _schedule.BATCH_BLOCK_M
    )

    def _launch_nvidia_step(
        per_expert_input: bool,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        routing: ChunkRouting,
        output: torch.Tensor,
        split_k: int,
    ) -> None:
        proj = w.trellis_proj(is_down=per_expert_input)
        assert proj is not None
        _nvidia_gemv_w8a8.launch_trellis_w8a8_proj(
            x_q,
            x_s,
            w.down_qdata if per_expert_input else w.gate_up_qdata,
            proj.block_scales,
            w.down_scale if per_expert_input else w.gate_up_scale,
            proj.row_offsets,
            proj.slot_offsets,
            proj.block_size,
            routing,
            output,
            out_features=ctx.hidden_size if per_expert_input else ctx.gate_up_out,
            num_slots=ctx.num_slots,
            split_k=split_k,
            batched=batched,
            per_expert_input=per_expert_input,
            is_splitk=split_k > 1,
            write_raw_int32=per_expert_input or split_k > 1,
            schedule=down_sched if per_expert_input else up_sched,
        )

    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        num_pairs = (end - start) * top_k
        if batched:
            active_tiles = min(
                _schedule.max_bucket_tiles(num_pairs, ctx.num_slots, bucket_block_m),
                _schedule.expected_bucket_tiles(
                    num_pairs,
                    ctx.num_slots,
                    ctx.active_slots_hint,
                    block_m=bucket_block_m,
                    batched=True,
                ),
            )
        else:
            active_tiles = _schedule.expected_bucket_tiles(
                top_k, ctx.num_slots, ctx.active_slots_hint, batched=False
            )
        split_k_up = _schedule.select_trellis_split_k(
            num_sms,
            active_tiles,
            triton.cdiv(ctx.gate_up_out, up_sched.block_n),
            up_blocks,
            max(1, up_slot_bytes * active_tiles),
        )
        split_k_down = _schedule.select_trellis_split_k(
            num_sms,
            active_tiles,
            triton.cdiv(ctx.hidden_size, down_sched.block_n),
            down_blocks,
            max(1, down_slot_bytes * active_tiles),
        )
        _run_w8a8_chunk(
            ctx,
            inp_q_2d[start:end],
            inp_s_1d[start:end],
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
            batched=batched,
            split_k_up=split_k_up,
            split_k_down=split_k_down,
            launch_proj=_launch_nvidia_step,
            bucket_block_m=bucket_block_m,
        )


def _try_dispatch_sm12x_trellis_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    int8_backend: LinearBackend,
    regime: str,
    chunk_rows: int,
    bytes_per_pair: int,
    expected_slots: int,
    up_blocks: int,
    down_blocks: int,
    num_sms: int,
) -> bool:
    rows, top_k = input_2d.shape[0], ids_2d.shape[1]
    if regime != "prefill":
        w8a8_pair = _select_nvidia_trellis_w8a8_decode_pair(
            ctx,
            batched=(regime == "batched"),
            num_pairs=chunk_rows * top_k,
            expected_slots=expected_slots,
            logical_dtype=out_2d.dtype,
        )
        if w8a8_pair is not None:
            _dispatch_nvidia_trellis_w8a8_decode(
                ctx,
                input_2d,
                ids_2d,
                weights_2d,
                prepared_data,
                prepared_scale,
                out_2d,
                int8_backend=int8_backend,
                batched=(regime == "batched"),
                chunk_rows=chunk_rows,
                up_sched=w8a8_pair[0],
                down_sched=w8a8_pair[1],
                up_blocks=up_blocks,
                down_blocks=down_blocks,
                num_sms=num_sms,
            )
            return True
    if top_k <= _schedule.PREFILL_MAX_PAIRS:
        prefill_chunk_rows = (
            chunk_rows
            if regime == "prefill"
            else _schedule.select_prefill_chunk_rows(rows, top_k, bytes_per_pair)
        )
        _dispatch_int8_prefill_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_data,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            chunk_rows=prefill_chunk_rows,
        )
        return True
    return False


def _dispatch_trellis_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    w = ctx.weights
    assert w.gate_up_block_scales is not None
    assert w.down_block_scales is not None
    device = input_2d.device
    num_sms = device_sm_count(device)
    rows = input_2d.shape[0]
    top_k = ids_2d.shape[1]
    up_blocks = w.gate_up_block_scales.shape[2]
    down_blocks = w.down_block_scales.shape[2]

    int8_backend = (
        int8_backend_mod.select_linear_backend_for_target(ctx.target)
        if _policy.supports_trellis_int8_prefill(ctx.target)
        else None
    )
    bytes_per_pair = _schedule.prefill_bytes_per_pair(
        is_int8=int8_backend is not None,
        hidden_size=ctx.hidden_size,
        intermediate_size=ctx.intermediate_size,
        gate_up_out=ctx.gate_up_out,
        logical_elem_bytes=out_2d.element_size(),
        group_size=w.group_size,
        gather_up=False,
    )
    regime, chunk_rows = _schedule.select_moe_execution_regime(rows, top_k, bytes_per_pair)
    expected_slots = (
        min(ctx.num_slots, ctx.active_slots_hint) if ctx.active_slots_hint > 0 else ctx.num_slots
    )

    if (
        ctx.target.cuda_capability_at_least(8, 0)
        and int8_backend is not None
        and _try_dispatch_sm12x_trellis_moe(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_data,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            regime=regime,
            chunk_rows=chunk_rows,
            bytes_per_pair=bytes_per_pair,
            expected_slots=expected_slots,
            up_blocks=up_blocks,
            down_blocks=down_blocks,
            num_sms=num_sms,
        )
    ):
        return

    rdna4_high_avg_m = False
    if (
        regime == "batched"
        and int8_backend is not None
        and ctx.target.is_hip_architecture(*GFX120X_ARCHITECTURES)
    ):
        from ._amd import policy as _amd_policy  # noqa: PLC0415

        rdna4_high_avg_m = (
            _schedule.cdiv(rows * top_k, max(1, expected_slots))
            > _amd_policy.RDNA4_MOE_INT8_GEMV_MAX_AVG_M
        )
    if int8_backend is not None and (regime == "prefill" or rdna4_high_avg_m):
        _dispatch_int8_prefill_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_data,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            chunk_rows=chunk_rows,
        )
        return

    if regime == "prefill":
        # Non-INT8 accelerators (e.g. SM75) fall back to chunked batched A16 GEMV.
        a16_chunk_rows = min(
            rows, _schedule.BATCH_MAX_ROWS, max(1, _schedule.BUCKET_MAX_PAIRS // max(1, top_k))
        )
        batched = a16_chunk_rows > 1
    else:
        a16_chunk_rows = chunk_rows
        batched = regime == "batched"

    up_slot_bytes = w.gate_up_qdata.numel() // max(1, ctx.num_slots)
    down_slot_bytes = w.down_qdata.numel() // max(1, ctx.num_slots)

    if (
        int8_backend is not None
        and ctx.target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        and _try_dispatch_rdna4_trellis_int8(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_data,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            batched=batched,
            chunk_rows=a16_chunk_rows,
            expected_slots=expected_slots,
            num_sms=num_sms,
            up_blocks=up_blocks,
            down_blocks=down_blocks,
            up_slot_bytes=up_slot_bytes,
            down_slot_bytes=down_slot_bytes,
        )
    ):
        return

    split_k_up = split_k_down = 1
    schedule = _policy.select_trellis_schedule(
        ctx.target, batched=batched, num_pairs=top_k, expected_slots=expected_slots
    )
    if not batched:
        active_slots = _schedule.expected_bucket_tiles(
            top_k, ctx.num_slots, ctx.active_slots_hint, batched=False
        )
        split_k_up = _schedule.select_trellis_split_k(
            num_sms,
            active_slots,
            triton.cdiv(ctx.gate_up_out, schedule.block_n),
            up_blocks,
            max(1, up_slot_bytes * active_slots),
        )
        split_k_down = _schedule.select_trellis_split_k(
            num_sms,
            active_slots,
            triton.cdiv(ctx.hidden_size, schedule.block_n),
            down_blocks,
            max(1, down_slot_bytes * active_slots),
        )

    prep_full = (
        None
        if prepared_data is None
        else (
            prepared_data.reshape(rows, ctx.hidden_size).float()
            * prepared_scale.reshape(rows, 1).float()
            if prepared_scale is not None
            else prepared_data.reshape(rows, ctx.hidden_size)
        )
    )
    for start in range(0, rows, a16_chunk_rows):
        end = min(start + a16_chunk_rows, rows)
        chunk_n = end - start
        if batched:
            num_pairs = chunk_n * top_k
            schedule = _policy.select_trellis_schedule(
                ctx.target, batched=True, num_pairs=num_pairs, expected_slots=expected_slots
            )
            weight_buckets = min(
                _schedule.max_bucket_tiles(num_pairs, ctx.num_slots, _schedule.BATCH_BLOCK_M),
                _schedule.expected_bucket_tiles(
                    num_pairs, ctx.num_slots, ctx.active_slots_hint, batched=True
                ),
            )
            active_proj_tiles = (
                min(
                    _schedule.max_bucket_tiles(num_pairs, ctx.num_slots, schedule.block_m),
                    _schedule.expected_bucket_tiles(
                        num_pairs,
                        ctx.num_slots,
                        ctx.active_slots_hint,
                        block_m=schedule.block_m,
                        batched=True,
                    ),
                )
                if schedule.use_subtile_splitk
                else weight_buckets
            )
            split_k_up = _schedule.select_trellis_split_k(
                num_sms,
                active_proj_tiles,
                triton.cdiv(ctx.gate_up_out, schedule.block_n),
                up_blocks,
                max(1, up_slot_bytes * weight_buckets),
            )
            split_k_down = _schedule.select_trellis_split_k(
                num_sms,
                active_proj_tiles,
                triton.cdiv(ctx.hidden_size, schedule.block_n),
                down_blocks,
                max(1, down_slot_bytes * weight_buckets),
            )

        _run_trellis_a16_chunk(
            ctx,
            input_2d[start:end],
            None if prep_full is None else prep_full[start:end],
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
            batched=batched,
            split_k_up=split_k_up,
            split_k_down=split_k_down,
            schedule=schedule,
        )


def _run_unquantized_chunk(
    ctx: _MoERunContext,
    input_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
) -> None:
    device = input_chunk.device
    chunk_rows = input_chunk.shape[0]
    top_k = topk_ids_chunk.shape[1]
    num_pairs = chunk_rows * top_k
    _, cast_dot_fp32 = _policy.select_unquantized_dot_options(ctx.target, input_chunk.dtype)
    schedule = _policy.select_unquantized_prefill_schedule(
        ctx.target,
        chunk_rows=chunk_rows,
        top_k=top_k,
        num_slots=ctx.num_slots,
        active_slots_hint=ctx.active_slots_hint,
        dtype=input_chunk.dtype,
    )
    w = ctx.weights

    def _gather(_buckets: PrefillBuckets) -> torch.Tensor:
        return input_chunk

    def _up(x: torch.Tensor, buckets: PrefillBuckets, mid: torch.Tensor) -> None:
        _unquantized_triton.launch_unquantized_grouped_gemm(
            x,
            w.gate_up_qdata,
            buckets,
            mid,
            out_features=ctx.gate_up_out,
            in_features=ctx.hidden_size,
            schedule=schedule,
            cast_dot_fp32=cast_dot_fp32,
            top_k=top_k,
            gather_free=True,
        )

    def _activate(mid: torch.Tensor, buckets: PrefillBuckets) -> torch.Tensor:
        act = torch.empty((num_pairs, ctx.intermediate_size), device=device, dtype=out_chunk.dtype)
        _launch_activate_rotate(
            ctx,
            mid,
            act,
            out_chunk,
            buckets.compact_to_pair,
            None,
            num_experts=num_pairs,
            num_slots=num_pairs,
            num_pairs=num_pairs,
            has_slot_map=False,
        )
        return act

    def _down(act: torch.Tensor, buckets: PrefillBuckets, down_out: torch.Tensor) -> None:
        _unquantized_triton.launch_unquantized_grouped_gemm(
            act,
            w.down_qdata,
            buckets,
            down_out,
            out_features=ctx.hidden_size,
            in_features=ctx.intermediate_size,
            schedule=schedule,
            cast_dot_fp32=cast_dot_fp32,
        )

    _run_prefill_pipeline(
        ctx,
        topk_ids_chunk,
        topk_weights_chunk,
        out_chunk,
        block_m=schedule.block_m,
        mid_dtype=torch.float32,
        gather_up_input=_gather,
        run_up=_up,
        activate=_activate,
        run_down=_down,
    )


def _dispatch_unquantized_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_data: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    bytes_per_pair = _schedule.prefill_bytes_per_pair(
        is_int8=False,
        hidden_size=ctx.hidden_size,
        intermediate_size=ctx.intermediate_size,
        gate_up_out=ctx.gate_up_out,
        logical_elem_bytes=out_2d.element_size(),
        group_size=0,
        gather_up=False,
    )
    chunk_rows = _schedule.select_prefill_chunk_rows(
        input_2d.shape[0], ids_2d.shape[1], bytes_per_pair
    )
    for active_chunk, ids_chunk, weights_chunk, out_chunk in _iter_a16_chunks(
        input_2d, ids_2d, weights_2d, out_2d, prepared_data, 0, chunk_rows
    ):
        _run_unquantized_chunk(ctx, active_chunk, ids_chunk, weights_chunk, out_chunk)


def run_moe_ffn(
    ops: _ops._MoEOperands,
    *,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute single-token, small-batch, or prefill unquantized or quantized MoE kernels on GPU."""
    inp = ops.input
    w = ops.weights
    rows = math.prod(inp.shape[:-1])
    hidden_size = inp.shape[-1]
    top_k = ops.topk_ids.shape[-1]
    result = (
        torch.empty_like(inp, memory_format=torch.contiguous_format) if ops.out is None else ops.out
    )
    out_2d = result.view(rows, hidden_size)
    input_2d = inp.reshape(rows, hidden_size)
    ids_2d = ops.topk_ids.reshape(rows, top_k).contiguous()
    weights_2d = ops.topk_weights.reshape(rows, top_k).contiguous()
    resolved_target = AcceleratorTarget.from_device(inp.device) if target is None else target

    if w.gate_up_block_scales is not None:
        assert w.down_block_scales is not None
        num_slots = w.down_block_scales.shape[0]
        intermediate_size = w.down_block_scales.shape[2] * w.down_block_size
        gate_up_out = w.gate_up_block_scales.shape[1]
    else:
        num_slots, _, intermediate_size = w.down_qdata.shape
        gate_up_out = w.gate_up_qdata.shape[1]

    ctx = _MoERunContext(
        weights=w,
        expert_to_slot=ops.expert_to_slot,
        target=resolved_target,
        accumulate=ops.accumulate,
        active_slots_hint=ops.active_slots_hint,
        num_slots=num_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_up_out=gate_up_out,
        activation=w.activation,
    )
    if w.gate_up_block_scales is not None:
        _dispatch_trellis_moe(
            ctx, input_2d, ids_2d, weights_2d, ops.prepared_data, ops.prepared_scale, out_2d
        )
    elif w.gate_up_qdata.is_floating_point():
        _dispatch_unquantized_moe(ctx, input_2d, ids_2d, weights_2d, ops.prepared_data, out_2d)
    else:
        _dispatch_int8_moe(
            ctx, input_2d, ids_2d, weights_2d, ops.prepared_data, ops.prepared_scale, out_2d
        )
    return result


def moe_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_qdata: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None = None,
    prepared_data: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    *,
    target: AcceleratorTarget | None = None,
    accumulate: bool = False,
    group_size: int = 0,
    activation_fn: str = "swiglu",
    up_first: bool = False,
    active_slots_hint: int = 0,
    gate_up_block_scales: torch.Tensor | None = None,
    down_block_scales: torch.Tensor | None = None,
    gate_up_row_offsets: torch.Tensor | None = None,
    down_row_offsets: torch.Tensor | None = None,
    gate_up_slot_offsets: torch.Tensor | None = None,
    down_slot_offsets: torch.Tensor | None = None,
    gate_up_block_size: int = 0,
    down_block_size: int = 0,
    gate_bound: float | None = None,
    up_bound: float | None = None,
) -> torch.Tensor:
    """Thin flat-argument wrapper around ``run_moe_ffn``."""
    return run_moe_ffn(
        _ops._MoEOperands(
            input,
            topk_ids,
            topk_weights,
            _ops._MoEWeightStorage(
                gate_up_qdata,
                gate_up_scale,
                down_qdata,
                down_scale,
                group_size,
                activation_fn,
                up_first,
                gate_up_block_scales,
                down_block_scales,
                gate_up_row_offsets,
                down_row_offsets,
                gate_up_slot_offsets,
                down_slot_offsets,
                gate_up_block_size,
                down_block_size,
                gate_bound,
                up_bound,
            ),
            expert_to_slot,
            prepared_data,
            prepared_scale,
            out,
            accumulate,
            active_slots_hint,
        ),
        target=target,
    )


__all__ = [
    "compile_moe_kernels",
    "moe_ffn",
]

"""Host dispatch, backend resolution, and chunk orchestration for MoE FFNs."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton

from piper_kernels._input_activations import Activation
from piper_kernels._triton import runtime
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_last_level_cache_bytes,
    device_multiprocessor_count,
)
from piper_kernels._tuning import plan_split_k
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_backend_mod
from piper_kernels.ops._linear.convrot.int8.contracts import LinearExecutionPlan
from piper_kernels.ops._linear.convrot.int8.dispatch import LinearBackend
from piper_kernels.ops._linear.convrot.trellis.contracts import default_w8a8_scratch_budget
from piper_kernels.weights._dispatch import is_slot_contiguous
from piper_kernels.weights.trellis._decode.dispatch import decode_slots_int8_out
from piper_kernels.weights.trellis._layout import uniform_3d_span_bytes

from . import _launch
from .contracts import (
    BATCH_BLOCK_M,
    ChunkRoutingOperands,
    Int8GemvPlan,
    Int8MoEPlanInputs,
    Int8PrefillInputs,
    Int8PrefillPlan,
    MoEBackend,
    MoEOperands,
    MoEWeightKind,
    MoEWeightOperands,
    PrefillBucketOperands,
    TrellisDecodePlan,
    TrellisDownFusedOperands,
    TrellisGluonOperands,
    TrellisGluonPrefillInputs,
    TrellisGluonProjPlan,
    TrellisMoEPlanInputs,
    TrellisProjLaunchOperands,
    TrellisUpSwigluOperands,
    expected_bucket_tiles,
    max_bucket_tiles,
    prefill_bytes_per_pair,
    resolve_int8_vec_u32,
    select_prefill_chunk_rows,
    select_unquantized_prefill_plan,
)

_SUPPORTED_LOGICAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_DECODE_SPLITK_MIN_WEIGHT_BYTES = 1024 * 1024
_DECODE_SPLITK_MAX_SPLITS = 8
_DECODE_SPLITK_TARGET_WAVES = 4
_DECODE_SPLITK_MIN_K_TILES = 2


def select_decode_split_k(
    num_sms: int,
    active_tiles: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> int:
    """Select wave-capped Split-K count for ConvRot INT8 and Trellis MoE decode projections."""
    base_ctas = active_tiles * out_features
    max_for_wave = (_DECODE_SPLITK_TARGET_WAVES * num_sms) // base_ctas if base_ctas > 0 else 0
    if num_sms <= 0 or weight_bytes < _DECODE_SPLITK_MIN_WEIGHT_BYTES or max_for_wave < 2:
        return 1
    return plan_split_k(
        (1, 1, 1),
        rows=active_tiles,
        cols=out_features,
        k=blocks_per_row,
        num_multiprocessors=num_sms,
        target_waves=_DECODE_SPLITK_TARGET_WAVES,
        min_k_per_split=_DECODE_SPLITK_MIN_K_TILES,
        max_splits=min(_DECODE_SPLITK_MAX_SPLITS, max_for_wave),
    )


def select_backend(target: AcceleratorTarget) -> MoEBackend | None:
    """Resolve the vendor 1-shot MoE backend for ``target``, or ``None`` if unsupported."""
    if target.is_amd_hip:
        from ._amd.backend import BACKEND as AMD_BACKEND  # noqa: PLC0415

        return AMD_BACKEND
    if target.is_nvidia_cuda:
        from ._nvidia.backend import BACKEND as NVIDIA_BACKEND  # noqa: PLC0415

        return NVIDIA_BACKEND
    return None


def resolve_gpu_target(
    device: torch.device,
    weight_format: MoEWeightKind,
) -> AcceleratorTarget | None:
    """Resolve a supported CUDA/ROCm ``AcceleratorTarget`` for ``device``."""
    del weight_format
    if device.type != "cuda" or not runtime.supports_device(device):
        return None
    target = AcceleratorTarget.from_device(device)
    return target if int8_backend_mod.supports_linear_target(target) else None


def require_gpu_target(
    device: torch.device,
    weight_format: MoEWeightKind,
) -> AcceleratorTarget:
    """Require a supported CUDA or ROCm GPU target for ``device`` or raise ``ValueError``."""
    target = resolve_gpu_target(device, weight_format)
    if target is None:
        raise ValueError(
            f"MoE FFN ({weight_format}) requires a supported CUDA or ROCm GPU, got {device}"
        )
    return target


@dataclass(frozen=True, slots=True)
class _MoERunContext:
    weights: MoEWeightOperands
    expert_to_slot: torch.Tensor | None
    target: AcceleratorTarget
    backend: MoEBackend
    accumulate: bool
    active_slots_hint: int
    num_slots: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    activation: Activation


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


def _run_prefill_pipeline[TAct](
    ctx: _MoERunContext,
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


def _run_w8a8_chunk(  # noqa: PLR0913 - shared W8A8 MoE chunk driver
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


def _run_prefill_int8_proj(  # noqa: PLR0913 - executes one INT8/Trellis prefill projection
    ctx: _MoERunContext,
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


def _is_trellis_qdata_aligned(
    qdata: torch.Tensor,
    *,
    min_bytes: int = 4,
    align_bytes: int = 4,
) -> bool:
    if qdata.ndim == 1:
        if not qdata.is_contiguous():
            return False
        span_bytes = qdata.numel()
    elif qdata.ndim == 3:
        if not is_slot_contiguous(qdata):
            return False
        if qdata.shape[0] > 1 and qdata.stride(0) % align_bytes != 0:
            return False
        span_bytes = uniform_3d_span_bytes(
            qdata.shape[0], qdata.shape[1], qdata.shape[2], qdata.stride(0)
        )
    else:
        return False
    return (
        span_bytes >= min_bytes
        and span_bytes % align_bytes == 0
        and qdata.data_ptr() % align_bytes == 0
    )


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
                    and _is_trellis_qdata_aligned(
                        w.gate_up_qdata, min_bytes=up_min_bytes, align_bytes=up_align
                    )
                ),
                down_eligible=_is_trellis_qdata_aligned(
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


def _prepare_int8_input_gpu(
    input_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    group_size: int,
    *,
    target: AcceleratorTarget,
    int8_backend: LinearBackend,
    up_prep_plan: LinearExecutionPlan | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prepared_scale is not None:
        return input_2d.contiguous(), prepared_scale.reshape(input_2d.shape[0]).contiguous()
    assert up_prep_plan is not None
    return int8_backend.prepare_input_with_plan(
        input_2d.contiguous(),
        input_2d.shape[1],
        group_size,
        execution_plan=up_prep_plan,
        target=target,
    )


def _dispatch_int8_prefill_chunks(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    int8_backend: LinearBackend,
    chunk_rows: int,
) -> None:
    rows = input_2d.shape[0]
    prep_s_full = None if prepared_scale is None else prepared_scale.reshape(rows)
    up_prep_plan = (
        None
        if prepared_scale is not None
        else int8_backend.vendor.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        inp_q_chunk, inp_s_chunk = _prepare_int8_input_gpu(
            input_2d[start:end],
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


def _int8_gemv_weights_aligned(ctx: _MoERunContext) -> bool:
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


def _dispatch_w8a8_gemv_chunks(  # noqa: PLR0913 - shared GEMV input-prep and chunk loop
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
    *,
    int8_backend: LinearBackend,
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
    up_prep_plan = (
        None
        if prepared_scale is not None
        else int8_backend.vendor.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )
    inp_q_2d, inp_s_1d = _prepare_int8_input_gpu(
        input_2d,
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
            inp_q_2d[start:end],
            inp_s_1d[start:end],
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


def _build_int8_gemv_launchers(
    ctx: _MoERunContext,
    gemv_plan: Int8GemvPlan,
    *,
    use_pdl: bool,
    up_pdl_wait: bool,
) -> tuple[
    Callable[[bool, torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor, int], None],
    Callable[[torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor, torch.Tensor], None]
    | None,
]:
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


def _dispatch_int8_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    w = ctx.weights
    int8_backend = int8_backend_mod.select_linear_backend_for_target(ctx.target)
    assert int8_backend is not None
    plan = ctx.backend.plan_int8_moe(
        Int8MoEPlanInputs(
            target=ctx.target,
            rows=input_2d.shape[0],
            top_k=ids_2d.shape[1],
            num_slots=ctx.num_slots,
            active_slots_hint=ctx.active_slots_hint,
            logical_elem_bytes=out_2d.dtype.itemsize,
            hidden_size=ctx.hidden_size,
            intermediate_size=ctx.intermediate_size,
            gate_up_out=ctx.gate_up_out,
            logical_dtype_supported=(out_2d.dtype in _SUPPORTED_LOGICAL_DTYPES),
            weights_aligned=_int8_gemv_weights_aligned(ctx),
        )
    )
    if plan.kind == "gemv":
        assert plan.gemv_plan is not None
        gemv_plan = plan.gemv_plan
        up_sched, down_sched = gemv_plan.up_schedule, gemv_plan.down_schedule
        up_step_k = 128 * resolve_int8_vec_u32(
            ctx.hidden_size, w.gate_up_qdata.data_ptr(), w.gate_up_qdata.stride(0)
        )
        down_step_k = 128 * resolve_int8_vec_u32(
            ctx.intermediate_size, w.down_qdata.data_ptr(), w.down_qdata.stride(0)
        )
        dn_cta_n = down_sched.warps_n * (
            down_sched.rows_per_warp if gemv_plan.use_fused_down else 1
        )
        use_pdl = ctx.backend.use_pdl(ctx.target)
        up_pdl_wait = use_pdl and (
            gemv_plan.batched or (prepared_scale is None and input_2d.shape[0] == 1)
        )
        launch_step, fused_down_cb = _build_int8_gemv_launchers(
            ctx, gemv_plan, use_pdl=use_pdl, up_pdl_wait=up_pdl_wait
        )
        _dispatch_w8a8_gemv_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            chunk_rows=plan.chunk_rows,
            batched=gemv_plan.batched,
            bucket_block_m=gemv_plan.bucket_block_m,
            up_geom=(
                triton.cdiv(ctx.gate_up_out, up_sched.warps_n),
                triton.cdiv(ctx.hidden_size, up_step_k),
                ctx.gate_up_out * ctx.hidden_size,
            ),
            down_geom=(
                triton.cdiv(ctx.hidden_size, dn_cta_n),
                triton.cdiv(ctx.intermediate_size, down_step_k),
                ctx.hidden_size * ctx.intermediate_size,
            ),
            launch_proj=launch_step,
            fused_down_cb=fused_down_cb,
            bucket_pdl=use_pdl and gemv_plan.batched,
            reduce_pdl=use_pdl,
        )
        return
    _dispatch_int8_prefill_chunks(
        ctx,
        input_2d,
        ids_2d,
        weights_2d,
        prepared_scale,
        out_2d,
        int8_backend=int8_backend,
        chunk_rows=plan.chunk_rows,
    )


def _build_trellis_decode_callbacks(
    ctx: _MoERunContext,
    decode_plan: TrellisDecodePlan,
    logical_dtype: torch.dtype,
    *,
    up_pdl_wait: bool,
) -> tuple[
    Callable[[bool, torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor, int], None],
    Callable[[torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor], None] | None,
    Callable[[torch.Tensor, torch.Tensor, ChunkRoutingOperands, torch.Tensor, torch.Tensor], None]
    | None,
]:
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


def _dispatch_trellis_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    w = ctx.weights
    int8_backend = int8_backend_mod.select_linear_backend_for_target(ctx.target)
    assert int8_backend is not None
    up_align, up_min_bytes, up_req_x8 = ctx.backend.trellis_qdata_alignment(w.gate_up_block_size)
    down_align, down_min_bytes, _ = ctx.backend.trellis_qdata_alignment(w.down_block_size)
    up_x_aligned = prepared_scale is None or (not up_req_x8) or input_2d.data_ptr() % 8 == 0
    plan = ctx.backend.plan_trellis_moe(
        TrellisMoEPlanInputs(
            target=ctx.target,
            rows=input_2d.shape[0],
            top_k=ids_2d.shape[1],
            num_slots=ctx.num_slots,
            active_slots_hint=ctx.active_slots_hint,
            logical_elem_bytes=out_2d.dtype.itemsize,
            hidden_size=ctx.hidden_size,
            intermediate_size=ctx.intermediate_size,
            gate_up_out=ctx.gate_up_out,
            up_block_size=w.gate_up_block_size,
            down_block_size=w.down_block_size,
            activation_fn=ctx.activation.name,
            logical_dtype_supported=(out_2d.dtype in _SUPPORTED_LOGICAL_DTYPES),
            up_aligned=(
                _is_trellis_qdata_aligned(
                    w.gate_up_qdata, min_bytes=up_min_bytes, align_bytes=up_align
                )
                and up_x_aligned
            ),
            down_aligned=_is_trellis_qdata_aligned(
                w.down_qdata, min_bytes=down_min_bytes, align_bytes=down_align
            ),
            up_qdata_align8=_is_trellis_qdata_aligned(w.gate_up_qdata, min_bytes=8, align_bytes=8),
            num_sms=device_multiprocessor_count(input_2d.device),
        )
    )
    if plan.kind == "w8a8_decode":
        assert plan.decode_plan is not None
        assert w.gate_up_block_scales is not None
        assert w.down_block_scales is not None
        decode_plan = plan.decode_plan
        use_pdl = decode_plan.use_pdl
        # Batched up_proj waits on moe_bucket_tokens_kernel (which itself waits for any preceding
        # router/prepare_input); M=1 up_proj only overlaps with internal prepare_input so a
        # preceding moe_router cannot race on topk_ids.
        up_pdl_wait = use_pdl and (
            decode_plan.batched or (prepared_scale is None and input_2d.shape[0] == 1)
        )
        launch_proj, fused_up_cb, fused_down_cb = _build_trellis_decode_callbacks(
            ctx, decode_plan, out_2d.dtype, up_pdl_wait=up_pdl_wait
        )
        _dispatch_w8a8_gemv_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_scale,
            out_2d,
            int8_backend=int8_backend,
            chunk_rows=plan.chunk_rows,
            batched=decode_plan.batched,
            bucket_block_m=decode_plan.bucket_block_m,
            up_geom=(
                decode_plan.up_n_tiles,
                w.gate_up_block_scales.shape[2],
                w.gate_up_qdata.numel() // max(1, ctx.num_slots),
            ),
            down_geom=(
                triton.cdiv(ctx.hidden_size, decode_plan.down_cta_n),
                w.down_block_scales.shape[2],
                w.down_qdata.numel() // max(1, ctx.num_slots),
            ),
            launch_proj=launch_proj,
            fused_up_cb=fused_up_cb,
            fused_down_cb=fused_down_cb,
            bucket_pdl=use_pdl and decode_plan.batched,
            reduce_pdl=use_pdl,
        )
        return
    _dispatch_int8_prefill_chunks(
        ctx,
        input_2d,
        ids_2d,
        weights_2d,
        prepared_scale,
        out_2d,
        int8_backend=int8_backend,
        chunk_rows=plan.chunk_rows,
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


def _dispatch_unquantized_moe(
    ctx: _MoERunContext,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    out_2d: torch.Tensor,
) -> None:
    bytes_per_pair = prefill_bytes_per_pair(
        is_int8=False,
        hidden_size=ctx.hidden_size,
        intermediate_size=ctx.intermediate_size,
        gate_up_out=ctx.gate_up_out,
        logical_elem_bytes=out_2d.element_size(),
    )
    rows = input_2d.shape[0]
    chunk_rows = select_prefill_chunk_rows(rows, ids_2d.shape[1], bytes_per_pair)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        _run_unquantized_chunk(
            ctx,
            input_2d[start:end].contiguous(),
            ids_2d[start:end],
            weights_2d[start:end],
            out_2d[start:end],
        )


def run_moe_ffn(
    ops: MoEOperands,
    *,
    target: AcceleratorTarget | None = None,
    backend: MoEBackend | None = None,
) -> torch.Tensor:
    """Execute single-token, small-batch, or prefill unquantized or quantized MoE kernels on GPU."""
    inp = ops.input
    w = ops.weights
    rows = math.prod(inp.shape[:-1])
    hidden_size = inp.shape[-1]
    top_k = ops.topk_ids.shape[-1]
    out_dtype = inp.dtype if ops.logical_dtype is None else ops.logical_dtype
    result = (
        torch.empty(inp.shape, device=inp.device, dtype=out_dtype) if ops.out is None else ops.out
    )
    out_2d = result.view(rows, hidden_size)
    input_2d = inp.reshape(rows, hidden_size)
    ids_2d = ops.topk_ids.reshape(rows, top_k).contiguous()
    weights_2d = ops.topk_weights.reshape(rows, top_k).contiguous()
    resolved_target = AcceleratorTarget.from_device(inp.device) if target is None else target
    resolved_backend = select_backend(resolved_target) if backend is None else backend
    if resolved_backend is None:
        raise ValueError(f"MoE FFN requires a supported CUDA or ROCm GPU, got {resolved_target}")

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
        backend=resolved_backend,
        accumulate=ops.accumulate,
        active_slots_hint=ops.active_slots_hint,
        num_slots=num_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_up_out=gate_up_out,
        activation=w.activation,
    )

    if w.gate_up_block_scales is not None:
        _dispatch_trellis_moe(ctx, input_2d, ids_2d, weights_2d, ops.prepared_scale, out_2d)
    elif w.gate_up_qdata.is_floating_point():
        _dispatch_unquantized_moe(ctx, input_2d, ids_2d, weights_2d, out_2d)
    else:
        _dispatch_int8_moe(ctx, input_2d, ids_2d, weights_2d, ops.prepared_scale, out_2d)
    return result


__all__ = [
    "require_gpu_target",
    "resolve_gpu_target",
    "run_moe_ffn",
    "select_backend",
    "select_decode_split_k",
]

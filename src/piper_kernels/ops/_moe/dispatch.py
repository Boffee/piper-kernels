"""Host dispatch, vendor backend resolution, and regime routing for MoE FFNs."""

from __future__ import annotations

import math

import torch
import triton

from piper_kernels._triton import runtime
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._validation import SUPPORTED_LOGICAL_DTYPES
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_backend_mod

from ._decode_dispatch import (
    build_int8_gemv_launchers,
    build_trellis_decode_callbacks,
    dispatch_w8a8_gemv_chunks,
    int8_gemv_weights_aligned,
    select_decode_split_k,
)
from ._prefill_dispatch import (
    dispatch_int8_prefill_chunks,
    dispatch_unquantized_moe,
)
from .contracts import (
    Int8InputPreparer,
    Int8MoEPlanInputs,
    MoEBackend,
    MoEOperands,
    MoERunOperands,
    MoEWeightKind,
    TrellisMoEPlanInputs,
    resolve_int8_vec_u32,
)
from .validation import is_trellis_qdata_aligned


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


def _make_int8_input_preparer(
    ctx: MoERunOperands,
    *,
    has_prepared_scale: bool,
) -> Int8InputPreparer:
    int8_backend = int8_backend_mod.select_linear_backend_for_target(ctx.target)
    assert int8_backend is not None
    up_prep_plan = (
        None
        if has_prepared_scale
        else int8_backend.vendor.select_execution_plan(ctx.target, in_features=ctx.hidden_size)
    )

    def _prepare(
        input_2d: torch.Tensor,
        prepared_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prepared_scale is not None:
            return input_2d.contiguous(), prepared_scale.reshape(input_2d.shape[0]).contiguous()
        assert up_prep_plan is not None
        return int8_backend.prepare_input_with_plan(
            input_2d.contiguous(),
            input_2d.shape[1],
            ctx.weights.group_size,
            execution_plan=up_prep_plan,
            target=ctx.target,
        )

    return _prepare


def _dispatch_int8_moe(
    ctx: MoERunOperands,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    w = ctx.weights
    prepare_input = _make_int8_input_preparer(ctx, has_prepared_scale=prepared_scale is not None)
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
            logical_dtype_supported=(out_2d.dtype in SUPPORTED_LOGICAL_DTYPES),
            weights_aligned=int8_gemv_weights_aligned(ctx),
            workspace_bytes=ctx.workspace_bytes,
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
        launch_step, fused_down_cb = build_int8_gemv_launchers(
            ctx, gemv_plan, use_pdl=use_pdl, up_pdl_wait=up_pdl_wait
        )
        dispatch_w8a8_gemv_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_scale,
            out_2d,
            prepare_input=prepare_input,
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
    dispatch_int8_prefill_chunks(
        ctx,
        input_2d,
        ids_2d,
        weights_2d,
        prepared_scale,
        out_2d,
        prepare_input=prepare_input,
        chunk_rows=plan.chunk_rows,
    )


def _dispatch_trellis_moe(
    ctx: MoERunOperands,
    input_2d: torch.Tensor,
    ids_2d: torch.Tensor,
    weights_2d: torch.Tensor,
    prepared_scale: torch.Tensor | None,
    out_2d: torch.Tensor,
) -> None:
    w = ctx.weights
    prepare_input = _make_int8_input_preparer(ctx, has_prepared_scale=prepared_scale is not None)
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
            logical_dtype_supported=(out_2d.dtype in SUPPORTED_LOGICAL_DTYPES),
            up_aligned=(
                is_trellis_qdata_aligned(
                    w.gate_up_qdata, min_bytes=up_min_bytes, align_bytes=up_align
                )
                and up_x_aligned
            ),
            down_aligned=is_trellis_qdata_aligned(
                w.down_qdata, min_bytes=down_min_bytes, align_bytes=down_align
            ),
            up_qdata_align8=is_trellis_qdata_aligned(w.gate_up_qdata, min_bytes=8, align_bytes=8),
            num_sms=device_multiprocessor_count(input_2d.device),
            workspace_bytes=ctx.workspace_bytes,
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
        launch_proj, fused_up_cb, fused_down_cb = build_trellis_decode_callbacks(
            ctx, decode_plan, out_2d.dtype, up_pdl_wait=up_pdl_wait
        )
        dispatch_w8a8_gemv_chunks(
            ctx,
            input_2d,
            ids_2d,
            weights_2d,
            prepared_scale,
            out_2d,
            prepare_input=prepare_input,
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
    dispatch_int8_prefill_chunks(
        ctx,
        input_2d,
        ids_2d,
        weights_2d,
        prepared_scale,
        out_2d,
        prepare_input=prepare_input,
        chunk_rows=plan.chunk_rows,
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

    ctx = MoERunOperands(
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
        workspace_bytes=ops.workspace_bytes,
    )

    if w.gate_up_block_scales is not None:
        _dispatch_trellis_moe(ctx, input_2d, ids_2d, weights_2d, ops.prepared_scale, out_2d)
    elif w.gate_up_qdata.is_floating_point():
        dispatch_unquantized_moe(ctx, input_2d, ids_2d, weights_2d, out_2d)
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

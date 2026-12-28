"""Shared host orchestration, vendor routing, and kernel launches for ``moe_router``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import rdna4_wave32_grid_x, warp32_row_chunks
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._validation import autocast_disabled
from piper_kernels.weights._convrot.int8.dispatch import rotate_quantize_input

from . import kernels
from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import (
    MoERouterBackend,
    MoERouterInputs,
    MoERouterPlan,
    MoERouterTopKPlan,
)
from .reference import moe_router_topk_reference
from .validation import MoERouterScoring


def _require_router_target(device: torch.device) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(f"moe_router requires a supported CUDA or ROCm GPU, got {device}")
    return target


def select_moe_router_plan(
    target: AcceleratorTarget,
    inputs: MoERouterInputs,
    *,
    num_multiprocessors: int = 0,
    backend: MoERouterBackend | None = None,
) -> MoERouterPlan:
    """Resolve the vendor ``moe_router`` execution plan for ``target`` and ``inputs``."""
    if backend is not None:
        return backend.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    if target.is_amd_hip:
        return _AMD_VENDOR.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    raise ValueError(f"moe_router has no native backend for {target}")


def _flatten_input_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _prep_launch_args(
    partials: torch.Tensor,
    *,
    prep_qdata: torch.Tensor | None,
    prep_scale: torch.Tensor | None,
    convrot_group_size: int,
    convrot_input_scale: torch.Tensor | None,
    hidden_size: int,
    num_warps: int,
    target: AcceleratorTarget,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Resolve ``(prep_chunks, q_arg, sc_arg, st_arg, kwargs)`` for L0 warp32 row prep."""
    prep_chunks = (
        warp32_row_chunks(target, hidden_size, num_warps, convrot_group_size)
        if (prep_qdata is not None and prep_scale is not None)
        else 0
    )
    if prep_chunks == 0 or prep_qdata is None or prep_scale is None:
        return (
            0,
            partials,
            partials,
            partials,
            {
                "group_size": 256,
                "prep_block_size": 1024,
                "prep_chunks": 0,
                "has_static_scale": False,
                "accelerator_backend": target.backend,
            },
        )
    return (
        prep_chunks,
        prep_qdata,
        prep_scale,
        prep_scale if convrot_input_scale is None else convrot_input_scale,
        {
            "group_size": convrot_group_size,
            "prep_block_size": num_warps * 256,
            "prep_chunks": prep_chunks,
            "has_static_scale": convrot_input_scale is not None,
            "accelerator_backend": target.backend,
        },
    )


def _project_logits_blas(
    x_2d: torch.Tensor,
    x_f32: torch.Tensor | None,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if x_2d.dtype is w.dtype:
        if x_2d.dtype is torch.float32:
            return torch.mm(x_2d, w.T), x_f32
        return torch.mm(x_2d, w.T, out_dtype=torch.float32), x_f32
    if x_f32 is None:
        x_f32 = x_2d.to(torch.float32)
    return torch.mm(x_f32, w.T), x_f32


def _topk_epilogue_args(
    partials: torch.Tensor,
    *,
    rows: int,
    top_k: int,
    num_shared_experts: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    topk_plan: MoERouterTopKPlan,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    dict[str, object],
]:
    """Allocate top-k outputs and assemble bias/correction pointers and constexpr kwargs."""
    total_k = top_k + num_shared_experts
    device = partials.device
    return (
        torch.empty((rows, total_k), dtype=torch.int32, device=device),
        torch.empty((rows, total_k), dtype=torch.float32, device=device),
        partials if bias is None else bias,
        partials if correction_bias is None else correction_bias,
        0 if bias is None else bias.stride(0),
        0 if correction_bias is None else correction_bias.stride(0),
        {
            "block_e": topk_plan.block_e,
            "block_k_out": topk_plan.block_k,
            "block_s": topk_plan.block_s,
            "is_sigmoid": scoring == "sigmoid",
            "renormalize": renormalize,
            "has_bias": bias is not None,
            "has_corr": correction_bias is not None,
            "has_shared": num_shared_experts > 0,
        },
    )


def _launch_router_stage2_topk(  # noqa: PLR0913 - validated Stage-2 router ABI
    partials: torch.Tensor,
    *,
    x_2d: torch.Tensor,
    shared_gate_weight: torch.Tensor | None,
    sg_from_partials: bool,
    num_experts: int,
    top_k: int,
    num_shared_experts: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    topk_plan: MoERouterTopKPlan,
    use_pdl: bool,
    wave32_prep_grid: bool,
    fence_opts: dict[str, object],
    target: AcceleratorTarget,
    prep_qdata: torch.Tensor | None = None,
    prep_scale: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Launch Stage-2 reduction + ``tl.topk`` over contiguous ``(rows, split_k, cols)`` partials."""
    rows, split_k, _ = partials.shape
    hidden_size = x_2d.shape[1]
    device = partials.device
    topk_ids, topk_weights, bias_arg, corr_arg, stride_b, stride_c, topk_kwargs = (
        _topk_epilogue_args(
            partials,
            rows=rows,
            top_k=top_k,
            num_shared_experts=num_shared_experts,
            bias=bias,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            topk_plan=topk_plan,
        )
    )
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    if shared_gate_weight is None:
        sg_mode = kernels.SG_MODE_NONE
    elif sg_from_partials:
        sg_mode = kernels.SG_MODE_PARTIALS
    else:
        sg_mode = kernels.SG_MODE_FUSED

    prep_chunks, q_arg, sc_arg, st_arg, prep_kwargs = _prep_launch_args(
        partials,
        prep_qdata=prep_qdata,
        prep_scale=prep_scale,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
        hidden_size=hidden_size,
        num_warps=topk_plan.num_warps,
        target=target,
    )
    need_x = sg_mode == kernels.SG_MODE_FUSED or prep_chunks > 0
    x_arg = x_2d if need_x else partials
    stride_xm, stride_xk = (x_2d.stride(0), x_2d.stride(1)) if need_x else (0, 0)
    if sg_mode == kernels.SG_MODE_FUSED and shared_gate_weight is not None:
        sw_arg = shared_gate_weight
        stride_swe, stride_swk = shared_gate_weight.stride(0), shared_gate_weight.stride(1)
        block_sg_k = topk_plan.block_sg_k
    else:
        sw_arg = partials
        stride_swe = stride_swk = 0
        block_sg_k = 64
    sg_k_contiguous = (
        (stride_xk == 1 and (sg_mode != kernels.SG_MODE_FUSED or stride_swk == 1))
        if need_x
        else True
    )

    pdl_opts = {"launch_pdl": True} if use_pdl else {}
    grid_x = (
        rdna4_wave32_grid_x(
            rows,
            topk_plan.num_warps,
            target=target,
            num_wgps=device_multiprocessor_count(device),
        )
        if (prep_chunks > 0 and wave32_prep_grid)
        else rows
    )

    with device_context(device):
        kernels.moe_router_reduce_topk_kernel[(grid_x,)](
            partials,
            x_arg,
            sw_arg,
            bias_arg,
            corr_arg,
            topk_ids,
            topk_weights,
            q_arg,
            sc_arg,
            st_arg,
            rows,
            num_experts,
            hidden_size,
            top_k,
            num_shared_experts,
            num_shared_gates,
            stride_xm,
            stride_xk,
            stride_swe,
            stride_swk,
            stride_b,
            stride_c,
            float(scaling_factor),
            split_k=split_k,
            block_sg_k=block_sg_k,
            sg_mode=sg_mode,
            sg_k_contiguous=sg_k_contiguous,
            use_pdl=use_pdl,
            **topk_kwargs,
            **prep_kwargs,
            num_warps=topk_plan.num_warps,
            **pdl_opts,
            **fence_opts,
        )
    return topk_ids, topk_weights, prep_chunks > 0


def _launch_router_stage1_tc(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    partials: torch.Tensor,
    *,
    plan: MoERouterPlan,
    q_arg: torch.Tensor,
    sc_arg: torch.Tensor,
    st_arg: torch.Tensor,
    prep_chunks: int,
    prep_kwargs: dict[str, object],
    fence_opts: dict[str, object],
) -> None:
    assert plan.splitk is not None
    splitk_plan = plan.splitk
    rows, hidden_size = x_2d.shape
    num_experts = weight.shape[0]
    num_m_tiles = triton.cdiv(rows, splitk_plan.block_m)
    num_e_tiles = triton.cdiv(num_experts, splitk_plan.block_n)
    k_contiguous = x_2d.stride(1) == 1 and weight.stride(1) == 1
    k_aligned = hidden_size % splitk_plan.block_k == 0
    grid = (
        (num_e_tiles * splitk_plan.split_k * num_m_tiles + rows,)
        if prep_chunks > 0
        else (num_e_tiles, splitk_plan.split_k, num_m_tiles)
    )
    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan.use_pdl else {}
    with device_context(x_2d.device):
        kernels.moe_router_splitk_tc_kernel[grid](
            x_2d,
            weight,
            partials,
            q_arg,
            sc_arg,
            st_arg,
            rows,
            num_experts,
            hidden_size,
            num_e_tiles,
            x_2d.stride(0),
            x_2d.stride(1),
            weight.stride(0),
            weight.stride(1),
            split_k=splitk_plan.split_k,
            block_m=splitk_plan.block_m,
            block_n=splitk_plan.block_n,
            block_k=splitk_plan.block_k,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            use_pdl=plan.use_pdl,
            **prep_kwargs,
            num_warps=splitk_plan.num_warps,
            num_stages=splitk_plan.num_stages,
            **pdl_opts,
            **fence_opts,
        )


def _launch_router_stage1_simt(  # noqa: PLR0913 - validated Stage-1 SIMT ABI
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    shared_gate_weight: torch.Tensor | None,
    partials: torch.Tensor,
    *,
    total_cols: int,
    plan: MoERouterPlan,
    top_k: int,
    num_shared_experts: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    q_arg: torch.Tensor,
    sc_arg: torch.Tensor,
    st_arg: torch.Tensor,
    prep_chunks: int,
    prep_kwargs: dict[str, object],
    fence_opts: dict[str, object],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    assert plan.splitk is not None
    assert plan.topk is not None
    splitk_plan = plan.splitk
    rows, hidden_size = x_2d.shape
    num_experts = weight.shape[0]
    has_shared_gate = shared_gate_weight is not None
    sw_arg = weight if shared_gate_weight is None else shared_gate_weight
    stride_swe = 0 if shared_gate_weight is None else shared_gate_weight.stride(0)
    stride_swk = 0 if shared_gate_weight is None else shared_gate_weight.stride(1)
    k_contiguous = (
        x_2d.stride(1) == 1 and weight.stride(1) == 1 and (not has_shared_gate or stride_swk == 1)
    )
    k_aligned = hidden_size % splitk_plan.block_k == 0
    num_m_tiles = triton.cdiv(rows, splitk_plan.block_m)
    grid = (
        (total_cols * splitk_plan.split_k * num_m_tiles + rows,)
        if prep_chunks > 0
        else (total_cols, splitk_plan.split_k, num_m_tiles)
    )
    if plan.fuse_topk:
        topk_ids, topk_weights, bias_arg, corr_arg, stride_b, stride_c, topk_kwargs = (
            _topk_epilogue_args(
                partials,
                rows=rows,
                top_k=top_k,
                num_shared_experts=num_shared_experts,
                bias=bias,
                scoring=scoring,
                renormalize=renormalize,
                correction_bias=correction_bias,
                topk_plan=plan.topk,
            )
        )
        topk_kwargs["fuse_topk"] = True
    else:
        topk_ids: torch.Tensor | None = None
        topk_weights: torch.Tensor | None = None
        bias_arg = corr_arg = partials
        stride_b = stride_c = 0
        topk_kwargs = {"fuse_topk": False}
    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan.use_pdl else {}
    with device_context(x_2d.device):
        done_cnt = (
            acquire_last_cta_counters(x_2d.device, num_m_tiles) if plan.fuse_topk else partials
        )
        kernels.moe_router_splitk_simt_kernel[grid](
            x_2d,
            weight,
            sw_arg,
            partials,
            done_cnt,
            bias_arg,
            corr_arg,
            partials if topk_ids is None else topk_ids,
            partials if topk_weights is None else topk_weights,
            q_arg,
            sc_arg,
            st_arg,
            rows,
            num_experts,
            total_cols,
            hidden_size,
            top_k,
            num_shared_experts,
            x_2d.stride(0),
            x_2d.stride(1),
            weight.stride(0),
            weight.stride(1),
            stride_swe,
            stride_swk,
            stride_b,
            stride_c,
            float(scaling_factor),
            split_k=splitk_plan.split_k,
            block_m=splitk_plan.block_m,
            block_k=splitk_plan.block_k,
            has_shared_gate=has_shared_gate,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            use_pdl=plan.use_pdl,
            **prep_kwargs,
            **topk_kwargs,
            num_warps=splitk_plan.num_warps,
            num_stages=splitk_plan.num_stages,
            **pdl_opts,
            **fence_opts,
        )
    return topk_ids, topk_weights


def _launch_router_splitk(  # noqa: PLR0913 - Split-K router orchestration
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    plan: MoERouterPlan,
    target: AcceleratorTarget,
    top_k: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    num_shared_experts: int,
    shared_gate_weight: torch.Tensor | None,
    fence_opts: dict[str, object],
    prep_qdata: torch.Tensor | None = None,
    prep_scale: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Launch Split-K TC/WMMA or SIMT projection with fused or Stage-2 reduction & top-k."""
    assert plan.splitk is not None
    assert plan.topk is not None
    splitk_plan = plan.splitk
    assert not plan.fuse_topk or (splitk_plan.mode == "simt" and splitk_plan.block_m == 1)
    rows, hidden_size = x_2d.shape
    num_experts = weight.shape[0]
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    total_cols = num_experts if splitk_plan.mode == "tc" else num_experts + num_shared_gates
    partials = torch.empty(
        (rows, splitk_plan.split_k, total_cols), dtype=torch.float32, device=x_2d.device
    )
    prep_chunks, q_arg, sc_arg, st_arg, prep_kwargs = _prep_launch_args(
        partials,
        prep_qdata=prep_qdata,
        prep_scale=prep_scale,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
        hidden_size=hidden_size,
        num_warps=splitk_plan.num_warps,
        target=target,
    )

    if splitk_plan.mode == "tc":
        _launch_router_stage1_tc(
            x_2d,
            weight,
            partials,
            plan=plan,
            q_arg=q_arg,
            sc_arg=sc_arg,
            st_arg=st_arg,
            prep_chunks=prep_chunks,
            prep_kwargs=prep_kwargs,
            fence_opts=fence_opts,
        )
    else:
        fused_ids, fused_wts = _launch_router_stage1_simt(
            x_2d,
            weight,
            shared_gate_weight,
            partials,
            total_cols=total_cols,
            plan=plan,
            top_k=top_k,
            num_shared_experts=num_shared_experts,
            bias=bias,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=scaling_factor,
            q_arg=q_arg,
            sc_arg=sc_arg,
            st_arg=st_arg,
            prep_chunks=prep_chunks,
            prep_kwargs=prep_kwargs,
            fence_opts=fence_opts,
        )
        if fused_ids is not None and fused_wts is not None:
            return fused_ids, fused_wts, prep_chunks > 0

    ids_2d, weights_2d, _ = _launch_router_stage2_topk(
        partials,
        x_2d=x_2d,
        shared_gate_weight=shared_gate_weight,
        sg_from_partials=(splitk_plan.mode == "simt"),
        num_experts=num_experts,
        top_k=top_k,
        num_shared_experts=num_shared_experts,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=scaling_factor,
        topk_plan=plan.topk,
        use_pdl=plan.use_pdl,
        wave32_prep_grid=plan.wave32_prep_grid,
        fence_opts=fence_opts,
        target=target,
    )
    return ids_2d, weights_2d, prep_chunks > 0


def moe_router_dispatch(  # noqa: PLR0913 - validated custom_op tensor surface
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int = 0,
    shared_gate_weight: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    backend: MoERouterBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused MoE routing (and optional ConvRot INT8 activation prep) on GPU."""
    leading = input.shape[:-1]
    hidden_size = input.shape[-1]
    device = input.device
    target = _require_router_target(device)
    rows = math.prod(leading)
    total_k = top_k + num_shared_experts
    if convrot_group_size > 0:
        prep_qdata = torch.empty((rows, hidden_size), dtype=torch.int8, device=device)
        prep_scale = torch.empty((rows,), dtype=torch.float32, device=device)
    else:
        prep_qdata = torch.empty((0,), dtype=torch.int8, device=device)
        prep_scale = torch.empty((0,), dtype=torch.float32, device=device)

    def _finish(
        ids_2d: torch.Tensor, weights_2d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_out = ids_2d.view(*leading, total_k)
        wts_out = weights_2d.view(*leading, total_k)
        if convrot_group_size > 0:
            return (
                ids_out,
                wts_out,
                prep_qdata.view(*leading, hidden_size),
                prep_scale.view(leading),
            )
        return ids_out, wts_out, prep_qdata, prep_scale

    if rows == 0:
        return _finish(
            torch.empty((0, total_k), dtype=torch.int32, device=device),
            torch.empty((0, total_k), dtype=torch.float32, device=device),
        )

    num_experts = weight.shape[0]
    x_2d = _flatten_input_2d(input)
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    plan = select_moe_router_plan(
        target,
        MoERouterInputs(
            rows=rows,
            num_experts=num_experts,
            hidden_size=hidden_size,
            top_k=top_k,
            num_shared_experts=num_shared_experts,
            num_shared_gates=num_shared_gates,
            is_same_16bit=(
                x_2d.dtype in (torch.float16, torch.bfloat16) and weight.dtype is x_2d.dtype
            ),
            has_fp32_routed_weight=weight.dtype is torch.float32,
            has_fp32_shared_gate=(
                shared_gate_weight is not None and shared_gate_weight.dtype is torch.float32
            ),
        ),
        num_multiprocessors=device_multiprocessor_count(device),
        backend=backend,
    )
    fence_opts = lds_only_fence_options(plan.lds_only_fences)
    q_arg = prep_qdata if convrot_group_size > 0 else None
    sc_arg = prep_scale if convrot_group_size > 0 else None

    if plan.splitk is not None:
        ids_2d, weights_2d, prep_done = _launch_router_splitk(
            x_2d,
            weight,
            plan=plan,
            target=target,
            top_k=top_k,
            bias=bias,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=scaling_factor,
            num_shared_experts=num_shared_experts,
            shared_gate_weight=shared_gate_weight,
            fence_opts=fence_opts,
            prep_qdata=q_arg,
            prep_scale=sc_arg,
            convrot_group_size=convrot_group_size,
            convrot_input_scale=convrot_input_scale,
        )
    else:
        with autocast_disabled(device):
            logits, x_f32 = _project_logits_blas(x_2d, None, weight)
            if plan.topk is None:
                shared_logits = (
                    None
                    if shared_gate_weight is None
                    else _project_logits_blas(x_2d, x_f32, shared_gate_weight)[0]
                )
                ids_2d, weights_2d = moe_router_topk_reference(
                    logits,
                    top_k=top_k,
                    bias=bias,
                    scoring=scoring,
                    renormalize=renormalize,
                    correction_bias=correction_bias,
                    scaling_factor=scaling_factor,
                    num_shared_experts=num_shared_experts,
                    shared_logits=shared_logits,
                )
                prep_done = False
            else:
                ids_2d, weights_2d, prep_done = _launch_router_stage2_topk(
                    logits.contiguous().unsqueeze(1),
                    x_2d=x_2d,
                    shared_gate_weight=shared_gate_weight,
                    sg_from_partials=False,
                    num_experts=num_experts,
                    top_k=top_k,
                    num_shared_experts=num_shared_experts,
                    bias=bias,
                    scoring=scoring,
                    renormalize=renormalize,
                    correction_bias=correction_bias,
                    scaling_factor=scaling_factor,
                    topk_plan=plan.topk,
                    use_pdl=False,
                    wave32_prep_grid=plan.wave32_prep_grid,
                    fence_opts=fence_opts,
                    target=target,
                    prep_qdata=q_arg,
                    prep_scale=sc_arg,
                    convrot_group_size=convrot_group_size,
                    convrot_input_scale=convrot_input_scale,
                )

    if convrot_group_size > 0 and not prep_done:
        rotate_quantize_input(
            x_2d.contiguous(),
            prep_qdata,
            prep_scale,
            convrot_group_size,
            input_scale=convrot_input_scale,
            target=target,
        )
    return _finish(ids_2d, weights_2d)


__all__ = [
    "moe_router_dispatch",
    "select_moe_router_plan",
]

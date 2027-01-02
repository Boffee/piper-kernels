"""Shared host orchestration, vendor backend routing, and kernel launches for Hyper-Connections."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
import triton
from torch.autograd import forward_ad

from piper_kernels._norm import (
    collapse_1d_elem_stride,
    collapse_2d_row_stride,
    collapse_outer_dims_with_residual,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.runtime import (
    acquire_last_cta_counters,
    device_context,
    supports_device,
)
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import row_reduction_num_warps
from piper_kernels._validation import autocast_disabled, in_fake_mode
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from ._hc_int8_dispatch import (
    hc_prepare_linear_fallback,
    linear_for_hc_weight,
    run_hc_prepare_int8,
)
from ._stream_dispatch import (
    can_launch_stream_combine,
    can_launch_stream_step,
    resolve_hc_target,
    select_row_block_h,
    stream_combine_triton,
    stream_step_triton,
)
from .contracts import (
    HC_PREPARE_MAX_STREAMS,
    MHC_RMS_PROJ_MAX_STREAMS,
    HcPrepareInputs,
    HcPrepareM1Plan,
    HcPrepareTcPlan,
    HyperConnectionsBackend,
    MhcRmsProjInputs,
)
from .kernels import (
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_gate_mix_kernel,
    hc_prologue_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
    mhc_rms_proj_kernel,
    mhc_sinkhorn_kernel,
    stream_combine_kernel,
)
from .reference import hc_prologue_reference
from .validation import HcPrologue, SinkhornMode

_PROLOGUE_SINGLE_PASS_MAX_DIM = 8192
_PROLOGUE_TWO_PASS_BLOCK_D = 1024


def resolve_backend(
    target: AcceleratorTarget,
    backend: HyperConnectionsBackend | None = None,
) -> HyperConnectionsBackend:
    """Return ``backend`` or the default vendor planner for ``target``."""
    if backend is not None:
        return backend
    if target.is_nvidia_cuda:
        from ._nvidia.backend import BACKEND  # noqa: PLC0415

        return BACKEND
    if target.is_amd_hip:
        from ._amd.backend import BACKEND  # noqa: PLC0415

        return BACKEND
    raise ValueError(f"hyper_connections has no native backend for {target}")


def _select_prologue_schedule(hidden_dim: int) -> tuple[bool, int, int]:
    if hidden_dim > _PROLOGUE_SINGLE_PASS_MAX_DIM:
        return False, _PROLOGUE_TWO_PASS_BLOCK_D, 4
    block_d = max(16, triton.next_power_of_2(hidden_dim))
    return True, block_d, row_reduction_num_warps(block_d)


def _can_launch_hc_prologue(x: torch.Tensor, prologue: HcPrologue) -> bool:
    hidden_dim = x.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0 or x.stride(-1) != 1:
        return False
    residual = prologue.residual
    residual_scale = prologue.residual_scale
    if residual is not None and residual.stride(-1) != 1:
        return False
    if residual_scale is not None:
        assert residual is not None
        return (
            collapse_outer_dims_with_residual(residual, None, None) is not None
            and collapse_2d_row_stride(x) is not None
            and collapse_1d_elem_stride(residual_scale) is not None
        )
    return collapse_outer_dims_with_residual(x, None, residual) is not None


def _launch_hc_prologue_triton(
    x: torch.Tensor,
    prologue: HcPrologue,
) -> torch.Tensor:
    residual = prologue.residual
    residual_scale = prologue.residual_scale
    norm = prologue.norm
    weight = None if norm is None else norm._weight
    apply_norm = norm is not None
    out_shape = residual.shape if residual is not None else x.shape

    if residual_scale is not None:
        assert residual is not None
        collapsed = collapse_outer_dims_with_residual(residual, None, None)
        assert collapsed is not None
        total_rows, is_2d_strided, n1, n2, sr0, sr1, sr2, *_ = collapsed
        sx_tok = collapse_2d_row_stride(x)
        assert sx_tok is not None
        sx0: int | torch.SymInt = 0
        sx1: int | torch.SymInt = 0
        sx2: int | torch.SymInt = sx_tok
    else:
        collapsed = collapse_outer_dims_with_residual(x, None, residual)
        assert collapsed is not None
        total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, sr0, sr1, sr2, *_ = collapsed

    if weight is not None and weight.ndim == 2:
        num_groups: int | torch.SymInt = weight.shape[0]
        sw_group: int | torch.SymInt = weight.stride(0)
        sw: int | torch.SymInt = weight.stride(1)
    else:
        num_groups = (
            residual.shape[-2] if (residual_scale is not None and residual is not None) else 1
        )
        sw_group = 0
        sw = weight.stride(0) if weight is not None else 0

    srs_row = collapse_1d_elem_stride(residual_scale) if residual_scale is not None else 0
    assert srs_row is not None

    hidden_dim = int(x.shape[-1])
    if not apply_norm:
        assert residual is not None
        output = residual
    else:
        output = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    single_pass, block_d, num_warps = _select_prologue_schedule(hidden_dim)
    reloads_residual = (not single_pass) and (residual is not None) and apply_norm
    fence_opts = lds_only_fence_options(
        AcceleratorTarget.from_device(x.device), allow=not reloads_residual
    )
    eps = 1e-6 if norm is None else norm._eps_value
    weight_offset = 0.0 if norm is None else norm._weight_offset_value
    has_weight = weight is not None
    with device_context(x.device):
        hc_prologue_kernel[(total_rows,)](
            x,
            residual if residual is not None else output,
            residual_scale if residual_scale is not None else x,
            weight if weight is not None else x,
            output,
            hidden_dim,
            num_groups,
            n1,
            n2,
            sx0,
            sx1,
            sx2,
            sr0,
            sr1,
            sr2,
            srs_row,
            sw_group,
            sw,
            hidden_dim,
            eps,
            weight_offset,
            is_2d_strided=is_2d_strided,
            has_residual=residual is not None,
            has_residual_scale=residual_scale is not None,
            res_scale_hc_sigmoid=prologue.residual_scale_mode == "hc_sigmoid",
            has_weight=has_weight,
            is_grouped_weight=weight is not None and weight.ndim == 2,
            single_pass=single_pass,
            block_d=block_d,
            apply_norm=apply_norm,
            num_warps=num_warps,
            **fence_opts,
        )
    return output


def apply_hc_prologue_standalone(x: torch.Tensor, prologue: HcPrologue) -> torch.Tensor:
    """Materialize ``residual`` / per-stream ``rms_norm`` prologue outside ConvRot INT8 Stage 1."""
    residual = prologue.residual
    apply_norm = prologue.norm is not None
    out_shape = residual.shape if residual is not None else x.shape

    all_tensors = (x, *prologue.tensors())
    needs_grad = (torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)) or any(
        forward_ad.unpack_dual(t).tangent is not None for t in all_tensors
    )
    is_empty = x.numel() == 0 or (residual is not None and residual.numel() == 0)
    if (x.device.type == "meta" or is_empty) and not needs_grad:
        if not apply_norm and residual is not None:
            return residual
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)

    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and in_fake_mode(all_tensors)
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (is_compiling or supports_device(x.device))
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok:
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            prologue = prologue.resolve_neg_conj()
        if _can_launch_hc_prologue(x, prologue):
            return _launch_hc_prologue_triton(x, prologue)

    return hc_prologue_reference(
        x,
        residual=prologue.residual,
        residual_scale=prologue.residual_scale,
        residual_scale_mode=prologue.residual_scale_mode,
        norm=prologue.norm,
    )


def can_launch_hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> bool:
    """Return whether ``hc_gate_mix_kernel`` can launch zero-copy for ``gate`` and ``x``."""
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0:
        return False
    if not isinstance(num_groups, torch.SymInt) and num_groups <= 0:
        return False
    if x.stride(-1) != 1 or gate.stride(-1) != 1:
        return False
    gate_view = gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
    return (
        collapse_2d_row_stride(x, trailing_dims=2) is not None
        and collapse_2d_row_stride(gate_view, trailing_dims=2) is not None
    )


def hc_gate_mix_triton(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Launch fused pure-Triton ``(sigmoid(gate) * x).mean(dim=-2)`` on ``x.device``."""
    resolve_hc_target(x.device, op_name="hc_gate_mix")
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    gate_view = gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
    sx_row = collapse_2d_row_stride(x, trailing_dims=2)
    sg_row = collapse_2d_row_stride(gate_view, trailing_dims=2)
    assert sx_row is not None
    assert sg_row is not None

    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    out = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=x.device)
    hidden_int = int(hidden_dim)
    block_h, num_warps = select_row_block_h(total_rows, hidden_dim=hidden_int, device=x.device)

    static_groups = (
        int(num_groups) if (not isinstance(num_groups, torch.SymInt) and num_groups <= 8) else 0
    )
    grid = (total_rows, triton.cdiv(hidden_int, block_h))
    with device_context(x.device):
        hc_gate_mix_kernel[grid](
            gate_view,
            x,
            out,
            total_rows,
            num_groups,
            hidden_int,
            sg_row,
            gate_view.stride(-2),
            sx_row,
            x.stride(-2),
            hidden_int,
            static_groups=static_groups,
            block_h=block_h,
            num_warps=num_warps,
        )
    return out


def can_launch_hc_prepare(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
) -> bool:
    """Return whether the fused Triton ``hc_prepare`` path can launch zero-copy."""
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    rank = down_weight.shape[0]
    static_ok = (
        not isinstance(num_streams, torch.SymInt)
        and not isinstance(hidden_dim, torch.SymInt)
        and not isinstance(rank, torch.SymInt)
        and 1 <= num_streams <= HC_PREPARE_MAX_STREAMS
        and hidden_dim > 0
        and rank > 0
    )
    layout_ok = (
        static_ok
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and down_weight.stride(1) == 1
        and up_weight.stride(1) == 1
        and (inject_weight is None or inject_weight.stride(1) == 1)
        and collapse_2d_row_stride(x, trailing_dims=2) is not None
        and all(b is None or b.stride(0) == 1 for b in (down_bias, up_bias, inject_bias))
    )
    if not layout_ok:
        return False

    leading_shape = x.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    is_m1 = (not torch.compiler.is_compiling()) and (
        not isinstance(total_rows, torch.SymInt) and total_rows == 1
    )
    if is_m1:
        # M=1 vector GEMV accumulates in FP32 and supports FP16/BF16/FP32 and mixed FP32 weights,
        # provided down_weight and inject_weight share one pointer dtype for tl.where selection.
        return inject_weight is None or inject_weight.dtype is down_weight.dtype
    # Small-batch Tensor-Core/WMMA path requires uniform FP16/BF16 weights matching x.dtype.
    return (
        x.dtype in (torch.float16, torch.bfloat16)
        and down_weight.dtype is x.dtype
        and up_weight.dtype is x.dtype
        and (inject_weight is None or inject_weight.dtype is x.dtype)
    )


def _linear_bf16_or_fp32_bias(
    x_flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute ``(x_flat @ weight^T) * scale + bias`` in FP32 when scaling or FP32 bias."""
    if scale is None:
        if bias is not None and bias.dtype is torch.float32:
            out_2d = torch.mm(
                x_flat.reshape(-1, x_flat.shape[-1]),
                weight.transpose(0, 1),
                out_dtype=torch.float32,
            )
            return (out_2d + bias).reshape(*x_flat.shape[:-1], weight.shape[0])
        return F.linear(x_flat, weight, bias)
    if x_flat.dtype is torch.float32:
        out = F.linear(x_flat, weight, None) * scale
        return out if bias is None else out + bias
    out_2d = (
        torch.mm(
            x_flat.reshape(-1, x_flat.shape[-1]),
            weight.transpose(0, 1),
            out_dtype=torch.float32,
        )
        * scale
    )
    if bias is not None:
        out_2d = out_2d + bias.to(torch.float32)
    return out_2d.reshape(*x_flat.shape[:-1], weight.shape[0])


def _hc_prepare_blas_prefill(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    down_scale: float | None,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute-bound prefill path delegating GEMMs to BLAS and mixing via ``hc_gate_mix``."""
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    flat_dim = num_streams * hidden_dim
    with autocast_disabled(x.device):
        if x.dtype is torch.float16:
            # Keep FP16 bottleneck & gate outputs in FP32 via out_dtype=float32 and per-row
            # dynamic rescaling so values > 65,504 never overflow before up_proj / sigmoid.
            x_2d = x.reshape(-1, flat_dim)
            h_low = torch.mm(x_2d, down_weight.transpose(0, 1), out_dtype=torch.float32)
            if down_scale is not None:
                h_low = h_low * down_scale
            if down_bias is not None:
                h_low = h_low + down_bias.to(torch.float32)
            if use_silu:
                h_low = F.silu(h_low)
            h_scale = torch.clamp(h_low.abs().amax(dim=-1, keepdim=True) * (1.0 / 32768.0), min=1.0)
            h_scaled = (h_low / h_scale).to(torch.float16)
            gate = torch.mm(h_scaled, up_weight.transpose(0, 1), out_dtype=torch.float32) * h_scale
            if up_bias is not None:
                gate = gate + up_bias.to(torch.float32)
            branch_in = gate_mix_fn(gate.reshape(*leading_shape, flat_dim), x)
            if inject_weight is None:
                return branch_in
            inject_logits = torch.mm(x_2d, inject_weight.transpose(0, 1), out_dtype=torch.float32)
            if inject_bias is not None:
                inject_logits = inject_logits + inject_bias.to(torch.float32)
            return branch_in, inject_logits.to(x.dtype).reshape(*leading_shape, num_streams)

        x_flat = x.reshape(*leading_shape, flat_dim)
        h_low = _linear_bf16_or_fp32_bias(x_flat, down_weight, down_bias, scale=down_scale)
        if use_silu:
            h_low = F.silu(h_low)
        if h_low.dtype is not x.dtype:
            h_low = h_low.to(x.dtype)
        gate = _linear_bf16_or_fp32_bias(h_low, up_weight, up_bias)
        branch_in = gate_mix_fn(gate, x)
        if inject_weight is None:
            return branch_in
        inject_logits = _linear_bf16_or_fp32_bias(x_flat, inject_weight, inject_bias)
        if inject_logits.dtype is not x.dtype:
            inject_logits = inject_logits.to(x.dtype)
        return branch_in, inject_logits


@dataclass(frozen=True, slots=True)
class _HcOperands:
    """Unpacked validated operands shared by ``M=1`` and small-batch TC ``hc_prepare`` launchers."""

    x: torch.Tensor
    down_weight: torch.Tensor
    up_weight: torch.Tensor
    w_inj_arg: torch.Tensor
    sw_inj_row: int
    down_b_arg: torch.Tensor
    up_b_arg: torch.Tensor
    inj_b_arg: torch.Tensor
    has_down_bias: bool
    has_up_bias: bool
    has_inj: bool
    has_inj_bias: bool
    use_silu: bool
    down_scale_val: float
    leading_shape: torch.Size
    total_rows: int | torch.SymInt
    num_streams: int
    hidden_dim: int
    rank: int
    flat_dim: int
    n_down: int
    sx_row: int | torch.SymInt
    block_g: int


def _launch_hc_prepare_m1(
    ops: _HcOperands,
    plan_m1: HcPrepareM1Plan,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch 2-kernel zero-SMEM ``M=1`` GEMV + fused ``up_proj``/``hc_gate_mix``."""
    device = ops.x.device
    partials = torch.empty((plan_m1.split_k, ops.n_down), dtype=torch.float32, device=device)
    branch_in = torch.empty((*ops.leading_shape, ops.hidden_dim), dtype=ops.x.dtype, device=device)
    inject_out = (
        torch.empty((*ops.leading_shape, ops.num_streams), dtype=ops.x.dtype, device=device)
        if ops.has_inj
        else branch_in
    )
    grid_down = (triton.cdiv(ops.n_down, plan_m1.down_block_n), plan_m1.split_k)
    grid_up = (triton.cdiv(ops.hidden_dim, plan_m1.up_block_h),)
    fence_opts = lds_only_fence_options(device)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan_m1.use_pdl else {}
    with device_context(device):
        # Primary-only PDL producer: emit gdc_launch_dependents without launch_pdl=True so
        # Stage 1 never races ahead of an unrelated preceding PDL producer on the stream.
        hc_down_m1_kernel[grid_down](
            ops.x,
            ops.down_weight,
            ops.w_inj_arg,
            partials,
            ops.rank,
            ops.flat_dim,
            ops.n_down,
            ops.down_weight.stride(0),
            ops.sw_inj_row,
            has_inj=ops.has_inj,
            split_k=plan_m1.split_k,
            block_n=plan_m1.down_block_n,
            block_k=plan_m1.down_block_k,
            use_pdl=plan_m1.use_pdl,
            num_warps=plan_m1.down_num_warps,
            num_stages=plan_m1.down_num_stages,
            **fence_opts,
        )
        hc_up_mix_m1_kernel[grid_up](
            partials,
            ops.up_weight,
            ops.x,
            ops.down_b_arg,
            ops.up_b_arg,
            ops.inj_b_arg,
            branch_in,
            inject_out,
            ops.rank,
            ops.hidden_dim,
            ops.n_down,
            ops.up_weight.stride(0),
            ops.down_scale_val,
            num_streams=ops.num_streams,
            block_g=ops.block_g,
            use_silu=ops.use_silu,
            has_down_bias=ops.has_down_bias,
            has_up_bias=ops.has_up_bias,
            has_inj=ops.has_inj,
            has_inj_bias=ops.has_inj_bias,
            split_k=plan_m1.split_k,
            r_fits=ops.rank <= plan_m1.up_block_r,
            block_h=plan_m1.up_block_h,
            block_r=plan_m1.up_block_r,
            use_pdl=plan_m1.use_pdl,
            num_warps=plan_m1.up_num_warps,
            num_stages=plan_m1.up_num_stages,
            **fence_opts,
            **pdl_opts,
        )
    return (branch_in, inject_out) if ops.has_inj else branch_in


def _launch_hc_prepare_tc(
    ops: _HcOperands,
    target: AcceleratorTarget,
    plan_tc: HcPrepareTcPlan,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch unified 2-kernel Tensor-Core/WMMA ``hc_prepare`` for both BF16 and FP16."""
    device = ops.x.device
    scale_h_fp32 = ops.x.dtype is torch.float16
    use_splitk = plan_tc.split_k > 1

    n_tiles = triton.cdiv(ops.rank, plan_tc.down_block_n) + (
        triton.cdiv(ops.num_streams, plan_tc.down_block_n) if ops.has_inj else 0
    )
    m_tiles = triton.cdiv(ops.total_rows, plan_tc.block_m)
    m_tiles_up = triton.cdiv(ops.total_rows, plan_tc.up_block_m)
    grid_down = (n_tiles, m_tiles, plan_tc.split_k)
    grid_up = (triton.cdiv(ops.hidden_dim, plan_tc.up_block_h), m_tiles_up)

    # Keep FP16 bottleneck activations in FP32 so values > 65,504 rescale cleanly inside up_proj.
    h_act = torch.empty(
        (ops.total_rows, ops.rank),
        dtype=torch.float32 if scale_h_fp32 else ops.x.dtype,
        device=device,
    )
    if use_splitk:
        # Tile-major layout keeps each tile's split_k slices contiguous, mask-free, and
        # compile-time 16-byte aligned for 128-bit coherent partial stores/loads.
        partials = torch.empty(
            (m_tiles * n_tiles, plan_tc.split_k, plan_tc.block_m, plan_tc.down_block_n),
            dtype=torch.float32,
            device=device,
        )
    else:
        partials = h_act
    branch_in = torch.empty((*ops.leading_shape, ops.hidden_dim), dtype=ops.x.dtype, device=device)
    inject_out = (
        torch.empty((*ops.leading_shape, ops.num_streams), dtype=ops.x.dtype, device=device)
        if ops.has_inj
        else branch_in
    )

    fence_opts = lds_only_fence_options(target)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan_tc.use_pdl else {}
    with device_context(device):
        done_cnt = acquire_last_cta_counters(device, m_tiles * n_tiles) if use_splitk else partials
        # Primary-only PDL producer: emit gdc_launch_dependents without launch_pdl=True so
        # Stage 1 never races ahead of an unrelated preceding PDL producer on the stream.
        hc_down_tc_kernel[grid_down](
            ops.x,
            ops.down_weight,
            ops.w_inj_arg,
            partials,
            done_cnt,
            ops.down_b_arg,
            ops.inj_b_arg,
            h_act,
            inject_out,
            ops.total_rows,
            ops.rank,
            ops.num_streams,
            ops.flat_dim,
            ops.sx_row,
            ops.down_weight.stride(0),
            ops.sw_inj_row,
            ops.down_scale_val,
            use_silu=ops.use_silu,
            has_down_bias=ops.has_down_bias,
            has_inj=ops.has_inj,
            has_inj_bias=ops.has_inj_bias,
            split_k=plan_tc.split_k,
            block_m=plan_tc.block_m,
            block_n=plan_tc.down_block_n,
            block_k=plan_tc.down_block_k,
            accelerator_backend=target.backend,
            use_pdl=plan_tc.use_pdl,
            num_warps=plan_tc.down_num_warps,
            num_stages=plan_tc.down_num_stages,
            **fence_opts,
        )
        hc_up_mix_packed_tc_kernel[grid_up](
            h_act,
            ops.up_weight,
            ops.x,
            ops.up_b_arg,
            branch_in,
            ops.total_rows,
            ops.rank,
            ops.hidden_dim,
            ops.sx_row,
            ops.up_weight.stride(0),
            num_streams=ops.num_streams,
            block_g=ops.block_g,
            scale_h_fp32=scale_h_fp32,
            has_up_bias=ops.has_up_bias,
            r_fits=ops.rank <= plan_tc.up_block_r,
            block_m=plan_tc.up_block_m,
            block_h=plan_tc.up_block_h,
            block_r=plan_tc.up_block_r,
            use_pdl=plan_tc.use_pdl,
            num_warps=plan_tc.up_num_warps,
            num_stages=plan_tc.up_num_stages,
            **fence_opts,
            **pdl_opts,
        )
    return (branch_in, inject_out) if ops.has_inj else branch_in


def hc_prepare_triton(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    down_scale: float | None = None,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    backend: HyperConnectionsBackend | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton ``hc_prepare`` across decode, MTP, and prefill."""
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    rank = int(down_weight.shape[0])
    flat_dim = num_streams * hidden_dim
    has_inj = inject_weight is not None
    n_down = rank + (num_streams if has_inj else 0)
    leading_shape = x.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    sx_row = collapse_2d_row_stride(x, trailing_dims=2)
    assert sx_row is not None

    device = x.device
    target = resolve_hc_target(device, op_name="hc_prepare")
    active_backend = resolve_backend(target, backend)
    is_dynamic = torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt)
    num_sms = 0 if is_dynamic else device_multiprocessor_count(device)
    concrete_rows: int | None = None if is_dynamic else int(total_rows)

    operands = _HcOperands(
        x=x,
        down_weight=down_weight,
        up_weight=up_weight,
        w_inj_arg=inject_weight if inject_weight is not None else down_weight,
        sw_inj_row=inject_weight.stride(0) if inject_weight is not None else down_weight.stride(0),
        down_b_arg=down_bias if down_bias is not None else x,
        up_b_arg=up_bias if up_bias is not None else x,
        inj_b_arg=inject_bias if inject_bias is not None else x,
        has_down_bias=down_bias is not None,
        has_up_bias=up_bias is not None,
        has_inj=has_inj,
        has_inj_bias=inject_bias is not None,
        use_silu=use_silu,
        down_scale_val=1.0 if down_scale is None else down_scale,
        leading_shape=leading_shape,
        total_rows=total_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        flat_dim=flat_dim,
        n_down=n_down,
        sx_row=sx_row,
        block_g=triton.next_power_of_2(num_streams),
    )
    inputs = HcPrepareInputs(
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
        total_rows=concrete_rows,
    )

    if concrete_rows == 1:
        return _launch_hc_prepare_m1(
            operands, active_backend.plan_m1(target, inputs, num_sms=num_sms)
        )

    plan_tc = active_backend.plan_tc(target, inputs, num_sms=num_sms)
    if concrete_rows is not None and not plan_tc.allows_rows(concrete_rows):
        return _hc_prepare_blas_prefill(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            down_scale=down_scale,
            gate_mix_fn=gate_mix_fn,
        )
    return _launch_hc_prepare_tc(operands, target, plan_tc)


def hc_prepare_int8_triton(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    down_scale: float | None = None,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    prologue: HcPrologue | None = None,
    backend: HyperConnectionsBackend | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ConvRot INT8 ``hc_prepare`` through the resolved vendor planner."""
    target = resolve_hc_target(x.device, op_name="hc_prepare")
    active_backend = resolve_backend(target, backend)
    return run_hc_prepare_int8(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        use_silu=use_silu,
        down_scale=down_scale,
        gate_mix_fn=gate_mix_fn,
        apply_prologue_fn=apply_hc_prologue_standalone,
        prologue=prologue,
        target=target,
        backend=active_backend,
    )


def can_launch_mhc_prepare(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None,
) -> bool:
    """Return whether the fused Triton ``mhc_prepare`` pipeline can launch zero-copy."""
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(num_streams, torch.SymInt) or isinstance(hidden_dim, torch.SymInt):
        return False
    return (
        1 <= num_streams <= MHC_RMS_PROJ_MAX_STREAMS
        and hidden_dim > 0
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and weight.stride(1) == 1
        and collapse_2d_row_stride(x, trailing_dims=2) is not None
        and (bias is None or bias.is_contiguous())
    )


def mhc_prepare_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    post_scale: float,
    sinkhorn_mode: SinkhornMode = "softmax_row_col",
    backend: HyperConnectionsBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton ``mhc_prepare`` (``rms_proj`` -> ``sinkhorn`` -> ``gather``)."""
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    sx_row = collapse_2d_row_stride(x, trailing_dims=2)
    assert sx_row is not None

    device = x.device
    target = resolve_hc_target(device, op_name="mhc_prepare")
    active_backend = resolve_backend(target, backend)

    phi = torch.empty((*leading_shape, out_dim), dtype=torch.float32, device=device)
    h_pre = torch.empty((*leading_shape, num_streams), dtype=torch.float32, device=device)
    h_post = torch.empty((*leading_shape, num_streams), dtype=torch.float32, device=device)
    h_res = torch.empty(
        (*leading_shape, num_streams, num_streams), dtype=torch.float32, device=device
    )
    layer_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)

    use_ieee_dot = x.dtype is torch.float32
    split_fp32_w = (not use_ieee_dot) and (weight.dtype is torch.float32)
    block_n = max(16, triton.next_power_of_2(out_dim))
    proj_plan = active_backend.plan_mhc_rms_proj(
        target,
        MhcRmsProjInputs(
            use_ieee_dot=use_ieee_dot,
            split_fp32_w=split_fp32_w,
            block_n=block_n,
        ),
    )

    block_g = max(2, triton.next_power_of_2(num_streams))
    block_s = 64 if block_g <= 4 else 16
    gather_block_h, gather_warps = select_row_block_h(
        total_rows, hidden_dim=hidden_dim, device=device
    )

    fence_opts = lds_only_fence_options(target)
    gather_h_tiles = triton.cdiv(hidden_dim, gather_block_h)
    gather_grid_x = dodge_rdna4_wave_cliff(
        total_rows,
        gather_warps,
        grid_other=gather_h_tiles,
        target=target,
        num_wgps=device_multiprocessor_count(device),
    )
    with device_context(device):
        mhc_rms_proj_kernel[(triton.cdiv(total_rows, proj_plan.block_m),)](
            x,
            weight,
            phi,
            total_rows,
            out_dim,
            flat_dim,
            sx_row,
            weight.stride(0),
            norm_eps,
            use_ieee_dot=use_ieee_dot,
            split_fp32_w=split_fp32_w,
            block_m=proj_plan.block_m,
            block_n=block_n,
            block_k=proj_plan.block_k,
            num_warps=proj_plan.num_warps,
            num_stages=proj_plan.num_stages,
            **fence_opts,
        )
        mhc_sinkhorn_kernel[(triton.cdiv(total_rows, block_s),)](
            phi,
            bias,
            h_pre,
            h_post,
            h_res,
            total_rows,
            num_streams,
            sinkhorn_eps,
            post_scale,
            sinkhorn_iters,
            has_bias=bias is not None,
            end_on_row=sinkhorn_mode == "softmax_col_row",
            block_s=block_s,
            block_g=block_g,
            num_warps=4,
            **fence_opts,
        )
        stream_combine_kernel[(gather_grid_x, gather_h_tiles)](
            x,
            h_pre,
            layer_in,
            total_rows,
            num_streams,
            hidden_dim,
            sx_row,
            x.stride(-2),
            num_streams,
            1,
            hidden_dim,
            static_streams=num_streams,
            block_h=gather_block_h,
            num_warps=gather_warps,
            **fence_opts,
        )
    return layer_in, h_res, h_post


__all__ = [
    "apply_hc_prologue_standalone",
    "can_launch_hc_gate_mix",
    "can_launch_hc_prepare",
    "can_launch_mhc_prepare",
    "can_launch_stream_combine",
    "can_launch_stream_step",
    "hc_gate_mix_triton",
    "hc_prepare_int8_triton",
    "hc_prepare_linear_fallback",
    "hc_prepare_triton",
    "linear_for_hc_weight",
    "mhc_prepare_triton",
    "resolve_backend",
    "stream_combine_triton",
    "stream_step_triton",
]

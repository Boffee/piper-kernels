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

from piper_kernels._rms_norm import Norm, collapse_2d_row_stride, rms_norm_triton
from piper_kernels._triton.runtime import (
    acquire_last_cta_counters,
    device_context,
    supports_device,
)
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import clamp_pow2_block_size
from piper_kernels._validation import autocast_disabled
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from ._hc_int8_dispatch import apply_hc_prologue_standalone, run_hc_prepare_int8
from ._planning import row_norm_warps
from .contracts import (
    HC_PREPARE_MAX_STREAMS,
    MHC_RMS_PROJ_MAX_STREAMS,
    STREAM_STEP_FULL_MAX_STREAMS,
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
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
    mhc_rms_proj_kernel,
    mhc_sinkhorn_kernel,
    stream_combine_kernel,
    stream_combine_norm_kernel,
    stream_step_kernel,
    stream_step_norm_kernel,
)
from .validation import HcPrologue, StreamStepSpec

_STREAM_NORM_SINGLE_PASS_MAX_DIM = 8192


def _resolve_target(device: torch.device, *, op_name: str) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not torch.compiler.is_compiling() and not (target.is_supported and supports_device(device)):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")
    return target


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


def _select_row_block_h(
    total_rows: int | torch.SymInt,
    *,
    hidden_dim: int,
    device: torch.device,
    large_block_h: int = 512,
) -> tuple[int, int]:
    """Select ``(block_h, num_warps)`` from GPU occupancy without symbolic shape guards."""
    if torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt):
        return 256, 4
    num_mps = device_multiprocessor_count(device)
    block_h = max(
        128,
        clamp_pow2_block_size(
            large_block_h,
            items=hidden_dim,
            parallel_groups=int(total_rows),
            num_multiprocessors=num_mps,
            target_ctas_per_mp=2,
        ),
    )
    return block_h, min(4, max(2, block_h // 64))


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
    _resolve_target(x.device, op_name="hc_gate_mix")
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
    block_h, num_warps = _select_row_block_h(total_rows, hidden_dim=hidden_int, device=x.device)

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
    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan_m1.use_pdl else {}
    with device_context(device):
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
            **pdl_opts,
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

    n_tiles = triton.cdiv(ops.n_down, plan_tc.down_block_n)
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

    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan_tc.use_pdl else {}
    with device_context(device):
        done_cnt = acquire_last_cta_counters(device, m_tiles * n_tiles) if use_splitk else partials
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
            ops.n_down,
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
            **pdl_opts,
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
    target = _resolve_target(device, op_name="hc_prepare")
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
    if concrete_rows is not None and concrete_rows > plan_tc.max_fused_rows:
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
    target = _resolve_target(x.device, op_name="hc_prepare")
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
    target = _resolve_target(device, op_name="mhc_prepare")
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
    gather_block_h, gather_warps = _select_row_block_h(
        total_rows, hidden_dim=hidden_dim, device=device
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
            block_s=block_s,
            block_g=block_g,
            num_warps=4,
        )
        stream_combine_kernel[(total_rows, triton.cdiv(hidden_dim, gather_block_h))](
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
        )
    return layer_in, h_res, h_post


def _collapse_leading_row_stride(
    tensor: torch.Tensor,
    *,
    trailing_dims: int,
) -> int | torch.SymInt | None:
    """Collapse leading dims of ``tensor`` without requiring unit stride on the last axis."""
    if tensor.ndim < trailing_dims:
        return None
    outer_shape = tensor.shape[:-trailing_dims]
    if not outer_shape:
        return 0
    if tensor.is_contiguous():
        return math.prod(tensor.shape[-trailing_dims:])
    outer_strides = tensor.stride()[:-trailing_dims]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and (
            isinstance(dim, torch.SymInt)
            or isinstance(prev_stride, torch.SymInt)
            or isinstance(stride, torch.SymInt)
            or prev_stride != dim * stride
        ):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def _select_norm_row_schedule(hidden_dim: int, *, dual_read: bool = False) -> tuple[int, int]:
    block_h = max(16, triton.next_power_of_2(hidden_dim))
    return block_h, row_norm_warps(block_h, dual_read=dual_read)


def _apply_composed_rms_norm(
    x_f32: torch.Tensor,
    norm: Norm,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize an exact FP32 stream-read buffer directly into ``out_dtype``."""
    out = torch.empty(x_f32.shape, dtype=out_dtype, device=x_f32.device)
    return rms_norm_triton(
        x_f32,
        norm._weight,
        gate=None,
        gate_type="silu",
        eps=norm._eps_value,
        weight_offset=norm._weight_offset_value,
        out=out,
    )


def can_launch_stream_combine(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    h_pre_is_static: bool,
) -> bool:
    """Return whether ``stream_combine`` Triton kernels can launch zero-copy."""
    num_streams, hidden_dim = streams.shape[-2], streams.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0:
        return False
    if not isinstance(num_streams, torch.SymInt) and num_streams <= 0:
        return False
    if streams.stride(-1) != 1:
        return False
    if collapse_2d_row_stride(streams, trailing_dims=2) is None:
        return False
    return h_pre_is_static or _collapse_leading_row_stride(h_pre, trailing_dims=1) is not None


def stream_combine_triton(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    h_pre_is_static: bool,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton ``sum_g(h_pre[g] * streams[g])`` with optional RMSNorm."""
    _resolve_target(streams.device, op_name="stream_combine")
    num_streams = streams.shape[-2]
    hidden_dim = int(streams.shape[-1])
    leading_shape = streams.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1

    sx_row = collapse_2d_row_stride(streams, trailing_dims=2)
    sh_row: int | torch.SymInt | None = (
        0 if h_pre_is_static else _collapse_leading_row_stride(h_pre, trailing_dims=1)
    )
    assert sx_row is not None
    assert sh_row is not None
    sh_g = h_pre.stride(0) if h_pre_is_static else h_pre.stride(-1)
    static_streams = (
        int(num_streams) if (not isinstance(num_streams, torch.SymInt) and num_streams <= 8) else 0
    )

    if norm is not None and hidden_dim <= _STREAM_NORM_SINGLE_PASS_MAX_DIM:
        out = torch.empty((*leading_shape, hidden_dim), dtype=streams.dtype, device=streams.device)
        weight = norm._weight
        eps = norm._eps_value
        weight_offset = norm._weight_offset_value
        has_weight = weight is not None
        has_weight_offset = has_weight and (
            torch.compiler.is_compiling()
            or isinstance(weight_offset, torch.SymFloat)
            or weight_offset != 0.0
        )
        sw = weight.stride(0) if weight is not None else 0
        block_h, num_warps = _select_norm_row_schedule(hidden_dim)
        with device_context(streams.device):
            stream_combine_norm_kernel[(total_rows,)](
                streams,
                h_pre,
                weight if weight is not None else streams,
                out,
                total_rows,
                num_streams,
                hidden_dim,
                sx_row,
                streams.stride(-2),
                sh_row,
                sh_g,
                sw,
                hidden_dim,
                eps,
                weight_offset,
                static_streams=static_streams,
                has_weight=has_weight,
                has_weight_offset=has_weight_offset,
                block_h=block_h,
                num_warps=num_warps,
            )
        return out

    combine_dtype = streams.dtype if norm is None else torch.float32
    combine_out = torch.empty(
        (*leading_shape, hidden_dim), dtype=combine_dtype, device=streams.device
    )
    block_h, num_warps = _select_row_block_h(
        total_rows, hidden_dim=hidden_dim, device=streams.device
    )
    grid = (total_rows, triton.cdiv(hidden_dim, block_h))
    with device_context(streams.device):
        stream_combine_kernel[grid](
            streams,
            h_pre,
            combine_out,
            total_rows,
            num_streams,
            hidden_dim,
            sx_row,
            streams.stride(-2),
            sh_row,
            sh_g,
            hidden_dim,
            static_streams=static_streams,
            block_h=block_h,
            num_warps=num_warps,
        )
    if norm is None:
        return combine_out
    return _apply_composed_rms_norm(combine_out, norm, out_dtype=streams.dtype)


def can_launch_stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None,
    *,
    h_pre_aux: torch.Tensor | None,
    out: torch.Tensor | None,
    spec: StreamStepSpec,
) -> bool:
    """Return whether ``stream_step`` Triton kernels can launch zero-copy."""
    num_streams, hidden_dim = streams.shape[-2], streams.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0:
        return False
    streams_ok = (
        (
            not isinstance(num_streams, torch.SymInt)
            and 1 <= num_streams <= STREAM_STEP_FULL_MAX_STREAMS
        )
        if spec.res_mode == "full"
        else (isinstance(num_streams, torch.SymInt) or num_streams > 0)
    )
    return (
        streams_ok
        and streams.stride(-1) == 1
        and branch_out.stride(-1) == 1
        and (out is None or out.stride(-1) == 1)
        and collapse_2d_row_stride(streams, trailing_dims=2) is not None
        and collapse_2d_row_stride(branch_out, trailing_dims=1) is not None
        and (out is None or collapse_2d_row_stride(out, trailing_dims=2) is not None)
        and (
            h_res is None
            or spec.h_res_is_static
            or _collapse_leading_row_stride(h_res, trailing_dims=2) is not None
        )
        and (
            spec.h_post_is_static
            or _collapse_leading_row_stride(h_post, trailing_dims=1) is not None
        )
        and (
            h_pre is None
            or spec.h_pre_is_static
            or _collapse_leading_row_stride(h_pre, trailing_dims=1) is not None
        )
        and (
            h_pre_aux is None
            or spec.h_pre_aux_is_static
            or _collapse_leading_row_stride(h_pre_aux, trailing_dims=1) is not None
        )
    )


@dataclass(frozen=True, slots=True)
class _StreamStepStrides:
    res_mode_int: int
    sx_row: int | torch.SymInt
    sb_row: int | torch.SymInt
    so_row: int | torch.SymInt
    shr_row: int | torch.SymInt
    shr_i: int | torch.SymInt
    shr_j: int | torch.SymInt
    shp_row: int | torch.SymInt
    shp_g: int | torch.SymInt
    shpre_row: int | torch.SymInt
    shpre_g: int | torch.SymInt
    shaux_row: int | torch.SymInt
    shaux_g: int | torch.SymInt


def _vec_weight_strides(
    tensor: torch.Tensor | None, *, is_static: bool
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    if tensor is None:
        return 0, 0
    if is_static:
        return 0, tensor.stride(0)
    row_stride = _collapse_leading_row_stride(tensor, trailing_dims=1)
    assert row_stride is not None
    return row_stride, tensor.stride(-1)


def _resolve_stream_step_strides(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None,
    h_pre_aux: torch.Tensor | None,
    result: torch.Tensor,
    spec: StreamStepSpec,
) -> _StreamStepStrides:
    sx_row = collapse_2d_row_stride(streams, trailing_dims=2)
    sb_row = collapse_2d_row_stride(branch_out, trailing_dims=1)
    so_row = collapse_2d_row_stride(result, trailing_dims=2)
    assert sx_row is not None
    assert sb_row is not None
    assert so_row is not None

    if spec.res_mode == "identity":
        res_mode_int, shr_row, shr_i, shr_j = 0, 0, 0, 0
    elif spec.res_mode == "diag":
        assert h_res is not None
        res_mode_int, shr_j = 1, 0
        if spec.h_res_is_static:
            shr_row, shr_i = 0, h_res.stride(0)
        else:
            collapsed_hr = _collapse_leading_row_stride(h_res, trailing_dims=2)
            assert collapsed_hr is not None
            shr_row, shr_i = collapsed_hr, h_res.stride(-2)
    else:
        assert h_res is not None
        res_mode_int = 2
        if spec.h_res_is_static:
            shr_row, shr_i, shr_j = 0, h_res.stride(0), h_res.stride(1)
        else:
            collapsed_hr = _collapse_leading_row_stride(h_res, trailing_dims=2)
            assert collapsed_hr is not None
            shr_row, shr_i, shr_j = collapsed_hr, h_res.stride(-2), h_res.stride(-1)

    shp_row, shp_g = _vec_weight_strides(h_post, is_static=spec.h_post_is_static)
    shpre_row, shpre_g = _vec_weight_strides(h_pre, is_static=spec.h_pre_is_static)
    shaux_row, shaux_g = _vec_weight_strides(h_pre_aux, is_static=spec.h_pre_aux_is_static)
    return _StreamStepStrides(
        res_mode_int=res_mode_int,
        sx_row=sx_row,
        sb_row=sb_row,
        so_row=so_row,
        shr_row=shr_row,
        shr_i=shr_i,
        shr_j=shr_j,
        shp_row=shp_row,
        shp_g=shp_g,
        shpre_row=shpre_row,
        shpre_g=shpre_g,
        shaux_row=shaux_row,
        shaux_g=shaux_g,
    )


@dataclass(frozen=True, slots=True)
class _StreamStepOperands:
    streams: torch.Tensor
    branch_out: torch.Tensor
    h_res: torch.Tensor | None
    h_post: torch.Tensor
    h_pre: torch.Tensor | None
    h_pre_aux: torch.Tensor | None
    result: torch.Tensor
    read_out: torch.Tensor
    aux_out: torch.Tensor
    total_rows: int | torch.SymInt
    num_streams: int | torch.SymInt
    hidden_dim: int
    static_streams: int
    strides: _StreamStepStrides
    spec: StreamStepSpec


def _launch_stream_step_norm(ops: _StreamStepOperands) -> None:
    norm = ops.spec.norm
    norm_aux = ops.spec.norm_aux
    nw = None if norm is None else norm._weight
    aux_nw = None if norm_aux is None else norm_aux._weight
    eps = 1e-6 if norm is None else norm._eps_value
    weight_offset = 0.0 if norm is None else norm._weight_offset_value
    aux_eps = 1e-6 if norm_aux is None else norm_aux._eps_value
    aux_weight_offset = 0.0 if norm_aux is None else norm_aux._weight_offset_value
    is_compiling = torch.compiler.is_compiling()
    has_aux_read = ops.h_pre_aux is not None
    has_norm_weight = nw is not None
    has_norm_offset = has_norm_weight and (
        is_compiling or isinstance(weight_offset, torch.SymFloat) or weight_offset != 0.0
    )
    has_aux_norm_weight = aux_nw is not None
    has_aux_norm_offset = has_aux_norm_weight and (
        is_compiling or isinstance(aux_weight_offset, torch.SymFloat) or aux_weight_offset != 0.0
    )
    block_h, num_warps = _select_norm_row_schedule(ops.hidden_dim, dual_read=has_aux_read)

    with device_context(ops.streams.device):
        stream_step_norm_kernel[(ops.total_rows,)](
            ops.streams,
            ops.branch_out,
            ops.h_res if ops.h_res is not None else ops.streams,
            ops.h_post,
            ops.h_pre if ops.h_pre is not None else ops.streams,
            ops.h_pre_aux if ops.h_pre_aux is not None else ops.streams,
            nw if nw is not None else ops.streams,
            aux_nw if aux_nw is not None else ops.streams,
            ops.result,
            ops.read_out,
            ops.aux_out,
            ops.total_rows,
            ops.num_streams,
            ops.hidden_dim,
            ops.strides.sx_row,
            ops.streams.stride(-2),
            ops.strides.sb_row,
            ops.strides.shr_row,
            ops.strides.shr_i,
            ops.strides.shp_row,
            ops.strides.shp_g,
            ops.strides.shpre_row,
            ops.strides.shpre_g,
            ops.strides.shaux_row,
            ops.strides.shaux_g,
            nw.stride(0) if nw is not None else 0,
            aux_nw.stride(0) if aux_nw is not None else 0,
            ops.strides.so_row,
            ops.result.stride(-2),
            ops.hidden_dim,
            ops.hidden_dim,
            eps,
            weight_offset,
            aux_eps,
            aux_weight_offset,
            res_mode=ops.strides.res_mode_int,
            static_streams=ops.static_streams,
            has_aux_read=has_aux_read,
            has_norm=norm is not None,
            has_norm_weight=has_norm_weight,
            has_norm_offset=has_norm_offset,
            has_aux_norm=norm_aux is not None,
            has_aux_norm_weight=has_aux_norm_weight,
            has_aux_norm_offset=has_aux_norm_offset,
            block_h=block_h,
            num_warps=num_warps,
        )


def stream_step_triton(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None = None,
    *,
    h_pre_aux: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    spec: StreamStepSpec,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Launch fused pure-Triton stream update + optional 1-or-2 reads + RMSNorm(s)."""
    _resolve_target(streams.device, op_name="stream_step")
    num_streams = streams.shape[-2]
    hidden_dim = int(streams.shape[-1])
    leading_shape = streams.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    result = (
        torch.empty(streams.shape, dtype=streams.dtype, device=streams.device)
        if out is None
        else out
    )
    has_read = h_pre is not None
    has_aux_read = h_pre_aux is not None
    strides = _resolve_stream_step_strides(
        streams, branch_out, h_res, h_post, h_pre, h_pre_aux, result, spec
    )
    static_streams = (
        int(num_streams) if (not isinstance(num_streams, torch.SymInt) and num_streams <= 8) else 0
    )
    block_g = max(2, triton.next_power_of_2(int(num_streams))) if strides.res_mode_int == 2 else 2
    has_any_norm = spec.norm is not None or spec.norm_aux is not None
    use_fused_norm = (
        has_any_norm
        and strides.res_mode_int != 2
        and hidden_dim <= _STREAM_NORM_SINGLE_PASS_MAX_DIM
    )

    if use_fused_norm:
        read_out = torch.empty(
            (*leading_shape, hidden_dim), dtype=streams.dtype, device=streams.device
        )
        aux_out = (
            torch.empty((*leading_shape, hidden_dim), dtype=streams.dtype, device=streams.device)
            if has_aux_read
            else result
        )
        _launch_stream_step_norm(
            _StreamStepOperands(
                streams=streams,
                branch_out=branch_out,
                h_res=h_res,
                h_post=h_post,
                h_pre=h_pre,
                h_pre_aux=h_pre_aux,
                result=result,
                read_out=read_out,
                aux_out=aux_out,
                total_rows=total_rows,
                num_streams=num_streams,
                hidden_dim=hidden_dim,
                static_streams=static_streams,
                strides=strides,
                spec=spec,
            )
        )
    else:
        read_dtype = torch.float32 if spec.norm is not None else streams.dtype
        aux_dtype = torch.float32 if spec.norm_aux is not None else streams.dtype
        read_buf = (
            torch.empty((*leading_shape, hidden_dim), dtype=read_dtype, device=streams.device)
            if has_read
            else result
        )
        aux_buf = (
            torch.empty((*leading_shape, hidden_dim), dtype=aux_dtype, device=streams.device)
            if has_aux_read
            else result
        )
        block_h, num_warps = _select_row_block_h(
            total_rows,
            hidden_dim=hidden_dim,
            device=streams.device,
            large_block_h=256 if (strides.res_mode_int == 2 and block_g >= 8) else 512,
        )
        grid = (total_rows, triton.cdiv(hidden_dim, block_h))
        with device_context(streams.device):
            stream_step_kernel[grid](
                streams,
                branch_out,
                h_res if h_res is not None else streams,
                h_post,
                h_pre if h_pre is not None else streams,
                h_pre_aux if h_pre_aux is not None else streams,
                result,
                read_buf,
                aux_buf,
                total_rows,
                num_streams,
                hidden_dim,
                strides.sx_row,
                streams.stride(-2),
                strides.sb_row,
                strides.shr_row,
                strides.shr_i,
                strides.shr_j,
                strides.shp_row,
                strides.shp_g,
                strides.shpre_row,
                strides.shpre_g,
                strides.shaux_row,
                strides.shaux_g,
                strides.so_row,
                result.stride(-2),
                hidden_dim,
                hidden_dim,
                res_mode=strides.res_mode_int,
                static_streams=static_streams,
                block_g=block_g,
                has_read=has_read,
                has_aux_read=has_aux_read,
                block_h=block_h,
                num_warps=num_warps,
            )
        read_out = (
            _apply_composed_rms_norm(read_buf, spec.norm, out_dtype=streams.dtype)
            if spec.norm is not None
            else read_buf
        )
        aux_out = (
            _apply_composed_rms_norm(aux_buf, spec.norm_aux, out_dtype=streams.dtype)
            if spec.norm_aux is not None
            else aux_buf
        )

    if not has_read:
        return result
    if not has_aux_read:
        return result, read_out
    return result, read_out, aux_out


__all__ = [
    "apply_hc_prologue_standalone",
    "can_launch_hc_gate_mix",
    "can_launch_hc_prepare",
    "can_launch_mhc_prepare",
    "can_launch_stream_combine",
    "can_launch_stream_step",
    "hc_gate_mix_triton",
    "hc_prepare_int8_triton",
    "hc_prepare_triton",
    "mhc_prepare_triton",
    "resolve_backend",
    "stream_combine_triton",
    "stream_step_triton",
]

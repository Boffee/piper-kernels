"""Shared host orchestration, vendor backend routing, and kernel launches for Hyper-Connections."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
import triton

from piper_kernels._rms_norm import collapse_2d_row_stride
from piper_kernels._triton.runtime import (
    acquire_last_cta_counters,
    device_context,
    supports_device,
)
from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from ._amd.backend import BACKEND as _AMD_VENDOR
from ._hc_int8_dispatch import apply_hc_prologue_standalone, run_hc_prepare_int8
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import (
    HC_PREPARE_MAX_STREAMS,
    MHC_COMBINE_MAX_STREAMS,
    MHC_RMS_PROJ_MAX_STREAMS,
    HcPrepareInputs,
    HcPrepareTcPlan,
    HyperConnectionsBackend,
    MhcRmsProjInputs,
)
from .kernels import (
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_gate_mix_kernel,
    hc_reduce_act_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
    mhc_combine_kernel,
    mhc_gather_kernel,
    mhc_rms_proj_kernel,
    mhc_sinkhorn_kernel,
)
from .reference import _autocast_disabled
from .validation import HcPrologue

_HC_MIX_SMALL_ROWS_MAX = 16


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
        return _NVIDIA_VENDOR
    if target.is_amd_hip:
        return _AMD_VENDOR
    raise ValueError(f"hyper_connections has no native backend for {target}")


def _select_row_block_h(
    total_rows: int | torch.SymInt, *, large_block_h: int = 512
) -> tuple[int, int]:
    """Select ``(block_h, num_warps)`` without introducing symbolic shape guards."""
    if torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt):
        return 256, 4
    if total_rows <= _HC_MIX_SMALL_ROWS_MAX:
        return 128, 2
    return large_block_h, 4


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
    block_h, num_warps = _select_row_block_h(total_rows)

    static_groups = (
        int(num_groups) if (not isinstance(num_groups, torch.SymInt) and num_groups <= 8) else 0
    )
    hidden_int = int(hidden_dim)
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
    with _autocast_disabled(x.device):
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


def _launch_hc_prepare_tc(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    w_inj_arg: torch.Tensor,
    sw_inj_row: int,
    down_b_arg: torch.Tensor,
    up_b_arg: torch.Tensor,
    inj_b_arg: torch.Tensor,
    has_down_bias: bool,
    has_up_bias: bool,
    has_inj: bool,
    has_inj_bias: bool,
    use_silu: bool,
    down_scale_val: float,
    leading_shape: torch.Size,
    total_rows: int | torch.SymInt,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    flat_dim: int,
    n_down: int,
    sx_row: int | torch.SymInt,
    block_g: int,
    target: AcceleratorTarget,
    plan_tc: HcPrepareTcPlan,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch small-batch / MTP Tensor-Core/WMMA ``hc_prepare`` (2-kernel BF16, 3-kernel FP16)."""
    device = x.device
    # PyTorch's TTIR mutation analyzer cannot analyze the non-pure inline asm (s_wait_storecnt)
    # emitted by arrive_last_cta on AMD HIP, falling back to marking every input tensor mutated.
    # Keep AMD torch.compile on the 3-kernel path when split_k > 1 (same launch count as a
    # compile-time counter memset, with exact TTIR write-set tracking and zero weight clones).
    hip_compile_splitk = target.is_amd_hip and torch.compiler.is_compiling() and plan_tc.split_k > 1
    fuse_reduce = (x.dtype is not torch.float16) and (not hip_compile_splitk)
    has_h_scale = not fuse_reduce
    use_fused_splitk = fuse_reduce and plan_tc.split_k > 1

    n_tiles = triton.cdiv(n_down, plan_tc.down_block_n)
    m_tiles = triton.cdiv(total_rows, plan_tc.block_m)
    grid_down = (n_tiles, m_tiles, plan_tc.split_k)
    grid_up = (triton.cdiv(hidden_dim, plan_tc.up_block_h), m_tiles)

    h_act = torch.empty((total_rows, rank), dtype=x.dtype, device=device)
    if use_fused_splitk:
        # Tile-major layout keeps each tile's split_k slices contiguous, mask-free, and
        # compile-time 16-byte aligned for 128-bit coherent partial stores/loads.
        partials = torch.empty(
            (m_tiles * n_tiles, plan_tc.split_k, plan_tc.block_m, plan_tc.down_block_n),
            dtype=torch.float32,
            device=device,
        )
    elif has_h_scale:
        partials = torch.empty(
            (plan_tc.split_k, total_rows, n_down), dtype=torch.float32, device=device
        )
    else:
        partials = h_act
    h_scale = (
        torch.empty((total_rows,), dtype=torch.float32, device=device) if has_h_scale else h_act
    )
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inject_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_inj
        else branch_in
    )

    with device_context(device):
        done_cnt = (
            acquire_last_cta_counters(device, m_tiles * n_tiles) if use_fused_splitk else partials
        )
        hc_down_tc_kernel[grid_down](
            x,
            down_weight,
            w_inj_arg,
            partials,
            done_cnt,
            down_b_arg,
            inj_b_arg,
            h_act,
            inject_out,
            total_rows,
            rank,
            num_streams,
            flat_dim,
            n_down,
            sx_row,
            down_weight.stride(0),
            sw_inj_row,
            down_scale_val,
            use_silu=use_silu,
            has_down_bias=has_down_bias,
            has_inj=has_inj,
            has_inj_bias=has_inj_bias,
            fuse_reduce=fuse_reduce,
            split_k=plan_tc.split_k,
            block_m=plan_tc.block_m,
            block_n=plan_tc.down_block_n,
            block_k=plan_tc.down_block_k,
            accelerator_backend=target.backend,
            num_warps=plan_tc.down_num_warps,
            num_stages=plan_tc.down_num_stages,
        )
        if has_h_scale:
            hc_reduce_act_kernel[(total_rows,)](
                partials,
                down_b_arg,
                inj_b_arg,
                h_act,
                h_scale,
                inject_out,
                total_rows,
                rank,
                num_streams,
                n_down,
                down_scale_val,
                use_silu=use_silu,
                has_down_bias=has_down_bias,
                has_inj=has_inj,
                has_inj_bias=has_inj_bias,
                r_fits=rank <= plan_tc.reduce_block_n,
                block_g=max(2, block_g),
                split_k=plan_tc.split_k,
                block_n=plan_tc.reduce_block_n,
                num_warps=plan_tc.reduce_num_warps,
            )
        hc_up_mix_packed_tc_kernel[grid_up](
            h_act,
            h_scale,
            up_weight,
            x,
            up_b_arg,
            branch_in,
            total_rows,
            rank,
            hidden_dim,
            sx_row,
            up_weight.stride(0),
            num_streams=num_streams,
            block_g=block_g,
            has_h_scale=has_h_scale,
            has_up_bias=has_up_bias,
            r_fits=rank <= plan_tc.up_block_r,
            block_m=plan_tc.block_m,
            block_h=plan_tc.up_block_h,
            block_r=plan_tc.up_block_r,
            num_warps=plan_tc.up_num_warps,
            num_stages=plan_tc.up_num_stages,
        )
    return (branch_in, inject_out) if has_inj else branch_in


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
    """Launch fused pure-Triton dense ``hc_prepare`` across decode, MTP, and prefill."""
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
    # Avoid mutating _SM_COUNT_CACHE during Dynamo tracing (which would add a cold-miss guard).
    num_sms = 0 if is_dynamic else device_sm_count(device)
    concrete_rows: int | None = None if is_dynamic else int(total_rows)

    block_g = triton.next_power_of_2(num_streams)
    w_inj_arg = inject_weight if inject_weight is not None else down_weight
    sw_inj_row = inject_weight.stride(0) if inject_weight is not None else down_weight.stride(0)
    down_b_arg = down_bias if down_bias is not None else x
    up_b_arg = up_bias if up_bias is not None else x
    inj_b_arg = inject_bias if inject_bias is not None else x
    down_scale_val = 1.0 if down_scale is None else down_scale

    inputs = HcPrepareInputs(
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
        total_rows=concrete_rows,
    )

    # 1. Single-token decode (M=1): 2-kernel zero-SMEM GEMV + fused up_proj/gate_mix.
    if concrete_rows == 1:
        plan_m1 = active_backend.plan_dense_m1(target, inputs, num_sms=num_sms)
        partials = torch.empty((plan_m1.split_k, n_down), dtype=torch.float32, device=device)
        branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
        inject_out = (
            torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
            if has_inj
            else branch_in
        )
        grid_down = (triton.cdiv(n_down, plan_m1.down_block_n), plan_m1.split_k)
        grid_up = (triton.cdiv(hidden_dim, plan_m1.up_block_h),)
        with device_context(device):
            hc_down_m1_kernel[grid_down](
                x,
                down_weight,
                w_inj_arg,
                partials,
                rank,
                flat_dim,
                n_down,
                down_weight.stride(0),
                sw_inj_row,
                has_inj=has_inj,
                split_k=plan_m1.split_k,
                block_n=plan_m1.down_block_n,
                block_k=plan_m1.down_block_k,
                num_warps=plan_m1.down_num_warps,
                num_stages=plan_m1.down_num_stages,
            )
            hc_up_mix_m1_kernel[grid_up](
                partials,
                up_weight,
                x,
                down_b_arg,
                up_b_arg,
                inj_b_arg,
                branch_in,
                inject_out,
                rank,
                hidden_dim,
                n_down,
                up_weight.stride(0),
                down_scale_val,
                num_streams=num_streams,
                block_g=block_g,
                use_silu=use_silu,
                has_down_bias=down_bias is not None,
                has_up_bias=up_bias is not None,
                has_inj=has_inj,
                has_inj_bias=inject_bias is not None,
                split_k=plan_m1.split_k,
                r_fits=rank <= plan_m1.up_block_r,
                block_h=plan_m1.up_block_h,
                block_r=plan_m1.up_block_r,
                num_warps=plan_m1.up_num_warps,
                num_stages=plan_m1.up_num_stages,
            )
        return (branch_in, inject_out) if has_inj else branch_in

    plan_tc = active_backend.plan_dense_tc(target, inputs, num_sms=num_sms)

    # 2. Compute-bound prefill (M > max_fused_rows): BLAS GEMMs + fused hc_gate_mix.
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

    # 3. Small-batch / MTP / dynamic torch.compile: 2-kernel BF16 / 3-kernel FP16 TC/WMMA path.
    return _launch_hc_prepare_tc(
        x,
        down_weight,
        up_weight,
        w_inj_arg=w_inj_arg,
        sw_inj_row=sw_inj_row,
        down_b_arg=down_b_arg,
        up_b_arg=up_b_arg,
        inj_b_arg=inj_b_arg,
        has_down_bias=down_bias is not None,
        has_up_bias=up_bias is not None,
        has_inj=has_inj,
        has_inj_bias=inject_bias is not None,
        use_silu=use_silu,
        down_scale_val=down_scale_val,
        leading_shape=leading_shape,
        total_rows=total_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        flat_dim=flat_dim,
        n_down=n_down,
        sx_row=sx_row,
        block_g=block_g,
        target=target,
        plan_tc=plan_tc,
    )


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
    gather_block_h, gather_warps = _select_row_block_h(total_rows)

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
        mhc_gather_kernel[(total_rows, triton.cdiv(hidden_dim, gather_block_h))](
            x,
            h_pre,
            layer_in,
            total_rows,
            hidden_dim,
            sx_row,
            x.stride(-2),
            num_streams=num_streams,
            block_h=gather_block_h,
            num_warps=gather_warps,
        )
    return layer_in, h_res, h_post


def can_launch_mhc_combine(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> bool:
    """Return whether ``mhc_combine_kernel`` can launch zero-copy for the given layouts."""
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(num_streams, torch.SymInt) or isinstance(hidden_dim, torch.SymInt):
        return False
    if not (1 <= num_streams <= MHC_COMBINE_MAX_STREAMS) or hidden_dim <= 0:
        return False
    if x.stride(-1) != 1 or branch_out.stride(-1) != 1:
        return False
    if out is not None and out.stride(-1) != 1:
        return False
    return (
        collapse_2d_row_stride(x, trailing_dims=2) is not None
        and collapse_2d_row_stride(branch_out, trailing_dims=1) is not None
        and collapse_2d_row_stride(h_res, trailing_dims=2) is not None
        and collapse_2d_row_stride(h_post, trailing_dims=1) is not None
        and (out is None or collapse_2d_row_stride(out, trailing_dims=2) is not None)
    )


def mhc_combine_triton(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton ``h_res @ x + h_post * branch_out`` (in-place safe)."""
    _resolve_target(x.device, op_name="mhc_combine")
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device) if out is None else out

    sx_row = collapse_2d_row_stride(x, trailing_dims=2)
    sb_row = collapse_2d_row_stride(branch_out, trailing_dims=1)
    shr_row = collapse_2d_row_stride(h_res, trailing_dims=2)
    shp_row = collapse_2d_row_stride(h_post, trailing_dims=1)
    so_row = collapse_2d_row_stride(result, trailing_dims=2)
    assert sx_row is not None
    assert sb_row is not None
    assert shr_row is not None
    assert shp_row is not None
    assert so_row is not None

    block_g = max(2, triton.next_power_of_2(num_streams))
    block_h, num_warps = _select_row_block_h(total_rows, large_block_h=256 if block_g >= 8 else 512)

    grid = (total_rows, triton.cdiv(hidden_dim, block_h))
    with device_context(x.device):
        mhc_combine_kernel[grid](
            x,
            branch_out,
            h_res,
            h_post,
            result,
            total_rows,
            num_streams,
            hidden_dim,
            sx_row,
            x.stride(-2),
            sb_row,
            shr_row,
            h_res.stride(-2),
            shp_row,
            so_row,
            result.stride(-2),
            block_g=block_g,
            block_h=block_h,
            num_warps=num_warps,
        )
    return result


__all__ = [
    "apply_hc_prologue_standalone",
    "can_launch_hc_gate_mix",
    "can_launch_hc_prepare",
    "can_launch_mhc_combine",
    "can_launch_mhc_prepare",
    "hc_gate_mix_triton",
    "hc_prepare_int8_triton",
    "hc_prepare_triton",
    "mhc_combine_triton",
    "mhc_prepare_triton",
    "resolve_backend",
]

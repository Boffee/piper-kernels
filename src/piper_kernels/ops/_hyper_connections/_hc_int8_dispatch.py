"""Shared host orchestration for ConvRot INT8 ``hc_prepare`` paths."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
import triton

from piper_kernels._rms_norm import (
    collapse_1d_elem_stride,
    collapse_2d_row_stride,
    collapse_outer_dims_with_residual,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import warp32_launch_config
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import row_reduction_num_warps
from piper_kernels._validation import autocast_disabled, in_fake_mode
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from .contracts import (
    HC_PREPARE_INT8_MAX_RANK,
    HC_PREPARE_INT8_MAX_STREAMS,
    HcPrepareInputs,
    HcPrepareInt8M1Operands,
    HcPrepareTcPlan,
    HyperConnectionsBackend,
)
from .kernels import (
    hc_down_int8_tc_kernel,
    hc_prep_int8_streams_kernel,
    hc_prologue_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
)
from .reference import hc_prologue_reference
from .validation import HcPrologue


def _same_static_scale(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    return (a is None and b is None) or (a is not None and a is b)


def _resolve_inject_mode(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    inject_weight: torch.Tensor | None,
    *,
    allow_fp32_unquantized: bool,
) -> tuple[int, bool]:
    """Return ``(inject_mode, external_inj)``: 0=none, 1=unquantized fused, 2=ConvRot INT8 fused."""
    if inject_weight is None:
        return 0, False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        if inject_weight.group_size == down_weight.group_size and _same_static_scale(
            inject_weight.act_per_tensor_scale, down_weight.act_per_tensor_scale
        ):
            return 2, False
        return 0, True
    unquantized_dtype_ok = allow_fp32_unquantized or (
        x.dtype in (torch.float16, torch.bfloat16) and inject_weight.dtype is x.dtype
    )
    if unquantized_dtype_ok and inject_weight.stride(1) == 1:
        return 1, False
    return 0, True


def _compute_external_inject(
    x_flat: torch.Tensor,
    inject_weight: torch.Tensor,
    inject_bias: torch.Tensor | None,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    num_streams: int | torch.SymInt,
) -> torch.Tensor:
    """Single shared fallback for unfused ``inject_weight`` (quantized, FP32, or strided)."""
    with autocast_disabled(x_flat.device):
        if isinstance(inject_weight, ConvRotInt8Tensor):
            out = F.linear(x_flat, inject_weight, inject_bias)
        elif inject_weight.dtype is torch.float32 and x_flat.dtype is not torch.float32:
            out = torch.matmul(x_flat.to(torch.float32), inject_weight.transpose(0, 1))
            if inject_bias is not None:
                out = out + inject_bias.to(torch.float32)
        elif inject_bias is not None and inject_bias.dtype is torch.float32:
            flat_dim = x_flat.shape[-1]
            out_2d = torch.mm(
                x_flat.reshape(-1, flat_dim),
                inject_weight.transpose(0, 1),
                out_dtype=torch.float32,
            )
            out = (out_2d + inject_bias).reshape(*leading_shape, num_streams)
        else:
            out = F.linear(x_flat, inject_weight, inject_bias)
        return out if out.dtype is x_flat.dtype else out.to(x_flat.dtype)


def _hc_prepare_int8_linear_fallback(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    down_scale: float | None,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Prefill / general fallback using ``F.linear`` and ``hc_gate_mix``."""
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    flat_dim = num_streams * hidden_dim
    x_flat = x.reshape(*leading_shape, flat_dim)
    with autocast_disabled(x.device):
        if x.dtype is torch.float16:
            down_f32 = ConvRotInt8Tensor.from_quantized(
                down_weight.qdata,
                down_weight.scale,
                group_size=down_weight.group_size,
                logical_dtype=torch.float32,
                act_per_tensor_scale=down_weight.act_per_tensor_scale,
            )
            up_f32 = ConvRotInt8Tensor.from_quantized(
                up_weight.qdata,
                up_weight.scale,
                group_size=up_weight.group_size,
                logical_dtype=torch.float32,
                act_per_tensor_scale=up_weight.act_per_tensor_scale,
            )
            x_f32 = x.to(torch.float32)
            x_f32_flat = x_f32.reshape(*leading_shape, flat_dim)
            if down_scale is None:
                h_low = F.linear(
                    x_f32_flat,
                    down_f32,
                    None if down_bias is None else down_bias.to(torch.float32),
                )
            else:
                h_low = F.linear(x_f32_flat, down_f32, None) * down_scale
                if down_bias is not None:
                    h_low = h_low + down_bias.to(torch.float32)
            if use_silu:
                h_low = F.silu(h_low)
            gate = F.linear(h_low, up_f32, None if up_bias is None else up_bias.to(torch.float32))
            branch_in = gate_mix_fn(gate, x_f32).to(torch.float16)
        else:
            if down_scale is None:
                h_low = F.linear(x_flat, down_weight, down_bias)
            else:
                h_low = F.linear(x_flat, down_weight, None).to(torch.float32) * down_scale
                if down_bias is not None:
                    h_low = h_low + down_bias.to(torch.float32)
            if use_silu:
                h_low = F.silu(h_low)
            if h_low.dtype is not x.dtype:
                h_low = h_low.to(x.dtype)
            gate = F.linear(h_low, up_weight, up_bias)
            branch_in = gate_mix_fn(gate, x)
    if inject_weight is None:
        return branch_in
    inject_logits = _compute_external_inject(
        x_flat, inject_weight, inject_bias, leading_shape=leading_shape, num_streams=num_streams
    )
    return branch_in, inject_logits


def _layout_supports_fused_int8(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
) -> bool:
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    rank = down_weight.shape[0]
    if (
        isinstance(num_streams, torch.SymInt)
        or isinstance(hidden_dim, torch.SymInt)
        or isinstance(rank, torch.SymInt)
    ):
        return False
    return (
        1 <= num_streams <= HC_PREPARE_INT8_MAX_STREAMS
        and hidden_dim > 0
        and 0 < rank <= HC_PREPARE_INT8_MAX_RANK
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and collapse_2d_row_stride(x, trailing_dims=2) is not None
        and all(b is None or b.stride(0) == 1 for b in (down_bias, up_bias, inject_bias))
    )


def _finalize_inject_output(
    x: torch.Tensor,
    branch_in: torch.Tensor,
    inj_out: torch.Tensor,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    *,
    external_inj: bool,
    leading_shape: tuple[int | torch.SymInt, ...],
    num_streams: int,
    flat_dim: int,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if inject_weight is None:
        return branch_in
    if external_inj:
        return branch_in, _compute_external_inject(
            x.reshape(*leading_shape, flat_dim),
            inject_weight,
            inject_bias,
            leading_shape=leading_shape,
            num_streams=num_streams,
        )
    return branch_in, inj_out


def _weights_aligned(align_bytes: int, *tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return all(
            not isinstance(offset := t.storage_offset(), torch.SymInt) and offset % align_bytes == 0
            for t in tensors
        )
    return all(
        t.data_ptr() % align_bytes == 0 and t.storage_offset() % align_bytes == 0 for t in tensors
    )


def _can_launch_m1(
    align_bytes: int,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    inject_weight: torch.Tensor | None,
) -> bool:
    """Return whether the vendor ``M=1`` ConvRot INT8 fast path satisfies weight alignment."""
    if not _weights_aligned(align_bytes, down_weight.qdata, up_weight.qdata):
        return False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        return _weights_aligned(align_bytes, inject_weight.qdata)
    return inject_weight is None or inject_weight.stride(1) == 1


def _optional_row_stride(
    tensor: torch.Tensor | None, *, trailing_dims: int = 1
) -> int | torch.SymInt | None:
    if tensor is None:
        return 0
    if tensor.stride(-1) != 1:
        return None
    return collapse_2d_row_stride(tensor, trailing_dims=trailing_dims)


def _optional_elem_stride(tensor: torch.Tensor | None) -> int | torch.SymInt | None:
    if tensor is None:
        return 0
    return collapse_1d_elem_stride(tensor)


_PROLOGUE_SINGLE_PASS_MAX_DIM = 8192
_PROLOGUE_TWO_PASS_BLOCK_D = 1024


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
    *,
    is_compiling: bool,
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
    eps = 1e-6 if norm is None else norm._eps_value
    weight_offset = 0.0 if norm is None else norm._weight_offset_value
    has_weight = weight is not None
    has_weight_offset = has_weight and (
        is_compiling or isinstance(weight_offset, torch.SymFloat) or weight_offset != 0.0
    )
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
            has_weight_offset=has_weight_offset,
            single_pass=single_pass,
            block_d=block_d,
            apply_norm=apply_norm,
            num_warps=num_warps,
        )
    return output


def apply_hc_prologue_standalone(x: torch.Tensor, prologue: HcPrologue) -> torch.Tensor:
    """Materialize ``residual`` / per-stream ``rms_norm`` prologue outside ConvRot INT8 Stage 1."""
    residual = prologue.residual
    apply_norm = prologue.norm is not None
    out_shape = residual.shape if residual is not None else x.shape

    all_tensors = (x, *prologue.tensors())
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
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
            return _launch_hc_prologue_triton(x, prologue, is_compiling=is_compiling)

    return hc_prologue_reference(
        x,
        residual=prologue.residual,
        residual_scale=prologue.residual_scale,
        residual_scale_mode=prologue.residual_scale_mode,
        norm=prologue.norm,
    )


def _resolve_stream_stage1_strides(
    x: torch.Tensor,
    *,
    num_streams: int,
    hidden_dim: int,
    group_size: int,
    down_block_k: int,
    prologue: HcPrologue | None,
) -> (
    tuple[
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ]
    | None
):
    """Return Stage-1 stream strides if per-stream fused prep can launch, else ``None``."""
    if hidden_dim > 4096 or hidden_dim % group_size != 0 or hidden_dim % down_block_k != 0:
        return None
    residual = None if prologue is None else prologue.residual
    residual_scale = None if prologue is None else prologue.residual_scale
    norm = None if prologue is None else prologue.norm
    norm_weight = None if norm is None else norm._weight
    has_norm = norm is not None

    sx_row = _optional_row_stride(x, trailing_dims=1)
    sr_row = _optional_row_stride(residual, trailing_dims=1)
    srs_row = _optional_elem_stride(residual_scale)
    if sx_row is None or sr_row is None or srs_row is None:
        return None
    if has_norm:
        sx_up: int | torch.SymInt | None = num_streams * hidden_dim
    else:
        up_src = residual if residual is not None else x
        if num_streams > 1 and up_src.stride(-2) != hidden_dim:
            return None
        sx_up = collapse_2d_row_stride(up_src, trailing_dims=2)
    if sx_up is None:
        return None
    if norm_weight is not None and norm_weight.ndim == 2:
        snw_group: int | torch.SymInt = norm_weight.stride(0)
        snw_d: int | torch.SymInt = norm_weight.stride(1)
    else:
        snw_group = 0
        snw_d = norm_weight.stride(0) if norm_weight is not None else 0
    return sx_row, sr_row, srs_row, snw_group, snw_d, sx_up


def _launch_int8_m1(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    down_scale: float,
    inject_mode: int,
    external_inj: bool,
    m1_plan_launch: Callable[[HcPrepareInt8M1Operands], None],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
    rank, flat_dim = int(down_weight.shape[0]), num_streams * hidden_dim
    device = x.device
    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)

    x_flat = x.reshape(flat_dim)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )
    down_s, up_s = down_weight.scale.view(-1), up_weight.scale.view(-1)
    q_inj = (
        inject_weight
        if (inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor))
        else None
    )
    sw_inj_row = (
        int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0
    )
    down_act_scale = (
        down_weight.act_per_tensor_scale if down_weight.act_per_tensor_scale is not None else down_s
    )
    up_act_scale = (
        up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s
    )
    operands = HcPrepareInt8M1Operands(
        x_flat=x_flat,
        down_qdata=down_weight.qdata,
        down_scale=down_s,
        down_act_scale=down_act_scale,
        up_qdata=up_weight.qdata,
        up_scale=up_s,
        up_act_scale=up_act_scale,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_unquantized_weight=inject_weight if inject_mode == 1 else None,
        inject_qdata=None if q_inj is None else q_inj.qdata,
        inject_scale=None if q_inj is None else q_inj.scale.view(-1),
        inject_bias=inject_bias,
        branch_in=branch_in,
        inj_out=inj_out,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        flat_dim=flat_dim,
        n_down=n_down,
        inject_mode=inject_mode,
        sw_inj_row=sw_inj_row,
        use_silu=use_silu,
        down_has_static_scale=down_weight.act_per_tensor_scale is not None,
        up_has_static_scale=up_weight.act_per_tensor_scale is not None,
        down_group_size=down_weight.group_size,
        up_group_size=up_weight.group_size,
        down_proj_scale=down_scale,
    )
    m1_plan_launch(operands)
    return _finalize_inject_output(
        x,
        branch_in,
        inj_out,
        inject_weight,
        inject_bias,
        external_inj=external_inj,
        leading_shape=leading_shape,
        num_streams=num_streams,
        flat_dim=flat_dim,
    )


def _launch_int8_tc(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    down_scale: float,
    prologue: HcPrologue | None,
    target: AcceleratorTarget,
    plan: HcPrepareTcPlan,
    leading_shape: tuple[int | torch.SymInt, ...],
    total_rows: int | torch.SymInt,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    inject_mode: int,
    external_inj: bool,
    stream_strides: tuple[
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    device = x.device
    flat_dim = num_streams * hidden_dim
    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)

    sx_row_s1, sr_row, srs_row, snw_group, snw_d, sx_up = stream_strides
    residual = None if prologue is None else prologue.residual
    residual_scale = None if prologue is None else prologue.residual_scale
    residual_scale_mode = "identity" if prologue is None else prologue.residual_scale_mode
    norm = None if prologue is None else prologue.norm
    norm_weight = None if norm is None else norm._weight
    has_norm = norm is not None
    norm_eps = 1e-6 if norm is None else norm._eps_value
    norm_weight_offset = 0.0 if norm is None else norm._weight_offset_value

    x_q = torch.empty((total_rows, flat_dim), dtype=torch.int8, device=device)
    x_scale = torch.empty((total_rows, num_streams), dtype=torch.float32, device=device)
    partials = torch.empty((plan.split_k, total_rows, n_down), dtype=torch.float32, device=device)
    hq = torch.empty((total_rows, rank), dtype=torch.int8, device=device)
    hs = torch.empty((total_rows,), dtype=torch.float32, device=device)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )
    if has_norm:
        x_for_up = torch.empty((total_rows, num_streams, hidden_dim), dtype=x.dtype, device=device)
    else:
        x_for_up = residual if residual is not None else x

    down_s, up_s = down_weight.scale.view(-1), up_weight.scale.view(-1)
    q_inj = (
        inject_weight
        if (inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor))
        else None
    )
    block_g_up = triton.next_power_of_2(num_streams)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if plan.use_pdl else {}
    hip_opts = lds_only_fence_options(plan.lds_only_fences)

    block_h_prep = max(256, triton.next_power_of_2(hidden_dim))
    use_warp32, prep_warps, prep_grid_x = warp32_launch_config(
        target,
        total_rows * num_streams,
        block_h_prep,
        down_weight.group_size,
        default_num_warps=plan.prep_default_warps,
        num_wgps=device_multiprocessor_count(device),
    )
    # Pass branch_in (already mutated) for unused writeable pointers so Dynamo's direct
    # Triton wrapper never falsely marks read-only inputs as mutated.
    has_norm_weight_offset = norm_weight is not None and (
        torch.compiler.is_compiling()
        or isinstance(norm_weight_offset, torch.SymFloat)
        or norm_weight_offset != 0.0
    )
    k_per_split = (
        ((flat_dim + plan.split_k - 1) // plan.split_k + plan.down_block_k - 1)
        // plan.down_block_k
        * plan.down_block_k
    )
    down_one_shot = k_per_split == plan.down_block_k
    reduce_split_k = triton.next_power_of_2(plan.split_k)

    with device_context(device):
        hc_prep_int8_streams_kernel[(prep_grid_x,)](
            x,
            residual if residual is not None else branch_in,
            residual_scale if residual_scale is not None else x,
            norm_weight if norm_weight is not None else x,
            down_weight.act_per_tensor_scale
            if down_weight.act_per_tensor_scale is not None
            else x_scale,
            x_for_up if has_norm else branch_in,
            x_q,
            x_scale,
            total_rows,
            num_streams,
            hidden_dim,
            sx_row_s1,
            sr_row,
            srs_row,
            snw_group,
            snw_d,
            norm_eps,
            norm_weight_offset,
            block_h=block_h_prep,
            group_size=down_weight.group_size,
            inv_sqrt_g=down_weight.group_size**-0.5,
            has_residual=residual is not None,
            has_residual_scale=residual_scale is not None,
            res_scale_hc_sigmoid=residual_scale_mode == "hc_sigmoid",
            has_norm=has_norm,
            has_norm_weight=norm_weight is not None,
            is_grouped_norm_weight=norm_weight is not None and norm_weight.ndim == 2,
            has_norm_weight_offset=has_norm_weight_offset,
            write_y_norm=has_norm,
            has_static_scale=down_weight.act_per_tensor_scale is not None,
            accelerator_backend=target.backend,
            use_warp32=use_warp32,
            use_pdl=plan.use_pdl,
            num_warps=prep_warps,
            **hip_opts,
            **pdl_opts,
        )
        hc_down_int8_tc_kernel[
            (
                triton.cdiv(n_down, plan.down_block_n),
                triton.cdiv(total_rows, plan.block_m),
                plan.split_k,
            )
        ](
            x_q,
            x_scale,
            down_weight.qdata,
            down_s,
            x_for_up,
            inject_weight if inject_mode == 1 else x_for_up,
            q_inj.qdata if q_inj is not None else down_weight.qdata,
            q_inj.scale.view(-1) if q_inj is not None else down_s,
            partials,
            total_rows,
            rank,
            flat_dim,
            n_down,
            sx_up,
            int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0,
            inject_mode=inject_mode,
            split_k=plan.split_k,
            block_m=plan.block_m,
            block_n=plan.down_block_n,
            block_k=plan.down_block_k,
            use_pdl=plan.use_pdl,
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            one_shot=down_one_shot,
            num_warps=plan.down_num_warps,
            num_stages=plan.down_num_stages,
            **hip_opts,
            **pdl_opts,
        )
        hc_reduce_rot_quant_kernel[(total_rows,)](
            partials,
            down_bias if down_bias is not None else x_for_up,
            inject_bias if inject_bias is not None else x_for_up,
            up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s,
            hq,
            hs,
            inj_out,
            total_rows,
            rank,
            num_streams,
            n_down,
            plan.split_k,
            down_scale,
            use_silu=use_silu,
            has_down_bias=down_bias is not None,
            has_inj=has_fused_inj,
            has_inj_bias=inject_bias is not None,
            has_static_scale=up_weight.act_per_tensor_scale is not None,
            split_k=reduce_split_k,
            group_size=up_weight.group_size,
            inv_sqrt_g=1.0 / math.sqrt(up_weight.group_size),
            block_r=plan.reduce_block_n,
            block_g=max(2, block_g_up),
            accelerator_backend=target.backend,
            use_pdl=plan.use_pdl,
            num_warps=plan.reduce_num_warps,
            num_stages=plan.reduce_num_stages,
            **hip_opts,
            **pdl_opts,
        )
        hc_up_mix_int8_tc_kernel[
            (triton.cdiv(hidden_dim, plan.up_block_h), triton.cdiv(total_rows, plan.up_block_m))
        ](
            hq,
            hs,
            up_weight.qdata,
            up_s,
            x_for_up,
            up_bias if up_bias is not None else x_for_up,
            branch_in,
            total_rows,
            rank,
            hidden_dim,
            sx_up,
            num_streams=num_streams,
            block_g=block_g_up,
            has_up_bias=up_bias is not None,
            r_fits=rank <= plan.up_block_r,
            block_m=plan.up_block_m,
            block_h=plan.up_block_h,
            block_r=plan.up_block_r,
            use_pdl=plan.use_pdl,
            num_warps=plan.up_num_warps,
            num_stages=plan.up_num_stages,
            **hip_opts,
            **pdl_opts,
        )

    return _finalize_inject_output(
        x_for_up,
        branch_in,
        inj_out,
        inject_weight,
        inject_bias,
        external_inj=external_inj,
        leading_shape=leading_shape,
        num_streams=num_streams,
        flat_dim=flat_dim,
    )


def run_hc_prepare_int8(  # noqa: PLR0913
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
    prologue: HcPrologue | None,
    target: AcceleratorTarget,
    backend: HyperConnectionsBackend,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ConvRot INT8 ``hc_prepare`` across ``M=1``, small-batch TC/WMMA, and prefill."""
    stream_source = x if prologue is None else prologue.stream_source(x)
    leading_shape = stream_source.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    device = x.device
    is_dynamic = torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt)
    concrete_rows: int | None = None if is_dynamic else int(total_rows)

    def _materialize_streams() -> torch.Tensor:
        return x if prologue is None else apply_hc_prologue_standalone(x, prologue)

    if not _layout_supports_fused_int8(
        stream_source, down_weight, down_bias=down_bias, up_bias=up_bias, inject_bias=inject_bias
    ):
        return _hc_prepare_int8_linear_fallback(
            _materialize_streams(),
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

    num_streams, hidden_dim = int(stream_source.shape[-2]), int(stream_source.shape[-1])
    rank = int(down_weight.shape[0])
    inject_mode, external_inj = _resolve_inject_mode(
        stream_source, down_weight, inject_weight, allow_fp32_unquantized=False
    )
    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)
    plan = backend.plan_int8_tc(
        target,
        HcPrepareInputs(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=n_down,
            total_rows=concrete_rows,
        ),
        num_sms=0 if is_dynamic else device_multiprocessor_count(device),
    )
    stream_strides = _resolve_stream_stage1_strides(
        x,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        group_size=down_weight.group_size,
        down_block_k=plan.down_block_k,
        prologue=prologue,
    )

    # 1. Single-token decode (M=1):
    #    - With prologue on PDL-enabled GPUs and eligible Stage 1, run the 4-kernel fused TC path.
    #    - Otherwise use the dedicated M=1 vendor path (NVIDIA dp4a / AMD RDNA4 2-kernel v_dot4).
    is_static_m1 = not isinstance(total_rows, torch.SymInt) and int(total_rows) == 1
    prefer_fused_prologue_m1 = (
        prologue is not None and plan.use_pdl and (stream_strides is not None)
    )
    if is_static_m1 and not prefer_fused_prologue_m1:
        m1_inject_mode, m1_external_inj = _resolve_inject_mode(
            stream_source, down_weight, inject_weight, allow_fp32_unquantized=True
        )
        m1_n_down = rank + (num_streams if m1_inject_mode != 0 else 0)
        m1_plan = backend.plan_int8_m1(
            target,
            HcPrepareInputs(
                num_streams=num_streams,
                hidden_dim=hidden_dim,
                rank=rank,
                n_down=m1_n_down,
                total_rows=1,
            ),
            num_sms=0 if is_dynamic else device_multiprocessor_count(device),
        )
        if _can_launch_m1(m1_plan.align_bytes, down_weight, up_weight, inject_weight=inject_weight):
            x_mat = _materialize_streams()
            if not x_mat.is_contiguous():
                x_mat = x_mat.contiguous()
            return _launch_int8_m1(
                x_mat,
                down_weight,
                up_weight,
                down_bias=down_bias,
                up_bias=up_bias,
                inject_weight=inject_weight,
                inject_bias=inject_bias,
                use_silu=use_silu,
                down_scale=1.0 if down_scale is None else down_scale,
                inject_mode=m1_inject_mode,
                external_inj=m1_external_inj,
                m1_plan_launch=m1_plan.launch,
            )

    # 2. Large-batch prefill or exotic non-stream-aligned shapes: ConvRot INT8 linear fallback.
    if stream_strides is None or (
        concrete_rows is not None and concrete_rows > plan.max_fused_rows
    ):
        return _hc_prepare_int8_linear_fallback(
            _materialize_streams(),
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

    # 3. Small-batch / dynamic-compile 4-kernel INT8 Tensor-Core/WMMA fused path.
    return _launch_int8_tc(
        x,
        down_weight,
        up_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_weight=inject_weight,
        inject_bias=inject_bias,
        use_silu=use_silu,
        down_scale=1.0 if down_scale is None else down_scale,
        prologue=prologue,
        target=target,
        plan=plan,
        leading_shape=leading_shape,
        total_rows=total_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        inject_mode=inject_mode,
        external_inj=external_inj,
        stream_strides=stream_strides,
    )


__all__ = [
    "apply_hc_prologue_standalone",
    "run_hc_prepare_int8",
]

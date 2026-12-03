"""Pure-Triton generalized RMSNorm and Hyper-Connections stream-mix kernels."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from .reference import NormGateType, ResidualScaleMode

_SINGLE_PASS_MAX_DIM = 8192
_TWO_PASS_BLOCK_D = 1024
_HC_MIX_SMALL_ROWS_MAX = 16


@triton.jit
def _load_with_optional_residual(
    x_ptr,
    res_ptr,
    aux_ptr,
    x_row_off,
    r_row_off,
    aux_row_off,
    res_scale_val,
    aux_gate_val,
    offs_d,
    d_mask,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
):
    x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if has_residual_aux:
        aux_val = tl.load(aux_ptr + aux_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        if has_residual_aux_gate:
            aux_val = tl.sigmoid(aux_gate_val) * aux_val
        x_val = x_val + aux_val
    if has_residual:
        if has_residual_scale:
            x_val = x_val * res_scale_val
        r_val = tl.load(res_ptr + r_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        h_val = (r_val + x_val).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs_d, h_val, mask=d_mask)
        x_val = h_val.to(tl.float32)
    return x_val


@triton.jit
def _apply_rms_scale_and_gate(
    out,
    w_ptr,
    w_group_off,
    gate_ptr,
    g_row_off,
    offs_d,
    sw,
    d_mask,
    weight_offset,
    has_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
):
    if has_weight:
        w_val = tl.load(w_ptr + w_group_off + offs_d * sw, mask=d_mask, other=0.0).to(tl.float32)
        if has_weight_offset:
            w_val = w_val + weight_offset
        out = out * w_val
    if has_gate:
        g_val = tl.load(gate_ptr + g_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        g_act = tl.sigmoid(g_val) if gate_is_sigmoid else (g_val * tl.sigmoid(g_val))
        out = out * g_act
    return out


@triton.jit
def _resolve_rms_norm_row_state(
    res_scale_ptr,
    aux_gate_ptr,
    row,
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
    saux_row,
    sag_row,
    sw_group,
    sg0,
    sg1,
    sg2,
    is_2d_strided: tl.constexpr,
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
):
    tok_idx = (row // num_groups) if has_residual_scale else row
    if is_2d_strided:
        r_row_off = row * sr2
        g_row_off = row * sg2
        x_row_off = tok_idx * sx2
    else:
        r2 = row % n2
        rem = row // n2
        r1 = rem % n1
        r0 = rem // n1
        r_row_off = r0 * sr0 + r1 * sr1 + r2 * sr2
        g_row_off = r0 * sg0 + r1 * sg1 + r2 * sg2
        x_row_off = tok_idx * sx2 if has_residual_scale else (r0 * sx0 + r1 * sx1 + r2 * sx2)
    w_group_off = (row % num_groups) * sw_group if (has_weight and is_grouped_weight) else 0
    if has_residual_scale:
        rs_val = tl.load(res_scale_ptr + row * srs_row).to(tl.float32)
        if res_scale_hc_sigmoid:
            rs_val = 2.0 * tl.sigmoid(rs_val / tl.cast(num_groups, tl.float32))
    else:
        rs_val = 1.0
    aux_row_off = tok_idx * saux_row if has_residual_aux else 0
    if has_residual_aux and has_residual_aux_gate:
        ag_val = tl.load(aux_gate_ptr + tok_idx * sag_row).to(tl.float32)
    else:
        ag_val = 0.0
    return x_row_off, r_row_off, g_row_off, w_group_off, aux_row_off, rs_val, ag_val


@triton.jit
def rms_norm_kernel(
    x_ptr,
    res_ptr,
    res_scale_ptr,
    aux_ptr,
    aux_gate_ptr,
    w_ptr,
    gate_ptr,
    y_ptr,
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
    saux_row,
    sag_row,
    sw_group,
    sw,
    sg0,
    sg1,
    sg2,
    sy_row,
    eps,
    weight_offset,
    is_2d_strided: tl.constexpr,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    single_pass: tl.constexpr,
    block_d: tl.constexpr,
):
    """Apply FP32-accumulated RMSNorm with optional residual combine, scale, and gate."""
    row = tl.program_id(0).to(tl.int64)
    y_row_off = row * sy_row
    x_row_off, r_row_off, g_row_off, w_group_off, aux_row_off, rs_val, ag_val = (
        _resolve_rms_norm_row_state(
            res_scale_ptr,
            aux_gate_ptr,
            row,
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
            saux_row,
            sag_row,
            sw_group,
            sg0,
            sg1,
            sg2,
            is_2d_strided=is_2d_strided,
            has_residual_scale=has_residual_scale,
            res_scale_hc_sigmoid=res_scale_hc_sigmoid,
            has_residual_aux=has_residual_aux,
            has_residual_aux_gate=has_residual_aux_gate,
            has_weight=has_weight,
            is_grouped_weight=is_grouped_weight,
        )
    )

    if single_pass:
        offs_d = tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_val = _load_with_optional_residual(
            x_ptr,
            res_ptr,
            aux_ptr,
            x_row_off,
            r_row_off,
            aux_row_off,
            rs_val,
            ag_val,
            offs_d,
            d_mask,
            has_residual,
            has_residual_scale,
            has_residual_aux,
            has_residual_aux_gate,
        )
        inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
        out = _apply_rms_scale_and_gate(
            x_val * inv_rms,
            w_ptr,
            w_group_off,
            gate_ptr,
            g_row_off,
            offs_d,
            sw,
            d_mask,
            weight_offset,
            has_weight,
            has_weight_offset,
            has_gate,
            gate_is_sigmoid,
        )
        tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)
        return

    # Two-pass reduction for very wide hidden dimensions (hidden_dim > _SINGLE_PASS_MAX_DIM).
    sum_sq = tl.zeros([block_d], dtype=tl.float32)
    for d_start in range(0, hidden_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_tile = _load_with_optional_residual(
            x_ptr,
            res_ptr,
            aux_ptr,
            x_row_off,
            r_row_off,
            aux_row_off,
            rs_val,
            ag_val,
            offs_d,
            d_mask,
            has_residual,
            has_residual_scale,
            has_residual_aux,
            has_residual_aux_gate,
        )
        sum_sq += x_tile * x_tile
    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden_dim + eps)

    for d_start in range(0, hidden_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        src_ptr = res_ptr if has_residual else x_ptr
        src_row_off = r_row_off if has_residual else x_row_off
        x_tile = tl.load(src_ptr + src_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        out = _apply_rms_scale_and_gate(
            x_tile * inv_rms,
            w_ptr,
            w_group_off,
            gate_ptr,
            g_row_off,
            offs_d,
            sw,
            d_mask,
            weight_offset,
            has_weight,
            has_weight_offset,
            has_gate,
            gate_is_sigmoid,
        )
        tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)


def _stride_merges(
    prev_stride: int | torch.SymInt,
    curr_stride: int | torch.SymInt,
    dim: int | torch.SymInt,
) -> bool:
    return (
        not isinstance(dim, torch.SymInt)
        and not isinstance(prev_stride, torch.SymInt)
        and not isinstance(curr_stride, torch.SymInt)
        and prev_stride == dim * curr_stride
    )


def _collapse_outer_dims_with_residual(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None = None,
) -> (
    tuple[
        int | torch.SymInt,
        bool,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ]
    | None
):
    """Collapse leading dims into <= 3 strided axes without copying or specializing SymInts."""
    hidden_dim = x.shape[-1]
    if (
        x.is_contiguous()
        and (gate is None or gate.is_contiguous())
        and (residual is None or residual.is_contiguous())
    ):
        total_rows = x.numel() // hidden_dim
        return (
            total_rows,
            True,
            1,
            1,
            0,
            0,
            hidden_dim,
            0,
            0,
            hidden_dim,
            0,
            0,
            hidden_dim,
        )

    outer_shape = list(x.shape[:-1])
    x_strides = list(x.stride()[:-1])
    r_strides = list(residual.stride()[:-1]) if residual is not None else [0] * len(outer_shape)
    g_strides = list(gate.stride()[:-1]) if gate is not None else [0] * len(outer_shape)

    merged_shape: list[int | torch.SymInt] = []
    merged_sx: list[int | torch.SymInt] = []
    merged_sr: list[int | torch.SymInt] = []
    merged_sg: list[int | torch.SymInt] = []
    for dim, sx, sr, sg in zip(outer_shape, x_strides, r_strides, g_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if (
            merged_shape
            and _stride_merges(merged_sx[-1], sx, dim)
            and (residual is None or _stride_merges(merged_sr[-1], sr, dim))
            and (gate is None or _stride_merges(merged_sg[-1], sg, dim))
        ):
            merged_shape[-1] = merged_shape[-1] * dim
            merged_sx[-1] = sx
            merged_sr[-1] = sr
            merged_sg[-1] = sg
        else:
            merged_shape.append(dim)
            merged_sx.append(sx)
            merged_sr.append(sr)
            merged_sg.append(sg)

    if len(merged_shape) > 3:
        return None
    if len(merged_shape) == 0:
        return 1, True, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
    if len(merged_shape) == 1:
        return (
            merged_shape[0],
            True,
            1,
            1,
            0,
            0,
            merged_sx[0],
            0,
            0,
            merged_sr[0],
            0,
            0,
            merged_sg[0],
        )

    total_rows: int | torch.SymInt = 1
    for dim in merged_shape:
        total_rows = total_rows * dim
    while len(merged_shape) < 3:
        merged_shape.insert(0, 1)
        merged_sx.insert(0, 0)
        merged_sr.insert(0, 0)
        merged_sg.insert(0, 0)
    return (
        total_rows,
        False,
        merged_shape[1],
        merged_shape[2],
        merged_sx[0],
        merged_sx[1],
        merged_sx[2],
        merged_sr[0],
        merged_sr[1],
        merged_sr[2],
        merged_sg[0],
        merged_sg[1],
        merged_sg[2],
    )


def _collapse_outer_dims(
    x: torch.Tensor,
    gate: torch.Tensor | None,
) -> (
    tuple[
        int | torch.SymInt,
        bool,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ]
    | None
):
    collapsed = _collapse_outer_dims_with_residual(x, gate, None)
    if collapsed is None:
        return None
    total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, _sr0, _sr1, _sr2, sg0, sg1, sg2 = collapsed
    return total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, sg0, sg1, sg2


def _collapse_2d_row_stride(
    tensor: torch.Tensor,
    *,
    trailing_dims: int = 1,
) -> int | torch.SymInt | None:
    """Return single row stride over leading dims when collapsible, else ``None``."""
    if tensor.ndim < trailing_dims or tensor.stride(-1) != 1:
        return None
    if tensor.is_contiguous():
        return math.prod(tensor.shape[-trailing_dims:])
    outer_shape = tensor.shape[:-trailing_dims]
    outer_strides = tensor.stride()[:-trailing_dims]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and not _stride_merges(prev_stride, stride, dim):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def _collapse_1d_elem_stride(tensor: torch.Tensor) -> int | torch.SymInt | None:
    """Return single element stride over all dims when collapsible to 1-D, else ``None``."""
    if tensor.is_contiguous():
        return 1
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and not _stride_merges(prev_stride, stride, dim):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def can_launch_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None = None,
    *,
    residual_scale: torch.Tensor | None = None,
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> bool:
    """Return whether ``rms_norm_kernel`` can launch zero-copy for the given inputs."""
    if x.shape[-1] <= 0:
        return False
    if residual_scale is not None:
        assert residual is not None
        base_ok = (
            _collapse_outer_dims_with_residual(residual, gate, None) is not None
            and _collapse_2d_row_stride(x) is not None
            and _collapse_1d_elem_stride(residual_scale) is not None
        )
    else:
        base_ok = _collapse_outer_dims_with_residual(x, gate, residual) is not None
    return (
        base_ok
        and (residual_aux is None or _collapse_2d_row_stride(residual_aux) is not None)
        and (residual_aux_gate is None or _collapse_1d_elem_stride(residual_aux_gate) is not None)
    )


def _select_rms_norm_schedule(hidden_dim: int) -> tuple[bool, int, int]:
    single_pass = hidden_dim <= _SINGLE_PASS_MAX_DIM
    if not single_pass:
        return False, _TWO_PASS_BLOCK_D, 4
    block_d = max(16, triton.next_power_of_2(hidden_dim))
    if block_d <= 256:
        num_warps = 2
    elif block_d <= 1024:
        num_warps = 4
    elif block_d <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    return True, block_d, num_warps


def _resolve_rms_norm_strides(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
) -> tuple[
    tuple[int | torch.SymInt, ...],
    int | torch.SymInt,
    bool,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
]:
    if residual_scale is not None:
        assert residual is not None
        collapsed = _collapse_outer_dims_with_residual(residual, gate, None)
        assert collapsed is not None
        total_rows, is_2d_strided, n1, n2, sr0, sr1, sr2, _u0, _u1, _u2, sg0, sg1, sg2 = collapsed
        sx_tok = _collapse_2d_row_stride(x)
        assert sx_tok is not None
        sx0: int | torch.SymInt = 0
        sx1: int | torch.SymInt = 0
        sx2: int | torch.SymInt = sx_tok
        out_shape: tuple[int | torch.SymInt, ...] = tuple(residual.shape)
    else:
        collapsed = _collapse_outer_dims_with_residual(x, gate, residual)
        assert collapsed is not None
        total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, sr0, sr1, sr2, sg0, sg1, sg2 = collapsed
        out_shape = tuple(x.shape)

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

    srs_val = _collapse_1d_elem_stride(residual_scale) if residual_scale is not None else 0
    saux_val = _collapse_2d_row_stride(residual_aux) if residual_aux is not None else 0
    sag_val = _collapse_1d_elem_stride(residual_aux_gate) if residual_aux_gate is not None else 0
    assert srs_val is not None
    assert saux_val is not None
    assert sag_val is not None
    return (
        out_shape,
        total_rows,
        is_2d_strided,
        n1,
        n2,
        sx0,
        sx1,
        sx2,
        sr0,
        sr1,
        sr2,
        srs_val,
        saux_val,
        sag_val,
        num_groups,
        sw_group,
        sw,
        sg0,
        sg1,
        sg2,
    )


def rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    gate: torch.Tensor | None,
    gate_type: NormGateType,
    eps: float,
    weight_offset: float,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton generalized RMSNorm on ``x.device``."""
    (
        out_shape,
        total_rows,
        is_2d_strided,
        n1,
        n2,
        sx0,
        sx1,
        sx2,
        sr0,
        sr1,
        sr2,
        srs_row,
        saux_row,
        sag_row,
        num_groups,
        sw_group,
        sw,
        sg0,
        sg1,
        sg2,
    ) = _resolve_rms_norm_strides(
        x, weight, gate, residual, residual_scale, residual_aux, residual_aux_gate
    )
    hidden_dim = int(x.shape[-1])
    output = out if out is not None else torch.empty(out_shape, dtype=x.dtype, device=x.device)
    single_pass, block_d, num_warps = _select_rms_norm_schedule(hidden_dim)

    # Pass output (already mutated) for unused residual and x for unused read-only tensors so
    # Dynamo's direct Triton wrapper never falsely marks read-only inputs as mutated.
    has_weight = weight is not None
    has_weight_offset = has_weight and (
        torch.compiler.is_compiling()
        or isinstance(weight_offset, torch.SymFloat)
        or weight_offset != 0.0
    )
    with device_context(x.device):
        rms_norm_kernel[(total_rows,)](
            x,
            residual if residual is not None else output,
            residual_scale if residual_scale is not None else x,
            residual_aux if residual_aux is not None else x,
            residual_aux_gate if residual_aux_gate is not None else x,
            weight if weight is not None else x,
            gate if gate is not None else x,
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
            saux_row,
            sag_row,
            sw_group,
            sw,
            sg0,
            sg1,
            sg2,
            hidden_dim,
            eps,
            weight_offset,
            is_2d_strided=is_2d_strided,
            has_residual=residual is not None,
            has_residual_scale=residual_scale is not None,
            res_scale_hc_sigmoid=residual_scale_mode == "hc_sigmoid",
            has_residual_aux=residual_aux is not None,
            has_residual_aux_gate=residual_aux_gate is not None,
            has_weight=has_weight,
            is_grouped_weight=weight is not None and weight.ndim == 2,
            has_weight_offset=has_weight_offset,
            has_gate=gate is not None,
            gate_is_sigmoid=gate_type == "sigmoid",
            single_pass=single_pass,
            block_d=block_d,
            num_warps=num_warps,
        )
    return output


@triton.jit(do_not_specialize=["total_rows"])
def hc_gate_mix_kernel(
    gate_ptr,
    x_ptr,
    out_ptr,
    total_rows,
    num_groups,
    hidden_dim,
    sg_row,
    sg_group,
    sx_row,
    sx_group,
    so_row,
    static_groups: tl.constexpr,
    block_h: tl.constexpr,
):
    """Compute ``(sigmoid(gate) * x).mean(dim=-2)`` in FP32 without intermediate buffers."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    mask = offs_h < hidden_dim
    offs_i64 = offs_h.to(tl.int64)
    g_base = row * sg_row + offs_i64
    x_base = row * sx_row + offs_i64
    acc = tl.zeros([block_h], dtype=tl.float32)
    if static_groups > 0:
        for g in tl.static_range(0, static_groups):
            gv = tl.load(gate_ptr + g_base + g * sg_group, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + x_base + g * sx_group, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(gv) * xv
        acc = acc * (1.0 / static_groups)
    else:
        for g in range(num_groups):
            g_i64 = tl.cast(g, tl.int64)
            gv = tl.load(gate_ptr + g_base + g_i64 * sg_group, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + x_base + g_i64 * sx_group, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(gv) * xv
        acc = acc / tl.cast(num_groups, tl.float32)
    tl.store(out_ptr + row * so_row + offs_i64, acc.to(out_ptr.dtype.element_ty), mask=mask)


def can_launch_hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> bool:
    """Return whether ``hc_gate_mix_kernel`` can launch zero-copy for ``gate`` and ``x``."""
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    if (not isinstance(hidden_dim, torch.SymInt) and hidden_dim <= 0) or (
        not isinstance(num_groups, torch.SymInt) and num_groups <= 0
    ):
        return False
    gate_view = gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
    return (
        _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and _collapse_2d_row_stride(gate_view, trailing_dims=2) is not None
    )


def hc_gate_mix_triton(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Launch fused pure-Triton ``(sigmoid(gate) * x).mean(dim=-2)`` on ``x.device``."""
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    gate_view = gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
    sx_row = _collapse_2d_row_stride(x, trailing_dims=2)
    sg_row = _collapse_2d_row_stride(gate_view, trailing_dims=2)
    assert sx_row is not None
    assert sg_row is not None

    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    out = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=x.device)

    if isinstance(total_rows, torch.SymInt):
        block_h = 256
        num_warps = 4
    elif total_rows <= _HC_MIX_SMALL_ROWS_MAX:
        block_h = 128
        num_warps = 2
    else:
        block_h = 512
        num_warps = 4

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


__all__ = [
    "can_launch_hc_gate_mix",
    "can_launch_rms_norm",
    "hc_gate_mix_kernel",
    "hc_gate_mix_triton",
    "rms_norm_kernel",
    "rms_norm_triton",
]

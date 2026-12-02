"""Pure-Triton generalized RMSNorm kernel (plain, zero-centered, and SiLU/Sigmoid gated)."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN201, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from .reference import NormGateType

_SINGLE_PASS_MAX_DIM = 8192
_TWO_PASS_BLOCK_D = 1024


@triton.jit
def _load_with_optional_residual(
    x_ptr,
    res_ptr,
    x_row_off,
    r_row_off,
    offs_d,
    d_mask,
    has_residual: tl.constexpr,
):
    x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if has_residual:
        r_val = tl.load(res_ptr + r_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        h_val = (x_val + r_val).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs_d, h_val, mask=d_mask)
        x_val = h_val.to(tl.float32)
    return x_val


@triton.jit
def _apply_rms_scale_and_gate(
    out,
    w_ptr,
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
        w_val = tl.load(w_ptr + offs_d * sw, mask=d_mask, other=0.0).to(tl.float32)
        if has_weight_offset:
            w_val = w_val + weight_offset
        out = out * w_val
    if has_gate:
        g_val = tl.load(gate_ptr + g_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        g_act = tl.sigmoid(g_val) if gate_is_sigmoid else (g_val * tl.sigmoid(g_val))
        out = out * g_act
    return out


@triton.jit
def rms_norm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    y_ptr,
    hidden_dim,
    n1,
    n2,
    sx0,
    sx1,
    sx2,
    sr0,
    sr1,
    sr2,
    sw,
    sg0,
    sg1,
    sg2,
    sy_row,
    eps,
    weight_offset,
    is_2d_strided: tl.constexpr,
    has_residual: tl.constexpr,
    has_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    single_pass: tl.constexpr,
    block_d: tl.constexpr,
):
    """Apply FP32-accumulated RMSNorm with optional in-place residual add, scale, and gate."""
    row = tl.program_id(0).to(tl.int64)
    if is_2d_strided:
        x_row_off = row * sx2
        r_row_off = row * sr2
        g_row_off = row * sg2
    else:
        r2 = row % n2
        rem = row // n2
        r1 = rem % n1
        r0 = rem // n1
        x_row_off = r0 * sx0 + r1 * sx1 + r2 * sx2
        r_row_off = r0 * sr0 + r1 * sr1 + r2 * sr2
        g_row_off = r0 * sg0 + r1 * sg1 + r2 * sg2
    y_row_off = row * sy_row

    if single_pass:
        offs_d = tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_val = _load_with_optional_residual(
            x_ptr, res_ptr, x_row_off, r_row_off, offs_d, d_mask, has_residual
        )
        inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
        out = _apply_rms_scale_and_gate(
            x_val * inv_rms,
            w_ptr,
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

    # Two-pass reduction for very wide hidden dimensions (hidden_dim > 4096).
    sum_sq = tl.zeros([block_d], dtype=tl.float32)
    for d_start in range(0, hidden_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_tile = _load_with_optional_residual(
            x_ptr, res_ptr, x_row_off, r_row_off, offs_d, d_mask, has_residual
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


def can_launch_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None = None,
) -> bool:
    """Return whether ``rms_norm_kernel`` can launch zero-copy for ``x``, ``gate``, ``residual``."""
    return x.shape[-1] > 0 and _collapse_outer_dims_with_residual(x, gate, residual) is not None


def rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    gate: torch.Tensor | None,
    gate_type: NormGateType,
    eps: float,
    weight_offset: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton generalized RMSNorm on ``x.device``."""
    collapsed = _collapse_outer_dims_with_residual(x, gate, residual)
    assert collapsed is not None
    (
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
        sg0,
        sg1,
        sg2,
    ) = collapsed
    hidden_dim = int(x.shape[-1])
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)

    single_pass = hidden_dim <= _SINGLE_PASS_MAX_DIM
    if single_pass:
        block_d = max(16, triton.next_power_of_2(hidden_dim))
        if block_d <= 256:
            num_warps = 2
        elif block_d <= 1024:
            num_warps = 4
        elif block_d <= 4096:
            num_warps = 8
        else:
            num_warps = 16
    else:
        block_d = _TWO_PASS_BLOCK_D
        num_warps = 4

    # Pass output (already mutated) for unused residual and x for unused read-only tensors so
    # Dynamo's direct Triton wrapper never falsely marks read-only inputs as mutated.
    has_residual = residual is not None
    has_weight = weight is not None
    has_gate = gate is not None
    has_weight_offset = has_weight and (
        torch.compiler.is_compiling()
        or isinstance(weight_offset, torch.SymFloat)
        or weight_offset != 0.0
    )
    res_arg = residual if residual is not None else output
    w_arg = weight if weight is not None else x
    g_arg = gate if gate is not None else x
    sw = weight.stride(0) if weight is not None else 0

    with device_context(x.device):
        rms_norm_kernel[(total_rows,)](
            x,
            res_arg,
            w_arg,
            g_arg,
            output,
            hidden_dim,
            n1,
            n2,
            sx0,
            sx1,
            sx2,
            sr0,
            sr1,
            sr2,
            sw,
            sg0,
            sg1,
            sg2,
            hidden_dim,
            eps,
            weight_offset,
            is_2d_strided=is_2d_strided,
            has_residual=has_residual,
            has_weight=has_weight,
            has_weight_offset=has_weight_offset,
            has_gate=has_gate,
            gate_is_sigmoid=gate_type == "sigmoid",
            single_pass=single_pass,
            block_d=block_d,
            num_warps=num_warps,
        )
    return output


__all__ = [
    "can_launch_rms_norm",
    "rms_norm_kernel",
    "rms_norm_triton",
]

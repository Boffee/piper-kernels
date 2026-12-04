"""Pure-Triton Hyper-Connections stream-mix kernel (and RMSNorm kernel re-exports)."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._rms_norm.triton import (
    _collapse_2d_row_stride,
    can_launch_rms_norm,
    rms_norm_kernel,
    rms_norm_triton,
)
from piper_kernels._triton.runtime import device_context

_HC_MIX_SMALL_ROWS_MAX = 16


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

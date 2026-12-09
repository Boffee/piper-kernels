"""Reusable Gluon primitives for fused SwiGLU epilogues and logical-dtype rounding."""

# Gluon JIT helpers use layout/constexpr patterns not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

LOGICAL_DTYPE_KINDS: dict[torch.dtype, str] = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}


@gluon.jit
def round_logical_dtype(val, logical_dtype_kind: gl.constexpr):
    """Round FP32 values through ``logical_dtype`` before FP32 SwiGLU for unfused parity."""
    if logical_dtype_kind == "bf16":
        return val.to(gl.bfloat16).to(gl.float32)
    if logical_dtype_kind == "fp16":
        return val.to(gl.float16).to(gl.float32)
    return val


@gluon.jit
def swiglu(
    up,
    gate,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
):
    """Apply plain or clamped/affine SwiGLU in FP32 matching ``_input_activations.triton``."""
    if is_clamped:
        gate = gl.minimum(gate, gate_bound)
        up = gl.minimum(gl.maximum(up, -up_bound), up_bound)
    if has_affine:
        return (up + up_bias) * (gate / (1.0 + gl.exp(-(gate * gate_alpha))))
    return up * (gate / (1.0 + gl.exp(-gate)))


__all__ = [
    "LOGICAL_DTYPE_KINDS",
    "round_logical_dtype",
    "swiglu",
]

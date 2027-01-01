"""Reusable Gluon primitives for fused SwiGLU and logical-dtype rounding."""

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_FALSE = gl.constexpr(False)


@gluon.jit
def round_logical_dtype(val, logical_dtype_kind: gl.constexpr):
    """Round FP32 values through ``logical_dtype`` before FP32 SwiGLU for unfused parity."""
    if logical_dtype_kind == "bf16":
        return val.to(gl.bfloat16).to(gl.float32)
    if logical_dtype_kind == "fp16":
        return val.to(gl.float16).to(gl.float32)
    return val


@gluon.jit
def gluon_swiglu(
    up,
    gate,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    is_clamped: gl.constexpr = _FALSE,
    has_affine: gl.constexpr = _FALSE,
):
    """Apply plain or clamped/affine SwiGLU in FP32 matching Triton ``swiglu``."""
    if is_clamped:
        gate = gl.minimum(gate, gate_bound)
        up = gl.minimum(gl.maximum(up, -up_bound), up_bound)
    if has_affine:
        return (up + up_bias) * (gate / (1.0 + gl.exp(-(gate * gate_alpha))))
    return up * (gate / (1.0 + gl.exp(-gate)))


__all__ = [
    "gluon_swiglu",
    "round_logical_dtype",
]

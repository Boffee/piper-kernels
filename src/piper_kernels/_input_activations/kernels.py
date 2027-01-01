"""Reusable Triton and Gluon primitives for fused input activations and logical-dtype rounding."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra import libdevice

GELU_TANH_CUBIC_COEFFICIENT = 0.044715
GELU_TANH_SCALE_COEFFICIENT = 0.7978845608028654

_GELU_INV_SQRT2 = tl.constexpr(0.7071067811865476)
_GELU_TANH_CUBIC_COEFFICIENT = tl.constexpr(GELU_TANH_CUBIC_COEFFICIENT)
_GELU_TANH_SCALE_COEFFICIENT = tl.constexpr(GELU_TANH_SCALE_COEFFICIENT)
_FALSE = tl.constexpr(False)


@triton.jit
def _tanh_approx(values):
    return tl.inline_asm_elementwise(
        asm="tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[values],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def apply_input_softcap(
    values,
    input_softcap,
    accelerator_backend: tl.constexpr,
):
    """Apply smooth pre-activation tanh softcapping ``c * tanh(x / c)`` in FP32."""
    scaled = values / input_softcap
    # Use PTX tanh.approx.f32 on CUDA; on HIP, inlined OCML libdevice.tanh avoids
    # FP32 small-argument cancellation (via a polynomial fast path for |u| <= 0.625).
    tanh_val = _tanh_approx(scaled) if accelerator_backend == "cuda" else libdevice.tanh(scaled)
    return input_softcap * tanh_val


@triton.jit
def gelu(
    values,
    accelerator_backend: tl.constexpr,
    input_softcap=1.0,
    has_softcap: tl.constexpr = _FALSE,
):
    """Apply exact (erf-based) GELU with optional pre-activation softcap."""
    if has_softcap:
        values = apply_input_softcap(values, input_softcap, accelerator_backend)
    return 0.5 * values * (1.0 + tl.math.erf(values * _GELU_INV_SQRT2))


@triton.jit
def gelu_tanh(
    values,
    accelerator_backend: tl.constexpr,
    input_softcap=1.0,
    has_softcap: tl.constexpr = _FALSE,
):
    """Apply tanh-approximate GELU with optional pre-activation softcap."""
    if has_softcap:
        values = apply_input_softcap(values, input_softcap, accelerator_backend)
    inner = _GELU_TANH_SCALE_COEFFICIENT * (
        values + _GELU_TANH_CUBIC_COEFFICIENT * values * values * values
    )
    if accelerator_backend == "hip":
        # Identity 0.5 * x * (1 + tanh(u)) == x / (1 + exp(-2u)); avoids slow OCML libdevice.tanh.
        result = values / (1.0 + tl.exp(-2.0 * inner))
    else:
        tanh_inner = _tanh_approx(inner) if accelerator_backend == "cuda" else libdevice.tanh(inner)
        result = 0.5 * values * (1.0 + tanh_inner)  # pyright: ignore[reportOperatorIssue]
    return result


@triton.jit
def relu2(
    values,
    accelerator_backend: tl.constexpr,
    input_softcap=1.0,
    has_softcap: tl.constexpr = _FALSE,
):
    """Apply Squared-ReLU ``relu(x)^2`` with optional pre-activation softcap."""
    if has_softcap:
        values = apply_input_softcap(values, input_softcap, accelerator_backend)
    positive = tl.maximum(values, 0.0)
    return positive * positive


@triton.jit
def apply_unary_activation(
    values,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    input_softcap=1.0,
    has_softcap: tl.constexpr = _FALSE,
):
    """Apply a supported unary input activation (``gelu``, ``gelu_tanh``, or ``relu2``) in FP32."""
    if activation_fn == "gelu":
        return gelu(
            values,
            accelerator_backend,
            input_softcap=input_softcap,
            has_softcap=has_softcap,
        )
    if activation_fn == "gelu_tanh":
        return gelu_tanh(
            values,
            accelerator_backend,
            input_softcap=input_softcap,
            has_softcap=has_softcap,
        )
    if activation_fn == "relu2":
        return relu2(
            values,
            accelerator_backend,
            input_softcap=input_softcap,
            has_softcap=has_softcap,
        )
    return values


@triton.jit
def swiglu(
    up,
    gate,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    is_clamped: tl.constexpr = _FALSE,
    has_affine: tl.constexpr = _FALSE,
):
    """Apply plain or clamped/affine SwiGLU with FP32 intermediates."""
    if is_clamped:
        gate = tl.minimum(gate, gate_bound)
        up = tl.clamp(up, -up_bound, up_bound)
    if has_affine:
        return (up + up_bias) * (gate / (1.0 + tl.exp(-(gate * gate_alpha))))
    return up * (gate / (1.0 + tl.exp(-gate)))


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
    "GELU_TANH_CUBIC_COEFFICIENT",
    "GELU_TANH_SCALE_COEFFICIENT",
    "apply_input_softcap",
    "apply_unary_activation",
    "gelu",
    "gelu_tanh",
    "gluon_swiglu",
    "relu2",
    "round_logical_dtype",
    "swiglu",
]

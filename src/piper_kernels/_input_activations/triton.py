"""Reusable Triton primitives selected by linear backends for fused input activation."""

# Triton JIT values do not have meaningful Python annotations.

import triton
import triton.language as tl
from triton.language.extra import libdevice

GELU_TANH_CUBIC_COEFFICIENT = 0.044715
GELU_TANH_SCALE_COEFFICIENT = 0.7978845608028654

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
def gelu_tanh(
    values,
    accelerator_backend: tl.constexpr,
):
    """Apply tanh-approximate GELU using the selected accelerator implementation."""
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


__all__ = [
    "GELU_TANH_CUBIC_COEFFICIENT",
    "GELU_TANH_SCALE_COEFFICIENT",
    "gelu_tanh",
    "swiglu",
]

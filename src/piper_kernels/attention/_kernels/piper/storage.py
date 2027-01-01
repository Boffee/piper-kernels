"""Shared Triton quantized Q/K/V rotation and residual-center helpers for Unified K64 Piper."""

# Triton JIT device-function parameters and return types are not Python runtime values.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8

from . import SIGNED_HADAMARD_MASK
from .kernels import piper_int8_scale

LOG2_E = tl.constexpr(1.4426950408889634)
P_UINT8_RANGE = tl.constexpr(255.0)
# Keep per-tile mean restoration finite when a constant tile has tiny residual scale.
VALUE_MEAN_SCALE_FLOOR = tl.constexpr(2.0**-80)
_SIGNED_HADAMARD_WORD_0 = tl.constexpr(SIGNED_HADAMARD_MASK[0])
_SIGNED_HADAMARD_WORD_1 = tl.constexpr(SIGNED_HADAMARD_MASK[1])
_SIGNED_HADAMARD_WORD_2 = tl.constexpr(SIGNED_HADAMARD_MASK[2])
_SIGNED_HADAMARD_WORD_3 = tl.constexpr(SIGNED_HADAMARD_MASK[3])
_SIGNED_HADAMARD_WORD_4 = tl.constexpr(SIGNED_HADAMARD_MASK[4])
_SIGNED_HADAMARD_WORD_5 = tl.constexpr(SIGNED_HADAMARD_MASK[5])
_SIGNED_HADAMARD_WORD_6 = tl.constexpr(SIGNED_HADAMARD_MASK[6])
_SIGNED_HADAMARD_WORD_7 = tl.constexpr(SIGNED_HADAMARD_MASK[7])


@triton.jit
def _hadamard_stage(
    values,
    head_dim: tl.constexpr,
    butterfly_distance: tl.constexpr,
):
    rows: tl.constexpr = values.shape[0]
    outer: tl.constexpr = head_dim // (2 * butterfly_distance)
    grouped = tl.reshape(values, (rows, outer, 2, butterfly_distance))
    pairs = tl.permute(grouped, (0, 1, 3, 2))
    low, high = tl.split(pairs)
    transformed = tl.join(low + high, low - high)
    return tl.reshape(tl.permute(transformed, (0, 1, 3, 2)), (rows, head_dim))


@triton.jit
def rotate_signed_hadamard_heads(values, head_dim: tl.constexpr):
    """Apply the fixed signed, normalized Hadamard rotation to D64, D128, or D256 heads."""
    offsets = tl.arange(0, head_dim)
    word_group = offsets // 32
    words = tl.where(
        word_group == 0,
        _SIGNED_HADAMARD_WORD_0,
        tl.where(
            word_group == 1,
            _SIGNED_HADAMARD_WORD_1,
            tl.where(
                word_group == 2,
                _SIGNED_HADAMARD_WORD_2,
                _SIGNED_HADAMARD_WORD_3,
            ),
        ),
    )
    if head_dim == 256:
        words_hi = tl.where(
            word_group == 4,
            _SIGNED_HADAMARD_WORD_4,
            tl.where(
                word_group == 5,
                _SIGNED_HADAMARD_WORD_5,
                tl.where(
                    word_group == 6,
                    _SIGNED_HADAMARD_WORD_6,
                    _SIGNED_HADAMARD_WORD_7,
                ),
            ),
        )
        words = tl.where(word_group < 4, words, words_hi)
    words = words.to(tl.uint32)
    signs = tl.where(((words >> (offsets % 32)) & 1) != 0, 1.0, -1.0)
    values *= signs[None, :]

    values = _hadamard_stage(values, head_dim, tl.constexpr(1))
    values = _hadamard_stage(values, head_dim, tl.constexpr(2))
    values = _hadamard_stage(values, head_dim, tl.constexpr(4))
    values = _hadamard_stage(values, head_dim, tl.constexpr(8))
    values = _hadamard_stage(values, head_dim, tl.constexpr(16))
    values = _hadamard_stage(values, head_dim, tl.constexpr(32))
    if head_dim >= 128:
        values = _hadamard_stage(values, head_dim, tl.constexpr(64))
    if head_dim == 256:
        values = _hadamard_stage(values, head_dim, tl.constexpr(128))
        return values * 0.0625
    if head_dim == 128:
        return values * 0.08838834764831845
    return values * 0.125


@triton.jit
def encode_residual_int8_tile(values):
    """Encode an FP32 ``[heads, tiles, D]`` tile as two residual INT8 terms + scales."""
    max_0 = tl.max(tl.abs(values), axis=2)
    scale_0 = piper_int8_scale(max_0)
    quantized_0 = round_to_int8(values / scale_0[:, :, None], symmetric=tl.constexpr(True))
    residual = values - quantized_0.to(tl.float32) * scale_0[:, :, None]
    max_1 = tl.max(tl.abs(residual), axis=2)
    scale_1 = piper_int8_scale(max_1)
    quantized_1 = round_to_int8(residual / scale_1[:, :, None], symmetric=tl.constexpr(True))
    return quantized_0, quantized_1, scale_0, scale_1


__all__ = [
    "LOG2_E",
    "P_UINT8_RANGE",
    "VALUE_MEAN_SCALE_FLOOR",
    "encode_residual_int8_tile",
    "rotate_signed_hadamard_heads",
]

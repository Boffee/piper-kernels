"""Shared vendor-neutral Triton and Gluon primitives for dense and sparse Piper Attention."""

# Triton and Gluon device parameters and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

import math

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from . import LOG2_255, VALUE_LOG_BOUND_CORRECTION

_GL_LOG2_255 = gl.constexpr(LOG2_255)
_GL_VALUE_LOG_BOUND_CORRECTION = gl.constexpr(VALUE_LOG_BOUND_CORRECTION)
_GL_LN2 = gl.constexpr(math.log(2.0))
_GL_LOG2_E = gl.constexpr(1.4426950408889634)
TILE_COLUMN_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 1], [16, 2], [4, 1], [0, 1]))


@triton.jit
def pack_amd_wmma_token(token):
    """Exchange token bits 3 and 4 within a K64 tile for RDNA4 WMMA reduction order."""
    return (token & ~24) | ((token & 8) << 1) | ((token & 16) >> 1)


@triton.jit
def piper_int8_scale(maximum):
    """Map a group's absolute maximum onto symmetric INT8 with ``1e-7`` epsilon."""
    return maximum / 127.0 + 1e-7


@gluon.jit
def fold_attention_sink_log2(lse_kv_log2, has_kv, sink_ln):
    """Fold natural-log sink logits into base-2 KV LSE in the final FP32 epilogue."""
    kv_nan = (lse_kv_log2 != lse_kv_log2) | (lse_kv_log2 == float("inf"))  # noqa: PLR0124
    sink_nan = (sink_ln != sink_ln) | (sink_ln == float("inf"))  # noqa: PLR0124
    is_nan = kv_nan | sink_nan
    kv_valid = has_kv & (~kv_nan)
    sink_valid = (sink_ln != -float("inf")) & (~sink_nan)
    both_valid = kv_valid & sink_valid

    lse_kv_ln = lse_kv_log2 * _GL_LN2
    safe_kv = gl.where(both_valid, lse_kv_ln, 0.0)
    safe_sink = gl.where(both_valid, sink_ln, 0.0)
    m = gl.maximum(safe_kv, safe_sink)
    w_kv = gl.exp2((safe_kv - m) * _GL_LOG2_E)
    w_sink = gl.exp2((safe_sink - m) * _GL_LOG2_E)
    den = w_kv + w_sink
    both_scale = w_kv / den
    both_lse_ln = m + gl.log2(den) * _GL_LN2

    out_scale = gl.where(
        is_nan,
        float("nan"),
        gl.where(both_valid, both_scale, gl.where(kv_valid, 1.0, 0.0)),
    )
    lse_out_ln = gl.where(
        is_nan,
        float("nan"),
        gl.where(
            both_valid,
            both_lse_ln,
            gl.where(kv_valid, lse_kv_ln, gl.where(sink_valid, sink_ln, -float("inf"))),
        ),
    )
    return out_scale, lse_out_ln


@gluon.jit
def advance_tile_max(running_max, running_bias, block_max, k_bias):
    """Update winner-frame running maximum across chunks without round-tripping."""
    has_block = block_max != -float("inf")
    has_running = running_max != -float("inf")
    raw_delta = (block_max - running_max) + (k_bias - running_bias)
    delta = gl.where(
        has_block,
        gl.where(has_running, raw_delta, float("inf")),
        -float("inf"),
    )
    tile_wins = delta > 0.0
    next_max = gl.where(tile_wins, block_max, running_max)
    next_bias = gl.where(tile_wins, k_bias, running_bias)
    decay = gl.exp2(-gl.abs(delta))
    old_weight = gl.where(tile_wins, decay, 1.0)
    current_weight = gl.where(tile_wins, 1.0, decay)
    return next_max, next_bias, old_weight, current_weight


@gluon.jit
def max_propagate_nan(a, b):
    """Max reducer that propagates NaNs across lanes."""
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def advance_tile_max_safe(running_max, running_bias, block_max, k_bias):
    """Update winner-frame running maximum with NaN, -inf, and same-bias guards."""
    has_nan = (block_max + k_bias) != (block_max + k_bias)
    m_clean = gl.where(has_nan, float("nan"), block_max)
    has_block = ((m_clean != -float("inf")) & (k_bias != -float("inf"))) | has_nan
    has_running = running_max != -float("inf")
    bias_diff = gl.where(k_bias == running_bias, 0.0, k_bias - running_bias)
    raw_delta = (m_clean - running_max) + bias_diff
    delta = gl.where(
        has_block,
        gl.where(has_running, raw_delta, float("inf")),
        -float("inf"),
    )
    tile_wins = (delta > 0.0) | has_nan
    next_max = gl.where(tile_wins, m_clean, running_max)
    next_bias = gl.where(tile_wins, k_bias, running_bias)
    decay = gl.exp2(-gl.abs(delta))
    old_weight = gl.where(has_running, gl.where(tile_wins, decay, 1.0), 0.0)
    current_weight = gl.where(has_block, gl.where(tile_wins, 1.0, decay), 0.0)
    safe_block_max = gl.where(has_block, m_clean, 0.0)
    return next_max, next_bias, old_weight, current_weight, has_block, safe_block_max


@gluon.jit
def conservative_value_log_scale_bound(value_scale_multiplier):
    """Bound log2(scale) from the positive FP32 multiplier's IEEE-754 bits."""
    return value_scale_multiplier.to(gl.int32, bitcast=True).to(gl.float32) * (1.0 / 8388608.0) - (
        127.0 + _GL_LOG2_255 - _GL_VALUE_LOG_BOUND_CORRECTION
    )


@gluon.jit
def split_bf16_pair(value):
    """Split finite non-negative FP32 values into two BF16 terms (high + low)."""
    # Bitwise shifts avoid tt.fp_to_fp and extra arith.truncf ops in TTGIR.
    bits = value.to(gl.uint32, bitcast=True)
    high = (bits >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    high_fp32 = (bits & 0xFFFF0000).to(gl.float32, bitcast=True)
    residual_bits = (value - high_fp32).to(gl.uint32, bitcast=True)
    low = ((residual_bits + 0x8000) >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    return high, low


@gluon.jit
def load_tile_column(shared, column_index, row_layout: gl.constexpr):
    """Gather one 64-row FP32 column from scratch SMEM/LDS into ``row_layout``."""
    columns = gl.full([64, 1], column_index, gl.int32, TILE_COLUMN_LAYOUT)
    values = gl.reshape(shared.gather(columns, 1), [64])
    return gl.convert_layout(values, row_layout)


@gluon.jit
def store_tile_column(shared, values, column_index):
    """Scatter one 64-row FP32 vector into column ``column_index`` of scratch SMEM/LDS."""
    row_1d_layout: gl.constexpr = gl.SliceLayout(1, TILE_COLUMN_LAYOUT)
    shared.scatter(
        gl.convert_layout(gl.reshape(values, [64]), row_1d_layout)[:, None],
        gl.full([64, 1], column_index, gl.int32, TILE_COLUMN_LAYOUT),
        1,
    )


__all__ = [
    "TILE_COLUMN_LAYOUT",
    "advance_tile_max",
    "advance_tile_max_safe",
    "conservative_value_log_scale_bound",
    "fold_attention_sink_log2",
    "load_tile_column",
    "max_propagate_nan",
    "pack_amd_wmma_token",
    "piper_int8_scale",
    "split_bf16_pair",
    "store_tile_column",
]

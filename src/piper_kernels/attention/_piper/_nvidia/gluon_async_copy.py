"""Gluon kernel and NVIDIA host driver for dense Piper Attention.

Q, K, and V tiles reach shared memory through Ampere-style ``cp.async`` copies
tracked by commit groups across all supported NVIDIA targets (SM8x and SM12x).
Each CTA owns 64 or 128 query rows on four MMA warps and advances dense Piper's
K64 recurrence: per-row Q scales, per-key K scales and V multipliers, UINT8
probability codes, and an FP32 numerator rescaled once per tile.

Only the final K64 tile of a row block carries masks, so ragged lengths reuse
one compiled kernel; padded query rows are computed from zero Q and discarded at
the store. A launch may cover a tile-aligned window of prepared Q, with causal
masking in global row coordinates, and store into strided output. Per-thread Q/K
quantization gives each MMA thread exactly one K scale per tile, and each tile's
V multipliers travel with its K copy. The kernel can also quantize its query tile
in the prologue, bit for bit as the Sage per-thread Q kernel does.
"""

# Gluon exposes low-level signatures that are not fully modeled by type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false
# Masks exist only in the masked constexpr branch that also reads them.
# pyright: reportPossiblyUnboundVariable=false

from __future__ import annotations

import math

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from piper_kernels._triton.mixed_int8 import install_uint8_int8_dot_hook
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.piper._nvidia.fragments import (
    packed_float32_to_uint8,
    rescale_packed,
    uint8_int8_mma,
)
from piper_kernels.attention._kernels.piper.gluon import (
    advance_tile_max,
    advance_tile_max_safe,
    conservative_value_log_scale_bound,
    fold_attention_sink_log2,
    max_propagate_nan,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage import triton as qk_quantization
from piper_kernels.attention._kernels.qk_quantization.int8.sage._rotation import (
    SIGNED_HADAMARD_MASK,
)

from .. import _quantization
from .._quantization import _TILES_PER_CHUNK
from .._validation import (
    PreparedAttention,
    PreparedContext,
    PreparedQuery,
    WindowMode,
    normalize_window_bounds,
    resolve_attention_outputs,
    validate_attention_launch,
    validate_query_offset,
)
from . import policy as _policy
from .policy import PiperAttentionExecutionPlan

_BLOCK_N = 64
_NUM_WARPS = 4
# ``cp.async`` moves at most 16 bytes per thread and instruction.
_COPY_BYTES = 16

_GL_BLOCK = gl.constexpr(_BLOCK_N)
_GL_TILES_PER_CHUNK = gl.constexpr(_TILES_PER_CHUNK)
_GL_NUM_WARPS = gl.constexpr(_NUM_WARPS)
_GL_COPY_BYTES = gl.constexpr(_COPY_BYTES)
_GL_LN2 = gl.constexpr(math.log(2.0))
# Sage Q quantization constants, matching the per-thread Triton Q kernel.
_GL_LOG2_E = gl.constexpr(1.4426950408889634)
_GL_SCALE_EPSILON = gl.constexpr(1e-7)
_GL_HADAMARD_WORD_0 = gl.constexpr(SIGNED_HADAMARD_MASK[0])
_GL_HADAMARD_WORD_1 = gl.constexpr(SIGNED_HADAMARD_MASK[1])
_GL_HADAMARD_WORD_2 = gl.constexpr(SIGNED_HADAMARD_MASK[2])
_GL_HADAMARD_WORD_3 = gl.constexpr(SIGNED_HADAMARD_MASK[3])


@gluon.jit
def _hadamard_stage(values, head_dim: gl.constexpr, distance: gl.constexpr):
    """Apply one butterfly stage to columns held in one thread's registers."""
    rows: gl.constexpr = values.shape[0]
    outer: gl.constexpr = head_dim // (2 * distance)
    layout: gl.constexpr = values.type.layout
    grouped = gl.reshape(values, [rows, outer, 2, distance])
    low, high = gl.split(gl.permute(grouped, [0, 1, 3, 2]))
    transformed = gl.join(low + high, low - high)
    result = gl.reshape(gl.permute(transformed, [0, 1, 3, 2]), [rows, head_dim])
    return gl.convert_layout(result, layout)


@gluon.jit
def _rotate_signed_hadamard(values, head_dim: gl.constexpr, final_layout: gl.constexpr):
    """Apply the Sage Q/K signed, normalized Hadamard in the Triton kernel's stage order.

    Every stage but the last pairs columns inside one thread's contiguous run.
    The last pairs columns c and c + head_dim / 2, which ``final_layout`` places
    in one thread; the result is returned in that layout.
    """
    offsets = gl.arange(0, head_dim, gl.SliceLayout(0, values.type.layout))
    group = offsets // 32
    words = gl.where(
        group == 0,
        _GL_HADAMARD_WORD_0,
        gl.where(
            group == 1,
            _GL_HADAMARD_WORD_1,
            gl.where(group == 2, _GL_HADAMARD_WORD_2, _GL_HADAMARD_WORD_3),
        ),
    ).to(gl.uint32)
    signs = gl.where(((words >> (offsets % 32).to(gl.uint32)) & 1) != 0, 1.0, -1.0)
    values = values * signs[None, :]
    values = _hadamard_stage(values, head_dim, 1)
    values = _hadamard_stage(values, head_dim, 2)
    values = _hadamard_stage(values, head_dim, 4)
    values = _hadamard_stage(values, head_dim, 8)
    values = _hadamard_stage(values, head_dim, 16)
    if head_dim == 128:
        values = _hadamard_stage(values, head_dim, 32)
    values = _hadamard_stage(gl.convert_layout(values, final_layout), head_dim, head_dim // 2)
    return values * (head_dim**-0.5)


@gluon.jit
def _round_to_int8(values):
    rounded = values + 0.5 * gl.where(values >= 0, 1.0, -1.0)
    return gl.maximum(-127.0, gl.minimum(127.0, rounded)).to(gl.int8)


@gluon.jit
def _quantize_query_rows(values, softmax_scale, head_dim: gl.constexpr, final_layout: gl.constexpr):
    """Quantize Q rows as the per-thread Sage Q kernel does.

    Rows 32b + 8i + t (i = 0..3) share one scale. The returned row scales
    include the softmax scale and the base-2 conversion.
    """
    rows: gl.constexpr = values.shape[0]
    values = _rotate_signed_hadamard(values, head_dim, final_layout)
    row_max = gl.max(gl.abs(values), axis=1)
    grouped_max = gl.reshape(row_max, [rows // 32, 4, 8])
    scale = gl.max(grouped_max, axis=1) / 127.0 + _GL_SCALE_EPSILON  # pyright: ignore[reportOperatorIssue]
    row_scale, _ = gl.broadcast(gl.expand_dims(scale, 1), grouped_max)
    row_scale = gl.convert_layout(gl.reshape(row_scale, [rows]), row_max.type.layout)
    quantized = _round_to_int8(values / row_scale[:, None])
    return quantized, row_scale * (softmax_scale * _GL_LOG2_E)


@gluon.jit
def _copy_rows(base_ptr, first_row, shared, copy_layout: gl.constexpr, row_limit=None):
    """Copy consecutive INT8 rows of one contiguous feature width into shared memory.

    Rows at or past ``row_limit``, when given, are zero-filled instead of read.
    """
    rows: gl.constexpr = shared.shape[0]
    width: gl.constexpr = shared.shape[1]
    offsets_r = first_row + gl.arange(0, rows, gl.SliceLayout(1, copy_layout))
    offsets_c = gl.arange(0, width, gl.SliceLayout(0, copy_layout))
    pointers = base_ptr + offsets_r[:, None] * width + offsets_c[None, :]
    if row_limit is None:
        async_copy.async_load(shared, pointers)
    else:
        async_copy.async_load(shared, pointers, mask=(offsets_r < row_limit)[:, None])


@gluon.jit
def _copy_value_tile(value_base, key_storage, start_n, value_shared, copy_layout: gl.constexpr):
    """Copy one transposed [D, K64] V tile."""
    head_dim: gl.constexpr = value_shared.shape[0]
    features = gl.arange(0, head_dim, gl.SliceLayout(1, copy_layout))
    keys = gl.arange(0, _GL_BLOCK, gl.SliceLayout(0, copy_layout))
    async_copy.async_load(
        value_shared,
        value_base + features[:, None] * key_storage + start_n + keys[None, :],
    )


@gluon.jit
def _copy_key_metadata(base, start_n, key_length, shared, copy_layout: gl.constexpr):
    """Copy one K64 tile of per-key FP32 metadata, zero-filling keys past the length."""
    keys = start_n + gl.arange(0, _GL_BLOCK, copy_layout)
    async_copy.async_load(shared, base + keys, mask=keys < key_length)


@gluon.jit
def _probability_tile(
    query,
    key_shared,
    query_scale,
    key_scale_base,
    multiplier_shared,
    denominator,
    chunk_denom,
    running_max,
    running_bias,
    k_bias,
    start_n,
    global_rows,
    key_length,
    win_lo_rows,
    win_hi_rows,
    mma_layout: gl.constexpr,
    key_layout: gl.constexpr,
    probability_layout: gl.constexpr,
    masked: gl.constexpr,
    window_mode: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Advance the running maximum, total denominator, and chunk denominator over one K64 tile."""
    block_m: gl.constexpr = query.shape[0]
    key = key_shared.permute([1, 0]).load(key_layout)
    integer_scores = mma_v2(query, key, gl.zeros([block_m, _GL_BLOCK], gl.int32, mma_layout))
    columns = gl.arange(0, _GL_BLOCK, gl.SliceLayout(0, mma_layout))
    keys = start_n + columns
    # Per-thread K quantization gives keys 8j + 2t and 8j + 2t + 1 of a tile one
    # scale: exactly the columns that MMA thread t holds. Reading every column's
    # scale at its group's first key lets the compiler keep one load per thread.
    # A group's first key is valid whenever any of its keys is.
    scale_keys = start_n + (columns % 8) // 2 * 2
    # Keys past the length were zero-filled by their multiplier copy.
    multiplier = multiplier_shared.load(gl.SliceLayout(0, mma_layout))
    if masked:
        valid_keys = keys < key_length
        if block_m > _GL_BLOCK:
            # A masked load per column spills 128-row tiles. Clamping instead keeps
            # one in-bounds read per thread; groups past the length are masked
            # below, so their scale is unused.
            key_scale = gl.load(key_scale_base + gl.minimum(scale_keys, key_length - 1))
        else:
            key_scale = gl.load(
                key_scale_base + scale_keys, mask=scale_keys < key_length, other=0.0
            )
    else:
        key_scale = gl.load(key_scale_base + scale_keys)
    # Both scales are uniform per thread, so their product is formed once per row.
    scores = integer_scores.to(gl.float32) * (query_scale[:, None] * key_scale[None, :])
    # A conservative log2 bound of each V scale, read from its multiplier's bits.
    log_scale = conservative_value_log_scale_bound(multiplier)
    shifted = scores + log_scale[None, :]
    if masked:
        valid = valid_keys[None, :] & (global_rows[:, None] == global_rows[:, None])
        if window_mode == "causal":
            valid = valid & (keys[None, :] <= global_rows[:, None])
        elif window_mode == "windowed":
            valid = (
                valid
                & (keys[None, :] >= win_lo_rows[:, None])
                & (keys[None, :] <= win_hi_rows[:, None])
            )
        shifted = gl.where(valid, shifted, -float("inf"))
    # Each K64 tile normalizes in its chunk's unbiased frame; only the winning
    # running maximum and its chunk bias are retained across chunk boundaries.
    if safe_softmax:
        block_max = gl.reduce(shifted, 1, max_propagate_nan)
        tile_k_bias = gl.where(block_max != -float("inf"), k_bias, 0.0)
        next_max, next_bias, old_weight, current_weight, has_block, safe_block_max = (
            advance_tile_max_safe(
                running_max,
                running_bias,
                block_max,
                tile_k_bias,
            )
        )
        # Clamp score deltas against tiny V scales so exp2 cannot overflow FP32
        # while preserving NaN propagation through the False branch of gl.where.
        exponent = scores - safe_block_max[:, None]
        max_delta = gl.minimum(-log_scale[None, :], 100.0)
        exponent = gl.where(exponent > max_delta, max_delta, exponent)
        exponent = (
            gl.where(valid & has_block[:, None], exponent, -float("inf"))
            if masked
            else gl.where(has_block[:, None], exponent, -float("inf"))
        )
        probabilities = gl.exp2(exponent)
        row_sum = gl.where(has_block, gl.sum(probabilities, axis=1) * current_weight, 0.0)
    else:
        block_max = gl.max(shifted, axis=1)
        next_max, next_bias, old_weight, current_weight = advance_tile_max(
            running_max,
            running_bias,
            block_max,
            k_bias,
        )
        exponent = scores - block_max[:, None]
        if masked:
            exponent = gl.where(valid, exponent, -float("inf"))
        probabilities = gl.exp2(exponent)
        row_sum = gl.sum(probabilities, axis=1) * current_weight
    denominator = denominator * old_weight + row_sum
    chunk_denom = chunk_denom * old_weight + row_sum
    codes = packed_float32_to_uint8(probabilities * multiplier[None, :] + 0.5)
    codes = gl.convert_layout(codes, probability_layout)
    return codes, denominator, chunk_denom, next_max, next_bias, old_weight, current_weight


@gluon.jit
def _pv_tile(
    codes,
    value_shared,
    accumulator,
    old_weight,
    current_weight,
    mma_layout: gl.constexpr,
    value_layout: gl.constexpr,
):
    """Accumulate one K64 PV product in INT32 and update the FP32 numerator."""
    value = value_shared.permute([1, 0]).load(value_layout)
    partial = uint8_int8_mma(codes, value, gl.zeros(accumulator.shape, gl.int32, mma_layout))
    return rescale_packed(partial, accumulator, old_weight, current_weight)


@gluon.jit
def _compute_chunk_k_bias(
    query_shared,
    query_scale,
    key_center_base,
    chunk,
    center_layout: gl.constexpr,
    row_layout: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Compute one K1024 chunk's Q @ H(K_mean) bias in FP32 from SMEM Q."""
    query_center = query_shared.load(center_layout)
    key_center = gl.load(
        key_center_base
        + chunk.to(gl.int64) * head_dim
        + gl.arange(0, head_dim, gl.SliceLayout(0, center_layout))
    )
    dot = gl.sum(query_center.to(gl.float32) * key_center[None, :], axis=1)
    return gl.convert_layout(dot, row_layout) * query_scale


# Storage lengths are whole K64/Q64 blocks, so their specialization never varies
# and proves the 16-byte alignment every ``cp.async`` copy needs. Window
# coordinates and output strides stay runtime values.
@gluon.jit(
    do_not_specialize=[
        "query_rows",
        "query_length",
        "key_length",
        "heads",
        "key_chunks",
        "query_start",
        "global_query_start",
        "stride_ob",
        "stride_oh",
        "stride_om",
        "stride_lb",
        "stride_lh",
        "stride_lm",
        "stride_s",
        "window_left",
        "window_right",
    ]
)
def _dense_piper_attention_kernel(  # noqa: C901, PLR0912 - constexpr launch variants
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    multiplier_ptr,
    value_mean_ptr,
    output_ptr,
    softmax_scale,
    query_rows,
    query_length,
    key_length,
    query_storage,
    key_storage,
    heads,
    key_chunks,
    query_start,
    global_query_start,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_ob,
    stride_oh,
    stride_om,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    block_q: gl.constexpr,
    quantize_query: gl.constexpr,
    full_query: gl.constexpr,
    aligned_output: gl.constexpr,
    lse_ptr=None,
    stride_lb=0,
    stride_lh=0,
    stride_lm=1,
    window_left=-1,
    window_right=-1,
    store_lse: gl.constexpr = False,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
):
    """Fused UINT8-P/INT8-V online attention with K1024+V1024 centering for one query tile."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode

    # Full launches fold window coordinates away, so row indices derive from
    # tile-aligned origins alone.
    if full_query:
        query_start = 0
        global_query_start = 0
        query_rows = query_length
    query_block = gl.program_id(0)
    if is_causal_mode:
        # Launch the longest causal rows first.
        query_block = gl.num_programs(0) - 1 - query_block
    head = gl.program_id(1)
    batch = gl.program_id(2)
    batch_head = (batch * heads + head).to(gl.int64)
    kv_batch_head = (
        batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    ).to(gl.int64)
    # Tile origin in output rows, prepared-Q rows, and global (causal) rows.
    start_m = query_block * block_q
    query_row = query_start + start_m
    global_row = global_query_start + start_m
    query_base = query_ptr + batch.to(gl.int64) * stride_qb + head.to(gl.int64) * stride_qh
    key_base = key_ptr + kv_batch_head * key_storage * head_dim
    value_base = value_ptr + kv_batch_head * head_dim * key_storage
    # Deriving the K64-padded metadata stride from key_length rather than reusing
    # key_storage keeps the unpadded D128 schedule; the latter costs ~2%.
    metadata_base = kv_batch_head * (gl.cdiv(key_length, _GL_BLOCK) * _GL_BLOCK)
    key_scale_base = key_scale_ptr + metadata_base
    multiplier_base = multiplier_ptr + metadata_base
    key_center_base = key_center_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
    value_mean_base = value_mean_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
    # Prepared Q is padded to whole Q64 tiles, so a Q128 tile may extend 64 rows
    # past its storage; those rows read as zero codes and scales.
    mask_query_storage: gl.constexpr = not quantize_query and block_q > _GL_BLOCK

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[_GL_NUM_WARPS, 1],
        instr_shape=[16, 8],
    )
    query_layout: gl.constexpr = gl.DotOperandLayout(0, mma_layout, k_width=4)
    key_layout: gl.constexpr = gl.DotOperandLayout(1, mma_layout, k_width=4)
    probability_layout: gl.constexpr = gl.DotOperandLayout(0, mma_layout, k_width=4)
    value_layout: gl.constexpr = gl.DotOperandLayout(1, mma_layout, k_width=4)
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    column_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    # One 16-byte copy per thread and row segment, with rows spread over warps.
    row_copy_layout: gl.constexpr = gl.BlockedLayout(
        [1, _GL_COPY_BYTES],
        [32 // (head_dim // _GL_COPY_BYTES), head_dim // _GL_COPY_BYTES],
        [_GL_NUM_WARPS, 1],
        [1, 0],
    )
    value_copy_layout: gl.constexpr = gl.BlockedLayout(
        [1, _GL_COPY_BYTES],
        [32 // (_GL_BLOCK // _GL_COPY_BYTES), _GL_BLOCK // _GL_COPY_BYTES],
        [_GL_NUM_WARPS, 1],
        [1, 0],
    )
    metadata_copy_layout: gl.constexpr = gl.BlockedLayout([1], [32], [_GL_NUM_WARPS], [0])
    row_shared_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [_GL_BLOCK, head_dim], gl.int8
    )
    value_shared_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [head_dim, _GL_BLOCK], gl.int8
    )
    query_shared = gl.allocate_shared_memory(
        gl.int8,
        [block_q, head_dim],
        gl.NVMMASharedLayout.get_default_for([block_q, head_dim], gl.int8),
    )
    key_shared = gl.allocate_shared_memory(gl.int8, [_GL_BLOCK, head_dim], row_shared_layout)
    value_shared = gl.allocate_shared_memory(gl.int8, [head_dim, _GL_BLOCK], value_shared_layout)
    multiplier_shared = gl.allocate_shared_memory(
        gl.float32, [_GL_BLOCK], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )

    first_tile = 0
    tile_count = gl.cdiv(key_length, _GL_BLOCK)
    mask_from = tile_count - 1
    q_tile_max = gl.minimum(global_row + block_q, global_query_start + query_rows) - 1
    eff_wl = gl.zeros((), dtype=gl.int64)
    eff_wr = gl.zeros((), dtype=gl.int64)
    if is_causal_mode:
        tile_count = gl.minimum(tile_count, (global_row + block_q) // _GL_BLOCK)
        # Every K64 tile that meets this block's rows on the diagonal is masked.
        mask_from = gl.minimum(tile_count - 1, global_row // _GL_BLOCK)
    elif is_windowed_mode:
        eff_wl = gl.minimum(
            window_left.to(gl.int64), (global_query_start + query_rows).to(gl.int64)
        )
        eff_wr = gl.minimum(window_right.to(gl.int64), key_length.to(gl.int64))
        vis_k_start = gl.zeros((), dtype=gl.int64)
        if window_left >= 0:
            vis_k_start = gl.maximum(0, global_row.to(gl.int64) - eff_wl)
        vis_k_end = key_length.to(gl.int64)
        if window_right >= 0:
            vis_k_end = gl.minimum(vis_k_end, q_tile_max.to(gl.int64) + eff_wr + 1)
        if vis_k_start >= vis_k_end:
            first_tile = 0
            tile_count = 0
        else:
            first_tile = (vis_k_start // _GL_BLOCK).to(gl.int32)
            tile_count = gl.minimum(tile_count, gl.cdiv(vis_k_end, _GL_BLOCK).to(gl.int32))

    # Match the D64 quantized-Q final reduction layout so block_q=64 and block_q=128
    # sum head columns in identical order and agree bit for bit across SM89 plans.
    center_layout: gl.constexpr = gl.BlockedLayout(
        [1, 32],
        [32, 1],
        [_GL_NUM_WARPS, 1],
        [1, 0],
    )
    output_rows = start_m + gl.arange(0, block_q, row_layout)
    global_rows = global_query_start + output_rows
    if is_windowed_mode:
        boundary_tile_lo = (
            gl.cdiv(gl.maximum(0, q_tile_max.to(gl.int64) - eff_wl), _GL_BLOCK).to(gl.int32)
            if window_left >= 0
            else 0
        )
        boundary_tile_hi = (
            gl.minimum(tile_count, ((global_row.to(gl.int64) + eff_wr) // _GL_BLOCK).to(gl.int32))
            if window_right >= 0
            else tile_count
        )
        win_lo_rows = (
            gl.minimum(
                key_length.to(gl.int64),
                gl.maximum(0, global_rows.to(gl.int64) - eff_wl),
            ).to(gl.int32)
            if window_left >= 0
            else gl.zeros([block_q], gl.int32, row_layout)
        )
        win_hi_rows = (
            gl.minimum(
                key_length.to(gl.int64),
                gl.maximum(-1, global_rows.to(gl.int64) + eff_wr),
            ).to(gl.int32)
            if window_right >= 0
            else gl.full([block_q], key_length, gl.int32, row_layout)
        )
    else:
        boundary_tile_lo = 0
        boundary_tile_hi = tile_count
        win_lo_rows = gl.zeros([block_q], gl.int32, row_layout)
        win_hi_rows = gl.zeros([block_q], gl.int32, row_layout)
    accumulator = gl.zeros([block_q, head_dim], gl.float32, mma_layout)
    denominator = gl.zeros([block_q], gl.float32, row_layout)
    running_max = gl.full([block_q], -float("inf"), gl.float32, row_layout)
    running_bias = gl.zeros([block_q], gl.float32, row_layout)
    features = gl.arange(0, head_dim, column_layout)

    has_tiles = first_tile < tile_count
    if has_tiles:
        if quantize_query:
            # Each Q row spans 128 // block_q threads. Loading Q before the first K
            # and V copies keeps its latency ahead of theirs.
            row_threads: gl.constexpr = 32 * _GL_NUM_WARPS // block_q
            quantize_layout: gl.constexpr = gl.BlockedLayout(
                [1, head_dim // row_threads],
                [32 // row_threads, row_threads],
                [_GL_NUM_WARPS, 1],
                [1, 0],
            )
            # The last Hadamard stage pairs columns c and c + head_dim / 2 in one thread.
            final_layout: gl.constexpr = gl.BlockedLayout(
                [1, head_dim // (2 * row_threads)],
                [32 // row_threads, row_threads],
                [_GL_NUM_WARPS, 1],
                [1, 0],
            )
            load_rows = query_row + gl.arange(0, block_q, gl.SliceLayout(1, quantize_layout))
            load_features = gl.arange(0, head_dim, gl.SliceLayout(0, quantize_layout))
            # Rows past Q read zero, which keeps their recurrence finite. Rows past a
            # window still read Q, so each row's scale group matches full Q.
            raw_query = gl.load(
                query_base + load_rows[:, None].to(gl.int64) * stride_qn + load_features[None, :],
                mask=(load_rows < query_length)[:, None],
                other=0.0,
            ).to(gl.float32)
        elif mask_query_storage:
            _copy_rows(query_base, query_row, query_shared, row_copy_layout, query_storage)
        else:
            _copy_rows(query_base, query_row, query_shared, row_copy_layout)
        first_start_n = first_tile * _GL_BLOCK
        _copy_rows(key_base, first_start_n, key_shared, row_copy_layout)
        _copy_key_metadata(
            multiplier_base, first_start_n, key_length, multiplier_shared, metadata_copy_layout
        )
        async_copy.commit_group()
        _copy_value_tile(value_base, key_storage, first_start_n, value_shared, value_copy_layout)
        async_copy.commit_group()

        if quantize_query:
            # Quantize while the first K and V tiles are in flight.
            quantized_query, quantized_scale = _quantize_query_rows(
                raw_query, softmax_scale, head_dim, final_layout
            )
            query_shared.store(quantized_query)
        else:
            # Q shares the first K group; only the first V group may remain in flight.
            async_copy.wait_group(1)
        gl.barrier()
        query = query_shared.load(query_layout)
        if quantize_query:
            query_scale = gl.convert_layout(quantized_scale, row_layout)
        elif mask_query_storage:
            scale_rows = query_start + output_rows
            query_scale = gl.load(
                query_scale_ptr + batch_head * query_storage + scale_rows,
                mask=scale_rows < query_storage,
                other=0.0,
            )
        else:
            # Padded query rows have zero scales and zero codes, so they stay finite.
            query_scale = gl.load(
                query_scale_ptr + batch_head * query_storage + (query_start + output_rows)
            )
        chunk_denom = gl.zeros([block_q], gl.float32, row_layout)
        first_chunk = first_tile // _GL_TILES_PER_CHUNK
        chunk_count = gl.cdiv(tile_count, _GL_TILES_PER_CHUNK)

        for chunk in range(first_chunk, chunk_count):
            k_bias = _compute_chunk_k_bias(
                query_shared,
                query_scale,
                key_center_base,
                chunk,
                center_layout,
                row_layout,
                head_dim,
            )
            chunk_start = gl.maximum(chunk * _GL_TILES_PER_CHUNK, first_tile)
            chunk_end = gl.minimum((chunk + 1) * _GL_TILES_PER_CHUNK, tile_count)
            for tile in range(chunk_start, chunk_end):
                start_n = tile * _GL_BLOCK
                # The consumed K group is followed only by its V group.
                async_copy.wait_group(1)
                gl.barrier()
                if is_windowed_mode:
                    needs_mask = (
                        (tile == tile_count - 1)
                        | (tile < boundary_tile_lo)
                        | (tile >= boundary_tile_hi)
                    )
                else:
                    needs_mask = tile == tile_count - 1 or (is_causal_mode and tile >= mask_from)
                if needs_mask:
                    (
                        codes,
                        denominator,
                        chunk_denom,
                        running_max,
                        running_bias,
                        old_weight,
                        current_weight,
                    ) = _probability_tile(
                        query,
                        key_shared,
                        query_scale,
                        key_scale_base,
                        multiplier_shared,
                        denominator,
                        chunk_denom,
                        running_max,
                        running_bias,
                        k_bias,
                        start_n,
                        global_rows,
                        key_length,
                        win_lo_rows,
                        win_hi_rows,
                        mma_layout,
                        key_layout,
                        probability_layout,
                        True,
                        window_mode,
                        safe_softmax,
                    )
                else:
                    (
                        codes,
                        denominator,
                        chunk_denom,
                        running_max,
                        running_bias,
                        old_weight,
                        current_weight,
                    ) = _probability_tile(
                        query,
                        key_shared,
                        query_scale,
                        key_scale_base,
                        multiplier_shared,
                        denominator,
                        chunk_denom,
                        running_max,
                        running_bias,
                        k_bias,
                        start_n,
                        global_rows,
                        key_length,
                        win_lo_rows,
                        win_hi_rows,
                        mma_layout,
                        key_layout,
                        probability_layout,
                        False,
                        window_mode,
                        safe_softmax,
                    )
                if tile + 1 < tile_count:
                    gl.barrier()
                    _copy_rows(key_base, start_n + _GL_BLOCK, key_shared, row_copy_layout)
                    _copy_key_metadata(
                        multiplier_base,
                        start_n + _GL_BLOCK,
                        key_length,
                        multiplier_shared,
                        metadata_copy_layout,
                    )
                    async_copy.commit_group()
                    # The consumed V group is followed only by the next K group.
                    async_copy.wait_group(1)
                else:
                    async_copy.wait_group(0)
                gl.barrier()
                accumulator = _pv_tile(
                    codes,
                    value_shared,
                    accumulator,
                    old_weight,
                    current_weight,
                    mma_layout,
                    value_layout,
                )
                if tile + 1 < tile_count:
                    gl.barrier()
                    _copy_value_tile(
                        value_base,
                        key_storage,
                        start_n + _GL_BLOCK,
                        value_shared,
                        value_copy_layout,
                    )
                    async_copy.commit_group()
            value_mean = gl.load(value_mean_base + chunk.to(gl.int64) * head_dim + features)
            if safe_softmax:
                accumulator += gl.where(
                    (chunk_denom > 0.0)[:, None],
                    (chunk_denom * 255.0)[:, None] * value_mean[None, :],
                    0.0,
                )
            else:
                accumulator += (chunk_denom * 255.0)[:, None] * value_mean[None, :]
            if chunk + 1 < chunk_count:
                chunk_denom = gl.zeros([block_q], gl.float32, row_layout)

    if safe_softmax or has_sink:
        has_any = running_max != -float("inf")
        safe_denom = gl.where(has_any & (denominator != 0.0), denominator, 1.0)
        if has_sink:
            lse_kv_log2 = (running_max + running_bias) + gl.log2(safe_denom)
            sink_ln = gl.load(sinks_ptr + head.to(gl.int64) * stride_s).to(gl.float32)
            out_scale, lse = fold_attention_sink_log2(lse_kv_log2, has_any, sink_ln)
            row_scale = out_scale / (safe_denom * 255.0)
            output = accumulator * row_scale[:, None]
        else:
            output = gl.where(has_any[:, None], accumulator / (safe_denom * 255.0)[:, None], 0.0)
            lse = gl.where(
                has_any,
                ((running_max + running_bias) + gl.log2(safe_denom)) * _GL_LN2,
                -float("inf"),
            )
        if store_lse:
            gl.store(
                lse_ptr
                + batch.to(gl.int64) * stride_lb
                + head.to(gl.int64) * stride_lh
                + output_rows.to(gl.int64) * stride_lm,
                lse,
                mask=output_rows < query_rows,
            )
    else:
        output = accumulator / (gl.maximum(denominator, 1e-30) * 255.0)[:, None]
    if aligned_output:
        # Shifting verified multiples of 8 preserves paired feature-store
        # alignment for strided (e.g. token-major BSHD) outputs without
        # specializing runtime strides.
        output_base = (
            output_ptr
            + (
                batch.to(gl.int64) * (stride_ob >> 3)
                + head.to(gl.int64) * (stride_oh >> 3)
                + output_rows[:, None].to(gl.int64) * (stride_om >> 3)
            )
            * 8
        )
    else:
        output_base = (
            output_ptr
            + batch.to(gl.int64) * stride_ob
            + head.to(gl.int64) * stride_oh
            + output_rows[:, None].to(gl.int64) * stride_om
        )
    gl.store(
        output_base + features[None, :],
        output.to(output_ptr.dtype.element_ty),
        mask=(output_rows < query_rows)[:, None],
    )


def default_execution_plan(
    query: torch.Tensor,
    is_causal: bool,
    *,
    window_mode: WindowMode | None = None,
    target: AcceleratorTarget | None = None,
) -> PiperAttentionExecutionPlan:
    """Resolve production policy for preparation, benchmarks, and tuning."""
    head_dim = query.shape[3]
    resolved_target = AcceleratorTarget.from_device(query.device) if target is None else target
    return _policy.select_execution_plan(
        resolved_target,
        head_dim=head_dim,
        is_causal=is_causal,
        window_mode=window_mode,
    )


def prepare_context(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    execution_plan: PiperAttentionExecutionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
) -> PreparedContext:
    """Prepare validated K/V once into K64-padded per-thread storage."""
    key_length = key.shape[2]
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, window_left, window_right)
    with device_context(key.device):
        install_uint8_int8_dot_hook()
        padded_key_length = int(triton.cdiv(key_length, _BLOCK_N)) * _BLOCK_N
        key_int8, key_scale, key_center = _quantization.prepare_chunk_centered_key(
            key,
            grouped=False,
            storage_key_length=padded_key_length,
            scale_storage_length=padded_key_length,
        )
        value_int8, value_scale_multiplier, value_mean = _quantization.prepare_chunk_centered_value(
            value,
            storage_key_length=padded_key_length,
            scale_storage_length=padded_key_length,
        )
    return PreparedContext(
        key=key_int8,
        value=value_int8,
        key_scale=key_scale,
        key_center=key_center,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        key_length=key_length,
        is_causal=is_causal,
        execution_plan=execution_plan,
        window_left=eff_left,
        window_right=eff_right,
    )


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    execution_plan: PiperAttentionExecutionPlan,
    global_row_offset: int = 0,
) -> PreparedQuery:
    """Prepare Q using its K/V plan and a tile-aligned global origin."""
    batch, heads, query_length, head_dim = query.shape
    validate_query_offset(
        global_row_offset, block_rows=execution_plan.block_m, name="global_row_offset"
    )
    if execution_plan.fuse_query_quantization:
        return PreparedQuery(
            data=query,
            scale=None,
            shape=(batch, heads, query_length, head_dim),
            dtype=query.dtype,
            global_row_offset=global_row_offset,
            softmax_scale=scale,
        )
    storage_query_length = int(triton.cdiv(query_length, execution_plan.block_m)) * (
        execution_plan.block_m
    )
    with device_context(query.device):
        query_int8, query_scale = qk_quantization.prepare_query(
            query,
            scale,
            grouped=False,
            storage_query_length=storage_query_length,
        )
    return PreparedQuery(
        data=query_int8,
        scale=query_scale,
        shape=(batch, heads, query_length, head_dim),
        dtype=query.dtype,
        global_row_offset=global_row_offset,
    )


def prepare_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool,
    *,
    execution_plan: PiperAttentionExecutionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
) -> PreparedAttention:
    """Prepare all operands and allocate output before timed or captured launches."""
    context = prepare_context(
        key,
        value,
        is_causal=is_causal,
        execution_plan=execution_plan,
        window_left=window_left,
        window_right=window_right,
    )
    prepared_query = prepare_query(query, scale, execution_plan=execution_plan)
    output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    return PreparedAttention(context=context, query=prepared_query, output=output)


def launch_attention_into(
    context: PreparedContext,
    query: PreparedQuery,
    output: torch.Tensor,
    *,
    query_start: int = 0,
    query_rows: int | None = None,
    lse: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch a local Q window into caller-owned BHSD output storage."""
    plan = context.execution_plan
    assert plan is not None
    rows = validate_attention_launch(
        context,
        query,
        output,
        block_rows=plan.block_m,
        query_start=query_start,
        query_rows=query_rows,
        lse=lse,
        sinks=sinks,
    )
    batch, heads, query_length, head_dim = query.shape
    block_q = plan.block_m
    quantize_query = plan.fuse_query_quantization
    global_query_start = query.global_row_offset + query_start
    query_storage = (
        triton.cdiv(query_length, block_q) * block_q if quantize_query else query.data.shape[2]
    )
    full_query = query_start == 0 and global_query_start == 0 and rows == query_length
    aligned_output = (
        (output.shape[0] == 1 or output.stride(0) % 8 == 0)
        and (output.shape[1] == 1 or output.stride(1) % 8 == 0)
        and output.stride(2) % 8 == 0
    )
    eff_left, eff_right, window_mode = normalize_window_bounds(
        context.is_causal, context.window_left, context.window_right
    )
    compile_options = {} if plan.max_registers is None else {"maxnreg": plan.max_registers}
    with device_context(output.device):
        install_uint8_int8_dot_hook()
        _dense_piper_attention_kernel[(triton.cdiv(rows, block_q), heads, batch)](
            query.data,
            context.key,
            context.value,
            query.scale,
            context.key_scale,
            context.key_center,
            context.value_scale_multiplier,
            context.value_mean,
            output,
            query.softmax_scale,
            rows,
            query_length,
            context.key_length,
            query_storage,
            context.key.shape[2],
            heads,
            context.value_mean.shape[2],
            query_start,
            global_query_start,
            query.data.stride(0),
            query.data.stride(1),
            query.data.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            heads // context.key.shape[1],
            head_dim,
            window_mode,
            block_q,
            quantize_query,
            full_query,
            aligned_output,
            lse_ptr=lse,
            stride_lb=0 if lse is None else lse.stride(0),
            stride_lh=0 if lse is None else lse.stride(1),
            stride_lm=1 if lse is None else lse.stride(2),
            window_left=-1 if eff_left is None else eff_left,
            window_right=-1 if eff_right is None else eff_right,
            store_lse=lse is not None,
            sinks_ptr=sinks,
            stride_s=0 if sinks is None else sinks.stride(0),
            has_sink=sinks is not None,
            num_warps=_NUM_WARPS,
            num_stages=1,
            **compile_options,
        )
    return output


def launch_attention(prepared: PreparedAttention) -> torch.Tensor:
    """Reuse the prepared output without allocating or preparing operands."""
    return launch_attention_into(prepared.context, prepared.query, prepared.output)


def run_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool,
    *,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    execution_plan: PiperAttentionExecutionPlan | None = None,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run NVIDIA Piper Attention preparation and its Gluon recurrence."""
    if query.shape[0] == 0:
        empty_out, empty_lse = resolve_attention_outputs(
            query, return_lse=return_lse, output=output, lse=lse
        )
        if not return_lse:
            return empty_out
        assert empty_lse is not None
        return empty_out, empty_lse

    eff_left, eff_right, window_mode = normalize_window_bounds(is_causal, window_left, window_right)
    plan = (
        execution_plan
        if execution_plan is not None
        else default_execution_plan(query, is_causal, window_mode=window_mode)
    )
    context = prepare_context(
        key,
        value,
        is_causal=is_causal,
        execution_plan=plan,
        window_left=eff_left,
        window_right=eff_right,
    )
    prepared_query = prepare_query(query, scale, execution_plan=plan)
    target_out, target_lse = resolve_attention_outputs(
        query, return_lse=return_lse, output=output, lse=lse
    )
    result = launch_attention_into(
        context,
        prepared_query,
        target_out,
        lse=target_lse,
        sinks=sinks,
    )
    if return_lse:
        assert target_lse is not None
        return result, target_lse
    return result

"""Pure Triton operand-preparation kernels for Sparse Piper Attention."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportCallIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    kernels as qk_quantization,
)
from piper_kernels.attention._kernels.sparse_piper import (
    kernels as sparse_piper_kernels,
)

FUSED_PREP_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    "logical_sequence_length",
    "storage_sequence_length",
    "stride_qb",
    "stride_qh",
    "stride_qn",
    "heads",
    "heads_inner",
)


@triton.jit
def _load_row_tile(
    tensor_ptr,
    block,
    head,
    batch,
    stride_b,
    stride_h,
    stride_n,
    block_lengths_ptr,
    logical_sequence_length,
    mask_block_lengths: tl.constexpr,
    head_dim: tl.constexpr,
    block_rows: tl.constexpr,
):
    """Load one FP32 row tile; padded and ragged rows read as zero."""
    rows = tl.arange(0, block_rows)
    features = tl.arange(0, head_dim)
    sequence_offsets = block * block_rows + rows
    if mask_block_lengths:
        valid_rows = rows < tl.load(block_lengths_ptr + block)
    else:
        valid_rows = sequence_offsets < logical_sequence_length
    values = tl.load(
        tensor_ptr
        + batch.to(tl.int64) * stride_b
        + head.to(tl.int64) * stride_h
        + sequence_offsets[:, None].to(tl.int64) * stride_n
        + features[None, :],
        mask=valid_rows[:, None],
        other=0.0,
    ).to(tl.float32)
    return values, valid_rows, sequence_offsets, features


@triton.jit(
    do_not_specialize=(
        "key_length",
        "stride_vb",
        "stride_vh",
        "stride_vn",
        "heads",
        "heads_inner",
    )
)
def sparse_piper_quantize_value_per_tile_kernel(
    value_ptr,
    value_mean_ptr,
    value_scale_ptr,
    output_ptr,
    block_lengths_ptr,
    key_length,
    stride_vb,
    stride_vh,
    stride_vn,
    heads,
    heads_inner,
    value_format: tl.constexpr,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    mask_block_lengths: tl.constexpr,
):
    """Per-K64 tile-center and quantize one storage tile while masking the tail."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    key_block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    batch_head = batch * heads + head
    value, valid_rows, offsets_n, offsets_d = _load_row_tile(
        value_ptr,
        key_block,
        head,
        batch,
        stride_vb,
        stride_vh,
        stride_vn,
        block_lengths_ptr,
        key_length,
        mask_block_lengths,
        head_dim,
        block_n,
    )
    quantized, value_scale_multiplier, value_mean = sparse_piper_kernels.quantize_value_tile(
        tl.reshape(value, (block_n, 1, head_dim)),
        valid_rows,
        tl.constexpr(1),
        head_dim,
        block_n,
        block_n,
    )
    quantized = tl.reshape(quantized, (block_n, head_dim))
    value_scale_multiplier = tl.reshape(value_scale_multiplier, ())
    value_mean = tl.reshape(value_mean, (head_dim,))
    tile_count = tl.cdiv(key_length, block_n)
    tl.store(
        value_mean_ptr + (batch_head * tile_count + key_block) * head_dim + offsets_d,
        value_mean,
    )
    tl.store(
        value_scale_ptr + batch_head * tile_count + key_block,
        value_scale_multiplier,
    )
    tl.store(
        output_ptr
        + sparse_piper_kernels.value_storage_offsets(
            batch_head,
            offsets_n[:, None],
            offsets_d[None, :],
            tile_count * block_n,
            head_dim,
            value_format,
        ),
        quantized,
    )


@triton.jit(do_not_specialize=FUSED_PREP_DO_NOT_SPECIALIZE)
def sparse_piper_quantize_query_with_summary_kernel(
    query_ptr,
    query_int8_ptr,
    query_scale_ptr,
    query_summary_ptr,
    block_lengths_ptr,
    logical_sequence_length,
    storage_sequence_length,
    stride_qb,
    stride_qh,
    stride_qn,
    heads,
    heads_inner,
    softmax_scale: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
):
    """Quantize one Q64 tile and emit its min/max routing summary from the same load."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    query_block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1)
    batch = tl.program_id(2)
    values, valid_rows, sequence_offsets, features = _load_row_tile(
        query_ptr,
        query_block,
        head,
        batch,
        stride_qb,
        stride_qh,
        stride_qn,
        block_lengths_ptr,
        logical_sequence_length,
        mask_block_lengths,
        head_dim,
        block_m,
    )
    summary, _auxiliary = sparse_piper_kernels.summarize_block_tiles(
        tl.reshape(values, (1, 1, block_m, head_dim)),
        tl.reshape(valid_rows, (1, block_m)),
        tl.constexpr(False),
        tl.constexpr(True),
    )
    head_block = (batch * heads + head).to(tl.int64)
    tl.store(
        query_summary_ptr
        + (head_block * (storage_sequence_length // block_m) + query_block) * head_dim
        + features,
        tl.reshape(summary, (head_dim,)),
    )

    groups = tl.arange(0, block_m // scale_rows)
    group_valid = query_block * block_m + groups * scale_rows < logical_sequence_length
    quantized, stored_scale = qk_quantization.quantize_query_tile(
        tl.reshape(values, (block_m, 1, head_dim)),
        tl.reshape(group_valid, (1, block_m // scale_rows)),
        softmax_scale,
        tl.constexpr(1),
        head_dim,
        block_m,
        scale_rows,
    )
    tl.store(
        query_int8_ptr
        + head_block * storage_sequence_length * head_dim
        + sequence_offsets[:, None].to(tl.int64) * head_dim
        + features[None, :],
        tl.reshape(quantized, (block_m, head_dim)),
    )
    tl.store(
        query_scale_ptr
        + head_block * (storage_sequence_length // scale_rows)
        + query_block * (block_m // scale_rows)
        + groups,
        tl.reshape(stored_scale, (block_m // scale_rows,)),
    )

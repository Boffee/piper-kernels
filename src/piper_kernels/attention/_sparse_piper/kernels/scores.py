"""Pure Triton fused FP32 min/max routing-score kernel for Sparse Piper."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def sparse_piper_minmax_scores_kernel(
    query_ptr,
    primary_ptr,
    auxiliary_ptr,
    output_ptr,
    query_blocks,
    key_blocks,
    heads,
    query_heads_per_kv_head: tl.constexpr,
    query_batch_stride,
    query_head_stride,
    query_block_stride,
    primary_batch_stride,
    primary_head_stride,
    primary_block_stride,
    auxiliary_batch_stride,
    auxiliary_head_stride,
    auxiliary_block_stride,
    score_scale,
    has_score_scale: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Contract paired min/max block summaries into one FP32 score matrix."""
    batch_head = tl.program_id(2).to(tl.int64)
    batch, head = batch_head // heads, batch_head % heads
    rows = (tl.program_id(0) * block_m + tl.arange(0, block_m)).to(tl.int64)
    columns = (tl.program_id(1) * block_n + tl.arange(0, block_n)).to(tl.int64)
    features = tl.arange(0, block_k)
    accumulator = tl.zeros((block_m, 2 * block_n), tl.float32)
    for start in range(0, head_dim, block_k):
        offsets = start + features
        query = tl.load(
            query_ptr
            + batch * query_batch_stride
            + head * query_head_stride
            + rows[:, None] * query_block_stride
            + offsets[None, :],
            mask=rows[:, None] < query_blocks,
            other=0.0,
        )
        primary = tl.load(
            primary_ptr
            + batch * primary_batch_stride
            + (head // query_heads_per_kv_head) * primary_head_stride
            + columns[None, :] * primary_block_stride
            + offsets[:, None],
            mask=columns[None, :] < key_blocks,
            other=0.0,
        )
        auxiliary = tl.load(
            auxiliary_ptr
            + batch * auxiliary_batch_stride
            + (head // query_heads_per_kv_head) * auxiliary_head_stride
            + columns[None, :] * auxiliary_block_stride
            + offsets[:, None],
            mask=columns[None, :] < key_blocks,
            other=0.0,
        )
        # Interleave paired keys in registers so one dot reuses each query tile.
        keys = tl.reshape(tl.join(primary, auxiliary), (block_k, 2 * block_n))
        accumulator = tl.dot(query, keys, accumulator, input_precision="ieee")
    primary_scores, auxiliary_scores = tl.split(tl.reshape(accumulator, (block_m, block_n, 2)))
    if has_score_scale:
        primary_scores *= score_scale
        auxiliary_scores *= score_scale
    scores = tl.maximum(primary_scores, auxiliary_scores, propagate_nan=tl.PropagateNan.ALL)
    tl.store(
        output_ptr
        + batch_head * query_blocks * key_blocks
        + rows[:, None] * key_blocks
        + columns[None, :],
        scores,
        mask=(rows[:, None] < query_blocks) & (columns[None, :] < key_blocks),
    )

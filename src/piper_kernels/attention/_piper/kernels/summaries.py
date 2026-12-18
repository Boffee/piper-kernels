"""Pure Triton K64 block-summary kernel shared by Sparse Piper routing policies."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels.attention._kernels.sparse_piper import kernels as sparse_piper_kernels


@triton.jit(
    do_not_specialize=[
        "logical_block_count",
        "logical_row_count",
        "stride_ib",
        "stride_ih",
        "stride_il",
        "stride_ir",
        "heads",
        "heads_inner",
    ]
)
def sparse_piper_block_summary_kernel(
    input_ptr,
    output_primary_ptr,
    output_aux_ptr,
    block_lengths_ptr,
    logical_block_count,
    logical_row_count,
    stride_ib,
    stride_ih,
    stride_il,
    stride_ir,
    heads,
    heads_inner,
    block_rows: tl.constexpr,
    head_dim: tl.constexpr,
    query_summary: tl.constexpr,
    mean_pool_summary: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
):
    """Compute per-K64 mean or min/max summaries over compact or block-length storage."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    logical_block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    row_offsets = tl.arange(0, block_rows)[:, None]
    feature_offsets = tl.arange(0, head_dim)[None, :]
    input_offsets = (
        batch * stride_ib
        + head * stride_ih
        + logical_block * stride_il
        + row_offsets.to(tl.int64) * stride_ir
        + feature_offsets
    )
    if mask_block_lengths:
        valid_rows = row_offsets < tl.load(block_lengths_ptr + logical_block)
    elif mask_ragged_tail:
        valid_rows = row_offsets < logical_row_count - logical_block * block_rows
    else:
        valid_rows = row_offsets < block_rows
    values = tl.load(input_ptr + input_offsets, mask=valid_rows, other=0.0).to(tl.float32)

    primary, auxiliary = sparse_piper_kernels.summarize_block_tiles(
        tl.reshape(values, (1, 1, block_rows, head_dim)),
        tl.reshape(valid_rows, (1, block_rows)),
        mean_pool_summary,
        query_summary,
    )
    primary = tl.reshape(primary, (head_dim,))
    auxiliary = tl.reshape(auxiliary, (head_dim,))

    block = (batch * heads + head) * logical_block_count + logical_block
    output_offsets = block * head_dim + tl.arange(0, head_dim)
    tl.store(output_primary_ptr + output_offsets, primary)
    if not mean_pool_summary and not query_summary:
        tl.store(output_aux_ptr + output_offsets, auxiliary)

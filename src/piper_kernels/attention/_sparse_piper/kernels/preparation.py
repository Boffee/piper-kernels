"""Pure Triton operand-preparation kernels for Sparse Piper Attention."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportCallIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import (
    pack_amd_wmma_token,
    piper_int8_scale,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    kernels as qk_quantization,
)
from piper_kernels.attention._kernels.sparse_piper import (
    kernels as sparse_piper_kernels,
)

_LOG2_E = tl.constexpr(1.4426950408889634)
_P_UINT8_RANGE = tl.constexpr(255.0)
_VALUE_MEAN_SCALE_FLOOR = tl.constexpr(2.0**-80)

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
        valid_rows = (rows < tl.load(block_lengths_ptr + block)) & (
            sequence_offsets < logical_sequence_length
        )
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
    packed_amd: tl.constexpr,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    mask_block_lengths: tl.constexpr,
):
    """Per-K64 tile-center and per-token quantize V into 5-D ``[B,H,T,D,64]`` INT8 storage."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    key_block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    batch_head = batch * heads + head
    tile_count = tl.cdiv(key_length, block_n).to(tl.int64)
    storage_sequence_length = tile_count * block_n
    offsets_d = tl.arange(0, head_dim)
    tile_out_base = output_ptr + (batch_head * tile_count + key_block) * head_dim * block_n

    if head_dim == 256:
        # Subtile K64 in 4x16 rows so D=256 stays zero-spill in registers.
        sub_rows: tl.constexpr = tl.constexpr(16)
        sub_idx = tl.arange(0, sub_rows)
        block_length = block_n
        if mask_block_lengths:
            block_length = tl.load(block_lengths_ptr + key_block)
        value_sum = tl.zeros((head_dim,), dtype=tl.float32)
        valid_total = tl.zeros((), dtype=tl.float32)
        for s in range(block_n // sub_rows):
            rows = s * sub_rows + sub_idx
            offsets_n = key_block * block_n + rows
            if mask_block_lengths:
                valid_rows = (rows < block_length) & (offsets_n < key_length)
            else:
                valid_rows = offsets_n < key_length
            vals = tl.load(
                value_ptr
                + batch * stride_vb
                + head * stride_vh
                + offsets_n[:, None].to(tl.int64) * stride_vn
                + offsets_d[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            value_sum += tl.sum(tl.where(valid_rows[:, None], vals, 0.0), axis=0)
            valid_total += tl.sum(valid_rows.to(tl.float32), axis=0)
        mean_bf16 = (value_sum / tl.maximum(valid_total, 1.0)).to(tl.bfloat16)
        tl.store(
            value_mean_ptr + (batch_head * tile_count + key_block) * head_dim + offsets_d,
            mean_bf16,
        )
        mean_fp32 = mean_bf16.to(tl.float32)
        mean_floor = tl.max(tl.abs(mean_fp32), axis=0) * _VALUE_MEAN_SCALE_FLOOR
        for s in range(block_n // sub_rows):
            rows = s * sub_rows + sub_idx
            offsets_n = key_block * block_n + rows
            if mask_block_lengths:
                valid_rows = (rows < block_length) & (offsets_n < key_length)
            else:
                valid_rows = offsets_n < key_length
            vals = tl.load(
                value_ptr
                + batch * stride_vb
                + head * stride_vh
                + offsets_n[:, None].to(tl.int64) * stride_vn
                + offsets_d[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            centered = tl.where(valid_rows[:, None], vals - mean_fp32[None, :], 0.0)
            v_scale = tl.maximum(
                piper_int8_scale(tl.max(tl.abs(centered), axis=1)),
                mean_floor,
            )
            quantized = round_to_int8(centered / v_scale[:, None], symmetric=tl.constexpr(True))
            tl.store(
                value_scale_ptr + batch_head * storage_sequence_length + offsets_n.to(tl.int64),
                v_scale * _P_UINT8_RANGE,
            )
            cols = pack_amd_wmma_token(rows) if packed_amd else rows
            tl.store(
                tile_out_base + offsets_d[:, None] * block_n + cols[None, :],
                tl.trans(quantized),
            )
        return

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
    masked = tl.where(valid_rows[:, None], value, 0.0)
    valid_count = tl.maximum(tl.sum(valid_rows.to(tl.float32), axis=0), 1.0)
    value_mean = (tl.sum(masked, axis=0) / valid_count).to(tl.bfloat16)
    tl.store(
        value_mean_ptr + (batch_head * tile_count + key_block) * head_dim + offsets_d,
        value_mean,
    )
    mean_fp32 = value_mean.to(tl.float32)
    mean_floor = tl.max(tl.abs(mean_fp32), axis=0) * _VALUE_MEAN_SCALE_FLOOR
    centered = tl.where(valid_rows[:, None], masked - mean_fp32[None, :], 0.0)
    v_scale = tl.maximum(
        piper_int8_scale(tl.max(tl.abs(centered), axis=1)),
        mean_floor,
    )
    quantized = round_to_int8(centered / v_scale[:, None], symmetric=tl.constexpr(True))
    tl.store(
        value_scale_ptr + batch_head * storage_sequence_length + offsets_n.to(tl.int64),
        v_scale * _P_UINT8_RANGE,
    )
    rows = tl.arange(0, block_n)
    cols = pack_amd_wmma_token(rows) if packed_amd else rows
    tl.store(
        tile_out_base + offsets_d[:, None] * block_n + cols[None, :],
        tl.trans(quantized),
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
):
    """Per-token quantize one Q64 tile and emit its min/max routing summary from the same load."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    query_block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    head_block = batch * heads + head
    features = tl.arange(0, head_dim)

    if head_dim == 256:
        sub_rows: tl.constexpr = tl.constexpr(16)
        sub_idx = tl.arange(0, sub_rows)
        block_length = block_m
        if mask_block_lengths:
            block_length = tl.load(block_lengths_ptr + query_block)
        summary_max = tl.full((head_dim,), -float("inf"), dtype=tl.float32)
        summary_min = tl.full((head_dim,), float("inf"), dtype=tl.float32)
        for s in range(block_m // sub_rows):
            rows = s * sub_rows + sub_idx
            offsets_n = query_block * block_m + rows
            if mask_block_lengths:
                valid_rows = (rows < block_length) & (offsets_n < logical_sequence_length)
            else:
                valid_rows = offsets_n < logical_sequence_length
            vals = tl.load(
                query_ptr
                + batch * stride_qb
                + head * stride_qh
                + offsets_n[:, None].to(tl.int64) * stride_qn
                + features[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            summary_max = tl.maximum(
                summary_max,
                tl.max(tl.where(valid_rows[:, None], vals, -float("inf")), axis=0),
            )
            summary_min = tl.minimum(
                summary_min,
                tl.min(tl.where(valid_rows[:, None], vals, float("inf")), axis=0),
            )
            rot = qk_quantization.rotate_signed_hadamard_heads(vals, head_dim)
            raw_scale = piper_int8_scale(tl.max(tl.abs(rot), axis=1))
            quantized = round_to_int8(rot / raw_scale[:, None], symmetric=tl.constexpr(True))
            stored_scale = tl.where(valid_rows, raw_scale * (softmax_scale * _LOG2_E), 0.0)
            tl.store(
                query_int8_ptr
                + head_block * storage_sequence_length * head_dim
                + offsets_n[:, None].to(tl.int64) * head_dim
                + features[None, :],
                quantized,
            )
            tl.store(
                query_scale_ptr + head_block * storage_sequence_length + offsets_n.to(tl.int64),
                stored_scale,
            )
        tl.store(
            query_summary_ptr
            + (head_block * (storage_sequence_length // block_m) + query_block) * head_dim
            + features,
            summary_max + summary_min,
        )
        return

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
    tl.store(
        query_summary_ptr
        + (head_block * (storage_sequence_length // block_m) + query_block) * head_dim
        + features,
        tl.reshape(summary, (head_dim,)),
    )

    quantized, stored_scale = qk_quantization.quantize_query_per_token_tile(
        tl.reshape(values, (block_m, 1, head_dim)),
        tl.reshape(valid_rows, (1, block_m)),
        softmax_scale,
        tl.constexpr(1),
        head_dim,
        block_m,
    )
    tl.store(
        query_int8_ptr
        + head_block * storage_sequence_length * head_dim
        + sequence_offsets[:, None].to(tl.int64) * head_dim
        + features[None, :],
        tl.reshape(quantized, (block_m, head_dim)),
    )
    tl.store(
        query_scale_ptr + head_block * storage_sequence_length + sequence_offsets.to(tl.int64),
        tl.reshape(stored_scale, (block_m,)),
    )

"""Pure Triton kernels and JIT helpers for Sage-style per-token INT8 Q/K quantization."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale

from ._rotation import SIGNED_HADAMARD_MASK

_LOG2_E = tl.constexpr(1.4426950408889634)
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
    """Apply a fixed signed, normalized Hadamard to D64, D128, or D256 heads."""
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
def quantize_query_per_token_tile(
    values,
    row_valid,
    softmax_scale,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
):
    """Return per-token INT8 Q and per-row base-2 recurrence scales for one tile."""
    smoothed = rotate_signed_hadamard_heads(
        tl.reshape(values, (block_m * heads_per_program, head_dim)),
        head_dim,
    )
    smoothed = tl.permute(
        tl.reshape(smoothed, (block_m, heads_per_program, head_dim)),
        (1, 0, 2),
    )
    maximum = tl.max(tl.abs(smoothed), axis=2)
    raw_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(smoothed / raw_scale[:, :, None], symmetric=tl.constexpr(True))
    stored_scale = tl.where(row_valid, raw_scale * (softmax_scale * _LOG2_E), 0.0)
    return quantized, stored_scale


@triton.jit
def _encode_residual_int8_tile(values):
    """Encode an FP32 [heads, tiles, D] tile as two residual INT8 terms + scales."""
    max_0 = tl.max(tl.abs(values), axis=2)
    scale_0 = piper_int8_scale(max_0)
    quantized_0 = round_to_int8(values / scale_0[:, :, None], symmetric=tl.constexpr(True))
    residual = values - quantized_0.to(tl.float32) * scale_0[:, :, None]
    max_1 = tl.max(tl.abs(residual), axis=2)
    scale_1 = piper_int8_scale(max_1)
    quantized_1 = round_to_int8(residual / scale_1[:, :, None], symmetric=tl.constexpr(True))
    return quantized_0, quantized_1, scale_0, scale_1


@triton.jit
def _store_key_center_tile(
    key_center_ptr,
    key_center_scale_ptr,
    tile_offset,
    center_0,
    center_1,
    center_scale_0,
    center_scale_1,
    feature_offsets,
    head_dim: tl.constexpr,
):
    """Store one tile's 2-term INT8 rotated center and FP32 residual scales."""
    center_base = tile_offset * 2
    tl.store(
        key_center_ptr + center_base * head_dim + feature_offsets,
        tl.reshape(center_0, (head_dim,)),
    )
    tl.store(
        key_center_ptr + (center_base + 1) * head_dim + feature_offsets,
        tl.reshape(center_1, (head_dim,)),
    )
    tl.store(key_center_scale_ptr + center_base, tl.reshape(center_scale_0, ()))
    tl.store(key_center_scale_ptr + center_base + 1, tl.reshape(center_scale_1, ()))


@triton.jit
def quantize_tile_centered_key_tile(
    values,
    valid,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
):
    """K64-mean-center and per-token INT8-encode K in one Hadamard pass + 2-term rotated mean.

    ``values`` must already be zeroed outside ``valid`` so the Hadamard
    butterfly never mixes uninitialized/padded elements into valid features.
    """
    smoothed = rotate_signed_hadamard_heads(
        tl.reshape(values, (block_m * heads_per_program, head_dim)),
        head_dim,
    )
    num_tiles: tl.constexpr = block_m // scale_rows
    grouped = tl.reshape(
        tl.permute(
            tl.reshape(smoothed, (block_m, heads_per_program, head_dim)),
            (1, 0, 2),
        ),
        (heads_per_program, num_tiles, scale_rows, head_dim),
    )
    grouped_valid = tl.reshape(valid, (num_tiles, scale_rows))
    valid_mask = grouped_valid[None, :, :, None]
    valid_count = tl.maximum(tl.sum(grouped_valid.to(tl.float32), axis=1), 1.0)
    rotated_center = tl.sum(tl.where(valid_mask, grouped, 0.0), axis=2) / valid_count[None, :, None]
    centered = tl.where(valid_mask, grouped - rotated_center[:, :, None, :], 0.0)
    maximum = tl.max(tl.abs(centered), axis=3)
    key_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(centered / key_scale[:, :, :, None], symmetric=tl.constexpr(True))
    center_0, center_1, center_scale_0, center_scale_1 = _encode_residual_int8_tile(rotated_center)
    return (
        tl.reshape(quantized, (heads_per_program, block_m, head_dim)),
        tl.reshape(key_scale, (heads_per_program, block_m)),
        center_0,
        center_1,
        center_scale_0,
        center_scale_1,
    )


@triton.jit(do_not_specialize=["query_length", "stride_sb", "stride_sh", "heads_inner"])
def sage_quantize_query_per_token_kernel(
    query_ptr,
    output_ptr,
    scale_ptr,
    query_length,
    softmax_scale,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    heads_inner,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
):
    """Quantize one contiguous tile of Q rows with one FP32 scale per token."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    tile = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    offsets_n = tile * block_m + tl.arange(0, block_m)
    offsets_d = tl.arange(0, head_dim)
    row_valid = offsets_n < query_length
    values = tl.load(
        query_ptr
        + batch * stride_qb
        + head * stride_qh
        + offsets_n[:, None] * stride_qn
        + offsets_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    values = rotate_signed_hadamard_heads(values, head_dim)
    maximum = tl.max(tl.abs(values), axis=1)
    scale = piper_int8_scale(maximum)
    quantized = round_to_int8(values / scale[:, None], symmetric=tl.constexpr(True))
    stored_scale = scale * (softmax_scale * _LOG2_E)
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + offsets_n[:, None] * stride_on
        + offsets_d[None, :],
        quantized,
        mask=row_valid[:, None],
    )
    tl.store(
        scale_ptr + batch * stride_sb + head * stride_sh + offsets_n,
        stored_scale,
        mask=row_valid,
    )


@triton.jit(
    do_not_specialize=[
        "key_length",
        "storage_key_length",
        "tile_count",
        "stride_kb",
        "stride_kh",
        "stride_kn",
        "stride_sb",
        "stride_sh",
        "heads",
        "heads_inner",
        "sparse_key_blocks",
    ]
)
def sage_quantize_key_tile_centered_per_block_kernel(
    key_ptr,
    output_ptr,
    scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    block_lengths_ptr,
    key_length,
    storage_key_length,
    tile_count,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    heads,
    heads_inner,
    mask_block_lengths: tl.constexpr,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    key_summary_ptr=None,
    key_aux_ptr=None,
    sparse_key_blocks=0,
    emit_summaries: tl.constexpr = False,
):
    """K64-mean-center and per-token quantize K with optional min/max routing summaries."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    scale_group = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    offsets_d = tl.arange(0, head_dim)
    head_block = batch * heads + head
    block_length = block_n
    if mask_block_lengths:
        block_length = tl.load(block_lengths_ptr + scale_group)

    if head_dim == 256:
        # Process the K64 tile in 4x16-row subtiles so D=256 stays zero-spill in registers.
        sub_rows: tl.constexpr = tl.constexpr(16)
        sub_idx = tl.arange(0, sub_rows)
        rotated_sum = tl.zeros((head_dim,), dtype=tl.float32)
        valid_total = tl.zeros((), dtype=tl.float32)
        summary_max = tl.full((head_dim,), -float("inf"), dtype=tl.float32)
        summary_min = tl.full((head_dim,), float("inf"), dtype=tl.float32)
        for s in range(block_n // sub_rows):
            rows = s * sub_rows + sub_idx
            offsets_n = scale_group * block_n + rows
            if mask_block_lengths:
                valid_rows = (rows < block_length) & (offsets_n < key_length)
            else:
                valid_rows = offsets_n < key_length
            vals = tl.load(
                key_ptr
                + batch * stride_kb
                + head * stride_kh
                + offsets_n[:, None] * stride_kn
                + offsets_d[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            if emit_summaries:  # noqa: SIM102
                if scale_group < sparse_key_blocks:
                    summary_max = tl.maximum(
                        summary_max,
                        tl.max(tl.where(valid_rows[:, None], vals, -float("inf")), axis=0),
                    )
                    summary_min = tl.minimum(
                        summary_min,
                        tl.min(tl.where(valid_rows[:, None], vals, float("inf")), axis=0),
                    )
            rot = rotate_signed_hadamard_heads(vals, head_dim)
            rotated_sum += tl.sum(tl.where(valid_rows[:, None], rot, 0.0), axis=0)
            valid_total += tl.sum(valid_rows.to(tl.float32), axis=0)

        if emit_summaries:  # noqa: SIM102
            if scale_group < sparse_key_blocks:
                summary_offsets = (
                    head_block * sparse_key_blocks + scale_group
                ) * head_dim + offsets_d
                tl.store(key_summary_ptr + summary_offsets, summary_max)
                tl.store(key_aux_ptr + summary_offsets, summary_min)

        rotated_center = rotated_sum / tl.maximum(valid_total, 1.0)
        center_0, center_1, center_scale_0, center_scale_1 = _encode_residual_int8_tile(
            tl.reshape(rotated_center, (1, 1, head_dim))
        )
        _store_key_center_tile(
            key_center_ptr,
            key_center_scale_ptr,
            head_block * tile_count + scale_group,
            center_0,
            center_1,
            center_scale_0,
            center_scale_1,
            offsets_d,
            head_dim,
        )

        for s in range(block_n // sub_rows):
            rows = s * sub_rows + sub_idx
            offsets_n = scale_group * block_n + rows
            if mask_block_lengths:
                valid_rows = (rows < block_length) & (offsets_n < key_length)
            else:
                valid_rows = offsets_n < key_length
            vals = tl.load(
                key_ptr
                + batch * stride_kb
                + head * stride_kh
                + offsets_n[:, None] * stride_kn
                + offsets_d[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            rot = rotate_signed_hadamard_heads(vals, head_dim)
            centered = tl.where(valid_rows[:, None], rot - rotated_center[None, :], 0.0)
            key_scale = piper_int8_scale(tl.max(tl.abs(centered), axis=1))
            quantized = round_to_int8(centered / key_scale[:, None], symmetric=tl.constexpr(True))
            row_in_storage = offsets_n < storage_key_length
            tl.store(
                output_ptr
                + batch * stride_ob
                + head * stride_oh
                + offsets_n[:, None] * stride_on
                + offsets_d[None, :],
                quantized,
                mask=row_in_storage[:, None],
            )
            tl.store(
                scale_ptr + batch * stride_sb + head * stride_sh + offsets_n,
                key_scale,
                mask=row_in_storage,
            )
        return

    rows = tl.arange(0, block_n)
    offsets_n = scale_group * block_n + rows
    if mask_block_lengths:
        valid_rows = (rows < block_length) & (offsets_n < key_length)
    else:
        valid_rows = offsets_n < key_length
    values = tl.load(
        key_ptr
        + batch * stride_kb
        + head * stride_kh
        + offsets_n[:, None] * stride_kn
        + offsets_d[None, :],
        mask=valid_rows[:, None],
        other=0.0,
    ).to(tl.float32)
    if emit_summaries:  # noqa: SIM102 - keep constexpr guard outer so LLVM strips prefix branch
        # Only the sparse prefix needs routing summaries; the dense suffix still
        # needs quantization, but every query attends to it without routing.
        if scale_group < sparse_key_blocks:
            summary_max = tl.max(tl.where(valid_rows[:, None], values, -float("inf")), axis=0)
            summary_min = tl.min(tl.where(valid_rows[:, None], values, float("inf")), axis=0)
            summary_offsets = (head_block * sparse_key_blocks + scale_group) * head_dim + offsets_d
            tl.store(key_summary_ptr + summary_offsets, summary_max)
            tl.store(key_aux_ptr + summary_offsets, summary_min)
    quantized, key_scale, center_0, center_1, center_scale_0, center_scale_1 = (
        quantize_tile_centered_key_tile(
            tl.reshape(values, (block_n, 1, head_dim)),
            tl.reshape(valid_rows, (1, block_n)),
            tl.constexpr(1),
            head_dim,
            block_n,
            block_n,
        )
    )
    row_in_storage = offsets_n < storage_key_length
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + offsets_n[:, None] * stride_on
        + offsets_d[None, :],
        tl.reshape(quantized, (block_n, head_dim)),
        mask=row_in_storage[:, None],
    )
    tl.store(
        scale_ptr + batch * stride_sb + head * stride_sh + offsets_n,
        tl.reshape(key_scale, (block_n,)),
        mask=row_in_storage,
    )
    _store_key_center_tile(
        key_center_ptr,
        key_center_scale_ptr,
        head_block * tile_count + scale_group,
        center_0,
        center_1,
        center_scale_0,
        center_scale_1,
        offsets_d,
        head_dim,
    )


__all__ = [
    "quantize_query_per_token_tile",
    "quantize_tile_centered_key_tile",
    "rotate_signed_hadamard_heads",
    "sage_quantize_key_tile_centered_per_block_kernel",
    "sage_quantize_query_per_token_kernel",
]

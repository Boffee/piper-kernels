"""Pure Triton kernels and JIT helpers for Sage-style INT8 Q/K quantization."""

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
def quantize_query_tile(
    values,
    group_valid,
    softmax_scale,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
):
    """Return grouped INT8 Q and base-2 recurrence scales for one tile."""
    smoothed = rotate_signed_hadamard_heads(
        tl.reshape(values, (block_m * heads_per_program, head_dim)),
        head_dim,
    )
    smoothed = tl.permute(
        tl.reshape(smoothed, (block_m, heads_per_program, head_dim)),
        (1, 0, 2),
    )
    grouped = tl.reshape(
        smoothed,
        (
            heads_per_program,
            block_m // scale_rows,
            scale_rows,
            head_dim,
        ),
    )
    maximum = tl.max(tl.max(tl.abs(grouped), axis=3), axis=2)
    raw_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(
        grouped / tl.where(group_valid, raw_scale, 1.0)[:, :, None, None],
        symmetric=tl.constexpr(True),
    )
    stored_scale = tl.where(
        group_valid,
        raw_scale * (softmax_scale * _LOG2_E),
        0.0,
    )
    return tl.reshape(quantized, (heads_per_program, block_m, head_dim)), stored_scale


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
def quantize_query_per_thread_tile(
    values,
    row_valid,
    softmax_scale: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
):
    """Return per-thread INT8 Q and per-row base-2 recurrence scales for one tile.

    As in the per-thread Q kernel, rows 32b + 8i + t (i = 0..3) share a scale.
    Every row stores its group's scale; rows outside ``row_valid`` store zero.
    """
    smoothed = rotate_signed_hadamard_heads(
        tl.reshape(values, (block_m * heads_per_program, head_dim)),
        head_dim,
    )
    smoothed = tl.permute(
        tl.reshape(smoothed, (block_m, heads_per_program, head_dim)),
        (1, 0, 2),
    )
    grouped = tl.reshape(smoothed, (heads_per_program, block_m // 32, 4, 8, head_dim))
    maximum = tl.max(tl.max(tl.abs(grouped), axis=4), axis=2)
    raw_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(
        grouped / raw_scale[:, :, None, :, None], symmetric=tl.constexpr(True)
    )
    row_scale = tl.reshape(
        tl.broadcast_to(raw_scale[:, :, None, :], (heads_per_program, block_m // 32, 4, 8)),
        (heads_per_program, block_m),
    )
    stored_scale = tl.where(row_valid, row_scale * (softmax_scale * _LOG2_E), 0.0)
    return tl.reshape(quantized, (heads_per_program, block_m, head_dim)), stored_scale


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
def _maximum_and_minimum(maximum_a, minimum_a, maximum_b, minimum_b):
    """Combine ``tl.reduce`` partials with the same semantics as ``tl.max`` and ``tl.min``."""
    return tl.maximum(maximum_a, maximum_b), tl.minimum(minimum_a, minimum_b)


@triton.jit
def quantize_tile_centered_key_tile(
    values,
    valid,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
):
    """Tile-center and INT8-encode K in one Hadamard pass plus 2-term rotated midpoint.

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
    has_valid = tl.sum(grouped_valid.to(tl.int32), axis=1)[None, :, None] > 0  # pyright: ignore[reportArgumentType]
    # One two-operand reduction rather than separate tl.max/tl.min: with one warp per
    # D64 tile, two reductions keep both masked copies live and spill registers.
    rotated_max, rotated_min = tl.reduce(
        (tl.where(valid_mask, grouped, -float("inf")), tl.where(valid_mask, grouped, float("inf"))),
        2,
        _maximum_and_minimum,
    )
    rotated_midpoint = 0.5 * (rotated_max + rotated_min)
    rotated_center = tl.where(has_valid, rotated_midpoint, 0.0)
    centered = tl.where(valid_mask, grouped - rotated_center[:, :, None, :], 0.0)
    maximum = tl.max(tl.max(tl.abs(centered), axis=3), axis=2)
    key_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(centered / key_scale[:, :, None, None], symmetric=tl.constexpr(True))
    center_0, center_1, center_scale_0, center_scale_1 = _encode_residual_int8_tile(rotated_center)
    return (
        tl.reshape(quantized, (heads_per_program, block_m, head_dim)),
        key_scale,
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


# Per-row scale strides follow the sequence length; specializing on their
# divisibility would compile a new variant per length class for no benefit.
@triton.jit(do_not_specialize=["query_length", "stride_sb", "stride_sh"])
def sage_quantize_query_per_thread_kernel(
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
    head_dim: tl.constexpr,
):
    """Quantize one per-thread Q scale group (4 rows per thread, stride 8)."""
    # A head or sequence stride can fit INT32 while its row offset does not.
    scale_group = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    query_block = scale_group // 8
    thread = scale_group % 8
    offsets_n = query_block * 32 + tl.arange(0, 4) * 8 + thread
    offsets_d = tl.arange(0, head_dim)
    mask = offsets_n[:, None] < query_length
    values = tl.load(
        query_ptr
        + batch * stride_qb
        + head * stride_qh
        + offsets_n[:, None] * stride_qn
        + offsets_d[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    values = rotate_signed_hadamard_heads(values, head_dim)
    maximum = tl.max(tl.max(tl.abs(values), axis=1), axis=0)
    scale = piper_int8_scale(maximum)
    quantized = round_to_int8(values / scale, symmetric=tl.constexpr(True))
    stored_scale = scale * (softmax_scale * _LOG2_E)
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + offsets_n[:, None] * stride_on
        + offsets_d[None, :],
        quantized,
        mask=mask,
    )
    tl.store(
        scale_ptr + batch * stride_sb + head * stride_sh + offsets_n,
        stored_scale,
        mask=offsets_n < query_length,
    )


@triton.jit(do_not_specialize=["query_length", "heads_inner"])
def sage_quantize_query_per_warp_kernel(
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
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    scale_group = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    offsets_n = scale_group * 32 + tl.arange(0, 32)
    offsets_d = tl.arange(0, head_dim)
    mask = offsets_n[:, None] < query_length
    values = tl.load(
        query_ptr
        + batch * stride_qb
        + head * stride_qh
        + offsets_n[:, None] * stride_qn
        + offsets_d[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    quantized, stored_scale = quantize_query_tile(
        tl.reshape(values, (32, 1, head_dim)),
        tl.full((1, 1), True, dtype=tl.int1),
        softmax_scale,
        tl.constexpr(1),
        head_dim,
        tl.constexpr(32),
        tl.constexpr(32),
    )
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + offsets_n[:, None] * stride_on
        + offsets_d[None, :],
        tl.reshape(quantized, (32, head_dim)),
        mask=mask,
    )
    tl.store(
        scale_ptr + batch * stride_sb + head * stride_sh + scale_group,
        tl.reshape(stored_scale, ()),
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
    emit_summaries: tl.constexpr = False,  # pyright: ignore[reportArgumentType]
):
    """Quantize K with per-block (K64) tile centering and optional min/max routing summaries."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    scale_group = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    rows = tl.arange(0, block_n)
    offsets_n = scale_group * block_n + rows
    offsets_d = tl.arange(0, head_dim)
    if mask_block_lengths:
        block_length = tl.load(block_lengths_ptr + scale_group)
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
    head_block = batch * heads + head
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
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + offsets_n[:, None] * stride_on
        + offsets_d[None, :],
        tl.reshape(quantized, (block_n, head_dim)),
        mask=offsets_n[:, None] < storage_key_length,
    )
    tl.store(
        scale_ptr + batch * stride_sb + head * stride_sh + scale_group,
        tl.reshape(key_scale, ()),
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
    "quantize_query_per_thread_tile",
    "quantize_query_per_token_tile",
    "quantize_query_tile",
    "quantize_tile_centered_key_tile",
    "rotate_signed_hadamard_heads",
    "sage_quantize_key_tile_centered_per_block_kernel",
    "sage_quantize_query_per_thread_kernel",
    "sage_quantize_query_per_token_kernel",
    "sage_quantize_query_per_warp_kernel",
]

"""Pure Triton route-selection kernels for Sparse Piper Attention."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl

RADIX_BINS = tl.constexpr(256)
SELECTOR_TILE = 512
SINGLE_LOAD_BLOCK_SIZES: tuple[int, ...] = (512, 1024, 2048)
RADIX_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    "sparse_key_blocks",
    "query_block_offset",
    "score_batch_stride",
    "score_head_stride",
    "score_query_stride",
    "route_batch_stride",
    "route_query_stride",
    "route_route_stride",
    "force_mask_stride",
)


@triton.jit(do_not_specialize=["capacity", "mask_words", "query_blocks"])
def sparse_piper_scatter_force_block_bits_kernel(
    ids_ptr,
    counts_ptr,
    mask_ptr,
    capacity,
    mask_words,
    query_blocks,
    block: tl.constexpr,
):
    """Scatter active forced block IDs into a per-query-block 32-bit bitset."""
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    query = offsets // capacity
    slot = offsets % capacity
    count = tl.load(counts_ptr + query, query < query_blocks, other=0)
    active = (query < query_blocks) & (slot < count)
    key = tl.load(ids_ptr + offsets, active, other=0)
    tl.atomic_or(
        mask_ptr + query * mask_words + key // 32,
        (1 << (key % 32)).to(tl.int32),
        active,
        sem="relaxed",
    )


@triton.jit
def _ordered_float_bits(scores):
    """Map finite FP32 values to unsigned integers with the same ordering."""
    # Canonicalize signed zero, which compares equal under the reference sort.
    scores = tl.where(scores == 0.0, 0.0, scores)
    bits = scores.to(tl.uint32, bitcast=True)
    sign = bits & 0x80000000
    return tl.where(sign != 0, ~bits, bits ^ 0x80000000)


@triton.jit
def _route_priority_bits(
    scores,
    key_offsets,
    valid,
    force_mask_ptr,
    has_force: tl.constexpr,
):
    ordered_bits = _ordered_float_bits(scores)
    if has_force:
        words = tl.load(force_mask_ptr + key_offsets // 32, valid, other=0).to(tl.uint32)
        forced = ((words >> (key_offsets % 32)) & 1) != 0
        # Reserve the maximum priority for forced IDs. Original scores are never
        # modified, including when coarse attention consumes the same chunk.
        ordered_bits = tl.where(forced, 0xFFFFFFFF, ordered_bits)
    return ordered_bits


@triton.jit
def sparse_piper_fill_full_keep_routes_kernel(
    routes_ptr,
    count,
    sparse_key_blocks: tl.constexpr,
    block: tl.constexpr,
):
    """Write canonical full-keep route indices ``0..sparse_key_blocks-1``."""
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(routes_ptr + offsets, offsets % sparse_key_blocks, offsets < count)


@triton.jit
def _select_radix_digit(histogram, prefix, rank):
    """Resolve the winning descending radix digit and remaining rank."""
    bins = tl.arange(0, RADIX_BINS)
    descending_counts = tl.flip(histogram, dim=0)
    cumulative = tl.cumsum(descending_counts, axis=0)
    descending_bin = tl.min(tl.where(cumulative >= rank, bins, RADIX_BINS), axis=0)
    preceding = tl.sum(
        tl.where(bins < descending_bin, descending_counts, 0),
        axis=0,
    )
    bin_count = tl.sum(
        tl.where(bins == descending_bin, descending_counts, 0),
        axis=0,
    )
    chosen_digit = (RADIX_BINS - 1 - descending_bin).to(tl.uint32)  # pyright: ignore[reportAttributeAccessIssue]
    return (prefix << 8) | chosen_digit, rank - preceding, bin_count


@triton.jit
def _resolve_route_row(
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    force_mask_ptr,
    query_block_offset,
    score_batch_stride,
    score_head_stride,
    score_query_stride,
    route_batch_stride,
    route_query_stride,
    route_route_stride,
    force_mask_stride,
):
    """Compute score/output row bases, head keep count, and force row pointer."""
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    score_base = (
        batch * score_batch_stride + head * score_head_stride + query_block * score_query_stride
    )
    route_head_offset = tl.load(route_head_offsets_ptr + head)
    output_base = (
        batch * route_batch_stride
        + (query_block_offset + query_block) * route_query_stride
        + route_head_offset * route_route_stride
    )
    rank = tl.load(head_keep_blocks_ptr + head)
    force_row = force_mask_ptr + (query_block_offset + query_block) * force_mask_stride
    return score_base, output_base, rank, force_row


@triton.jit
def _tiled_radix_select_pass(
    scores_ptr,
    score_base,
    sparse_key_blocks,
    prefix,
    rank,
    shift: tl.constexpr,
    selector_tile: tl.constexpr,
    force_mask_ptr,
    has_force: tl.constexpr,
):
    """Select one radix byte while streaming a score row in fixed tiles."""
    histogram = tl.zeros([RADIX_BINS], tl.int32)
    for tile_start in range(0, sparse_key_blocks, selector_tile):
        key_offsets = tile_start + tl.arange(0, selector_tile)
        valid = key_offsets < sparse_key_blocks
        scores = tl.load(scores_ptr + score_base + key_offsets, mask=valid, other=0.0)
        ordered_bits = _route_priority_bits(scores, key_offsets, valid, force_mask_ptr, has_force)
        active = valid
        if shift < 24:
            active &= (ordered_bits >> (shift + 8)) == prefix
        digits = (ordered_bits >> shift) & 0xFF
        histogram += tl.histogram(digits.to(tl.int32), RADIX_BINS, mask=active)

    return _select_radix_digit(histogram, prefix, rank)


@triton.jit
def _in_register_radix_select_pass(
    ordered_bits,
    valid,
    prefix,
    rank,
    shift: tl.constexpr,
):
    """Select one radix byte from score priorities already loaded in registers."""
    active = valid
    if shift < 24:
        active &= (ordered_bits >> (shift + 8)) == prefix
    digits = (ordered_bits >> shift) & 0xFF
    histogram = tl.histogram(digits.to(tl.int32), RADIX_BINS, mask=active)
    return _select_radix_digit(histogram, prefix, rank)


@triton.jit(do_not_specialize=RADIX_DO_NOT_SPECIALIZE)
def sparse_piper_tiled_radix_select_packed_routes_kernel(
    scores_ptr,
    routes_ptr,
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    force_mask_ptr,
    sparse_key_blocks,
    query_block_offset,
    score_batch_stride,
    score_head_stride,
    score_query_stride,
    route_batch_stride,
    route_query_stride,
    route_route_stride,
    force_mask_stride,
    selector_tile: tl.constexpr,
    has_force: tl.constexpr,
):
    """Select exact stable FP32 top-k routes with runtime row dimensions."""
    score_base, output_base, rank, force_row = _resolve_route_row(
        head_keep_blocks_ptr,
        route_head_offsets_ptr,
        force_mask_ptr,
        query_block_offset,
        score_batch_stride,
        score_head_stride,
        score_query_stride,
        route_batch_stride,
        route_query_stride,
        route_route_stride,
        force_mask_stride,
    )

    prefix = tl.full((), 0, tl.uint32)
    resolved_shift = tl.full((), 24, tl.uint32)
    prefix, rank, bin_count = _tiled_radix_select_pass(
        scores_ptr,
        score_base,
        sparse_key_blocks,
        prefix,
        rank,
        tl.constexpr(24),
        selector_tile,
        force_row,
        has_force,
    )
    if bin_count != rank:
        prefix, rank, bin_count = _tiled_radix_select_pass(
            scores_ptr,
            score_base,
            sparse_key_blocks,
            prefix,
            rank,
            tl.constexpr(16),
            selector_tile,
            force_row,
            has_force,
        )
        resolved_shift = tl.full((), 16, tl.uint32)
        if bin_count != rank:
            prefix, rank, bin_count = _tiled_radix_select_pass(
                scores_ptr,
                score_base,
                sparse_key_blocks,
                prefix,
                rank,
                tl.constexpr(8),
                selector_tile,
                force_row,
                has_force,
            )
            resolved_shift = tl.full((), 8, tl.uint32)
            if bin_count != rank:
                prefix, rank, bin_count = _tiled_radix_select_pass(
                    scores_ptr,
                    score_base,
                    sparse_key_blocks,
                    prefix,
                    rank,
                    tl.constexpr(0),
                    selector_tile,
                    force_row,
                    has_force,
                )
                resolved_shift = tl.full((), 0, tl.uint32)

    output_offset = 0
    equal_offset = 0
    for tile_start in range(0, sparse_key_blocks, selector_tile):
        key_offsets = tile_start + tl.arange(0, selector_tile)
        valid = key_offsets < sparse_key_blocks
        scores = tl.load(scores_ptr + score_base + key_offsets, mask=valid, other=0.0)
        ordered_bits = _route_priority_bits(scores, key_offsets, valid, force_row, has_force)
        shifted = ordered_bits >> resolved_shift
        if resolved_shift == 0:
            equal = valid & (shifted == prefix)
            equal_rank = equal_offset + tl.cumsum(equal.to(tl.int32), axis=0)
            selected = valid & ((shifted > prefix) | (equal & (equal_rank <= rank)))
            equal_offset += tl.sum(equal.to(tl.int32), axis=0)  # pyright: ignore[reportOperatorIssue]
        else:
            selected = valid & (shifted >= prefix)
        local_output_rank = tl.cumsum(selected.to(tl.int32), axis=0) - 1
        tl.store(
            routes_ptr + output_base + (output_offset + local_output_rank) * route_route_stride,
            key_offsets,
            mask=selected,
        )
        output_offset += tl.sum(selected.to(tl.int32), axis=0)  # pyright: ignore[reportOperatorIssue]


@triton.jit(do_not_specialize=RADIX_DO_NOT_SPECIALIZE)
def sparse_piper_single_load_radix_select_packed_routes_kernel(
    scores_ptr,
    routes_ptr,
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    force_mask_ptr,
    sparse_key_blocks,
    query_block_offset,
    score_batch_stride,
    score_head_stride,
    score_query_stride,
    route_batch_stride,
    route_query_stride,
    route_route_stride,
    force_mask_stride,
    block_k: tl.constexpr,
    has_force: tl.constexpr,
):
    """Select exact stable FP32 top-k routes from one register-resident score load."""
    score_base, output_base, rank, force_row = _resolve_route_row(
        head_keep_blocks_ptr,
        route_head_offsets_ptr,
        force_mask_ptr,
        query_block_offset,
        score_batch_stride,
        score_head_stride,
        score_query_stride,
        route_batch_stride,
        route_query_stride,
        route_route_stride,
        force_mask_stride,
    )

    key_offsets = tl.arange(0, block_k)
    valid = key_offsets < sparse_key_blocks
    scores = tl.load(scores_ptr + score_base + key_offsets, mask=valid, other=0.0)
    ordered_bits = _route_priority_bits(scores, key_offsets, valid, force_row, has_force)

    prefix = tl.full((), 0, tl.uint32)
    resolved_shift = tl.full((), 24, tl.uint32)
    prefix, rank, bin_count = _in_register_radix_select_pass(
        ordered_bits,
        valid,
        prefix,
        rank,
        tl.constexpr(24),
    )
    if bin_count != rank:
        prefix, rank, bin_count = _in_register_radix_select_pass(
            ordered_bits,
            valid,
            prefix,
            rank,
            tl.constexpr(16),
        )
        resolved_shift = tl.full((), 16, tl.uint32)
        if bin_count != rank:
            prefix, rank, bin_count = _in_register_radix_select_pass(
                ordered_bits,
                valid,
                prefix,
                rank,
                tl.constexpr(8),
            )
            resolved_shift = tl.full((), 8, tl.uint32)
            if bin_count != rank:
                prefix, rank, bin_count = _in_register_radix_select_pass(
                    ordered_bits,
                    valid,
                    prefix,
                    rank,
                    tl.constexpr(0),
                )
                resolved_shift = tl.full((), 0, tl.uint32)

    shifted = ordered_bits >> resolved_shift
    if resolved_shift == 0:
        equal = valid & (shifted == prefix)
        equal_rank = tl.cumsum(equal.to(tl.int32), axis=0)
        selected = valid & ((shifted > prefix) | (equal & (equal_rank <= rank)))
    else:
        selected = valid & (shifted >= prefix)
    local_output_rank = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    tl.store(
        routes_ptr + output_base + local_output_rank * route_route_stride,
        key_offsets,
        mask=selected,
    )

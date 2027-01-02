"""Pure Triton operand-preparation kernels for Unified K64 Piper Attention."""

# Triton JIT kernels accept compile-time constexprs outside Python type signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper import storage as piper_storage
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale

PREP_QUERY_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    "logical_sequence_length",
    "storage_sequence_length",
    "stride_qb",
    "stride_qh",
    "stride_qn",
    "heads",
    "heads_inner",
    "softmax_scale",
    "norm_eps",
    "rotary_dim",
)
PREP_KEY_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    "logical_sequence_length",
    "storage_sequence_length",
    "tile_count",
    "sparse_key_blocks",
    "global_block_offset",
    "stride_kb",
    "stride_kh",
    "stride_kn",
    "heads",
    "heads_inner",
    "norm_eps",
    "rotary_dim",
)
PREP_VALUE_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    "logical_sequence_length",
    "tile_count",
    "global_block_offset",
    "stride_vb",
    "stride_vh",
    "stride_vn",
    "heads",
    "heads_inner",
)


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
def _load_subtile(
    tensor_ptr,
    in_base,
    stride_n,
    block_start,
    local_rows,
    tile_row_offset,
    block_length,
    logical_sequence_length,
    features,
    mask_block_lengths: tl.constexpr,
):
    """Load one FP32 subtile with int64 sequence offsets; invalid rows read as zero."""
    offsets_n = block_start + local_rows
    if mask_block_lengths:
        valid_rows = (tile_row_offset + local_rows < block_length) & (
            offsets_n < logical_sequence_length
        )
    else:
        valid_rows = offsets_n < logical_sequence_length
    values = tl.load(
        tensor_ptr + in_base + offsets_n[:, None] * stride_n + features[None, :],
        mask=valid_rows[:, None],
        other=0.0,
    ).to(tl.float32)
    return values, valid_rows, offsets_n


@triton.jit
def _load_and_transform_subtile(
    tensor_ptr,
    in_base,
    stride_n,
    block_start,
    local_rows,
    tile_row_offset,
    block_length,
    logical_sequence_length,
    features,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    norm_eps,
    rotary_dim,
    head_dim: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_rope: tl.constexpr,
    partial_rope: tl.constexpr,
):
    """Load one FP32 subtile and apply optional RMSNorm and split-half RoPE."""
    vals, valid_rows, offsets_n = _load_subtile(
        tensor_ptr,
        in_base,
        stride_n,
        block_start,
        local_rows,
        tile_row_offset,
        block_length,
        logical_sequence_length,
        features,
        mask_block_lengths,
    )
    if has_norm:
        inv_head_dim: tl.constexpr = 1.0 / head_dim
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1) * inv_head_dim + norm_eps)
        vals = vals * inv_rms[:, None]
        if has_norm_weight:
            norm_w = tl.load(norm_weight_ptr + features).to(tl.float32)
            vals = vals * norm_w[None, :]
    if has_rope:
        if not partial_rope:
            # Full RoPE (rotary_dim == head_dim): split [sub_rows, D] into [sub_rows, D/2]
            # halves in registers and process lo then hi to cap peak live tiles at 2x.
            sub_rows: tl.constexpr = vals.shape[0]
            half_dim: tl.constexpr = head_dim // 2
            half_features = tl.arange(0, half_dim)
            x_lo, x_hi = tl.split(tl.permute(tl.reshape(vals, (sub_rows, 2, half_dim)), (0, 2, 1)))
            row_base = offsets_n * head_dim
            c_lo = tl.load(
                cos_ptr + row_base[:, None] + half_features[None, :],
                mask=valid_rows[:, None],
                other=1.0,
            ).to(tl.float32)
            out_lo = x_lo * c_lo
            s_lo = tl.load(
                sin_ptr + row_base[:, None] + half_features[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            out_lo = out_lo - x_hi * s_lo
            c_hi = tl.load(
                cos_ptr + row_base[:, None] + (half_dim + half_features)[None, :],
                mask=valid_rows[:, None],
                other=1.0,
            ).to(tl.float32)
            out_hi = x_hi * c_hi
            s_hi = tl.load(
                sin_ptr + row_base[:, None] + (half_dim + half_features)[None, :],
                mask=valid_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            out_hi = out_hi + x_lo * s_hi
            vals = tl.reshape(tl.permute(tl.join(out_lo, out_hi), (0, 2, 1)), (sub_rows, head_dim))
        else:
            # Partial RoPE (arbitrary even 2 <= rotary_dim < head_dim): gather paired features
            # inside the subtile so rotary_dim stays a runtime scalar without compile explosion.
            sub_rows: tl.constexpr = vals.shape[0]
            half_rotary = rotary_dim // 2
            in_lo = features < half_rotary
            in_rotary = features < rotary_dim
            paired_features = tl.where(
                in_lo,
                features + half_rotary,
                tl.where(in_rotary, features - half_rotary, features),
            )
            paired_vals = tl.gather(
                vals,
                tl.broadcast_to(paired_features[None, :], (sub_rows, head_dim)),
                axis=1,
            )
            rope_mask = valid_rows[:, None] & in_rotary[None, :]
            row_base = offsets_n * rotary_dim
            cos = tl.load(
                cos_ptr + row_base[:, None] + features[None, :],
                mask=rope_mask,
                other=1.0,
            ).to(tl.float32)
            vals = tl.where(in_rotary[None, :], vals * cos, vals)
            sin = tl.load(
                sin_ptr + row_base[:, None] + features[None, :],
                mask=rope_mask,
                other=0.0,
            ).to(tl.float32)
            rotated = tl.where(in_lo[None, :], -paired_vals, paired_vals)
            vals = tl.where(in_rotary[None, :], vals + rotated * sin, vals)
    if has_norm or has_rope:
        # Re-mask invalid/padded rows to exact +0.0 before summaries, raw_sum, and Hadamard.
        vals = tl.where(valid_rows[:, None], vals, 0.0)
    return vals, valid_rows, offsets_n


@triton.jit
def _quantize_value_rows(vals, valid_rows, mean_fp32, mean_floor):
    """Center and per-token INT8-quantize V rows around ``mean_fp32``."""
    centered = tl.where(valid_rows[:, None], vals - mean_fp32[None, :], 0.0)
    v_scale = tl.maximum(
        piper_int8_scale(tl.max(tl.abs(centered), axis=1)),
        mean_floor,
    )
    quantized = round_to_int8(centered / v_scale[:, None], symmetric=tl.constexpr(True))
    return quantized, v_scale * piper_storage.P_UINT8_RANGE


@triton.jit(do_not_specialize=PREP_QUERY_DO_NOT_SPECIALIZE)
def piper_prepare_query_kernel(
    query_ptr,
    query_int8_ptr,
    query_scale_ptr,
    query_summary_ptr,
    block_lengths_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    logical_sequence_length,
    storage_sequence_length,
    stride_qb,
    stride_qh,
    stride_qn,
    heads,
    heads_inner,
    softmax_scale,
    norm_eps,
    rotary_dim,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    tile_rows: tl.constexpr,
    emit_summaries: tl.constexpr = False,
    mean_pool_summary: tl.constexpr = False,
    mask_block_lengths: tl.constexpr = False,
    has_norm: tl.constexpr = False,
    has_norm_weight: tl.constexpr = False,
    has_rope: tl.constexpr = False,
    partial_rope: tl.constexpr = False,
):
    """Per-token quantize Q with optional RMSNorm, RoPE, signed Hadamard, and summaries."""
    tl.static_assert((not emit_summaries) or (block_m == tile_rows))
    tl.static_assert(tile_rows % block_m == 0)

    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    tile = tl.where(heads_inner != 0, pid1, pid0)
    head = tl.where(heads_inner != 0, pid0, pid1)
    batch = tl.program_id(2)
    head_block = batch.to(tl.int64) * heads + head.to(tl.int64)
    in_base = batch.to(tl.int64) * stride_qb + head.to(tl.int64) * stride_qh
    out_base = head_block * storage_sequence_length * head_dim
    scale_base = head_block * storage_sequence_length
    features = tl.arange(0, head_dim)
    query_block = (tile * block_m) // tile_rows
    tile_row_base = (tile * block_m) % tile_rows
    block_length = tile_rows
    if mask_block_lengths:
        block_length = tl.load(block_lengths_ptr + query_block)
    scale_factor = softmax_scale * piper_storage.LOG2_E

    sub_rows: tl.constexpr = (
        tl.constexpr(2)
        if (head_dim == 256 and has_norm and has_rope and query_ptr.dtype.element_ty == tl.float32)
        else (
            tl.constexpr(4)
            if (
                head_dim == 256
                and has_rope
                and (partial_rope or cos_ptr.dtype.element_ty == tl.float32)
            )
            else (
                tl.constexpr(8)
                if (
                    (partial_rope and head_dim == 128)
                    or ((has_norm or has_rope) and head_dim == 256)
                )
                else (
                    tl.constexpr(16)
                    if (partial_rope or (head_dim == 256 and block_m > 16))
                    else (tl.constexpr(32) if (head_dim == 128 and block_m > 32) else block_m)
                )
            )
        )
    )
    num_subs: tl.constexpr = block_m // sub_rows
    sub_idx = tl.arange(0, sub_rows)
    tile_start = (tile * block_m).to(tl.int64)
    summary_offsets = (
        head_block * (storage_sequence_length // tile_rows) + query_block
    ) * head_dim + features
    summary_sum = tl.zeros((head_dim,), dtype=tl.float32)
    valid_total = tl.zeros((), dtype=tl.float32)
    summary_max = tl.full((head_dim,), -float("inf"), dtype=tl.float32)
    summary_min = tl.full((head_dim,), float("inf"), dtype=tl.float32)
    # Use a runtime loop (not static_range) so D=256 4x16 subtiling does not unroll and spill.
    for s in range(num_subs):
        vals, valid_rows, offsets_n = _load_and_transform_subtile(
            query_ptr,
            in_base,
            stride_qn,
            tile_start,
            s * sub_rows + sub_idx,
            tile_row_base,
            block_length,
            logical_sequence_length,
            features,
            norm_weight_ptr,
            cos_ptr,
            sin_ptr,
            norm_eps,
            rotary_dim,
            head_dim,
            mask_block_lengths,
            has_norm,
            has_norm_weight,
            has_rope,
            partial_rope,
        )
        if emit_summaries:
            if mean_pool_summary:
                cur_sum = tl.sum(vals, axis=0)
                cur_valid = tl.sum(valid_rows.to(tl.float32), axis=0)
                if num_subs == 1:
                    # Store summaries before Hadamard so sm80 D=64 keeps 0 B register spills.
                    tl.store(
                        query_summary_ptr + summary_offsets,
                        cur_sum / tl.maximum(cur_valid, 1.0),
                    )
                else:
                    summary_sum += cur_sum
                    valid_total += cur_valid
            else:
                cur_max = tl.max(tl.where(valid_rows[:, None], vals, -float("inf")), axis=0)
                cur_min = tl.min(tl.where(valid_rows[:, None], vals, float("inf")), axis=0)
                if num_subs == 1:
                    # Store summaries before Hadamard so sm80 D=64 keeps 0 B register spills.
                    tl.store(query_summary_ptr + summary_offsets, cur_max + cur_min)
                else:
                    summary_max = tl.maximum(summary_max, cur_max)
                    summary_min = tl.minimum(summary_min, cur_min)
        rot = piper_storage.rotate_signed_hadamard_heads(vals, head_dim)
        raw_scale = piper_int8_scale(tl.max(tl.abs(rot), axis=1))
        quantized = round_to_int8(rot / raw_scale[:, None], symmetric=tl.constexpr(True))
        stored_scale = tl.where(valid_rows, raw_scale * scale_factor, 0.0)
        tl.store(
            query_int8_ptr + out_base + offsets_n[:, None] * head_dim + features[None, :],
            quantized,
        )
        tl.store(query_scale_ptr + scale_base + offsets_n, stored_scale)
    if emit_summaries and num_subs > 1:
        summary = (
            summary_sum / tl.maximum(valid_total, 1.0)
            if mean_pool_summary
            else summary_max + summary_min
        )
        tl.store(query_summary_ptr + summary_offsets, summary)


@triton.jit(do_not_specialize=PREP_KEY_DO_NOT_SPECIALIZE)
def piper_prepare_key_kernel(
    key_ptr,
    key_int8_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    key_summary_ptr,
    key_aux_ptr,
    block_lengths_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    logical_sequence_length,
    storage_sequence_length,
    tile_count,
    sparse_key_blocks,
    global_block_offset,
    stride_kb,
    stride_kh,
    stride_kn,
    heads,
    heads_inner,
    norm_eps,
    rotary_dim,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    emit_summaries: tl.constexpr = False,
    mean_pool_summary: tl.constexpr = False,
    mask_block_lengths: tl.constexpr = False,
    has_norm: tl.constexpr = False,
    has_norm_weight: tl.constexpr = False,
    has_rope: tl.constexpr = False,
    partial_rope: tl.constexpr = False,
):
    """K64-mean-center and per-token quantize K with optional RMSNorm, RoPE, and summaries."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    key_block_i32 = tl.where(heads_inner != 0, pid1, pid0)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    head_block = batch * heads + head
    in_base = batch * stride_kb + head * stride_kh
    block_start = key_block_i32.to(tl.int64) * block_n
    out_block_i32 = global_block_offset + key_block_i32
    offsets_d = tl.arange(0, head_dim)
    block_length = block_n
    if mask_block_lengths:
        block_length = tl.load(block_lengths_ptr + out_block_i32)

    use_two_pass: tl.constexpr = (
        (head_dim >= 128)
        or partial_rope
        or (
            head_dim == 64
            and (
                (has_norm and key_ptr.dtype.element_ty == tl.float32)
                or (has_rope and cos_ptr.dtype.element_ty == tl.float32)
            )
        )
    )
    if use_two_pass:
        # Subtile K64 so D=64/128/256, FP32 RoPE, and partial-RoPE gather stay zero-spill across
        # SM80-SM121 even at num_warps=2. Signed Hadamard is linear and invalid rows load as zero,
        # so summing transformed rows before one Hadamard computes the exact rotated sum at half
        # the butterfly cost.
        sub_rows: tl.constexpr = (
            tl.constexpr(2)
            if (
                head_dim == 256 and has_norm and has_rope and cos_ptr.dtype.element_ty == tl.float32
            )
            else (
                tl.constexpr(4)
                if ((head_dim == 256 and has_rope) or (partial_rope and head_dim == 128))
                else (
                    tl.constexpr(8)
                    if (head_dim == 64 and has_rope and cos_ptr.dtype.element_ty == tl.float32)
                    else (
                        tl.constexpr(16)
                        if (head_dim == 256 or partial_rope or has_rope)
                        else tl.constexpr(32)
                    )
                )
            )
        )
        sub_idx = tl.arange(0, sub_rows)
        raw_sum = tl.zeros((head_dim,), dtype=tl.float32)
        valid_total = tl.zeros((), dtype=tl.float32)
        summary_max = tl.full((head_dim,), -float("inf"), dtype=tl.float32)
        summary_min = tl.full((head_dim,), float("inf"), dtype=tl.float32)
        for s in range(block_n // sub_rows):
            vals, valid_rows, _offsets_n = _load_and_transform_subtile(
                key_ptr,
                in_base,
                stride_kn,
                block_start,
                s * sub_rows + sub_idx,
                0,
                block_length,
                logical_sequence_length,
                offsets_d,
                norm_weight_ptr,
                cos_ptr,
                sin_ptr,
                norm_eps,
                rotary_dim,
                head_dim,
                mask_block_lengths,
                has_norm,
                has_norm_weight,
                has_rope,
                partial_rope,
            )
            if emit_summaries and not mean_pool_summary:  # noqa: SIM102
                if out_block_i32 < sparse_key_blocks:
                    summary_max = tl.maximum(
                        summary_max,
                        tl.max(tl.where(valid_rows[:, None], vals, -float("inf")), axis=0),
                    )
                    summary_min = tl.minimum(
                        summary_min,
                        tl.min(tl.where(valid_rows[:, None], vals, float("inf")), axis=0),
                    )
            raw_sum += tl.sum(vals, axis=0)
            valid_total += tl.sum(valid_rows.to(tl.float32), axis=0)

        out_block = out_block_i32.to(tl.int64)
        if emit_summaries:  # noqa: SIM102
            if out_block_i32 < sparse_key_blocks:
                summary_offsets = (
                    head_block * sparse_key_blocks + out_block
                ) * head_dim + offsets_d
                if mean_pool_summary:
                    tl.store(
                        key_summary_ptr + summary_offsets,
                        raw_sum / tl.maximum(valid_total, 1.0),
                    )
                else:
                    tl.store(key_summary_ptr + summary_offsets, summary_max)
                    tl.store(key_aux_ptr + summary_offsets, summary_min)

        rotated_sum = tl.reshape(
            piper_storage.rotate_signed_hadamard_heads(
                tl.reshape(raw_sum, (1, head_dim)), head_dim
            ),
            (head_dim,),
        )
        rotated_center = rotated_sum / tl.maximum(valid_total, 1.0)
        center_0, center_1, center_scale_0, center_scale_1 = (
            piper_storage.encode_residual_int8_tile(tl.reshape(rotated_center, (1, 1, head_dim)))
        )
        _store_key_center_tile(
            key_center_ptr,
            key_center_scale_ptr,
            head_block * tile_count + out_block,
            center_0,
            center_1,
            center_scale_0,
            center_scale_1,
            offsets_d,
            head_dim,
        )

        out_row_offset = global_block_offset.to(tl.int64) * block_n
        for s in range(block_n // sub_rows):
            vals, valid_rows, offsets_n = _load_and_transform_subtile(
                key_ptr,
                in_base,
                stride_kn,
                block_start,
                s * sub_rows + sub_idx,
                0,
                block_length,
                logical_sequence_length,
                offsets_d,
                norm_weight_ptr,
                cos_ptr,
                sin_ptr,
                norm_eps,
                rotary_dim,
                head_dim,
                mask_block_lengths,
                has_norm,
                has_norm_weight,
                has_rope,
                partial_rope,
            )
            rot = piper_storage.rotate_signed_hadamard_heads(vals, head_dim)
            centered = tl.where(valid_rows[:, None], rot - rotated_center[None, :], 0.0)
            key_scale = piper_int8_scale(tl.max(tl.abs(centered), axis=1))
            quantized = round_to_int8(centered / key_scale[:, None], symmetric=tl.constexpr(True))
            out_rows = out_row_offset + offsets_n
            tl.store(
                key_int8_ptr
                + head_block * storage_sequence_length * head_dim
                + out_rows[:, None] * head_dim
                + offsets_d[None, :],
                quantized,
            )
            tl.store(
                key_scale_ptr + head_block * storage_sequence_length + out_rows,
                key_scale,
            )
        return

    values, valid_rows, offsets_n = _load_and_transform_subtile(
        key_ptr,
        in_base,
        stride_kn,
        block_start,
        tl.arange(0, block_n),
        0,
        block_length,
        logical_sequence_length,
        offsets_d,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        norm_eps,
        rotary_dim,
        head_dim,
        mask_block_lengths,
        has_norm,
        has_norm_weight,
        has_rope,
        partial_rope,
    )
    out_block = out_block_i32.to(tl.int64)
    if emit_summaries:  # noqa: SIM102 - keep constexpr guard outer so LLVM strips prefix branch
        # Only the sparse prefix needs routing summaries; the dense suffix still
        # needs quantization, but every query attends to it without routing.
        if out_block_i32 < sparse_key_blocks:
            summary_offsets = (head_block * sparse_key_blocks + out_block) * head_dim + offsets_d
            if mean_pool_summary:
                valid_count = tl.maximum(tl.sum(valid_rows.to(tl.float32), axis=0), 1.0)
                tl.store(key_summary_ptr + summary_offsets, tl.sum(values, axis=0) / valid_count)
            else:
                summary_max = tl.max(tl.where(valid_rows[:, None], values, -float("inf")), axis=0)
                summary_min = tl.min(tl.where(valid_rows[:, None], values, float("inf")), axis=0)
                tl.store(key_summary_ptr + summary_offsets, summary_max)
                tl.store(key_aux_ptr + summary_offsets, summary_min)
    # Store quantized rows and scales before encoding the 1-D center so the full 2-D tile dies
    # before center_0/1 live ranges start (keeps D=64 num_warps=2 zero-spill on SM80-SM121).
    rot = piper_storage.rotate_signed_hadamard_heads(values, head_dim)
    valid_count = tl.maximum(tl.sum(valid_rows.to(tl.float32), axis=0), 1.0)
    rotated_center = tl.sum(tl.where(valid_rows[:, None], rot, 0.0), axis=0) / valid_count
    centered = tl.where(valid_rows[:, None], rot - rotated_center[None, :], 0.0)
    key_scale = piper_int8_scale(tl.max(tl.abs(centered), axis=1))
    quantized = round_to_int8(centered / key_scale[:, None], symmetric=tl.constexpr(True))
    out_rows = global_block_offset.to(tl.int64) * block_n + offsets_n
    tl.store(
        key_int8_ptr
        + head_block * storage_sequence_length * head_dim
        + out_rows[:, None] * head_dim
        + offsets_d[None, :],
        quantized,
    )
    tl.store(
        key_scale_ptr + head_block * storage_sequence_length + out_rows,
        key_scale,
    )
    center_0, center_1, center_scale_0, center_scale_1 = piper_storage.encode_residual_int8_tile(
        tl.reshape(rotated_center, (1, 1, head_dim))
    )
    _store_key_center_tile(
        key_center_ptr,
        key_center_scale_ptr,
        head_block * tile_count + out_block,
        center_0,
        center_1,
        center_scale_0,
        center_scale_1,
        offsets_d,
        head_dim,
    )


@triton.jit(do_not_specialize=PREP_VALUE_DO_NOT_SPECIALIZE)
def piper_prepare_value_kernel(
    value_ptr,
    value_mean_ptr,
    value_scale_ptr,
    output_ptr,
    block_lengths_ptr,
    logical_sequence_length,
    tile_count,
    global_block_offset,
    stride_vb,
    stride_vh,
    stride_vn,
    heads,
    heads_inner,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    mask_block_lengths: tl.constexpr = False,
):
    """Per-K64 tile-center and per-token quantize V into 5-D ``[B,H,T,D,64]`` INT8 storage."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    key_block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    batch_head = batch * heads + head
    total_tiles = tile_count.to(tl.int64)
    out_block = global_block_offset.to(tl.int64) + key_block
    out_row_offset = global_block_offset.to(tl.int64) * block_n
    storage_sequence_length = total_tiles * block_n
    in_base = batch * stride_vb + head * stride_vh
    block_start = key_block * block_n
    block_length = block_n
    if mask_block_lengths:
        block_length = tl.load(block_lengths_ptr + out_block)
    offsets_d = tl.arange(0, head_dim)
    tile_out_base = output_ptr + (batch_head * total_tiles + out_block) * head_dim * block_n

    if head_dim == 256:
        # Subtile K64 in 4x16 rows so D=256 stays zero-spill in registers.
        sub_rows: tl.constexpr = tl.constexpr(16)
        sub_idx = tl.arange(0, sub_rows)
        value_sum = tl.zeros((head_dim,), dtype=tl.float32)
        valid_total = tl.zeros((), dtype=tl.float32)
        for s in range(block_n // sub_rows):
            vals, valid_rows, _offsets_n = _load_subtile(
                value_ptr,
                in_base,
                stride_vn,
                block_start,
                s * sub_rows + sub_idx,
                0,
                block_length,
                logical_sequence_length,
                offsets_d,
                mask_block_lengths,
            )
            value_sum += tl.sum(vals, axis=0)
            valid_total += tl.sum(valid_rows.to(tl.float32), axis=0)
        mean_bf16 = (value_sum / tl.maximum(valid_total, 1.0)).to(tl.bfloat16)
        tl.store(
            value_mean_ptr + (batch_head * total_tiles + out_block) * head_dim + offsets_d,
            mean_bf16,
        )
        mean_fp32 = mean_bf16.to(tl.float32)
        mean_floor = tl.max(tl.abs(mean_fp32), axis=0) * piper_storage.VALUE_MEAN_SCALE_FLOOR
        for s in range(block_n // sub_rows):
            rows = s * sub_rows + sub_idx
            vals, valid_rows, offsets_n = _load_subtile(
                value_ptr,
                in_base,
                stride_vn,
                block_start,
                rows,
                0,
                block_length,
                logical_sequence_length,
                offsets_d,
                mask_block_lengths,
            )
            quantized, v_scale_out = _quantize_value_rows(vals, valid_rows, mean_fp32, mean_floor)
            tl.store(
                value_scale_ptr + batch_head * storage_sequence_length + out_row_offset + offsets_n,
                v_scale_out,
            )
            tl.store(
                tile_out_base + offsets_d[:, None] * block_n + rows[None, :], tl.trans(quantized)
            )
        return

    rows = tl.arange(0, block_n)
    value, valid_rows, offsets_n = _load_subtile(
        value_ptr,
        in_base,
        stride_vn,
        block_start,
        rows,
        0,
        block_length,
        logical_sequence_length,
        offsets_d,
        mask_block_lengths,
    )
    valid_count = tl.maximum(tl.sum(valid_rows.to(tl.float32), axis=0), 1.0)
    value_mean = (tl.sum(value, axis=0) / valid_count).to(tl.bfloat16)
    tl.store(
        value_mean_ptr + (batch_head * total_tiles + out_block) * head_dim + offsets_d,
        value_mean,
    )
    mean_fp32 = value_mean.to(tl.float32)
    mean_floor = tl.max(tl.abs(mean_fp32), axis=0) * piper_storage.VALUE_MEAN_SCALE_FLOOR
    quantized, v_scale_out = _quantize_value_rows(value, valid_rows, mean_fp32, mean_floor)
    tl.store(
        value_scale_ptr + batch_head * storage_sequence_length + out_row_offset + offsets_n,
        v_scale_out,
    )
    tl.store(tile_out_base + offsets_d[:, None] * block_n + rows[None, :], tl.trans(quantized))


__all__ = [
    "PREP_KEY_DO_NOT_SPECIALIZE",
    "PREP_QUERY_DO_NOT_SPECIALIZE",
    "PREP_VALUE_DO_NOT_SPECIALIZE",
    "piper_prepare_key_kernel",
    "piper_prepare_query_kernel",
    "piper_prepare_value_kernel",
]

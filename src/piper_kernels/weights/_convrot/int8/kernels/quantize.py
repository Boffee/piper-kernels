"""Pure Triton ConvRot INT8 rotation and rowwise quantization kernels."""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and its
# launcher accepts compile-time options outside its Python signature.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._input_activations.kernels import apply_unary_activation, swiglu
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels._triton.warp32 import convrot_quantize_row_warp32
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups


@triton.jit
def _load_activated_rotated_chunk(
    input_ptr,
    input_row_offset,
    row_width,
    chunk_start,
    chunk_offsets,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    input_softcap=1.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    has_softcap: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
):
    """Load, optionally activate, and rotate one group-aligned row slice."""
    offsets = chunk_start + chunk_offsets
    mask = offsets < row_width
    if activation_fn == "swiglu":
        first = tl.load(
            input_ptr + input_row_offset + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        second = tl.load(
            input_ptr + input_row_offset + row_width + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        values = first if up_first else second
        gate = second if up_first else first
    else:
        values = tl.load(
            input_ptr + input_row_offset + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        gate = values

    if activation_fn == "swiglu":
        values = swiglu(
            values,
            gate,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )
    else:
        values = apply_unary_activation(
            values,
            activation_fn,
            accelerator_backend,
            input_softcap=input_softcap,
            has_softcap=has_softcap,
        )

    return rotate_hadamard_groups(
        values,
        chunk_size,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )


@triton.jit
def _load_activated_rot_chunk(
    x_ptr,
    input_row_offset,
    aligned_width,
    chunk_idx: tl.constexpr,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    input_softcap,
    is_clamped: tl.constexpr,
    has_affine: tl.constexpr,
    has_softcap: tl.constexpr,
):
    chunk_offsets = tl.arange(0, chunk_size)
    return _load_activated_rotated_chunk(
        x_ptr,
        input_row_offset,
        aligned_width,
        chunk_idx * chunk_size,
        chunk_offsets,
        chunk_size,
        group_size,
        activation_fn,
        accelerator_backend,
        up_first,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        input_softcap,
        is_clamped,
        has_affine,
        has_softcap,
        True,
    )


@triton.jit
def _store_quantized_chunk(
    q_ptr,
    output_row_offset,
    aligned_width,
    chunk_idx: tl.constexpr,
    chunk_size: tl.constexpr,
    values,
    scale,
):
    offsets = chunk_idx * chunk_size + tl.arange(0, chunk_size)
    tl.store(
        q_ptr + output_row_offset + offsets,
        round_to_int8(values.to(tl.float32) / scale),
        mask=offsets < aligned_width,
    )


@triton.jit
def _quant_activated_chunks_rec(
    x_ptr,
    q_ptr,
    input_row_offset,
    output_row_offset,
    aligned_width,
    row_max,
    chunk_idx: tl.constexpr,
    num_chunks: tl.constexpr,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    input_softcap,
    is_clamped: tl.constexpr,
    has_affine: tl.constexpr,
    has_softcap: tl.constexpr,
):
    rot = _load_activated_rot_chunk(
        x_ptr,
        input_row_offset,
        aligned_width,
        chunk_idx,
        chunk_size,
        group_size,
        activation_fn,
        accelerator_backend,
        up_first,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        input_softcap,
        is_clamped,
        has_affine,
        has_softcap,
    )
    row_max = tl.maximum(row_max, tl.max(tl.abs(rot), axis=0))
    if chunk_idx + 1 < num_chunks:
        scale = _quant_activated_chunks_rec(
            x_ptr,
            q_ptr,
            input_row_offset,
            output_row_offset,
            aligned_width,
            row_max,
            chunk_idx + 1,
            num_chunks,
            chunk_size,
            group_size,
            activation_fn,
            accelerator_backend,
            up_first,
            gate_bound,
            up_bound,
            gate_alpha,
            up_bias,
            input_softcap,
            is_clamped,
            has_affine,
            has_softcap,
        )
    else:
        scale = tl.maximum(
            int8_scale_from_max(row_max, accelerator_backend == "hip"),
            1e-30,
        )
    _store_quantized_chunk(
        q_ptr,
        output_row_offset,
        aligned_width,
        chunk_idx,
        chunk_size,
        rot,
        scale,
    )
    return scale


@triton.jit(
    do_not_specialize=["gate_bound", "up_bound", "gate_alpha", "up_bias", "input_softcap", "rows"]
)
def convrot_int8_rotate_quantize_rows_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    row_width,
    chunk_size: tl.constexpr,
    num_chunks: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    static_scale_ptr=None,
    up_first: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    input_softcap=1.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    has_softcap: tl.constexpr = False,
    rows=None,
    pdl_launch_dependents: tl.constexpr = False,
):
    """Rotate and quantize one row across ``1..8`` register chunks (0 B rotation SMEM/LDS).

    Plain rows delegate directly to :func:`convrot_quantize_row_warp32`; activated
    rows fuse ``gelu`` / ``gelu_tanh`` / ``relu2`` / ``swiglu`` with the same per-stage ``0.5`` H4
    normalization and single-pass register accumulation. Precondition: launched
    with ``num_warps == chunk_size // 256``, ``chunk_size`` a power of two in
    ``[256, 4096]``, ``1 <= num_chunks <= 8``, and ``group_size in (16, 64, 256)``
    on NVIDIA SM80+ or AMD RDNA4.
    """
    gdc_launch_dependents(pdl_launch_dependents, 8)
    row = tl.program_id(0)
    if rows is not None:  # noqa: SIM102 - keep constexpr guard outer so None emits zero branch
        if row >= rows:
            return
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    row_i64 = row.to(tl.int64)
    if activation_fn is None:
        convrot_quantize_row_warp32(
            x_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row_i64,
            aligned_width,
            aligned_width.to(tl.int64),
            1,
            group_size=group_size,
            block_size=chunk_size,
            num_chunks=num_chunks,
            has_static_scale=static_scale_ptr is not None,
            k_contiguous=True,
            accelerator_backend=accelerator_backend,
        )
        return

    input_row_width = aligned_width * (2 if activation_fn == "swiglu" else 1)
    input_row_offset = row_i64 * input_row_width
    output_row_offset = row_i64 * aligned_width
    if static_scale_ptr is not None:
        scale = tl.load(static_scale_ptr).to(tl.float32)
        for chunk_idx in tl.static_range(0, num_chunks):  # pyright: ignore[reportGeneralTypeIssues]
            rot = _load_activated_rot_chunk(
                x_ptr,
                input_row_offset,
                aligned_width,
                chunk_idx,
                chunk_size,
                group_size,
                activation_fn,
                accelerator_backend,
                up_first,
                gate_bound,
                up_bound,
                gate_alpha,
                up_bias,
                input_softcap,
                is_clamped,
                has_affine,
                has_softcap,
            )
            _store_quantized_chunk(
                q_ptr,
                output_row_offset,
                aligned_width,
                chunk_idx,
                chunk_size,
                rot,
                scale,
            )
        tl.store(scale_ptr + row_i64, scale)
        return

    scale = _quant_activated_chunks_rec(
        x_ptr,
        q_ptr,
        input_row_offset,
        output_row_offset,
        aligned_width,
        tl.full((), 0.0, dtype=tl.float32),
        0,
        num_chunks,
        chunk_size,
        group_size,
        activation_fn,
        accelerator_backend,
        up_first,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        input_softcap,
        is_clamped,
        has_affine,
        has_softcap,
    )
    tl.store(scale_ptr + row_i64, scale)


@triton.jit
def convrot_int8_reduce_row_scales_kernel(
    maxima_ptr,
    scale_ptr,
    tiles_per_row,
    block_size: tl.constexpr,
    reciprocal_scale: tl.constexpr,
):
    """Reduce tile maxima to the weight's single scale per row."""
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, block_size)
    maxima = tl.load(maxima_ptr + row * tiles_per_row + offsets, offsets < tiles_per_row, 0.0)
    scale = tl.maximum(int8_scale_from_max(tl.max(maxima, axis=0), reciprocal_scale), 1e-30)
    tl.store(scale_ptr + row, scale)


@triton.jit
def convrot_int8_quantize_rows_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    row_width,
    block_size: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
    static_scale_ptr=None,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    offsets = tl.arange(0, block_size)
    mask = offsets < row_width
    row_offset = row_i64 * row_width
    values = tl.load(x_ptr + row_offset + offsets, mask=mask, other=0.0)
    if static_scale_ptr is None:
        scale = tl.maximum(
            int8_scale_from_max(tl.max(tl.abs(values).to(tl.float32), axis=0), reciprocal_scale),
            1e-30,
        )
    else:
        scale = tl.load(static_scale_ptr)
    quantized = round_to_int8(values.to(tl.float32) / scale)
    tl.store(q_ptr + row_offset + offsets, quantized, mask=mask)
    tl.store(scale_ptr + row_i64, scale)


@triton.jit(
    do_not_specialize=[
        "rows",
        "num_tiles",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
        "input_softcap",
    ]
)
def convrot_int8_rotate_quantize_split_k_kernel(
    x_ptr,
    rot_out_ptr,
    partial_amax_ptr,
    q_out_ptr,
    scale_out_ptr,
    static_scale_ptr,
    rows,
    row_width,
    num_tiles,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    has_static_scale: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    input_softcap=1.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    has_softcap: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
):
    """Rotate one wide-K tile in parallel; quantize directly if static, else emit tile amax."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if row >= rows or tile >= num_tiles:
        return
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    width_i64 = aligned_width.to(tl.int64)
    input_row_offset = row * (width_i64 * (2 if activation_fn == "swiglu" else 1))
    chunk_start = tile * block_k
    chunk_offsets = tl.arange(0, block_k)
    values = _load_activated_rotated_chunk(
        x_ptr,
        input_row_offset,
        aligned_width,
        chunk_start,
        chunk_offsets,
        block_k,
        group_size,
        activation_fn,
        accelerator_backend,
        up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        input_softcap=input_softcap,
        is_clamped=is_clamped,
        has_affine=has_affine,
        has_softcap=has_softcap,
        use_warp32=use_warp32,
    )
    offsets = chunk_start + chunk_offsets
    valid = offsets < aligned_width
    out_offset = row * width_i64 + offsets.to(tl.int64)
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
        quantized = round_to_int8(values.to(tl.float32) / scale)
        tl.store(q_out_ptr + out_offset, quantized, mask=valid)
        if tile == 0:
            tl.store(scale_out_ptr + row, scale)
    else:
        tl.store(rot_out_ptr + out_offset, values, mask=valid)
        tl.store(
            partial_amax_ptr + row * num_tiles.to(tl.int64) + tile.to(tl.int64),
            tl.max(tl.abs(values), axis=0),
        )


@triton.jit(do_not_specialize=["rows", "num_tiles"])
def convrot_int8_quantize_split_k_rows_kernel(
    rot_ptr,
    partial_amax_ptr,
    q_out_ptr,
    scale_out_ptr,
    rows,
    row_width,
    num_tiles,
    block_k: tl.constexpr,
    reduce_block: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Reduce split-K tile amaxes to per-row scales and quantize rotated FP32 tiles."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if row >= rows or tile >= num_tiles:
        return
    amax_base = row * num_tiles.to(tl.int64)
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    for t_base in range(0, num_tiles, reduce_block):
        t_offs = t_base + tl.arange(0, reduce_block)
        t_valid = t_offs < num_tiles
        vals_max = tl.load(
            partial_amax_ptr + amax_base + t_offs.to(tl.int64), mask=t_valid, other=0.0
        )
        row_amax = tl.maximum(row_amax, tl.max(vals_max, axis=0))
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    row_scale = tl.maximum(
        int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
        1e-30,
    )
    if tile == 0:
        tl.store(scale_out_ptr + row, row_scale)
    width_i64 = row_width.to(tl.int64)
    offsets = tile * block_k + tl.arange(0, block_k)
    valid = offsets < row_width
    elem_offset = row * width_i64 + offsets.to(tl.int64)
    values = tl.load(rot_ptr + elem_offset, mask=valid, other=0.0)
    quantized = round_to_int8(values.to(tl.float32) / row_scale)
    tl.store(q_out_ptr + elem_offset, quantized, mask=valid)


@triton.jit(
    do_not_specialize=["rows", "gate_bound", "up_bound", "gate_alpha", "up_bias", "input_softcap"]
)
def convrot_int8_rotate_quantize_streaming_rows_kernel(
    x_ptr,
    q_out_ptr,
    scale_out_ptr,
    rows,
    row_width,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    input_softcap=1.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    has_softcap: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
):
    """Stream wide rows across K-tiles twice per CTA without intermediate FP32 storage."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    width_i64 = aligned_width.to(tl.int64)
    input_row_offset = row * (width_i64 * (2 if activation_fn == "swiglu" else 1))
    out_row_offset = row * width_i64
    chunk_offsets = tl.arange(0, block_k)

    row_amax = tl.full((), 0.0, dtype=tl.float32)
    for chunk_start in range(0, aligned_width, block_k):
        values = _load_activated_rotated_chunk(
            x_ptr,
            input_row_offset,
            aligned_width,
            chunk_start,
            chunk_offsets,
            block_k,
            group_size,
            activation_fn,
            accelerator_backend,
            up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
            is_clamped=is_clamped,
            has_affine=has_affine,
            has_softcap=has_softcap,
            use_warp32=use_warp32,
        )
        row_amax = tl.maximum(row_amax, tl.max(tl.abs(values), axis=0))

    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    row_scale = tl.maximum(
        int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
        1e-30,
    )
    tl.store(scale_out_ptr + row, row_scale)

    for chunk_start in range(0, aligned_width, block_k):
        values = _load_activated_rotated_chunk(
            x_ptr,
            input_row_offset,
            aligned_width,
            chunk_start,
            chunk_offsets,
            block_k,
            group_size,
            activation_fn,
            accelerator_backend,
            up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
            is_clamped=is_clamped,
            has_affine=has_affine,
            has_softcap=has_softcap,
            use_warp32=use_warp32,
        )
        offsets = chunk_start + chunk_offsets
        valid = offsets < aligned_width
        quantized = round_to_int8(values.to(tl.float32) / row_scale)
        tl.store(q_out_ptr + out_row_offset + offsets.to(tl.int64), quantized, mask=valid)


__all__ = [
    "convrot_int8_quantize_rows_kernel",
    "convrot_int8_quantize_split_k_rows_kernel",
    "convrot_int8_reduce_row_scales_kernel",
    "convrot_int8_rotate_quantize_rows_kernel",
    "convrot_int8_rotate_quantize_split_k_kernel",
    "convrot_int8_rotate_quantize_streaming_rows_kernel",
]

"""Pure Triton ConvRot Hadamard rotation kernels and activated row loaders.

The portable contract is in ``_rotation``. ConvRot weight updates and
activation preparation share these primitives.
"""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._input_activations.kernels import apply_unary_activation, swiglu
from piper_kernels._triton.primitives import (
    arrive_last_cta,
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels._triton.warp32 import rotate_hadamard_warp32


@triton.jit
def rotate_hadamard_stage(
    values,
    block_size: tl.constexpr,
    stride: tl.constexpr,
    normalize: tl.constexpr = False,
):
    """Apply one H4 factor with eight additions per independent quartet."""
    if normalize:
        values = values * 0.5
    outer: tl.constexpr = block_size // (4 * stride)
    grouped = tl.reshape(values, (outer, 4, stride))
    quartets = tl.permute(grouped, (0, 2, 1))
    paired = tl.reshape(quartets, (outer, stride, 2, 2))
    ac, bd = tl.split(paired)
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    p = a + b
    q = a - b
    r = c + d
    s = c - d
    y0 = p + s
    y1 = p - s
    y2 = q + r
    y3 = r - q
    y02 = tl.join(y0, y2)
    y13 = tl.join(y1, y3)
    transformed = tl.reshape(tl.join(y02, y13), (outer, stride, 4))
    transformed = tl.permute(transformed, (0, 2, 1))
    return tl.reshape(transformed, (block_size,))


@triton.jit
def rotate_hadamard_groups(
    values,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
    normalize: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "",
):
    """Apply every H4 factor within independent ConvRot groups."""
    if use_warp32:
        return rotate_hadamard_warp32(
            values, block_size, group_size, normalize, accelerator_backend
        )
    values = rotate_hadamard_stage(values, block_size, tl.constexpr(1), normalize)
    values = rotate_hadamard_stage(values, block_size, tl.constexpr(4), normalize)
    if group_size >= 64:
        values = rotate_hadamard_stage(values, block_size, tl.constexpr(16), normalize)
    if group_size >= 256:
        values = rotate_hadamard_stage(values, block_size, tl.constexpr(64), normalize)
    return values


@triton.jit
def load_activated_rotated_chunk(
    input_ptr,
    input_row_offset,
    row_width,
    chunk_start,
    chunk_offsets,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    inverse_sqrt_group: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    normalize_per_stage: tl.constexpr = False,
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

    values = rotate_hadamard_groups(
        values,
        chunk_size,
        group_size,
        normalize=normalize_per_stage,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    if not normalize_per_stage:
        values *= inverse_sqrt_group
    return values


@triton.jit(
    do_not_specialize=[
        "row_width",
        "rows_per_slot",
        "tiles_per_row",
        "q_slot_stride",
        "s_slot_stride",
    ]
)
def convrot_dequantize_groups_kernel(
    qdata_ptr,
    scale_ptr,
    output_ptr,
    row_width: tl.int64,
    rows_per_slot: tl.int64,
    tiles_per_row: tl.int64,
    q_slot_stride: tl.int64,
    s_slot_stride: tl.int64,
    tile_cols: tl.constexpr,
    group_size: tl.constexpr,
    spatial_size: tl.constexpr,
):
    """Dequantize and inverse-rotate 2-D, 3-D (including strided slabs), or 5-D ConvRot INT8."""
    tile_id = tl.program_id(0).to(tl.int64)
    tile_in_row = tile_id % tiles_per_row
    flat_row = tile_id // tiles_per_row
    col_base = tile_in_row * tile_cols
    offsets = tl.arange(0, tile_cols).to(tl.int64)

    if spatial_size == 1:
        slot = flat_row // rows_per_slot
        row_in_slot = flat_row - slot * rows_per_slot
        q_row_off = slot * q_slot_stride + row_in_slot * row_width
        s_off = slot * s_slot_stride + row_in_slot
        out_ptrs = output_ptr + flat_row * row_width + col_base + offsets
    else:
        out_ch = flat_row // spatial_size
        spatial_idx = flat_row - out_ch * spatial_size
        q_row_off = flat_row * row_width
        s_off = out_ch
        out_ptrs = (
            output_ptr + (out_ch * row_width + col_base + offsets) * spatial_size + spatial_idx
        )

    q_vals = tl.load(qdata_ptr + q_row_off + col_base + offsets).to(tl.float32)
    scale_val = tl.load(scale_ptr + s_off).to(tl.float32)
    values = rotate_hadamard_groups(q_vals * scale_val, tile_cols, group_size, normalize=True)
    tl.store(out_ptrs, values.to(output_ptr.dtype.element_ty))


@triton.jit
def convrot_rotate_groups_kernel(
    input_ptr,
    output_ptr,
    row_width,
    groups_per_row,
    group_size: tl.constexpr,
):
    group_id = tl.program_id(0)
    row = group_id // groups_per_row
    group = group_id % groups_per_row
    offsets = tl.arange(0, group_size)
    row_offset = row.to(tl.int64) * row_width
    pointers = input_ptr + row_offset + group * group_size + offsets
    values = tl.load(pointers).to(tl.float32)
    values = rotate_hadamard_groups(values, group_size, group_size, normalize=True)
    tl.store(output_ptr + row_offset + group * group_size + offsets, values)


@triton.jit
def _quantize_convrot_stride64_token(
    rot_buf_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    num_groups,
    num_groups_pad: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr,
    cache_mod: tl.constexpr = "",
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for one token (D=128, gs=256)."""
    g_idx = tl.arange(0, num_groups_pad)
    g_valid = g_idx < num_groups
    i64 = tl.arange(0, 64)
    gb = (tok * num_groups + g_idx[:, None].to(tl.int64)) * 256 + i64[None, :]
    mask = g_valid[:, None]
    a = tl.load(rot_buf_ptr + gb + 0, mask=mask, other=0.0, cache_modifier=cache_mod)
    b_v = tl.load(rot_buf_ptr + gb + 64, mask=mask, other=0.0, cache_modifier=cache_mod)
    c = tl.load(rot_buf_ptr + gb + 128, mask=mask, other=0.0, cache_modifier=cache_mod)
    dv = tl.load(rot_buf_ptr + gb + 192, mask=mask, other=0.0, cache_modifier=cache_mod)
    p = a + b_v
    qv = a - b_v
    r = c + dv
    sv = c - dv
    y0 = (p + sv) * 0.5
    y1 = (p - sv) * 0.5
    y2 = (qv + r) * 0.5
    y3 = (r - qv) * 0.5
    if has_static_scale:
        scale = tl.load(static_scale_ptr).to(tl.float32)
    else:
        m01 = tl.maximum(tl.abs(y0), tl.abs(y1))
        m23 = tl.maximum(tl.abs(y2), tl.abs(y3))
        amax = tl.max(tl.where(mask, tl.maximum(m01, m23), 0.0))
        scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    qb = qdata_ptr + gb
    tl.store(qb + 0, round_to_int8(y0 / safe_scale), mask=mask)
    tl.store(qb + 64, round_to_int8(y1 / safe_scale), mask=mask)
    tl.store(qb + 128, round_to_int8(y2 / safe_scale), mask=mask)
    tl.store(qb + 192, round_to_int8(y3 / safe_scale), mask=mask)
    tl.store(scale_ptr + tok, scale)


@triton.jit
def _quantize_convrot_token_last_cta(
    rot_buf_ptr,
    grp_amax_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    num_q_heads,
    head_dim: tl.constexpr,
    num_heads_pad: tl.constexpr,
    needs_stride64: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr = "cuda",
):
    """Quantize one token's L2-coherent rotated heads to INT8 inside the last finishing CTA."""
    recip_scale: tl.constexpr = accelerator_backend == "hip"
    if needs_stride64:
        num_groups_pad: tl.constexpr = 1 if num_heads_pad < 2 else (num_heads_pad // 2)
        _quantize_convrot_stride64_token(
            rot_buf_ptr,
            static_scale_ptr,
            qdata_ptr,
            scale_ptr,
            tok,
            num_q_heads // 2,
            num_groups_pad,
            has_static_scale,
            recip_scale,
            ".cg",
        )
    else:
        q_blk: tl.constexpr = 4096 if accelerator_backend == "hip" else 1024
        h_idx = tl.arange(0, num_heads_pad)
        amax = tl.max(
            tl.load(
                grp_amax_ptr + tok * num_q_heads + h_idx,
                mask=h_idx < num_q_heads,
                other=0.0,
                cache_modifier=".cg",
            ),
            axis=0,
        )
        scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        in_feats = num_q_heads * head_dim
        tok_base = tok * in_feats.to(tl.int64)
        q_chunk = tl.arange(0, q_blk)
        for off0 in range(0, in_feats, q_blk):
            col = off0 + q_chunk
            in_col = col < in_feats
            vals = tl.load(
                rot_buf_ptr + tok_base + col.to(tl.int64),
                mask=in_col,
                other=0.0,
                cache_modifier=".cg",
            )
            tl.store(
                qdata_ptr + tok_base + col.to(tl.int64),
                round_to_int8(vals / safe_scale),
                mask=in_col,
            )
        tl.store(scale_ptr + tok, scale)


@triton.jit
def convrot_store_head_epilogue(
    out_final,
    pid,
    tok,
    hq,
    d,
    final_out_ptr,
    scale_ptr,
    rot_buf_ptr,
    grp_amax_ptr,
    done_cnt_ptr,
    static_scale_ptr,
    num_q_heads,
    head_dim: tl.constexpr,
    num_heads_pad: tl.constexpr,
    convrot_h4_groups: tl.constexpr,
    needs_stride64: tl.constexpr,
    has_static_scale: tl.constexpr,
    use_last_cta_quant: tl.constexpr,
    accelerator_backend: tl.constexpr = "cuda",
):
    """Store one head vector directly or apply fused ConvRot H4 + INT8 head epilogue."""
    if convrot_h4_groups > 0:
        # Callers at head_dim=256 on HIP are audited for 1:1 32-lane wave layout
        # (assert_warp32_lane_layout) in their offline compile suites.
        use_w32_h4: tl.constexpr = (
            accelerator_backend == "hip"
            and head_dim == 256
            and (
                convrot_h4_groups == 16  # noqa: PLR1714 - Triton constexpr avoids set membership
                or convrot_h4_groups == 64
                or convrot_h4_groups == 256
            )
        )
        out_final = rotate_hadamard_groups(
            out_final,
            head_dim,
            convrot_h4_groups,
            normalize=True,
            use_warp32=use_w32_h4,
            accelerator_backend=accelerator_backend,
        )
        if has_static_scale and (not needs_stride64):
            scale = tl.load(static_scale_ptr).to(tl.float32)
            safe_scale = tl.where(scale > 0.0, scale, 1.0)
            tl.store(
                final_out_ptr + pid * head_dim + d,
                round_to_int8(out_final / safe_scale),
            )
            if hq == 0:
                tl.store(scale_ptr + tok, scale)
        elif use_last_cta_quant:
            tl.store(rot_buf_ptr + pid * head_dim + d, out_final, cache_modifier=".cg")
            if not needs_stride64:
                tl.store(
                    grp_amax_ptr + pid,
                    tl.max(tl.abs(out_final), axis=0),
                    cache_modifier=".cg",
                )
            if arrive_last_cta(
                done_cnt_ptr + tok, num_q_heads, accelerator_backend, reset_on_last=True
            ):
                _quantize_convrot_token_last_cta(
                    rot_buf_ptr,
                    grp_amax_ptr,
                    static_scale_ptr,
                    final_out_ptr,
                    scale_ptr,
                    tok,
                    num_q_heads,
                    head_dim,
                    num_heads_pad,
                    needs_stride64,
                    has_static_scale,
                    accelerator_backend,
                )
        else:
            tl.store(rot_buf_ptr + pid * head_dim + d, out_final)
            if not needs_stride64:
                tl.store(grp_amax_ptr + pid, tl.max(tl.abs(out_final), axis=0))
    else:
        tl.store(final_out_ptr + pid * head_dim + d, out_final.to(final_out_ptr.dtype.element_ty))


@triton.jit
def convrot_quantize_head_groups_kernel(
    rot_buf_ptr,  # [total_tokens, Hq, D] fp32 (already ConvRot H4-rotated)
    grp_amax_ptr,  # [total_tokens, Hq] fp32 (per-head absmax)
    qdata_ptr,  # [total_tokens, Hq * D] int8
    scale_ptr,  # [total_tokens] fp32
    num_q_heads,
    num_heads_pad: tl.constexpr,
    head_dim: tl.constexpr,
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
):
    """Parallel 1-CTA/head dynamic INT8 quantization from L2-hot rotated FP32 and per-head amax."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    gdc_wait(pdl_wait)
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // num_q_heads
    hq = pid % num_q_heads
    h_idx = tl.arange(0, num_heads_pad)
    amax = tl.max(
        tl.load(grp_amax_ptr + tok * num_q_heads + h_idx, mask=h_idx < num_q_heads, other=0.0),
        axis=0,
    )
    scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    d = tl.arange(0, head_dim)
    vals = tl.load(rot_buf_ptr + pid * head_dim + d)
    tl.store(qdata_ptr + pid * head_dim + d, round_to_int8(vals / safe_scale))
    if hq == 0:
        tl.store(scale_ptr + tok, scale)


@triton.jit
def convrot_quantize_head_stride64_kernel(
    rot_buf_ptr,  # [total_tokens, num_groups * 256] fp32 (H4(64) per 128-elem head)
    static_scale_ptr,
    qdata_ptr,  # [total_tokens, num_groups * 256] int8
    scale_ptr,  # [total_tokens] fp32
    num_groups,
    num_groups_pad: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for D=128, group_size=256."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    gdc_wait(pdl_wait)
    _quantize_convrot_stride64_token(
        rot_buf_ptr,
        static_scale_ptr,
        qdata_ptr,
        scale_ptr,
        tl.program_id(0).to(tl.int64),
        num_groups,
        num_groups_pad,
        has_static_scale,
        recip_scale,
        "",
    )


__all__ = [
    "convrot_dequantize_groups_kernel",
    "convrot_quantize_head_groups_kernel",
    "convrot_quantize_head_stride64_kernel",
    "convrot_rotate_groups_kernel",
    "convrot_store_head_epilogue",
    "load_activated_rotated_chunk",
    "rotate_hadamard_groups",
    "rotate_hadamard_stage",
]

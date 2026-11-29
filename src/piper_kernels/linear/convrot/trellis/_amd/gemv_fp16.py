"""RDNA4 fused FP16x2 (0x6400 + v_dot2_f32_f16) continuous A16 GEMV for ConvRot Trellis."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import device_sm_count
from piper_kernels.trellis._layout import (
    CODE_OFFSET,
    WRAP_GUARD_BYTES,
    TrellisLayout,
)
from piper_kernels.trellis.triton import (
    compute_row_offsets,
    decode_ue4m4,
    le_step_bits_4,
    splitk_tile_bounds,
)
from piper_kernels.weights.convrot.triton import rotate_hadamard_groups, rotate_input

from .isa import (
    decode_fp16x2_pairs_packed32,
    decode_fp16x2_pairs_wide,
    dot2_f32_f16,
    dot2_f32_f16_zero,
    triton_align16_u32,
)
from .policy import Rdna4Fp16GemvSchedule, select_fp16_gemv_schedule

_FP16_BIAS_OFFSET = tl.constexpr(-(1024.0 + CODE_OFFSET))
_WRAP_GUARD = tl.constexpr(WRAP_GUARD_BYTES)


@triton.jit
def _pow2_scale_from_amax(amax):
    """Return an exact power-of-two FP32 scale pair so ``vals * inv_scale`` fits FP16."""
    amax_u = amax.to(tl.uint32, bitcast=True)
    exp = (amax_u >> 23) & 0xFF
    is_zero = amax == 0.0
    is_nonfinite = exp == 255
    clamped_exp = tl.maximum(tl.minimum(exp, 253), 1)
    scale = (clamped_exp << 23).to(tl.float32, bitcast=True)
    inv_scale = ((254 - clamped_exp) << 23).to(tl.float32, bitcast=True)
    scale = tl.where(is_zero, 0.0, tl.where(is_nonfinite, 1.0, scale))
    inv_scale = tl.where(is_zero, 0.0, tl.where(is_nonfinite, 1.0, inv_scale))
    return scale, inv_scale


@triton.jit
def rotate_pack_fp16_blocks_kernel(
    input_ptr,
    x_f16_ptr,
    x_meta_ptr,
    row_width,
    blocks_per_row,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
):
    """Rotate power-of-2 ConvRot blocks directly into normalized FP16 plus offset/scale pairs."""
    pid = tl.program_id(0)
    row = pid // blocks_per_row
    blk = pid % blocks_per_row
    offs = tl.arange(0, block_size)
    base = row.to(tl.int64) * row_width + blk * block_size
    vals = tl.load(input_ptr + base + offs).to(tl.float32)
    vals = rotate_hadamard_groups(vals, block_size, group_size, normalize=True)
    amax = tl.max(tl.abs(vals), axis=0)
    bscale, inv_bscale = _pow2_scale_from_amax(amax)
    v_f16 = (vals * inv_bscale).to(tl.float16)
    tl.store(x_f16_ptr + base + offs, v_f16)
    bsum = tl.sum(v_f16.to(tl.float32), axis=0) * _FP16_BIAS_OFFSET
    meta_off = (row.to(tl.int64) * blocks_per_row + blk) * 2
    tl.store(x_meta_ptr + meta_off, bsum)
    tl.store(x_meta_ptr + meta_off + 1, bscale)


@triton.jit
def pack_rotated_fp16_blocks_kernel(
    rot_ptr,
    x_f16_ptr,
    x_meta_ptr,
    row_width,
    blocks_per_row,
    block_size,
    tile_steps: tl.constexpr,
):
    """Normalize pre-rotated FP32 activation blocks into FP16 plus offset/scale pairs."""
    pid = tl.program_id(0)
    row = pid // blocks_per_row
    blk = pid % blocks_per_row
    offs = tl.arange(0, tile_steps)
    mask = offs < block_size
    base = row.to(tl.int64) * row_width + blk * block_size
    vals = tl.load(rot_ptr + base + offs, mask=mask, other=0.0)
    amax = tl.max(tl.abs(vals), axis=0)
    bscale, inv_bscale = _pow2_scale_from_amax(amax)
    v_f16 = (vals * inv_bscale).to(tl.float16)
    tl.store(x_f16_ptr + base + offs, v_f16, mask=mask)
    bsum = tl.sum(tl.where(mask, v_f16.to(tl.float32), 0.0), axis=0) * _FP16_BIAS_OFFSET
    meta_off = (row.to(tl.int64) * blocks_per_row + blk) * 2
    tl.store(x_meta_ptr + meta_off, bsum)
    tl.store(x_meta_ptr + meta_off + 1, bscale)


@triton.jit
def _decode_fp16_row_block(
    bs_u32_ptr,
    bscale_u8_ptr,
    row_blk,
    row_w,
    b,
    words_per_block,
    bitstreams_words,
    rel0,
    d1,
    d2,
    d3,
    rel1,
    rel2,
    rel3,
    g_valid,
    non_empty,
    exact_pow2: tl.constexpr,
    variable_rows: tl.constexpr,
    needs_w2: tl.constexpr,
):
    """Decode one Trellis block into packed ``fp16x2`` pairs and UE4M4 multiplier."""
    idx = row_w + b * words_per_block
    if exact_pow2 and not variable_rows:
        w0 = tl.load(bs_u32_ptr + idx, eviction_policy="evict_first")
        w1 = tl.load(bs_u32_ptr + idx + 1, eviction_policy="evict_first")
    elif not variable_rows:
        w0 = tl.load(bs_u32_ptr + idx, mask=g_valid, other=0, eviction_policy="evict_first")
        w1 = tl.load(bs_u32_ptr + idx + 1, mask=g_valid, other=0, eviction_policy="evict_first")
    else:
        valid_base = g_valid & non_empty if not exact_pow2 else non_empty
        w0 = tl.load(
            bs_u32_ptr + idx,
            mask=valid_base & (idx < bitstreams_words),
            other=0,
            eviction_policy="evict_first",
        )
        w1 = tl.load(
            bs_u32_ptr + idx + 1,
            mask=valid_base & ((idx + 1) < bitstreams_words),
            other=0,
            eviction_policy="evict_first",
        )
    sc_u8 = tl.load(
        bscale_u8_ptr + row_blk + b,
        mask=non_empty if variable_rows else True,
        other=0,
        eviction_policy="evict_first",
    )
    sc = decode_ue4m4(sc_u8)
    if variable_rows:
        sc = tl.where(non_empty, sc, 0.0)
    if not needs_w2:
        p01, p23 = decode_fp16x2_pairs_packed32(w0, w1, rel0, d1, d2, d3)
        return p01, p23, sc
    m_w2 = (idx + 2) < bitstreams_words
    if not exact_pow2:
        m_w2 = m_w2 & g_valid
    if variable_rows:
        m_w2 = m_w2 & non_empty
    w2 = tl.load(bs_u32_ptr + idx + 2, mask=m_w2, other=0, eviction_policy="evict_first")
    st0 = triton_align16_u32(w1, w0, rel0)
    st1 = triton_align16_u32(tl.where(rel1 < 32, w1, w2), tl.where(rel1 < 32, w0, w1), rel1 & 31)
    st2 = triton_align16_u32(tl.where(rel2 < 32, w1, w2), tl.where(rel2 < 32, w0, w1), rel2 & 31)
    st3 = triton_align16_u32(tl.where(rel3 < 32, w1, w2), tl.where(rel3 < 32, w0, w1), rel3 & 31)
    p01, p23 = decode_fp16x2_pairs_wide(st0, st1, st2, st3)
    return p01, p23, sc


@triton.jit
def _load_x_row_block(
    x_u32_ptr,
    x_meta_ptr,
    row_idx,
    b,
    blocks_per_row,
    stride_xm,
    xb_base,
    g_valid,
    exact_pow2: tl.constexpr,
):
    """Load packed ``fp16x2`` activation words and per-block ``(bsum, bscale)``."""
    offs_x = row_idx.to(tl.int64) * stride_xm + xb_base
    if exact_pow2:
        x01 = tl.load(x_u32_ptr + offs_x)
        x23 = tl.load(x_u32_ptr + offs_x + 1)
    else:
        x01 = tl.load(x_u32_ptr + offs_x, mask=g_valid, other=0)
        x23 = tl.load(x_u32_ptr + offs_x + 1, mask=g_valid, other=0)
    meta_off = (row_idx.to(tl.int64) * blocks_per_row + b) * 2
    xbs = tl.load(x_meta_ptr + meta_off)
    xsc = tl.load(x_meta_ptr + meta_off + 1)
    return x01, x23, xbs, xsc


@triton.jit
def _store_fp16_row(
    acc,
    bacc,
    out_ptr,
    rs,
    bi,
    row_idx,
    rows,
    out_features,
    pid_n,
    pid_k,
    n_valid,
    is_splitk: tl.constexpr,
):
    """Finalize one output scalar for ``(row_idx, pid_n)`` or store Split-K partial."""
    total = tl.sum(acc, axis=0) + bacc
    valid = n_valid & (row_idx < rows)
    if is_splitk:
        partial_off = (pid_k.to(tl.int64) * rows + row_idx.to(tl.int64)) * out_features + pid_n
        tl.store(out_ptr + partial_off, total, mask=valid)
    else:
        out_val = total * rs + bi
        tl.store(
            out_ptr + row_idx.to(tl.int64) * out_features + pid_n,
            out_val.to(out_ptr.dtype.element_ty),
            mask=valid,
        )


@triton.jit(
    do_not_specialize=[
        "rows",
        "out_features",
        "blocks_per_row",
        "bitstreams_words",
        "block_size",
        "step_bits",
        "num_wide_steps",
        "words_per_block",
        "split_k",
    ]
)
def trellis_fp16x2_gemv_kernel(
    x_u32_ptr,
    x_meta_ptr,
    bs_u32_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_widths_ptr,
    row_offsets_ptr,
    out_ptr,
    rows,
    out_features,
    blocks_per_row,
    bitstreams_words,
    block_size,
    step_bits,
    num_wide_steps,
    words_per_block,
    split_k,
    tile_steps: tl.constexpr,
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    variable_rows: tl.constexpr,
    is_splitk: tl.constexpr,
    has_bias: tl.constexpr,
    needs_w2: tl.constexpr,
):
    """Fused RDNA4 FP16x2 continuous A16 Split-K GEMV over 1..4 activation rows."""
    tl.static_assert((block_m >= 1) & (block_m <= 4))
    tl.static_assert((block_n == 1) | (block_n == 2))
    tl.static_assert((not variable_rows) | (block_n == 1))

    n_tiles = tl.cdiv(out_features, block_n)
    pid_mn = tl.program_id(0)
    pid_n = (pid_mn % n_tiles) * block_n
    pid_m = pid_mn // n_tiles
    pid_k = tl.program_id(1)
    n0_in = pid_n < out_features

    num_groups: tl.constexpr = tile_steps // 4
    g = tl.arange(0, num_groups)
    first_step = g * 4
    denom = tile_steps if exact_pow2 else block_size

    if variable_rows:
        width = tl.load(row_widths_ptr + pid_n, mask=n0_in, other=0).to(tl.int32)
        row_off_words = tl.load(row_offsets_ptr + pid_n, mask=n0_in, other=0).to(tl.int64) >> 2
        eff_words = width >> 2
        eff_code_bits = tl.maximum(width - _WRAP_GUARD, 0) * 8
        eff_step_bits = eff_code_bits // denom
        eff_wide_steps = eff_code_bits - eff_step_bits * denom
        non_empty0 = n0_in & (width > _WRAP_GUARD)
    else:
        row_off_words = tl.full((), 0, tl.int64)
        eff_words = words_per_block
        eff_step_bits = step_bits
        eff_wide_steps = num_wide_steps
        non_empty0 = n0_in

    sb0, sb1, sb2, sb3 = le_step_bits_4(
        first_step, eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    fw = sb0 >> 5
    bit_bias = -(fw << 5)
    rel0 = (sb0 + bit_bias).to(tl.uint32)
    if not needs_w2:
        d1 = (sb1 - sb0).to(tl.uint32)
        d2 = (sb2 - sb0).to(tl.uint32)
        d3 = (sb3 - sb0).to(tl.uint32)
        rel1 = rel0
        rel2 = rel0
        rel3 = rel0
    else:
        d1 = rel0
        d2 = rel0
        d3 = rel0
        rel1 = (sb1 + bit_bias).to(tl.uint32)
        rel2 = (sb2 + bit_bias).to(tl.uint32)
        rel3 = (sb3 + bit_bias).to(tl.uint32)
    g_valid = first_step < block_size

    b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    row0_blk = pid_n.to(tl.int64) * blocks_per_row
    row0_w = (
        row_off_words * blocks_per_row + fw.to(tl.int64)
        if variable_rows
        else row0_blk * eff_words + fw.to(tl.int64)
    )
    if block_n == 2:
        n1_in = (pid_n + 1) < out_features
        n1 = tl.minimum(pid_n + 1, out_features - 1)
        row1_blk = n1.to(tl.int64) * blocks_per_row
        row1_w = row1_blk * eff_words + fw.to(tl.int64)
    else:
        n1_in = False
        n1 = pid_n
        row1_blk = row0_blk
        row1_w = row0_w

    half_bs = block_size >> 1
    stride_xm = blocks_per_row * half_bs
    m0 = pid_m * block_m
    m1 = tl.minimum(m0 + 1, rows - 1)
    m2 = tl.minimum(m0 + 2, rows - 1)
    m3 = tl.minimum(m0 + 3, rows - 1)

    a0_0 = tl.zeros((num_groups,), dtype=tl.float32)
    b0_0 = 0.0
    a0_1 = tl.zeros((num_groups,), dtype=tl.float32)
    b0_1 = 0.0
    a0_2 = tl.zeros((num_groups,), dtype=tl.float32)
    b0_2 = 0.0
    a0_3 = tl.zeros((num_groups,), dtype=tl.float32)
    b0_3 = 0.0
    a1_0 = tl.zeros((num_groups,), dtype=tl.float32)
    b1_0 = 0.0
    a1_1 = tl.zeros((num_groups,), dtype=tl.float32)
    b1_1 = 0.0
    a1_2 = tl.zeros((num_groups,), dtype=tl.float32)
    b1_2 = 0.0
    a1_3 = tl.zeros((num_groups,), dtype=tl.float32)
    b1_3 = 0.0
    zero_x = tl.zeros((num_groups,), dtype=tl.uint32)
    x01_1 = zero_x
    x23_1 = zero_x
    xbs_1 = 0.0
    xsc_1 = 0.0
    x01_2 = zero_x
    x23_2 = zero_x
    xbs_2 = 0.0
    xsc_2 = 0.0
    x01_3 = zero_x
    x23_3 = zero_x
    xbs_3 = 0.0
    xsc_3 = 0.0

    for b in range(b_start, b_end):
        p01_a, p23_a, sc0 = _decode_fp16_row_block(
            bs_u32_ptr, bscale_u8_ptr, row0_blk, row0_w, b, eff_words, bitstreams_words,
            rel0, d1, d2, d3, rel1, rel2, rel3, g_valid, non_empty0,
            exact_pow2, variable_rows, needs_w2,
        )  # fmt: skip
        xb_base = b * half_bs + g * 2
        x01_0, x23_0, xbs_0, xsc_0 = _load_x_row_block(
            x_u32_ptr, x_meta_ptr, m0, b, blocks_per_row, stride_xm, xb_base, g_valid, exact_pow2
        )
        e0 = sc0 * xsc_0
        a0_0 += dot2_f32_f16(p23_a, x23_0, dot2_f32_f16_zero(p01_a, x01_0)) * e0
        b0_0 += xbs_0 * e0

        if block_m >= 2:
            x01_1, x23_1, xbs_1, xsc_1 = _load_x_row_block(
                x_u32_ptr,
                x_meta_ptr,
                m1,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            e1 = sc0 * xsc_1
            a0_1 += dot2_f32_f16(p23_a, x23_1, dot2_f32_f16_zero(p01_a, x01_1)) * e1
            b0_1 += xbs_1 * e1
        if block_m >= 3:
            x01_2, x23_2, xbs_2, xsc_2 = _load_x_row_block(
                x_u32_ptr,
                x_meta_ptr,
                m2,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            e2 = sc0 * xsc_2
            a0_2 += dot2_f32_f16(p23_a, x23_2, dot2_f32_f16_zero(p01_a, x01_2)) * e2
            b0_2 += xbs_2 * e2
        if block_m >= 4:
            x01_3, x23_3, xbs_3, xsc_3 = _load_x_row_block(
                x_u32_ptr,
                x_meta_ptr,
                m3,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            e3 = sc0 * xsc_3
            a0_3 += dot2_f32_f16(p23_a, x23_3, dot2_f32_f16_zero(p01_a, x01_3)) * e3
            b0_3 += xbs_3 * e3

        if block_n == 2:
            p01_b, p23_b, sc1 = _decode_fp16_row_block(
                bs_u32_ptr, bscale_u8_ptr, row1_blk, row1_w, b, eff_words, bitstreams_words,
                rel0, d1, d2, d3, rel1, rel2, rel3, g_valid, True,
                exact_pow2, False, needs_w2,
            )  # fmt: skip
            f0 = sc1 * xsc_0
            a1_0 += dot2_f32_f16(p23_b, x23_0, dot2_f32_f16_zero(p01_b, x01_0)) * f0
            b1_0 += xbs_0 * f0
            if block_m >= 2:
                f1 = sc1 * xsc_1
                a1_1 += dot2_f32_f16(p23_b, x23_1, dot2_f32_f16_zero(p01_b, x01_1)) * f1
                b1_1 += xbs_1 * f1
            if block_m >= 3:
                f2 = sc1 * xsc_2
                a1_2 += dot2_f32_f16(p23_b, x23_2, dot2_f32_f16_zero(p01_b, x01_2)) * f2
                b1_2 += xbs_2 * f2
            if block_m >= 4:
                f3 = sc1 * xsc_3
                a1_3 += dot2_f32_f16(p23_b, x23_3, dot2_f32_f16_zero(p01_b, x01_3)) * f3
                b1_3 += xbs_3 * f3

    rs0 = 1.0 if is_splitk else tl.load(rscale_ptr + pid_n, mask=n0_in, other=0.0)
    bi0 = (
        tl.load(bias_ptr + pid_n, mask=n0_in, other=0.0).to(tl.float32)
        if (has_bias and not is_splitk)
        else 0.0
    )
    _store_fp16_row(
        a0_0, b0_0, out_ptr, rs0, bi0, m0, rows, out_features, pid_n, pid_k, n0_in, is_splitk
    )
    if block_m >= 2:
        _store_fp16_row(
            a0_1,
            b0_1,
            out_ptr,
            rs0,
            bi0,
            m0 + 1,
            rows,
            out_features,
            pid_n,
            pid_k,
            n0_in,
            is_splitk,
        )
    if block_m >= 3:
        _store_fp16_row(
            a0_2,
            b0_2,
            out_ptr,
            rs0,
            bi0,
            m0 + 2,
            rows,
            out_features,
            pid_n,
            pid_k,
            n0_in,
            is_splitk,
        )
    if block_m >= 4:
        _store_fp16_row(
            a0_3,
            b0_3,
            out_ptr,
            rs0,
            bi0,
            m0 + 3,
            rows,
            out_features,
            pid_n,
            pid_k,
            n0_in,
            is_splitk,
        )

    if block_n == 2:
        rs1 = 1.0 if is_splitk else tl.load(rscale_ptr + n1, mask=n1_in, other=0.0)
        bi1 = (
            tl.load(bias_ptr + n1, mask=n1_in, other=0.0).to(tl.float32)
            if (has_bias and not is_splitk)
            else 0.0
        )
        _store_fp16_row(
            a1_0, b1_0, out_ptr, rs1, bi1, m0, rows, out_features, n1, pid_k, n1_in, is_splitk
        )
        if block_m >= 2:
            _store_fp16_row(
                a1_1,
                b1_1,
                out_ptr,
                rs1,
                bi1,
                m0 + 1,
                rows,
                out_features,
                n1,
                pid_k,
                n1_in,
                is_splitk,
            )
        if block_m >= 3:
            _store_fp16_row(
                a1_2,
                b1_2,
                out_ptr,
                rs1,
                bi1,
                m0 + 2,
                rows,
                out_features,
                n1,
                pid_k,
                n1_in,
                is_splitk,
            )
        if block_m >= 4:
            _store_fp16_row(
                a1_3,
                b1_3,
                out_ptr,
                rs1,
                bi1,
                m0 + 3,
                rows,
                out_features,
                n1,
                pid_k,
                n1_in,
                is_splitk,
            )


def try_launch_a16_fp16(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_widths: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Launch RDNA4 FP16x2 continuous A16 GEMV when eligible; return False to fall back."""
    if (
        input_2d.ndim != 2
        or output.ndim != 2
        or input_2d.dtype not in (torch.float16, torch.bfloat16)
        or output.dtype != input_2d.dtype
        or bitstreams.dtype != torch.uint8
        or block_scales.dtype != torch.uint8
        or scale.dtype != torch.float32
        or not input_2d.is_contiguous()
        or not bitstreams.is_contiguous()
        or not block_scales.is_contiguous()
        or not scale.is_contiguous()
        or not output.is_contiguous()
        or bitstreams.data_ptr() % 4 != 0
        or bitstreams.numel() < 4
        or bitstreams.numel() % 4 != 0
    ):
        return False

    rows, in_features = input_2d.shape
    out_features, blocks_per_row = block_scales.shape
    variable_rows = row_widths is not None
    if (
        in_features != blocks_per_row * block_size
        or output.shape != (rows, out_features)
        or scale.numel() != out_features
        or (
            bias is not None
            and (
                bias.ndim != 1
                or bias.shape[0] != out_features
                or not bias.is_contiguous()
                or bias.dtype not in TRITON_FLOAT_POINTER_TYPES
            )
        )
    ):
        return False
    if row_widths is None:
        if bitstreams.ndim != 3 or bitstreams.shape[:2] != (out_features, blocks_per_row):
            return False
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[2])
        bytes_per_block = layout.bytes_per_block
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        needs_w2 = layout.block_bits > 5 * layout.block_size
    else:
        if (
            bitstreams.ndim != 1
            or row_widths.ndim != 1
            or row_widths.shape[0] != out_features
            or row_widths.dtype != torch.uint8
            or not row_widths.is_contiguous()
        ):
            return False
        bytes_per_block = 0
        step_bits = num_wide_steps = 0
        needs_w2 = True

    schedule = select_fp16_gemv_schedule(
        target,
        device_sm_count(input_2d.device),
        rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        input_dtype=input_2d.dtype,
        variable_rows=variable_rows,
    )
    if schedule is None:
        return False

    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps
    is_splitk = schedule.split_k > 1
    row_scale = scale.reshape(-1)
    x_f16 = torch.empty((rows, in_features), device=input_2d.device, dtype=torch.float16)
    x_meta = torch.empty((rows, blocks_per_row, 2), device=input_2d.device, dtype=torch.float32)
    out_target = (
        torch.empty(
            (schedule.split_k, rows, out_features),
            device=input_2d.device,
            dtype=torch.float32,
        )
        if is_splitk
        else output
    )
    grid = (
        triton.cdiv(out_features, schedule.block_n) * triton.cdiv(rows, schedule.block_m),
        schedule.split_k,
    )
    with device_context(input_2d.device):
        if exact_pow2 and block_size >= group_size:
            rotate_pack_fp16_blocks_kernel[(rows * blocks_per_row,)](
                input_2d,
                x_f16,
                x_meta,
                in_features,
                blocks_per_row,
                block_size=block_size,
                group_size=group_size,
                num_warps=4,
            )
        else:
            x_rot = torch.empty((rows, in_features), device=input_2d.device, dtype=torch.float32)
            rotate_input(input_2d, x_rot, group_size, num_warps=4)
            pack_rotated_fp16_blocks_kernel[(rows * blocks_per_row,)](
                x_rot,
                x_f16,
                x_meta,
                in_features,
                blocks_per_row,
                block_size,
                tile_steps=tile_steps,
                num_warps=4,
            )
        row_offsets = compute_row_offsets(row_widths) if row_widths is not None else None
        trellis_fp16x2_gemv_kernel[grid](
            x_f16.view(torch.uint32),
            x_meta.view(-1),
            bitstreams.view(-1).view(torch.uint32),
            block_scales,
            row_scale,
            bias,
            row_widths,
            row_offsets,
            out_target,
            rows,
            out_features,
            blocks_per_row,
            bitstreams.numel() >> 2,
            block_size,
            step_bits,
            num_wide_steps,
            bytes_per_block >> 2,
            schedule.split_k,
            tile_steps=tile_steps,
            exact_pow2=exact_pow2,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            variable_rows=variable_rows,
            is_splitk=is_splitk,
            has_bias=bias is not None,
            needs_w2=needs_w2,
            num_warps=schedule.num_warps,
        )
        if is_splitk:
            from ..triton import REDUCE_BLOCK_N, trellis_splitk_reduce_kernel  # noqa: PLC0415

            trellis_splitk_reduce_kernel[(triton.cdiv(out_features, REDUCE_BLOCK_N), rows)](
                out_target,
                row_scale,
                bias,
                output,
                rows,
                out_features,
                schedule.split_k,
                block_n=REDUCE_BLOCK_N,
                has_bias=bias is not None,
                num_warps=4,
            )
    return True


def compile_fp16_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4Fp16GemvSchedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 FP16x2 A16 GEMV kernel offline for ``target``."""
    if input_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported RDNA4 FP16 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    is_splitk = schedule.split_k > 1
    out_ty = "*fp32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    has_bias = bias_dtype is not None
    needs_w2 = True if variable_rows else (layout.block_bits > 5 * layout.block_size)
    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps

    signature: dict[str, str] = {
        "x_u32_ptr": "*u32",
        "x_meta_ptr": "*fp32",
        "bs_u32_ptr": "*u32",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        **({} if bias_dtype is None else {"bias_ptr": TRITON_FLOAT_POINTER_TYPES[bias_dtype]}),
        **({"row_widths_ptr": "*u8", "row_offsets_ptr": "*i64"} if variable_rows else {}),
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_words": "i64",
        "block_size": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "words_per_block": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({"bias_ptr": None} if bias_dtype is None else {}),
        **({} if variable_rows else {"row_widths_ptr": None, "row_offsets_ptr": None}),
        "tile_steps": tile_steps,
        "exact_pow2": exact_pow2,
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "variable_rows": variable_rows,
        "is_splitk": is_splitk,
        "has_bias": has_bias,
        "needs_w2": needs_w2,
    }
    attrs = {
        (trellis_fp16x2_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in (
            "x_u32_ptr",
            "x_meta_ptr",
            "bs_u32_ptr",
            "bscale_u8_ptr",
            "rscale_ptr",
            "out_ptr",
        )
    }
    return compile_fn(
        ASTSource(
            trellis_fp16x2_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_fp16_gemv",
    "pack_rotated_fp16_blocks_kernel",
    "rotate_pack_fp16_blocks_kernel",
    "trellis_fp16x2_gemv_kernel",
    "try_launch_a16_fp16",
]

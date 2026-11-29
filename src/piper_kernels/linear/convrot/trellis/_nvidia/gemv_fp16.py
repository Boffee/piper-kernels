"""NVIDIA SM12x Gluon ``FP16x2`` continuous A16 GEMV kernel and offline compiler."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.trellis._layout import TrellisLayout
from piper_kernels.trellis._nvidia.isa import (
    gluon_decode_ue4m4,
    gluon_subtile_meta_shfl,
    ptx_f16x2_to_f32_sum,
    ptx_fma2_f16x2_x64,
    ptx_mul_fma_f16x2_x64,
    ptx_shfl_decode_4_f16x2_fast,
    ptx_shfl_decode_4_f16x2_wide,
)

from .._policy import Fp16GemvLaunch
from .policy import NvidiaFp16GemvSchedule


@gluon.jit
def _decode_f16x2(
    w_lane,
    fw_rel,
    r0,
    a1,
    a2,
    a3,
    zero_b,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    if not needs_w2:
        return ptx_shfl_decode_4_f16x2_fast(
            w_lane,
            fw_rel[None, :] + zero_b,
            r0[None, :] + zero_b,
            a1[None, :] + zero_b,
            a2[None, :] + zero_b,
            a3[None, :] + zero_b,
            shfl_c,
        )
    return ptx_shfl_decode_4_f16x2_wide(
        w_lane,
        fw_rel[None, :] + zero_b,
        r0[None, :] + zero_b,
        a1[None, :] + zero_b,
        a2[None, :] + zero_b,
        a3[None, :] + zero_b,
        shfl_c,
    )


@gluon.jit
def _mac_subtile_start(
    w_lane,
    blk,
    fw,
    r0,
    a1,
    a2,
    a3,
    zero_b,
    zero_u64,
    x_u64_ptr,
    g_u32,
    k_u64_stride,
    sub: gl.constexpr,
    block_u64: gl.constexpr,
    k_u32: gl.constexpr,
    block_m: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    w01, w23 = _decode_f16x2(w_lane, fw, r0, a1, a2, a3, zero_b, shfl_c, needs_w2)
    x_base = blk.to(gl.int64) * block_u64 + sub * k_u32 + g_u32
    d0 = ptx_mul_fma_f16x2_x64(w01, w23, gl.load(x_u64_ptr + x_base)[None, :] + zero_u64)
    d1 = (
        ptx_mul_fma_f16x2_x64(
            w01, w23, gl.load(x_u64_ptr + k_u64_stride + x_base)[None, :] + zero_u64
        )
        if block_m >= 2
        else d0
    )
    d2 = (
        ptx_mul_fma_f16x2_x64(
            w01, w23, gl.load(x_u64_ptr + 2 * k_u64_stride + x_base)[None, :] + zero_u64
        )
        if block_m >= 3
        else d0
    )
    d3 = (
        ptx_mul_fma_f16x2_x64(
            w01, w23, gl.load(x_u64_ptr + 3 * k_u64_stride + x_base)[None, :] + zero_u64
        )
        if block_m >= 4
        else d0
    )
    return d0, d1, d2, d3


@gluon.jit
def _mac_subtile_cont(
    w_lane,
    blk,
    d0,
    d1,
    d2,
    d3,
    fw,
    r0,
    a1,
    a2,
    a3,
    zero_b,
    zero_u64,
    x_u64_ptr,
    g_u32,
    k_u64_stride,
    sub: gl.constexpr,
    block_u64: gl.constexpr,
    k_u32: gl.constexpr,
    block_m: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    w01, w23 = _decode_f16x2(w_lane, fw, r0, a1, a2, a3, zero_b, shfl_c, needs_w2)
    x_base = blk.to(gl.int64) * block_u64 + sub * k_u32 + g_u32
    d0 = ptx_fma2_f16x2_x64(w01, w23, gl.load(x_u64_ptr + x_base)[None, :] + zero_u64, d0)
    if block_m >= 2:
        d1 = ptx_fma2_f16x2_x64(
            w01, w23, gl.load(x_u64_ptr + k_u64_stride + x_base)[None, :] + zero_u64, d1
        )
    if block_m >= 3:
        d2 = ptx_fma2_f16x2_x64(
            w01, w23, gl.load(x_u64_ptr + 2 * k_u64_stride + x_base)[None, :] + zero_u64, d2
        )
    if block_m >= 4:
        d3 = ptx_fma2_f16x2_x64(
            w01, w23, gl.load(x_u64_ptr + 3 * k_u64_stride + x_base)[None, :] + zero_u64, d3
        )
    return d0, d1, d2, d3


@gluon.jit
def _accum_block(
    acc0,
    acc1,
    acc2,
    acc3,
    d0,
    d1,
    d2,
    d3,
    b_sc,
    x_scale_ptr,
    blk,
    x_sc_stride,
    block_m: gl.constexpr,
):
    xs0 = gl.load(x_scale_ptr + blk)
    acc0 += ptx_f16x2_to_f32_sum(d0) * (b_sc * xs0)
    if block_m >= 2:
        xs1 = gl.load(x_scale_ptr + x_sc_stride + blk)
        acc1 += ptx_f16x2_to_f32_sum(d1) * (b_sc * xs1)
    if block_m >= 3:
        xs2 = gl.load(x_scale_ptr + 2 * x_sc_stride + blk)
        acc2 += ptx_f16x2_to_f32_sum(d2) * (b_sc * xs2)
    if block_m >= 4:
        xs3 = gl.load(x_scale_ptr + 3 * x_sc_stride + blk)
        acc3 += ptx_f16x2_to_f32_sum(d3) * (b_sc * xs3)
    return acc0, acc1, acc2, acc3


@gluon.jit
def _loop_one_subtile(
    acc0,
    acc1,
    acc2,
    acc3,
    bs_u32_ptr,
    b_scale_ptr,
    x_u64_ptr,
    x_scale_ptr,
    row_bscale_base,
    zero_bs_col,
    words_per_block,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_u64,
    k_u64_stride,
    x_sc_stride,
    b_start,
    b_end,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    block_u64: gl.constexpr,
    k_u32: gl.constexpr,
    block_m: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = gluon_subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    blk0_idx = (row_bscale_base + b_start)[:, None]
    blk0_wb = blk0_idx * words_per_block
    b_sc = gluon_decode_ue4m4(gl.load(b_scale_ptr + blk0_idx + zero_bs_col))
    w_cur = gl.load(bs_u32_ptr + blk0_wb + off0[None, :], eviction_policy="evict_first")

    for blk in range(b_start, b_end - 1):
        nxt_idx = (row_bscale_base + (blk + 1))[:, None]
        nxt_wb = nxt_idx * words_per_block
        b_sc_nxt_u8 = gl.load(b_scale_ptr + nxt_idx + zero_bs_col)
        w_nxt = gl.load(bs_u32_ptr + nxt_wb + off0[None, :], eviction_policy="evict_first")
        d0, d1, d2, d3 = _mac_subtile_start(
            w_cur,
            blk,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            zero_b,
            zero_u64,
            x_u64_ptr,
            g_u32,
            k_u64_stride,
            0,
            block_u64,
            k_u32,
            block_m,
            shfl_c,
            needs_w2,
        )
        acc0, acc1, acc2, acc3 = _accum_block(
            acc0, acc1, acc2, acc3, d0, d1, d2, d3, b_sc, x_scale_ptr, blk, x_sc_stride, block_m
        )
        w_cur = w_nxt
        b_sc = gluon_decode_ue4m4(b_sc_nxt_u8)

    last_blk = b_end - 1
    d0, d1, d2, d3 = _mac_subtile_start(
        w_cur,
        last_blk,
        fw0,
        r0_0,
        a1_0,
        a2_0,
        a3_0,
        zero_b,
        zero_u64,
        x_u64_ptr,
        g_u32,
        k_u64_stride,
        0,
        block_u64,
        k_u32,
        block_m,
        shfl_c,
        needs_w2,
    )
    return _accum_block(
        acc0, acc1, acc2, acc3, d0, d1, d2, d3, b_sc, x_scale_ptr, last_blk, x_sc_stride, block_m
    )


@gluon.jit
def _loop_two_subtiles(
    acc0,
    acc1,
    acc2,
    acc3,
    bs_u32_ptr,
    b_scale_ptr,
    x_u64_ptr,
    x_scale_ptr,
    row_bscale_base,
    zero_bs_col,
    words_per_block,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_u64,
    k_u64_stride,
    x_sc_stride,
    b_start,
    b_end,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    block_u64: gl.constexpr,
    k_u32: gl.constexpr,
    block_m: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = gluon_subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    off1, fw1, r0_1, a1_1, a2_1, a3_1 = gluon_subtile_meta_shfl(
        1,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    blk0_idx = (row_bscale_base + b_start)[:, None]
    blk0_wb = blk0_idx * words_per_block
    b_sc = gluon_decode_ue4m4(gl.load(b_scale_ptr + blk0_idx + zero_bs_col))
    w0_cur = gl.load(bs_u32_ptr + blk0_wb + off0[None, :], eviction_policy="evict_first")
    w1_cur = gl.load(bs_u32_ptr + blk0_wb + off1[None, :], eviction_policy="evict_first")

    for blk in range(b_start, b_end - 1):
        nxt_idx = (row_bscale_base + (blk + 1))[:, None]
        nxt_wb = nxt_idx * words_per_block
        w0_nxt = gl.load(bs_u32_ptr + nxt_wb + off0[None, :], eviction_policy="evict_first")
        d0, d1, d2, d3 = _mac_subtile_start(
            w0_cur,
            blk,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            zero_b,
            zero_u64,
            x_u64_ptr,
            g_u32,
            k_u64_stride,
            0,
            block_u64,
            k_u32,
            block_m,
            shfl_c,
            needs_w2,
        )
        w0_cur = w0_nxt
        b_sc_nxt_u8 = gl.load(b_scale_ptr + nxt_idx + zero_bs_col)
        w1_nxt = gl.load(bs_u32_ptr + nxt_wb + off1[None, :], eviction_policy="evict_first")
        d0, d1, d2, d3 = _mac_subtile_cont(
            w1_cur,
            blk,
            d0,
            d1,
            d2,
            d3,
            fw1,
            r0_1,
            a1_1,
            a2_1,
            a3_1,
            zero_b,
            zero_u64,
            x_u64_ptr,
            g_u32,
            k_u64_stride,
            1,
            block_u64,
            k_u32,
            block_m,
            shfl_c,
            needs_w2,
        )
        acc0, acc1, acc2, acc3 = _accum_block(
            acc0, acc1, acc2, acc3, d0, d1, d2, d3, b_sc, x_scale_ptr, blk, x_sc_stride, block_m
        )
        w1_cur = w1_nxt
        b_sc = gluon_decode_ue4m4(b_sc_nxt_u8)

    last_blk = b_end - 1
    d0, d1, d2, d3 = _mac_subtile_start(
        w0_cur,
        last_blk,
        fw0,
        r0_0,
        a1_0,
        a2_0,
        a3_0,
        zero_b,
        zero_u64,
        x_u64_ptr,
        g_u32,
        k_u64_stride,
        0,
        block_u64,
        k_u32,
        block_m,
        shfl_c,
        needs_w2,
    )
    d0, d1, d2, d3 = _mac_subtile_cont(
        w1_cur,
        last_blk,
        d0,
        d1,
        d2,
        d3,
        fw1,
        r0_1,
        a1_1,
        a2_1,
        a3_1,
        zero_b,
        zero_u64,
        x_u64_ptr,
        g_u32,
        k_u64_stride,
        1,
        block_u64,
        k_u32,
        block_m,
        shfl_c,
        needs_w2,
    )
    return _accum_block(
        acc0, acc1, acc2, acc3, d0, d1, d2, d3, b_sc, x_scale_ptr, last_blk, x_sc_stride, block_m
    )


@gluon.jit
def _accum_chunk_row(
    acc,
    w01,
    w23,
    b_sc,
    x_u64_ptr,
    x_scale_ptr,
    x_row_off,
    xs_row_off,
    x_mask,
    zero_u64,
    has_mask: gl.constexpr,
    xs_is_1d: gl.constexpr,
):
    if has_mask:
        x_val = gl.load(x_u64_ptr + x_row_off, mask=x_mask, other=0)[None, :] + zero_u64
        xs_raw = gl.load(x_scale_ptr + xs_row_off, mask=x_mask, other=0.0)
    else:
        x_val = gl.load(x_u64_ptr + x_row_off)[None, :] + zero_u64
        xs_raw = gl.load(x_scale_ptr + xs_row_off)
    xs = xs_raw[None, :] if xs_is_1d else xs_raw
    return acc + ptx_f16x2_to_f32_sum(ptx_mul_fma_f16x2_x64(w01, w23, x_val)) * (b_sc * xs)


@gluon.jit
def _mac_and_accum_chunk(
    acc0,
    acc1,
    acc2,
    acc3,
    w_lane,
    fw,
    r0,
    a1,
    a2,
    a3,
    b_sc,
    x_u64_ptr,
    x_scale_ptr,
    x_base_i64,
    xs_off,
    x_mask,
    zero_b,
    zero_u64,
    k_u64_stride,
    x_sc_stride,
    block_m: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
    has_mask: gl.constexpr,
    xs_is_1d: gl.constexpr,
):
    w01, w23 = _decode_f16x2(w_lane, fw, r0, a1, a2, a3, zero_b, shfl_c, needs_w2)
    acc0 = _accum_chunk_row(
        acc0,
        w01,
        w23,
        b_sc,
        x_u64_ptr,
        x_scale_ptr,
        x_base_i64,
        xs_off,
        x_mask,
        zero_u64,
        has_mask,
        xs_is_1d,
    )
    if block_m >= 2:
        acc1 = _accum_chunk_row(
            acc1,
            w01,
            w23,
            b_sc,
            x_u64_ptr,
            x_scale_ptr,
            k_u64_stride + x_base_i64,
            x_sc_stride + xs_off,
            x_mask,
            zero_u64,
            has_mask,
            xs_is_1d,
        )
    if block_m >= 3:
        acc2 = _accum_chunk_row(
            acc2,
            w01,
            w23,
            b_sc,
            x_u64_ptr,
            x_scale_ptr,
            2 * k_u64_stride + x_base_i64,
            2 * x_sc_stride + xs_off,
            x_mask,
            zero_u64,
            has_mask,
            xs_is_1d,
        )
    if block_m >= 4:
        acc3 = _accum_chunk_row(
            acc3,
            w01,
            w23,
            b_sc,
            x_u64_ptr,
            x_scale_ptr,
            3 * k_u64_stride + x_base_i64,
            3 * x_sc_stride + xs_off,
            x_mask,
            zero_u64,
            has_mask,
            xs_is_1d,
        )
    return acc0, acc1, acc2, acc3


@gluon.jit
def _loop_bs64(
    acc0,
    acc1,
    acc2,
    acc3,
    bs_u32_ptr,
    b_scale_ptr,
    x_u64_ptr,
    x_scale_ptr,
    row_bscale_base,
    words_per_block,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_u64,
    k_u64_stride,
    x_sc_stride,
    b_start,
    b_end,
    block_m: gl.constexpr,
    needs_w2: gl.constexpr,
):
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = gluon_subtile_meta_shfl(
        0,
        g_loc,
        step_bits,
        num_wide_steps,
        block_k=64,
        block_size=64,
        needs_w2=needs_w2,
    )
    pair_off = half * words_per_block + off0
    m0 = (~is_hi) | (b_start + 1 < b_end)
    xs_0 = gl.minimum(b_start + half, b_end - 1)
    b_sc = gluon_decode_ue4m4(
        gl.load(
            b_scale_ptr + row_bscale_base[:, None] + xs_0[None, :],
            mask=m0[None, :],
            other=0,
        )
    )
    w_cur = gl.load(
        bs_u32_ptr + (row_bscale_base + b_start)[:, None] * words_per_block + pair_off[None, :],
        mask=m0[None, :],
        other=0,
        eviction_policy="evict_first",
    )

    for blk in range(b_start, b_end, 2):
        lane_m = (~is_hi) | (blk + 1 < b_end)
        has_nxt = blk + 2 < b_end
        nxt_blk = gl.minimum(blk + 2, b_end - 1)
        nxt_m = has_nxt & ((~is_hi) | (blk + 3 < b_end))
        w_nxt = gl.load(
            bs_u32_ptr + (row_bscale_base + nxt_blk)[:, None] * words_per_block + pair_off[None, :],
            mask=nxt_m[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        b_sc_nxt_u8 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(nxt_blk + half, b_end - 1)[None, :],
            mask=nxt_m[None, :],
            other=0,
        )
        acc0, acc1, acc2, acc3 = _mac_and_accum_chunk(
            acc0,
            acc1,
            acc2,
            acc3,
            w_cur,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            b_sc,
            x_u64_ptr,
            x_scale_ptr,
            blk.to(gl.int64) * 16 + g_u32,
            gl.minimum(blk + half, b_end - 1),
            lane_m,
            zero_b,
            zero_u64,
            k_u64_stride,
            x_sc_stride,
            block_m,
            0x101F,
            needs_w2,
            True,
            True,
        )
        w_cur = w_nxt
        b_sc = gluon_decode_ue4m4(b_sc_nxt_u8)

    return acc0, acc1, acc2, acc3


@gluon.jit
def _loop_bs192(
    acc0,
    acc1,
    acc2,
    acc3,
    bs_u32_ptr,
    b_scale_ptr,
    x_u64_ptr,
    x_scale_ptr,
    row_bscale_base,
    zero_bs_col,
    words_per_block,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_u64,
    k_u64_stride,
    x_sc_stride,
    b_start,
    b_end,
    block_m: gl.constexpr,
    needs_w2: gl.constexpr,
):
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = gluon_subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=128,
        block_size=192,
        needs_w2=needs_w2,
    )
    o1_lo, fw1_lo, r1_lo, a11_lo, a21_lo, a31_lo = gluon_subtile_meta_shfl(
        2,
        g_loc,
        step_bits,
        num_wide_steps,
        block_k=64,
        block_size=192,
        needs_w2=needs_w2,
    )
    o1_hi, fw1_hi, r1_hi, a11_hi, a21_hi, a31_hi = gluon_subtile_meta_shfl(
        0,
        g_loc,
        step_bits,
        num_wide_steps,
        block_k=64,
        block_size=192,
        needs_w2=needs_w2,
    )
    off1 = gl.where(is_hi, words_per_block + o1_hi, o1_lo)
    fw1 = gl.where(is_hi, fw1_hi, fw1_lo)
    r0_1 = gl.where(is_hi, r1_hi, r1_lo)
    a1_1 = gl.where(is_hi, a11_hi, a11_lo)
    a2_1 = gl.where(is_hi, a21_hi, a21_lo)
    a3_1 = gl.where(is_hi, a31_hi, a31_lo)
    off2_rel, fw2, r0_2, a1_2, a2_2, a3_2 = gluon_subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=128,
        block_size=192,
        needs_w2=needs_w2,
        k_offset=64,
    )
    off2 = words_per_block + off2_rel

    b0_wb = (row_bscale_base + b_start)[:, None] * words_per_block
    has_b1_0 = b_start + 1 < b_end
    w0_cur = gl.load(bs_u32_ptr + b0_wb + off0[None, :], eviction_policy="evict_first")
    w1_cur = gl.load(
        bs_u32_ptr + b0_wb + off1[None, :],
        mask=((~is_hi) | has_b1_0)[None, :],
        other=0,
        eviction_policy="evict_first",
    )

    for blk in range(b_start, b_end, 2):
        bsc0 = gluon_decode_ue4m4(
            gl.load(b_scale_ptr + (row_bscale_base + blk)[:, None] + zero_bs_col)
        )
        acc0, acc1, acc2, acc3 = _mac_and_accum_chunk(
            acc0,
            acc1,
            acc2,
            acc3,
            w0_cur,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            bsc0,
            x_u64_ptr,
            x_scale_ptr,
            blk.to(gl.int64) * 48 + g_u32,
            blk,
            True,
            zero_b,
            zero_u64,
            k_u64_stride,
            x_sc_stride,
            block_m,
            31,
            needs_w2,
            False,
            False,
        )
        has_nxt = blk + 2 < b_end
        nxt_wb = (row_bscale_base + gl.minimum(blk + 2, b_end - 1))[:, None] * words_per_block
        w0_cur = gl.load(
            bs_u32_ptr + nxt_wb + off0[None, :],
            mask=has_nxt,
            other=0,
            eviction_policy="evict_first",
        )

        has_b1 = blk + 1 < b_end
        blk1 = gl.minimum(blk + 1, b_end - 1)
        bsc1 = gluon_decode_ue4m4(
            gl.load(
                b_scale_ptr + (row_bscale_base + blk1)[:, None] + zero_bs_col,
                mask=has_b1,
                other=0,
            )
        )
        bsc_h = gl.where(is_hi[None, :], bsc1, bsc0)
        w2 = gl.load(
            bs_u32_ptr + (row_bscale_base + blk)[:, None] * words_per_block + off2[None, :],
            mask=has_b1,
            other=0,
            eviction_policy="evict_first",
        )
        acc0, acc1, acc2, acc3 = _mac_and_accum_chunk(
            acc0,
            acc1,
            acc2,
            acc3,
            w1_cur,
            fw1,
            r0_1,
            a1_1,
            a2_1,
            a3_1,
            bsc_h,
            x_u64_ptr,
            x_scale_ptr,
            blk.to(gl.int64) * 48 + 32 + g_u32,
            gl.minimum(blk + half, b_end - 1),
            (~is_hi) | has_b1,
            zero_b,
            zero_u64,
            k_u64_stride,
            x_sc_stride,
            block_m,
            0x101F,
            needs_w2,
            True,
            True,
        )
        w1_cur = gl.load(
            bs_u32_ptr + nxt_wb + off1[None, :],
            mask=has_nxt & ((~is_hi) | (blk + 3 < b_end))[None, :],
            other=0,
            eviction_policy="evict_first",
        )

        acc0, acc1, acc2, acc3 = _mac_and_accum_chunk(
            acc0,
            acc1,
            acc2,
            acc3,
            w2,
            fw2,
            r0_2,
            a1_2,
            a2_2,
            a3_2,
            bsc1,
            x_u64_ptr,
            x_scale_ptr,
            blk.to(gl.int64) * 48 + 64 + g_u32,
            blk1,
            has_b1,
            zero_b,
            zero_u64,
            k_u64_stride,
            x_sc_stride,
            block_m,
            31,
            needs_w2,
            True,
            False,
        )

    return acc0, acc1, acc2, acc3


@gluon.jit
def _store_a16_row(
    acc_2d,
    m_idx: gl.constexpr,
    m,
    n,
    rn,
    n_mask,
    pid_k,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
):
    acc_1d = gl.sum(acc_2d, axis=1)
    if is_splitk:
        partial_base = (pid_k.to(gl.int64) * m + m_idx) * n + rn.to(gl.int64)
        gl.store(out_ptr + partial_base, acc_1d, mask=n_mask)
        return
    r_sc = gl.load(r_scale_ptr + rn, mask=n_mask, other=0.0).to(gl.float32)
    out = acc_1d * r_sc
    if has_bias:
        out = out + gl.load(bias_ptr + rn, mask=n_mask, other=0.0).to(gl.float32)
    out_row = gl.full((), m_idx, gl.int64) * n + rn.to(gl.int64)
    gl.store(out_ptr + out_row, out.to(out_ptr.dtype.element_ty), mask=n_mask)


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "split_k",
    ]
)
def trellis_fp16x2_gemv_kernel(
    x_u64_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    split_k,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    needs_w2: gl.constexpr,
    is_splitk: gl.constexpr,
):
    """Fused SM12x Gluon ``FP16x2`` continuous A16 Split-K GEMV via warp ``shfl.sync``."""
    gl.static_assert(
        (block_size == 64) | (block_size == 128) | (block_size == 192) | (block_size == 256)
    )
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 4))

    block_u64: gl.constexpr = block_size // 4
    k_u32: gl.constexpr = 32
    shfl_c: gl.constexpr = 31
    block_n: gl.constexpr = rows_per_warp * num_warps_cfg

    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))

    acc0 = gl.zeros([block_n, k_u32], gl.float32, layout=b_layout)
    acc1 = gl.zeros([block_n, k_u32], gl.float32, layout=b_layout) if block_m >= 2 else acc0
    acc2 = gl.zeros([block_n, k_u32], gl.float32, layout=b_layout) if block_m >= 3 else acc0
    acc3 = gl.zeros([block_n, k_u32], gl.float32, layout=b_layout) if block_m >= 4 else acc0

    if b_start < b_end:
        rn_safe = gl.minimum(
            pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_layout)),
            n - 1,
        )
        bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
        words_per_block = bytes_per_block >> 2
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
        zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_layout)
        zero_u64 = gl.zeros([block_n, k_u32], gl.uint64, layout=b_layout)
        zero_bs_col = gl.zeros([1, k_u32], gl.int32, layout=b_layout)
        k_u64_stride = blocks_per_row.to(gl.int64) * block_u64
        x_sc_stride = blocks_per_row.to(gl.int64)

        if block_size == 64:
            acc0, acc1, acc2, acc3 = _loop_bs64(
                acc0,
                acc1,
                acc2,
                acc3,
                bs_u32_ptr,
                b_scale_ptr,
                x_u64_ptr,
                x_scale_ptr,
                row_bscale_base,
                words_per_block,
                g_u32,
                step_bits,
                num_wide_steps,
                zero_b,
                zero_u64,
                k_u64_stride,
                x_sc_stride,
                b_start,
                b_end,
                block_m,
                needs_w2,
            )
        elif block_size == 128:
            acc0, acc1, acc2, acc3 = _loop_one_subtile(
                acc0,
                acc1,
                acc2,
                acc3,
                bs_u32_ptr,
                b_scale_ptr,
                x_u64_ptr,
                x_scale_ptr,
                row_bscale_base,
                zero_bs_col,
                words_per_block,
                g_u32,
                step_bits,
                num_wide_steps,
                zero_b,
                zero_u64,
                k_u64_stride,
                x_sc_stride,
                b_start,
                b_end,
                block_k,
                block_size,
                block_u64,
                k_u32,
                block_m,
                shfl_c,
                needs_w2,
            )
        elif block_size == 192:
            acc0, acc1, acc2, acc3 = _loop_bs192(
                acc0,
                acc1,
                acc2,
                acc3,
                bs_u32_ptr,
                b_scale_ptr,
                x_u64_ptr,
                x_scale_ptr,
                row_bscale_base,
                zero_bs_col,
                words_per_block,
                g_u32,
                step_bits,
                num_wide_steps,
                zero_b,
                zero_u64,
                k_u64_stride,
                x_sc_stride,
                b_start,
                b_end,
                block_m,
                needs_w2,
            )
        else:
            acc0, acc1, acc2, acc3 = _loop_two_subtiles(
                acc0,
                acc1,
                acc2,
                acc3,
                bs_u32_ptr,
                b_scale_ptr,
                x_u64_ptr,
                x_scale_ptr,
                row_bscale_base,
                zero_bs_col,
                words_per_block,
                g_u32,
                step_bits,
                num_wide_steps,
                zero_b,
                zero_u64,
                k_u64_stride,
                x_sc_stride,
                b_start,
                b_end,
                block_k,
                block_size,
                block_u64,
                k_u32,
                block_m,
                shfl_c,
                needs_w2,
            )

    rn = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_layout))
    n_mask = rn < n
    _store_a16_row(
        acc0, 0, m, n, rn, n_mask, pid_k, r_scale_ptr, bias_ptr, out_ptr, is_splitk, has_bias
    )
    if block_m >= 2:
        _store_a16_row(
            acc1, 1, m, n, rn, n_mask, pid_k, r_scale_ptr, bias_ptr, out_ptr, is_splitk, has_bias
        )
    if block_m >= 3:
        _store_a16_row(
            acc2, 2, m, n, rn, n_mask, pid_k, r_scale_ptr, bias_ptr, out_ptr, is_splitk, has_bias
        )
    if block_m >= 4:
        _store_a16_row(
            acc3, 3, m, n, rn, n_mask, pid_k, r_scale_ptr, bias_ptr, out_ptr, is_splitk, has_bias
        )


def launch_a16_fp16(
    x_f16: torch.Tensor,
    x_scales: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_target: torch.Tensor,
    *,
    launch: Fp16GemvLaunch,
    schedule: NvidiaFp16GemvSchedule,
) -> bool:
    """Launch SM12x Gluon ``FP16x2`` continuous A16 GEMV when aligned; return False to fall back."""
    if bitstreams.data_ptr() % 4 != 0 or x_f16.data_ptr() % 8 != 0:
        return False

    is_splitk = schedule.split_k > 1
    n_tiles = triton.cdiv(launch.out_features, schedule.block_n)
    grid = (n_tiles, schedule.split_k) if is_splitk else (n_tiles,)
    bias_arg = bias if bias is not None else out_target
    with device_context(x_f16.device):
        trellis_fp16x2_gemv_kernel[grid](
            x_f16.view(-1).view(torch.uint64),
            x_scales.view(-1),
            bitstreams,
            block_scales,
            row_scale,
            bias_arg,
            out_target,
            launch.rows,
            launch.out_features,
            launch.blocks_per_row,
            launch.bytes_per_block,
            launch.step_bits,
            launch.num_wide_steps,
            schedule.split_k,
            block_m=schedule.block_m,
            block_k=schedule.block_k,
            block_size=launch.block_size,
            rows_per_warp=schedule.rows_per_warp,
            num_warps_cfg=schedule.num_warps,
            has_bias=launch.has_bias,
            needs_w2=launch.needs_w2,
            is_splitk=is_splitk,
            num_warps=schedule.num_warps,
        )
    return True


def compile_fp16_gemv(
    target: GPUTarget,
    *,
    schedule: NvidiaFp16GemvSchedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM12x Gluon ``FP16x2`` A16 GEMV kernel offline for ``target``."""
    if input_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported SM12x FP16 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    is_splitk = schedule.split_k > 1
    out_ty = "*fp32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    needs_w2 = layout.block_bits > 5 * layout.block_size
    signature: dict[str, str] = {
        "x_u64_ptr": "*u64",
        "x_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "out_ptr": out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_k": schedule.block_k,
        "block_size": block_size,
        "rows_per_warp": schedule.rows_per_warp,
        "num_warps_cfg": schedule.num_warps,
        "has_bias": bias_dtype is not None,
        "needs_w2": needs_w2,
        "is_splitk": is_splitk,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(7)}
    return compile_fn(
        GluonASTSource(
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
    "launch_a16_fp16",
    "trellis_fp16x2_gemv_kernel",
]

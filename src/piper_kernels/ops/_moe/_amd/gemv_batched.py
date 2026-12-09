"""Multi-warp batched RDNA4 Gluon wave32 ``v_dot4_i32_i8`` Trellis v4 MoE GEMV."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    _gluon_splitk_bounds,
    gluon_decode_row_groups,
    gluon_step_bits_v2_2,
)
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8

from .._gluon_common import MAX_GRID_Y, _load_tile_lane_i32, compile_gluon_kernel
from .._routing_triton import ChunkRouting
from .policy import (
    BATCHED_SHORT_ROWS_PER_WARP,
    BATCHED_SHORT_WARPS,
    Rdna4MoeInt8GemvSchedule,
    resolve_trellis_batched_grid_n,
)

_MODE_SHORT = 0
_MODE_LDS = 1
_MODE_GENERAL = 2


# ---------------------------------------------------------------------------
# Shared RDNA4 wave32 Gluon helpers (also imported by gemv_int8.py)
# ---------------------------------------------------------------------------
@gluon.jit
def _batched_basis(nw: gl.constexpr):
    """Return shared ``(nw, 32)`` wave32 coordinates and zero tensors."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    z_i32 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((nw, 32), dtype=gl.int64, layout=acc_layout)
    z_u8 = gl.zeros((nw, 32), dtype=gl.uint8, layout=acc_layout)
    z_u64 = gl.zeros((nw, 32), dtype=gl.uint64, layout=acc_layout)
    t_1d = gl.arange(0, 32, layout=t_layout)
    w_ids = gl.arange(0, nw, layout=w_layout)
    return t_1d, t_1d[None, :] + z_i32, w_ids, w_ids[:, None] + z_i32, z_i32, z_i64, z_u8, z_u64


@gluon.jit
def _load_validated_slot_base(
    slot_offsets_ptr,
    row_offsets_ptr,
    slot,
    roff_slot_stride,
    max_slot_base,
    slot_ok,
    block_size: gl.constexpr,
):
    """Load slot bitstream base with 8B (``bs=256``) / 4B alignment and buffer bounds check."""
    slot_align_mask: gl.constexpr = 7 if block_size == 256 else 3
    sob = slot * roff_slot_stride
    raw_sb = gl.load(slot_offsets_ptr + slot).to(gl.int64)
    boff = gl.load(row_offsets_ptr + sob).to(gl.int64)
    vbase = (raw_sb >= 0) & (raw_sb <= max_slot_base) & ((raw_sb & slot_align_mask) == 0) & slot_ok
    sbase = gl.where(vbase, raw_sb, 0)
    return sob, boff, vbase, sbase


@gluon.jit
def _fence_i32(acc):
    """Zero-instruction scheduling barrier bounding VGPR live ranges across K-blocks."""
    return gl.inline_asm_elementwise(
        asm="; fence",
        constraints="=v,0",
        args=[acc],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _load_b64_evict(bs_u32, off):
    return gl.load((bs_u32 + off).to(gl.pointer_type(gl.uint64)), eviction_policy="evict_first")


@gluon.jit
def _prep_b64_row_idx(
    row_offsets_ptr, sob, row_idx, out_features, boff, sbase, vbase, bpr: gl.constexpr,
    t_2d, z_i32, z_i64,
):  # fmt: skip
    ok = row_idx < out_features
    r64 = gl.minimum(row_idx, out_features - 1).to(gl.int64)
    off_lo = gl.load(row_offsets_ptr + sob + r64).to(gl.int64)
    off_hi = gl.load(row_offsets_ptr + sob + r64 + 1).to(gl.int64)
    ne, rw, wpb, sb, loff = _prep_b64_row_2d(
        off_lo, off_hi, boff, sbase, vbase & ok, bpr, t_2d, z_i32, z_i64
    )
    return ok, r64, ne, rw, loff, wpb, wpb.to(gl.int64), sb


@gluon.jit
def _load_bscales_u32(bscale_u32_ptr, row_u32_base, bpr: gl.constexpr):
    """Bulk-load ``bpr in (4, 8, 12, 16)`` uint8 block scales as 1..4 uint32 words."""
    n_u32: gl.constexpr = bpr // 4
    w0 = gl.load(bscale_u32_ptr + row_u32_base)
    w1 = gl.load(bscale_u32_ptr + row_u32_base + 1) if n_u32 >= 2 else w0
    w2 = gl.load(bscale_u32_ptr + row_u32_base + 2) if n_u32 >= 3 else w0
    w3 = gl.load(bscale_u32_ptr + row_u32_base + 3) if n_u32 >= 4 else w0
    return w0, w1, w2, w3


@gluon.jit
def _extract_bscale_u8(w0, w1, w2, w3, kb: gl.constexpr):
    w = w0 if kb < 4 else (w1 if kb < 8 else (w2 if kb < 12 else w3))
    sh: gl.constexpr = (kb % 4) * 8
    return ((w >> sh) & 0xFF).to(gl.uint8)


@gluon.jit
def _prep_b64_row_2d(off_lo, off_hi, boff, sbase, valid_in, bpr: gl.constexpr, t_2d, z_i32, z_i64):
    """Compute clamped 2-D ``(nw, 32)`` unified ``b64`` metadata for one output row."""
    rel = off_lo - boff
    wb = (off_hi - off_lo).to(gl.int32)
    ne = valid_in & (rel >= 0) & (wb > 0)
    rw = gl.where(ne, (sbase + gl.maximum(rel, 0) * bpr) >> 2, 0)[:, None] + z_i64
    wpb = gl.where(ne, (wb >> 2).to(gl.int32), 0)[:, None] + z_i32
    sb = (gl.minimum(gl.maximum(wb, 0) * 8, 128 * 12) // 128)[:, None] + z_i32
    loff = gl.minimum(t_2d << 1, (gl.maximum(wpb - 1, 0) >> 1) << 1)
    return ne, rw, wpb, sb, loff


@gluon.jit
def _dot4_accumulate_m(
    pa, pb, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, a0, a1, a2, a3,
    two_groups: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    """Accumulate 1 or 2 packed-INT8 ``v_dot4_i32_i8`` groups across ``active_m`` token lanes."""
    a0 = gluon_dot4_i32_i8(pa, x0a, a0)
    if two_groups:
        a0 = gluon_dot4_i32_i8(pb, x0b, a0)
    if active_m >= 2:
        a1 = gluon_dot4_i32_i8(pa, x1a, a1)
        if two_groups:
            a1 = gluon_dot4_i32_i8(pb, x1b, a1)
    if active_m >= 3:
        a2 = gluon_dot4_i32_i8(pa, x2a, a2)
        if two_groups:
            a2 = gluon_dot4_i32_i8(pb, x2b, a2)
    if active_m >= 4:
        a3 = gluon_dot4_i32_i8(pa, x3a, a3)
        if two_groups:
            a3 = gluon_dot4_i32_i8(pb, x3b, a3)
    return a0, a1, a2, a3


@gluon.jit
def _decode_b64_dot4_m(
    w01, sc, x0, x1, x2, x3,
    le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
    a0, a1, a2, a3, active_m: gl.constexpr,
):  # fmt: skip
    """Decode one ``bs=256`` ``b64`` block and accumulate ``v_dot4_i32_i8`` for ``active_m``."""
    pa, pb = gluon_decode_row_groups(
        w01.to(gl.uint32), (w01 >> 32).to(gl.uint32), sc,
        le_a, lo_a, odd_a, r0_a, d1_a, d1_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b, True, False, False,
    )  # fmt: skip
    return _dot4_accumulate_m(
        pa, pb,
        x0.to(gl.uint32), (x0 >> 32).to(gl.uint32),
        x1.to(gl.uint32), (x1 >> 32).to(gl.uint32),
        x2.to(gl.uint32), (x2 >> 32).to(gl.uint32),
        x3.to(gl.uint32), (x3 >> 32).to(gl.uint32),
        a0, a1, a2, a3, True, active_m,
    )  # fmt: skip


@gluon.jit
def _store_one_row_lane(
    acc, ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base, pair_id, m_id,
    write_raw_int32: gl.constexpr,
):  # fmt: skip
    red = gl.where(ne, gl.sum(acc, axis=1), 0)
    off = (split_base + pair_id.to(gl.int64)) * out_i64 + row_safe
    if write_raw_int32:
        gl.store(output_ptr + off, red, mask=row_ok)
    else:
        xs = gl.load(x_scale_ptr + m_id.to(gl.int64)).to(gl.float32)
        val = (red.to(gl.float32) * xs) * rs
        gl.store(output_ptr + off, val.to(output_ptr.dtype.element_ty), mask=row_ok)


@gluon.jit
def _store_row_m(
    a0, a1, a2, a3, ne, x_scale_ptr, row_scale_ptr, output_ptr,
    slot, rscale_slot_stride, row_safe, row_ok, out_features, num_pairs, pid_k,
    p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
    active_m: gl.constexpr, write_raw_int32: gl.constexpr, is_splitk: gl.constexpr,
):  # fmt: skip
    """Reduce ``active_m`` rows across warp lanes and store raw INT32 partials or scaled outputs."""
    out_i64 = out_features.to(gl.int64)
    split_base = (
        (pid_k.to(gl.int64) * num_pairs.to(gl.int64)) if is_splitk else gl.full((), 0, gl.int64)
    )
    rs = (
        gl.full((), 0.0, gl.float32)
        if write_raw_int32
        else gl.load(
            row_scale_ptr + slot * rscale_slot_stride + row_safe, mask=row_ok, other=0.0
        ).to(gl.float32)
    )
    _store_one_row_lane(
        a0, ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base, p0, m0,
        write_raw_int32,
    )  # fmt: skip
    if active_m >= 2 and v1:
        _store_one_row_lane(
            a1, ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base, p1, m1,
            write_raw_int32,
        )  # fmt: skip
    if active_m >= 3 and v2:
        _store_one_row_lane(
            a2, ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base, p2, m2,
            write_raw_int32,
        )  # fmt: skip
    if active_m >= 4 and v3:
        _store_one_row_lane(
            a3, ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base, p3, m3,
            write_raw_int32,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Mode 0: Short-K (bs=256, bpr in 1..3), 4w x 4rpw, 1-barrier 512B-LDS store
# ---------------------------------------------------------------------------
@gluon.jit
def _stash_short_row(smem_out, slot_r: gl.constexpr, a0, a1, a2, a3, ne, active_m: gl.constexpr):
    smem_out.slice(slot_r * 4, 4, dim=0).store(gl.where(ne, gl.sum(a0, axis=1), 0))
    if active_m >= 2:
        smem_out.slice(32 + slot_r * 4, 4, dim=0).store(gl.where(ne, gl.sum(a1, axis=1), 0))
    if active_m >= 3:
        smem_out.slice(64 + slot_r * 4, 4, dim=0).store(gl.where(ne, gl.sum(a2, axis=1), 0))
    if active_m >= 4:
        smem_out.slice(96 + slot_r * 4, 4, dim=0).store(gl.where(ne, gl.sum(a3, axis=1), 0))


@gluon.jit
def _flush_short_smem(
    smem_out, x_scale_ptr, row_scale_ptr, output_ptr,
    slot, rscale_slot_stride, n0, out_features,
    p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3, w_ids, t_2d,
    active_m: gl.constexpr, write_raw_int32: gl.constexpr,
):  # fmt: skip
    """Single barrier, then warp ``m`` emits one coalesced 16-column store for token ``m``."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    gl.barrier()
    vals = smem_out.reshape((4, 32)).load(acc_layout)
    p_w = gl.where(w_ids == 0, p0, gl.where(w_ids == 1, p1, gl.where(w_ids == 2, p2, p3)))
    v_w = w_ids == 0
    if active_m >= 2:
        v_w = v_w | ((w_ids == 1) & v1)
    if active_m >= 3:
        v_w = v_w | ((w_ids == 2) & v2)
    if active_m >= 4:
        v_w = v_w | ((w_ids == 3) & v3)
    col = n0 + t_2d
    col_ok = (t_2d < 16) & (col < out_features)
    mask = v_w[:, None] & col_ok
    off = p_w[:, None].to(gl.int64) * out_features.to(gl.int64) + col.to(gl.int64)
    if write_raw_int32:
        gl.store(output_ptr + off, vals, mask=mask)
    else:
        m_w = gl.where(w_ids == 0, m0, gl.where(w_ids == 1, m1, gl.where(w_ids == 2, m2, m3)))
        xs_w = gl.load(x_scale_ptr + m_w.to(gl.int64), mask=v_w, other=0.0).to(gl.float32)
        col_safe = gl.minimum(col, out_features - 1).to(gl.int64)
        rs = gl.load(
            row_scale_ptr + slot * rscale_slot_stride + col_safe, mask=col_ok, other=0.0
        ).to(gl.float32)
        out_val = (vals.to(gl.float32) * xs_w[:, None]) * rs
        gl.store(output_ptr + off, out_val.to(output_ptr.dtype.element_ty), mask=mask)


@gluon.jit
def _load_xq_b64_m(
    xq_u64, m0_64, m1_64, m2_64, m3_64, t_1d,
    k_u64: gl.constexpr, blk_off: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    x0 = gl.load(xq_u64 + m0_64 * k_u64 + blk_off + t_1d)[None, :]
    x1 = gl.load(xq_u64 + m1_64 * k_u64 + blk_off + t_1d)[None, :] if active_m >= 2 else x0
    x2 = gl.load(xq_u64 + m2_64 * k_u64 + blk_off + t_1d)[None, :] if active_m >= 3 else x0
    x3 = gl.load(xq_u64 + m3_64 * k_u64 + blk_off + t_1d)[None, :] if active_m >= 4 else x0
    return x0, x1, x2, x3


@gluon.jit
def _decode_and_stash_short(
    smem_out, slot_r: gl.constexpr, w0, w1, sc0, sc1, sb, wpb, ne,
    x0_0, x0_1, x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, t_2d, z_i32,
    bpr: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    a0, a1, a2, a3 = _decode_b64_dot4_m(
        w0, sc0, x0_0, x1_0, x2_0, x3_0,
        le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
        z_i32, z_i32, z_i32, z_i32, active_m,
    )  # fmt: skip
    if bpr == 2:
        a0, a1, a2, a3 = _decode_b64_dot4_m(
            w1, sc1, x0_1, x1_1, x2_1, x3_1,
            le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
            a0, a1, a2, a3, active_m,
        )  # fmt: skip
    _stash_short_row(smem_out, slot_r, a0, a1, a2, a3, ne, active_m)


@gluon.jit
def _decode_bpr1_4burst_smem(
    bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
    sob, boff, sbase, vbase, blk_slot, n0, w_ids, out_features,
    x0, x1, x2, x3, t_2d, z_i32, z_i64, z_u8, active_m: gl.constexpr,
):  # fmt: skip
    """Issue all 4 rows' cold-DRAM loads simultaneously for ``bpr == 1``, then decode and stash."""
    _, r0_64, ne0, rw0, loff0, wpb0, _, sb0 = _prep_b64_row_idx(
        row_offsets_ptr, sob, n0 + w_ids, out_features, boff, sbase, vbase, 1, t_2d, z_i32, z_i64
    )
    _, r1_64, ne1, rw1, loff1, wpb1, _, sb1 = _prep_b64_row_idx(
        row_offsets_ptr, sob, n0 + 4 + w_ids, out_features, boff, sbase, vbase, 1,
        t_2d, z_i32, z_i64,
    )  # fmt: skip
    _, r2_64, ne2, rw2, loff2, wpb2, _, sb2 = _prep_b64_row_idx(
        row_offsets_ptr, sob, n0 + 8 + w_ids, out_features, boff, sbase, vbase, 1,
        t_2d, z_i32, z_i64,
    )  # fmt: skip
    _, r3_64, ne3, rw3, loff3, wpb3, _, sb3 = _prep_b64_row_idx(
        row_offsets_ptr, sob, n0 + 12 + w_ids, out_features, boff, sbase, vbase, 1,
        t_2d, z_i32, z_i64,
    )  # fmt: skip
    w0, w1 = _load_b64_evict(bs_u32, rw0 + loff0), _load_b64_evict(bs_u32, rw1 + loff1)
    w2, w3 = _load_b64_evict(bs_u32, rw2 + loff2), _load_b64_evict(bs_u32, rw3 + loff3)
    sc0 = gl.load(block_scales_ptr + blk_slot + r0_64)[:, None] + z_u8
    sc1 = gl.load(block_scales_ptr + blk_slot + r1_64)[:, None] + z_u8
    sc2 = gl.load(block_scales_ptr + blk_slot + r2_64)[:, None] + z_u8
    sc3 = gl.load(block_scales_ptr + blk_slot + r3_64)[:, None] + z_u8
    _decode_and_stash_short(
        smem_out, 0, w0, w0, sc0, sc0, sb0, wpb0, ne0, x0, x0, x1, x1, x2, x2, x3, x3,
        t_2d, z_i32, 1, active_m,
    )  # fmt: skip
    _decode_and_stash_short(
        smem_out, 1, w1, w1, sc1, sc1, sb1, wpb1, ne1, x0, x0, x1, x1, x2, x2, x3, x3,
        t_2d, z_i32, 1, active_m,
    )  # fmt: skip
    _decode_and_stash_short(
        smem_out, 2, w2, w2, sc2, sc2, sb2, wpb2, ne2, x0, x0, x1, x1, x2, x2, x3, x3,
        t_2d, z_i32, 1, active_m,
    )  # fmt: skip
    _decode_and_stash_short(
        smem_out, 3, w3, w3, sc3, sc3, sb3, wpb3, ne3, x0, x0, x1, x1, x2, x2, x3, x3,
        t_2d, z_i32, 1, active_m,
    )  # fmt: skip


@gluon.jit
def _decode_bpr2_pair_smem(
    bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
    sob, boff, sbase, vbase, blk_slot, r_a, r_b, out_features,
    x0_0, x0_1, x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, t_2d, z_i32, z_i64, z_u8,
    slot_a: gl.constexpr, slot_b: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    """Issue 2 rows (4 blocks) together for ``bpr == 2``, decode, and stash to ``smem_out``."""
    _, ra_64, ne_a, rw_a, loff_a, wpb_a, wpb_a64, sb_a = _prep_b64_row_idx(
        row_offsets_ptr, sob, r_a, out_features, boff, sbase, vbase, 2, t_2d, z_i32, z_i64
    )
    _, rb_64, ne_b, rw_b, loff_b, wpb_b, wpb_b64, sb_b = _prep_b64_row_idx(
        row_offsets_ptr, sob, r_b, out_features, boff, sbase, vbase, 2, t_2d, z_i32, z_i64
    )
    pa_bs, pb_bs = bs_u32 + rw_a, bs_u32 + rw_b
    wa0, wa1 = _load_b64_evict(pa_bs, loff_a), _load_b64_evict(pa_bs + wpb_a64, loff_a)
    wb0, wb1 = _load_b64_evict(pb_bs, loff_b), _load_b64_evict(pb_bs + wpb_b64, loff_b)
    blka, blkb = blk_slot + ra_64 * 2, blk_slot + rb_64 * 2
    sca0 = gl.load(block_scales_ptr + blka)[:, None] + z_u8
    sca1 = gl.load(block_scales_ptr + blka + 1)[:, None] + z_u8
    scb0 = gl.load(block_scales_ptr + blkb)[:, None] + z_u8
    scb1 = gl.load(block_scales_ptr + blkb + 1)[:, None] + z_u8
    _decode_and_stash_short(
        smem_out, slot_a, wa0, wa1, sca0, sca1, sb_a, wpb_a, ne_a,
        x0_0, x0_1, x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, t_2d, z_i32, 2, active_m,
    )  # fmt: skip
    _decode_and_stash_short(
        smem_out, slot_b, wb0, wb1, scb0, scb1, sb_b, wpb_b, ne_b,
        x0_0, x0_1, x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, t_2d, z_i32, 2, active_m,
    )  # fmt: skip


@gluon.jit
def _decode_bpr3_row_smem(
    bs_u32, block_scales_ptr, row_offsets_ptr, xq_u64, smem_out,
    sob, boff, sbase, vbase, blk_slot, row_idx, out_features,
    m0_64, m1_64, m2_64, m3_64, t_1d, t_2d, z_i32, z_i64, z_u8,
    slot_r: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    """1-block-ahead unrolled ``bpr == 3`` row decode keeping VGPR pressure bounded."""
    _, r64, ne, rw, loff, wpb, wpb64, sb = _prep_b64_row_idx(
        row_offsets_ptr, sob, row_idx, out_features, boff, sbase, vbase, 3, t_2d, z_i32, z_i64
    )
    blk = blk_slot + r64 * 3
    row_bs = bs_u32 + rw
    w0, w1 = _load_b64_evict(row_bs, loff), _load_b64_evict(row_bs + wpb64, loff)
    sc0 = gl.load(block_scales_ptr + blk)[:, None] + z_u8
    sc1 = gl.load(block_scales_ptr + blk + 1)[:, None] + z_u8
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    a0, a1, a2, a3 = z_i32, z_i32, z_i32, z_i32
    for kb in gl.static_range(3):
        x0, x1, x2, x3 = _load_xq_b64_m(
            xq_u64, m0_64, m1_64, m2_64, m3_64, t_1d, 96, kb * 32, active_m
        )
        a0, a1, a2, a3 = _decode_b64_dot4_m(
            w0, sc0, x0, x1, x2, x3,
            le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
            a0, a1, a2, a3, active_m,
        )  # fmt: skip
        if kb == 0:
            w2 = _load_b64_evict(row_bs + 2 * wpb64, loff)
            sc2 = gl.load(block_scales_ptr + blk + 2)[:, None] + z_u8
            w0, sc0 = w1, sc1
            w1, sc1 = w2, sc2
        elif kb == 1:
            w0, sc0 = w1, sc1
    _stash_short_row(smem_out, slot_r, a0, a1, a2, a3, ne, active_m)


@gluon.jit
def _run_batched_short(
    bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, x_scale_ptr, output_ptr,
    smem_out, sob, boff, sbase, vbase, blk_slot, slot, rscale_slot_stride,
    n0, w_ids, out_features, p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
    t_1d, t_2d, z_i32, z_i64, z_u8,
    bpr: gl.constexpr, active_m: gl.constexpr, write_raw_int32: gl.constexpr,
):  # fmt: skip
    m0_64, m1_64 = m0.to(gl.int64), m1.to(gl.int64)
    m2_64, m3_64 = m2.to(gl.int64), m3.to(gl.int64)
    if bpr <= 2:
        k_u64: gl.constexpr = bpr * 32
        x0_0, x1_0, x2_0, x3_0 = _load_xq_b64_m(
            xq_u64, m0_64, m1_64, m2_64, m3_64, t_1d, k_u64, 0, active_m
        )
        if bpr == 1:
            _decode_bpr1_4burst_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0, w_ids, out_features,
                x0_0, x1_0, x2_0, x3_0, t_2d, z_i32, z_i64, z_u8, active_m,
            )  # fmt: skip
        else:
            x0_1, x1_1, x2_1, x3_1 = _load_xq_b64_m(
                xq_u64, m0_64, m1_64, m2_64, m3_64, t_1d, k_u64, 32, active_m
            )
            _decode_bpr2_pair_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0 + w_ids, n0 + 4 + w_ids, out_features,
                x0_0, x0_1, x1_0, x1_1, x2_0, x2_1, x3_0, x3_1,
                t_2d, z_i32, z_i64, z_u8, 0, 1, active_m,
            )  # fmt: skip
            _decode_bpr2_pair_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0 + 8 + w_ids, n0 + 12 + w_ids, out_features,
                x0_0, x0_1, x1_0, x1_1, x2_0, x2_1, x3_0, x3_1,
                t_2d, z_i32, z_i64, z_u8, 2, 3, active_m,
            )  # fmt: skip
    else:
        for slot_r in gl.static_range(4):
            _decode_bpr3_row_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, xq_u64, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0 + slot_r * 4 + w_ids, out_features,
                m0_64, m1_64, m2_64, m3_64, t_1d, t_2d, z_i32, z_i64, z_u8, slot_r, active_m,
            )  # fmt: skip
    _flush_short_smem(
        smem_out, x_scale_ptr, row_scale_ptr, output_ptr,
        slot, rscale_slot_stride, n0, out_features,
        p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3, w_ids, t_2d, active_m, write_raw_int32,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Mode 1: Wide-K LDS (bs=256, bpr in 4/8/12/16), 4w/8w, 3-block-ahead weights
# ---------------------------------------------------------------------------
@gluon.jit
def _store_xq_smem_lane(
    smem_xq, xq_u64, m_i, off_t, xb_ok,
    dst_row: gl.constexpr, nw: gl.constexpr, k_u64: gl.constexpr, needs_mask: gl.constexpr,
):  # fmt: skip
    ptr = xq_u64 + m_i.to(gl.int64) * k_u64 + off_t
    val = gl.load(ptr, mask=xb_ok, other=0) if needs_mask else gl.load(ptr)
    smem_xq.slice(dst_row, nw, dim=0).store(val)


@gluon.jit
def _load_xq_smem_m(
    smem_xq, xq_u64, m0, m1, m2, m3, w_2d, t_2d,
    bpr: gl.constexpr, smem_bpr: gl.constexpr, nw: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    k_u64: gl.constexpr = bpr * 32
    b_passes: gl.constexpr = (bpr + nw - 1) // nw
    needs_mask: gl.constexpr = (bpr % nw) != 0
    for bp in gl.static_range(b_passes):
        xb_raw = bp * nw + w_2d
        xb_ok = xb_raw < bpr
        xb = gl.minimum(xb_raw, bpr - 1).to(gl.int64) if needs_mask else xb_raw.to(gl.int64)
        off_t = xb * 32 + t_2d.to(gl.int64)
        _store_xq_smem_lane(smem_xq, xq_u64, m0, off_t, xb_ok, bp * nw, nw, k_u64, needs_mask)
        if active_m >= 2:
            _store_xq_smem_lane(
                smem_xq, xq_u64, m1, off_t, xb_ok, smem_bpr + bp * nw, nw, k_u64, needs_mask
            )
        if active_m >= 3:
            _store_xq_smem_lane(
                smem_xq, xq_u64, m2, off_t, xb_ok, 2 * smem_bpr + bp * nw, nw, k_u64, needs_mask
            )
        if active_m >= 4:
            _store_xq_smem_lane(
                smem_xq, xq_u64, m3, off_t, xb_ok, 3 * smem_bpr + bp * nw, nw, k_u64, needs_mask
            )


@gluon.jit
def _run_batched_lds(
    bs_u32, bscale_u32, row_scale_ptr, row_offsets_ptr, xq_u64, x_scale_ptr, output_ptr,
    smem_xq, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride, row0, out_features,
    p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
    t_2d, w_2d, z_i32, z_i64, z_u8, z_u64,
    bpr: gl.constexpr, smem_bpr: gl.constexpr, nw: gl.constexpr,
    active_m: gl.constexpr, write_raw_int32: gl.constexpr,
):  # fmt: skip
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    row_ok, row_safe, ne, rw, loff, wpb, wpb64, sb = _prep_b64_row_idx(
        row_offsets_ptr, sob, row0, out_features, boff, sbase, vbase, bpr, t_2d, z_i32, z_i64
    )
    base = rw + loff
    w0 = _load_b64_evict(bs_u32, base)
    w1 = _load_b64_evict(bs_u32, base + wpb64)
    w2 = _load_b64_evict(bs_u32, base + 2 * wpb64)
    _load_xq_smem_m(smem_xq, xq_u64, m0, m1, m2, m3, w_2d, t_2d, bpr, smem_bpr, nw, active_m)
    bs_words = _load_bscales_u32(bscale_u32, (bs_slot + row_safe * bpr) >> 2, bpr)
    gl.barrier()

    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    a0, a1, a2, a3 = z_i32, z_i32, z_i32, z_i32
    for kb in gl.static_range(bpr):
        wn = _load_b64_evict(bs_u32, base + (kb + 3) * wpb64) if kb < bpr - 3 else w2
        x0 = smem_xq.slice(kb, 1, dim=0).load(acc_layout) + z_u64
        x1 = (
            smem_xq.slice(smem_bpr + kb, 1, dim=0).load(acc_layout) + z_u64 if active_m >= 2 else x0
        )
        x2 = (
            smem_xq.slice(2 * smem_bpr + kb, 1, dim=0).load(acc_layout) + z_u64
            if active_m >= 3
            else x0
        )
        x3 = (
            smem_xq.slice(3 * smem_bpr + kb, 1, dim=0).load(acc_layout) + z_u64
            if active_m >= 4
            else x0
        )
        sc = (
            _extract_bscale_u8(bs_words[0], bs_words[1], bs_words[2], bs_words[3], kb)[:, None]
            + z_u8
        )
        a0, a1, a2, a3 = _decode_b64_dot4_m(
            w0, sc, x0, x1, x2, x3,
            le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
            a0, a1, a2, a3, active_m,
        )  # fmt: skip
        if kb < bpr - 1:
            a0 = _fence_i32(a0)
        w0, w1, w2 = w1, w2, wn

    zero_i32 = gl.full((), 0, gl.int32)
    _store_row_m(
        a0, a1, a2, a3, ne, x_scale_ptr, row_scale_ptr, output_ptr,
        slot, rscale_slot_stride, row_safe, row_ok, out_features, zero_i32, zero_i32,
        p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3, active_m, write_raw_int32, False,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Mode 2: General zero-LDS (bs in 64/128/256, arbitrary bpr, Split-K)
# ---------------------------------------------------------------------------
@gluon.jit
def _load_w_any_bs(bs_u32, off, two_groups: gl.constexpr):
    if two_groups:
        w01 = _load_b64_evict(bs_u32, off)
        return w01.to(gl.uint32), (w01 >> 32).to(gl.uint32)
    w = gl.load(bs_u32 + off, eviction_policy="evict_first")
    return w, w


@gluon.jit
def _load_x_any_bs(xq_u32, m_i, kb64, k_u32, t_1d, block_size: gl.constexpr):
    two_groups: gl.constexpr = block_size == 256
    num_groups: gl.constexpr = block_size // 4
    if two_groups:
        xq_u64 = xq_u32.to(gl.pointer_type(gl.uint64))
        x64 = gl.load(xq_u64 + m_i * (k_u32 >> 1) + kb64 * 32 + t_1d)[None, :]
        return x64.to(gl.uint32), (x64 >> 32).to(gl.uint32)
    if block_size >= 128:
        xa = gl.load(xq_u32 + m_i * k_u32 + kb64 * 32 + t_1d)[None, :]
        return xa, xa
    xa = gl.load(xq_u32 + m_i * k_u32 + kb64 * num_groups + t_1d, mask=t_1d < num_groups, other=0)[
        None, :
    ]
    return xa, xa


@gluon.jit
def _step_any_bs_kblock(
    xq_u32, m0_64, m1_64, m2_64, m3_64, kb64, k_u32, t_1d,
    we, wo, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
    a0, a1, a2, a3,
    block_size: gl.constexpr, two_groups: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    x0a, x0b = _load_x_any_bs(xq_u32, m0_64, kb64, k_u32, t_1d, block_size)
    x1a, x1b = (
        _load_x_any_bs(xq_u32, m1_64, kb64, k_u32, t_1d, block_size)
        if active_m >= 2
        else (x0a, x0b)
    )
    x2a, x2b = (
        _load_x_any_bs(xq_u32, m2_64, kb64, k_u32, t_1d, block_size)
        if active_m >= 3
        else (x0a, x0b)
    )
    x3a, x3b = (
        _load_x_any_bs(xq_u32, m3_64, kb64, k_u32, t_1d, block_size)
        if active_m >= 4
        else (x0a, x0b)
    )
    pa, pb = gluon_decode_row_groups(
        we, wo, sc,
        le_a, lo_a, odd_a, r0_a, d1_a, d1_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b, two_groups, False, False,
    )  # fmt: skip
    return _dot4_accumulate_m(
        pa, pb, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, a0, a1, a2, a3, two_groups, active_m
    )


@gluon.jit
def _run_batched_general(
    bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u32, x_scale_ptr, output_ptr,
    sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride,
    row0, out_features, blocks_per_row, num_pairs, pid_k, blk_start, blk_end,
    p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3, t_1d, t_2d, z_i32, z_i64, z_u8,
    block_size: gl.constexpr, active_m: gl.constexpr,
    write_raw_int32: gl.constexpr, is_splitk: gl.constexpr,
):  # fmt: skip
    two_groups: gl.constexpr = block_size == 256
    single_b32: gl.constexpr = not two_groups
    exact_full: gl.constexpr = block_size >= 128
    num_steps: gl.constexpr = block_size // 2
    num_groups: gl.constexpr = block_size // 4

    row_ok = row0 < out_features
    row_safe = gl.minimum(row0, out_features - 1).to(gl.int64)
    off_lo = gl.load(row_offsets_ptr + sob + row_safe).to(gl.int64)
    off_hi = gl.load(row_offsets_ptr + sob + row_safe + 1).to(gl.int64)
    rel = off_lo - boff
    wb = (off_hi - off_lo).to(gl.int32)
    ne = vbase & row_ok & (rel >= 0) & (wb > 0)
    bpr64 = blocks_per_row.to(gl.int64)
    rw = gl.where(ne, (sbase + gl.maximum(rel, 0) * bpr64) >> 2, 0)[:, None] + z_i64
    wpb = gl.where(ne, (wb >> 2).to(gl.int32), 0)[:, None] + z_i32
    sb = (gl.minimum(gl.maximum(wb, 0) * 8, num_steps * 12) // num_steps)[:, None] + z_i32
    max_w = gl.maximum(wpb - 1, 0)
    loff = gl.minimum(t_2d, max_w) if single_b32 else gl.minimum(t_2d << 1, (max_w >> 1) << 1)
    base, wpb64 = rw + loff, wpb.to(gl.int64)

    first_a = (t_2d * 4) if two_groups else (t_2d * 2)
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(
        first_a, sb, wpb, block_size, exact_full, single_b32
    )
    if two_groups:
        le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(
            t_2d * 4 + 2, sb, wpb, block_size, exact_full, single_b32
        )
    else:
        le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a

    k_u32, blk_row = bpr64 * num_groups, bs_slot + row_safe * bpr64
    m0_64, m1_64 = m0.to(gl.int64), m1.to(gl.int64)
    m2_64, m3_64 = m2.to(gl.int64), m3.to(gl.int64)
    a0, a1, a2, a3 = z_i32, z_i32, z_i32, z_i32
    if blk_start < blk_end:
        we0, wo0 = _load_w_any_bs(bs_u32, base + blk_start.to(gl.int64) * wpb64, two_groups)
        sc0 = gl.load(block_scales_ptr + blk_row + blk_start)[:, None] + z_u8
        for kb in tl.range(blk_start, blk_end - 1):
            kb64 = kb.to(gl.int64)
            wen, won = _load_w_any_bs(bs_u32, base + (kb64 + 1) * wpb64, two_groups)
            scn = gl.load(block_scales_ptr + blk_row + kb + 1)[:, None] + z_u8
            a0, a1, a2, a3 = _step_any_bs_kblock(
                xq_u32, m0_64, m1_64, m2_64, m3_64, kb64, k_u32, t_1d, we0, wo0, sc0,
                le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
                a0, a1, a2, a3, block_size, two_groups, active_m,
            )  # fmt: skip
            we0, wo0, sc0 = wen, won, scn
        a0, a1, a2, a3 = _step_any_bs_kblock(
            xq_u32, m0_64, m1_64, m2_64, m3_64, (blk_end - 1).to(gl.int64), k_u32, t_1d,
            we0, wo0, sc0, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
            a0, a1, a2, a3, block_size, two_groups, active_m,
        )  # fmt: skip
    _store_row_m(
        a0, a1, a2, a3, ne, x_scale_ptr, row_scale_ptr, output_ptr,
        slot, rscale_slot_stride, row_safe, row_ok, out_features, num_pairs, pid_k,
        p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3, active_m, write_raw_int32, is_splitk,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Unified multi-warp batched entrypoint (compile-time mode + uniform 1/2/4)
# ---------------------------------------------------------------------------
@gluon.jit
def _dispatch_batched_mode(
    xq_u32_ptr, x_scale_ptr, bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr, output_ptr,
    smem, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride,
    n0, row0, out_features, blocks_per_row, num_pairs, pid_k, blk_start, blk_end,
    p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
    t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
    mode: gl.constexpr, block_size: gl.constexpr, bpr: gl.constexpr, smem_bpr: gl.constexpr,
    nw: gl.constexpr, active_m: gl.constexpr,
    write_raw_int32: gl.constexpr, is_splitk: gl.constexpr,
):  # fmt: skip
    if mode == 0:
        _run_batched_short(
            bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr,
            xq_u32_ptr.to(gl.pointer_type(gl.uint64)), x_scale_ptr, output_ptr, smem,
            sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride, n0, w_ids, out_features,
            p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
            t_1d, t_2d, z_i32, z_i64, z_u8, bpr, active_m, write_raw_int32,
        )  # fmt: skip
    elif mode == 1:
        _run_batched_lds(
            bs_u32, block_scales_ptr.to(gl.pointer_type(gl.uint32)), row_scale_ptr, row_offsets_ptr,
            xq_u32_ptr.to(gl.pointer_type(gl.uint64)), x_scale_ptr, output_ptr, smem,
            sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride, row0, out_features,
            p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
            t_2d, w_2d, z_i32, z_i64, z_u8, z_u64, bpr, smem_bpr, nw, active_m, write_raw_int32,
        )  # fmt: skip
    else:
        _run_batched_general(
            bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u32_ptr, x_scale_ptr,
            output_ptr, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride,
            row0, out_features, blocks_per_row, num_pairs, pid_k, blk_start, blk_end,
            p0, p1, p2, p3, m0, m1, m2, m3, v1, v2, v3,
            t_1d, t_2d, z_i32, z_i64, z_u8, block_size, active_m, write_raw_int32, is_splitk,
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "top_k",
        "grid_tiles",
        "blocks_per_row",
        "num_pairs",
        "split_k",
    ]
)
def trellis_moe_int8_batched_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    tile_slots_ptr,
    tile_pair_ids_ptr,
    output_ptr,
    out_features,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    top_k,
    grid_tiles,
    blocks_per_row,
    num_pairs,
    split_k,
    mode: gl.constexpr,
    block_size: gl.constexpr,
    bpr: gl.constexpr,
    block_m: gl.constexpr,
    nw: gl.constexpr,
    per_expert_input: gl.constexpr,
    write_raw_int32: gl.constexpr,
    is_splitk: gl.constexpr,
):
    """Unified multi-warp batched RDNA4 Trellis v4 W8A8 MoE GEMV (short / LDS / general)."""
    gl.static_assert((block_m == 2) | (block_m == 4))
    block_n: gl.constexpr = 16 if mode == 0 else nw
    pid_n = gl.program_id(0)
    n0 = pid_n * block_n
    pid_tile = gl.program_id(1)
    if n0 >= out_features or pid_tile >= grid_tiles:
        return
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    if slot < 0:
        return
    pair_base = pid_tile.to(gl.int64) * block_m
    p0 = gl.load(tile_pair_ids_ptr + pair_base)
    if p0 < 0:
        return
    m0 = p0 if per_expert_input else (p0 // top_k)
    p1, v1, m1 = _load_tile_lane_i32(
        tile_pair_ids_ptr, pair_base, 1, m0, top_k, per_expert_input, True
    )
    p2, v2, m2 = _load_tile_lane_i32(
        tile_pair_ids_ptr, pair_base, 2, m0, top_k, per_expert_input, block_m >= 3
    )
    p3, v3, m3 = _load_tile_lane_i32(
        tile_pair_ids_ptr, pair_base, 3, m0, top_k, per_expert_input, block_m >= 4
    )

    t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64 = _batched_basis(nw)
    row0 = n0 + w_ids
    min_slot_bytes: gl.constexpr = 8 if block_size == 256 else 4
    sob, boff, vbase, sbase = _load_validated_slot_base(
        slot_offsets_ptr, row_offsets_ptr, slot, roff_slot_stride,
        bitstreams_bytes - min_slot_bytes, True, block_size,
    )  # fmt: skip
    bs_u32 = bitstreams_ptr.to(gl.pointer_type(gl.uint32))
    bs_slot = slot * bscale_slot_stride
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    blk_start, blk_end = (
        _gluon_splitk_bounds(blocks_per_row, pid_k, split_k, is_splitk)
        if mode == 2
        else (pid_k, pid_k)
    )

    smem_bpr: gl.constexpr = 4 if bpr == 4 else (8 if bpr == 8 else 16)
    if mode == 0:
        smem = gl.allocate_shared_memory(gl.int32, [128], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    elif mode == 1:
        smem = gl.allocate_shared_memory(
            gl.uint64, [block_m * smem_bpr, 32], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
    else:
        smem = 0

    if not v1:
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr,
            output_ptr, smem, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride,
            n0, row0, out_features, blocks_per_row, num_pairs, pid_k, blk_start, blk_end,
            p0, p0, p0, p0, m0, m0, m0, m0, False, False, False,
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, nw, 1, write_raw_int32, is_splitk,
        )  # fmt: skip
    elif (block_m == 2) or (not v2):
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr,
            output_ptr, smem, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride,
            n0, row0, out_features, blocks_per_row, num_pairs, pid_k, blk_start, blk_end,
            p0, p1, p0, p0, m0, m1, m0, m0, v1, False, False,
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, nw, 2, write_raw_int32, is_splitk,
        )  # fmt: skip
    else:
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr,
            output_ptr, smem, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride,
            n0, row0, out_features, blocks_per_row, num_pairs, pid_k, blk_start, blk_end,
            p0, p1, p2, p3, m0, m1, m2, m3, True, True, v3,
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, nw, 4, write_raw_int32, is_splitk,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Launchers & offline compilers
# ---------------------------------------------------------------------------
def _resolve_mode_and_warps(
    schedule: Rdna4MoeInt8GemvSchedule, blocks_per_row: int, is_splitk: bool
) -> tuple[int, int, int, int]:
    """Return ``(mode, bpr_constexpr, nw, block_n)`` for ``trellis_moe_int8_batched_kernel``."""
    if schedule.kind == "batched_short" and not is_splitk:
        return (
            _MODE_SHORT,
            blocks_per_row,
            BATCHED_SHORT_WARPS,
            BATCHED_SHORT_WARPS * BATCHED_SHORT_ROWS_PER_WARP,
        )
    if schedule.kind == "batched_lds" and not is_splitk:
        return _MODE_LDS, blocks_per_row, schedule.num_warps, schedule.block_n
    return _MODE_GENERAL, 0, 4, 4


def can_launch_batched_fast(
    schedule: Rdna4MoeInt8GemvSchedule,
    qdata: torch.Tensor,
    block_size: int,
    grid_tiles: int,
) -> bool:
    """Return True when runtime alignment and grid geometry match the multi-warp batched path."""
    if schedule.kind == "1w" or grid_tiles > MAX_GRID_Y:
        return False
    if qdata.numel() < 4:
        return False
    return not (block_size == 256 and (qdata.data_ptr() % 8 != 0 or qdata.numel() < 8))


def launch_trellis_int8_batched(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    block_size: int,
    routing: ChunkRouting,
    output: torch.Tensor,
    *,
    out_features: int,
    split_k: int,
    per_expert_input: bool,
    write_raw_int32: bool,
    schedule: Rdna4MoeInt8GemvSchedule,
) -> None:
    """Launch the resolved multi-warp batched RDNA4 Trellis W8A8 MoE GEMV kernel."""
    assert routing.tile_slots is not None
    assert routing.tile_pair_ids is not None
    blocks_per_row = block_scales.shape[2]
    grid_tiles = routing.tile_slots.shape[0]
    if out_features <= 0 or grid_tiles <= 0 or blocks_per_row <= 0:
        return

    is_splitk = split_k > 1
    mode, bpr_c, nw, block_n = _resolve_mode_and_warps(schedule, blocks_per_row, is_splitk)
    x_align = 8 if block_size == 256 else 4
    if not x_q.is_contiguous() or x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    needs_bscale_contig = block_scales.stride(2) != 1 or block_scales.stride(1) != blocks_per_row
    if mode == _MODE_LDS:
        needs_bscale_contig = (
            needs_bscale_contig
            or block_scales.stride(0) % 4 != 0
            or block_scales.data_ptr() % 4 != 0
        )
    if needs_bscale_contig:
        block_scales = block_scales.contiguous()

    grid_n = resolve_trellis_batched_grid_n(out_features, block_n, grid_tiles, nw)
    grid = (grid_n, grid_tiles, split_k) if is_splitk else (grid_n, grid_tiles)
    with device_context(x_q.device):
        trellis_moe_int8_batched_kernel[grid](
            x_q.view(torch.uint32),
            x_scale.reshape(-1),
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets,
            routing.tile_slots,
            routing.tile_pair_ids,
            output,
            out_features,
            qdata.numel(),
            block_scales.stride(0),
            row_scale.stride(0),
            row_offsets.stride(0),
            routing.top_k,
            grid_tiles,
            blocks_per_row,
            routing.num_pairs,
            split_k,
            mode=mode,
            block_size=block_size,
            bpr=bpr_c,
            block_m=schedule.block_m,
            nw=nw,
            per_expert_input=per_expert_input,
            write_raw_int32=write_raw_int32,
            is_splitk=is_splitk,
            num_warps=nw,
            **lds_only_fence_options(True),
        )


def compile_moe_int8_batched(
    target: GPUTarget,
    *,
    schedule: Rdna4MoeInt8GemvSchedule,
    block_size: int,
    blocks_per_row: int,
    logical_dtype: torch.dtype,
    per_expert_input: bool,
    write_raw_int32: bool,
    is_splitk: bool,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the resolved multi-warp batched RDNA4 Trellis W8A8 MoE GEMV kernel offline."""
    mode, bpr_c, nw, _ = _resolve_mode_and_warps(schedule, blocks_per_row, is_splitk)
    return compile_gluon_kernel(
        trellis_moe_int8_batched_kernel,
        target,
        constexprs={
            "mode": mode,
            "block_size": block_size,
            "bpr": bpr_c,
            "block_m": schedule.block_m,
            "nw": nw,
            "per_expert_input": per_expert_input,
            "write_raw_int32": write_raw_int32,
            "is_splitk": is_splitk,
        },
        overrides={
            "tile_slots_ptr": "*i32",
            "tile_pair_ids_ptr": "*i32",
            "output_ptr": "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
        },
        options=lds_only_fence_options(True),
        num_warps=nw,
        compile_fn=compile_fn,
    )


__all__ = [
    "can_launch_batched_fast",
    "compile_moe_int8_batched",
    "launch_trellis_int8_batched",
    "trellis_moe_int8_batched_kernel",
]

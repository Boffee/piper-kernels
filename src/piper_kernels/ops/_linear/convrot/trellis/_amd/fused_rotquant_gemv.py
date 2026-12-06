"""RDNA4 single-launch fused ConvRot H4(256) + INT8 quant + Trellis v4 GEMV.

Combines register-only wave32 ConvRot ``H4(256)`` rotation (using ``ds_bpermute_b32``
with zero rotation LDS), dynamic row-wise INT8 quantization into compact LDS, and
unified branchless ``b64`` Trellis v4 ``v_dot4_i32_i8`` GEMV in one launch.
Overlapping cold-DRAM weight prefetch with Phase 1 hides input preparation behind
memory latency while preserving bit-exact ``ConvRotInt8`` parity.
"""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl
from triton.language.extra import libdevice

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_decode_row_groups,
    gluon_step_bits_v2_2,
)
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8

from .policy import Rdna4FusedRotQuantGemvSchedule


@gluon.jit
def _h4_quartet(a, b, c, d):
    """Apply the exact 4-point ConvRot Hadamard factor matching ``rotate_hadamard_stage``."""
    p = a + b
    q = a - b
    r = c + d
    s = c - d
    return p + s, p - s, q + r, r - q


@gluon.jit
def _bperm4_f32(v0, v1, v2, v3, lane_idx):
    """4x wave32 FP32 lane permute via ``ds_bpermute_b32`` with a single DS wait."""
    addr = lane_idx << 2
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $8, $4;\n\t"
            "ds_bpermute_b32 $1, $8, $5;\n\t"
            "ds_bpermute_b32 $2, $8, $6;\n\t"
            "ds_bpermute_b32 $3, $8, $7;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[v0, v1, v2, v3, addr],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _swap_halves_4(v0, v1, v2, v3, v4, v5, v6, v7, lane, bit: gl.constexpr):
    """Swap ``(v0..v3)`` on ``(lane & bit) != 0`` with ``(v4..v7)`` on partner lanes."""
    mask = (lane & bit) != 0
    s0, s1, s2, s3 = _bperm4_f32(
        gl.where(mask, v0, v4),
        gl.where(mask, v1, v5),
        gl.where(mask, v2, v6),
        gl.where(mask, v3, v7),
        lane ^ bit,
    )
    return (
        gl.where(mask, s0, v0),
        gl.where(mask, s1, v1),
        gl.where(mask, s2, v2),
        gl.where(mask, s3, v3),
        gl.where(mask, v4, s0),
        gl.where(mask, v5, s1),
        gl.where(mask, v6, s2),
        gl.where(mask, v7, s3),
    )


@gluon.jit
def _wave32_convrot_h4_256(v0, v1, v2, v3, v4, v5, v6, v7, lane):
    """In-register wave32 ConvRot ``H4(256)`` (8 floats/lane x 32 lanes, bit-exact)."""
    # Stage 1 (stride=1): local within each lane's 8 elements.
    v0, v1, v2, v3 = _h4_quartet(v0, v1, v2, v3)
    v4, v5, v6, v7 = _h4_quartet(v4, v5, v6, v7)

    # Stages 2..4 (strides 4, 16, 64): bit-exchange + two local H4 quartets + inverse exchange.
    for shift in gl.static_range(3):
        if shift > 0:
            v0, v1, v2, v3, v4, v5, v6, v7 = _swap_halves_4(
                v0, v1, v2, v3, v4, v5, v6, v7, lane, 1 << (2 * shift - 1)
            )
        pbit = 1 << (2 * shift)
        pm = (lane & pbit) != 0
        r0, r1, r2, r3 = _bperm4_f32(
            gl.where(pm, v0, v2),
            gl.where(pm, v1, v3),
            gl.where(pm, v4, v6),
            gl.where(pm, v5, v7),
            lane ^ pbit,
        )
        qa0, qb0, qc0, qd0 = _h4_quartet(
            gl.where(pm, r0, v0),
            gl.where(pm, r2, v4),
            gl.where(pm, v2, r0),
            gl.where(pm, v6, r2),
        )
        qa1, qb1, qc1, qd1 = _h4_quartet(
            gl.where(pm, r1, v1),
            gl.where(pm, r3, v5),
            gl.where(pm, v3, r1),
            gl.where(pm, v7, r3),
        )
        ib0, ib1, ib2, ib3 = _bperm4_f32(
            gl.where(pm, qa0, qc0),
            gl.where(pm, qa1, qc1),
            gl.where(pm, qb0, qd0),
            gl.where(pm, qb1, qd1),
            lane ^ pbit,
        )
        v0, v1 = gl.where(pm, ib0, qa0), gl.where(pm, ib1, qa1)
        v2, v3 = gl.where(pm, qc0, ib0), gl.where(pm, qc1, ib1)
        v4, v5 = gl.where(pm, ib2, qb0), gl.where(pm, ib3, qb1)
        v6, v7 = gl.where(pm, qd0, ib2), gl.where(pm, qd1, ib3)
        if shift > 0:
            v0, v1, v2, v3, v4, v5, v6, v7 = _swap_halves_4(
                v0, v1, v2, v3, v4, v5, v6, v7, lane, 1 << (2 * shift - 1)
            )

    inv_sqrt: gl.constexpr = 1.0 / 16.0
    return (
        v0 * inv_sqrt,
        v1 * inv_sqrt,
        v2 * inv_sqrt,
        v3 * inv_sqrt,
        v4 * inv_sqrt,
        v5 * inv_sqrt,
        v6 * inv_sqrt,
        v7 * inv_sqrt,
    )


@gluon.jit
def _load8_as_f32(x_ptr, base_elem):
    """Coalesced load of 8 contiguous BF16, FP16, or FP32 elements (lowers to ``b128``)."""
    return (
        gl.load(x_ptr + base_elem).to(gl.float32),
        gl.load(x_ptr + base_elem + 1).to(gl.float32),
        gl.load(x_ptr + base_elem + 2).to(gl.float32),
        gl.load(x_ptr + base_elem + 3).to(gl.float32),
        gl.load(x_ptr + base_elem + 4).to(gl.float32),
        gl.load(x_ptr + base_elem + 5).to(gl.float32),
        gl.load(x_ptr + base_elem + 6).to(gl.float32),
        gl.load(x_ptr + base_elem + 7).to(gl.float32),
    )


@gluon.jit
def _quant_i8_byte(v, x_scale):
    """Quantize one FP32 value with HIP ``rint`` semantics into a low-byte uint32."""
    return (
        gl.clamp(libdevice.rint(v / x_scale), -128.0, 127.0)
        .to(gl.int8)
        .to(gl.uint8, bitcast=True)
        .to(gl.uint32)
    )


@gluon.jit
def _pack8_i8_to_u64(v0, v1, v2, v3, v4, v5, v6, v7, x_scale):
    """Quantize 8 FP32 values and pack into 1 uint64 (two 4xINT8 ``v_dot4`` operands)."""
    lo = (
        _quant_i8_byte(v0, x_scale)
        | (_quant_i8_byte(v1, x_scale) << 8)
        | (_quant_i8_byte(v2, x_scale) << 16)
        | (_quant_i8_byte(v3, x_scale) << 24)
    )
    hi = (
        _quant_i8_byte(v4, x_scale)
        | (_quant_i8_byte(v5, x_scale) << 8)
        | (_quant_i8_byte(v6, x_scale) << 16)
        | (_quant_i8_byte(v7, x_scale) << 24)
    )
    return lo.to(gl.uint64) | (hi.to(gl.uint64) << 32)


@gluon.jit
def _load_block_b64_2d(bs_u32_ptr, blk_word_2d, lane_off_2d):
    """Coalesced 64-bit Trellis block load covering all 2..6 bpw ``block_size=256`` rates."""
    pair_ptr = (bs_u32_ptr + blk_word_2d + lane_off_2d).to(gl.pointer_type(gl.uint64))
    w01 = gl.load(pair_ptr, eviction_policy="evict_first")
    return w01.to(gl.uint32), (w01 >> 32).to(gl.uint32)


@gluon.jit
def _prefetch_3_blocks(bs_u32_ptr, row_w_2d, wpb64_2d, lane_off):
    """Prefetch the first 3 Trellis blocks for one row (valid for all ``num_groups >= 4``)."""
    we0, wo0 = _load_block_b64_2d(bs_u32_ptr, row_w_2d, lane_off)
    we1, wo1 = _load_block_b64_2d(bs_u32_ptr, row_w_2d + wpb64_2d, lane_off)
    we2, wo2 = _load_block_b64_2d(bs_u32_ptr, row_w_2d + 2 * wpb64_2d, lane_off)
    return we0, wo0, we1, wo1, we2, wo2


@gluon.jit
def _load_bscales_vec(bscale_u8_ptr, row_idx_1d, blocks_per_row: gl.constexpr):
    """Bulk-load 4, 8, or 16 uint8 block scales for one row as 1..4 uint32 words."""
    p_u32 = bscale_u8_ptr.to(gl.pointer_type(gl.uint32))
    n_u32: gl.constexpr = blocks_per_row // 4
    base = row_idx_1d.to(gl.int64) * n_u32
    w0 = gl.load(p_u32 + base)
    w1 = gl.load(p_u32 + base + 1) if n_u32 >= 2 else w0
    w2 = gl.load(p_u32 + base + 2) if n_u32 >= 3 else w0
    w3 = gl.load(p_u32 + base + 3) if n_u32 >= 4 else w0
    return w0, w1, w2, w3


@gluon.jit
def _extract_u8_k(w0, w1, w2, w3, kb: gl.constexpr):
    w = w0 if kb < 4 else (w1 if kb < 8 else (w2 if kb < 12 else w3))
    sh: gl.constexpr = (kb % 4) * 8
    return ((w >> sh) & 0xFF).to(gl.uint8)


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
def _load_row_meta(
    row_offsets_ptr,
    base_off,
    n_idx,
    out_features,
    t_2d,
    z_i32,
    z_i64,
    num_groups: gl.constexpr,
):
    """Load slice-invariant per-warp row metadata with empty-row memory-safety clamping."""
    n_valid = n_idx < out_features
    n_safe = gl.minimum(n_idx, out_features - 1)
    row_off = gl.load(row_offsets_ptr + n_safe).to(gl.int64)
    row_next = gl.load(row_offsets_ptr + n_safe + 1).to(gl.int64)
    rel_off = row_off - base_off
    width_bytes = (row_next - row_off).to(gl.int32)
    ne_1d = (rel_off >= 0) & (width_bytes > 0) & n_valid
    # Clamp invalid/empty rows to stream word 0 with stride 0 so speculative loads stay in-bounds.
    row_base_w = gl.where(ne_1d, (gl.maximum(rel_off, 0) * num_groups) >> 2, 0)
    eff_sb_1d = gl.minimum(gl.maximum(width_bytes, 0) * 8, 128 * 12) // 128
    wpb_1d = gl.where(ne_1d, (width_bytes >> 2).to(gl.int32), 0)

    wpb_2d = wpb_1d[:, None] + z_i32
    wpb64_2d = wpb_2d.to(gl.int64)
    sb_2d = eff_sb_1d[:, None] + z_i32
    row_w_2d = row_base_w[:, None] + z_i64
    max_w = gl.maximum(wpb_2d - 1, 0)
    lane_off = gl.minimum(t_2d << 1, (max_w >> 1) << 1)
    return n_valid, n_safe, ne_1d, wpb_2d, wpb64_2d, sb_2d, row_w_2d, lane_off


@gluon.jit
def _row_scale_slice(all_wm, t_1d, start: gl.constexpr, end: gl.constexpr):
    """Reduce warp-max slice ``[start, end)`` into a clamped HIP INT8 row scale."""
    in_slice = (t_1d < end) if start == 0 else ((t_1d >= start) & (t_1d < end))
    return gl.maximum(gl.max(gl.where(in_slice, all_wm, 0.0)) * (1.0 / 127.0), 1e-30)


@gluon.jit
def _rotquant_pass(
    x_ptr,
    row_idx_2d,
    rows,
    grp_2d,
    t_2d,
    smem_wmax_buf,
    in_features: gl.constexpr,
    nw: gl.constexpr,
    num_groups: gl.constexpr,
    t_layout: gl.constexpr,
):
    """Rotate and quantize ``nw // num_groups`` input rows in parallel with 1 scale barrier."""
    rows_parallel: gl.constexpr = nw // num_groups
    m_safe = gl.minimum(row_idx_2d, rows - 1).to(gl.int64)
    base0 = m_safe * in_features + (grp_2d * 256 + t_2d * 8).to(gl.int64)
    a0, a1, a2, a3, a4, a5, a6, a7 = _load8_as_f32(x_ptr, base0)
    a0, a1, a2, a3, a4, a5, a6, a7 = _wave32_convrot_h4_256(a0, a1, a2, a3, a4, a5, a6, a7, t_2d)
    m0 = gl.maximum(
        gl.maximum(gl.maximum(gl.abs(a0), gl.abs(a1)), gl.maximum(gl.abs(a2), gl.abs(a3))),
        gl.maximum(gl.maximum(gl.abs(a4), gl.abs(a5)), gl.maximum(gl.abs(a6), gl.abs(a7))),
    )
    if rows_parallel == 1:
        xs0 = gl.maximum(gl.max(m0) * (1.0 / 127.0), 1e-30)
        return _pack8_i8_to_u64(a0, a1, a2, a3, a4, a5, a6, a7, xs0), xs0, xs0, xs0, xs0

    wmax_1d = gl.max(m0, axis=1)
    if nw == 16:
        smem_wmax_buf.slice(0, 16, dim=0).store(wmax_1d)
    else:
        smem_wmax_buf.store(wmax_1d)
    gl.barrier()
    t_1d = gl.arange(0, 32, layout=t_layout)
    all_wm = smem_wmax_buf.load(t_layout)
    xs0 = _row_scale_slice(all_wm, t_1d, 0, num_groups)
    xs1 = _row_scale_slice(all_wm, t_1d, num_groups, 2 * num_groups)
    if rows_parallel == 2:
        xs_2d = gl.where((row_idx_2d & 1) == 0, xs0, xs1)
        return _pack8_i8_to_u64(a0, a1, a2, a3, a4, a5, a6, a7, xs_2d), xs0, xs1, xs0, xs1
    xs2 = _row_scale_slice(all_wm, t_1d, 2 * num_groups, 3 * num_groups)
    xs3 = _row_scale_slice(all_wm, t_1d, 3 * num_groups, 4 * num_groups)
    r_mod = row_idx_2d & 3
    xs_2d = gl.where(r_mod == 0, xs0, gl.where(r_mod == 1, xs1, gl.where(r_mod == 2, xs2, xs3)))
    return _pack8_i8_to_u64(a0, a1, a2, a3, a4, a5, a6, a7, xs_2d), xs0, xs1, xs2, xs3


@gluon.jit(do_not_specialize=["rows", "out_features", "rows_per_warp"])
def trellis_fused_rotquant_gemv_kernel(
    x_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    rows,
    out_features,
    rows_per_warp,
    in_features: gl.constexpr,
    block_m: gl.constexpr,
    nw: gl.constexpr,
    has_bias: gl.constexpr,
):
    """Single-launch RDNA4 fused ConvRot H4(256) + INT8 quant + Trellis v4 GEMV."""
    pid_g = gl.program_id(0)
    cta_row0 = pid_g * (nw * rows_per_warp)
    if cta_row0 >= out_features:
        return

    num_groups: gl.constexpr = in_features // 256
    rows_parallel: gl.constexpr = nw // num_groups
    n_passes: gl.constexpr = (block_m + rows_parallel - 1) // rows_parallel

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    z_i32 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((nw, 32), dtype=gl.int64, layout=acc_layout)
    z_u64 = gl.zeros((nw, 32), dtype=gl.uint64, layout=acc_layout)
    z_u8 = gl.zeros((nw, 32), dtype=gl.uint8, layout=acc_layout)
    w_ids = gl.arange(0, nw, layout=w_layout)
    w_2d = w_ids[:, None] + z_i32
    t_2d = gl.arange(0, 32, layout=t_layout)[None, :] + z_i32
    bs_u32_ptr = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    base_off = gl.load(row_offsets_ptr).to(gl.int64)

    # Kick off row 0 cold-DRAM weight & block-scale loads before Phase 1 so memory
    # latency overlaps with in-register ConvRot H4(256) and quantization.
    _, n0_safe, _, _, r0_wpb64_2d, _, r0_rw_2d, r0_loff = _load_row_meta(
        row_offsets_ptr, base_off, cta_row0 + w_ids, out_features, t_2d, z_i32, z_i64, num_groups
    )
    r0_bs0, r0_bs1, r0_bs2, r0_bs3 = _load_bscales_vec(bscale_u8_ptr, n0_safe, num_groups)
    r0_we0, r0_wo0, r0_we1, r0_wo1, r0_we2, r0_wo2 = _prefetch_3_blocks(
        bs_u32_ptr, r0_rw_2d, r0_wpb64_2d, r0_loff
    )

    # Phase 1: Register-only wave32 ConvRot H4(256) + INT8 quant into compact LDS.
    smem_lay_2d: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_lay_1d: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [n_passes * nw, 32], smem_lay_2d)
    smem_wmax0 = gl.allocate_shared_memory(gl.float32, [32], smem_lay_1d)
    smem_wmax1 = gl.allocate_shared_memory(gl.float32, [32], smem_lay_1d)

    local_row_2d = w_2d // num_groups
    grp_2d = w_2d % num_groups
    p0, xs0, xs1, xs2, xs3 = _rotquant_pass(
        x_ptr, local_row_2d, rows, grp_2d, t_2d, smem_wmax0, in_features, nw, num_groups, t_layout
    )
    smem_xq.slice(0, nw, dim=0).store(p0)
    if n_passes >= 2:
        p1, a_s0, a_s1, _, _ = _rotquant_pass(
            x_ptr,
            local_row_2d + rows_parallel,
            rows,
            grp_2d,
            t_2d,
            smem_wmax1,
            in_features,
            nw,
            num_groups,
            t_layout,
        )
        smem_xq.slice(nw, nw, dim=0).store(p1)
        if rows_parallel == 1:
            xs1 = a_s0
        else:
            xs2, xs3 = a_s0, a_s1
    gl.barrier()

    # Phase 2: Each warp decodes rows_per_warp independent output rows reading x_q from LDS.
    out_stride = out_features.to(gl.int64)
    for r in range(rows_per_warp):
        n_valid, n_safe, ne_1d, wpb_2d, wpb64_2d, sb_2d, row_w_2d, lane_off = _load_row_meta(
            row_offsets_ptr,
            base_off,
            cta_row0 + r * nw + w_ids,
            out_features,
            t_2d,
            z_i32,
            z_i64,
            num_groups,
        )
        if r == 0:
            bs0, bs1, bs2, bs3 = r0_bs0, r0_bs1, r0_bs2, r0_bs3
            we0, wo0, we1, wo1, we2, wo2 = r0_we0, r0_wo0, r0_we1, r0_wo1, r0_we2, r0_wo2
        else:
            bs0, bs1, bs2, bs3 = _load_bscales_vec(bscale_u8_ptr, n_safe, num_groups)
            we0, wo0, we1, wo1, we2, wo2 = _prefetch_3_blocks(
                bs_u32_ptr, row_w_2d, wpb64_2d, lane_off
            )

        le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(
            t_2d * 4, sb_2d, wpb_2d, 256, True, False
        )
        le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(
            t_2d * 4 + 2, sb_2d, wpb_2d, 256, True, False
        )
        acc0 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
        acc1 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
        acc2 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
        acc3 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)

        for kb in gl.static_range(num_groups):
            we_n, wo_n = we0, wo0
            if kb + 3 < num_groups:
                we_n, wo_n = _load_block_b64_2d(
                    bs_u32_ptr, row_w_2d + (kb + 3) * wpb64_2d, lane_off
                )
            sc_k = _extract_u8_k(bs0, bs1, bs2, bs3, kb)[:, None] + z_u8
            p0a, p0b = gluon_decode_row_groups(
                we0, wo0, sc_k,
                le_a, lo_a, odd_a, r0_a, d1_a, d1_a, d1_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                True, False, False,
            )  # fmt: skip
            x0 = smem_xq.slice(kb, 1, dim=0).load(acc_layout) + z_u64
            acc0 = gluon_dot4_i32_i8(p0a, x0.to(gl.uint32), acc0)
            acc0 = gluon_dot4_i32_i8(p0b, (x0 >> 32).to(gl.uint32), acc0)
            if block_m >= 2:
                x1 = smem_xq.slice(num_groups + kb, 1, dim=0).load(acc_layout) + z_u64
                acc1 = gluon_dot4_i32_i8(p0a, x1.to(gl.uint32), acc1)
                acc1 = gluon_dot4_i32_i8(p0b, (x1 >> 32).to(gl.uint32), acc1)
            if block_m >= 3:
                x2 = smem_xq.slice(2 * num_groups + kb, 1, dim=0).load(acc_layout) + z_u64
                acc2 = gluon_dot4_i32_i8(p0a, x2.to(gl.uint32), acc2)
                acc2 = gluon_dot4_i32_i8(p0b, (x2 >> 32).to(gl.uint32), acc2)
            if block_m >= 4:
                x3 = smem_xq.slice(3 * num_groups + kb, 1, dim=0).load(acc_layout) + z_u64
                acc3 = gluon_dot4_i32_i8(p0a, x3.to(gl.uint32), acc3)
                acc3 = gluon_dot4_i32_i8(p0b, (x3 >> 32).to(gl.uint32), acc3)
            if ((kb + 1) % 4 == 0) and kb < num_groups - 1:
                acc0 = _fence_i32(acc0)
                if block_m >= 2:
                    acc1 = _fence_i32(acc1)
                if block_m >= 3:
                    acc2 = _fence_i32(acc2)
                if block_m >= 4:
                    acc3 = _fence_i32(acc3)
            we0, wo0 = we1, wo1
            we1, wo1 = we2, wo2
            we2, wo2 = we_n, wo_n

        rs0 = gl.load(rscale_ptr + n_safe)
        bias_val = gl.load(bias_ptr + n_safe).to(gl.float32) if has_bias else gl.zeros_like(rs0)
        n_safe_64 = n_safe.to(gl.int64)
        for mi in gl.static_range(block_m):
            acc = acc0 if mi == 0 else acc1 if mi == 1 else acc2 if mi == 2 else acc3
            xs = xs0 if mi == 0 else xs1 if mi == 1 else xs2 if mi == 2 else xs3
            tot = gl.where(ne_1d, gl.sum(acc, axis=1), 0)
            val = (tot.to(gl.float32) * xs) * rs0 + bias_val
            gl.store(
                out_ptr + mi * out_stride + n_safe_64,
                val.to(out_ptr.dtype.element_ty),
                mask=n_valid & (mi < rows),
            )


def launch_fused_rotquant_gemv(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    schedule: Rdna4FusedRotQuantGemvSchedule,
) -> bool:
    """Launch the single-kernel RDNA4 fused rotate+quant+Trellis GEMV if pointer-aligned."""
    if bitstreams.data_ptr() % 8 != 0 or bitstreams.numel() < 8 or block_scales.data_ptr() % 4 != 0:
        return False

    rows, in_features = input_2d.shape
    out_features = block_scales.shape[0]
    bias_arg = bias if bias is not None else output
    fence_opts = lds_only_fence_options(True)
    with device_context(input_2d.device):
        trellis_fused_rotquant_gemv_kernel[(schedule.grid_n,)](
            input_2d,
            bitstreams.view(-1),
            block_scales,
            scale.reshape(-1),
            bias_arg,
            row_offsets,
            output,
            rows,
            out_features,
            schedule.rows_per_warp,
            in_features=in_features,
            block_m=schedule.block_m,
            nw=schedule.num_warps,
            has_bias=(bias is not None),
            num_warps=schedule.num_warps,
            **fence_opts,
        )
    return True


def compile_fused_rotquant_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4FusedRotQuantGemvSchedule,
    in_features: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 single-launch fused rotate+quant+Trellis GEMV offline."""
    in_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = in_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    signature = {
        "x_ptr": in_ty,
        "bs_u8_ptr": "*u8",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "row_offsets_ptr": "*i32",
        "out_ptr": in_ty,
        "rows": "i32",
        "out_features": "i32",
        "rows_per_warp": "i32",
    }
    constexprs: dict[str, object] = {
        "in_features": in_features,
        "block_m": schedule.block_m,
        "nw": schedule.num_warps,
        "has_bias": bias_dtype is not None,
    }
    attrs = {
        (trellis_fused_rotquant_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    options: dict[str, object] = {
        "num_warps": schedule.num_warps,
        **lds_only_fence_options(True),
    }
    return compile_fn(
        GluonASTSource(
            trellis_fused_rotquant_gemv_kernel,
            signature,
            constexprs=constexprs,
            attrs=attrs,
        ),
        target,
        options,
    )


__all__ = [
    "compile_fused_rotquant_gemv",
    "launch_fused_rotquant_gemv",
    "trellis_fused_rotquant_gemv_kernel",
]

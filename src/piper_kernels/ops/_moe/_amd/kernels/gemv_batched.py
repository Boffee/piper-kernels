"""Pure AMD RDNA4 multi-warp batched Gluon W8A8 Trellis MoE GEMV kernel."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton._amd.gluon_wave32 import fence_accs, gluon_wave32_basis, load_xq_smem_m
from piper_kernels._triton.primitives import arrive_last_cta
from piper_kernels.weights.trellis._amd.b64 import (
    decode_b64_dot4_m,
    decode_b64_pair,
    decode_lds_half,
    load_b64_evict,
    load_b64_row_meta,
    load_bscales_packed,
    load_validated_row_meta,
    load_validated_slot_base,
)
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_int8_dot4_gemv_accumulate_k_blocks,
    gluon_step_bits_v2_2,
)
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8

from ...kernels._tile_helpers import _gluon_reduce_splitk_rows, _load_tile_lanes

BATCHED_SHORT_WARPS = 4
BATCHED_SHORT_ROWS_PER_WARP = 4
BATCHED_GENERAL_WARPS = 4

_MODE_SHORT = 0
_MODE_LDS = 1
_MODE_GENERAL = 2


@gluon.jit
def _store_one_row_lane(
    acc, ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base, pair_id, m_id,
    write_raw_int32: gl.constexpr, use_cg: gl.constexpr = False,
):  # fmt: skip
    red = gl.where(ne, gl.sum(acc, axis=1), 0)
    off = (split_base + pair_id.to(gl.int64)) * out_i64 + row_safe
    if write_raw_int32:
        gl.store(output_ptr + off, red, mask=row_ok, cache_modifier=".cg" if use_cg else None)
    else:
        xs = gl.load(x_scale_ptr + m_id.to(gl.int64)).to(gl.float32)
        val = (red.to(gl.float32) * xs) * rs
        gl.store(output_ptr + off, val.to(output_ptr.dtype.element_ty), mask=row_ok)


@gluon.jit
def _store_row_m(
    accs, ne, x_scale_ptr, row_scale_ptr, output_ptr,
    slot, rscale_slot_stride, row_safe, row_ok, out_features, num_pairs, pid_k,
    ps, ms, vs,
    active_m: gl.constexpr, write_raw_int32: gl.constexpr,
    is_splitk: gl.constexpr, use_cg: gl.constexpr = False,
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
    for mi in gl.static_range(active_m):
        if mi == 0 or vs[mi]:
            _store_one_row_lane(
                accs[mi], ne, x_scale_ptr, rs, output_ptr, row_safe, row_ok, out_i64, split_base,
                ps[mi], ms[mi], write_raw_int32, use_cg,
            )  # fmt: skip


# ---------------------------------------------------------------------------
# Mode 0: Short-K (bs=256, bpr in 1..3), 4w x 4rpw, 1-barrier 512B/1KB-LDS store
# ---------------------------------------------------------------------------
@gluon.jit
def _stash_short_row(smem_out, slot_r: gl.constexpr, accs, ne, active_m: gl.constexpr):
    for mi in gl.static_range(active_m):
        smem_out.slice(mi * 32 + slot_r * 4, 4, dim=0).store(
            gl.where(ne, gl.sum(accs[mi], axis=1), 0)
        )


@gluon.jit
def _flush_short_chunk(
    smem_out, chunk_idx: gl.constexpr, x_scale_ptr, rs, output_ptr, out_features,
    ps, ms, vs, w_ids, col, col_ok,
    smem_rows: gl.constexpr, active_m: gl.constexpr, write_raw_int32: gl.constexpr,
):  # fmt: skip
    """Emit one coalesced 4-token x 16-column store pass from ``smem_out``."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    base_m: gl.constexpr = chunk_idx * 4
    vals = smem_out.reshape((smem_rows, 32)).slice(base_m, 4, dim=0).load(acc_layout)
    p_w = gl.full((4,), 0, gl.int32, layout=w_ids.type.layout) + ps[base_m]
    v_w = (w_ids == 0) & (True if base_m == 0 else vs[base_m])
    for wi in gl.static_range(1, 4):
        if active_m > base_m + wi:
            p_w = gl.where(w_ids == wi, ps[base_m + wi], p_w)
            v_w = v_w | ((w_ids == wi) & vs[base_m + wi])
    mask = v_w[:, None] & col_ok
    off = p_w[:, None].to(gl.int64) * out_features.to(gl.int64) + col.to(gl.int64)
    if write_raw_int32:
        gl.store(output_ptr + off, vals, mask=mask)
    else:
        m_w = gl.full((4,), 0, gl.int32, layout=w_ids.type.layout) + ms[base_m]
        for wi in gl.static_range(1, 4):
            if active_m > base_m + wi:
                m_w = gl.where(w_ids == wi, ms[base_m + wi], m_w)
        xs_w = gl.load(x_scale_ptr + m_w.to(gl.int64), mask=v_w, other=0.0).to(gl.float32)
        out_val = (vals.to(gl.float32) * xs_w[:, None]) * rs
        gl.store(output_ptr + off, out_val.to(output_ptr.dtype.element_ty), mask=mask)


@gluon.jit
def _flush_short_smem(
    smem_out, x_scale_ptr, row_scale_ptr, output_ptr,
    slot, rscale_slot_stride, n0, out_features,
    ps, ms, vs, w_ids, t_2d,
    smem_rows: gl.constexpr, active_m: gl.constexpr, write_raw_int32: gl.constexpr,
):  # fmt: skip
    """Single barrier, then warp ``w`` emits coalesced 16-column stores for up to 8 tokens."""
    gl.barrier()
    col = n0 + t_2d
    col_ok = (t_2d < 16) & (col < out_features)
    col_safe = gl.minimum(col, out_features - 1).to(gl.int64)
    rs = (
        gl.full((), 0.0, gl.float32)
        if write_raw_int32
        else gl.load(
            row_scale_ptr + slot * rscale_slot_stride + col_safe,
            mask=col_ok,
            other=0.0,
        ).to(gl.float32)
    )
    _flush_short_chunk(
        smem_out, 0, x_scale_ptr, rs, output_ptr, out_features,
        ps, ms, vs, w_ids, col, col_ok, smem_rows, active_m, write_raw_int32,
    )  # fmt: skip
    if active_m > 4:
        _flush_short_chunk(
            smem_out, 1, x_scale_ptr, rs, output_ptr, out_features,
            ps, ms, vs, w_ids, col, col_ok, smem_rows, active_m, write_raw_int32,
        )  # fmt: skip


@gluon.jit
def _decode_b64_dot4_stream(
    w01, sc, xq_u64, m64s, t_1d, k_u64: gl.constexpr, blk_off: gl.constexpr,
    le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
    accs, active_m: gl.constexpr,
):  # fmt: skip
    """Decode one 256-weight block and stream ``x_q`` from L1D per token to cap VGPRs."""
    pa, pb = decode_b64_pair(w01, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b)
    out = ()
    for mi in gl.static_range(active_m):
        x = gl.load(xq_u64 + m64s[mi] * k_u64 + blk_off + t_1d)[None, :]
        a = gluon_dot4_i32_i8(pa, x.to(gl.uint32), accs[mi])
        a = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), a)
        out += (a,)
    return out


@gluon.jit
def _decode_and_stash_short(
    smem_out, slot_r: gl.constexpr, w0, w1, sc0, sc1, sb, wpb, ne,
    xs0, xs1, t_2d, init_accs, bpr: gl.constexpr, active_m: gl.constexpr,
):  # fmt: skip
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    accs = decode_b64_dot4_m(
        w0, sc0, xs0, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
        init_accs, active_m,
    )  # fmt: skip
    if bpr == 2:
        accs = decode_b64_dot4_m(
            w1, sc1, xs1, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
            accs, active_m,
        )  # fmt: skip
    _stash_short_row(smem_out, slot_r, accs, ne, active_m)


@gluon.jit
def _decode_bpr1_4burst_smem(
    bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
    sob, boff, sbase, vbase, blk_slot, n0, w_ids, out_features,
    xs0, t_2d, z_i32, z_i64, z_u8, init_accs, active_m: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    """Issue all 4 rows' cold-DRAM loads simultaneously for ``bpr == 1``, then decode and stash."""
    r64s, nes_t, rws, loffs, wpbs_t, sbs_t = (), (), (), (), (), ()
    for slot_r in gl.static_range(4):
        _, r64, ne, rw, loff, wpb, _, sb = load_b64_row_meta(
            row_offsets_ptr, sob, n0 + slot_r * 4 + w_ids, out_features, boff, sbase, vbase, 1,
            t_2d, z_i32, z_i64, True, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        r64s += (r64,)
        nes_t += (ne,)
        rws += (rw,)
        loffs += (loff,)
        wpbs_t += (wpb,)
        sbs_t += (sb,)
    ws_t, scs_t = (), ()
    for slot_r in gl.static_range(4):
        ws_t += (load_b64_evict(bs_u32, rws[slot_r] + loffs[slot_r]),)
    for slot_r in gl.static_range(4):
        scs_t += (gl.load(block_scales_ptr + blk_slot + r64s[slot_r])[:, None] + z_u8,)
    for slot_r in gl.static_range(4):
        _decode_and_stash_short(
            smem_out, slot_r, ws_t[slot_r], ws_t[slot_r], scs_t[slot_r], scs_t[slot_r],
            sbs_t[slot_r], wpbs_t[slot_r], nes_t[slot_r], xs0, xs0, t_2d, init_accs, 1, active_m,
        )  # fmt: skip


@gluon.jit
def _decode_bpr2_pair_smem(
    bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
    sob, boff, sbase, vbase, blk_slot, r_a, r_b, out_features,
    xs0, xs1, t_2d, z_i32, z_i64, z_u8, init_accs,
    slot_a: gl.constexpr, slot_b: gl.constexpr, active_m: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    """Issue 2 rows (4 blocks) together for ``bpr == 2``, decode, and stash to ``smem_out``."""
    _, ra_64, ne_a, rw_a, loff_a, wpb_a, wpb_a64, sb_a = load_b64_row_meta(
        row_offsets_ptr, sob, r_a, out_features, boff, sbase, vbase, 2, t_2d, z_i32, z_i64, True,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    _, rb_64, ne_b, rw_b, loff_b, wpb_b, wpb_b64, sb_b = load_b64_row_meta(
        row_offsets_ptr, sob, r_b, out_features, boff, sbase, vbase, 2, t_2d, z_i32, z_i64, True,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    pa_bs, pb_bs = bs_u32 + rw_a, bs_u32 + rw_b
    wa0, wa1 = load_b64_evict(pa_bs, loff_a), load_b64_evict(pa_bs + wpb_a64, loff_a)
    wb0, wb1 = load_b64_evict(pb_bs, loff_b), load_b64_evict(pb_bs + wpb_b64, loff_b)
    blka, blkb = blk_slot + ra_64 * 2, blk_slot + rb_64 * 2
    sca0 = gl.load(block_scales_ptr + blka)[:, None] + z_u8
    sca1 = gl.load(block_scales_ptr + blka + 1)[:, None] + z_u8
    scb0 = gl.load(block_scales_ptr + blkb)[:, None] + z_u8
    scb1 = gl.load(block_scales_ptr + blkb + 1)[:, None] + z_u8
    _decode_and_stash_short(
        smem_out, slot_a, wa0, wa1, sca0, sca1, sb_a, wpb_a, ne_a,
        xs0, xs1, t_2d, init_accs, 2, active_m,
    )  # fmt: skip
    _decode_and_stash_short(
        smem_out, slot_b, wb0, wb1, scb0, scb1, sb_b, wpb_b, ne_b,
        xs0, xs1, t_2d, init_accs, 2, active_m,
    )  # fmt: skip


@gluon.jit
def _decode_short_row_smem(
    bs_u32, block_scales_ptr, row_offsets_ptr, xq_u64, smem_out,
    sob, boff, sbase, vbase, blk_slot, row_idx, out_features,
    m64s, t_1d, t_2d, z_i32, z_i64, z_u8, init_accs,
    slot_r: gl.constexpr, bpr: gl.constexpr, active_m: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    """1-row streaming decode for ``bpr == 3`` or ``active_m > 4`` keeping VGPRs bounded."""
    k_u64: gl.constexpr = bpr * 32
    _, r64, ne, rw, loff, wpb, wpb64, sb = load_b64_row_meta(
        row_offsets_ptr, sob, row_idx, out_features, boff, sbase, vbase, bpr,
        t_2d, z_i32, z_i64, True, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    blk = blk_slot + r64 * bpr
    row_bs = bs_u32 + rw
    w0 = load_b64_evict(row_bs, loff)
    w1 = load_b64_evict(row_bs + wpb64, loff) if bpr >= 2 else w0
    sc0 = gl.load(block_scales_ptr + blk)[:, None] + z_u8
    sc1 = gl.load(block_scales_ptr + blk + 1)[:, None] + z_u8 if bpr >= 2 else sc0
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    accs = init_accs
    for kb in gl.static_range(bpr):
        accs = _decode_b64_dot4_stream(
            w0, sc0, xq_u64, m64s, t_1d, k_u64, kb * 32,
            le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b,
            accs, active_m,
        )  # fmt: skip
        if kb < bpr - 1:
            accs = fence_accs(accs, active_m)
        if kb == 0 and bpr == 3:
            w2 = load_b64_evict(row_bs + 2 * wpb64, loff)
            sc2 = gl.load(block_scales_ptr + blk + 2)[:, None] + z_u8
            w0, sc0 = w1, sc1
            w1, sc1 = w2, sc2
        elif kb < bpr - 1:
            w0, sc0 = w1, sc1
    _stash_short_row(smem_out, slot_r, accs, ne, active_m)


@gluon.jit
def _run_batched_short(
    bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, x_scale_ptr, output_ptr,
    smem_out, sob, boff, sbase, vbase, blk_slot, slot, rscale_slot_stride,
    n0, w_ids, out_features, ps, ms, vs,
    t_1d, t_2d, z_i32, z_i64, z_u8,
    bpr: gl.constexpr, smem_rows: gl.constexpr, active_m: gl.constexpr,
    write_raw_int32: gl.constexpr, uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    m64s = ()
    init_accs = ()
    for mi in gl.static_range(active_m):
        m64s += (ms[mi].to(gl.int64),)
        init_accs += (z_i32,)

    if bpr <= 2 and active_m <= 4:
        k_u64: gl.constexpr = bpr * 32
        xs0 = ()
        for mi in gl.static_range(active_m):
            xs0 += (gl.load(xq_u64 + m64s[mi] * k_u64 + t_1d)[None, :],)
        if bpr == 1:
            _decode_bpr1_4burst_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0, w_ids, out_features,
                xs0, t_2d, z_i32, z_i64, z_u8, init_accs, active_m,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
        else:
            xs1 = ()
            for mi in gl.static_range(active_m):
                xs1 += (gl.load(xq_u64 + m64s[mi] * k_u64 + 32 + t_1d)[None, :],)
            _decode_bpr2_pair_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0 + w_ids, n0 + 4 + w_ids, out_features,
                xs0, xs1, t_2d, z_i32, z_i64, z_u8, init_accs, 0, 1, active_m,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            _decode_bpr2_pair_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0 + 8 + w_ids, n0 + 12 + w_ids, out_features,
                xs0, xs1, t_2d, z_i32, z_i64, z_u8, init_accs, 2, 3, active_m,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
    else:
        for slot_r in gl.static_range(4):
            _decode_short_row_smem(
                bs_u32, block_scales_ptr, row_offsets_ptr, xq_u64, smem_out,
                sob, boff, sbase, vbase, blk_slot, n0 + slot_r * 4 + w_ids, out_features,
                m64s, t_1d, t_2d, z_i32, z_i64, z_u8, init_accs, slot_r, bpr, active_m,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
    _flush_short_smem(
        smem_out, x_scale_ptr, row_scale_ptr, output_ptr,
        slot, rscale_slot_stride, n0, out_features,
        ps, ms, vs, w_ids, t_2d, smem_rows, active_m, write_raw_int32,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Mode 1: Wide-K LDS (bs=256, bpr in 4..16), 4w/8w, <=16KB LDS, 3-blk prefetch
# ---------------------------------------------------------------------------
@gluon.jit
def _run_batched_lds(
    bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, x_scale_ptr, output_ptr,
    smem_xq, sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride, row0, out_features,
    ps, ms, vs, t_2d, w_2d, z_i32, z_i64, z_u8, z_u64,
    bpr: gl.constexpr, smem_bpr: gl.constexpr, nw: gl.constexpr,
    active_m: gl.constexpr, write_raw_int32: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    row_ok, row_safe, ne, rw, loff, wpb, wpb64, sb = load_b64_row_meta(
        row_offsets_ptr, sob, row0, out_features, boff, sbase, vbase, bpr, t_2d, z_i32, z_i64, True,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    base = rw + loff
    w0 = load_b64_evict(bs_u32, base)
    w1 = load_b64_evict(bs_u32, base + wpb64)
    w2 = load_b64_evict(bs_u32, base + 2 * wpb64)
    # Cap LDS at 16 KiB (64 x 32 u64) so bpr in 9..16 at block_m == 8 retains 32 waves/CU.
    split_two: gl.constexpr = (active_m > 4) and (bpr > 8)
    stage_bpr: gl.constexpr = 8 if split_two else smem_bpr
    first_blks: gl.constexpr = 8 if split_two else bpr
    load_xq_smem_m(smem_xq, xq_u64, ms, w_2d, t_2d, bpr, stage_bpr, nw, active_m, 0, first_blks)
    bscale_u32 = block_scales_ptr.to(gl.pointer_type(gl.uint32))
    bs0, bs1, bs2, bs3 = load_bscales_packed(
        block_scales_ptr, bscale_u32, bs_slot + row_safe * bpr, bpr
    )
    gl.barrier()

    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    init_accs = ()
    for _ in gl.static_range(active_m):
        init_accs += (z_i32,)

    if split_two:
        w0, w1, w2, accs = decode_lds_half(
            bs_u32, base, wpb64, smem_xq,
            w0, w1, w2, bs0, bs1, bs2, bs3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            init_accs, z_u8, z_u64,
            acc_layout, 8, 0, 8, bpr, active_m, 1, True, smem_kb_off=0,
        )  # fmt: skip
        gl.barrier()
        load_xq_smem_m(smem_xq, xq_u64, ms, w_2d, t_2d, bpr, 8, nw, active_m, 8, bpr - 8)
        gl.barrier()
        _, _, _, accs = decode_lds_half(
            bs_u32, base, wpb64, smem_xq,
            w0, w1, w2, bs2, bs3, bs2, bs3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            accs, z_u8, z_u64,
            acc_layout, 8, 8, bpr - 8, bpr, active_m, 1, True, smem_kb_off=0,
        )  # fmt: skip
    else:
        _, _, _, accs = decode_lds_half(
            bs_u32, base, wpb64, smem_xq,
            w0, w1, w2, bs0, bs1, bs2, bs3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            init_accs, z_u8, z_u64,
            acc_layout, smem_bpr, 0, bpr, bpr, active_m, 1, True,
        )  # fmt: skip

    zero_i32 = gl.full((), 0, gl.int32)
    _store_row_m(
        accs, ne, x_scale_ptr, row_scale_ptr, output_ptr,
        slot, rscale_slot_stride, row_safe, row_ok, out_features, zero_i32, zero_i32,
        ps, ms, vs, active_m, write_raw_int32, False,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Mode 2: General zero-LDS (bs in 64/128/256, arbitrary bpr, Split-K via L1)
# ---------------------------------------------------------------------------
@gluon.jit
def _run_batched_general(
    bitstreams_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u32, x_scale_ptr,
    output_ptr, partial_ptr, done_cnt_ptr, sob, boff, sbase, vbase, bs_slot, slot,
    rscale_slot_stride, row0, out_features, blocks_per_row, num_pairs, pid_n, pid_tile,
    pid_k, split_k, ps, ms, vs,
    block_size: gl.constexpr, nw: gl.constexpr, active_m: gl.constexpr,
    write_raw_int32: gl.constexpr, is_splitk: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    row_ok = row0 < out_features
    row_safe = gl.minimum(row0, out_features - 1).to(gl.int64)
    bpr64 = blocks_per_row.to(gl.int64)
    ne, row_base0, wb, eff_sb = load_validated_row_meta(
        row_offsets_ptr, sob, row_safe, boff, sbase, vbase & row_ok, bpr64, block_size,
        has_slot=True, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    blk_row = bs_slot + row_safe * bpr64
    m64s = ()
    for mi in gl.static_range(active_m):
        m64s += (ms[mi].to(gl.int64),)
    accs = gluon_int8_dot4_gemv_accumulate_k_blocks(
        xq_u32, bitstreams_ptr, block_scales_ptr,
        blk_row, row_base0, wb, eff_sb, ne,
        m64s, pid_k, blocks_per_row, split_k,
        block_size=block_size, block_m=active_m, is_splitk=is_splitk, unroll_k=1, nw=nw,
    )  # fmt: skip
    fuse_splitk: gl.constexpr = is_splitk and (not write_raw_int32)
    _store_row_m(
        accs, ne, x_scale_ptr, row_scale_ptr,
        partial_ptr if fuse_splitk else output_ptr,
        slot, rscale_slot_stride, row_safe, row_ok, out_features, num_pairs, pid_k,
        ps, ms, vs,
        active_m, write_raw_int32 or fuse_splitk, is_splitk, fuse_splitk,
    )  # fmt: skip
    if fuse_splitk:
        n_tiles = (out_features + nw - 1) // nw
        tile_id = pid_tile.to(gl.int64) * n_tiles + pid_n
        if arrive_last_cta(done_cnt_ptr + tile_id, split_k, "hip", reset_on_last=True):
            rs_last = gl.load(
                row_scale_ptr + slot * rscale_slot_stride + row_safe, mask=row_ok, other=0.0
            ).to(gl.float32)
            out64 = out_features.to(gl.int64)
            red_acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
            _gluon_reduce_splitk_rows(
                partial_ptr, x_scale_ptr, rs_last, output_ptr, row_safe, row_ok,
                gl.zeros((nw, 32), dtype=gl.int32, layout=red_acc_layout),
                out64, num_pairs.to(gl.int64) * out64, split_k,
                ps, ms, vs, active_m,
            )  # fmt: skip


# ---------------------------------------------------------------------------
# Unified multi-warp batched entrypoint (compile-time mode + uniform 1/2/4/8)
# ---------------------------------------------------------------------------
@gluon.jit
def _dispatch_batched_mode(
    xq_u32_ptr, x_scale_ptr, bitstreams_ptr, bs_u32, block_scales_ptr, row_scale_ptr,
    row_offsets_ptr, output_ptr, partial_ptr, done_cnt_ptr, smem, sob, boff, sbase, vbase,
    bs_slot, slot, rscale_slot_stride, n0, row0, out_features, blocks_per_row, num_pairs,
    pid_n, pid_tile, pid_k, split_k, ps, ms, vs,
    t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
    mode: gl.constexpr, block_size: gl.constexpr, bpr: gl.constexpr, smem_bpr: gl.constexpr,
    smem_short_rows: gl.constexpr, nw: gl.constexpr, active_m: gl.constexpr,
    write_raw_int32: gl.constexpr, is_splitk: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    if mode == 0:
        _run_batched_short(
            bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr,
            xq_u32_ptr.to(gl.pointer_type(gl.uint64)), x_scale_ptr, output_ptr, smem,
            sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride, n0, w_ids, out_features,
            ps, ms, vs, t_1d, t_2d, z_i32, z_i64, z_u8, bpr, smem_short_rows, active_m,
            write_raw_int32, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
    elif mode == 1:
        _run_batched_lds(
            bs_u32, block_scales_ptr, row_scale_ptr, row_offsets_ptr,
            xq_u32_ptr.to(gl.pointer_type(gl.uint64)), x_scale_ptr, output_ptr, smem,
            sob, boff, sbase, vbase, bs_slot, slot, rscale_slot_stride, row0, out_features,
            ps, ms, vs, t_2d, w_2d, z_i32, z_i64, z_u8, z_u64, bpr, smem_bpr, nw, active_m,
            write_raw_int32, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
    else:
        _run_batched_general(
            bitstreams_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u32_ptr,
            x_scale_ptr, output_ptr, partial_ptr, done_cnt_ptr, sob, boff, sbase, vbase, bs_slot,
            slot, rscale_slot_stride, row0, out_features, blocks_per_row, num_pairs, pid_n,
            pid_tile, pid_k, split_k, ps, ms, vs,
            block_size, nw, active_m, write_raw_int32, is_splitk,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "top_k",
        "grid_tiles",
        "blocks_per_row",
        "num_pairs",
        "split_k",
    ]
)
def moe_trellis_int8_batched_amd_kernel(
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
    partial_ptr,
    done_cnt_ptr,
    out_features,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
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
    has_row_offsets: gl.constexpr = True,
):
    """Unified multi-warp batched RDNA4 Trellis v4 W8A8 MoE GEMV (short / LDS / general)."""
    gl.static_assert((block_m == 2) | (block_m == 4) | (block_m == 8))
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
    ps, vs, ms = _load_tile_lanes(
        tile_pair_ids_ptr, pair_base, p0, m0, top_k, per_expert_input, block_m, True
    )

    t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64 = gluon_wave32_basis(nw)
    row0 = n0 + w_ids
    min_slot_bytes: gl.constexpr = 8 if block_size == 256 else 4
    sob, boff, vbase, sbase = load_validated_slot_base(
        slot_offsets_ptr, row_offsets_ptr, slot, roff_slot_stride,
        bitstreams_bytes - min_slot_bytes, True, block_size,
        slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    bs_u32 = bitstreams_ptr.to(gl.pointer_type(gl.uint32))
    bs_slot = slot * bscale_slot_stride
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)

    smem_bpr: gl.constexpr = 4 if bpr <= 4 else (8 if bpr <= 8 else 16)
    smem_short_rows: gl.constexpr = 4 if block_m <= 4 else 8
    smem_lds_rows: gl.constexpr = 64 if (block_m * smem_bpr > 64) else (block_m * smem_bpr)
    if mode == 0:
        smem = gl.allocate_shared_memory(
            gl.int32, [smem_short_rows * 32], gl.SwizzledSharedLayout(1, 1, 1, [0])
        )
    elif mode == 1:
        smem = gl.allocate_shared_memory(
            gl.uint64, [smem_lds_rows, 32], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
    else:
        smem = 0

    if not vs[1]:
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bitstreams_ptr, bs_u32, block_scales_ptr, row_scale_ptr,
            row_offsets_ptr, output_ptr, partial_ptr, done_cnt_ptr, smem, sob, boff, sbase, vbase,
            bs_slot, slot, rscale_slot_stride, n0, row0, out_features, blocks_per_row, num_pairs,
            pid_n, pid_tile, pid_k, split_k, ps, ms, (True,),
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, smem_short_rows, nw, 1, write_raw_int32, is_splitk,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
    elif (block_m == 2) or (not vs[2]):
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bitstreams_ptr, bs_u32, block_scales_ptr, row_scale_ptr,
            row_offsets_ptr, output_ptr, partial_ptr, done_cnt_ptr, smem, sob, boff, sbase, vbase,
            bs_slot, slot, rscale_slot_stride, n0, row0, out_features, blocks_per_row, num_pairs,
            pid_n, pid_tile, pid_k, split_k, ps, ms, (True, vs[1]),
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, smem_short_rows, nw, 2, write_raw_int32, is_splitk,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
    elif (block_m <= 4) or (not vs[4]):
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bitstreams_ptr, bs_u32, block_scales_ptr, row_scale_ptr,
            row_offsets_ptr, output_ptr, partial_ptr, done_cnt_ptr, smem, sob, boff, sbase, vbase,
            bs_slot, slot, rscale_slot_stride, n0, row0, out_features, blocks_per_row, num_pairs,
            pid_n, pid_tile, pid_k, split_k, ps, ms, (True, True, vs[2], vs[3]),
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, smem_short_rows, nw, 4, write_raw_int32, is_splitk,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
    else:
        _dispatch_batched_mode(
            xq_u32_ptr, x_scale_ptr, bitstreams_ptr, bs_u32, block_scales_ptr, row_scale_ptr,
            row_offsets_ptr, output_ptr, partial_ptr, done_cnt_ptr, smem, sob, boff, sbase, vbase,
            bs_slot, slot, rscale_slot_stride, n0, row0, out_features, blocks_per_row, num_pairs,
            pid_n, pid_tile, pid_k, split_k,
            ps, ms, (True, True, True, True, True, vs[5], vs[6], vs[7]),
            t_1d, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            mode, block_size, bpr, smem_bpr, smem_short_rows, nw, 8, write_raw_int32, is_splitk,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip

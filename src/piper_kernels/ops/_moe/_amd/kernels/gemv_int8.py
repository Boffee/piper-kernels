"""Pure AMD RDNA4 wave32 Gluon ``v_dot4_i32_i8`` Trellis MoE GEMV kernels."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._input_activations.gated_rounding import (
    gluon_swiglu,
    round_logical_dtype,
)
from piper_kernels._triton._amd.gluon_wave32 import fence_i32, gluon_wave32_basis, load_xq_smem_m
from piper_kernels._triton.primitives import arrive_last_cta
from piper_kernels.weights.trellis._amd.b64 import (
    decode_b64_dot4_m,
    extract_u8,
    load_b64_evict,
    load_b64_row_meta,
    load_bscales_packed,
    load_row_offset_span,
    load_validated_row_meta,
    load_validated_slot_base,
    prep_b64_row_2d,
)
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_int8_dot4_gemv_accumulate_k_blocks,
    gluon_step_bits_v2_2,
)

from ...kernels._tile_helpers import (
    _gluon_reduce_splitk_rows,
    _gluon_resolve_slot,
    _gluon_unpack_2d_tile_pid,
    _load_tile_lanes,
)

FUSED_DOWN_COOP_WARPS_K = 4
FUSED_DOWN_COOP_ROWS_PER_CTA = 4
M1_UP_LDS_WARPS = 4


@gluon.jit
def _store_moe_int8_row(
    acc,
    x_scale_ptr,
    row_scale_ptr,
    output_ptr,
    slot,
    rscale_slot_stride,
    m_idx,
    safe_pair,
    pair_valid,
    pid_k,
    pid_n,
    n_valid,
    num_pairs,
    out_features,
    write_raw_int32: gl.constexpr,
    is_splitk: gl.constexpr,
    use_cg: gl.constexpr = False,
):
    """Finalize one MoE output scalar for ``(safe_pair, pid_n)`` or store Split-K INT32 partial."""
    total_i32 = gl.sum(acc, axis=0)
    valid = n_valid & pair_valid
    if write_raw_int32:
        base = (pid_k.to(gl.int64) * num_pairs.to(gl.int64) + safe_pair) if is_splitk else safe_pair
        gl.store(
            output_ptr + base * out_features + pid_n,
            total_i32,
            mask=valid,
            cache_modifier=".cg" if use_cg else None,
        )
    else:
        xs = gl.load(x_scale_ptr + m_idx, mask=pair_valid, other=0.0).to(gl.float32)
        rs = gl.load(row_scale_ptr + slot * rscale_slot_stride + pid_n, mask=n_valid, other=0.0).to(
            gl.float32
        )
        val = (total_i32.to(gl.float32) * xs) * rs
        gl.store(
            output_ptr + safe_pair * out_features + pid_n,
            val.to(output_ptr.dtype.element_ty),
            mask=valid,
        )


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "grid_tiles",
        "split_k",
    ]
)
def moe_trellis_int8_dot4_gemv_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    expert_to_slot_ptr,
    tile_slots_ptr,
    tile_pair_ids_ptr,
    output_ptr,
    partial_ptr,
    done_cnt_ptr,
    out_features,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    grid_tiles,
    split_k,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    batched: gl.constexpr,
    has_slot_map: gl.constexpr,
    per_expert_input: gl.constexpr,
    is_splitk: gl.constexpr,
    unroll_k: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Fused RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Split-K W8A8 MoE GEMV."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))
    gl.static_assert(batched or (block_m == 1))

    pid_n, pid_tile = _gluon_unpack_2d_tile_pid(out_features)
    if pid_tile >= grid_tiles:
        return
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    n0 = pid_n
    n0_in = n0 < out_features
    n0_safe = gl.minimum(n0, out_features - 1)

    if batched:
        slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
        if slot < 0:
            return
        pair_base = pid_tile.to(gl.int64) * block_m
        p0 = gl.load(tile_pair_ids_ptr + pair_base).to(gl.int64)
        if p0 < 0:
            return
        m0 = p0 if per_expert_input else (p0 // top_k)
        sps, vs, ms = _load_tile_lanes(
            tile_pair_ids_ptr, pair_base, p0, m0, top_k, per_expert_input, block_m, False
        )
    else:
        slot = _gluon_resolve_slot(
            topk_ids_ptr,
            expert_to_slot_ptr,
            pid_tile,
            num_experts,
            num_slots,
            has_slot_map,
        )
        if slot < 0:
            return
        sp0 = pid_tile.to(gl.int64)
        m0 = sp0 if per_expert_input else (sp0 // top_k)
        sps, vs, ms = (sp0,), (True,), (m0,)

    bpr64 = blocks_per_row.to(gl.int64)
    row_blk0 = slot * bscale_slot_stride + n0_safe.to(gl.int64) * bpr64
    min_slot_bytes: gl.constexpr = 8 if block_size == 256 else 4
    slot_off_base, base_offset, valid_base, slot_base = load_validated_slot_base(
        slot_offsets_ptr, row_offsets_ptr, slot, roff_slot_stride,
        bitstreams_bytes - min_slot_bytes, True, block_size,
        slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    ne0, row_base0, width_bytes, eff_sb = load_validated_row_meta(
        row_offsets_ptr, slot_off_base, n0_safe.to(gl.int64), base_offset, slot_base,
        valid_base & n0_in, bpr64, block_size,
        has_slot=True, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip

    accs = gluon_int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bitstreams_ptr,
        block_scales_ptr,
        row_blk0,
        row_base0,
        width_bytes,
        eff_sb,
        ne0,
        ms,
        pid_k,
        blocks_per_row,
        split_k,
        block_size=block_size,
        block_m=block_m,
        is_splitk=is_splitk,
        unroll_k=unroll_k,
        vs=vs,
        sparse_m=batched,
    )

    fuse_splitk: gl.constexpr = (not per_expert_input) and is_splitk
    write_raw_int32: gl.constexpr = per_expert_input or fuse_splitk
    store_ptr = partial_ptr if fuse_splitk else output_ptr
    for mi in gl.static_range(block_m):
        if mi == 0 or vs[mi]:
            _store_moe_int8_row(
                accs[mi], x_scale_ptr, row_scale_ptr, store_ptr, slot, rscale_slot_stride,
                ms[mi], sps[mi], vs[mi], pid_k, n0_safe, n0_in, num_pairs, out_features,
                write_raw_int32=write_raw_int32, is_splitk=is_splitk, use_cg=fuse_splitk,
            )  # fmt: skip
    if fuse_splitk:
        tile_id = pid_tile.to(gl.int64) * out_features + pid_n
        if arrive_last_cta(done_cnt_ptr + tile_id, split_k, "hip", reset_on_last=True):
            rs = gl.load(
                row_scale_ptr + slot * rscale_slot_stride + n0_safe, mask=n0_in, other=0.0
            ).to(gl.float32)
            out64 = out_features.to(gl.int64)
            lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
            _gluon_reduce_splitk_rows(
                partial_ptr, x_scale_ptr, rs, output_ptr, n0_safe.to(gl.int64), n0_in,
                gl.zeros([32], dtype=gl.int32, layout=lane_layout),
                out64, num_pairs.to(gl.int64) * out64, split_k,
                sps, ms, vs, block_m,
            )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "out_row_stride",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "top_k",
    ]
)
def moe_trellis_int8_dot4_down_fused_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_to_slot_ptr,
    output_ptr,
    out_features,
    out_row_stride,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
    num_experts,
    num_slots,
    top_k,
    block_size: gl.constexpr,
    has_slot_map: gl.constexpr,
    accumulate: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
):
    """Fused sparse-decode RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    n0 = gl.program_id(0)
    if n0 >= out_features:
        return
    row_idx = gl.program_id(1).to(gl.int64)
    n0_64 = n0.to(gl.int64)
    bpr64 = blocks_per_row.to(gl.int64)
    zero_i32 = gl.full((), 0, gl.int32)
    one_i32 = gl.full((), 1, gl.int32)
    pair_base = row_idx * top_k.to(gl.int64)

    tot0 = gl.full((), 0.0, gl.float32)
    had_hit = gl.full((), 0, gl.int32)

    min_slot_bytes: gl.constexpr = 8 if block_size == 256 else 4
    max_slot_base = bitstreams_bytes - min_slot_bytes
    for k in tl.range(top_k):
        pair_idx = pair_base + k.to(gl.int64)
        slot = _gluon_resolve_slot(
            topk_ids_ptr,
            expert_to_slot_ptr,
            pair_idx,
            num_experts,
            num_slots,
            has_slot_map,
        )
        in_scale = gl.load(x_scale_ptr + pair_idx).to(gl.float32)
        router_w = gl.load(topk_weights_ptr + pair_idx).to(gl.float32)
        if slot >= 0:
            had_hit = gl.full((), 1, gl.int32)
            row_blk0 = slot * bscale_slot_stride + n0_64 * bpr64
            # Issue all slot-dependent scalar metadata together to avoid serialized loadcnt waits.
            slot_off_base, base_offset, valid_base, slot_base = load_validated_slot_base(
                slot_offsets_ptr, row_offsets_ptr, slot, roff_slot_stride, max_slot_base, True,
                block_size, slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            rs0 = gl.load(row_scale_ptr + slot * rscale_slot_stride + n0_64).to(gl.float32)
            ne0, row_base0, width_bytes, eff_sb = load_validated_row_meta(
                row_offsets_ptr, slot_off_base, n0_64, base_offset, slot_base, valid_base,
                bpr64, block_size, has_slot=True, uniform_bpb=uniform_bpb,
                has_row_offsets=has_row_offsets,
            )  # fmt: skip

            (a0_0,) = gluon_int8_dot4_gemv_accumulate_k_blocks(
                xq_u32_ptr,
                bitstreams_ptr,
                block_scales_ptr,
                row_blk0,
                row_base0,
                width_bytes,
                eff_sb,
                ne0,
                (pair_idx,),
                zero_i32,
                blocks_per_row,
                one_i32,
                block_size=block_size,
                block_m=1,
                is_splitk=False,
                unroll_k=unroll_k,
                fast_bpr2=fast_bpr2,
            )
            tot0 = tot0 + ((gl.sum(a0_0, axis=0).to(gl.float32) * in_scale) * rs0) * router_w

    out_ptr = output_ptr + row_idx * out_row_stride.to(gl.int64) + n0_64
    if accumulate:
        if had_hit != 0:
            existing = gl.load(out_ptr).to(gl.float32)
            gl.store(out_ptr, (existing + tot0).to(output_ptr.dtype.element_ty))
    else:
        gl.store(out_ptr, tot0.to(output_ptr.dtype.element_ty))


@gluon.jit
def _load_xq_blk(xq_u64, p_base, blk_idx: gl.constexpr, t_1d, is_scalar_p: gl.constexpr):
    """Load one ``bs=256`` INT8 activation block (32 x uint64) for scalar or per-warp ``p_base``."""
    off = p_base + blk_idx * 32
    if is_scalar_p:
        return gl.load(xq_u64 + off + t_1d)[None, :]
    return gl.load(xq_u64 + off + t_1d[None, :])


@gluon.jit
def _load_expert_meta_2d(
    topk_ids_ptr,
    expert_to_slot_ptr,
    x_scale_ptr,
    topk_weights_ptr,
    slot_offsets_ptr,
    row_offsets_ptr,
    p_idx,
    k_in,
    num_experts,
    num_slots,
    max_slot_base,
    roff_slot_stride,
    bscale_slot_stride,
    rscale_slot_stride,
    has_slot_map: gl.constexpr,
    slot_byte_stride=0,
    has_row_offsets: gl.constexpr = True,
):
    """Resolve per-warp routed expert slot, scale, and base bitstream metadata."""
    raw_id = gl.load(topk_ids_ptr + p_idx).to(gl.int64)
    id_ok = (raw_id >= 0) & (raw_id < num_experts)
    if has_slot_map:
        mapped = gl.load(expert_to_slot_ptr + gl.where(id_ok, raw_id, 0)).to(gl.int64)
        slot = gl.where(id_ok & (mapped >= 0) & (mapped < num_slots), mapped, -1)
    else:
        slot = gl.where(id_ok & (raw_id < num_slots), raw_id, -1)
    hit = k_in & (slot >= 0)
    safe_slot = gl.where(hit, slot, 0)
    ir_scale = gl.load(x_scale_ptr + p_idx).to(gl.float32) * gl.load(topk_weights_ptr + p_idx).to(
        gl.float32
    )
    sob, boff, vbase, sbase = load_validated_slot_base(
        slot_offsets_ptr, row_offsets_ptr, safe_slot, roff_slot_stride, max_slot_base, hit, 256,
        slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    return (
        hit,
        ir_scale,
        sob,
        boff,
        vbase,
        sbase,
        safe_slot * bscale_slot_stride,
        safe_slot * rscale_slot_stride,
    )


@gluon.jit
def _decode_blocks_1or2(
    w0, w1, sc0, sc1, x0, x1, sb, wpb, ne, ir_rs, t_2d, z_i32, bpr: gl.constexpr
):
    """Decode 1 or 2 prefetched ``bs=256`` blocks and apply combined ``ir_scale * row_scale``."""
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    (acc,) = decode_b64_dot4_m(
        w0, sc0, (x0,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (z_i32,), 1
    )
    if bpr == 2:
        (acc,) = decode_b64_dot4_m(
            w1, sc1, (x1,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (acc,), 1
        )
    return acc.to(gl.float32) * gl.where(ne, ir_rs, 0.0)[:, None]


@gluon.jit
def _decode_row_bpr(
    bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
    sob, boff, sbase, vbase, n_row, out_features, blk_slot, rs_slot, ir_scale,
    bpr: gl.constexpr, is_scalar_p: gl.constexpr,
    uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    """Decode one output row across ``bpr in (1, 2, 3)`` ``bs=256`` blocks."""
    t_1d, t_2d, _, _, z_i32, z_i64, z_u8, _ = gluon_wave32_basis(4)
    _, n_64, ne, rw, loff, wpb, _, sb = load_b64_row_meta(
        row_offsets_ptr, sob, n_row, out_features, boff, sbase, vbase, bpr,
        t_2d, z_i32, z_i64, True, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    blk = blk_slot + n_64 * bpr
    row_bs = bs_u32_ptr + rw
    w0 = load_b64_evict(row_bs, loff)
    w1 = load_b64_evict(row_bs + wpb.to(gl.int64), loff) if bpr >= 2 else w0
    sc0 = gl.load(block_scales_ptr + blk)[:, None] + z_u8
    sc1 = gl.load(block_scales_ptr + blk + 1)[:, None] + z_u8 if bpr >= 2 else sc0
    rs = gl.load(row_scale_ptr + rs_slot + n_64).to(gl.float32)
    x0 = _load_xq_blk(xq_u64, p_base, 0, t_1d, is_scalar_p)
    if bpr <= 2:
        x1 = _load_xq_blk(xq_u64, p_base, 1, t_1d, is_scalar_p) if bpr == 2 else x0
        return _decode_blocks_1or2(
            w0, w1, sc0, sc1, x0, x1, sb, wpb, ne, ir_scale * rs, t_2d, z_i32, bpr
        )

    # bpr == 3: 1-block-ahead unrolled pipeline avoids holding all 3 bitstreams live at once.
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    (acc,) = decode_b64_dot4_m(
        w0, sc0, (x0,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (z_i32,), 1
    )
    w2 = load_b64_evict(row_bs + (2 * wpb).to(gl.int64), loff)
    sc2 = gl.load(block_scales_ptr + blk + 2)[:, None] + z_u8
    x1 = _load_xq_blk(xq_u64, p_base, 1, t_1d, is_scalar_p)
    (acc,) = decode_b64_dot4_m(
        w1, sc1, (x1,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (acc,), 1
    )
    x2 = _load_xq_blk(xq_u64, p_base, 2, t_1d, is_scalar_p)
    (acc,) = decode_b64_dot4_m(
        w2, sc2, (x2,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (acc,), 1
    )
    return acc.to(gl.float32) * gl.where(ne, ir_scale * rs, 0.0)[:, None]


@gluon.jit
def _decode_pair_bpr(
    bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
    x0, x1, sob, boff, sbase, vbase, na, out_features, blk_slot, rs_slot, ir_scale,
    bpr: gl.constexpr, uniform_bpb=0, has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    """Decode row pair ``(na, na + 1)``, issuing bitstream loads together for ``bpr <= 2``."""
    if bpr <= 2:
        _, t_2d, _, _, z_i32, z_i64, z_u8, _ = gluon_wave32_basis(4)
        na_ok = na < out_features
        nb_ok = (na + 1) < out_features
        na_64 = gl.minimum(na, out_features - 1).to(gl.int64)
        nb_64 = gl.minimum(na + 1, out_features - 1).to(gl.int64)
        rel_a, wb_a = load_row_offset_span(
            row_offsets_ptr, sob, na_64, boff, sbase,
            has_slot=True, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        rel_b = gl.where(nb_ok, rel_a + wb_a.to(gl.int64), rel_a)
        wb_b = (
            (gl.load(row_offsets_ptr + sob + nb_64 + 1).to(gl.int64) - (boff + rel_b)).to(gl.int32)
            if has_row_offsets
            else wb_a
        )
        ne_a, rw_a, wpb_a, sb_a, loff_a = prep_b64_row_2d(
            rel_a, wb_a, sbase, vbase & na_ok, bpr, t_2d, z_i32, z_i64, True, has_row_offsets
        )
        ne_b, rw_b, wpb_b, sb_b, loff_b = prep_b64_row_2d(
            rel_b, wb_b, sbase, vbase & nb_ok, bpr, t_2d, z_i32, z_i64, True, has_row_offsets
        )
        pa_bs, pb_bs = bs_u32_ptr + rw_a, bs_u32_ptr + rw_b
        wa0 = load_b64_evict(pa_bs, loff_a)
        wa1 = load_b64_evict(pa_bs + wpb_a.to(gl.int64), loff_a) if bpr == 2 else wa0
        wb0 = load_b64_evict(pb_bs, loff_b)
        wb1 = load_b64_evict(pb_bs + wpb_b.to(gl.int64), loff_b) if bpr == 2 else wb0
        blka = blk_slot + na_64 * bpr
        blkb = blk_slot + nb_64 * bpr
        sca0 = gl.load(block_scales_ptr + blka)[:, None] + z_u8
        sca1 = gl.load(block_scales_ptr + blka + 1)[:, None] + z_u8 if bpr == 2 else sca0
        scb0 = gl.load(block_scales_ptr + blkb)[:, None] + z_u8
        scb1 = gl.load(block_scales_ptr + blkb + 1)[:, None] + z_u8 if bpr == 2 else scb0
        rsa = gl.load(row_scale_ptr + rs_slot + na_64).to(gl.float32)
        rsb = gl.load(row_scale_ptr + rs_slot + nb_64).to(gl.float32)
        ca = _decode_blocks_1or2(
            wa0, wa1, sca0, sca1, x0, x1, sb_a, wpb_a, ne_a, ir_scale * rsa, t_2d, z_i32, bpr
        )
        cb = _decode_blocks_1or2(
            wb0, wb1, scb0, scb1, x0, x1, sb_b, wpb_b, ne_b, ir_scale * rsb, t_2d, z_i32, bpr
        )
        return ca, cb

    ca = _decode_row_bpr(
        bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
        sob, boff, sbase, vbase, na, out_features, blk_slot, rs_slot, ir_scale, bpr, False,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    cb = _decode_row_bpr(
        bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
        sob, boff, sbase, vbase, na + 1, out_features, blk_slot, rs_slot, ir_scale, bpr, False,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    return ca, cb


@gluon.jit
def _epilogue_1bar_4rows(
    tot0, tot1, tot2, tot3, whit, output_ptr, row_idx, out_row_stride,
    n0, out_features, w_ids, w_2d, accumulate: gl.constexpr,
):  # fmt: skip
    """Reduce 4 output rows across 4 warps in 1 barrier; warp ``r`` owns and stores row ``n0+r``."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    t_1d, t_2d, _, _, _, _, _, _ = gluon_wave32_basis(4)
    smem_1d: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    buf = gl.allocate_shared_memory(gl.float32, [32], smem_1d)
    buf.slice(0, 4, dim=0).store(gl.sum(tot0, axis=1))
    buf.slice(4, 4, dim=0).store(gl.sum(tot1, axis=1))
    buf.slice(8, 4, dim=0).store(gl.sum(tot2, axis=1))
    buf.slice(12, 4, dim=0).store(gl.sum(tot3, axis=1))
    if accumulate:
        buf.slice(16, 4, dim=0).store(whit.to(gl.float32))
    gl.barrier()

    vals_1d = buf.load(t_layout)
    row_lo = w_2d * 4
    row_val = gl.where((t_2d >= row_lo) & (t_2d < row_lo + 4), vals_1d[None, :], 0.0)
    tot_w = gl.sum(row_val, axis=1)

    n_w = n0 + w_ids
    n_ok = n_w < out_features
    n_safe = gl.minimum(n_w, out_features - 1).to(gl.int64)
    out_p = output_ptr + row_idx * out_row_stride.to(gl.int64) + n_safe
    if accumulate:
        had_hit = gl.max(gl.where((t_1d >= 16) & (t_1d < 20), vals_1d, 0.0), axis=0)
        if had_hit != 0.0:
            existing = gl.load(out_p, mask=n_ok, other=0.0).to(gl.float32)
            gl.store(out_p, (existing + tot_w).to(output_ptr.dtype.element_ty), mask=n_ok)
    else:
        gl.store(out_p, tot_w.to(output_ptr.dtype.element_ty), mask=n_ok)


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "out_row_stride",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "top_k",
    ]
)
def moe_trellis_int8_dot4_down_fused_coop_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_to_slot_ptr,
    output_ptr,
    out_features,
    out_row_stride,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
    num_experts,
    num_slots,
    top_k,
    has_slot_map: gl.constexpr,
    accumulate: gl.constexpr,
    bpr: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Cooperative 4-warp x 4-row RDNA4 ``bs=256`` Trellis ``down_proj`` + weighted reduce.

    Four warps process 4 experts in parallel across 4 adjacent output rows (sharing ``x_q`` and
    expert metadata, hitting full 32 waves/CU occupancy for ``bpr in (1, 2)``, and reducing once
    per CTA in 1 barrier). Runtime remainder tails handle ``top_k % 4 == 1`` (1 row/warp) and
    ``top_k % 4 == 2`` (2 experts at 2 rows/warp) without multiplying compiled variants.
    """
    gl.static_assert((bpr == 1) | (bpr == 2) | (bpr == 3))
    n0 = gl.program_id(0) * 4
    if n0 >= out_features:
        return
    row_idx = gl.program_id(1).to(gl.int64)
    pair_base = row_idx * top_k.to(gl.int64)

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    t_1d, _, w_ids, w_2d, _, z_i64, _, _ = gluon_wave32_basis(4)
    bs_u32_ptr = bitstreams_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    k_u64: gl.constexpr = bpr * 32

    tot0 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    tot1 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    tot2 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    tot3 = gl.zeros((4, 32), dtype=gl.float32, layout=acc_layout)
    whit = gl.zeros((4,), dtype=gl.int32, layout=w_layout)

    max_slot_base = bitstreams_bytes - 8
    rem = top_k & 3
    main_rounds = (top_k // 4) + gl.where(rem == 3, 1, 0)
    for rd in tl.range(main_rounds):
        k_idx = rd * 4 + w_ids
        p_idx = pair_base + gl.minimum(k_idx, top_k - 1).to(gl.int64)
        hit, ir_scale, sob, boff, vbase, sbase, blk_slot, rs_slot = _load_expert_meta_2d(
            topk_ids_ptr, expert_to_slot_ptr, x_scale_ptr, topk_weights_ptr,
            slot_offsets_ptr, row_offsets_ptr, p_idx, k_idx < top_k, num_experts, num_slots,
            max_slot_base, roff_slot_stride, bscale_slot_stride, rscale_slot_stride,
            has_slot_map, slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        whit = gl.where(hit, 1, whit)
        p_base = p_idx[:, None] * k_u64
        x0 = _load_xq_blk(xq_u64, p_base, 0, t_1d, False) if bpr <= 2 else z_i64
        x1 = _load_xq_blk(xq_u64, p_base, 1, t_1d, False) if bpr == 2 else x0
        c0, c1 = _decode_pair_bpr(
            bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
            x0, x1, sob, boff, sbase, vbase, n0, out_features, blk_slot, rs_slot, ir_scale, bpr,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        c2, c3 = _decode_pair_bpr(
            bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
            x0, x1, sob, boff, sbase, vbase, n0 + 2, out_features, blk_slot, rs_slot, ir_scale, bpr,
            uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        tot0, tot1, tot2, tot3 = tot0 + c0, tot1 + c1, tot2 + c2, tot3 + c3

    if rem == 1:
        p_tail = pair_base + (top_k - 1).to(gl.int64)
        t_slot = _gluon_resolve_slot(
            topk_ids_ptr, expert_to_slot_ptr, p_tail, num_experts, num_slots, has_slot_map
        )
        if t_slot >= 0:
            whit = whit | 1
            ir_t = gl.load(x_scale_ptr + p_tail).to(gl.float32) * gl.load(
                topk_weights_ptr + p_tail
            ).to(gl.float32)
            sob, boff, vbase, sbase = load_validated_slot_base(
                slot_offsets_ptr, row_offsets_ptr, t_slot, roff_slot_stride, max_slot_base,
                True, 256, slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            ct = _decode_row_bpr(
                bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64,
                p_tail * k_u64, sob, boff, sbase, vbase, n0 + w_ids, out_features,
                t_slot * bscale_slot_stride, t_slot * rscale_slot_stride, ir_t, bpr, True,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            tot0 = tot0 + gl.where(w_2d == 0, ct, 0.0)
            tot1 = tot1 + gl.where(w_2d == 1, ct, 0.0)
            tot2 = tot2 + gl.where(w_2d == 2, ct, 0.0)
            tot3 = tot3 + gl.where(w_2d == 3, ct, 0.0)
    elif rem == 2:
        p_t = pair_base + ((top_k - 2) + (w_ids >> 1)).to(gl.int64)
        hit, ir_t, sob, boff, vbase, sbase, blk_slot, rs_slot = _load_expert_meta_2d(
            topk_ids_ptr, expert_to_slot_ptr, x_scale_ptr, topk_weights_ptr,
            slot_offsets_ptr, row_offsets_ptr, p_t, w_ids >= 0, num_experts, num_slots,
            max_slot_base, roff_slot_stride, bscale_slot_stride, rscale_slot_stride,
            has_slot_map, slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        whit = gl.where(hit, 1, whit)
        hi_pair = (w_ids & 1) != 0
        p_base = p_t[:, None] * k_u64
        x0_t = _load_xq_blk(xq_u64, p_base, 0, t_1d, False) if bpr <= 2 else z_i64
        x1_t = _load_xq_blk(xq_u64, p_base, 1, t_1d, False) if bpr == 2 else x0_t
        ca, cb = _decode_pair_bpr(
            bs_u32_ptr, block_scales_ptr, row_scale_ptr, row_offsets_ptr, xq_u64, p_base,
            x0_t, x1_t, sob, boff, sbase, vbase, gl.where(hi_pair, n0 + 2, n0), out_features,
            blk_slot, rs_slot, ir_t, bpr, uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
        )  # fmt: skip
        hi_2d = hi_pair[:, None]
        tot0 = tot0 + gl.where(hi_2d, 0.0, ca)
        tot1 = tot1 + gl.where(hi_2d, 0.0, cb)
        tot2 = tot2 + gl.where(hi_2d, ca, 0.0)
        tot3 = tot3 + gl.where(hi_2d, cb, 0.0)

    _epilogue_1bar_4rows(
        tot0, tot1, tot2, tot3, whit, output_ptr, row_idx, out_row_stride,
        n0, out_features, w_ids, w_2d, accumulate,
    )  # fmt: skip


@gluon.jit
def _decode_pipelined_row(
    bs_u32,
    smem_xq,
    base,
    wpb,
    wpb64,
    sb,
    w0,
    w1,
    w2,
    ne,
    t_2d,
    z_i32,
    z_u8,
    z_u64,
    bs_words,
    bpr: gl.constexpr,
    has_next_row: gl.constexpr,
    block_scales_ptr,
    bscale_u32,
    row_offsets_ptr,
    sob,
    next_row_safe,
    boff,
    sbase,
    row_ok,
    bs_slot,
    z_i64,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Decode one ``bpr``-block row with 3-block-ahead prefetch and optional next-row handoff."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb, wpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, sb, wpb, 256, True, False)
    acc = z_i32
    lead_end: gl.constexpr = bpr - 3
    for kb in gl.static_range(lead_end):
        wn = load_b64_evict(bs_u32, base + (kb + 3) * wpb64)
        x64 = smem_xq.slice(kb, 1, dim=0).load(acc_layout) + z_u64
        sc = extract_u8(bs_words[0], bs_words[1], bs_words[2], bs_words[3], kb)[:, None] + z_u8
        (acc,) = decode_b64_dot4_m(
            w0, sc, (x64,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (acc,), 1
        )
        acc = fence_i32(acc)
        w0, w1, w2 = w1, w2, wn

    if has_next_row:
        rel1, wb1 = load_row_offset_span(
            row_offsets_ptr,
            sob,
            next_row_safe,
            boff,
            sbase,
            has_slot=True,
            uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )
        ne1, rw1, wpb1, sb1, loff1 = prep_b64_row_2d(
            rel1, wb1, sbase, row_ok, bpr, t_2d, z_i32, z_i64, True, has_row_offsets
        )
        base1, wpb1_64 = rw1 + loff1, wpb1.to(gl.int64)
        bs1 = load_bscales_packed(block_scales_ptr, bscale_u32, bs_slot + next_row_safe * bpr, bpr)
    else:
        ne1, base1, wpb1, wpb1_64, sb1 = ne, base, wpb, wpb64, sb
        bs1 = bs_words

    for kb_t in gl.static_range(lead_end, bpr):
        wn = load_b64_evict(bs_u32, base1 + (kb_t - lead_end) * wpb1_64) if has_next_row else w0
        x64 = smem_xq.slice(kb_t, 1, dim=0).load(acc_layout) + z_u64
        sc = extract_u8(bs_words[0], bs_words[1], bs_words[2], bs_words[3], kb_t)[:, None] + z_u8
        (acc,) = decode_b64_dot4_m(
            w0, sc, (x64,), le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b, (acc,), 1
        )
        if kb_t < bpr - 1:
            acc = fence_i32(acc)
        w0, w1, w2 = w1, w2, wn
    return gl.where(ne, gl.sum(acc, axis=1), 0), w0, w1, w2, ne1, base1, wpb1, wpb1_64, sb1, bs1


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "num_experts",
        "num_slots",
        "num_pairs",
        "top_k",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
    ]
)
def moe_trellis_int8_dot4_up_lds_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    topk_ids_ptr,
    expert_to_slot_ptr,
    output_ptr,
    out_features,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
    num_experts,
    num_slots,
    num_pairs,
    top_k,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    bpr: gl.constexpr,
    rpw: gl.constexpr,
    fuse_swiglu: gl.constexpr,
    has_slot_map: gl.constexpr,
    up_first: gl.constexpr = False,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
    logical_dtype_kind: gl.constexpr = "bf16",
    has_row_offsets: gl.constexpr = True,
):
    """Unified 4-warp RDNA4 ``bs=256`` LDS-cached Trellis ``M=1`` ``up_proj`` (``bpr in 3..16``).

    Caches ``x_q`` in compact LDS (``1..4 KiB``) with a 3-block-ahead cold-DRAM weight pipeline
    across rows. When ``fuse_swiglu`` is True, pipelines ``gate -> up`` (``rpw == 1``) and writes
    FP32 SwiGLU output; otherwise pipelines ``rpw in (1, 2, 4)`` strided rows per warp and writes
    ``logical_dtype`` directly so 1-input activations avoid FP32 intermediate traffic.
    """
    gl.static_assert((bpr >= 3) & (bpr <= 16))
    gl.static_assert((rpw == 1) | (rpw == 2) | (rpw == 4))
    gl.static_assert((not fuse_swiglu) or (rpw == 1))
    cta_n: gl.constexpr = 4 * rpw
    pid_n = gl.program_id(0)
    if pid_n * cta_n >= out_features:
        return
    pair = gl.program_id(1) + gl.program_id(2) * gl.num_programs(1)
    if pair >= num_pairs:
        return
    slot = _gluon_resolve_slot(
        topk_ids_ptr, expert_to_slot_ptr, pair, num_experts, num_slots, has_slot_map
    )
    if slot < 0:
        return

    _, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64 = gluon_wave32_basis(4)
    col0 = pid_n * cta_n + w_ids
    sob, boff, vbase, sbase = load_validated_slot_base(
        slot_offsets_ptr, row_offsets_ptr, slot, roff_slot_stride, bitstreams_bytes - 8, True, 256,
        slot_byte_stride=slot_byte_stride, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    bs_u32 = bitstreams_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = block_scales_ptr.to(gl.pointer_type(gl.uint32))
    bs_slot = slot * bscale_slot_stride

    # Kick off first-row metadata, block scales, and 3-block cold-DRAM weight prefetch before sync.
    col_ok, col_safe, ne, rw0, loff0, wpb, wpb64, sb = load_b64_row_meta(
        row_offsets_ptr, sob, col0, out_features, boff, sbase, vbase, bpr, t_2d, z_i32, z_i64, True,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip
    base = rw0 + loff0
    bs_words = load_bscales_packed(block_scales_ptr, bscale_u32, bs_slot + col_safe * bpr, bpr)
    w0 = load_b64_evict(bs_u32, base)
    w1 = load_b64_evict(bs_u32, base + wpb64)
    w2 = load_b64_evict(bs_u32, base + 2 * wpb64)

    smem_bpr: gl.constexpr = 4 if bpr <= 4 else (8 if bpr <= 8 else 16)
    smem_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [smem_bpr, 32], smem_lay)
    token_idx = (pair // top_k).to(gl.int64)
    load_xq_smem_m(smem_xq, xq_u64, (token_idx,), w_2d, t_2d, bpr, smem_bpr, 4, 1)
    gl.barrier()

    out_base = pair.to(gl.int64) * out_features.to(gl.int64)
    rs_slot = slot * rscale_slot_stride
    xs = gl.load(x_scale_ptr + token_idx).to(gl.float32)

    if fuse_swiglu:
        up_safe = col_safe + out_features.to(gl.int64)
        sum0, w0, w1, w2, ne1, base1, wpb1, wpb1_64, sb1, bs1 = _decode_pipelined_row(
            bs_u32, smem_xq, base, wpb, wpb64, sb, w0, w1, w2, ne,
            t_2d, z_i32, z_u8, z_u64, bs_words, bpr, True,
            block_scales_ptr, bscale_u32, row_offsets_ptr, sob, up_safe, boff, sbase,
            vbase & col_ok, bs_slot, z_i64, uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )  # fmt: skip
        sum1, _, _, _, _, _, _, _, _, _ = _decode_pipelined_row(
            bs_u32, smem_xq, base1, wpb1, wpb1_64, sb1, w0, w1, w2, ne1,
            t_2d, z_i32, z_u8, z_u64, bs1, bpr, False,
            block_scales_ptr, bscale_u32, row_offsets_ptr, sob, up_safe, boff, sbase,
            vbase & col_ok, bs_slot, z_i64, uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )  # fmt: skip
        rs0 = gl.load(row_scale_ptr + rs_slot + col_safe).to(gl.float32)
        rs1 = gl.load(row_scale_ptr + rs_slot + up_safe).to(gl.float32)
        v0 = round_logical_dtype((sum0.to(gl.float32) * xs) * rs0, logical_dtype_kind)
        v1 = round_logical_dtype((sum1.to(gl.float32) * xs) * rs1, logical_dtype_kind)
        up_val = v0 if up_first else v1
        gate_val = v1 if up_first else v0
        act = gluon_swiglu(
            up_val, gate_val, gate_bound, up_bound, gate_alpha, up_bias, is_clamped, has_affine
        )
        gl.store(output_ptr + out_base + col_safe, act.to(output_ptr.dtype.element_ty), mask=col_ok)
    else:
        for ri in gl.static_range(rpw):
            if ri < rpw - 1:
                next_col = col0 + (ri + 1) * 4
                next_ok = next_col < out_features
                next_safe = gl.minimum(next_col, out_features - 1).to(gl.int64)
            else:
                next_ok = col_ok
                next_safe = col_safe
            sum_r, w0, w1, w2, ne, base, wpb, wpb64, sb, bs_words = _decode_pipelined_row(
                bs_u32, smem_xq, base, wpb, wpb64, sb, w0, w1, w2, ne,
                t_2d, z_i32, z_u8, z_u64, bs_words, bpr, ri < rpw - 1,
                block_scales_ptr, bscale_u32, row_offsets_ptr, sob, next_safe, boff, sbase,
                vbase & next_ok, bs_slot, z_i64,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            rs = gl.load(row_scale_ptr + rs_slot + col_safe).to(gl.float32)
            val = (sum_r.to(gl.float32) * xs) * rs
            gl.store(
                output_ptr + out_base + col_safe,
                val.to(output_ptr.dtype.element_ty),
                mask=col_ok,
            )
            col_ok = next_ok
            col_safe = next_safe

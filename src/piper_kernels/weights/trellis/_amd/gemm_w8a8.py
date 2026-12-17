"""Shared AMD RDNA4 Gluon LDS W8A8 WMMA tile matmul engine for Trellis v4."""

# Gluon exposes low-level layouts and inline-GCN signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import rdna4

from piper_kernels._triton.primitives import arrive_last_cta

from .isa import (
    gluon_bpermute4_2src_pack2,
    gluon_bpermute_offset4_pack2,
    gluon_decode_v2_4w_packed_meta,
    gluon_mb_x4_vec,
    gluon_unpack_decode_v2_8w_vec_mb,
)


@gluon.jit
def _load_evict(ptr, evict: gl.constexpr):
    return gl.load(ptr, eviction_policy="evict_first") if evict else gl.load(ptr)


@gluon.jit
def _decode_b_tile(
    w_src,
    meta,
    d1_2d,
    mb_x4,
    block_n: gl.constexpr,
    b_u32_cols: gl.constexpr,
    use_pair_8w: gl.constexpr,
):
    """Permute coalesced bitstream words across wave32 lanes and decode packed INT8 weights."""
    if use_pair_8w:
        we = w_src.to(gl.uint32)
        wo = (w_src >> 32).to(gl.uint32)
        ae_a = (meta & 31) << 2
        ao_a = ((meta >> 5) & 31) << 2
        rel_a = (meta >> 10) & 31
        odd_a = (meta & 0x8000) != 0
        ae_b = ((meta >> 16) & 31) << 2
        ao_b = ((meta >> 21) & 31) << 2
        rel_b = (meta >> 26) & 31
        odd_b = (meta & 0x80000000) != 0

        ea, oa, eb, ob = gluon_bpermute4_2src_pack2(we, wo, ae_a, ao_a, ae_b, ao_b)
        w0_a = gl.where(odd_a, oa, ea)
        w1_a = gl.where(odd_a, ea, oa)
        w0_b = gl.where(odd_b, ob, eb)
        w1_b = gl.where(odd_b, eb, ob)
        pa, pb = gluon_unpack_decode_v2_8w_vec_mb(
            w0_a, w1_a, w0_b, w1_b, rel_a, rel_b, d1_2d, mb_x4
        )
        return gl.join(pa, pb).reshape([block_n, b_u32_cols])
    else:
        w0, w1 = gluon_bpermute_offset4_pack2(w_src, meta & 0xFF)
        return gluon_decode_v2_4w_packed_meta(w0, w1, meta >> 8, mb_x4)


@gluon.jit
def _wmma_k_slice_range(
    cur_a,
    cur_b,
    acc,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    k_start: gl.constexpr,
    k_end: gl.constexpr,
    k_step: gl.constexpr,
):
    for kk in gl.static_range(k_start, k_end, k_step):
        af = cur_a.slice(kk, k_step, dim=1).load(a_dot_layout)
        bf = cur_b.slice(kk, k_step, dim=1).permute((1, 0)).load(b_dot_layout)
        acc = rdna4.wmma(af, bf, acc)
    return acc


@gluon.jit
def _stage_step(
    a_ptr,
    bs_load_ptr,
    b_scale_ptr,
    src_a,
    src_b,
    dst_a,
    dst_b_u32,
    acc,
    a_off,
    bsc_off,
    chunk_base,
    fixed_idx,
    step_1d,
    lane_k_2d,
    is_in_chunk,
    wrap_base,
    meta,
    d1_2d,
    mb_x4,
    zero_b,
    b_sc,
    update_mb,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    b_u32_cols: gl.constexpr,
    k_step: gl.constexpr,
    k_chunks: gl.constexpr,
    evict_b: gl.constexpr,
    use_pair_8w: gl.constexpr,
    always_update_mb: gl.constexpr,
    never_update_mb: gl.constexpr,
    extra_barrier: gl.constexpr,
    advance_ptrs: gl.constexpr,
):
    """Execute one pipelined barrier -> load -> interleaved WMMA/decode -> LDS store step."""
    gl.barrier()
    if always_update_mb:
        b_sc = _load_evict(b_scale_ptr + bsc_off, evict_b)
        if advance_ptrs:
            bsc_off += 1
    elif not never_update_mb:
        if update_mb:
            b_sc = _load_evict(b_scale_ptr + bsc_off, evict_b)
            if advance_ptrs:
                bsc_off += 1

    if k_chunks == 1:
        w_src = _load_evict(bs_load_ptr + fixed_idx, evict_b)
        if advance_ptrs:
            fixed_idx += step_1d[:, None]
    else:
        bs_idx = gl.where(is_in_chunk, chunk_base[:, None] + lane_k_2d, wrap_base[:, None])
        w_src = _load_evict(bs_load_ptr + bs_idx, evict_b)
        if advance_ptrs:
            chunk_base += step_1d

    a_val = gl.load(a_ptr + a_off)
    if advance_ptrs:
        a_off += block_k

    # Overlap decode with WMMA by running slice 0 first, then decoding before slices 1..3.
    acc = _wmma_k_slice_range(src_a, src_b, acc, a_dot_layout, b_dot_layout, 0, k_step, k_step)
    if always_update_mb:
        mb_x4 = gluon_mb_x4_vec(b_sc)[:, None] + zero_b
    elif not never_update_mb:  # noqa: SIM102 - keep constexpr guard outside runtime check
        if update_mb:
            mb_x4 = gluon_mb_x4_vec(b_sc)[:, None] + zero_b
    packed = _decode_b_tile(
        w_src,
        meta,
        d1_2d,
        mb_x4,
        block_n=block_n,
        b_u32_cols=b_u32_cols,
        use_pair_8w=use_pair_8w,
    )
    acc = _wmma_k_slice_range(
        src_a, src_b, acc, a_dot_layout, b_dot_layout, k_step, block_k, k_step
    )

    if extra_barrier:
        gl.barrier()
    dst_a.store(a_val)
    dst_b_u32.store(packed)
    return acc, b_sc, mb_x4, a_off, bsc_off, chunk_base, fixed_idx


@gluon.jit
def _w8a8_k_loop(
    a_ptr,
    bs_u32_ptr,
    b_scale_ptr,
    row_offsets_ptr,
    smem_a0,
    smem_b0,
    smem_b0_u32,
    smem_a1,
    smem_b1,
    smem_b1_u32,
    acc,
    a_off,
    pid_n,
    out_features,
    bpr_u32,
    blk_start_u32,
    total_chunks,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    k_chunks: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    num_stages: gl.constexpr,
    evict_b: gl.constexpr,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Run coalesced bitstream load + cross-lane decode + K-sliced LDS WMMA loop."""
    use_pair_8w: gl.constexpr = block_k == 128
    b_u32_cols: gl.constexpr = block_k // 4
    rows_per_thread: gl.constexpr = block_n // (num_warps_cfg * 2)
    gl.static_assert(rows_per_thread % 2 == 0)
    k_step: gl.constexpr = block_k // 4
    b_load_layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [num_warps_cfg, 1], [1, 0])

    rn_local = gl.arange(0, block_n, layout=gl.SliceLayout(1, b_load_layout))
    rn_b_safe = gl.minimum(pid_n * block_n + rn_local, out_features - 1)
    lane_k = gl.arange(0, 16, layout=gl.SliceLayout(0, b_load_layout)).to(gl.uint32)

    unit_shift: gl.constexpr = 3 if use_pair_8w else 2
    if has_row_offsets:
        base_off = gl.load(row_offsets_ptr).to(gl.uint32)
        row_off = gl.load(row_offsets_ptr + rn_b_safe).to(gl.uint32)
        row_nxt = gl.load(row_offsets_ptr + rn_b_safe + 1).to(gl.uint32)
        row_w = row_nxt - row_off
        row_units = (row_off - base_off) >> unit_shift
    else:
        ub_u32 = uniform_bpb.to(gl.uint32)
        row_w = (rn_b_safe * 0).to(gl.uint32) + ub_u32
        row_units = rn_b_safe.to(gl.uint32) * (ub_u32 >> unit_shift)
    k_chunk_shift: gl.constexpr = 0 if k_chunks == 1 else (1 if k_chunks == 2 else 2)
    units_per_blk = row_w >> unit_shift
    step_1d = units_per_blk >> k_chunk_shift
    chunk_base = row_units * bpr_u32 + blk_start_u32 * units_per_blk
    d1_1d = (row_w << 3) // (block_size // 2)
    zero_b = gl.zeros([block_n, 16], gl.uint32, layout=b_load_layout)
    bsc_off = rn_b_safe.to(gl.uint32) * bpr_u32 + blk_start_u32
    lane_k_2d = lane_k[None, :]

    if use_pair_8w:
        bs_load_ptr = bs_u32_ptr.to(gl.pointer_type(gl.uint64))
        cw_2d = (step_1d << 1)[:, None] + zero_b
        d1_2d = d1_1d[:, None] + zero_b
        grp_base = ((rn_local.to(gl.uint32) & 1) << 4)[:, None] + zero_b

        sba = d1_2d * (lane_k * 4)[None, :]
        fw0_a = sba >> 5
        fw1_a = gl.where(fw0_a + 1 < cw_2d, fw0_a + 1, zero_b) if k_chunks == 1 else (fw0_a + 1)
        rel_a = sba & 31
        odd_a = (fw0_a & 1) != 0
        ae_a = grp_base + gl.where(odd_a, fw1_a >> 1, fw0_a >> 1)
        ao_a = grp_base + (fw0_a >> 1)

        sbb = sba + (d1_2d << 1)
        fw0_b = sbb >> 5
        fw1_b = gl.where(fw0_b + 1 < cw_2d, fw0_b + 1, zero_b) if k_chunks == 1 else (fw0_b + 1)
        rel_b = sbb & 31
        odd_b = (fw0_b & 1) != 0
        ae_b = grp_base + gl.where(odd_b, fw1_b >> 1, fw0_b >> 1)
        ao_b = grp_base + (fw0_b >> 1)

        meta = (
            ae_a
            | (ao_a << 5)
            | (rel_a << 10)
            | (odd_a.to(gl.uint32) << 15)
            | (ae_b << 16)
            | (ao_b << 21)
            | (rel_b << 26)
            | (odd_b.to(gl.uint32) << 31)
        )
    else:
        bs_load_ptr = bs_u32_ptr
        d1_2d = zero_b
        sbit = d1_1d[:, None] * (lane_k * 2)[None, :]
        half_base_bytes = ((rn_local.to(gl.uint32) & 1) << 6)[:, None]
        meta = (half_base_bytes + ((sbit >> 5) << 2)) | ((sbit & 31) << 8) | (d1_1d[:, None] << 16)

    is_in_chunk = lane_k_2d < step_1d[:, None]
    fixed_idx = (
        chunk_base[:, None] + gl.where(is_in_chunk, lane_k_2d, 0) if k_chunks == 1 else zero_b
    )

    # Prologue (chunk 0 -> stage 0)
    b_sc = _load_evict(b_scale_ptr + bsc_off, evict_b)
    bsc_off += 1
    if k_chunks == 1:
        w_src = _load_evict(bs_load_ptr + fixed_idx, evict_b)
        fixed_idx += step_1d[:, None]
    else:
        bs_idx = gl.where(
            is_in_chunk, chunk_base[:, None] + lane_k_2d, (chunk_base + step_1d)[:, None]
        )
        w_src = _load_evict(bs_load_ptr + bs_idx, evict_b)
        chunk_base += step_1d
    a_val = gl.load(a_ptr + a_off)
    a_off += block_k

    mb_x4 = gluon_mb_x4_vec(b_sc)[:, None] + zero_b
    packed = _decode_b_tile(
        w_src,
        meta,
        d1_2d,
        mb_x4,
        block_n=block_n,
        b_u32_cols=b_u32_cols,
        use_pair_8w=use_pair_8w,
    )
    smem_a0.store(a_val)
    smem_b0_u32.store(packed)

    if num_stages == 2:
        for _ in range((total_chunks - 1) // 2):
            # Odd chunk: WMMA(stage 0), load+decode -> stage 1
            acc, b_sc, mb_x4, a_off, bsc_off, chunk_base, fixed_idx = _stage_step(
                a_ptr, bs_load_ptr, b_scale_ptr, smem_a0, smem_b0, smem_a1, smem_b1_u32,
                acc, a_off, bsc_off, chunk_base, fixed_idx, step_1d, lane_k_2d, is_in_chunk,
                chunk_base - step_1d, meta, d1_2d, mb_x4, zero_b, b_sc, False,
                a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                evict_b=evict_b, use_pair_8w=use_pair_8w,
                always_update_mb=(k_chunks == 1), never_update_mb=(k_chunks == 2),
                extra_barrier=False, advance_ptrs=True,
            )  # fmt: skip
            # Even chunk: WMMA(stage 1), load+decode -> stage 0
            acc, b_sc, mb_x4, a_off, bsc_off, chunk_base, fixed_idx = _stage_step(
                a_ptr, bs_load_ptr, b_scale_ptr, smem_a1, smem_b1, smem_a0, smem_b0_u32,
                acc, a_off, bsc_off, chunk_base, fixed_idx, step_1d, lane_k_2d, is_in_chunk,
                chunk_base + step_1d, meta, d1_2d, mb_x4, zero_b, b_sc, False,
                a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                evict_b=evict_b, use_pair_8w=use_pair_8w,
                always_update_mb=True, never_update_mb=False,
                extra_barrier=False, advance_ptrs=True,
            )  # fmt: skip

        if (k_chunks == 2) or ((total_chunks & 1) == 0):
            acc, b_sc, mb_x4, a_off, bsc_off, chunk_base, fixed_idx = _stage_step(
                a_ptr, bs_load_ptr, b_scale_ptr, smem_a0, smem_b0, smem_a1, smem_b1_u32,
                acc, a_off, bsc_off, chunk_base, fixed_idx, step_1d, lane_k_2d, is_in_chunk,
                chunk_base - step_1d, meta, d1_2d, mb_x4, zero_b, b_sc, False,
                a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                evict_b=evict_b, use_pair_8w=use_pair_8w,
                always_update_mb=(k_chunks == 1), never_update_mb=(k_chunks == 2),
                extra_barrier=False, advance_ptrs=False,
            )  # fmt: skip
            gl.barrier()
            acc = _wmma_k_slice_range(
                smem_a1, smem_b1, acc, a_dot_layout, b_dot_layout, 0, block_k, k_step
            )
        else:
            gl.barrier()
            acc = _wmma_k_slice_range(
                smem_a0, smem_b0, acc, a_dot_layout, b_dot_layout, 0, block_k, k_step
            )
    else:
        sub = 1 if k_chunks > 1 else 0
        for _ in range(1, total_chunks):
            wrap_c = (
                chunk_base
                if k_chunks == 1
                else gl.where(
                    sub == (k_chunks - 1),
                    chunk_base - step_1d * (k_chunks - 1),
                    chunk_base + step_1d,
                )
            )
            acc, b_sc, mb_x4, a_off, bsc_off, chunk_base, fixed_idx = _stage_step(
                a_ptr, bs_load_ptr, b_scale_ptr, smem_a0, smem_b0, smem_a0, smem_b0_u32,
                acc, a_off, bsc_off, chunk_base, fixed_idx, step_1d, lane_k_2d, is_in_chunk,
                wrap_c, meta, d1_2d, mb_x4, zero_b, b_sc, sub == 0,
                a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                evict_b=evict_b, use_pair_8w=use_pair_8w,
                always_update_mb=(k_chunks == 1), never_update_mb=False,
                extra_barrier=True, advance_ptrs=True,
            )  # fmt: skip
            if k_chunks == 2:
                sub ^= 1
            elif k_chunks > 2:
                sub += 1
                if sub == k_chunks:
                    sub = 0

        gl.barrier()
        acc = _wmma_k_slice_range(
            smem_a0, smem_b0, acc, a_dot_layout, b_dot_layout, 0, block_k, k_step
        )
    return acc


@gluon.jit
def _finalize_and_store(
    acc,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    compact_to_pair_ptr,
    m_start,
    ep_m,
    ep_n,
    out_off,
    m_mask,
    n_mask,
    full_n,
    top_k,
    has_bias: gl.constexpr,
    gather_free: gl.constexpr,
):
    if gather_free:
        orig_pair_ep = gl.load(compact_to_pair_ptr + m_start + ep_m, mask=m_mask, other=-1)
        pair_valid_ep = m_mask & (orig_pair_ep >= 0)
        safe_pair_ep = gl.where(pair_valid_ep, orig_pair_ep, 0)
        a_sc = gl.load(a_scale_ptr + (safe_pair_ep // top_k), mask=pair_valid_ep, other=0.0)
    else:
        a_sc = gl.load(a_scale_ptr + m_start + ep_m, mask=m_mask, other=0.0)
    r_sc = gl.load(r_scale_ptr + ep_n, mask=n_mask, other=0.0)
    out_f32 = (acc.to(gl.float32) * a_sc[:, None]) * r_sc[None, :]
    if has_bias:
        bias = gl.load(bias_ptr + ep_n, mask=n_mask, other=0.0).to(gl.float32)
        out_f32 = out_f32 + bias[None, :]
    ep_val = out_f32.to(out_ptr.dtype.element_ty)

    # Row-only mask on full-N tiles keeps WMMA stores vectorized as global_store_b128.
    if full_n:
        gl.store(out_ptr + out_off, ep_val, mask=m_mask[:, None])
    else:
        gl.store(out_ptr + out_off, ep_val, mask=m_mask[:, None] & n_mask[None, :])


@gluon.jit
def _epilogue_store(
    acc,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    compact_to_pair_ptr,
    pid_n,
    m_start,
    tile_len,
    out_features,
    top_k,
    partial_ptr,
    done_cnt_ptr,
    pid_k,
    split_k,
    tile_id,
    split_stride,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    wmma_layout: gl.constexpr,
    has_bias: gl.constexpr,
    accumulator_seed: gl.constexpr,
    is_splitk: gl.constexpr,
    gather_free: gl.constexpr,
):
    if accumulator_seed != 0:
        acc = acc - accumulator_seed

    ep_m = gl.arange(0, block_m, layout=gl.SliceLayout(1, wmma_layout))
    ep_n = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, wmma_layout))
    out_off = (m_start + ep_m).to(gl.int64)[:, None] * out_features.to(gl.int64) + ep_n.to(
        gl.int64
    )[None, :]
    m_mask = ep_m < tile_len
    n_mask = ep_n < out_features
    full_n = (pid_n + 1) * block_n <= out_features

    if is_splitk:
        slice_off = pid_k.to(gl.int64) * split_stride + out_off
        if full_n:
            gl.store(partial_ptr + slice_off, acc, mask=m_mask[:, None], cache_modifier=".cg")
        else:
            gl.store(
                partial_ptr + slice_off,
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
                cache_modifier=".cg",
            )
        if arrive_last_cta(done_cnt_ptr + tile_id, split_k, "hip", reset_on_last=True):
            total = gl.zeros([block_m, block_n], gl.int32, layout=wmma_layout)
            if full_n:
                # Clamping ep_m keeps partial loads unmasked so LLVM emits global_load_b128.
                ep_m_safe = gl.minimum(ep_m, tile_len - 1)
                load_off = (m_start + ep_m_safe).to(gl.int64)[:, None] * out_features.to(
                    gl.int64
                ) + ep_n.to(gl.int64)[None, :]
                for s in range(split_k):
                    s_off = s.to(gl.int64) * split_stride + load_off
                    total += gl.load(partial_ptr + s_off, cache_modifier=".cg")
            else:
                for s in range(split_k):
                    s_off = s.to(gl.int64) * split_stride + out_off
                    total += gl.load(
                        partial_ptr + s_off,
                        mask=m_mask[:, None] & n_mask[None, :],
                        other=0,
                        cache_modifier=".cg",
                    )
            _finalize_and_store(
                total,
                a_scale_ptr,
                r_scale_ptr,
                bias_ptr,
                out_ptr,
                compact_to_pair_ptr,
                m_start,
                ep_m,
                ep_n,
                out_off,
                m_mask,
                n_mask,
                full_n,
                top_k,
                has_bias=has_bias,
                gather_free=gather_free,
            )
    else:
        _finalize_and_store(
            acc,
            a_scale_ptr,
            r_scale_ptr,
            bias_ptr,
            out_ptr,
            compact_to_pair_ptr,
            m_start,
            ep_m,
            ep_n,
            out_off,
            m_mask,
            n_mask,
            full_n,
            top_k,
            has_bias=has_bias,
            gather_free=gather_free,
        )


@gluon.jit
def gemm_w8a8_tile_matmul(
    a_ptr,
    a_scale_ptr,
    bs_u32_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    row_offsets_ptr,
    pid_n,
    m_start,
    tile_len,
    out_features,
    blocks_per_row,
    blk_start,
    blk_end,
    compact_to_pair_ptr,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    accumulator_seed: gl.constexpr,
    is_splitk: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    num_stages: gl.constexpr = 1,
    evict_b: gl.constexpr = False,
    partial_ptr=None,
    done_cnt_ptr=None,
    pid_k=0,
    split_k=1,
    tile_id=0,
    split_stride=0,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Decode uniform or variable-row Trellis v4 blocks into LDS and accumulate INT8 WMMAs."""
    if tile_len <= 0:
        return

    gl.static_assert((block_k == 64) | (block_k == 128))
    k_chunks: gl.constexpr = block_size // block_k
    gl.static_assert((k_chunks == 1) | (k_chunks == 2) | (k_chunks == 4))
    gl.static_assert((num_stages == 1) | ((num_stages == 2) & (k_chunks <= 2)))
    b_u32_cols: gl.constexpr = block_k // 4

    if num_warps_cfg == 32:
        warp_bases: gl.constexpr = (
            [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1]]
            if warps_m == 16
            else [[1, 0], [2, 0], [4, 0], [0, 1], [0, 2]]
        )
    elif num_warps_cfg == 16:
        warp_bases: gl.constexpr = (
            [[1, 0], [2, 0], [4, 0], [0, 1]] if warps_m == 8 else [[1, 0], [2, 0], [0, 1], [0, 2]]
        )
    elif num_warps_cfg == 8:
        warp_bases: gl.constexpr = (
            [[1, 0], [2, 0], [0, 1]]
            if warps_m == 4
            else ([[1, 0], [0, 1], [0, 2]] if warps_m == 2 else [[0, 1], [0, 2], [0, 4]])
        )
    else:
        warp_bases: gl.constexpr = [[0, 1], [0, 2]] if warps_m == 1 else [[1, 0], [0, 1]]

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=2, transposed=True, warp_bases=warp_bases
    )
    a_dot_layout: gl.constexpr = gl.DotOperandLayout(0, wmma_layout, k_width=8)
    b_dot_layout: gl.constexpr = gl.DotOperandLayout(1, wmma_layout, k_width=8)

    per_phase: gl.constexpr = 2 if block_k == 64 else 1
    max_phase: gl.constexpr = 8 if block_k == 64 else 16
    smem_a_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=per_phase, max_phase=max_phase, order=[1, 0]
    )
    smem_b_i8_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=per_phase, max_phase=max_phase, order=[1, 0]
    )
    smem_b_u32_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=2, per_phase=per_phase, max_phase=max_phase, order=[1, 0]
    )

    smem_a0 = gl.allocate_shared_memory(gl.int8, [block_m, block_k], smem_a_layout)
    smem_b0 = gl.allocate_shared_memory(gl.int8, [block_n, block_k], smem_b_i8_layout)
    smem_b0_u32 = smem_b0.reinterpret(gl.uint32, [block_n, b_u32_cols], smem_b_u32_layout)
    if num_stages == 2:
        smem_a1 = gl.allocate_shared_memory(gl.int8, [block_m, block_k], smem_a_layout)
        smem_b1 = gl.allocate_shared_memory(gl.int8, [block_n, block_k], smem_b_i8_layout)
        smem_b1_u32 = smem_b1.reinterpret(gl.uint32, [block_n, b_u32_cols], smem_b_u32_layout)
    else:
        smem_a1 = smem_a0
        smem_b1 = smem_b0
        smem_b1_u32 = smem_b0_u32

    a_k_threads: gl.constexpr = block_k // 16
    a_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 16], [32 // a_k_threads, a_k_threads], [num_warps_cfg, 1], [1, 0]
    )
    offs_m_a = gl.arange(0, block_m, layout=gl.SliceLayout(1, a_load_layout))
    rk_a = gl.arange(0, block_k, layout=gl.SliceLayout(0, a_load_layout))
    if gather_free:
        m_valid_a = offs_m_a < tile_len
        orig_pair_a = gl.load(compact_to_pair_ptr + m_start + offs_m_a, mask=m_valid_a, other=-1)
        safe_pair_a = gl.where(m_valid_a & (orig_pair_a >= 0), orig_pair_a, 0)
        rm_a_safe = safe_pair_a // top_k
    else:
        rm_a_safe = m_start + gl.minimum(offs_m_a, tile_len - 1)
    bpr_u32 = blocks_per_row.to(gl.uint32)
    blk_start_u32 = gl.full((), blk_start, gl.uint32)
    a_off = (
        rm_a_safe.to(gl.uint32)[:, None] * (bpr_u32 * block_size)
        + rk_a.to(gl.uint32)[None, :]
        + blk_start_u32 * block_size
    )

    acc = gl.full([block_m, block_n], accumulator_seed, gl.int32, layout=wmma_layout)
    if blk_start < blk_end:
        acc = _w8a8_k_loop(
            a_ptr,
            bs_u32_ptr,
            b_scale_ptr,
            row_offsets_ptr,
            smem_a0,
            smem_b0,
            smem_b0_u32,
            smem_a1,
            smem_b1,
            smem_b1_u32,
            acc,
            a_off,
            pid_n,
            out_features,
            bpr_u32,
            blk_start_u32,
            (blk_end - blk_start) * k_chunks,
            block_n=block_n,
            block_k=block_k,
            block_size=block_size,
            k_chunks=k_chunks,
            num_warps_cfg=num_warps_cfg,
            num_stages=num_stages,
            evict_b=evict_b,
            a_dot_layout=a_dot_layout,
            b_dot_layout=b_dot_layout,
            uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )

    _epilogue_store(
        acc,
        a_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        compact_to_pair_ptr,
        pid_n,
        m_start,
        tile_len,
        out_features,
        top_k,
        partial_ptr,
        done_cnt_ptr,
        pid_k,
        split_k,
        tile_id,
        split_stride,
        block_m=block_m,
        block_n=block_n,
        wmma_layout=wmma_layout,
        has_bias=has_bias,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=gather_free,
    )


__all__ = ["gemm_w8a8_tile_matmul"]

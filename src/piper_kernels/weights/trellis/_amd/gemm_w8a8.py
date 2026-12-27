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

# RDNA4 GDDR6 K-block stagger parameters: 256-element steps (128 B at 4-bpw) across 2^3..2^5
# buckets cover RDNA4's 4096-B 16-channel cycle using Knuth's 32-bit golden-ratio top-bit hash.
_STAGGER_STEP_ELEMENTS = gl.constexpr(256)
_STAGGER_HASH_BITS = gl.constexpr(32)
_STAGGER_HASH_MULT = gl.constexpr(0x9E3779B1)
_STAGGER_MIN_BUCKET_BITS = gl.constexpr(3)
_STAGGER_MAX_BUCKET_BITS = gl.constexpr(5)


@gluon.constexpr_function
def _wmma_warp_bases(warps_m: int, num_warps: int) -> list[list[int]]:
    """Build power-of-2 ``(warps_m, num_warps // warps_m)`` RDNA4 WMMA warp bases."""
    warps_n = num_warps // warps_m
    return [[1 << i, 0] for i in range(warps_m.bit_length() - 1)] + [
        [0, 1 << j] for j in range(warps_n.bit_length() - 1)
    ]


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
    a_k_off,
    bsc_off,
    bsc_k_off,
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
    zero_b_1d,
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
    extra_barrier: gl.constexpr,
):
    """Execute one pipelined barrier -> load -> interleaved WMMA/decode -> LDS store step."""
    gl.barrier()
    b_sc = zero_b_1d
    if update_mb:
        b_sc = _load_evict(b_scale_ptr + (bsc_off + bsc_k_off), evict_b)
        bsc_k_off += 1

    if k_chunks == 1:
        w_src = _load_evict(bs_load_ptr + fixed_idx, evict_b)
        fixed_idx += step_1d[:, None]
    else:
        bs_idx = gl.where(is_in_chunk, chunk_base[:, None] + lane_k_2d, wrap_base[:, None])
        w_src = _load_evict(bs_load_ptr + bs_idx, evict_b)
        chunk_base += step_1d

    a_val = gl.load(a_ptr + (a_off + a_k_off))
    a_k_off += block_k

    # Overlap decode with WMMA by running slice 0 first, then decoding before slices 1..3.
    acc = _wmma_k_slice_range(src_a, src_b, acc, a_dot_layout, b_dot_layout, 0, k_step, k_step)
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
    return acc, mb_x4, a_k_off, bsc_k_off, chunk_base, fixed_idx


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
    n_blks_u32,
    k_shift_u32,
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
    chunk_base = row_units * bpr_u32 + (blk_start_u32 + k_shift_u32) * units_per_blk
    # Each K-chunk covers 16*unit_bytes weights (block_k=128 -> 8B units; block_k=64 -> 4B units),
    # so units-per-chunk equals 2*code_bits = 16*row_w/block_size (bits per 2-weight pair).
    d1_1d = step_1d
    zero_b = gl.zeros([block_n, 16], gl.uint32, layout=b_load_layout)
    zero_b_1d = gl.zeros(
        [block_n], b_scale_ptr.dtype.element_ty, layout=gl.SliceLayout(1, b_load_layout)
    )
    bsc_off = rn_b_safe.to(gl.uint32) * bpr_u32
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

    # Traverse [blk_start + k_shift, blk_end) then [blk_start, blk_start + k_shift) using scalar
    # K offsets so a_ptr/b_scale_ptr stay invariant 64-bit saddr bases (global_load_b128 saddr
    # mode) with zero inner-loop branching and zero extra 2-D VGPR live ranges.
    a_k_off = (blk_start_u32 + k_shift_u32) * block_size
    bsc_k_off = blk_start_u32 + k_shift_u32
    fixed_idx = (
        chunk_base[:, None] + gl.where(is_in_chunk, lane_k_2d, 0) if k_chunks == 1 else zero_b
    )
    # With num_stages=2 and k_chunks=2, total_chunks is always even so segment 0 drains stage 1
    # after a barrier; stage 0 is already free when segment 1 starts (zero inter-segment barrier).
    need_seg_barrier: gl.constexpr = not (num_stages == 2 and k_chunks == 2)
    num_segs = gl.where(k_shift_u32 > 0, 2, 1)
    for seg in range(num_segs):
        seg_blks = gl.where(seg == 0, n_blks_u32 - k_shift_u32, k_shift_u32)
        total_chunks = seg_blks * k_chunks

        # Prologue (chunk 0 -> stage 0); loads/decode run before any inter-segment barrier so
        # segment 1 DRAM traffic overlaps with segment 0's final WMMA.
        b_sc = _load_evict(b_scale_ptr + (bsc_off + bsc_k_off), evict_b)
        bsc_k_off += 1
        if k_chunks == 1:
            w_src = _load_evict(bs_load_ptr + fixed_idx, evict_b)
            fixed_idx += step_1d[:, None]
        else:
            bs_idx = gl.where(
                is_in_chunk, chunk_base[:, None] + lane_k_2d, (chunk_base + step_1d)[:, None]
            )
            w_src = _load_evict(bs_load_ptr + bs_idx, evict_b)
            chunk_base += step_1d
        a_val = gl.load(a_ptr + (a_off + a_k_off))
        a_k_off += block_k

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
        if need_seg_barrier:
            gl.barrier()
        smem_a0.store(a_val)
        smem_b0_u32.store(packed)

        if num_stages == 2:
            for _ in range((total_chunks - 1) // 2):
                # Odd chunk: WMMA(stage 0), load+decode -> stage 1
                acc, mb_x4, a_k_off, bsc_k_off, chunk_base, fixed_idx = _stage_step(
                    a_ptr, bs_load_ptr, b_scale_ptr, smem_a0, smem_b0, smem_a1, smem_b1_u32,
                    acc, a_off, a_k_off, bsc_off, bsc_k_off, chunk_base, fixed_idx, step_1d,
                    lane_k_2d, is_in_chunk, chunk_base - step_1d, meta, d1_2d, mb_x4, zero_b,
                    zero_b_1d, k_chunks == 1,
                    a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                    block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                    evict_b=evict_b, use_pair_8w=use_pair_8w, extra_barrier=False,
                )  # fmt: skip
                # Even chunk: WMMA(stage 1), load+decode -> stage 0
                acc, mb_x4, a_k_off, bsc_k_off, chunk_base, fixed_idx = _stage_step(
                    a_ptr, bs_load_ptr, b_scale_ptr, smem_a1, smem_b1, smem_a0, smem_b0_u32,
                    acc, a_off, a_k_off, bsc_off, bsc_k_off, chunk_base, fixed_idx, step_1d,
                    lane_k_2d, is_in_chunk, chunk_base + step_1d, meta, d1_2d, mb_x4, zero_b,
                    zero_b_1d, True,
                    a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                    block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                    evict_b=evict_b, use_pair_8w=use_pair_8w, extra_barrier=False,
                )  # fmt: skip

            if (k_chunks == 2) or ((total_chunks & 1) == 0):
                acc, mb_x4, a_k_off, bsc_k_off, chunk_base, fixed_idx = _stage_step(
                    a_ptr, bs_load_ptr, b_scale_ptr, smem_a0, smem_b0, smem_a1, smem_b1_u32,
                    acc, a_off, a_k_off, bsc_off, bsc_k_off, chunk_base, fixed_idx, step_1d,
                    lane_k_2d, is_in_chunk, chunk_base - step_1d, meta, d1_2d, mb_x4, zero_b,
                    zero_b_1d, k_chunks == 1,
                    a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                    block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                    evict_b=evict_b, use_pair_8w=use_pair_8w, extra_barrier=False,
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
                acc, mb_x4, a_k_off, bsc_k_off, chunk_base, fixed_idx = _stage_step(
                    a_ptr, bs_load_ptr, b_scale_ptr, smem_a0, smem_b0, smem_a0, smem_b0_u32,
                    acc, a_off, a_k_off, bsc_off, bsc_k_off, chunk_base, fixed_idx, step_1d,
                    lane_k_2d, is_in_chunk, wrap_c, meta, d1_2d, mb_x4, zero_b, zero_b_1d,
                    k_chunks == 1 or sub == 0,
                    a_dot_layout=a_dot_layout, b_dot_layout=b_dot_layout, block_n=block_n,
                    block_k=block_k, b_u32_cols=b_u32_cols, k_step=k_step, k_chunks=k_chunks,
                    evict_b=evict_b, use_pair_8w=use_pair_8w, extra_barrier=True,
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

        if seg + 1 < num_segs:
            # Algebraically n_blks_u32 on seg==0; keeping seg_blks in the expression prevents LLVM
            # LICM from hoisting (n_blks_u32 * step_1d) out of for seg (+4 live VGPRs across K).
            rewind_blks = seg_blks + k_shift_u32
            a_k_off -= rewind_blks * block_size
            bsc_k_off -= rewind_blks
            if k_chunks == 1:
                fixed_idx -= (rewind_blks * step_1d)[:, None]
            else:
                chunk_base -= (rewind_blks << k_chunk_shift) * step_1d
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
    has_bias_active=True,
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
        bias = gl.load(bias_ptr + ep_n, mask=n_mask & has_bias_active, other=0.0).to(gl.float32)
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
    has_bias_active=True,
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
                has_bias_active=has_bias_active,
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
            has_bias_active=has_bias_active,
        )


@gluon.jit
def gemm_w8a8_tile_accumulate(
    a_ptr,
    bs_u32_ptr,
    b_scale_ptr,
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
    accumulator_seed: gl.constexpr,
    is_splitk: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    num_stages: gl.constexpr = 1,
    evict_b: gl.constexpr = False,
    pid_k=0,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Decode uniform or variable-row Trellis v4 blocks into LDS and accumulate INT8 WMMAs.

    Caller must ensure ``tile_len > 0``.
    """
    gl.static_assert((block_m > 0) & ((block_m & (block_m - 1)) == 0))
    gl.static_assert((block_n > 0) & ((block_n & (block_n - 1)) == 0))
    gl.static_assert((block_k == 64) | (block_k == 128))
    gl.static_assert(block_size <= _STAGGER_STEP_ELEMENTS)
    k_chunks: gl.constexpr = block_size // block_k
    gl.static_assert((k_chunks == 1) | (k_chunks == 2) | (k_chunks == 4))
    gl.static_assert((num_stages == 1) | ((num_stages == 2) & (k_chunks <= 2)))
    gl.static_assert((warps_m > 0) & ((warps_m & (warps_m - 1)) == 0))
    gl.static_assert((num_warps_cfg > 0) & ((num_warps_cfg & (num_warps_cfg - 1)) == 0))
    gl.static_assert(num_warps_cfg % warps_m == 0)
    gl.static_assert(block_m >= 16 * warps_m)
    gl.static_assert(block_n >= 16 * (num_warps_cfg // warps_m))
    gl.static_assert(block_n >= 4 * num_warps_cfg)
    b_u32_cols: gl.constexpr = block_k // 4

    warp_bases: gl.constexpr = _wmma_warp_bases(warps_m, num_warps_cfg)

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
    n_blks = gl.maximum(blk_end - blk_start, 0)
    n_blks_u32 = n_blks.to(gl.uint32)
    # Golden-ratio top-bit hash spreads CTAs across RDNA4's 4096-B GDDR6 channel cycle with zero
    # division (power-of-2 bucket count <= n_blks) and no linear resonance while keeping A in L2.
    stagger_step: gl.constexpr = _STAGGER_STEP_ELEMENTS // block_size
    stagger_id = ((pid_n + pid_k) if is_splitk else pid_n).to(gl.uint32)
    stagger_hash = stagger_id * _STAGGER_HASH_MULT
    k_shift_u32 = gl.full((), 0, gl.uint32)
    for bits in gl.static_range(_STAGGER_MIN_BUCKET_BITS, _STAGGER_MAX_BUCKET_BITS + 1):
        k_shift_u32 = gl.where(
            n_blks >= (1 << bits) * stagger_step,
            (stagger_hash >> (_STAGGER_HASH_BITS - bits)) * stagger_step,
            k_shift_u32,
        )
    a_off = rm_a_safe.to(gl.uint32)[:, None] * (bpr_u32 * block_size) + rk_a.to(gl.uint32)[None, :]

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
            n_blks_u32,
            k_shift_u32,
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
    return acc


@gluon.jit
def gemm_w8a8_tile_epilogue(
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
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    accumulator_seed: gl.constexpr,
    is_splitk: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    partial_ptr=None,
    done_cnt_ptr=None,
    pid_k=0,
    split_k=1,
    tile_id=0,
    split_stride=0,
    has_bias_active=True,
):
    """Reduce optional Split-K partials, dequantize, add optional bias, and store tile output."""
    warp_bases: gl.constexpr = _wmma_warp_bases(warps_m, num_warps_cfg)
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=2, transposed=True, warp_bases=warp_bases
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
        has_bias_active=has_bias_active,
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
    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        bs_u32_ptr,
        b_scale_ptr,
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
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=gather_free,
        num_stages=num_stages,
        evict_b=evict_b,
        pid_k=pid_k,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    gemm_w8a8_tile_epilogue(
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
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        has_bias=has_bias,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=gather_free,
        partial_ptr=partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=tile_id,
        split_stride=split_stride,
    )


__all__ = [
    "gemm_w8a8_tile_accumulate",
    "gemm_w8a8_tile_epilogue",
    "gemm_w8a8_tile_matmul",
]

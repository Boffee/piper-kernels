"""Unified NVIDIA SM80+ direct-MMA ``cp.async`` K/V ping-pong kernel for Sparse Piper Attention.

Pure ``cp.async.cg`` (zero TMA, zero extra tensors) engine supporting ``head_dim`` in
``{64, 128, 256}`` on SM80/SM86/SM89/SM120/SM121 with zero spills and 2+ CTAs/SM:

- **K/V ping-pong:** Single K + single V stage (2x each for paired-K128), overlapping
  ``V(cur)`` async copies with QK + Softmax + probability packing and ``K(next)`` async
  copies with Softmax + PV; ``v_smem`` is reused for ``key_center`` and ``value_mean``.
- **Zero new tensors:** Per-token ``value_scale_multiplier`` is prefetched via coalesced L1
  loads alongside ``K(next)`` and ``log2_v_scale(mult)`` is written into SMEM right before
  the existing K barrier (zero extra barriers, zero extra VRAM).
- **Hybrid ``D=256`` Q:** Keeps ``D0..127`` in 16 registers and ``D128..255`` in 8 KB
  16B-XOR-swizzled SMEM (total ``50,176 B <= 50,688 B`` -> 2 CTAs/SM on both routed and
  full-keep workloads).
- **Paired-K128 (``D=64/128``):** Processes two K64 tiles per PV rescale with in-place pair
  frame overwrite in ``kb_tot_smem`` (``43,008 B`` SMEM at ``D=128`` -> 2 CTAs/SM), halving
  FP32 PV rescales, ``value_mean`` ``exp2`` calls, and barrier overhead.
"""

# Gluon device helpers use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._nvidia.isa import (
    cp_async_cg_16,
    cp_async_commit,
    cp_async_wait,
    ctaid_i32,
    ldg_ca_f32_if,
    ldmatrix_x4_shared,
    ldmatrix_x4_trans_shared,
    lds_f32,
    lds_i32,
    lds_v2_f32,
    mma_m16n8k16_bf16,
    mma_m16n8k32_s8s8,
    pack_2f32,
    quad_max_f32,
    quad_max_propagate_nan_f32,
    quad_sum_f32,
    sched_barrier,
    shared_address,
    stg_if,
    stg_v2_f32_if,
    sts_f32,
    sts_f32_if,
    sts_i32_if,
    tid_i32,
)
from piper_kernels.attention._kernels.piper._nvidia.tile_ops import (
    ID_SHARED,
    chain_pv_addr,
    cp_async_k_tile,
    cp_async_v_tile,
    kv_ldm_offsets,
    load_q_tile,
    log2_v_scale,
    max2,
    pack_subtile_32tok,
    pv_kpair_32ch,
    pv_kpair_paired_k128,
    qk_subtile_32tok,
    scale_mask_subtile,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    compute_cta_window_tiles,
    compute_row_window_bounds,
    fold_attention_sink_log2,
)
from piper_kernels.attention._kernels.sparse_piper.kernels import (
    resolve_cta_routes,
    schedule_program_coords,
    tile_offset,
)

from ...contracts import TILE_ROWS
from ...kernels import ATTENTION_DO_NOT_SPECIALIZE

_GL_BLOCK_N = gl.constexpr(TILE_ROWS)
_GL_KB_BYTES = gl.constexpr(TILE_ROWS * 64)
_GL_LN2 = gl.constexpr(math.log(2.0))
_NVIDIA_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    *ATTENTION_DO_NOT_SPECIALIZE,
    "query_storage_sequence_length",
    "storage_sequence_length",
    "output_sequence_length",
    "heads",
    "query_start",
    "stride_lb",
    "stride_lh",
    "stride_lm",
    "window_left",
    "window_right",
)


@gluon.jit
def _prefetch_k_and_mult(
    key_ptr,
    key_scale_ptr,
    mult_ptr,
    kv_tile_base,
    k_addr,
    meta_base,
    t0,
    t1,
    zero_mask,
    head_dim: gl.constexpr,
    paired_k128: gl.constexpr,
):
    """Issue K + ``key_scale`` ``cp.async`` and coalesced L1 ``multiplier`` prefetch."""
    tile_bytes: gl.constexpr = 64 * head_dim
    kv_tok_base = kv_tile_base * 64
    tid_c = tid_i32(t0)
    if paired_k128:
        cp_async_k_tile(
            key_ptr, key_scale_ptr, kv_tok_base, k_addr, meta_base, t0, tid_c, zero_mask, 128,
            head_dim,
        )  # fmt: skip
        cp_async_k_tile(
            key_ptr, key_scale_ptr, kv_tok_base, k_addr + tile_bytes, meta_base + 256, t1, tid_c,
            zero_mask, 128, head_dim,
        )  # fmt: skip
        t_m = gl.where(tid_c < 64, t0, t1).to(gl.int64)
        return ldg_ca_f32_if(
            mult_ptr + (kv_tile_base + t_m) * 64 + (tid_c & 63).to(gl.int64), tid_c < 128
        )
    cp_async_k_tile(
        key_ptr, key_scale_ptr, kv_tok_base, k_addr, meta_base, t0, tid_c, zero_mask, 128, head_dim
    )
    return ldg_ca_f32_if(
        mult_ptr + kv_tok_base + t0.to(gl.int64) * 64 + (tid_c & 63).to(gl.int64), tid_c < 64
    )


@gluon.jit
def _prefetch_v_step(
    value_ptr,
    kv_tile_base,
    v_addr,
    t0,
    t1,
    zero_mask,
    head_dim: gl.constexpr,
    paired_k128: gl.constexpr,
):
    """Issue tile-packed V ``cp.async`` for one K64 tile or one K128 pair."""
    tile_bytes: gl.constexpr = 64 * head_dim
    kv_tok_base = kv_tile_base * 64
    tid_c = tid_i32(t0)
    cp_async_v_tile(value_ptr, kv_tok_base, v_addr, t0, tid_c, zero_mask, 128, head_dim)
    if paired_k128:
        cp_async_v_tile(
            value_ptr, kv_tok_base, v_addr + tile_bytes, t1, tid_c, zero_mask, 128, head_dim
        )


@gluon.jit
def _load_chunk_routes(
    route_base,
    block_lengths_ptr,
    tiles_addr,
    chunk_base,
    tile_count,
    sequence_tiles,
    routed_sparse_tile_count,
    selected_sparse_tile_count,
    sparse_key_blocks,
    stride_rr,
    use_sparse_routes,
    tid,
    skip_dense_routing: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    per_query_routes: gl.constexpr,
    prefetch_count: gl.constexpr,
):
    """Load one 16-tile chunk's routed tile IDs (plus lookahead) and optional block lengths."""
    if not skip_dense_routing:
        pos_c = gl.minimum(chunk_base + tid, tile_count - 1)
        t_id = tile_offset(
            route_base, pos_c, routed_sparse_tile_count, selected_sparse_tile_count,
            sparse_key_blocks, stride_rr, use_sparse_routes, per_query_routes,
        )  # fmt: skip
        sts_i32_if(tiles_addr + tid * 4, t_id, tid < prefetch_count)
        if mask_block_lengths:
            bl = gl.load(block_lengths_ptr + t_id.to(gl.int64), mask=tid < 16, other=64)
            sts_i32_if(tiles_addr + 128 + tid * 4, bl - 1, tid < 16)
        gl.barrier()
    elif mask_block_lengths:
        t_id = gl.minimum(chunk_base + tid, sequence_tiles - 1)
        bl = gl.load(block_lengths_ptr + t_id.to(gl.int64), mask=tid < 16, other=64)
        sts_i32_if(tiles_addr + 128 + tid * 4, bl - 1, tid < 16)
        gl.barrier()


@gluon.jit
def _resolve_tile_mask(
    tiles_addr,
    loc,
    tile_id,
    sequence_tiles,
    boundary_lo,
    boundary_hi,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    tail_hi,
    tid4,
    zero_i32,
    is_window_active: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
):
    """Resolve per-tile key window bounds, tile key origin, and boundary predicate."""
    if is_window_active:
        tile_k = tile_id * _GL_BLOCK_N
        is_boundary = (tile_id < boundary_lo) | (tile_id >= boundary_hi)
        return k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary
    elif mask_block_lengths:
        k_hi = (zero_i32 + lds_i32(tiles_addr + 128 + loc * 4)) - tid4 * 2
        return zero_i32, k_hi, zero_i32, k_hi, zero_i32, False
    elif mask_ragged_tail:
        return zero_i32, tail_hi, zero_i32, tail_hi, zero_i32, tile_id == (sequence_tiles - 1)
    else:
        return zero_i32, zero_i32, zero_i32, zero_i32, zero_i32, False


@gluon.jit
def _qk_scale_tile64(
    q_frags,
    q_ldm_addr,
    q_scales,
    k_addr,
    meta_base,
    k_off0,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    tile_k,
    is_boundary,
    tid4,
    zero_i32,
    head_dim: gl.constexpr,
    hybrid_d256: gl.constexpr,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
    ks_off: gl.constexpr,
    lg_off: gl.constexpr,
    inter_subtile_barrier: gl.constexpr,
):
    """Run QK MMA + precomputed-``lg`` scaling across both 32-token subtiles of one K64 tile."""
    qks0 = qk_subtile_32tok(
        q_frags, q_ldm_addr, k_addr, k_off0, zero_i32, 0, head_dim, hybrid_d256=hybrid_d256
    )
    sc0, m_a0, m_a1 = scale_mask_subtile(
        qks0, q_scales, meta_base, tid4, k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary, 0,
        boundary_mode, has_left, safe_softmax, fused_q_scale, ks_off=ks_off, lg_off=lg_off,
        precomputed_lg=True,
    )  # fmt: skip
    if inter_subtile_barrier:
        sched_barrier()
    qks1 = qk_subtile_32tok(
        q_frags, q_ldm_addr, k_addr, k_off0, zero_i32, 1, head_dim, hybrid_d256=hybrid_d256
    )
    sc1, m_b0, m_b1 = scale_mask_subtile(
        qks1, q_scales, meta_base, tid4, k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary, 1,
        boundary_mode, has_left, safe_softmax, fused_q_scale, ks_off=ks_off, lg_off=lg_off,
        precomputed_lg=True,
    )  # fmt: skip
    return sc0, sc1, max2(m_a0, m_b0, safe_softmax), max2(m_a1, m_b1, safe_softmax)


@gluon.jit
def _compute_kbias_chunk16(
    q_frags,
    q_ldm_addr,
    q_scales,
    kc_ptr,
    kcs_ptr,
    stage_addr,
    kb_row_addr,
    tiles_addr,
    kv_tile_base,
    chunk_base,
    sequence_tiles,
    zero_i32,
    head_dim: gl.constexpr,
    skip_dense_routing: gl.constexpr,
):
    """Compute FP32 ``k_bias[64, 16]`` in one async stage reusing ``v_smem``."""
    tid = tid_i32(chunk_base)
    lane = tid & 31
    tid4 = lane & 3

    cpr: gl.constexpr = head_dim // 16
    iters: gl.constexpr = (32 * cpr) // 128
    half_bytes: gl.constexpr = 16 * head_dim
    kcs_addr = stage_addr + 32 * head_dim

    for s in gl.static_range(iters):
        idx = s * 128 + tid
        row32 = idx // cpr
        col16 = idx % cpr
        half = row32 >> 4
        r16 = row32 & 15
        term = r16 >> 3
        t_loc = r16 & 7
        tile_in_chunk = half * 8 + t_loc
        if skip_dense_routing:
            t_idx = gl.minimum(chunk_base + tile_in_chunk, sequence_tiles - 1).to(gl.int64)
        else:
            t_idx = lds_i32(tiles_addr + tile_in_chunk * 4).to(gl.int64)
        g_ptr = (
            kc_ptr
            + ((kv_tile_base + t_idx) * 2 + term.to(gl.int64)) * head_dim
            + (col16 * 16).to(gl.int64)
        )
        if head_dim == 64:
            s_off = half * half_bytes + r16 * 64 + (col16 ^ ((r16 >> 1) & 3)) * 16
        elif head_dim == 128:
            s_off = half * half_bytes + r16 * 128 + (col16 ^ (r16 & 7)) * 16
        else:
            half_d = col16 >> 3
            c8 = col16 & 7
            s_off = half * half_bytes + half_d * 2048 + r16 * 128 + (c8 ^ (r16 & 7)) * 16
        cp_async_cg_16(stage_addr + s_off, g_ptr)

    is_kcs = tid < 32
    kcs_tloc = (tid >> 1) & 15
    kcs_term = tid & 1
    if skip_dense_routing:
        kcs_t = gl.minimum(chunk_base + kcs_tloc, sequence_tiles - 1).to(gl.int64)
    else:
        kcs_t = lds_i32(tiles_addr + kcs_tloc * 4).to(gl.int64)
    kcs_val = ldg_ca_f32_if(kcs_ptr + (kv_tile_base + kcs_t) * 2 + kcs_term.to(gl.int64), is_kcs)
    sts_f32_if(kcs_addr + tid * 4, kcs_val, is_kcs)

    cp_async_commit()
    cp_async_wait(0)
    gl.barrier()

    r_idx = lane & 7
    m_idx = lane >> 3
    z4 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qs0, qs1 = q_scales
    n_pairs: gl.constexpr = head_dim // 64

    for half in gl.static_range(2):
        h_addr = stage_addr + half * half_bytes
        acc0 = z4
        acc1 = z4
        if head_dim == 64:
            b_off = r_idx * 64 + (((r_idx >> 1) & 3) ^ m_idx) * 16
            k0a, k0b, k0c, k0d = ldmatrix_x4_shared(h_addr + b_off, 0)
            k1a, k1b, k1c, k1d = ldmatrix_x4_shared(h_addr + b_off, 512)
            qa0, qa1, qa2, qa3 = q_frags[0]
            qb0, qb1, qb2, qb3 = q_frags[1]
            acc0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k0a, k0b, *acc0)
            acc0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k0c, k0d, *acc0)
            acc1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k1a, k1b, *acc1)
            acc1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k1c, k1d, *acc1)
        else:
            b_off0 = r_idx * 128 + (r_idx ^ m_idx) * 16
            for p in gl.static_range(n_pairs):
                if head_dim == 256 and p >= 2:
                    qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, (2 * (p - 2)) * 512)
                    qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(q_ldm_addr, (2 * (p - 2) + 1) * 512)
                else:
                    qa0, qa1, qa2, qa3 = q_frags[2 * p]
                    qb0, qb1, qb2, qb3 = q_frags[2 * p + 1]
                b_addr = (
                    h_addr + (2048 if p >= 2 else 0) + (b_off0 if ((p & 1) == 0) else (b_off0 ^ 64))
                )
                k0a, k0b, k0c, k0d = ldmatrix_x4_shared(b_addr, 0)
                k1a, k1b, k1c, k1d = ldmatrix_x4_shared(b_addr, 1024)
                acc0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k0a, k0b, *acc0)
                acc0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k0c, k0d, *acc0)
                acc1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k1a, k1b, *acc1)
                acc1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k1c, k1d, *acc1)

        s_base = kcs_addr + half * 64 + tid4 * 16
        se0, se1 = lds_v2_f32(s_base, 0)
        so0, so1 = lds_v2_f32(s_base, 8)
        kb0_e = gl.fma(acc0[0].to(gl.float32), se0, acc1[0].to(gl.float32) * se1) * qs0
        kb0_o = gl.fma(acc0[1].to(gl.float32), so0, acc1[1].to(gl.float32) * so1) * qs0
        kb1_e = gl.fma(acc0[2].to(gl.float32), se0, acc1[2].to(gl.float32) * se1) * qs1
        kb1_o = gl.fma(acc0[3].to(gl.float32), so0, acc1[3].to(gl.float32) * so1) * qs1

        col_off = (half * 8 + tid4 * 2) * 4
        sts_f32(kb_row_addr + col_off, kb0_e, 0)
        sts_f32(kb_row_addr + col_off, kb0_o, 4)
        sts_f32(kb_row_addr + col_off, kb1_e, 512)
        sts_f32(kb_row_addr + col_off, kb1_o, 516)
    gl.barrier()


@gluon.jit
def _vmean_weight(kb_addr, tot_addr, off: gl.constexpr, c, chunk_len, frame):
    """Rebase one tile's exact FP32 probability mass into the chunk-end running frame."""
    tf = lds_f32(kb_addr, off)
    tt = lds_f32(tot_addr, off)
    active = (c < chunk_len) & (tt > 0.0) & (tf != -float("inf"))
    diff = gl.where(active, tf - frame, -1000.0)
    return gl.where(active, tt * gl.exp2(diff) * 255.0, 0.0)


@gluon.jit
def _vmean_pair_weights(
    pf_r, tot_r, pf_off: gl.constexpr, tot_off: gl.constexpr, c_e, c_o, chunk_len, frame
):
    """Rebase one K128 pair's two tile masses with a single ``exp2`` from in-place ``pf``."""
    pf = lds_f32(pf_r, pf_off)
    te, to = lds_v2_f32(tot_r, tot_off)
    p_ok = (c_e < chunk_len) & (pf != -float("inf")) & (frame != -float("inf"))
    diff = gl.where(p_ok, pf - frame, -1000.0)
    scale = gl.where(p_ok, gl.exp2(diff) * 255.0, 0.0)
    we = gl.where((c_e < chunk_len) & (te > 0.0), te * scale, 0.0)
    wo = gl.where((c_o < chunk_len) & (to > 0.0), to * scale, 0.0)
    return we, wo


@gluon.jit
def _flush_vmean_chunk16(
    accs,
    kb_row_addr,
    stage_addr,
    tiles_addr,
    vm_ptr,
    kv_tile_base,
    chunk_base,
    chunk_len,
    sequence_tiles,
    run_max0,
    run_max1,
    run_bias0,
    run_bias1,
    zero_mask,
    head_dim: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    paired_k128: gl.constexpr,
):
    """Fold up to 16 tiles of BF16 ``value_mean`` into FP32 accumulators via ``m16n8k16``."""
    tid = tid_i32(chunk_base)
    lane = tid & 31
    tid4 = lane & 3

    strip_d: gl.constexpr = 64 if head_dim == 64 else 128
    n_strips: gl.constexpr = head_dim // strip_d
    chunks_per_strip: gl.constexpr = (16 * strip_d) // 8
    copy_iters: gl.constexpr = chunks_per_strip // 128
    cpr: gl.constexpr = strip_d // 8

    r_idx = lane & 7
    m_idx = lane >> 3
    row_k = r_idx + ((m_idx & 1) * 8)
    col_g = m_idx >> 1

    kb_r = kb_row_addr + tid4 * 8
    pf_r = kb_row_addr + tid4 * 4
    tot_r = kb_row_addr + _GL_KB_BYTES + tid4 * 8
    frame0 = run_max0 + run_bias0
    frame1 = run_max1 + run_bias1
    c_e0 = tid4 * 2
    c_o0 = c_e0 + 1
    c_e1 = c_e0 + 8
    c_o1 = c_e0 + 9

    new_accs = ()
    for st in gl.static_range(n_strips):
        for s in gl.static_range(copy_iters):
            idx = s * 128 + tid
            r16 = idx // cpr
            c16 = idx % cpr
            if skip_dense_routing:
                t_idx = gl.minimum(chunk_base + r16, sequence_tiles - 1).to(gl.int64)
            else:
                t_idx = lds_i32(tiles_addr + r16 * 4).to(gl.int64)
            g_p = vm_ptr + (kv_tile_base + t_idx) * head_dim + (st * strip_d + c16 * 8)
            slab = c16 >> 3
            c8 = c16 & 7
            s_off = slab * 2048 + r16 * 128 + (c8 ^ (r16 & 7)) * 16
            cp_async_cg_16(stage_addr + s_off, g_p)
        cp_async_commit()

        # Overlap exp2 weight rebasing & 2-term BF16 packing with value_mean cp.async.
        if paired_k128:
            w0_a0, w0_a1 = _vmean_pair_weights(pf_r, tot_r, 0, 0, c_e0, c_o0, chunk_len, frame0)
            w1_a0, w1_a1 = _vmean_pair_weights(pf_r, tot_r, 512, 512, c_e0, c_o0, chunk_len, frame1)
            w0_b0, w0_b1 = _vmean_pair_weights(pf_r, tot_r, 16, 32, c_e1, c_o1, chunk_len, frame0)
            w1_b0, w1_b1 = _vmean_pair_weights(pf_r, tot_r, 528, 544, c_e1, c_o1, chunk_len, frame1)
        else:
            w0_a0 = _vmean_weight(kb_r, tot_r, 0, c_e0, chunk_len, frame0)
            w0_a1 = _vmean_weight(kb_r, tot_r, 4, c_o0, chunk_len, frame0)
            w1_a0 = _vmean_weight(kb_r, tot_r, 512, c_e0, chunk_len, frame1)
            w1_a1 = _vmean_weight(kb_r, tot_r, 516, c_o0, chunk_len, frame1)
            w0_b0 = _vmean_weight(kb_r, tot_r, 32, c_e1, chunk_len, frame0)
            w0_b1 = _vmean_weight(kb_r, tot_r, 36, c_o1, chunk_len, frame0)
            w1_b0 = _vmean_weight(kb_r, tot_r, 544, c_e1, chunk_len, frame1)
            w1_b1 = _vmean_weight(kb_r, tot_r, 548, c_o1, chunk_len, frame1)
        a0 = pack_2f32(w0_a0, w0_a1, True)
        a1 = pack_2f32(w1_a0, w1_a1, True)
        a2 = pack_2f32(w0_b0, w0_b1, True)
        a3 = pack_2f32(w1_b0, w1_b1, True)
        # Two-term BF16 weight split keeps value_mean restoration within ~1.5e-5 (16-bit mantissa)
        # so FP16/FP32 constant values restore without 7-bit BF16 weight rounding (~2^-8).
        a0_lo = pack_2f32(
            w0_a0 - w0_a0.to(gl.bfloat16).to(gl.float32),
            w0_a1 - w0_a1.to(gl.bfloat16).to(gl.float32),
            True,
        )
        a1_lo = pack_2f32(
            w1_a0 - w1_a0.to(gl.bfloat16).to(gl.float32),
            w1_a1 - w1_a1.to(gl.bfloat16).to(gl.float32),
            True,
        )
        a2_lo = pack_2f32(
            w0_b0 - w0_b0.to(gl.bfloat16).to(gl.float32),
            w0_b1 - w0_b1.to(gl.bfloat16).to(gl.float32),
            True,
        )
        a3_lo = pack_2f32(
            w1_b0 - w1_b0.to(gl.bfloat16).to(gl.float32),
            w1_b1 - w1_b1.to(gl.bfloat16).to(gl.float32),
            True,
        )

        cp_async_wait(0)
        gl.barrier()

        rd_addr = stage_addr
        for lkp in gl.static_range(strip_d // 32):
            acc_kp = accs[st * (strip_d // 32) + lkp]
            slab_off = (lkp // 2) * 2048
            c_base_in_slab = (lkp & 1) * 4
            c0 = c_base_in_slab + col_g
            c1 = c_base_in_slab + 2 + col_g
            b0a, b1a, b0b, b1b = ldmatrix_x4_trans_shared(
                rd_addr + slab_off + row_k * 128 + (c0 ^ (row_k & 7)) * 16
            )
            r0 = mma_m16n8k16_bf16(
                a0, a1, a2, a3, b0a, b1a, acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3]
            )
            r0 = mma_m16n8k16_bf16(a0_lo, a1_lo, a2_lo, a3_lo, b0a, b1a, *r0)
            r1 = mma_m16n8k16_bf16(
                a0, a1, a2, a3, b0b, b1b, acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7]
            )
            r1 = mma_m16n8k16_bf16(a0_lo, a1_lo, a2_lo, a3_lo, b0b, b1b, *r1)
            b0c, b1c, b0d, b1d = ldmatrix_x4_trans_shared(
                rd_addr + slab_off + row_k * 128 + (c1 ^ (row_k & 7)) * 16
            )
            r2 = mma_m16n8k16_bf16(
                a0, a1, a2, a3, b0c, b1c, acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11]
            )
            r2 = mma_m16n8k16_bf16(a0_lo, a1_lo, a2_lo, a3_lo, b0c, b1c, *r2)
            r3 = mma_m16n8k16_bf16(
                a0, a1, a2, a3, b0d, b1d, acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15]
            )
            r3 = mma_m16n8k16_bf16(a0_lo, a1_lo, a2_lo, a3_lo, b0d, b1d, *r3)
            upd = r0 + r1 + r2 + r3
            new_accs += (upd,)
            if head_dim == 256:
                rd_addr = chain_pv_addr(rd_addr, upd, zero_mask)
        gl.barrier()
    return new_accs


@gluon.jit
def _paired_softmax_pack(
    sc0a,
    sc0b,
    sc1a,
    sc1b,
    m0_t0,
    m1_t0,
    m0_t1,
    m1_t1,
    q_scales,
    meta_base,
    kb_row_addr,
    loc0,
    pair,
    has_second,
    tid4,
    sm_state,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """Run paired-K128 online softmax, in-place ``pf``/``tot`` store, and probability packing."""
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1 = sm_state
    kb_slot0 = kb_row_addr + loc0 * 4
    kb0_t0, kb0_t1 = lds_v2_f32(kb_slot0, 0)
    kb1_t0, kb1_t1 = lds_v2_f32(kb_slot0, 512)

    if safe_softmax:
        bm0_t0 = quad_max_propagate_nan_f32(m0_t0)
        bm1_t0 = quad_max_propagate_nan_f32(m1_t0)
        bm0_t1 = gl.where(has_second, quad_max_propagate_nan_f32(m0_t1), -float("inf"))
        bm1_t1 = gl.where(has_second, quad_max_propagate_nan_f32(m1_t1), -float("inf"))
        has_b0_t0 = bm0_t0 != -float("inf")
        has_b1_t0 = bm1_t0 != -float("inf")
        has_b0_t1 = has_second & (bm0_t1 != -float("inf"))
        has_b1_t1 = has_second & (bm1_t1 != -float("inf"))
        f0_t0 = gl.where(has_b0_t0, bm0_t0 + kb0_t0, -float("inf"))
        f1_t0 = gl.where(has_b1_t0, bm1_t0 + kb1_t0, -float("inf"))
        f0_t1 = gl.where(has_b0_t1, bm0_t1 + kb0_t1, -float("inf"))
        f1_t1 = gl.where(has_b1_t1, bm1_t1 + kb1_t1, -float("inf"))
        pf0 = max2(f0_t0, f0_t1, True)
        pf1 = max2(f1_t0, f1_t1, True)
        run_max0, run_bias0, ow0, cw0, has_p0, safe_pf0 = advance_tile_max_safe(
            run_max0, run_bias0, pf0, 0.0
        )
        run_max1, run_bias1, ow1, cw1, has_p1, safe_pf1 = advance_tile_max_safe(
            run_max1, run_bias1, pf1, 0.0
        )
        neg_m0_t0 = gl.where(has_b0_t0, kb0_t0 - safe_pf0, -float("inf"))
        neg_m1_t0 = gl.where(has_b1_t0, kb1_t0 - safe_pf1, -float("inf"))
        neg_m0_t1 = gl.where(has_b0_t1, kb0_t1 - safe_pf0, -float("inf"))
        neg_m1_t1 = gl.where(has_b1_t1, kb1_t1 - safe_pf1, -float("inf"))
        pf0_rec = gl.where(has_p0, pf0, -float("inf"))
        pf1_rec = gl.where(has_p1, pf1, -float("inf"))
    else:
        bm0_t0 = quad_max_f32(m0_t0)
        bm1_t0 = quad_max_f32(m1_t0)
        bm0_t1 = quad_max_f32(m0_t1)
        bm1_t1 = quad_max_f32(m1_t1)
        f0_t0 = bm0_t0 + kb0_t0
        f1_t0 = bm1_t0 + kb1_t0
        f0_t1 = gl.where(has_second, bm0_t1 + kb0_t1, -float("inf"))
        f1_t1 = gl.where(has_second, bm1_t1 + kb1_t1, -float("inf"))
        pf0 = gl.maximum(f0_t0, f0_t1)
        pf1 = gl.maximum(f1_t0, f1_t1)
        run_max0, run_bias0, ow0, cw0 = advance_tile_max(run_max0, run_bias0, pf0, 0.0)
        run_max1, run_bias1, ow1, cw1 = advance_tile_max(run_max1, run_bias1, pf1, 0.0)
        has_b0_t0, has_b1_t0 = True, True
        has_b0_t1, has_b1_t1 = has_second, has_second
        neg_m0_t0 = kb0_t0 - pf0
        neg_m1_t0 = kb1_t0 - pf1
        neg_m0_t1 = gl.where(has_second, kb0_t1 - pf0, -float("inf"))
        neg_m1_t1 = gl.where(has_second, kb1_t1 - pf1, -float("inf"))
        pf0_rec, pf1_rec = pf0, pf1

    # Overwrite kb_row_addr[pair & 7] in-place with pair frame (p <= 2p, zero conflict).
    pf_slot = kb_row_addr + (pair & 7) * 4
    is_rep = tid4 == 0
    sts_f32_if(pf_slot, pf0_rec, is_rep, 0)
    sts_f32_if(pf_slot, pf1_rec, is_rep, 512)

    # Pack runs before V wait because mult(cur) is already in meta_base+1024.
    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    quad_src = ((tid4 & 1) << 1) | (tid4 >> 1)
    p0_a0, p0_a1, p0_a2, p0_a3, t0_0a, t1_0a = pack_subtile_32tok(
        sc0a, q_scales, neg_m0_t0, neg_m1_t0, has_b0_t0, has_b1_t0, meta_base, tid4, sel_p,
        quad_src, 0, safe_softmax, fused_q_scale, mult_off=1024,
    )  # fmt: skip
    p0_b0, p0_b1, p0_b2, p0_b3, t0_0b, t1_0b = pack_subtile_32tok(
        sc0b, q_scales, neg_m0_t0, neg_m1_t0, has_b0_t0, has_b1_t0, meta_base, tid4, sel_p,
        quad_src, 1, safe_softmax, fused_q_scale, mult_off=1024,
    )  # fmt: skip
    p1_a0, p1_a1, p1_a2, p1_a3, t0_1a, t1_1a = pack_subtile_32tok(
        sc1a, q_scales, neg_m0_t1, neg_m1_t1, has_b0_t1, has_b1_t1, meta_base, tid4, sel_p,
        quad_src, 0, safe_softmax, fused_q_scale, mult_off=1280,
    )  # fmt: skip
    p1_b0, p1_b1, p1_b2, p1_b3, t0_1b, t1_1b = pack_subtile_32tok(
        sc1b, q_scales, neg_m0_t1, neg_m1_t1, has_b0_t1, has_b1_t1, meta_base, tid4, sel_p,
        quad_src, 1, safe_softmax, fused_q_scale, mult_off=1280,
    )  # fmt: skip

    tot0_0 = quad_sum_f32(t0_0a + t0_0b)
    tot1_0 = quad_sum_f32(t1_0a + t1_0b)
    tot0_1 = quad_sum_f32(t0_1a + t0_1b)
    tot1_1 = quad_sum_f32(t1_1a + t1_1b)
    if safe_softmax:
        tot0_0 = gl.where(has_b0_t0, tot0_0, 0.0)
        tot1_0 = gl.where(has_b1_t0, tot1_0, 0.0)
        tot0_1 = gl.where(has_b0_t1, tot0_1, 0.0)
        tot1_1 = gl.where(has_b1_t1, tot1_1, 0.0)
    tot_slot0 = kb_row_addr + _GL_KB_BYTES + loc0 * 4
    sts_f32_if(tot_slot0, tot0_0, is_rep, 0)
    sts_f32_if(tot_slot0, tot0_1, is_rep, 4)
    sts_f32_if(tot_slot0, tot1_0, is_rep, 512)
    sts_f32_if(tot_slot0, tot1_1, is_rep, 516)
    denom0 = gl.fma(denom0, ow0, (tot0_0 + tot0_1) * cw0)
    denom1 = gl.fma(denom1, ow1, (tot1_0 + tot1_1) * cw1)
    sched_barrier()

    p0_frags = (p0_a0, p0_a1, p0_a2, p0_a3, p0_b0, p0_b1, p0_b2, p0_b3)
    p1_frags = (p1_a0, p1_a1, p1_a2, p1_a3, p1_b0, p1_b1, p1_b2, p1_b3)
    next_sm = (run_max0, run_max1, run_bias0, run_bias1, denom0, denom1)
    return next_sm, (ow0, ow1, cw0, cw1), p0_frags, p1_frags


@gluon.jit
def _single_softmax_pack(
    sc0,
    sc1,
    m_loc0,
    m_loc1,
    q_scales,
    meta_base,
    kb_row_addr,
    loc,
    tid4,
    sm_state,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """Run single-K64 online softmax, exact-frame store, and probability packing."""
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1 = sm_state
    kb_slot = kb_row_addr + loc * 4
    tot_slot = kb_slot + _GL_KB_BYTES
    k_bias0 = lds_f32(kb_slot, 0)
    k_bias1 = lds_f32(kb_slot, 512)
    if safe_softmax:
        block_max0 = quad_max_propagate_nan_f32(m_loc0)
        block_max1 = quad_max_propagate_nan_f32(m_loc1)
        tb0 = gl.where(block_max0 != -float("inf"), k_bias0, 0.0)
        tb1 = gl.where(block_max1 != -float("inf"), k_bias1, 0.0)
        run_max0, run_bias0, ow0, cw0, has_b0, safe_m0 = advance_tile_max_safe(
            run_max0, run_bias0, block_max0, tb0
        )
        run_max1, run_bias1, ow1, cw1, has_b1, safe_m1 = advance_tile_max_safe(
            run_max1, run_bias1, block_max1, tb1
        )
        neg_m0, neg_m1 = -safe_m0, -safe_m1
    else:
        block_max0 = quad_max_f32(m_loc0)
        block_max1 = quad_max_f32(m_loc1)
        run_max0, run_bias0, ow0, cw0 = advance_tile_max(run_max0, run_bias0, block_max0, k_bias0)
        run_max1, run_bias1, ow1, cw1 = advance_tile_max(run_max1, run_bias1, block_max1, k_bias1)
        has_b0 = block_max0 != -float("inf")
        has_b1 = block_max1 != -float("inf")
        neg_m0 = gl.where(has_b0, -block_max0, 0.0)
        neg_m1 = gl.where(has_b1, -block_max1, 0.0)

    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    quad_src = ((tid4 & 1) << 1) | (tid4 >> 1)
    pa0, pa1, pa2, pa3, sum0a, sum1a = pack_subtile_32tok(
        sc0, q_scales, neg_m0, neg_m1, has_b0, has_b1, meta_base, tid4, sel_p, quad_src, 0,
        safe_softmax, fused_q_scale, mult_off=512,
    )  # fmt: skip
    sched_barrier()
    pb0, pb1, pb2, pb3, sum0b, sum1b = pack_subtile_32tok(
        sc1, q_scales, neg_m0, neg_m1, has_b0, has_b1, meta_base, tid4, sel_p, quad_src, 1,
        safe_softmax, fused_q_scale, mult_off=512,
    )  # fmt: skip

    tot0 = quad_sum_f32(sum0a + sum0b)
    tot1 = quad_sum_f32(sum1a + sum1b)
    tile_frame0 = gl.where(has_b0, block_max0 + k_bias0, -float("inf"))
    tile_frame1 = gl.where(has_b1, block_max1 + k_bias1, -float("inf"))
    tile_tot0 = gl.where(has_b0, tot0, 0.0)
    tile_tot1 = gl.where(has_b1, tot1, 0.0)
    is_rep = tid4 == 0
    sts_f32_if(kb_slot, tile_frame0, is_rep, 0)
    sts_f32_if(kb_slot, tile_frame1, is_rep, 512)
    sts_f32_if(tot_slot, tile_tot0, is_rep, 0)
    sts_f32_if(tot_slot, tile_tot1, is_rep, 512)

    rsum0 = tile_tot0 * cw0 if safe_softmax else (tot0 * cw0)
    rsum1 = tile_tot1 * cw1 if safe_softmax else (tot1 * cw1)
    denom0 = gl.fma(denom0, ow0, rsum0)
    denom1 = gl.fma(denom1, ow1, rsum1)

    p_frags = (pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3)
    next_sm = (run_max0, run_max1, run_bias0, run_bias1, denom0, denom1)
    return next_sm, (ow0, ow1, cw0, cw1), p_frags


@gluon.jit
def _run_kv_pingpong_loop(
    q_state,
    kv_ptrs,
    route_state,
    smem_addrs,
    window_state,
    kv_tile_base,
    first_tile,
    tile_end,
    sequence_tiles,
    tail_hi,
    tid,
    tid4,
    zero_i32,
    zero_mask,
    sm_state,
    accs,
    head_dim: gl.constexpr,
    paired_k128: gl.constexpr,
    hybrid_d256: gl.constexpr,
    is_window_active: gl.constexpr,
    has_left: gl.constexpr,
    boundary_mode: gl.constexpr,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    per_query_routes: gl.constexpr,
):
    """Run unified single-K64 / paired-K128 K/V ping-pong loop over all selected tiles."""
    q_scales, q_frags, q_ldm_addr = q_state
    (
        key_ptr,
        value_ptr,
        key_scale_ptr,
        key_center_ptr,
        key_center_scale_ptr,
        value_scale_multiplier_ptr,
        value_mean_ptr,
        block_lengths_ptr,
    ) = kv_ptrs
    (
        route_base,
        routed_sparse_tile_count,
        selected_sparse_tile_count,
        sparse_key_blocks,
        stride_rr,
        use_sparse_routes,
    ) = route_state
    k_addr, v_addr, meta_base, kb_row_addr, k_off0, v_off = smem_addrs
    boundary_lo, boundary_hi, k_lo0, k_hi0, k_lo1, k_hi1 = window_state
    tile_bytes: gl.constexpr = 64 * head_dim
    step_tiles: gl.constexpr = 2 if paired_k128 else 1
    tiles_addr = meta_base + (1536 if paired_k128 else 768)
    active_tiles = tile_end - first_tile

    if skip_dense_routing:
        t0_init = first_tile
        t1_init = gl.minimum(first_tile + 1, tile_end - 1) if paired_k128 else first_tile
    else:
        t0_init = tile_offset(
            route_base, zero_mask, routed_sparse_tile_count, selected_sparse_tile_count,
            sparse_key_blocks, stride_rr, use_sparse_routes, per_query_routes,
        )  # fmt: skip
        t1_init = (
            tile_offset(
                route_base,
                gl.minimum(zero_mask + 1, tile_end - 1),
                routed_sparse_tile_count,
                selected_sparse_tile_count,
                sparse_key_blocks,
                stride_rr,
                use_sparse_routes,
                per_query_routes,
            )
            if paired_k128
            else t0_init
        )
    m_pf = _prefetch_k_and_mult(
        key_ptr, key_scale_ptr, value_scale_multiplier_ptr, kv_tile_base, k_addr, meta_base,
        t0_init, t1_init, zero_mask, head_dim, paired_k128,
    )  # fmt: skip
    cp_async_commit()

    step_count = (active_tiles + 1) // 2 if paired_k128 else active_tiles
    for step in range(step_count):
        rel_pos = step * step_tiles
        pos = first_tile + rel_pos
        loc = rel_pos & 15
        if loc == 0:
            _load_chunk_routes(
                route_base, block_lengths_ptr, tiles_addr, pos, tile_end, sequence_tiles,
                routed_sparse_tile_count, selected_sparse_tile_count, sparse_key_blocks, stride_rr,
                use_sparse_routes, tid, skip_dense_routing, mask_block_lengths, per_query_routes,
                16 + step_tiles,
            )  # fmt: skip
            _compute_kbias_chunk16(
                q_frags, q_ldm_addr, q_scales, key_center_ptr, key_center_scale_ptr, v_addr,
                kb_row_addr, tiles_addr, kv_tile_base, pos, sequence_tiles, zero_i32, head_dim,
                skip_dense_routing,
            )  # fmt: skip

        # Store mult + precomputed log2_v_scale(mult) before the existing K barrier.
        if paired_k128:
            sts_f32(meta_base + 1024 + tid * 4, m_pf, 0)
            sts_f32(meta_base + 512 + tid * 4, log2_v_scale(m_pf), 0)
        else:
            sts_f32_if(meta_base + 512 + tid * 4, m_pf, tid < 64)
            sts_f32_if(meta_base + 256 + tid * 4, log2_v_scale(m_pf), tid < 64)
        cp_async_wait(0)
        gl.barrier()

        t0_cur = pos if skip_dense_routing else lds_i32(tiles_addr + loc * 4)
        t1_cur = (
            (
                gl.minimum(pos + 1, tile_end - 1)
                if skip_dense_routing
                else lds_i32(tiles_addr + (loc + 1) * 4)
            )
            if paired_k128
            else t0_cur
        )
        _prefetch_v_step(
            value_ptr, kv_tile_base, v_addr, t0_cur, t1_cur, zero_mask, head_dim, paired_k128
        )
        cp_async_commit()

        lo0_0, hi0_0, lo1_0, hi1_0, tk_0, is_b0 = _resolve_tile_mask(
            tiles_addr, loc, t0_cur, sequence_tiles, boundary_lo, boundary_hi, k_lo0, k_hi0,
            k_lo1, k_hi1, tail_hi, tid4, zero_i32, is_window_active, mask_block_lengths,
            mask_ragged_tail,
        )  # fmt: skip
        sc0a, sc0b, m0_t0, m1_t0 = _qk_scale_tile64(
            q_frags, q_ldm_addr, q_scales, k_addr, meta_base, k_off0, lo0_0, hi0_0, lo1_0, hi1_0,
            tk_0, is_b0, tid4, zero_i32, head_dim, hybrid_d256, boundary_mode, has_left,
            safe_softmax, fused_q_scale, 0, 512 if paired_k128 else 256, not paired_k128,
        )  # fmt: skip
        if paired_k128:
            lo0_1, hi0_1, lo1_1, hi1_1, tk_1, is_b1 = _resolve_tile_mask(
                tiles_addr, loc + 1, t1_cur, sequence_tiles, boundary_lo, boundary_hi, k_lo0,
                k_hi0, k_lo1, k_hi1, tail_hi, tid4, zero_i32, is_window_active, mask_block_lengths,
                mask_ragged_tail,
            )  # fmt: skip
            sc1a, sc1b, m0_t1, m1_t1 = _qk_scale_tile64(
                q_frags, q_ldm_addr, q_scales, k_addr + tile_bytes, meta_base, k_off0, lo0_1,
                hi0_1, lo1_1, hi1_1, tk_1, is_b1, tid4, zero_i32, head_dim, False, boundary_mode,
                has_left, safe_softmax, fused_q_scale, 256, 768, False,
            )  # fmt: skip
        else:
            sc1a, sc1b, m0_t1, m1_t1 = sc0a, sc0b, m0_t0, m1_t0

        gl.barrier()
        has_next = (step + 1) < step_count
        if has_next:
            t0_nxt = (
                (pos + step_tiles)
                if skip_dense_routing
                else lds_i32(tiles_addr + (loc + step_tiles) * 4)
            )
            t1_nxt = (
                (
                    gl.minimum(pos + 3, tile_end - 1)
                    if skip_dense_routing
                    else lds_i32(tiles_addr + (loc + 3) * 4)
                )
                if paired_k128
                else t0_nxt
            )
            m_pf = _prefetch_k_and_mult(
                key_ptr, key_scale_ptr, value_scale_multiplier_ptr, kv_tile_base, k_addr, meta_base,
                t0_nxt, t1_nxt, zero_mask, head_dim, paired_k128,
            )  # fmt: skip
        cp_async_commit()

        if paired_k128:
            sm_state, weights, p0_frags, p1_frags = _paired_softmax_pack(
                sc0a, sc0b, sc1a, sc1b, m0_t0, m1_t0, m0_t1, m1_t1, q_scales, meta_base,
                kb_row_addr, loc, step, (pos + 1) < tile_end, tid4, sm_state,
                safe_softmax, fused_q_scale,
            )  # fmt: skip
        else:
            sm_state, weights, p0_frags = _single_softmax_pack(
                sc0a, sc0b, m0_t0, m1_t0, q_scales, meta_base, kb_row_addr, loc, tid4, sm_state,
                safe_softmax, fused_q_scale,
            )  # fmt: skip
            p1_frags = p0_frags
            sched_barrier()
        ow0, ow1, cw0, cw1 = weights

        cp_async_wait(1)
        gl.barrier()

        softmax_done = sm_state[4].to(gl.int32, bitcast=True) ^ sm_state[5].to(
            gl.int32, bitcast=True
        )
        chain_all: gl.constexpr = head_dim == 256
        chain_mid: gl.constexpr = head_dim == 128
        pv_addr = (
            ((v_addr + v_off) ^ (softmax_done & zero_mask))
            if (chain_all or chain_mid)
            else (v_addr + v_off)
        )
        n_kp: gl.constexpr = head_dim // 32
        new_accs = ()
        for kp in gl.static_range(n_kp):
            if paired_k128:
                acc_kp = pv_kpair_paired_k128(
                    accs[kp], p0_frags, p1_frags, pv_addr, pv_addr + tile_bytes, ow0, ow1, cw0, cw1,
                    zero_i32, kp, skip_mul=True,
                )  # fmt: skip
            else:
                acc_kp = pv_kpair_32ch(
                    accs[kp], p0_frags, pv_addr, ow0, ow1, cw0, cw1, zero_i32, kp, skip_mul=True
                )
            new_accs += (acc_kp,)
            if (chain_all and (kp + 1 < n_kp)) or (chain_mid and (kp == 1)):
                pv_addr = chain_pv_addr(pv_addr, acc_kp, zero_mask)
        accs = new_accs
        gl.barrier()

        if (loc == (16 - step_tiles)) | (~has_next):
            chunk_base = pos - loc
            chunk_len = gl.minimum(loc + 2, tile_end - chunk_base) if paired_k128 else (loc + 1)
            accs = _flush_vmean_chunk16(
                accs, kb_row_addr, v_addr, tiles_addr, value_mean_ptr, kv_tile_base, chunk_base,
                chunk_len, sequence_tiles, sm_state[0], sm_state[1], sm_state[2], sm_state[3],
                zero_mask, head_dim, skip_dense_routing, paired_k128,
            )  # fmt: skip

    return sm_state, accs


@gluon.jit
def _store_sparse_epilogue(
    output_ptr,
    coarse_output_ptr,
    coarse_gate_ptr,
    sinks_ptr,
    lse_ptr,
    accs,
    sm_state,
    query_block_offset,
    global_query_block_offset,
    query_storage_sequence_length,
    output_sequence_length,
    sparse_query_blocks,
    heads,
    stride_ob,
    stride_oh,
    stride_on,
    stride_cb,
    stride_ch,
    stride_cq,
    stride_gb,
    stride_gh,
    stride_gn,
    stride_s,
    stride_lb,
    stride_lh,
    stride_lm,
    head_dim: gl.constexpr,
    aligned_output: gl.constexpr,
    is_causal_mode: gl.constexpr,
    has_dense_query_suffix: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    has_sink: gl.constexpr,
    store_lse: gl.constexpr,
    safe_empty: gl.constexpr,
):
    """Normalize accumulators, fold optional sinks/LSE/coarse residual, and store output."""
    out_dtype: gl.constexpr = output_ptr.dtype.element_ty
    is_fp32: gl.constexpr = out_dtype == gl.float32
    is_bf16: gl.constexpr = out_dtype == gl.bfloat16
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1 = sm_state

    # Re-read %ctaid / %tid in the epilogue so output coords stay dead across the tile loop.
    tid_e = tid_i32(denom0.to(gl.int32, bitcast=True))
    m_warp = tid_e >> 5
    lane = tid_e & 31
    gid = lane >> 2
    tid4 = lane & 3
    head, local_query_block = schedule_program_coords(
        ctaid_i32(1),
        ctaid_i32(0),
        heads,
        global_query_block_offset,
        sparse_query_blocks,
        has_dense_query_suffix,
        is_causal_mode=is_causal_mode,
    )
    batch = ctaid_i32(2)

    row0 = (local_query_block * _GL_BLOCK_N + m_warp * 16 + gid).to(gl.int64)
    row1 = row0 + 8
    row0_ok = row0 < output_sequence_length
    row1_ok = row1 < output_sequence_length

    if safe_empty or has_sink or store_lse:
        has0 = run_max0 != -float("inf")
        has1 = run_max1 != -float("inf")
        safe_d0 = gl.where(has0 & (denom0 != 0.0), denom0, 1.0)
        safe_d1 = gl.where(has1 & (denom1 != 0.0), denom1, 1.0)
        inv_d0 = 1.0 / (safe_d0 * 255.0)
        inv_d1 = 1.0 / (safe_d1 * 255.0)
        if has_sink:
            lse_kv0 = (run_max0 + run_bias0) + gl.log2(safe_d0)
            lse_kv1 = (run_max1 + run_bias1) + gl.log2(safe_d1)
            sink_ln = gl.load(sinks_ptr + head.to(gl.int64) * stride_s).to(gl.float32)
            os0, lse0 = fold_attention_sink_log2(lse_kv0, has0, sink_ln)
            os1, lse1 = fold_attention_sink_log2(lse_kv1, has1, sink_ln)
            sc0, sc1 = os0 * inv_d0, os1 * inv_d1
        else:
            sc0 = gl.where(has0, inv_d0, 0.0)
            sc1 = gl.where(has1, inv_d1, 0.0)
            lse0 = gl.where(
                has0, ((run_max0 + run_bias0) + gl.log2(safe_d0)) * _GL_LN2, -float("inf")
            )
            lse1 = gl.where(
                has1, ((run_max1 + run_bias1) + gl.log2(safe_d1)) * _GL_LN2, -float("inf")
            )
        if store_lse:
            lse_bh = lse_ptr + batch.to(gl.int64) * stride_lb + head.to(gl.int64) * stride_lh
            is_rep = tid4 == 0
            stg_if(lse_bh + row0 * stride_lm, lse0, is_rep & row0_ok, True)
            stg_if(lse_bh + row1 * stride_lm, lse1, is_rep & row1_ok, True)
    else:
        sc0 = 1.0 / (gl.maximum(denom0, 1e-30) * 255.0)
        sc1 = 1.0 / (gl.maximum(denom1, 1e-30) * 255.0)

    out_bh = output_ptr + batch.to(gl.int64) * stride_ob + head.to(gl.int64) * stride_oh
    out_r0 = out_bh + row0 * stride_on
    out_r1 = out_bh + row1 * stride_on
    coarse_row = coarse_output_ptr
    gate_r0 = coarse_gate_ptr
    gate_r1 = coarse_gate_ptr
    if apply_coarse_residual:
        stored_q_blocks = query_storage_sequence_length // _GL_BLOCK_N
        q64_blk = gl.minimum(query_block_offset + local_query_block, stored_q_blocks - 1)
        coarse_row = (
            coarse_output_ptr
            + batch.to(gl.int64) * stride_cb
            + head.to(gl.int64) * stride_ch
            + q64_blk.to(gl.int64) * stride_cq
        )
        gate_bh = coarse_gate_ptr + batch.to(gl.int64) * stride_gb + head.to(gl.int64) * stride_gh
        gate_r0 = gate_bh + row0 * stride_gn
        gate_r1 = gate_bh + row1 * stride_gn
    col_off = (tid4 * 2).to(gl.int64)
    n_kp: gl.constexpr = head_dim // 32
    for kp in gl.static_range(n_kp):
        acc_kp = accs[kp]
        for n8 in gl.static_range(4):
            v0 = acc_kp[n8 * 4 + 0] * sc0
            v1 = acc_kp[n8 * 4 + 1] * sc0
            v2 = acc_kp[n8 * 4 + 2] * sc1
            v3 = acc_kp[n8 * 4 + 3] * sc1
            base_col = kp * 32 + n8 * 8
            if apply_coarse_residual:
                c0 = gl.load(coarse_row + base_col + col_off + 0)
                c1 = gl.load(coarse_row + base_col + col_off + 1)
                g00 = gl.load(gate_r0 + base_col + col_off + 0, mask=row0_ok, other=0.0).to(
                    gl.float32
                )
                g01 = gl.load(gate_r0 + base_col + col_off + 1, mask=row0_ok, other=0.0).to(
                    gl.float32
                )
                g10 = gl.load(gate_r1 + base_col + col_off + 0, mask=row1_ok, other=0.0).to(
                    gl.float32
                )
                g11 = gl.load(gate_r1 + base_col + col_off + 1, mask=row1_ok, other=0.0).to(
                    gl.float32
                )
                v0 = gl.fma(g00, c0, v0)
                v1 = gl.fma(g01, c1, v1)
                v2 = gl.fma(g10, c0, v2)
                v3 = gl.fma(g11, c1, v3)
            if is_fp32:
                if aligned_output:
                    stg_v2_f32_if(out_r0 + base_col + col_off, v0, v1, row0_ok)
                    stg_v2_f32_if(out_r1 + base_col + col_off, v2, v3, row1_ok)
                else:
                    gl.store(out_r0 + base_col + col_off + 0, v0, mask=row0_ok)
                    gl.store(out_r0 + base_col + col_off + 1, v1, mask=row0_ok)
                    gl.store(out_r1 + base_col + col_off + 0, v2, mask=row1_ok)
                    gl.store(out_r1 + base_col + col_off + 1, v3, mask=row1_ok)
            elif aligned_output:
                stg_if(out_r0 + base_col + col_off, pack_2f32(v0, v1, is_bf16), row0_ok, False)
                stg_if(out_r1 + base_col + col_off, pack_2f32(v2, v3, is_bf16), row1_ok, False)
            else:
                gl.store(out_r0 + base_col + col_off + 0, v0.to(out_dtype), mask=row0_ok)
                gl.store(out_r0 + base_col + col_off + 1, v1.to(out_dtype), mask=row0_ok)
                gl.store(out_r1 + base_col + col_off + 0, v2.to(out_dtype), mask=row1_ok)
                gl.store(out_r1 + base_col + col_off + 1, v3.to(out_dtype), mask=row1_ok)
        if kp + 1 < n_kp:
            sched_barrier()


@gluon.jit(do_not_specialize=_NVIDIA_DO_NOT_SPECIALIZE)
def sparse_piper_attention_nvidia_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    value_scale_multiplier_ptr,
    value_mean_ptr,
    coarse_output_ptr,
    coarse_gate_ptr,
    block_lengths_ptr,
    routes_ptr,
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    output_ptr,
    query_block_offset,
    global_query_block_offset,
    query_start,
    query_storage_sequence_length,
    storage_sequence_length,
    logical_sequence_length,
    output_sequence_length,
    sparse_key_blocks,
    sparse_query_blocks,
    stride_rb,
    stride_rq,
    stride_rr,
    stride_ob,
    stride_oh,
    stride_on,
    stride_cb,
    stride_ch,
    stride_cq,
    stride_gb,
    stride_gh,
    stride_gn,
    heads,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    has_dense_query_suffix: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    paired_k128: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    aligned_output: gl.constexpr,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
    route_counts_ptr=None,
    stride_rh=0,
    stride_cnt_b=0,
    stride_cnt_h=0,
    stride_cnt_q=0,
    route_head_group_size: gl.constexpr = 1,
    per_query_routes: gl.constexpr = False,
    lse_ptr=None,
    stride_lb=0,
    stride_lh=0,
    stride_lm=1,
    store_lse: gl.constexpr = False,
    window_mode: gl.constexpr = "none",
    window_left=-1,
    window_right=-1,
):
    """Run Unified K64/K128 Sparse/Dense Piper Attention on NVIDIA SM80+ via direct MMA."""
    gl.static_assert(
        head_dim == 64 or head_dim == 128 or head_dim == 256  # noqa: PLR1714
    )
    gl.static_assert((not paired_k128) or head_dim != 256)
    gl.static_assert(
        window_mode == "none" or window_mode == "causal" or window_mode == "windowed"  # noqa: PLR1714
    )
    gl.static_assert((window_mode == "none") or skip_dense_routing)
    gl.static_assert((window_mode == "none") or (not mask_block_lengths))
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    is_window_active: gl.constexpr = is_causal_mode or is_windowed_mode
    has_left: gl.constexpr = is_windowed_mode
    tile_bytes: gl.constexpr = 64 * head_dim
    kv_slots: gl.constexpr = 2 if paired_k128 else 1
    hybrid_d256: gl.constexpr = head_dim == 256
    boundary_mode: gl.constexpr = (
        "always"
        if mask_block_lengths
        else ("dynamic" if (mask_ragged_tail or is_window_active) else "none")
    )
    safe_softmax: gl.constexpr = (
        mask_block_lengths
        or per_query_routes
        or store_lse
        or is_windowed_mode
        or (mask_ragged_tail and not is_causal_mode)
    )
    safe_empty: gl.constexpr = per_query_routes or store_lse or is_windowed_mode
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)

    head, local_query_block = schedule_program_coords(
        gl.program_id(1),
        gl.program_id(0),
        heads,
        global_query_block_offset,
        sparse_query_blocks,
        has_dense_query_suffix,
        is_causal_mode=is_causal_mode,
    )
    batch = gl.program_id(2)
    query_block = query_block_offset + local_query_block
    global_query_block = global_query_block_offset + local_query_block
    batch_head = (batch * heads + head).to(gl.int64)
    kv_batch_head = (
        batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    ).to(gl.int64)
    sequence_tiles = storage_sequence_length // _GL_BLOCK_N
    kv_tile_base = kv_batch_head * sequence_tiles.to(gl.int64)

    route_base, routed_sparse_tile_count, selected_sparse_tile_count, use_sparse_routes = (
        resolve_cta_routes(
            routes_ptr,
            head_keep_blocks_ptr,
            route_head_offsets_ptr,
            route_counts_ptr,
            batch,
            head,
            query_block,
            global_query_block,
            sparse_key_blocks,
            sparse_query_blocks,
            stride_rb,
            stride_rq,
            stride_rr,
            stride_rh,
            stride_cnt_b,
            stride_cnt_h,
            stride_cnt_q,
            route_head_group_size,
            per_query_routes,
            skip_dense_routing,
            has_dense_query_suffix,
        )
    )

    raw_tile_end = selected_sparse_tile_count + (sequence_tiles - sparse_key_blocks)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    tid = gl.arange(0, 128, layout).to(gl.int32)
    m_warp = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3
    zero_i32 = gl.zeros([128], gl.int32, layout)
    zero_f32 = gl.zeros([128], gl.float32, layout)
    neg_inf = gl.full([128], -float("inf"), gl.float32, layout)
    zero_mask = gl.where(sequence_tiles < 0, 1, 0).to(gl.int32)

    (
        first_tile,
        tile_end,
        boundary_lo,
        boundary_hi,
        global_row_start,
        eff_wl,
        eff_wr,
    ) = compute_cta_window_tiles(
        global_query_block_offset.to(gl.int64) * _GL_BLOCK_N,
        local_query_block,
        output_sequence_length,
        logical_sequence_length,
        raw_tile_end,
        window_left,
        window_right,
        _GL_BLOCK_N,
        window_mode,
    )

    # Disjoint power-of-2 SMEM allocations kept alive at kernel end (<= 50,176 B for all D):
    # - k_smem / v_smem: 1x tile each (2x for paired_k128); v_smem reused for kbias & vmean.
    # - meta_smem: single-K64 = 1 KB (0:ks, 256:lg, 512:mult, 768:tiles, 896:bl);
    #              paired-K128 = 2 KB (0:ks, 512:lg, 1024:mult, 1536:tiles, 1664:bl).
    # - kb_tot_smem: 8 KB (0..4095: kb overwritten in-place by frame/pf, 4096..8191: tot).
    # - aux_smem: 8 KB for D=256 hybrid Q (D128..255, 2 KB/warp), 16 B otherwise.
    k_smem = gl.allocate_shared_memory(gl.uint32, [kv_slots * (tile_bytes // 4)], ID_SHARED)
    v_smem = gl.allocate_shared_memory(gl.uint32, [kv_slots * (tile_bytes // 4)], ID_SHARED)
    meta_smem = gl.allocate_shared_memory(gl.uint32, [512 if paired_k128 else 256], ID_SHARED)
    kb_tot_smem = gl.allocate_shared_memory(gl.uint32, [64 * 32], ID_SHARED)
    aux_smem = gl.allocate_shared_memory(gl.uint32, [2048 if hybrid_d256 else 4], ID_SHARED)

    k_addr = shared_address(k_smem)
    v_addr = shared_address(v_smem)
    meta_base = shared_address(meta_smem)
    kb_row_addr = shared_address(kb_tot_smem) + (m_warp * 16 + gid) * 64
    aux_addr = shared_address(aux_smem)

    z16 = (zero_f32,) * 16
    accs = (z16,) * (head_dim // 32)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32, zero_f32, zero_f32)

    active_tiles = tile_end - first_tile
    if active_tiles > 0:
        lane_tok = tid4 * 2
        global_row0 = global_row_start + (m_warp * 16 + gid).to(gl.int64)
        k_lo0, k_hi0, k_lo1, k_hi1 = compute_row_window_bounds(
            global_row0, logical_sequence_length, window_left, window_right, eff_wl, eff_wr,
            zero_i32, window_mode, gl.int32, row_delta=8,
        )  # fmt: skip
        k_lo0, k_hi0 = k_lo0 - lane_tok, k_hi0 - lane_tok
        k_lo1, k_hi1 = k_lo1 - lane_tok, k_hi1 - lane_tok
        q_scales, q_frags, q_ldm_addr = load_q_tile(
            query_ptr,
            query_scale_ptr,
            aux_addr,
            batch_head,
            query_start,
            query_storage_sequence_length,
            local_query_block,
            m_warp,
            lane,
            gid,
            tid4,
            zero_i32,
            64,
            head_dim,
            hybrid_d256=hybrid_d256,
        )
        k_off0, v_off = kv_ldm_offsets(lane, head_dim)
        tail_hi = (
            (zero_i32 + (logical_sequence_length - (sequence_tiles - 1) * _GL_BLOCK_N - 1))
            - lane_tok
            if (mask_ragged_tail and not is_window_active)
            else zero_i32
        )
        kv_ptrs = (
            key_ptr, value_ptr, key_scale_ptr, key_center_ptr, key_center_scale_ptr,
            value_scale_multiplier_ptr, value_mean_ptr, block_lengths_ptr,
        )  # fmt: skip
        route_state = (
            route_base, routed_sparse_tile_count, selected_sparse_tile_count, sparse_key_blocks,
            stride_rr, use_sparse_routes,
        )  # fmt: skip
        smem_addrs = (k_addr, v_addr, meta_base, kb_row_addr, k_off0, v_off)
        window_state = (boundary_lo, boundary_hi, k_lo0, k_hi0, k_lo1, k_hi1)
        sm_state, accs = _run_kv_pingpong_loop(
            (q_scales, q_frags, q_ldm_addr), kv_ptrs, route_state, smem_addrs, window_state,
            kv_tile_base, first_tile, tile_end, sequence_tiles, tail_hi, tid, tid4, zero_i32,
            zero_mask, sm_state, accs, head_dim, paired_k128, hybrid_d256, is_window_active,
            has_left, boundary_mode, safe_softmax, fused_q_scale, skip_dense_routing,
            mask_block_lengths, mask_ragged_tail, per_query_routes,
        )  # fmt: skip
        cp_async_wait(0)

    if hybrid_d256:
        gl.inline_asm(
            "",
            ("r", "r", "r", "r", "r"),
            [k_smem, v_smem, meta_smem, kb_tot_smem, aux_smem],
            (),
            is_pure=False,
        )
    else:
        gl.inline_asm(
            "",
            ("r", "r", "r", "r"),
            [k_smem, v_smem, meta_smem, kb_tot_smem],
            (),
            is_pure=False,
        )

    _store_sparse_epilogue(
        output_ptr,
        coarse_output_ptr,
        coarse_gate_ptr,
        sinks_ptr,
        lse_ptr,
        accs,
        sm_state,
        query_block_offset,
        global_query_block_offset,
        query_storage_sequence_length,
        output_sequence_length,
        sparse_query_blocks,
        heads,
        stride_ob,
        stride_oh,
        stride_on,
        stride_cb,
        stride_ch,
        stride_cq,
        stride_gb,
        stride_gh,
        stride_gn,
        stride_s,
        stride_lb,
        stride_lh,
        stride_lm,
        head_dim,
        aligned_output,
        is_causal_mode,
        has_dense_query_suffix,
        apply_coarse_residual,
        has_sink,
        store_lse,
        safe_empty,
    )


__all__ = ["sparse_piper_attention_nvidia_kernel"]

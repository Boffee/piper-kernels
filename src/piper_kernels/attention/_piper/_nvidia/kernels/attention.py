"""Unified NVIDIA SM80+ direct-MMA ``cp.async`` K/V ping-pong kernel for Sparse Piper Attention.

Pure ``cp.async.cg`` (zero TMA, zero extra tensors) engine supporting ``head_dim`` in
``{64, 128, 256}`` on SM80/SM86/SM89/SM120/SM121 with zero spills and 2+ CTAs/SM:

- **2-stage double-buffered K64 (``D=64``):** Full K+V overlap with 1 barrier per K64 tile
  (``26,640 B`` SMEM -> 3 CTAs/SM), overlapped ``key_center`` prefetch into ``v_smem``, and
  warp-shuffle ``kcs`` loading (zero extra SMEM or barriers).
- **K/V ping-pong (``D=256``) & Paired-K128 (``D=128``):** Overlaps ``V(cur)`` async copies
  with QK + Softmax + probability packing and ``K(next)`` async copies with Softmax + PV;
  ``v_smem`` is reused for ``key_center`` and single-strip ``value_mean`` (1-term BF16 for
  BF16 output, 2-term BF16 for FP16/FP32 output).
- **Zero new tensors:** Per-token ``value_scale_multiplier`` is prefetched via coalesced L1
  loads alongside ``K(next)`` and ``log2_v_scale(mult)`` is written into SMEM right before
  the existing K barrier (zero extra barriers, zero extra VRAM).
- **Hybrid ``D=256`` Q:** Keeps ``D0..127`` in 16 registers and ``D128..255`` in 8 KB
  16B-XOR-swizzled SMEM (total ``50,176 B <= 50,688 B`` -> 2 CTAs/SM on both routed and
  full-keep workloads).
- **Paired-K128 (``D=128``):** Processes two K64 tiles per PV rescale with in-place pair
  frame overwrite in ``kb_tot_smem`` (``43,024 B`` SMEM -> 2 CTAs/SM), halving FP32 PV
  rescales, ``value_mean`` ``exp2`` calls, and barrier overhead.
- **Dense-mode peeling & causal balancing:** Uniform CTA interior/tail peeling runs unmasked
  ``fused_q_scale`` QK/softmax on interior tiles, and two-phase L2-bounded causal CTA
  scheduling eliminates tail-wave imbalance while preserving L2 residency at long sequences.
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
    pair_tile_max,
    pair_tile_max_safe,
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


@gluon.aggregate
class _StepCfg:
    """Compile-time specialization flags shared across tile-loop helpers."""

    head_dim: gl.constexpr
    paired_k128: gl.constexpr
    hybrid_d256: gl.constexpr
    is_causal_mode: gl.constexpr
    is_window_active: gl.constexpr
    has_left: gl.constexpr
    peel_interior: gl.constexpr
    boundary_mode: gl.constexpr
    safe_softmax: gl.constexpr
    fused_q_scale: gl.constexpr
    skip_dense_routing: gl.constexpr
    mask_block_lengths: gl.constexpr
    mask_ragged_tail: gl.constexpr
    per_query_routes: gl.constexpr
    two_term_vmean: gl.constexpr


@gluon.aggregate
class _LoopCtx:
    """Loop-invariant pointers, SMEM addresses, window bounds, Q tile, and config."""

    q_scales: gl.tuple
    q_frags: gl.tuple
    q_ldm_addr: gl.tensor | gl.constexpr
    key_ptr: gl.tensor
    value_ptr: gl.tensor
    key_scale_ptr: gl.tensor
    key_center_ptr: gl.tensor
    key_center_scale_ptr: gl.tensor
    mult_ptr: gl.tensor
    value_mean_ptr: gl.tensor
    block_lengths_ptr: gl.tensor
    route_base: gl.tensor
    routed_sparse_tile_count: gl.tensor | gl.constexpr
    selected_sparse_tile_count: gl.tensor | gl.constexpr
    sparse_key_blocks: gl.tensor | gl.constexpr
    stride_rr: gl.tensor | gl.constexpr
    use_sparse_routes: gl.tensor | gl.constexpr
    k_addr: gl.tensor
    v_addr: gl.tensor
    meta_base: gl.tensor
    kb_row_addr: gl.tensor
    k_off0: gl.tensor
    v_off: gl.tensor
    boundary_lo: gl.tensor | gl.constexpr
    boundary_hi: gl.tensor | gl.constexpr
    k_lo0: gl.tensor
    k_hi0: gl.tensor
    k_lo1: gl.tensor
    k_hi1: gl.tensor
    kv_tile_base: gl.tensor
    first_tile: gl.tensor | gl.constexpr
    tile_end: gl.tensor
    sequence_tiles: gl.tensor
    tail_hi: gl.tensor
    tid: gl.tensor
    tid4: gl.tensor
    zero_i32: gl.tensor
    zero_mask: gl.tensor
    cfg: _StepCfg


@gluon.jit
def _prefetch_k_and_mult(
    ctx: _LoopCtx,
    k_addr,
    meta_base,
    t0,
    t1,
    paired_k128: gl.constexpr,
):
    """Issue K + ``key_scale`` ``cp.async`` and coalesced L1 ``multiplier`` prefetch."""
    head_dim: gl.constexpr = ctx.cfg.head_dim
    tile_bytes: gl.constexpr = 64 * head_dim
    kv_tok_base = ctx.kv_tile_base * 64
    tid_c = tid_i32(t0)
    cp_async_k_tile(
        ctx.key_ptr, ctx.key_scale_ptr, kv_tok_base, k_addr, meta_base, t0, tid_c, ctx.zero_mask,
        128, head_dim,
    )  # fmt: skip
    if paired_k128:
        cp_async_k_tile(
            ctx.key_ptr, ctx.key_scale_ptr, kv_tok_base, k_addr + tile_bytes, meta_base + 256, t1,
            tid_c, ctx.zero_mask, 128, head_dim,
        )  # fmt: skip
        t_m = gl.where(tid_c < 64, t0, t1).to(gl.int64)
        return ldg_ca_f32_if(
            ctx.mult_ptr + (ctx.kv_tile_base + t_m) * 64 + (tid_c & 63).to(gl.int64), tid_c < 128
        )
    return ldg_ca_f32_if(
        ctx.mult_ptr + kv_tok_base + t0.to(gl.int64) * 64 + (tid_c & 63).to(gl.int64), tid_c < 64
    )


@gluon.jit
def _store_mult_and_lg(meta_base, m_pf, tid, paired_k128: gl.constexpr):
    """Store prefetched ``multiplier`` and ``log2_v_scale(multiplier)`` into ``meta_base``."""
    if paired_k128:
        sts_f32(meta_base + 1024 + tid * 4, m_pf, 0)
        sts_f32(meta_base + 512 + tid * 4, log2_v_scale(m_pf), 0)
    else:
        sts_f32_if(meta_base + 512 + tid * 4, m_pf, tid < 64)
        sts_f32_if(meta_base + 256 + tid * 4, log2_v_scale(m_pf), tid < 64)


@gluon.jit
def _prefetch_v_step(ctx: _LoopCtx, v_addr, t0, t1, paired_k128: gl.constexpr):
    """Issue tile-packed V ``cp.async`` for one K64 tile or one K128 pair."""
    head_dim: gl.constexpr = ctx.cfg.head_dim
    tile_bytes: gl.constexpr = 64 * head_dim
    kv_tok_base = ctx.kv_tile_base * 64
    tid_c = tid_i32(t0)
    cp_async_v_tile(ctx.value_ptr, kv_tok_base, v_addr, t0, tid_c, ctx.zero_mask, 128, head_dim)
    if paired_k128:
        cp_async_v_tile(
            ctx.value_ptr, kv_tok_base, v_addr + tile_bytes, t1, tid_c, ctx.zero_mask, 128, head_dim
        )


@gluon.jit
def _load_chunk_routes(ctx: _LoopCtx, tiles_addr, chunk_base, prefetch_count: gl.constexpr):
    """Load one 16-tile chunk's routed tile IDs (plus lookahead) and optional block lengths."""
    cfg = ctx.cfg
    if not cfg.skip_dense_routing:
        pos_c = gl.minimum(chunk_base + ctx.tid, ctx.tile_end - 1)
        t_id = tile_offset(
            ctx.route_base, pos_c, ctx.routed_sparse_tile_count, ctx.selected_sparse_tile_count,
            ctx.sparse_key_blocks, ctx.stride_rr, ctx.use_sparse_routes, cfg.per_query_routes,
        )  # fmt: skip
        sts_i32_if(tiles_addr + ctx.tid * 4, t_id, ctx.tid < prefetch_count)
        if cfg.mask_block_lengths:
            bl = gl.load(ctx.block_lengths_ptr + t_id.to(gl.int64), mask=ctx.tid < 16, other=64)
            sts_i32_if(tiles_addr + 128 + ctx.tid * 4, bl - 1, ctx.tid < 16)
        gl.barrier()
    elif cfg.mask_block_lengths:
        t_id = gl.minimum(chunk_base + ctx.tid, ctx.sequence_tiles - 1)
        bl = gl.load(ctx.block_lengths_ptr + t_id.to(gl.int64), mask=ctx.tid < 16, other=64)
        sts_i32_if(tiles_addr + 128 + ctx.tid * 4, bl - 1, ctx.tid < 16)
        gl.barrier()


@gluon.jit
def _resolve_tile_mask(ctx: _LoopCtx, tiles_addr, loc, tile_id):
    """Resolve per-tile key window bounds, tile key origin, and boundary predicate."""
    cfg = ctx.cfg
    if cfg.is_window_active:
        tile_k = tile_id * _GL_BLOCK_N
        is_boundary = (tile_id < ctx.boundary_lo) | (tile_id >= ctx.boundary_hi)
        return ctx.k_lo0, ctx.k_hi0, ctx.k_lo1, ctx.k_hi1, tile_k, is_boundary
    elif cfg.mask_block_lengths:
        k_hi = (ctx.zero_i32 + lds_i32(tiles_addr + 128 + loc * 4)) - ctx.tid4 * 2
        return ctx.zero_i32, k_hi, ctx.zero_i32, k_hi, ctx.zero_i32, False
    elif cfg.mask_ragged_tail:
        return (
            ctx.zero_i32,
            ctx.tail_hi,
            ctx.zero_i32,
            ctx.tail_hi,
            ctx.zero_i32,
            tile_id == (ctx.sequence_tiles - 1),
        )
    else:
        return ctx.zero_i32, ctx.zero_i32, ctx.zero_i32, ctx.zero_i32, ctx.zero_i32, False


@gluon.jit
def _qk_scale_tile64(
    ctx: _LoopCtx,
    k_addr,
    meta_base,
    lo0,
    hi0,
    lo1,
    hi1,
    tile_k,
    is_boundary,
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
    head_dim: gl.constexpr = ctx.cfg.head_dim
    qks0 = qk_subtile_32tok(
        ctx.q_frags, ctx.q_ldm_addr, k_addr, ctx.k_off0, ctx.zero_i32, 0, head_dim,
        hybrid_d256=hybrid_d256,
    )  # fmt: skip
    sc0, m_a0, m_a1 = scale_mask_subtile(
        qks0, ctx.q_scales, meta_base, ctx.tid4, lo0, hi0, lo1, hi1, tile_k, is_boundary, 0,
        boundary_mode, has_left, safe_softmax, fused_q_scale, ks_off=ks_off, lg_off=lg_off,
        precomputed_lg=True,
    )  # fmt: skip
    if inter_subtile_barrier:
        sched_barrier()
    qks1 = qk_subtile_32tok(
        ctx.q_frags, ctx.q_ldm_addr, k_addr, ctx.k_off0, ctx.zero_i32, 1, head_dim,
        hybrid_d256=hybrid_d256,
    )  # fmt: skip
    sc1, m_b0, m_b1 = scale_mask_subtile(
        qks1, ctx.q_scales, meta_base, ctx.tid4, lo0, hi0, lo1, hi1, tile_k, is_boundary, 1,
        boundary_mode, has_left, safe_softmax, fused_q_scale, ks_off=ks_off, lg_off=lg_off,
        precomputed_lg=True,
    )  # fmt: skip
    return sc0, sc1, max2(m_a0, m_b0, safe_softmax), max2(m_a1, m_b1, safe_softmax)


@gluon.jit
def _shfl_idx_f32(val, src_lane):
    """Warp indexed float32 shuffle reading ``val`` from ``src_lane``."""
    return gl.inline_asm_elementwise(
        asm="shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=f,f,r",
        args=[val.to(gl.float32), src_lane.to(gl.int32)],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _prefetch_kc_chunk16(ctx: _LoopCtx, stage_addr, tiles_addr, chunk_base):
    """Issue 16B ``cp.async.cg`` for 16 tiles of 2-term INT8 ``key_center`` (``32*head_dim`` B)."""
    head_dim: gl.constexpr = ctx.cfg.head_dim
    tid = tid_i32(chunk_base)
    cpr: gl.constexpr = head_dim // 16
    iters: gl.constexpr = (32 * cpr) // 128
    half_bytes: gl.constexpr = 16 * head_dim
    for s in gl.static_range(iters):
        idx = s * 128 + tid
        row32 = idx // cpr
        col16 = idx % cpr
        half = row32 >> 4
        r16 = row32 & 15
        term = r16 >> 3
        tile_in_chunk = half * 8 + (r16 & 7)
        if ctx.cfg.skip_dense_routing:
            t_idx = gl.minimum(chunk_base + tile_in_chunk, ctx.sequence_tiles - 1).to(gl.int64)
        else:
            t_idx = lds_i32(tiles_addr + tile_in_chunk * 4).to(gl.int64)
        g_ptr = (
            ctx.key_center_ptr
            + ((ctx.kv_tile_base + t_idx) * 2 + term.to(gl.int64)) * head_dim
            + (col16 * 16).to(gl.int64)
        )
        if head_dim == 64:
            s_off = half * half_bytes + r16 * 64 + (col16 ^ ((r16 >> 1) & 3)) * 16
        elif head_dim == 128:
            s_off = half * half_bytes + r16 * 128 + (col16 ^ (r16 & 7)) * 16
        else:
            s_off = (
                half * half_bytes + (col16 >> 3) * 2048 + r16 * 128 + ((col16 & 7) ^ (r16 & 7)) * 16
            )
        cp_async_cg_16(stage_addr + s_off, g_ptr)


@gluon.jit
def _compute_kbias_mma_chunk16(ctx: _LoopCtx, stage_addr, tiles_addr, chunk_base):
    """Compute FP32 ``k_bias[64, 16]`` from already-staged ``key_center`` using warp-shfl kcs."""
    head_dim: gl.constexpr = ctx.cfg.head_dim
    tid = tid_i32(chunk_base)
    lane = tid & 31
    tid4 = lane & 3
    half_bytes: gl.constexpr = 16 * head_dim

    kcs_tloc = (lane >> 1) & 15
    kcs_term = lane & 1
    if ctx.cfg.skip_dense_routing:
        kcs_t = gl.minimum(chunk_base + kcs_tloc, ctx.sequence_tiles - 1).to(gl.int64)
    else:
        kcs_t = lds_i32(tiles_addr + kcs_tloc * 4).to(gl.int64)
    kcs_lane = gl.load(
        ctx.key_center_scale_ptr + (ctx.kv_tile_base + kcs_t) * 2 + kcs_term.to(gl.int64)
    )

    r_idx = lane & 7
    m_idx = lane >> 3
    z4 = (ctx.zero_i32, ctx.zero_i32, ctx.zero_i32, ctx.zero_i32)
    qs0, qs1 = ctx.q_scales
    n_pairs: gl.constexpr = head_dim // 64

    for half in gl.static_range(2):
        h_addr = stage_addr + half * half_bytes
        acc0 = z4
        acc1 = z4
        if head_dim == 64:
            b_off = r_idx * 64 + (((r_idx >> 1) & 3) ^ m_idx) * 16
            k0a, k0b, k0c, k0d = ldmatrix_x4_shared(h_addr + b_off, 0)
            k1a, k1b, k1c, k1d = ldmatrix_x4_shared(h_addr + b_off, 512)
            qa0, qa1, qa2, qa3 = ctx.q_frags[0]
            qb0, qb1, qb2, qb3 = ctx.q_frags[1]
            acc0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k0a, k0b, *acc0)
            acc0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k0c, k0d, *acc0)
            acc1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k1a, k1b, *acc1)
            acc1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k1c, k1d, *acc1)
        else:
            b_off0 = r_idx * 128 + (r_idx ^ m_idx) * 16
            for p in gl.static_range(n_pairs):
                if head_dim == 256 and p >= 2:
                    qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(ctx.q_ldm_addr, (2 * (p - 2)) * 512)
                    qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(ctx.q_ldm_addr, (2 * (p - 2) + 1) * 512)
                else:
                    qa0, qa1, qa2, qa3 = ctx.q_frags[2 * p]
                    qb0, qb1, qb2, qb3 = ctx.q_frags[2 * p + 1]
                b_addr = (
                    h_addr + (2048 if p >= 2 else 0) + (b_off0 if ((p & 1) == 0) else (b_off0 ^ 64))
                )
                k0a, k0b, k0c, k0d = ldmatrix_x4_shared(b_addr, 0)
                k1a, k1b, k1c, k1d = ldmatrix_x4_shared(b_addr, 1024)
                acc0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k0a, k0b, *acc0)
                acc0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k0c, k0d, *acc0)
                acc1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k1a, k1b, *acc1)
                acc1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k1c, k1d, *acc1)

        base_l = half * 16 + tid4 * 4
        se0 = _shfl_idx_f32(kcs_lane, base_l + 0)
        se1 = _shfl_idx_f32(kcs_lane, base_l + 1)
        so0 = _shfl_idx_f32(kcs_lane, base_l + 2)
        so1 = _shfl_idx_f32(kcs_lane, base_l + 3)
        kb0_e = gl.fma(acc0[0].to(gl.float32), se0, acc1[0].to(gl.float32) * se1) * qs0
        kb0_o = gl.fma(acc0[1].to(gl.float32), so0, acc1[1].to(gl.float32) * so1) * qs0
        kb1_e = gl.fma(acc0[2].to(gl.float32), se0, acc1[2].to(gl.float32) * se1) * qs1
        kb1_o = gl.fma(acc0[3].to(gl.float32), so0, acc1[3].to(gl.float32) * so1) * qs1

        col_off = (half * 8 + tid4 * 2) * 4
        sts_f32(ctx.kb_row_addr + col_off, kb0_e, 0)
        sts_f32(ctx.kb_row_addr + col_off, kb0_o, 4)
        sts_f32(ctx.kb_row_addr + col_off, kb1_e, 512)
        sts_f32(ctx.kb_row_addr + col_off, kb1_o, 516)
    gl.barrier()


@gluon.jit
def _load_chunk_kbias(
    ctx: _LoopCtx,
    stage_base,
    tiles_addr,
    pos,
    wait_before_mma,
    prefetch_count: gl.constexpr,
):
    """Load chunk routes and compute ``k_bias[64, 16]`` (overlapped in dense mode)."""
    kc_off: gl.constexpr = 32 * ctx.cfg.head_dim
    _load_chunk_routes(ctx, tiles_addr, pos, prefetch_count)
    if ctx.cfg.skip_dense_routing:
        if wait_before_mma:
            cp_async_wait(0)
            gl.barrier()
        _compute_kbias_mma_chunk16(ctx, stage_base + kc_off, tiles_addr, pos)
    else:
        _prefetch_kc_chunk16(ctx, stage_base, tiles_addr, pos)
        cp_async_commit()
        cp_async_wait(0)
        gl.barrier()
        _compute_kbias_mma_chunk16(ctx, stage_base, tiles_addr, pos)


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
def _pack_bf16_lo(x, y):
    """Pack the FP32-minus-BF16 rounding residual of ``(x, y)`` into a BF16x2 register."""
    return pack_2f32(
        x - x.to(gl.bfloat16).to(gl.float32), y - y.to(gl.bfloat16).to(gl.float32), True
    )


@gluon.jit
def _vmean_mma_n8(a_hi, a_lo, b0, b1, c0, c1, c2, c3, two_term_vmean: gl.constexpr):
    """Accumulate one ``m16n8k16`` BF16 ``value_mean`` tile (optional 2-term residual pass)."""
    res = mma_m16n8k16_bf16(a_hi[0], a_hi[1], a_hi[2], a_hi[3], b0, b1, c0, c1, c2, c3)
    if two_term_vmean:
        res = mma_m16n8k16_bf16(a_lo[0], a_lo[1], a_lo[2], a_lo[3], b0, b1, *res)
    return res


@gluon.jit
def _flush_vmean_chunk16(
    ctx: _LoopCtx, accs, stage_addr, tiles_addr, chunk_base, chunk_len, has_next, sm_state
):
    """Fold up to 16 tiles of BF16 ``value_mean`` into FP32 accumulators via ``m16n8k16``."""
    cfg = ctx.cfg
    head_dim: gl.constexpr = cfg.head_dim
    tid = tid_i32(chunk_base)
    lane = tid & 31
    tid4 = lane & 3

    copy_iters: gl.constexpr = ((16 * head_dim) // 8) // 128
    cpr: gl.constexpr = head_dim // 8
    kc_off: gl.constexpr = 32 * head_dim

    r_idx = lane & 7
    m_idx = lane >> 3
    row_k = r_idx + ((m_idx & 1) * 8)
    col_g = m_idx >> 1

    kb_r = ctx.kb_row_addr + tid4 * 8
    pf_r = ctx.kb_row_addr + tid4 * 4
    tot_r = ctx.kb_row_addr + _GL_KB_BYTES + tid4 * 8
    frame0 = sm_state[0] + sm_state[2]
    frame1 = sm_state[1] + sm_state[3]
    c_e0 = tid4 * 2
    c_o0 = c_e0 + 1
    c_e1 = c_e0 + 8
    c_o1 = c_e0 + 9

    for s in gl.static_range(copy_iters):
        idx = s * 128 + tid
        r16 = idx // cpr
        c16 = idx % cpr
        if cfg.skip_dense_routing:
            t_idx = gl.minimum(chunk_base + r16, ctx.sequence_tiles - 1).to(gl.int64)
        else:
            t_idx = lds_i32(tiles_addr + r16 * 4).to(gl.int64)
        g_p = ctx.value_mean_ptr + (ctx.kv_tile_base + t_idx) * head_dim + c16 * 8
        s_off = (c16 >> 3) * 2048 + r16 * 128 + ((c16 & 7) ^ (r16 & 7)) * 16
        cp_async_cg_16(stage_addr + s_off, g_p)
        if head_dim == 256 and s == 1:
            sched_barrier()
    # In dense mode, overlap next chunk's key_center cp.async into the disjoint upper half of
    # v_smem (32*head_dim..64*head_dim) so loc==0 needs zero wait or extra barrier.
    if cfg.skip_dense_routing:
        sched_barrier()
        if has_next:
            _prefetch_kc_chunk16(ctx, stage_addr + kc_off, tiles_addr, chunk_base + 16)
    cp_async_commit()

    # Overlap exp2 weight rebasing & BF16 packing with value_mean cp.async.
    if cfg.paired_k128:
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
    a_hi = (
        pack_2f32(w0_a0, w0_a1, True),
        pack_2f32(w1_a0, w1_a1, True),
        pack_2f32(w0_b0, w0_b1, True),
        pack_2f32(w1_b0, w1_b1, True),
    )
    # Two-term BF16 weight split keeps value_mean restoration within ~1.5e-5 (16-bit mantissa)
    # for FP16/FP32 outputs; BF16 outputs already round to 7-bit mantissa so 1-term suffices.
    if cfg.two_term_vmean:
        a_lo = (
            _pack_bf16_lo(w0_a0, w0_a1),
            _pack_bf16_lo(w1_a0, w1_a1),
            _pack_bf16_lo(w0_b0, w0_b1),
            _pack_bf16_lo(w1_b0, w1_b1),
        )
    else:
        a_lo = a_hi

    cp_async_wait(0)
    gl.barrier()

    new_accs = ()
    rd_addr = stage_addr
    for lkp in gl.static_range(head_dim // 32):
        acc_kp = accs[lkp]
        slab_off = (lkp // 2) * 2048
        c_base_in_slab = (lkp & 1) * 4
        c0 = c_base_in_slab + col_g
        c1 = c_base_in_slab + 2 + col_g
        b0a, b1a, b0b, b1b = ldmatrix_x4_trans_shared(
            rd_addr + slab_off + row_k * 128 + (c0 ^ (row_k & 7)) * 16
        )
        r0 = _vmean_mma_n8(
            a_hi, a_lo, b0a, b1a, acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3], cfg.two_term_vmean
        )
        r1 = _vmean_mma_n8(
            a_hi, a_lo, b0b, b1b, acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7], cfg.two_term_vmean
        )
        b0c, b1c, b0d, b1d = ldmatrix_x4_trans_shared(
            rd_addr + slab_off + row_k * 128 + (c1 ^ (row_k & 7)) * 16
        )
        r2 = _vmean_mma_n8(
            a_hi, a_lo, b0c, b1c, acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11], cfg.two_term_vmean
        )
        r3 = _vmean_mma_n8(
            a_hi, a_lo, b0d, b1d, acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15], cfg.two_term_vmean
        )
        upd = r0 + r1 + r2 + r3
        new_accs += (upd,)
        if head_dim == 256:
            rd_addr = chain_pv_addr(rd_addr, upd, ctx.zero_mask)
            sched_barrier()
    if not cfg.skip_dense_routing:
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
        pm0, pb0, has_b0_t0, has_b0_t1 = pair_tile_max_safe(
            bm0_t0, kb0_t0, bm0_t1, kb0_t1, has_second
        )
        pm1, pb1, has_b1_t0, has_b1_t1 = pair_tile_max_safe(
            bm1_t0, kb1_t0, bm1_t1, kb1_t1, has_second
        )
        run_max0, run_bias0, ow0, cw0, has_p0, safe_pm0 = advance_tile_max_safe(
            run_max0, run_bias0, pm0, pb0
        )
        run_max1, run_bias1, ow1, cw1, has_p1, safe_pm1 = advance_tile_max_safe(
            run_max1, run_bias1, pm1, pb1
        )
        safe_pb0 = gl.where(has_p0, pb0, 0.0)
        safe_pb1 = gl.where(has_p1, pb1, 0.0)
        neg_m0_t0 = gl.where(
            has_b0_t0,
            gl.where(kb0_t0 == safe_pb0, 0.0, kb0_t0 - safe_pb0) - safe_pm0,
            -float("inf"),
        )
        neg_m1_t0 = gl.where(
            has_b1_t0,
            gl.where(kb1_t0 == safe_pb1, 0.0, kb1_t0 - safe_pb1) - safe_pm1,
            -float("inf"),
        )
        neg_m0_t1 = gl.where(
            has_b0_t1,
            gl.where(kb0_t1 == safe_pb0, 0.0, kb0_t1 - safe_pb0) - safe_pm0,
            -float("inf"),
        )
        neg_m1_t1 = gl.where(
            has_b1_t1,
            gl.where(kb1_t1 == safe_pb1, 0.0, kb1_t1 - safe_pb1) - safe_pm1,
            -float("inf"),
        )
        pf0_rec = gl.where(has_p0, pm0 + pb0, -float("inf"))
        pf1_rec = gl.where(has_p1, pm1 + pb1, -float("inf"))
    else:
        bm0_t0 = quad_max_f32(m0_t0)
        bm1_t0 = quad_max_f32(m1_t0)
        bm0_t1 = quad_max_f32(m0_t1)
        bm1_t1 = quad_max_f32(m1_t1)
        pm0, pb0, kb0_t0_rel, kb0_t1_rel = pair_tile_max(bm0_t0, kb0_t0, bm0_t1, kb0_t1, has_second)
        pm1, pb1, kb1_t0_rel, kb1_t1_rel = pair_tile_max(bm1_t0, kb1_t0, bm1_t1, kb1_t1, has_second)
        run_max0, run_bias0, ow0, cw0 = advance_tile_max(run_max0, run_bias0, pm0, pb0)
        run_max1, run_bias1, ow1, cw1 = advance_tile_max(run_max1, run_bias1, pm1, pb1)
        has_b0_t0, has_b1_t0 = True, True
        has_b0_t1, has_b1_t1 = has_second, has_second
        neg_m0_t0 = kb0_t0_rel - pm0
        neg_m1_t0 = kb1_t0_rel - pm1
        neg_m0_t1 = gl.where(has_second, kb0_t1_rel - pm0, -float("inf"))
        neg_m1_t1 = gl.where(has_second, kb1_t1_rel - pm1, -float("inf"))
        pf0_rec = pm0 + pb0
        pf1_rec = pm1 + pb1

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
    sched_barrier()
    p0_b0, p0_b1, p0_b2, p0_b3, t0_0b, t1_0b = pack_subtile_32tok(
        sc0b, q_scales, neg_m0_t0, neg_m1_t0, has_b0_t0, has_b1_t0, meta_base, tid4, sel_p,
        quad_src, 1, safe_softmax, fused_q_scale, mult_off=1024,
    )  # fmt: skip
    sched_barrier()
    p1_a0, p1_a1, p1_a2, p1_a3, t0_1a, t1_1a = pack_subtile_32tok(
        sc1a, q_scales, neg_m0_t1, neg_m1_t1, has_b0_t1, has_b1_t1, meta_base, tid4, sel_p,
        quad_src, 0, safe_softmax, fused_q_scale, mult_off=1280,
    )  # fmt: skip
    sched_barrier()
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
def _step_qk_prefetch_softmax(
    ctx: _LoopCtx,
    tiles_addr,
    step,
    pos,
    loc,
    t0_cur,
    t1_cur,
    has_next,
    m_pf,
    sm_state,
    step_boundary_mode: gl.constexpr,
    step_has_left: gl.constexpr,
    step_safe_softmax: gl.constexpr,
    step_fused_q_scale: gl.constexpr,
    step_full_pair: gl.constexpr,
):
    """Run QK+scale, K(next) prefetch, and online softmax+pack without merging FP32 scores."""
    cfg = ctx.cfg
    head_dim: gl.constexpr = cfg.head_dim
    paired_k128: gl.constexpr = cfg.paired_k128
    tile_bytes: gl.constexpr = 64 * head_dim
    step_tiles: gl.constexpr = 2 if paired_k128 else 1
    z = ctx.zero_i32
    if step_boundary_mode == "none":
        lo0_0, hi0_0, lo1_0, hi1_0, tk_0, is_b0 = z, z, z, z, z, False
    else:
        lo0_0, hi0_0, lo1_0, hi1_0, tk_0, is_b0 = _resolve_tile_mask(ctx, tiles_addr, loc, t0_cur)
    sc0a, sc0b, m0_t0, m1_t0 = _qk_scale_tile64(
        ctx, ctx.k_addr, ctx.meta_base, lo0_0, hi0_0, lo1_0, hi1_0, tk_0, is_b0, cfg.hybrid_d256,
        step_boundary_mode, step_has_left, step_safe_softmax, step_fused_q_scale, 0,
        512 if paired_k128 else 256, (not paired_k128) or (head_dim == 64),
    )  # fmt: skip
    if paired_k128:
        if head_dim == 64:
            sched_barrier()
        if step_boundary_mode == "none":
            lo0_1, hi0_1, lo1_1, hi1_1, tk_1, is_b1 = z, z, z, z, z, False
        else:
            lo0_1, hi0_1, lo1_1, hi1_1, tk_1, is_b1 = _resolve_tile_mask(
                ctx, tiles_addr, loc + 1, t1_cur
            )
        sc1a, sc1b, m0_t1, m1_t1 = _qk_scale_tile64(
            ctx, ctx.k_addr + tile_bytes, ctx.meta_base, lo0_1, hi0_1, lo1_1, hi1_1, tk_1, is_b1,
            False, step_boundary_mode, step_has_left, step_safe_softmax, step_fused_q_scale,
            256, 768, head_dim == 64,
        )  # fmt: skip
    else:
        sc1a, sc1b, m0_t1, m1_t1 = sc0a, sc0b, m0_t0, m1_t0

    gl.barrier()
    if has_next:
        t0_nxt = (
            (pos + step_tiles)
            if cfg.skip_dense_routing
            else lds_i32(tiles_addr + (loc + step_tiles) * 4)
        )
        t1_nxt = (
            (
                gl.minimum(pos + 3, ctx.tile_end - 1)
                if cfg.skip_dense_routing
                else lds_i32(tiles_addr + (loc + 3) * 4)
            )
            if paired_k128
            else t0_nxt
        )
        m_pf = _prefetch_k_and_mult(ctx, ctx.k_addr, ctx.meta_base, t0_nxt, t1_nxt, paired_k128)
    cp_async_commit()

    if paired_k128:
        has_second = True if step_full_pair else ((pos + 1) < ctx.tile_end)
        sm_state, weights, p0_frags, p1_frags = _paired_softmax_pack(
            sc0a, sc0b, sc1a, sc1b, m0_t0, m1_t0, m0_t1, m1_t1, ctx.q_scales, ctx.meta_base,
            ctx.kb_row_addr, loc, step, has_second, ctx.tid4, sm_state, step_safe_softmax,
            step_fused_q_scale,
        )  # fmt: skip
    else:
        sm_state, weights, p0_frags = _single_softmax_pack(
            sc0a, sc0b, m0_t0, m1_t0, ctx.q_scales, ctx.meta_base, ctx.kb_row_addr, loc, ctx.tid4,
            sm_state, step_safe_softmax, step_fused_q_scale,
        )  # fmt: skip
        p1_frags = p0_frags
        sched_barrier()
    return m_pf, sm_state, weights, p0_frags, p1_frags


@gluon.jit
def _run_one_pingpong_step(
    ctx: _LoopCtx,
    step,
    step_count,
    m_pf,
    sm_state,
    accs,
    peel_mode: gl.constexpr,
    has_next_mode: gl.constexpr,
):
    """Execute one K64 or paired-K128 ping-pong step (K wait -> V prefetch -> QK/Softmax -> PV)."""
    cfg = ctx.cfg
    head_dim: gl.constexpr = cfg.head_dim
    paired_k128: gl.constexpr = cfg.paired_k128
    tile_bytes: gl.constexpr = 64 * head_dim
    step_tiles: gl.constexpr = 2 if paired_k128 else 1
    tiles_addr = ctx.meta_base + (1536 if paired_k128 else 768)

    rel_pos = step * step_tiles
    pos = ctx.first_tile + rel_pos
    loc = rel_pos & 15
    _store_mult_and_lg(ctx.meta_base, m_pf, ctx.tid, paired_k128)
    if loc == 0:
        _load_chunk_kbias(ctx, ctx.v_addr, tiles_addr, pos, step == 0, 16 + step_tiles)
    else:
        cp_async_wait(0)
        gl.barrier()

    t0_cur = pos if cfg.skip_dense_routing else lds_i32(tiles_addr + loc * 4)
    t1_cur = (
        (
            (pos + 1 if has_next_mode == "always" else gl.minimum(pos + 1, ctx.tile_end - 1))
            if cfg.skip_dense_routing
            else lds_i32(tiles_addr + (loc + 1) * 4)
        )
        if paired_k128
        else t0_cur
    )
    _prefetch_v_step(ctx, ctx.v_addr, t0_cur, t1_cur, paired_k128)
    cp_async_commit()

    has_next = (
        True
        if has_next_mode == "always"
        else (False if has_next_mode == "never" else ((step + 1) < step_count))
    )
    if peel_mode == "interior":
        m_pf, sm_state, weights, p0_frags, p1_frags = _step_qk_prefetch_softmax(
            ctx, tiles_addr, step, pos, loc, t0_cur, t1_cur, has_next, m_pf, sm_state, "none",
            False, False, True, True,
        )  # fmt: skip
    elif peel_mode == "dynamic":
        is_interior = (pos >= ctx.boundary_lo) & (
            (pos + (1 if paired_k128 else 0)) < ctx.boundary_hi
        )
        if is_interior:
            m_pf, sm_state, weights, p0_frags, p1_frags = _step_qk_prefetch_softmax(
                ctx, tiles_addr, step, pos, loc, t0_cur, t1_cur, has_next, m_pf, sm_state, "none",
                False, False, True, True,
            )  # fmt: skip
        else:
            m_pf, sm_state, weights, p0_frags, p1_frags = _step_qk_prefetch_softmax(
                ctx, tiles_addr, step, pos, loc, t0_cur, t1_cur, has_next, m_pf, sm_state,
                cfg.boundary_mode, cfg.has_left, cfg.safe_softmax, cfg.fused_q_scale, False,
            )  # fmt: skip
    else:
        m_pf, sm_state, weights, p0_frags, p1_frags = _step_qk_prefetch_softmax(
            ctx, tiles_addr, step, pos, loc, t0_cur, t1_cur, has_next, m_pf, sm_state,
            cfg.boundary_mode, cfg.has_left, cfg.safe_softmax, cfg.fused_q_scale,
            has_next_mode == "always",
        )  # fmt: skip
    ow0, ow1, cw0, cw1 = weights

    cp_async_wait(1)
    gl.barrier()

    softmax_done = sm_state[4].to(gl.int32, bitcast=True) ^ sm_state[5].to(gl.int32, bitcast=True)
    chain_all: gl.constexpr = head_dim == 256
    chain_mid: gl.constexpr = head_dim == 128
    pv_addr = (
        ((ctx.v_addr + ctx.v_off) ^ (softmax_done & ctx.zero_mask))
        if (chain_all or chain_mid)
        else (ctx.v_addr + ctx.v_off)
    )
    n_kp: gl.constexpr = head_dim // 32
    new_accs = ()
    for kp in gl.static_range(n_kp):
        if paired_k128:
            acc_kp = pv_kpair_paired_k128(
                accs[kp], p0_frags, p1_frags, pv_addr, pv_addr + tile_bytes, ow0, ow1, cw0, cw1,
                ctx.zero_i32, kp, skip_mul=True,
            )  # fmt: skip
        else:
            acc_kp = pv_kpair_32ch(
                accs[kp], p0_frags, pv_addr, ow0, ow1, cw0, cw1, ctx.zero_i32, kp, skip_mul=True
            )
        new_accs += (acc_kp,)
        if (chain_all and (kp + 1 < n_kp)) or (chain_mid and (kp == 1)):
            pv_addr = chain_pv_addr(pv_addr, acc_kp, ctx.zero_mask)
    accs = new_accs

    flush_now = (
        True
        if has_next_mode == "never"
        else (
            (loc == (16 - step_tiles))
            if has_next_mode == "always"
            else ((loc == (16 - step_tiles)) | (~has_next))
        )
    )
    if flush_now:
        gl.barrier()
        chunk_base = pos - loc
        chunk_len = gl.minimum(loc + 2, ctx.tile_end - chunk_base) if paired_k128 else (loc + 1)
        accs = _flush_vmean_chunk16(
            ctx, accs, ctx.v_addr, tiles_addr, chunk_base, chunk_len, has_next, sm_state
        )
    return m_pf, sm_state, accs


@gluon.jit
def _db_qk_softmax(
    ctx: _LoopCtx,
    tiles_addr,
    cur_k,
    cur_meta,
    loc,
    t_cur,
    sm_state,
    step_boundary_mode: gl.constexpr,
    step_has_left: gl.constexpr,
    step_safe_softmax: gl.constexpr,
    step_fused_q_scale: gl.constexpr,
):
    """Run single-K64 QK + softmax + pack for one 2-stage double-buffered step."""
    z = ctx.zero_i32
    if step_boundary_mode == "none":
        lo0, hi0, lo1, hi1, tk, is_b = z, z, z, z, z, False
    else:
        lo0, hi0, lo1, hi1, tk, is_b = _resolve_tile_mask(ctx, tiles_addr, loc, t_cur)
    sc0, sc1, m0, m1 = _qk_scale_tile64(
        ctx, cur_k, cur_meta, lo0, hi0, lo1, hi1, tk, is_b, False, step_boundary_mode,
        step_has_left, step_safe_softmax, step_fused_q_scale, 0, 256, True,
    )  # fmt: skip
    return _single_softmax_pack(
        sc0, sc1, m0, m1, ctx.q_scales, cur_meta, ctx.kb_row_addr, loc, ctx.tid4, sm_state,
        step_safe_softmax, step_fused_q_scale,
    )  # fmt: skip


@gluon.jit
def _run_one_doublebuf_step(
    ctx: _LoopCtx,
    step,
    step_count,
    sm_state,
    accs,
    peel_mode: gl.constexpr,
    has_next_mode: gl.constexpr,
):
    """Execute one 1-barrier 2-stage double-buffered K64 step (full K+V overlap)."""
    cfg = ctx.cfg
    head_dim: gl.constexpr = cfg.head_dim
    tile_bytes: gl.constexpr = 64 * head_dim
    meta_slot_bytes: gl.constexpr = 768
    tiles_addr = ctx.meta_base + 1536

    pos = ctx.first_tile + step
    loc = step & 15
    cur_slot = step & 1
    nxt_slot = cur_slot ^ 1
    has_next = (
        True
        if has_next_mode == "always"
        else (False if has_next_mode == "never" else ((step + 1) < step_count))
    )

    if (loc == 0) & (step > 0):
        _load_chunk_kbias(ctx, ctx.v_addr + tile_bytes, tiles_addr, pos, False, 17)

    nxt_meta = ctx.meta_base + nxt_slot * meta_slot_bytes
    m_pf = gl.zeros((), gl.float32)
    if has_next:
        t_nxt = (pos + 1) if cfg.skip_dense_routing else lds_i32(tiles_addr + (loc + 1) * 4)
        m_pf = _prefetch_k_and_mult(
            ctx, ctx.k_addr + nxt_slot * tile_bytes, nxt_meta, t_nxt, t_nxt, False
        )
        _prefetch_v_step(ctx, ctx.v_addr + nxt_slot * tile_bytes, t_nxt, t_nxt, False)
        cp_async_commit()

    cur_k = ctx.k_addr + cur_slot * tile_bytes
    cur_v = ctx.v_addr + cur_slot * tile_bytes
    cur_meta = ctx.meta_base + cur_slot * meta_slot_bytes
    t_cur = pos if cfg.skip_dense_routing else lds_i32(tiles_addr + loc * 4)

    if peel_mode == "interior":
        sm_state, weights, p_frags = _db_qk_softmax(
            ctx, tiles_addr, cur_k, cur_meta, loc, t_cur, sm_state, "none", False, False, True
        )
    elif peel_mode == "dynamic":
        if (pos >= ctx.boundary_lo) & (pos < ctx.boundary_hi):
            sm_state, weights, p_frags = _db_qk_softmax(
                ctx, tiles_addr, cur_k, cur_meta, loc, t_cur, sm_state, "none", False, False, True
            )
        else:
            sm_state, weights, p_frags = _db_qk_softmax(
                ctx, tiles_addr, cur_k, cur_meta, loc, t_cur, sm_state, cfg.boundary_mode,
                cfg.has_left, cfg.safe_softmax, cfg.fused_q_scale,
            )  # fmt: skip
    else:
        sm_state, weights, p_frags = _db_qk_softmax(
            ctx, tiles_addr, cur_k, cur_meta, loc, t_cur, sm_state, cfg.boundary_mode, cfg.has_left,
            cfg.safe_softmax, cfg.fused_q_scale,
        )  # fmt: skip
    ow0, ow1, cw0, cw1 = weights
    sched_barrier()

    pv_addr = cur_v + ctx.v_off
    new_accs = ()
    for kp in gl.static_range(head_dim // 32):
        acc_kp = pv_kpair_32ch(
            accs[kp], p_frags, pv_addr, ow0, ow1, cw0, cw1, ctx.zero_i32, kp, skip_mul=True
        )
        new_accs += (acc_kp,)
    accs = new_accs

    if has_next:
        _store_mult_and_lg(nxt_meta, m_pf, ctx.tid, False)
        cp_async_wait(0)
    gl.barrier()

    flush_now = (
        True
        if has_next_mode == "never"
        else ((loc == 15) if has_next_mode == "always" else ((loc == 15) | (~has_next)))
    )
    if flush_now:
        accs = _flush_vmean_chunk16(
            ctx, accs, ctx.v_addr + tile_bytes, tiles_addr, pos - loc, loc + 1, has_next, sm_state
        )
    return sm_state, accs


@gluon.jit
def _run_kv_doublebuf_loop(ctx: _LoopCtx, sm_state, accs):
    """Run 1-barrier 2-stage double-buffered K64 loop (3 CTAs/SM for D=64, full K+V overlap)."""
    cfg = ctx.cfg
    tile_bytes: gl.constexpr = 64 * cfg.head_dim
    kc_off: gl.constexpr = 32 * cfg.head_dim
    tiles_addr = ctx.meta_base + 1536
    step_count = ctx.tile_end - ctx.first_tile

    _load_chunk_routes(ctx, tiles_addr, ctx.first_tile, 17)
    t0_init = ctx.first_tile if cfg.skip_dense_routing else lds_i32(tiles_addr)
    m_init = _prefetch_k_and_mult(ctx, ctx.k_addr, ctx.meta_base, t0_init, t0_init, False)
    _prefetch_v_step(ctx, ctx.v_addr, t0_init, t0_init, False)
    _prefetch_kc_chunk16(ctx, ctx.v_addr + tile_bytes + kc_off, tiles_addr, ctx.first_tile)
    cp_async_commit()
    _store_mult_and_lg(ctx.meta_base, m_init, ctx.tid, False)
    cp_async_wait(0)
    gl.barrier()
    _compute_kbias_mma_chunk16(ctx, ctx.v_addr + tile_bytes + kc_off, tiles_addr, ctx.first_tile)

    peel_tail_step: gl.constexpr = (cfg.peel_interior and cfg.is_causal_mode) or (
        cfg.skip_dense_routing
        and (not cfg.is_window_active)
        and (not cfg.mask_block_lengths)
        and (not cfg.mask_ragged_tail)
    )
    if peel_tail_step:
        main_peel: gl.constexpr = "interior" if cfg.is_causal_mode else "none"
        for step in range(step_count - 1):
            sm_state, accs = _run_one_doublebuf_step(
                ctx, step, step_count, sm_state, accs, main_peel, "always"
            )
        sm_state, accs = _run_one_doublebuf_step(
            ctx, step_count - 1, step_count, sm_state, accs, "none", "never"
        )
    else:
        loop_peel: gl.constexpr = "dynamic" if cfg.peel_interior else "none"
        for step in range(step_count):
            sm_state, accs = _run_one_doublebuf_step(
                ctx, step, step_count, sm_state, accs, loop_peel, "dynamic"
            )
    return sm_state, accs


@gluon.jit
def _run_kv_pingpong_loop(ctx: _LoopCtx, sm_state, accs):
    """Run unified single-K64 / paired-K128 K/V ping-pong loop over all selected tiles."""
    cfg = ctx.cfg
    paired_k128: gl.constexpr = cfg.paired_k128
    tiles_addr = ctx.meta_base + (1536 if paired_k128 else 768)
    active_tiles = ctx.tile_end - ctx.first_tile

    if cfg.skip_dense_routing:
        t0_init = ctx.first_tile
        t1_init = (
            gl.minimum(ctx.first_tile + 1, ctx.tile_end - 1) if paired_k128 else ctx.first_tile
        )
    else:
        t0_init = tile_offset(
            ctx.route_base, ctx.zero_mask, ctx.routed_sparse_tile_count,
            ctx.selected_sparse_tile_count, ctx.sparse_key_blocks, ctx.stride_rr,
            ctx.use_sparse_routes, cfg.per_query_routes,
        )  # fmt: skip
        t1_init = (
            tile_offset(
                ctx.route_base,
                gl.minimum(ctx.zero_mask + 1, ctx.tile_end - 1),
                ctx.routed_sparse_tile_count,
                ctx.selected_sparse_tile_count,
                ctx.sparse_key_blocks,
                ctx.stride_rr,
                ctx.use_sparse_routes,
                cfg.per_query_routes,
            )
            if paired_k128
            else t0_init
        )
    kc_off: gl.constexpr = 32 * cfg.head_dim
    m_pf = _prefetch_k_and_mult(ctx, ctx.k_addr, ctx.meta_base, t0_init, t1_init, paired_k128)
    if cfg.skip_dense_routing:
        _prefetch_kc_chunk16(ctx, ctx.v_addr + kc_off, tiles_addr, ctx.first_tile)
    cp_async_commit()

    step_count = (active_tiles + 1) // 2 if paired_k128 else active_tiles
    # Skip duplicating the D=256 step body (hybrid_d256 sits near the 255-reg ceiling on sm80;
    # loop_peel="dynamic" still runs the unmasked fused_q_scale interior fast path on D=256).
    peel_tail_step: gl.constexpr = (not cfg.hybrid_d256) and (
        (cfg.peel_interior and cfg.is_causal_mode)
        or (
            (not paired_k128)
            and cfg.skip_dense_routing
            and (not cfg.is_window_active)
            and (not cfg.mask_block_lengths)
            and (not cfg.mask_ragged_tail)
        )
    )
    if peel_tail_step:
        # Causal and unmasked dense single-K64 modes have (step_count - 1) full interior steps
        # followed by 1 tail step (has_next=False); peeling removes branches from the inner loop.
        main_peel: gl.constexpr = "interior" if cfg.is_causal_mode else "none"
        for step in range(step_count - 1):
            m_pf, sm_state, accs = _run_one_pingpong_step(
                ctx, step, step_count, m_pf, sm_state, accs, main_peel, "always"
            )
        m_pf, sm_state, accs = _run_one_pingpong_step(
            ctx, step_count - 1, step_count, m_pf, sm_state, accs, "none", "never"
        )
    else:
        loop_peel: gl.constexpr = "dynamic" if cfg.peel_interior else "none"
        for step in range(step_count):
            m_pf, sm_state, accs = _run_one_pingpong_step(
                ctx, step, step_count, m_pf, sm_state, accs, loop_peel, "dynamic"
            )
    return sm_state, accs


@gluon.jit
def _schedule_nvidia_coords(
    pid0,
    pid1,
    pid2,
    heads,
    global_query_block_offset,
    sparse_query_blocks,
    head_dim: gl.constexpr,
    query_heads_per_kv_head: gl.constexpr,
    has_dense_query_suffix: gl.constexpr,
    is_causal_mode: gl.constexpr,
):
    """Map CTA indices to ``(batch, head, local_query_block)`` with two-phase causal balancing."""
    if is_causal_mode:
        num_q = gl.num_programs(0)
        bh_total = gl.num_programs(2) * heads
        # Phase 1 runs head-major (q = num_q-1 .. tail_q) for 1-head-at-a-time L2 residency;
        # Phase 2 runs q-major across all heads (q = tail_q-1 .. 0) within a ~64 MB KV budget
        # to fill behind the last head's long CTAs and eliminate causal tail-wave imbalance.
        kv_budget_tiles: gl.constexpr = (
            (64 * 1024 * 1024) // (128 * head_dim)
        ) * query_heads_per_kv_head
        l2_tail_q = gl.maximum(1, kv_budget_tiles // bh_total)
        tail_q = gl.where(
            num_q <= 128,
            gl.minimum(num_q, l2_tail_q),
            gl.minimum(gl.maximum(1, num_q // 5), l2_tail_q),
        )
        body_q = num_q - tail_q
        body_ctas = bh_total * body_q
        linear = (pid2 * heads + pid1) * num_q + pid0
        in_body = linear < body_ctas
        safe_body_q = gl.maximum(body_q, 1)
        body_bh = linear // safe_body_q
        body_q_blk = num_q - 1 - (linear - body_bh * safe_body_q)
        tail_lin = linear - body_ctas
        tail_q_rev = tail_lin // bh_total
        tail_bh = tail_lin - tail_q_rev * bh_total
        tail_q_blk = tail_q - 1 - tail_q_rev
        bh = gl.where(in_body, body_bh, tail_bh)
        local_query_block = gl.where(in_body, body_q_blk, tail_q_blk)
        batch = bh // heads
        head = bh - batch * heads
        return batch, head, local_query_block
    head, local_query_block = schedule_program_coords(
        pid1,
        pid0,
        heads,
        global_query_block_offset,
        sparse_query_blocks,
        has_dense_query_suffix,
        is_causal_mode=False,
    )
    return pid2, head, local_query_block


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
    query_heads_per_kv_head: gl.constexpr,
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
    pid0_e = ctaid_i32(0)
    ep_zero = gl.where(pid0_e < 0, 1, 0)
    batch, head, local_query_block = _schedule_nvidia_coords(
        pid0_e,
        ctaid_i32(1),
        ctaid_i32(2),
        heads ^ ep_zero,
        global_query_block_offset ^ ep_zero,
        sparse_query_blocks ^ ep_zero,
        head_dim,
        query_heads_per_kv_head,
        has_dense_query_suffix,
        is_causal_mode,
    )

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
    double_buf_k64: gl.constexpr = (not paired_k128) and (head_dim == 64)
    tile_bytes: gl.constexpr = 64 * head_dim
    kv_slots: gl.constexpr = 2 if (paired_k128 or double_buf_k64) else 1
    hybrid_d256: gl.constexpr = head_dim == 256
    peel_interior: gl.constexpr = (
        skip_dense_routing
        and (not mask_block_lengths)
        and (not per_query_routes)
        and (is_window_active or (store_lse and mask_ragged_tail))
    )
    boundary_mode: gl.constexpr = (
        "always"
        if mask_block_lengths
        else ("dynamic" if (mask_ragged_tail or is_window_active) else "none")
    )
    safe_softmax: gl.constexpr = (
        mask_block_lengths
        or per_query_routes
        or is_windowed_mode
        or (mask_ragged_tail and not is_causal_mode)
    )
    safe_empty: gl.constexpr = per_query_routes or store_lse or is_windowed_mode
    two_term_vmean: gl.constexpr = output_ptr.dtype.element_ty != gl.bfloat16
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)

    batch, head, local_query_block = _schedule_nvidia_coords(
        gl.program_id(0),
        gl.program_id(1),
        gl.program_id(2),
        heads,
        global_query_block_offset,
        sparse_query_blocks,
        head_dim,
        query_heads_per_kv_head,
        has_dense_query_suffix,
        is_causal_mode,
    )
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
    # - k_smem / v_smem: 1x tile each (2x for paired_k128/double_buf_k64); v_smem reused for
    #   key_center and value_mean.
    # - meta_smem: single-K64 = 1 KB; paired-K128 / double-buf K64 = 2 KB.
    # - kb_tot_smem: 8 KB (0..4095: kb overwritten in-place by frame/pf, 4096..8191: tot).
    # - aux_smem: 8 KB for D=256 hybrid Q (D128..255, 2 KB/warp), 16 B otherwise.
    k_smem = gl.allocate_shared_memory(gl.uint32, [kv_slots * (tile_bytes // 4)], ID_SHARED)
    v_smem = gl.allocate_shared_memory(gl.uint32, [kv_slots * (tile_bytes // 4)], ID_SHARED)
    meta_smem = gl.allocate_shared_memory(
        gl.uint32, [512 if (paired_k128 or double_buf_k64) else 256], ID_SHARED
    )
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
        cfg = _StepCfg(
            head_dim,
            paired_k128,
            hybrid_d256,
            is_causal_mode,
            is_window_active,
            has_left,
            peel_interior,
            boundary_mode,
            safe_softmax,
            fused_q_scale,
            skip_dense_routing,
            mask_block_lengths,
            mask_ragged_tail,
            per_query_routes,
            two_term_vmean,
        )
        loop_ctx = _LoopCtx(
            q_scales,
            q_frags,
            q_ldm_addr,
            key_ptr,
            value_ptr,
            key_scale_ptr,
            key_center_ptr,
            key_center_scale_ptr,
            value_scale_multiplier_ptr,
            value_mean_ptr,
            block_lengths_ptr,
            route_base,
            routed_sparse_tile_count,
            selected_sparse_tile_count,
            sparse_key_blocks,
            stride_rr,
            use_sparse_routes,
            k_addr,
            v_addr,
            meta_base,
            kb_row_addr,
            k_off0,
            v_off,
            boundary_lo,
            boundary_hi,
            k_lo0,
            k_hi0,
            k_lo1,
            k_hi1,
            kv_tile_base,
            first_tile,
            tile_end,
            sequence_tiles,
            tail_hi,
            tid,
            tid4,
            zero_i32,
            zero_mask,
            cfg,
        )
        if double_buf_k64:
            sm_state, accs = _run_kv_doublebuf_loop(loop_ctx, sm_state, accs)
        else:
            sm_state, accs = _run_kv_pingpong_loop(loop_ctx, sm_state, accs)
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
        query_heads_per_kv_head,
        aligned_output,
        is_causal_mode,
        has_dense_query_suffix,
        apply_coarse_residual,
        has_sink,
        store_lse,
        safe_empty,
    )


__all__ = ["sparse_piper_attention_nvidia_kernel"]

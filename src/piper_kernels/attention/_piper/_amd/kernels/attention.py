"""Pure AMD RDNA4 Gluon kernel for Unified K64/K128 Sparse Piper Attention (pinned VOPD).

Architecture:
- Four wave32 warps (128 threads) per Q64 tile using 1-D lane-explicit fragments
  (``BlockedLayout([1], [32], [4], [0])``) and pinned VGPR accumulators ``v[16:47]``
  (D=64), ``v[16:79]`` (D=128), or ``v[16:143]`` (D=256).
- Shares QK WMMA, hidden-LDS per-token K/V scale loading, shifted-score ``v_cvt_pk_u8_f32``
  hardware-RNE softmax packing + ``inv_mult`` FMA sum, wave-uniform skip-when-1.0 rescale,
  and pipelined Single-K64 / Paired-K128 PV primitives via ``_tile_ops.py``.
- **16-tile chunked BF16 WMMA ``value_mean``:** Buffers tile masses in-place over ``k_bias``
  and folds 16 BF16 ``value_mean`` rows at 100% WMMA utilization (both half-waves active)
  straight into pinned accumulators via 1-term (BF16) or 2-term (FP16/FP32)
  ``v_wmma_f32_16x16x16_bf16``.
- **4-tile cooperative FP32 scale staging:** Stages ``key_scale``, ``log2(value_scale)``,
  and ``1 / (255 * value_scale)`` in 4-tile windows, keeping LDS at ``9,344 B``
  (Paired-K128, D=64/128) or ``11,392 B`` (Single-K64, D=256) with zero register spills.
"""

# Gluon device types and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportAttributeAccessIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma
from piper_kernels.attention._kernels.piper._amd.isa import (
    hoist_neg_bias,
    init_acc8_pinned,
    lds_load_2b128_pinned,
    lds_load_2f32,
    lds_load_b32,
    lds_load_i32,
    lds_load_uniform_i32,
    lds_store_2f32_nowait,
    lds_store_b32_nowait,
    sched_barrier,
    swizzle_xor16_2f32,
    swizzle_xor16_f32,
    wait_dscnt0,
    wait_dscnt_pinned8,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    compute_cta_window_tiles,
    compute_row_window_bounds,
    pair_tile_max,
    pair_tile_max_safe,
    resolve_cta_routes,
    schedule_program_coords,
    tile_offset,
)

from ...contracts import TILE_ROWS
from ...kernels import ATTENTION_DO_NOT_SPECIALIZE
from ._tile_ops import (
    GL_LOG2_255,
    GL_SCALE_2P26,
    ID_SHARED,
    compute_output_row_scale,
    exp_sum_pack_8_piper_lds,
    load_q_regs,
    load_v_half_pair,
    pv_pair_paired_k128,
    pv_single_tile64,
    qk_scale_tile64,
    rescale_accs_vopd,
    softmax_pack_tile64,
    stage_scale_slot_lds,
    store_acc8_bank,
)

_GL_BLOCK_N = gl.constexpr(TILE_ROWS)
_CHUNK_TILES = gl.constexpr(16)
_STAGE_TILES = gl.constexpr(4)
_STAGE_LOG_OFF = gl.constexpr(4 * 256)
_STAGE_INV_MULT_OFF = gl.constexpr(8 * 256)
_META_OFF = gl.constexpr(12 * 256)
_WIN_LO_OFF = gl.constexpr(3200)
_WIN_HI_OFF = gl.constexpr(3456)
_D256_FRAME_OFF = gl.constexpr(64 * 16 * 4)

_AMD_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    *ATTENTION_DO_NOT_SPECIALIZE,
    "query_storage_sequence_length",
    "storage_sequence_length",
    "output_sequence_length",
    "heads",
    "stride_lb",
    "stride_lh",
    "stride_lm",
    "window_left",
    "window_right",
)


@gluon.jit
def _compute_kbias_half8(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_center_ptr,
    q_scale_qk,
    s_neg_bias,
    kb_row_addr,
    sm_addr,
    kv_tile_base,
    chunk_base,
    sequence_tiles,
    lane16,
    half,
    h_base: gl.constexpr,
    head_dim: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    skip_dense_routing: gl.constexpr,
):
    """Compute 2-term INT8 ``k_bias[64, 8]`` for tiles ``h_base..h_base+7`` into LDS."""
    scratch_slot: gl.constexpr = 1 if head_dim == 64 else (2 if head_dim == 128 else 3)
    t_loc = lane16 & 7
    term = lane16 >> 3
    if skip_dense_routing:
        t_id = gl.minimum(chunk_base + h_base + t_loc, sequence_tiles - 1).to(gl.int64)
    else:
        t_id = lds_load_i32(sm_addr + t_loc * 4, _META_OFF + h_base * 4).to(gl.int64)
    kc_row = ((kv_tile_base + t_id) * 2 + term.to(gl.int64)) * head_dim + (half * 16).to(gl.int64)
    kc_u64 = (key_center_ptr + kc_row).to(gl.pointer_type(gl.uint64))
    acc = None
    for kp in gl.static_range(head_dim // 32):
        if q_in_reg:
            qa = q_regs[2 * kp]
            qb = q_regs[2 * kp + 1]
        else:
            qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
            qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
        kca = gl.load(kc_u64 + kp * 4 + 0)
        kcb = gl.load(kc_u64 + kp * 4 + 1)
        acc = int8_wmma(qa, kca, acc, 0, biased_init=qk_biased)
        acc = int8_wmma(qb, kcb, acc, 0, biased_init=False)

    kcs8 = lds_load_2b128_pinned(sm_addr + half * 64, h_base * 4, h_base * 4 + 16, scratch_slot)
    kcs8 = wait_dscnt_pinned8(kcs8, scratch_slot, 0)
    for t in gl.static_range(8):
        raw = (
            (
                acc[t].to(gl.float32, bitcast=True) + s_neg_bias  # pyright: ignore[reportOptionalSubscript]
            )
            if qk_biased
            else acc[t].to(gl.float32)  # pyright: ignore[reportOptionalSubscript]
        )
        term_val = raw * kcs8[t]
        kb = (term_val + swizzle_xor16_f32(term_val)) * q_scale_qk
        lds_store_b32_nowait(kb_row_addr, kb.to(gl.uint32, bitcast=True), (h_base + t) * 4)


@gluon.jit
def _stage_chunk_metadata(
    route_base,
    block_lengths_ptr,
    key_center_scale_ptr,
    sm_addr,
    kv_tile_base,
    chunk_base,
    tile_count,
    routed_sparse_tile_count,
    selected_sparse_tile_count,
    sparse_key_blocks,
    stride_rr,
    use_sparse_routes,
    tid,
    mask_block_lengths: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    per_query_routes: gl.constexpr,
):
    """Cooperatively stage 16 tile IDs, optional block lengths, and 2-term key center scales."""
    t_slot = tid & 15
    t_group = (tid >> 4) & 3
    pos_c = gl.minimum(chunk_base + t_slot, tile_count - 1)
    if skip_dense_routing:
        t_id = pos_c
    else:
        t_id = tile_offset(
            route_base,
            pos_c,
            routed_sparse_tile_count,
            selected_sparse_tile_count,
            sparse_key_blocks,
            stride_rr,
            use_sparse_routes,
            per_query_routes,
        )
    # Group 0 -> meta[0..15] (t_id), Group 1 -> meta[16..31] (bl-1).
    # Group 2 -> sm[0..15] (kcs0), Group 3 -> sm[16..31] (kcs1).
    meta_val = t_id.to(gl.uint32)
    if mask_block_lengths:
        bl = gl.load(block_lengths_ptr + t_id.to(gl.int64), mask=t_group == 1, other=64)
        meta_val = gl.where(t_group == 1, (bl - 1).to(gl.uint32), meta_val)
    kcs0 = gl.load(
        key_center_scale_ptr + (kv_tile_base + t_id.to(gl.int64)) * 2 + 0,
        mask=t_group == 2,
        other=0.0,
    ).to(gl.uint32, bitcast=True)
    kcs1 = gl.load(
        key_center_scale_ptr + (kv_tile_base + t_id.to(gl.int64)) * 2 + 1,
        mask=t_group == 3,
        other=0.0,
    ).to(gl.uint32, bitcast=True)
    st_off = gl.where(t_group >= 2, 0, _META_OFF) + ((t_group & 1) * 16 + t_slot) * 4
    st_val = gl.where(t_group == 2, kcs0, gl.where(t_group == 3, kcs1, meta_val))
    lds_store_b32_nowait(sm_addr + st_off, st_val, 0)
    wait_dscnt0()


@gluon.jit
def _stage_scales_window(
    key_scale_base_ptr,
    multiplier_base_ptr,
    sm_addr,
    chunk_base,
    sub_base,
    sequence_tiles,
    tid,
    offset_type: gl.constexpr,
    skip_dense_routing: gl.constexpr,
):
    """Cooperatively stage 4 K64 tiles of ``key_scale``, ``log2(v_scale)``, and ``inv_mult``."""
    tok_in_tile = tid & 63
    tile_half = tid >> 6
    st_addr = sm_addr + tid * 4
    meta_sub_addr = sm_addr + (sub_base + tile_half) * 4
    for step in gl.static_range(2):
        if skip_dense_routing:
            st_tile = gl.minimum(chunk_base + sub_base + step * 2 + tile_half, sequence_tiles - 1)
        else:
            st_tile = lds_load_uniform_i32(meta_sub_addr, _META_OFF + step * 8)
        tok_off = st_tile.to(offset_type) * 64 + tok_in_tile.to(offset_type)
        stage_scale_slot_lds(
            key_scale_base_ptr,
            multiplier_base_ptr,
            tok_off,
            st_addr,
            step * 512,
            _STAGE_LOG_OFF + step * 512,
            _STAGE_INV_MULT_OFF + step * 512,
        )
    wait_dscnt0()


@gluon.jit
def _paired_tile_step(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    value_base_ptr,
    sm_addr,
    kb_row_addr,
    frame_row_addr,
    q_scale_qk,
    tile0,
    tile1,
    loc0,
    stage_loc0,
    has_second,
    lane16,
    half,
    rel_lo0,
    rel_lo1,
    rel_hi0,
    rel_hi1,
    is_b0,
    is_b1,
    sm_state,
    accs,
    s_neg_bias,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Run Paired-K128 QK, unified pair softmax + packing, skip-rescale, and paired PV."""
    running_max, running_bias, denominator = sm_state
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)
    t0_lds = sm_addr + stage_loc0 * 256 + half * 32
    t1_lds = sm_addr + (stage_loc0 + 1) * 256 + half * 32

    s0, bm0 = qk_scale_tile64(
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, t0_lds, q_scale_qk, s_neg_bias,
        tile0, lane16, half, rel_lo0, rel_hi0, is_b0, _STAGE_LOG_OFF, head_dim,
        wide_context_offsets, q_in_reg, qk_biased, has_left, safe_softmax, boundary_mode,
        fused_q_scale,
    )  # fmt: skip
    s1, bm1 = qk_scale_tile64(
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, t1_lds, q_scale_qk, s_neg_bias,
        tile1, lane16, half, rel_lo1, rel_hi1, is_b1, _STAGE_LOG_OFF, head_dim,
        wide_context_offsets, q_in_reg, qk_biased, has_left, safe_softmax, boundary_mode,
        fused_q_scale,
    )  # fmt: skip

    kb0, kb1 = lds_load_2f32(kb_row_addr + loc0 * 4)
    if safe_softmax:
        pair_max, pair_bias, kb0_rel, kb1_rel, has_b0, has_b1 = pair_tile_max_safe(
            bm0, kb0, bm1, kb1, has_second
        )
        next_max, next_bias, old_weight, current_weight, has_p, safe_pm = advance_tile_max_safe(
            running_max, running_bias, pair_max, pair_bias
        )
        base_sh = GL_LOG2_255 - safe_pm
        sh0 = gl.where(has_b0, base_sh + kb0_rel, -float("inf"))
        sh1 = gl.where(has_b1, base_sh + kb1_rel, -float("inf"))
        pf_rec = gl.where(has_p, pair_max + pair_bias, -float("inf"))
    else:
        pair_max, pair_bias, kb0_rel, kb1_rel = pair_tile_max(bm0, kb0, bm1, kb1, has_second)
        next_max, next_bias, old_weight, current_weight = advance_tile_max(
            running_max, running_bias, pair_max, pair_bias
        )
        has_b0 = True
        has_b1 = has_second
        base_sh = GL_LOG2_255 - pair_max
        sh0 = base_sh + kb0_rel
        sh1 = gl.where(has_second, base_sh + kb1_rel, -float("inf"))
        pf_rec = pair_max + pair_bias

    pair_loc = loc0 >> 1
    lds_store_b32_nowait(frame_row_addr + pair_loc * 4, pf_rec.to(gl.uint32, bitcast=True), 0)

    zero_s = gl.zeros(pair_max.shape, gl.float32, pair_max.type.layout)
    p0_frags = ()
    se0 = zero_s
    so0 = zero_s
    for g in gl.static_range(4):
        pg, se0, so0 = exp_sum_pack_8_piper_lds(
            s0[g], sh0, t0_lds, _STAGE_INV_MULT_OFF, g * 64, se0, so0
        )
        with gl.amd.warp_pipeline_stage("softmax", priority=0):
            pass
        p0_frags += (pg,)

    p1_frags = ()
    se1 = zero_s
    so1 = zero_s
    for g in gl.static_range(4):
        pg, se1, so1 = exp_sum_pack_8_piper_lds(
            s1[g], sh1, t1_lds, _STAGE_INV_MULT_OFF, g * 64, se1, so1
        )
        with gl.amd.warp_pipeline_stage("softmax", priority=0):
            pass
        p1_frags += (pg,)

    sum0_loc = se0 + so0
    sum1_loc = se1 + so1
    sw0, sw1 = swizzle_xor16_2f32(sum0_loc, sum1_loc)
    tot0 = sum0_loc + sw0
    tot1 = sum1_loc + sw1
    if safe_softmax:
        tot0 = gl.where(has_b0, tot0, 0.0)
        tot1 = gl.where(has_b1, tot1, 0.0)
    else:
        tot1 = gl.where(has_second, tot1, 0.0)

    lds_store_2f32_nowait(
        kb_row_addr + loc0 * 4,
        tot0.to(gl.uint32, bitcast=True),
        tot1.to(gl.uint32, bitcast=True),
    )
    denominator = gl.fma(denominator, old_weight, (tot0 + tot1) * current_weight)

    v_off_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.uint32
    v0_tile_u64 = (value_base_ptr + tile0.to(v_off_type) * (head_dim * 64)).to(
        gl.pointer_type(gl.uint64)
    )
    v1_tile_u64 = (value_base_ptr + tile1.to(v_off_type) * (head_dim * 64)).to(
        gl.pointer_type(gl.uint64)
    )
    v0a, v1a, v0b, v1b = load_v_half_pair(v0_tile_u64, lane16, half, 0, False)
    accs = rescale_accs_vopd(accs, old_weight, head_dim)
    sched_barrier()
    n_kpairs: gl.constexpr = head_dim // 32
    new_accs = ()
    for kp in gl.static_range(n_kpairs):
        alo, ahi, v0a, v1a, v0b, v1b = pv_pair_paired_k128(
            p0_frags, p1_frags, v0a, v1a, v0b, v1b, v0_tile_u64, v1_tile_u64, lane16, half,
            accs[2 * kp], accs[2 * kp + 1], current_weight, kp, kp + 1 < n_kpairs,
        )  # fmt: skip
        new_accs += (alo, ahi)

    return (next_max, next_bias, denominator), new_accs


@gluon.jit
def _single_tile_step(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    value_base_ptr,
    sm_addr,
    kf_row_addr,
    q_scale_qk,
    tile,
    loc,
    stage_loc,
    lane16,
    half,
    rel_lo,
    rel_hi,
    is_boundary,
    sm_state,
    accs,
    s_neg_bias,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Run Single-K64 QK, shifted softmax + packing, skip-rescale, PV, and buffer V-mean mass."""
    running_max, running_bias, denominator = sm_state
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)
    tile_lds = sm_addr + stage_loc * 256 + half * 32

    score_groups, block_max = qk_scale_tile64(
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, tile_lds, q_scale_qk, s_neg_bias,
        tile, lane16, half, rel_lo, rel_hi, is_boundary, _STAGE_LOG_OFF, head_dim,
        wide_context_offsets, q_in_reg, qk_biased, has_left, safe_softmax, boundary_mode,
        fused_q_scale,
    )  # fmt: skip
    k_bias = lds_load_b32(kf_row_addr + loc * 4)

    next_max, next_bias, old_weight, current_weight, has_block, total, ps_packed = (
        softmax_pack_tile64(
            score_groups,
            block_max,
            k_bias,
            running_max,
            running_bias,
            tile_lds,
            _STAGE_INV_MULT_OFF,
            safe_softmax,
            boundary_mode,
            stage_all_groups=False,
        )
    )
    tile_frame = gl.where(has_block, block_max + k_bias, -float("inf"))
    tile_tot = gl.where(has_block, total, 0.0)
    lds_store_b32_nowait(
        kf_row_addr + loc * 4, tile_frame.to(gl.uint32, bitcast=True), _D256_FRAME_OFF
    )
    lds_store_b32_nowait(kf_row_addr + loc * 4, tile_tot.to(gl.uint32, bitcast=True), 0)

    row_sum = tile_tot * current_weight if safe_softmax else (total * current_weight)
    denominator = gl.fma(denominator, old_weight, row_sum)

    new_accs = pv_single_tile64(
        ps_packed,
        value_base_ptr,
        tile,
        lane16,
        half,
        accs,
        old_weight,
        current_weight,
        s_neg_bias,
        head_dim,
        wide_context_offsets,
    )
    return (next_max, next_bias, denominator), new_accs


# Pinned 1-term and 2-term BF16 WMMA straight into v[16:143] for chunked value_mean folding.
_WMMA_BF16_1TERM_ASM = gl.constexpr(
    tuple(
        f"v_wmma_f32_16x16x16_bf16 v[{16 + idx * 8}:{16 + idx * 8 + 7}], "
        f"v[0:3], v[4:7], v[{16 + idx * 8}:{16 + idx * 8 + 7}];"
        for idx in range(16)
    )
)
_WMMA_BF16_1TERM_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{16 + idx * 8 + i}}}" for i in range(8))
        + ",0,1,2,3,4,5,6,7,"
        + ",".join(f"{{v{i}}}" for i in range(8))
        for idx in range(16)
    )
)
_WMMA_BF16_2TERM_ASM = gl.constexpr(
    tuple(
        f"v_wmma_f32_16x16x16_bf16 v[{16 + idx * 8}:{16 + idx * 8 + 7}], "
        f"v[0:3], v[4:7], v[{16 + idx * 8}:{16 + idx * 8 + 7}];\n\t"
        f"v_wmma_f32_16x16x16_bf16 v[{16 + idx * 8}:{16 + idx * 8 + 7}], "
        f"v[0:3], v[8:11], v[{16 + idx * 8}:{16 + idx * 8 + 7}];"
        for idx in range(16)
    )
)
_WMMA_BF16_2TERM_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{16 + idx * 8 + i}}}" for i in range(8))
        + ",0,1,2,3,4,5,6,7,"
        + ",".join(f"{{v{i}}}" for i in range(12))
        for idx in range(16)
    )
)


@gluon.jit
def _wmma_bf16_acc8_pinned(acc8, b4, ahi4, alo4, idx: gl.constexpr, two_term_vmean: gl.constexpr):
    """Accumulate 1- or 2-term BF16 ``value_mean`` WMMA into pinned ``v[16 + idx*8 : +8]``."""
    if two_term_vmean:
        return gl.inline_asm_elementwise(
            _WMMA_BF16_2TERM_ASM[idx],
            _WMMA_BF16_2TERM_CON[idx],
            acc8 + b4 + ahi4 + alo4,
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    return gl.inline_asm_elementwise(
        _WMMA_BF16_1TERM_ASM[idx],
        _WMMA_BF16_1TERM_CON[idx],
        acc8 + b4 + ahi4,
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _pack_bf16_1term_pair(w0, w1):
    """Round two FP32 weights to one packed BF16x2 ``uint32`` word."""
    hi0 = w0.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
    hi1 = w1.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
    return hi0 | (hi1 << 16)


@gluon.jit
def _pack_bf16_2term_pair(w0, w1):
    """Split two non-negative FP32 weights into packed ``(hi_u32, lo_u32)`` BF16 pairs."""
    b0 = w0.to(gl.uint32, bitcast=True)
    b1 = w1.to(gl.uint32, bitcast=True)
    hi0 = b0 >> 16
    hi1 = b1 >> 16
    r0 = (w0 - (b0 & 0xFFFF0000).to(gl.float32, bitcast=True)).to(gl.uint32, bitcast=True)
    r1 = (w1 - (b1 & 0xFFFF0000).to(gl.float32, bitcast=True)).to(gl.uint32, bitcast=True)
    lo0 = (r0 + 0x8000) >> 16
    lo1 = (r1 + 0x8000) >> 16
    return (hi0 | (hi1 << 16)), (lo0 | (lo1 << 16))


@gluon.jit
def _vmean_rebase_weight(total, tile_frame, c, chunk_len, frame):
    """Rebase one tile's FP32 probability mass into the chunk-end running frame."""
    ok = (c < chunk_len) & (tile_frame != -float("inf")) & (frame != -float("inf")) & (total != 0.0)
    return gl.where(ok, total * gl.exp2(gl.where(ok, tile_frame - frame, -1000.0)) * 255.0, 0.0)


@gluon.jit
def _load_vmean_b4(
    vm_base_ptr,
    tile_offs,
    meta_half_addr,
    chunk_base,
    k_base,
    sequence_tiles,
    lane16,
    ch_off: gl.constexpr,
    head_dim: gl.constexpr,
    vm_off_type: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    recompute_tile_idx: gl.constexpr,
):
    """Issue all 8 BF16 ``value_mean`` loads for one 16-channel slice before packing."""
    vals = ()
    for j in gl.static_range(8):
        if recompute_tile_idx:
            if skip_dense_routing:
                t_idx = gl.minimum(chunk_base + k_base + j, sequence_tiles - 1).to(vm_off_type)
            else:
                t_idx = lds_load_i32(meta_half_addr, _META_OFF + j * 4).to(vm_off_type)
            addr = vm_base_ptr + t_idx * head_dim + (lane16 + ch_off).to(vm_off_type)
        else:
            addr = vm_base_ptr + tile_offs[j] + ch_off
        vals += (gl.load(addr).to(gl.uint16, bitcast=True),)
    return (
        vals[0].to(gl.uint32) | (vals[1].to(gl.uint32) << 16),
        vals[2].to(gl.uint32) | (vals[3].to(gl.uint32) << 16),
        vals[4].to(gl.uint32) | (vals[5].to(gl.uint32) << 16),
        vals[6].to(gl.uint32) | (vals[7].to(gl.uint32) << 16),
    )


@gluon.jit
def _flush_vmean_chunk(
    accs,
    kb_row_addr,
    frame_row_addr,
    sm_addr,
    vm_base_ptr,
    chunk_base,
    chunk_len,
    sequence_tiles,
    running_max,
    running_bias,
    lane16,
    half,
    paired_k128: gl.constexpr,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    two_term_vmean: gl.constexpr,
):
    """Fold up to 16 buffered BF16 ``value_mean`` tiles via 1- or 2-term BF16 WMMA in place."""
    wait_dscnt0()
    frame = running_max + running_bias
    k_base = half * 8
    kb_half_addr = kb_row_addr + half * 32

    tots = lds_load_2b128_pinned(kb_half_addr, 0, 16, 0)
    tots = wait_dscnt_pinned8(tots, 0, 0)

    ahi4 = ()
    alo4 = ()
    if paired_k128:
        p_base = half * 4
        pf0, pf1 = lds_load_2f32(frame_row_addr + p_base * 4, 0)
        pf2, pf3 = lds_load_2f32(frame_row_addr + p_base * 4, 8)
        pfs = (pf0, pf1, pf2, pf3)
        for p in gl.static_range(4):
            c_e = k_base + 2 * p
            c_o = c_e + 1
            pf = pfs[p]
            p_ok = (c_e < chunk_len) & (pf != -float("inf")) & (frame != -float("inf"))
            scale = gl.where(p_ok, gl.exp2(gl.where(p_ok, pf - frame, -1000.0)) * 255.0, 0.0)
            we = gl.where((c_e < chunk_len) & (tots[2 * p] != 0.0), tots[2 * p] * scale, 0.0)
            wo = gl.where(
                (c_o < chunk_len) & (tots[2 * p + 1] != 0.0), tots[2 * p + 1] * scale, 0.0
            )
            if two_term_vmean:
                hi_w, lo_w = _pack_bf16_2term_pair(we, wo)
                ahi4 += (hi_w,)
                alo4 += (lo_w,)
            else:
                ahi4 += (_pack_bf16_1term_pair(we, wo),)
    else:
        scratch_slot: gl.constexpr = 1 if head_dim == 64 else (2 if head_dim == 128 else 3)
        tfs = lds_load_2b128_pinned(
            kb_half_addr, _D256_FRAME_OFF, _D256_FRAME_OFF + 16, scratch_slot
        )
        tfs = wait_dscnt_pinned8(tfs, scratch_slot, 0)
        for p in gl.static_range(4):
            c0 = k_base + 2 * p
            w0 = _vmean_rebase_weight(tots[2 * p], tfs[2 * p], c0, chunk_len, frame)
            w1 = _vmean_rebase_weight(tots[2 * p + 1], tfs[2 * p + 1], c0 + 1, chunk_len, frame)
            if two_term_vmean:
                hi_w, lo_w = _pack_bf16_2term_pair(w0, w1)
                ahi4 += (hi_w,)
                alo4 += (lo_w,)
            else:
                ahi4 += (_pack_bf16_1term_pair(w0, w1),)

    vm_off_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.uint32
    meta_half_addr = sm_addr + half * 32
    recompute_tile_idx: gl.constexpr = head_dim == 256
    tile_offs = ()
    if not recompute_tile_idx:
        for j in gl.static_range(8):
            if skip_dense_routing:
                t_idx = gl.minimum(chunk_base + k_base + j, sequence_tiles - 1).to(vm_off_type)
            else:
                t_idx = lds_load_i32(meta_half_addr, _META_OFF + j * 4).to(vm_off_type)
            tile_offs += (t_idx * head_dim + lane16.to(vm_off_type),)

    new_accs = ()
    for idx in gl.static_range(head_dim // 16):
        b4 = _load_vmean_b4(
            vm_base_ptr,
            tile_offs,
            meta_half_addr,
            chunk_base,
            k_base,
            sequence_tiles,
            lane16,
            idx * 16,
            head_dim,
            vm_off_type,
            skip_dense_routing,
            recompute_tile_idx,
        )
        new_accs += (_wmma_bf16_acc8_pinned(accs[idx], b4, ahi4, alo4, idx, two_term_vmean),)
    return new_accs


@gluon.jit
def _finalize_and_store_sparse_output(
    output_ptr,
    coarse_output_ptr,
    coarse_gate_ptr,
    sinks_ptr,
    lse_ptr,
    batch,
    head,
    query_block,
    output_row,
    output_sequence_length,
    half,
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
    sm_state,
    accs,
    head_dim: gl.constexpr,
    safe_empty: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    has_sink: gl.constexpr,
    store_lse: gl.constexpr,
    aligned_output: gl.constexpr,
):
    """Fold optional sink + LSE + coarse residual, divide pinned accumulators, and store output."""
    running_max, running_bias, denominator = sm_state
    row_ok = output_row < output_sequence_length
    row_scale, lse = compute_output_row_scale(
        running_max,
        running_bias,
        denominator,
        sinks_ptr,
        head,
        stride_s,
        safe_empty,
        has_sink,
        compute_lse=store_lse,
    )
    if store_lse:
        gl.store(
            lse_ptr + batch * stride_lb + head * stride_lh + output_row.to(gl.int64) * stride_lm,
            lse,
            mask=(half == 0) & row_ok,
        )

    out_row_ptr = (
        output_ptr + batch * stride_ob + head * stride_oh + output_row.to(gl.int64) * stride_on
    )
    if apply_coarse_residual:
        coarse_row_ptr = (
            coarse_output_ptr
            + batch * stride_cb
            + head * stride_ch
            + query_block.to(gl.int64) * stride_cq
        )
        gate_row_ptr = (
            coarse_gate_ptr
            + batch * stride_gb
            + head * stride_gh
            + output_row.to(gl.int64) * stride_gn
        )
    else:
        coarse_row_ptr = coarse_output_ptr
        gate_row_ptr = coarse_gate_ptr
    for idx in gl.static_range(head_dim // 16):
        store_acc8_bank(
            out_row_ptr,
            accs[idx],
            row_scale,
            half,
            row_ok,
            idx,
            aligned_output,
            coarse_row_ptr=coarse_row_ptr,
            gate_row_ptr=gate_row_ptr,
            apply_coarse_residual=apply_coarse_residual,
        )


@gluon.jit
def _resolve_amd_tile_mask(
    cur_tile,
    meta_loc,
    bl_slot_off: gl.constexpr,
    sequence_tiles,
    boundary_tile_lo,
    boundary_tile_hi,
    k_lo_row,
    k_hi_row,
    tail_hi,
    sm_addr,
    kb_row_addr,
    kb_base,
    half,
    is_window_active: gl.constexpr,
    stash_window_bounds: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    offset_type: gl.constexpr,
):
    """Resolve per-tile ``(rel_lo, rel_hi, is_boundary)`` for paired or single AMD steps."""
    if is_window_active:
        if stash_window_bounds:
            kb_local = gl.inline_asm_elementwise(
                "", "=v,0", [kb_row_addr], dtype=gl.int32, is_pure=False, pack=1
            )
            half_local = gl.inline_asm_elementwise(
                "", "=v,0", [half], dtype=gl.int32, is_pure=False, pack=1
            )
            tb = cur_tile.to(offset_type) * _GL_BLOCK_N + (half_local * 8).to(offset_type)
            win_row_addr = sm_addr + ((kb_local - kb_base) >> 4)
            cur_k_lo = lds_load_i32(win_row_addr, _WIN_LO_OFF)
            cur_k_hi = lds_load_i32(win_row_addr, _WIN_HI_OFF)
        else:
            tb = cur_tile.to(offset_type) * _GL_BLOCK_N + (half * 8).to(offset_type)
            cur_k_lo = k_lo_row
            cur_k_hi = k_hi_row
        rel_lo = cur_k_lo - tb
        rel_hi = cur_k_hi - tb
        is_boundary = (cur_tile < boundary_tile_lo) | (cur_tile >= boundary_tile_hi)
        return rel_lo, rel_hi, is_boundary
    elif mask_block_lengths:
        rel_hi = lds_load_uniform_i32(meta_loc, bl_slot_off) - half * 8
        return rel_hi, rel_hi, False
    elif mask_ragged_tail:
        return tail_hi, tail_hi, cur_tile == (sequence_tiles - 1)
    else:
        return tail_hi, tail_hi, False


@gluon.jit
def _run_amd_subtile_window(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    value_base_ptr,
    sm_addr,
    kb_row_addr,
    kb_base,
    frame_row_addr,
    q_scale_qk,
    chunk_base,
    chunk_len,
    sub_base,
    sub_end,
    sequence_tiles,
    boundary_tile_lo,
    boundary_tile_hi,
    k_lo_row,
    k_hi_row,
    tail_hi,
    lane16,
    half,
    sm_state,
    accs,
    s_neg_bias,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    offset_type: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    paired_k128: gl.constexpr,
    peel_interior: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    is_window_active: gl.constexpr,
    stash_window_bounds: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Execute one 4-tile staged sub-window (paired-K128 or single-K64, with interior peeling)."""
    if paired_k128:
        if peel_interior:
            sub_abs_start = chunk_base + sub_base
            sub_abs_end = chunk_base + sub_end
            if has_left:
                raw_s = gl.maximum(0, boundary_tile_lo - sub_abs_start)
                int_start = sub_base + gl.minimum(sub_end - sub_base, ((raw_s + 1) // 2) * 2)
            else:
                int_start = sub_base
            raw_e = gl.maximum(
                0, gl.minimum(sub_abs_end, boundary_tile_hi) - (chunk_base + int_start)
            )
            int_end = int_start + (raw_e // 2) * 2
            if has_left:
                for loc0 in range(sub_base, int_start, 2):
                    stage_loc0 = loc0 - sub_base
                    has_second = (loc0 + 1) < chunk_len
                    tile0 = chunk_base + loc0
                    tile1 = gl.minimum(tile0 + 1, sequence_tiles - 1)
                    tb0 = tile0.to(offset_type) * _GL_BLOCK_N + (half * 8).to(offset_type)
                    tb1 = tile1.to(offset_type) * _GL_BLOCK_N + (half * 8).to(offset_type)
                    sm_state, accs = _paired_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr,
                        kb_row_addr, frame_row_addr, q_scale_qk, tile0, tile1, loc0, stage_loc0,
                        has_second, lane16, half, k_lo_row - tb0, k_lo_row - tb1, k_hi_row - tb0,
                        k_hi_row - tb1, True, True, sm_state, accs, s_neg_bias, head_dim,
                        wide_context_offsets, q_in_reg, qk_biased, True, True, "always",
                    )  # fmt: skip
            for loc0 in range(int_start, int_end, 2):
                stage_loc0 = loc0 - sub_base
                pos0 = chunk_base + loc0
                sm_state, accs = _paired_tile_step(
                    q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr,
                    kb_row_addr, frame_row_addr, q_scale_qk, pos0, pos0 + 1, loc0, stage_loc0,
                    True, lane16, half, tail_hi, tail_hi, tail_hi, tail_hi, False, False, sm_state,
                    accs, s_neg_bias, head_dim, wide_context_offsets, q_in_reg, qk_biased, False,
                    False, "none",
                )  # fmt: skip
            for loc0 in range(int_end, sub_end, 2):
                stage_loc0 = loc0 - sub_base
                has_second = (loc0 + 1) < chunk_len
                tile0 = chunk_base + loc0
                tile1 = gl.minimum(tile0 + 1, sequence_tiles - 1)
                tb0 = tile0.to(offset_type) * _GL_BLOCK_N + (half * 8).to(offset_type)
                tb1 = tile1.to(offset_type) * _GL_BLOCK_N + (half * 8).to(offset_type)
                sm_state, accs = _paired_tile_step(
                    q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr,
                    kb_row_addr, frame_row_addr, q_scale_qk, tile0, tile1, loc0, stage_loc0,
                    has_second, lane16, half, k_lo_row - tb0, k_lo_row - tb1, k_hi_row - tb0,
                    k_hi_row - tb1, True, True, sm_state, accs, s_neg_bias, head_dim,
                    wide_context_offsets, q_in_reg, qk_biased, has_left, safe_softmax, "always",
                )  # fmt: skip
        else:
            for loc0 in range(sub_base, sub_end, 2):
                stage_loc0 = loc0 - sub_base
                has_second = (loc0 + 1) < chunk_len
                pos0 = chunk_base + loc0
                meta_loc0 = sm_addr + loc0 * 4
                tile0 = pos0 if skip_dense_routing else lds_load_uniform_i32(meta_loc0, _META_OFF)
                tile1 = (
                    gl.minimum(pos0 + 1, sequence_tiles - 1)
                    if skip_dense_routing
                    else lds_load_uniform_i32(meta_loc0, _META_OFF + 4)
                )
                rel_lo0, rel_hi0, is_b0 = _resolve_amd_tile_mask(
                    tile0, meta_loc0, _META_OFF + 64, sequence_tiles, boundary_tile_lo,
                    boundary_tile_hi, k_lo_row, k_hi_row, tail_hi, sm_addr, kb_row_addr, kb_base,
                    half, is_window_active, False, mask_block_lengths, mask_ragged_tail,
                    offset_type,
                )  # fmt: skip
                rel_lo1, rel_hi1, is_b1 = _resolve_amd_tile_mask(
                    tile1, meta_loc0, _META_OFF + 68, sequence_tiles, boundary_tile_lo,
                    boundary_tile_hi, k_lo_row, k_hi_row, tail_hi, sm_addr, kb_row_addr, kb_base,
                    half, is_window_active, False, mask_block_lengths, mask_ragged_tail,
                    offset_type,
                )  # fmt: skip
                sm_state, accs = _paired_tile_step(
                    q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr,
                    kb_row_addr, frame_row_addr, q_scale_qk, tile0, tile1, loc0, stage_loc0,
                    has_second, lane16, half, rel_lo0, rel_lo1, rel_hi0, rel_hi1, is_b0, is_b1,
                    sm_state, accs, s_neg_bias, head_dim, wide_context_offsets, q_in_reg,
                    qk_biased, has_left, safe_softmax, boundary_mode,
                )  # fmt: skip
    elif peel_interior:
        sub_abs_start = chunk_base + sub_base
        sub_abs_end = chunk_base + sub_end
        int_start = (
            sub_base
            + gl.minimum(sub_end - sub_base, gl.maximum(0, boundary_tile_lo - sub_abs_start))
            if has_left
            else sub_base
        )
        int_end = int_start + gl.maximum(
            0, gl.minimum(sub_abs_end, boundary_tile_hi) - (chunk_base + int_start)
        )
        if has_left:
            for loc in range(sub_base, int_start):
                stage_loc = loc - sub_base
                cur_tile = chunk_base + loc
                rel_lo, rel_hi, _ = _resolve_amd_tile_mask(
                    cur_tile, sm_addr, _META_OFF + 64, sequence_tiles, boundary_tile_lo,
                    boundary_tile_hi, k_lo_row, k_hi_row, tail_hi, sm_addr, kb_row_addr, kb_base,
                    half, True, stash_window_bounds, False, False, offset_type,
                )  # fmt: skip
                sm_state, accs = _single_tile_step(
                    q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr,
                    kb_row_addr, q_scale_qk, cur_tile, loc, stage_loc, lane16, half, rel_lo,
                    rel_hi, True, sm_state, accs, s_neg_bias, head_dim, wide_context_offsets,
                    q_in_reg, qk_biased, True, True, "always",
                )  # fmt: skip
        for loc in range(int_start, int_end):
            stage_loc = loc - sub_base
            cur_tile = chunk_base + loc
            sm_state, accs = _single_tile_step(
                q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr, kb_row_addr,
                q_scale_qk, cur_tile, loc, stage_loc, lane16, half, tail_hi, tail_hi, False,
                sm_state, accs, s_neg_bias, head_dim, wide_context_offsets, q_in_reg, qk_biased,
                False, False, "none",
            )  # fmt: skip
        for loc in range(int_end, sub_end):
            stage_loc = loc - sub_base
            cur_tile = chunk_base + loc
            rel_lo, rel_hi, _ = _resolve_amd_tile_mask(
                cur_tile, sm_addr, _META_OFF + 64, sequence_tiles, boundary_tile_lo,
                boundary_tile_hi, k_lo_row, k_hi_row, tail_hi, sm_addr, kb_row_addr, kb_base, half,
                True, stash_window_bounds, False, False, offset_type,
            )  # fmt: skip
            sm_state, accs = _single_tile_step(
                q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr, kb_row_addr,
                q_scale_qk, cur_tile, loc, stage_loc, lane16, half, rel_lo, rel_hi, True, sm_state,
                accs, s_neg_bias, head_dim, wide_context_offsets, q_in_reg, qk_biased, has_left,
                safe_softmax, "always",
            )  # fmt: skip
    else:
        for loc in range(sub_base, sub_end):
            stage_loc = loc - sub_base
            pos = chunk_base + loc
            meta_loc = sm_addr + loc * 4
            cur_tile = pos if skip_dense_routing else lds_load_uniform_i32(meta_loc, _META_OFF)
            rel_lo, rel_hi, is_boundary = _resolve_amd_tile_mask(
                cur_tile, meta_loc, _META_OFF + 64, sequence_tiles, boundary_tile_lo,
                boundary_tile_hi, k_lo_row, k_hi_row, tail_hi, sm_addr, kb_row_addr, kb_base, half,
                is_window_active, stash_window_bounds, mask_block_lengths, mask_ragged_tail,
                offset_type,
            )  # fmt: skip
            sm_state, accs = _single_tile_step(
                q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr, kb_row_addr,
                q_scale_qk, cur_tile, loc, stage_loc, lane16, half, rel_lo, rel_hi, is_boundary,
                sm_state, accs, s_neg_bias, head_dim, wide_context_offsets, q_in_reg, qk_biased,
                has_left, safe_softmax, boundary_mode,
            )  # fmt: skip
    return sm_state, accs


@gluon.jit(do_not_specialize=_AMD_DO_NOT_SPECIALIZE)
def piper_attention_amd_kernel(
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
    wide_query_offsets: gl.constexpr,
    wide_context_offsets: gl.constexpr,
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
    """Run Unified K64/K128 Sparse/Dense Piper Attention on AMD RDNA4 via pinned-VOPD WMMA."""
    gl.static_assert(
        head_dim == 64 or head_dim == 128 or head_dim == 256  # noqa: PLR1714
    )
    gl.static_assert((not paired_k128) or head_dim != 256)
    gl.static_assert(
        window_mode == "none" or window_mode == "causal" or window_mode == "windowed"  # noqa: PLR1714
    )
    gl.static_assert((window_mode == "none") or skip_dense_routing)
    gl.static_assert((window_mode == "none") or (not mask_block_lengths))
    gl.static_assert((window_mode == "none") or (not mask_ragged_tail))
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    is_window_active: gl.constexpr = is_causal_mode or is_windowed_mode
    has_left: gl.constexpr = is_windowed_mode
    q_in_reg: gl.constexpr = (head_dim <= 128) or (
        (not wide_query_offsets) and (not wide_context_offsets)
    )
    qk_biased: gl.constexpr = head_dim <= 128
    peel_interior: gl.constexpr = (
        skip_dense_routing
        and (not mask_block_lengths)
        and (not per_query_routes)
        and is_window_active
    )
    boundary_mode: gl.constexpr = (
        "always"
        if mask_block_lengths
        else ("dynamic" if (mask_ragged_tail or is_window_active) else "none")
    )
    safe_softmax: gl.constexpr = (
        mask_block_lengths or per_query_routes or is_windowed_mode or mask_ragged_tail
    )
    safe_empty: gl.constexpr = per_query_routes or store_lse or is_windowed_mode
    two_term_vmean: gl.constexpr = output_ptr.dtype.element_ty != gl.bfloat16
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    q_off_type: gl.constexpr = gl.int64 if wide_query_offsets else gl.int32

    head_i32, local_query_block = schedule_program_coords(
        gl.program_id(1),
        gl.program_id(0),
        heads,
        global_query_block_offset,
        sparse_query_blocks,
        has_dense_query_suffix,
        is_causal_mode=is_causal_mode,
    )
    head = head_i32.to(gl.int64)
    batch = gl.program_id(2).to(gl.int64)
    query_block = query_block_offset + local_query_block
    global_query_block = global_query_block_offset + local_query_block
    batch_head = batch * heads + head
    kv_batch_head = batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head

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

    sequence_tiles = storage_sequence_length // _GL_BLOCK_N
    dense_tile_count = sequence_tiles - sparse_key_blocks
    raw_tile_end = selected_sparse_tile_count + dense_tile_count

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    tid = gl.arange(0, 128, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    q_row_local = warp_id * 16 + lane16

    (
        first_tile,
        tile_end,
        boundary_tile_lo,
        boundary_tile_hi,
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

    k_lo_row, k_hi_row = compute_row_window_bounds(
        global_row_start + q_row_local.to(gl.int64),
        logical_sequence_length,
        window_left,
        window_right,
        eff_wl,
        eff_wr,
        gl.zeros([128], gl.int32, layout),
        window_mode,
        offset_type,
    )

    s_neg_bias = hoist_neg_bias()

    accs = ()
    for idx in gl.static_range(head_dim // 16):
        accs += (init_acc8_pinned(idx, tid),)

    zero_f32 = gl.zeros([128], gl.float32, layout)
    sm_state = (gl.full([128], -float("inf"), gl.float32, layout), zero_f32, zero_f32)

    active_tiles = tile_end - first_tile
    if active_tiles > 0:
        # Compact 2-handle LDS layout (minimal live base VGPRs for D=256 zero-spill):
        # - scale_meta_smem: [1024] u32 (4,096 B):
        #     [0..1023 B]=ks(4t), [1024..2047 B]=log2(4t), [2048..3071 B]=inv_mult(4t),
        #     [3072..3199 B]=meta (16 tile_ids + 16 block_lengths),
        #     [3200..3711 B]=stashed per-row window bounds (k_lo[64], k_hi[64]) for D=256.
        #   Temporary kcs0/kcs1 (128 B) reuses [0..127 B] during _compute_kbias.
        # - Paired-K128 (D=64/128): kb_smem (4,096 B) + frame_smem (2,048 B) -> 10,240 B total.
        # - Single-K64 (D=256): unified kf_smem (8,192 B: kb at +0, frame at +4096) -> 12,288 B.
        scale_meta_smem = gl.allocate_shared_memory(gl.uint32, [1024], ID_SHARED)
        sm_addr = gl.inline_asm(
            "v_readfirstlane_b32 $0, $1;", ("=s", "v"), [scale_meta_smem], gl.int32, is_pure=False
        )
        # Stash per-row i32 window bounds in unused scale_meta_smem tail before loading Q regs
        # so k_lo_row/k_hi_row stay dead across the chunk loop (0 spills on windowed+lse+sink).
        stash_window_bounds: gl.constexpr = is_window_active and q_in_reg and (head_dim == 256)
        if stash_window_bounds:
            win_val = gl.where(half == 0, k_lo_row, k_hi_row).to(gl.uint32, bitcast=True)
            lds_store_b32_nowait(sm_addr + q_row_local * 4 + half * 256, win_val, _WIN_LO_OFF)

        query_base_ptr = query_ptr + batch_head * query_storage_sequence_length * head_dim
        q_row_stored = query_block.to(q_off_type) * 64 + q_row_local.to(q_off_type)
        q_scale = gl.load(
            query_scale_ptr + batch_head * query_storage_sequence_length + q_row_stored.to(gl.int64)
        )
        q_scale_qk = (q_scale * GL_SCALE_2P26) if qk_biased else q_scale
        q_u64_ptr = query_base_ptr.to(gl.pointer_type(gl.uint64))
        q_row_u64 = q_row_stored * (head_dim // 8) + (half * 2).to(q_off_type)
        q_regs = (
            load_q_regs(q_u64_ptr, q_row_u64, head_dim)
            if q_in_reg
            else (gl.zeros([128], gl.uint64, layout),)
        )

        key_base_ptr = key_ptr + kv_batch_head * storage_sequence_length * head_dim
        value_base_ptr = value_ptr + kv_batch_head * storage_sequence_length * head_dim
        key_scale_base_ptr = key_scale_ptr + kv_batch_head * storage_sequence_length
        multiplier_base_ptr = value_scale_multiplier_ptr + kv_batch_head * storage_sequence_length
        kv_tile_base = kv_batch_head * sequence_tiles.to(gl.int64)
        vm_base_ptr = value_mean_ptr + kv_tile_base * head_dim

        if paired_k128:
            kb_smem = gl.allocate_shared_memory(gl.uint32, [64 * _CHUNK_TILES], ID_SHARED)
            frame_smem = gl.allocate_shared_memory(gl.uint32, [64 * 8], ID_SHARED)
            kb_base = gl.inline_asm(
                "v_readfirstlane_b32 $0, $1;", ("=s", "v"), [kb_smem], gl.int32, is_pure=False
            )
            kb_row_addr = kb_base + q_row_local * 64
            frame_row_addr = (
                gl.inline_asm(
                    "v_readfirstlane_b32 $0, $1;",
                    ("=s", "v"),
                    [frame_smem],
                    gl.int32,
                    is_pure=False,
                )
                + q_row_local * 32
            )
        else:
            kb_smem = gl.allocate_shared_memory(gl.uint32, [2 * 64 * _CHUNK_TILES], ID_SHARED)
            frame_smem = kb_smem
            kb_base = gl.inline_asm(
                "v_readfirstlane_b32 $0, $1;", ("=s", "v"), [kb_smem], gl.int32, is_pure=False
            )
            kb_row_addr = kb_base + q_row_local * 64
            frame_row_addr = kb_row_addr

        tail_hi = (
            (logical_sequence_length - (sequence_tiles - 1) * _GL_BLOCK_N - 1) - half * 8
            if mask_ragged_tail
            else gl.zeros([128], gl.int32, layout)
        )

        num_chunks = gl.cdiv(active_tiles, _CHUNK_TILES)
        for chunk in range(num_chunks):
            chunk_base = first_tile + chunk * _CHUNK_TILES
            chunk_end = gl.minimum(chunk_base + _CHUNK_TILES, tile_end)
            chunk_len = chunk_end - chunk_base

            _stage_chunk_metadata(
                route_base,
                block_lengths_ptr,
                key_center_scale_ptr,
                sm_addr,
                kv_tile_base,
                chunk_base,
                tile_end,
                routed_sparse_tile_count,
                selected_sparse_tile_count,
                sparse_key_blocks,
                stride_rr,
                use_sparse_routes,
                tid,
                mask_block_lengths,
                skip_dense_routing,
                per_query_routes,
            )
            gl.barrier()

            _compute_kbias_half8(
                q_regs, q_u64_ptr, q_row_u64, key_center_ptr, q_scale_qk, s_neg_bias,
                kb_row_addr, sm_addr, kv_tile_base, chunk_base, sequence_tiles,
                lane16, half, 0, head_dim, q_in_reg, qk_biased, skip_dense_routing,
            )  # fmt: skip
            if chunk_len > 8:
                _compute_kbias_half8(
                    q_regs, q_u64_ptr, q_row_u64, key_center_ptr, q_scale_qk, s_neg_bias,
                    kb_row_addr, sm_addr, kv_tile_base, chunk_base,
                    sequence_tiles, lane16, half, 8, head_dim, q_in_reg, qk_biased,
                    skip_dense_routing,
                )  # fmt: skip
            gl.barrier()

            for sub_base in range(0, chunk_len, _STAGE_TILES):
                _stage_scales_window(
                    key_scale_base_ptr, multiplier_base_ptr, sm_addr, chunk_base, sub_base,
                    sequence_tiles, tid, offset_type, skip_dense_routing,
                )  # fmt: skip
                gl.barrier()
                sub_end = gl.minimum(sub_base + _STAGE_TILES, chunk_len)
                sm_state, accs = _run_amd_subtile_window(
                    q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr, sm_addr,
                    kb_row_addr, kb_base, frame_row_addr, q_scale_qk, chunk_base, chunk_len,
                    sub_base, sub_end, sequence_tiles, boundary_tile_lo, boundary_tile_hi,
                    k_lo_row, k_hi_row, tail_hi, lane16, half, sm_state, accs, s_neg_bias,
                    head_dim, wide_context_offsets, offset_type, q_in_reg, qk_biased, paired_k128,
                    peel_interior, skip_dense_routing, is_window_active, stash_window_bounds,
                    mask_block_lengths, mask_ragged_tail, has_left, safe_softmax, boundary_mode,
                )  # fmt: skip
                gl.barrier()

            accs = _flush_vmean_chunk(
                accs, kb_row_addr, frame_row_addr, sm_addr, vm_base_ptr,
                chunk_base, chunk_len, sequence_tiles, sm_state[0], sm_state[1],
                lane16, half, paired_k128, head_dim, wide_context_offsets, skip_dense_routing,
                two_term_vmean,
            )  # fmt: skip
            gl.barrier()

        if paired_k128:
            gl.inline_asm(
                "", ("v", "v", "v"), [scale_meta_smem, kb_smem, frame_smem], (), is_pure=False
            )
        else:
            gl.inline_asm("", ("v", "v"), [scale_meta_smem, kb_smem], (), is_pure=False)

    # Prevent MLIR/LLVM CSE from extending prologue q_row_local/half live ranges across the loop.
    tid_ep = gl.inline_asm_elementwise("", "=v,0", [tid], dtype=gl.int32, is_pure=False, pack=1)
    q_row_out = (tid_ep >> 5) * 16 + (tid_ep & 15)
    half_out = (tid_ep >> 4) & 1
    output_row = (
        local_query_block.to(gl.int64) * 64 + q_row_out.to(gl.int64)
        if wide_query_offsets
        else local_query_block * 64 + q_row_out
    )
    _finalize_and_store_sparse_output(
        output_ptr,
        coarse_output_ptr,
        coarse_gate_ptr,
        sinks_ptr,
        lse_ptr,
        batch,
        head,
        query_block,
        output_row,
        output_sequence_length,
        half_out,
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
        sm_state,
        accs,
        head_dim,
        safe_empty,
        apply_coarse_residual,
        has_sink,
        store_lse,
        aligned_output,
    )


__all__ = ["piper_attention_amd_kernel"]

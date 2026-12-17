"""Pure AMD RDNA4 Gluon kernel for dense Piper Attention (D=64/128/256, Q64/K64, pinned VOPD).

Architecture and codegen behavior:
- Four wave32 warps (128 threads) per Q64 tile, with 1-D lane-explicit fragments
  (`BlockedLayout([1], [32], [4], [0])`) and zero layout conversions in the hot loop.
- Accumulators stay pinned in even/odd VGPR banks `v[16:47]` (D=64), `v[16:79]` (D=128),
  or `v[16:143]` (D=256), with wave-uniform skip-when-1.0 rescale and 8-cycle VOPD PV
  updates over `uint8_int8_wmma(..., biased_init=True)` via shared L0 `tile_ops`.
- QK uses `int8_wmma(..., biased_init=True)` + VOPD de-bias for D=64/128 (exact within
  the `0x3e22f983` FP32 binade) and `biased_init=False` + int32->f32 for D=256 (where max
  dot sum +/-4.13M exceeds the biased binade).
- Q stays in registers across D=64/128/256 for standard 32-bit offsets and streams through
  L1 cache only for wide 64-bit D=256 contexts to avoid spills and preserve wave occupancy.
- Per-token `key_scale`, `1 / (value_scale * 255.0)`, and exact `log2(value_scale)` are staged
  per 512-token (8-tile) half-chunk into 8 KB LDS (`smem`), preserving full occupancy across
  D=64/128/256 with peeled interior tiles and hardware-RNE `v_cvt_pk_u8_f32` softmax packing
  over pre-shifted scores whenever `safe_softmax` is disabled (`window_mode in {"none", "causal"}`
  without LSE).
- `gfx1201` has live hardware coverage on RX 9070 XT; `gfx1200` has offline compile
  coverage only.
"""

# Gluon device types and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportAttributeAccessIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd.isa import (
    f32_hi,
    f32_lo,
    hoist_neg_bias,
    init_acc8_pinned,
    swizzle_xor16_f32,
    wait_dscnt0,
)
from piper_kernels.attention._kernels.piper._amd.tile_ops import (
    GL_SCALE_2P26,
    ID_SHARED,
    compute_output_row_scale,
    load_q_regs,
    pv_single_tile64,
    qk_scale_tile64,
    softmax_pack_tile64,
    stage_scale_slot_lds,
    store_acc8_bank,
)

from ...kernels import TILES_PER_CHUNK

_GL_TILES_PER_CHUNK = gl.constexpr(TILES_PER_CHUNK)
_SMEM_MULT_OFF = gl.constexpr(2048)
_SMEM_LOG_OFF = gl.constexpr(4096)


@gluon.jit
def _qk_fp32_center_bias_1d(
    q_u32_ptr, q_row_u32, key_center_ptr, q_scale, half, head_dim: gl.constexpr
):
    """Compute per-chunk ``(Q_int8 * q_scale) @ key_center`` split across both half-waves."""
    half_words: gl.constexpr = head_dim // 8
    d_word_start = half * half_words
    acc = gl.zeros(q_scale.shape, gl.float32, q_scale.type.layout)
    for idx in range(half_words):
        d_word = d_word_start + idx
        word32 = gl.load(q_u32_ptr + q_row_u32 + d_word)
        d_base = d_word * 4
        for byte in gl.static_range(4):
            q_val = (word32 >> (byte * 8)).to(gl.int8).to(gl.float32) * q_scale
            acc = gl.fma(q_val, gl.load(key_center_ptr + d_base + byte), acc)
    return acc + swizzle_xor16_f32(acc)


_FMAC_ACC8_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_fma_f32 v{16 + idx * 8 + i}, $24, ${16 + i}, v{16 + idx * 8 + i};" for i in range(8)
        )
        for idx in range(16)
    )
)
_FMAC_ACC8_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{16 + idx * 8 + i}}}" for i in range(8))
        + ",0,1,2,3,4,5,6,7,v,v,v,v,v,v,v,v,v"
        for idx in range(16)
    )
)


@gluon.jit
def _fmac_acc8_pinned(acc8, vm8, weight, idx: gl.constexpr):
    """Add ``weight * vm8[0..7]`` in-place into pinned accumulator bank ``v[16 + idx*8 : +8]``."""
    return gl.inline_asm_elementwise(
        _FMAC_ACC8_ASM[idx],
        _FMAC_ACC8_CON[idx],
        acc8 + vm8 + (weight,),
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _fold_value_mean_all(
    vm_u64_ptr, half, chunk_denom, accs, head_dim: gl.constexpr, safe_softmax: gl.constexpr
):
    """Fold one V1024 chunk's FP32 ``value_mean`` into all active pinned accumulator banks."""
    vm_weight = (
        gl.where(chunk_denom > 0.0, chunk_denom * 255.0, 0.0)
        if safe_softmax
        else (chunk_denom * 255.0)
    )
    out = ()
    for idx in gl.static_range(head_dim // 16):
        base = vm_u64_ptr + idx * 8 + half * 4
        vm8 = ()
        for w in gl.static_range(4):
            u64 = gl.load(base + w)
            vm8 += (f32_lo(u64), f32_hi(u64))
        out += (_fmac_acc8_pinned(accs[idx], vm8, vm_weight, idx),)
    return out


@gluon.jit
def _finalize_and_store_output(
    output_ptr,
    lse_ptr,
    sinks_ptr,
    batch,
    head,
    output_row,
    query_rows,
    half,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_s,
    sm_state,
    accs,
    head_dim: gl.constexpr,
    safe_softmax: gl.constexpr,
    store_lse: gl.constexpr,
    has_sink: gl.constexpr,
    aligned_output: gl.constexpr,
):
    """Fold optional sink + LSE, divide pinned accumulators, and store output."""
    running_max, running_bias, denominator, _chunk_denom = sm_state
    row_ok = output_row < query_rows
    row_scale, lse = compute_output_row_scale(
        running_max,
        running_bias,
        denominator,
        sinks_ptr,
        head,
        stride_s,
        safe_softmax,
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
        output_ptr + batch * stride_ob + head * stride_oh + output_row.to(gl.int64) * stride_om
    )
    for idx in gl.static_range(head_dim // 16):
        store_acc8_bank(out_row_ptr, accs[idx], row_scale, half, row_ok, idx, aligned_output)


@gluon.jit
def _dense_tile_step(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    value_base_ptr,
    smem_addr,
    q_scale_qk,
    k_bias,
    tile,
    local_tile,
    lane16,
    half,
    k_lo_row,
    k_hi_row,
    sm_state,
    accs,
    s_neg_bias,
    is_boundary,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Run QK WMMA, hidden-LDS shifted softmax + packing, and pinned-VOPD PV for one K64 tile."""
    running_max, running_bias, denominator, chunk_denom = sm_state
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)
    tile_lds_base = smem_addr + local_tile * 256 + half * 32

    if boundary_mode != "none":
        tile_k_base = tile.to(offset_type) * 64 + (half * 8).to(offset_type)
        rel_lo = k_lo_row - tile_k_base
        rel_hi = k_hi_row - tile_k_base
    else:
        rel_lo = k_lo_row
        rel_hi = k_hi_row

    score_groups, block_max = qk_scale_tile64(
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, tile_lds_base, q_scale_qk, s_neg_bias,
        tile, lane16, half, rel_lo, rel_hi, is_boundary, _SMEM_LOG_OFF, head_dim,
        wide_context_offsets, q_in_reg, qk_biased, has_left, safe_softmax, boundary_mode,
        fused_q_scale,
    )  # fmt: skip

    next_max, next_bias, old_weight, current_weight, has_block, total, ps_packed = (
        softmax_pack_tile64(
            score_groups,
            block_max,
            k_bias,
            running_max,
            running_bias,
            tile_lds_base,
            _SMEM_MULT_OFF,
            safe_softmax,
            boundary_mode,
            stage_all_groups=True,
        )
    )
    row_sum = (
        gl.where(has_block, total * current_weight, 0.0)
        if safe_softmax
        else (total * current_weight)
    )
    denominator = gl.fma(denominator, old_weight, row_sum)
    chunk_denom = gl.fma(chunk_denom, old_weight, row_sum)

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
    return (next_max, next_bias, denominator, chunk_denom), new_accs


@gluon.jit(
    do_not_specialize=[
        "query_start",
        "query_rows",
        "global_query_start",
        "key_length",
        "query_storage",
        "key_storage",
        "heads",
        "key_chunks",
        "stride_ob",
        "stride_oh",
        "stride_om",
        "stride_lb",
        "stride_lh",
        "stride_lm",
        "stride_s",
        "window_left",
        "window_right",
    ]
)
def piper_attention_amd_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    multiplier_ptr,
    value_mean_ptr,
    output_ptr,
    query_start,
    query_rows,
    global_query_start,
    key_length,
    query_storage,
    key_storage,
    heads,
    key_chunks,
    stride_ob,
    stride_oh,
    stride_om,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    wide_query_offsets: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    lse_ptr=None,
    stride_lb=0,
    stride_lh=0,
    stride_lm=1,
    store_lse: gl.constexpr = False,
    window_left=-1,
    window_right=-1,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
    aligned_output: gl.constexpr = False,
):
    """Fused UINT8-P/INT8-V RDNA4 online attention with per-token Q/K scales and D=64/128/256."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    peel_boundary: gl.constexpr = not safe_softmax
    q_in_reg: gl.constexpr = (head_dim <= 128) or (
        (not wide_query_offsets) and (not wide_context_offsets)
    )
    qk_biased: gl.constexpr = head_dim <= 128
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    q_off_type: gl.constexpr = gl.int64 if wide_query_offsets else gl.int32

    head = gl.program_id(1).to(gl.int64)
    batch = gl.program_id(2).to(gl.int64)
    batch_head = batch * heads + head
    kv_batch_head = batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    # Launch causal query blocks longest-prefix-first to prevent tail-wave imbalance.
    query_block = (
        (gl.num_programs(0) - 1 - gl.program_id(0)) if is_causal_mode else gl.program_id(0)
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    tid = gl.arange(0, 128, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    q_row_local = warp_id * 16 + lane16

    query_base_ptr = query_ptr + batch_head * query_storage * head_dim
    q_row_stored = (
        query_start.to(q_off_type) + query_block.to(q_off_type) * 64 + q_row_local.to(q_off_type)
    )
    q_scale = gl.load(query_scale_ptr + batch_head * query_storage + q_row_stored.to(gl.int64))
    q_scale_qk = (q_scale * GL_SCALE_2P26) if qk_biased else q_scale

    q_u64_ptr = query_base_ptr.to(gl.pointer_type(gl.uint64))
    q_row_u64 = q_row_stored * (head_dim // 8) + (half * 2).to(q_off_type)
    q_regs = (
        load_q_regs(q_u64_ptr, q_row_u64, head_dim)
        if q_in_reg
        else (gl.zeros([128], gl.uint64, layout),)
    )

    s_neg_bias = hoist_neg_bias()

    # Pinned FP32 accumulators in v[16:47] (D=64), v[16:79] (D=128), v[16:143] (D=256).
    accs = ()
    for idx in gl.static_range(head_dim // 16):
        accs += (init_acc8_pinned(idx, tid),)

    zero_f32 = gl.zeros([128], gl.float32, layout)
    sm_state = (gl.full([128], -float("inf"), gl.float32, layout), zero_f32, zero_f32, zero_f32)

    first_tile = 0
    tile_count = gl.cdiv(key_length, 64)
    full_tile_end = key_length // 64
    first_causal_tile = 0
    boundary_tile_lo = 0
    boundary_tile_hi = tile_count
    key_len_i64 = key_length.to(gl.int64)
    k_lo_row = gl.zeros([128], offset_type, layout)
    k_hi_row = gl.full([128], 0, offset_type, layout) + (key_len_i64 - 1).to(offset_type)

    if is_causal_mode:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * 64
        global_query_row = global_row_start + q_row_local.to(gl.int64)
        k_hi_row = gl.minimum(key_len_i64 - 1, global_query_row).to(offset_type)
        first_causal_tile = (gl.maximum(global_row_start, 0) // 64).to(gl.int32)
        causal_end = gl.maximum(global_row_start + 64, 0)
        tile_count = gl.minimum(tile_count, gl.cdiv(causal_end, 64).to(gl.int32))
        if peel_boundary:
            full_tile_end = gl.minimum(full_tile_end, first_causal_tile)
    elif is_windowed_mode:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * 64
        global_query_row = global_row_start + q_row_local.to(gl.int64)
        eff_wl = gl.minimum(
            window_left.to(gl.int64),
            gl.maximum(0, global_query_start.to(gl.int64) + query_rows.to(gl.int64)),
        )
        eff_wr = gl.minimum(window_right.to(gl.int64), key_len_i64 + query_rows.to(gl.int64))
        if window_left >= 0:
            k_lo_row = gl.minimum(key_len_i64, gl.maximum(0, global_query_row - eff_wl)).to(
                offset_type
            )
        if window_right >= 0:
            k_hi_row = gl.minimum(key_len_i64 - 1, global_query_row + eff_wr).to(offset_type)
        global_row_end = (
            gl.minimum(
                global_row_start + 64,
                global_query_start.to(gl.int64) + query_rows.to(gl.int64),
            )
            - 1
        )
        vis_k_start = (
            gl.maximum(0, global_row_start - eff_wl)
            if window_left >= 0
            else gl.zeros((), dtype=gl.int64)
        )
        vis_k_end = (
            gl.minimum(key_len_i64, global_row_end + eff_wr + 1)
            if window_right >= 0
            else key_len_i64
        )
        if vis_k_start >= vis_k_end:
            first_tile = 0
            tile_count = 0
        else:
            first_tile = (vis_k_start // 64).to(gl.int32)
            tile_count = gl.minimum(tile_count, gl.cdiv(vis_k_end, 64).to(gl.int32))
        boundary_tile_lo = (
            gl.cdiv(gl.maximum(0, global_row_end - eff_wl), 64).to(gl.int32)
            if window_left >= 0
            else 0
        )
        boundary_tile_hi = (
            gl.minimum(tile_count, ((global_row_start + eff_wr) // 64).to(gl.int32))
            if window_right >= 0
            else tile_count
        )

    key_base_ptr = key_ptr + kv_batch_head * key_storage * head_dim
    value_base_ptr = value_ptr + kv_batch_head * key_storage * head_dim
    key_scale_base_ptr = key_scale_ptr + kv_batch_head * key_storage
    multiplier_base_ptr = multiplier_ptr + kv_batch_head * key_storage

    # 8 KB LDS (single power-of-2 buffer staged per 512-token / 8-tile half-chunk):
    # [0..511]=key_scale, [512..1023]=v_mult, [1024..1535]=log2(v_scale).
    smem = gl.allocate_shared_memory(gl.uint32, [2048], ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)

    first_chunk = first_tile // _GL_TILES_PER_CHUNK
    chunk_count = gl.cdiv(tile_count, _GL_TILES_PER_CHUNK)
    for chunk in range(first_chunk, chunk_count):
        k_bias = _qk_fp32_center_bias_1d(
            query_base_ptr.to(gl.pointer_type(gl.uint32)),
            q_row_stored * (head_dim // 4),
            key_center_ptr + (kv_batch_head * key_chunks + chunk) * head_dim,
            q_scale,
            half,
            head_dim,
        )
        sm_state = (sm_state[0], sm_state[1], sm_state[2], zero_f32)
        chunk_tile_base = chunk * _GL_TILES_PER_CHUNK
        tile_start = gl.maximum(chunk_tile_base, first_tile)
        tile_stop = gl.minimum(chunk_tile_base + _GL_TILES_PER_CHUNK, tile_count)
        sub_start = (tile_start - chunk_tile_base) // 8
        sub_stop = gl.cdiv(tile_stop - chunk_tile_base, 8)
        st_addr = smem_addr + tid * 4
        for sub in range(sub_start, sub_stop):
            sub_tile_base = chunk_tile_base + sub * 8
            sub_tok_base = sub_tile_base.to(offset_type) * 64
            for step in gl.static_range(4):
                tok_off = sub_tok_base + (step * 128 + tid).to(offset_type)
                stage_scale_slot_lds(
                    key_scale_base_ptr,
                    multiplier_base_ptr,
                    tok_off,
                    st_addr,
                    step * 512,
                    _SMEM_LOG_OFF + step * 512,
                    _SMEM_MULT_OFF + step * 512,
                    mask=tok_off < key_storage,
                )
            wait_dscnt0()
            gl.barrier()

            sub_t_start = gl.maximum(sub_tile_base, tile_start)
            sub_t_stop = gl.minimum(sub_tile_base + 8, tile_stop)
            if peel_boundary:
                interior_stop = gl.maximum(sub_t_start, gl.minimum(sub_t_stop, full_tile_end))
                for tile in range(sub_t_start, interior_stop):
                    sm_state, accs = _dense_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr,
                        smem_addr, q_scale_qk, k_bias, tile, tile - sub_tile_base,
                        lane16, half, k_lo_row, k_hi_row, sm_state, accs,
                        s_neg_bias, False,
                        head_dim, wide_context_offsets, q_in_reg, qk_biased, False,
                        safe_softmax, "none",
                    )  # fmt: skip
                for tile in range(interior_stop, sub_t_stop):
                    sm_state, accs = _dense_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr,
                        smem_addr, q_scale_qk, k_bias, tile, tile - sub_tile_base,
                        lane16, half, k_lo_row, k_hi_row, sm_state, accs,
                        s_neg_bias, True,
                        head_dim, wide_context_offsets, q_in_reg, qk_biased, False,
                        safe_softmax, "always",
                    )  # fmt: skip
            else:
                for tile in range(sub_t_start, sub_t_stop):
                    is_boundary = (tile + 1) * 64 > key_length
                    if is_causal_mode:
                        is_boundary = is_boundary | (tile >= first_causal_tile)
                    elif is_windowed_mode:
                        is_boundary = (
                            is_boundary | (tile < boundary_tile_lo) | (tile >= boundary_tile_hi)
                        )
                    sm_state, accs = _dense_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr,
                        smem_addr, q_scale_qk, k_bias, tile, tile - sub_tile_base,
                        lane16, half, k_lo_row, k_hi_row, sm_state, accs,
                        s_neg_bias, is_boundary,
                        head_dim, wide_context_offsets, q_in_reg, qk_biased, is_windowed_mode,
                        safe_softmax, "dynamic",
                    )  # fmt: skip
            gl.barrier()

        vm_u64_ptr = (value_mean_ptr + (kv_batch_head * key_chunks + chunk) * head_dim).to(
            gl.pointer_type(gl.uint64)
        )
        accs = _fold_value_mean_all(vm_u64_ptr, half, sm_state[3], accs, head_dim, safe_softmax)

    output_row = (
        query_block.to(gl.int64) * 64 + q_row_local.to(gl.int64)
        if wide_query_offsets
        else query_block * 64 + q_row_local
    )
    _finalize_and_store_output(
        output_ptr, lse_ptr, sinks_ptr, batch, head, output_row, query_rows, half,
        stride_ob, stride_oh, stride_om, stride_lb, stride_lh, stride_lm, stride_s,
        sm_state, accs, head_dim, safe_softmax, store_lse, has_sink, aligned_output,
    )  # fmt: skip


__all__ = ["piper_attention_amd_kernel"]

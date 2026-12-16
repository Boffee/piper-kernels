"""Pure NVIDIA SM80+/SM12x double-buffered ``cp.async`` direct-MMA dense Piper Attention kernel.

Architecture and codegen behavior:
- Works uniformly across Ampere (SM80/SM86), Ada (SM89), and Blackwell (SM120/SM121)
  for ``head_dim in {64, 128, 256}`` and ``block_m in {64, 128}`` (4 or 8 warps) within
  the 99 KiB shared-memory budget (including ``D=256, block_m=128`` at 97 KiB).
- Issues 16B ``cp.async.cg`` copies for K64-padded INT8 K, explicit 5-D tile-packed
  ``[D, 64]`` INT8 V (64B/128B XOR swizzles), and 512 B per-stage FP32 metadata
  (``key_scale`` and ``multiplier``), overlapping global loads against Tensor Core QK
  (``s8.s8``) and PV (``u8.s8``) MMAs with zero synchronous metadata stalls.
- Peels interior tiles for ``window_mode in {"none", "causal"}`` with fused ``q_scale``
  FFMA softmax and zero boundary masks on interior tiles.
"""

# Gluon JIT kernels use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._nvidia.isa import shared_address

from ...kernels import TILES_PER_CHUNK
from ._tile_helpers import (
    ID_SHARED,
    META_KS_OFF,
    META_MULT_OFF,
    META_STAGE_BYTES,
    compute_chunk_k_bias,
    compute_window_bounds,
    fold_value_mean_chunk,
    kv_ldm_offsets,
    load_q_tile,
    run_dense_tile_step,
    store_epilogue,
)

_GL_TILES_PER_CHUNK = gl.constexpr(TILES_PER_CHUNK)


@gluon.jit
def _cp_async_cg_16(smem_addr, gmem_ptr):
    """Issue a 16-byte L2-cached asynchronous global->shared copy (``cp.async.cg``)."""
    gl.inline_asm(
        "cp.async.cg.shared.global [$0], [$1], 16;",
        ("r", "l"),
        [smem_addr, gmem_ptr],
        (),
        is_pure=False,
    )


@gluon.jit
def _cp_async_cg_16_if(smem_addr, gmem_ptr, pred):
    """Issue a predicated 16-byte L2-cached asynchronous global->shared copy."""
    gl.inline_asm(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p cp.async.cg.shared.global [$0], [$1], 16; }",
        ("r", "l", "r"),
        [smem_addr, gmem_ptr, pred.to(gl.int32)],
        (),
        is_pure=False,
    )


@gluon.jit
def _cp_async_commit():
    """Commit prior ``cp.async`` instructions into one wait group."""
    gl.inline_asm("cp.async.commit_group;", (), [], (), is_pure=False)


@gluon.jit
def _cp_async_wait(pending: gl.constexpr):
    """Wait until at most ``pending`` ``cp.async`` commit groups remain in flight."""
    gl.inline_asm(f"cp.async.wait_group {pending};", (), [], (), is_pure=False)


@gluon.jit
def _cp_async_kv_tile(
    key_ptr,
    value_ptr,
    key_scale_ptr,
    multiplier_ptr,
    kv_batch_head,
    key_storage,
    k_slot_addr,
    v_slot_addr,
    meta_slot_addr,
    tile,
    tid,
    zero_mask,
    threads: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Issue 16B ``cp.async.cg`` for K, tile-packed V, and per-token K/V scale metadata."""
    # Anchor tid to tile so LLVM LICM cannot hoist swizzled copy offsets across QK/Softmax/PV.
    tid_c = tid ^ (tile & zero_mask)
    kv_tok_base = kv_batch_head * key_storage.to(gl.int64)
    tile64 = tile.to(gl.int64)
    k_tile_ptr = key_ptr + (kv_tok_base + tile64 * 64) * head_dim
    v_tile_ptr = value_ptr + (kv_tok_base + tile64 * 64) * head_dim

    # K copy: 64B swizzle for D=64, 128B swizzle for D=128 and each half of D=256.
    if head_dim == 64:
        for s in range(256 // threads):
            idx = s * threads + tid_c
            row = idx >> 2
            c = idx & 3
            _cp_async_cg_16(
                k_slot_addr + row * 64 + (c ^ ((row >> 1) & 3)) * 16,
                k_tile_ptr + (idx * 16).to(gl.int64),
            )
    else:
        for s in range(512 // threads):
            idx = s * threads + tid_c
            row = idx >> 3
            c = idx & 7
            sw_off = row * 128 + (c ^ (row & 7)) * 16
            g_off = (row * head_dim + c * 16).to(gl.int64)
            _cp_async_cg_16(k_slot_addr + sw_off, k_tile_ptr + g_off)
            if head_dim == 256:
                _cp_async_cg_16(k_slot_addr + 8192 + sw_off, k_tile_ptr + g_off + 128)

    # V copy: 5-D tile-packed [D, 64] -> 64B swizzle for all head dimensions.
    for s in range((head_dim * 4) // threads):
        idx = s * threads + tid_c
        d = idx >> 2
        c = idx & 3
        _cp_async_cg_16(
            v_slot_addr + d * 64 + (c ^ ((d >> 1) & 3)) * 16,
            v_tile_ptr + (idx * 16).to(gl.int64),
        )

    # Async copy 64 FP32 key_scales (lanes 0..15) and 64 FP32 multipliers (lanes 16..31).
    lane32 = tid_c & 31
    is_mult = lane32 >= 16
    vec_idx = lane32 & 15
    tok_base = kv_tok_base + tile64 * 64 + (vec_idx * 4).to(gl.int64)
    g_meta = gl.where(is_mult, multiplier_ptr + tok_base, key_scale_ptr + tok_base)
    s_meta = meta_slot_addr + gl.where(is_mult, META_MULT_OFF, META_KS_OFF) + vec_idx * 16
    _cp_async_cg_16_if(s_meta, g_meta, tid_c < 32)


@gluon.jit
def _step_double_buffered_tile(
    key_ptr,
    value_ptr,
    key_scale_ptr,
    multiplier_ptr,
    kv_batch_head,
    key_storage,
    kv_addr,
    meta_base,
    q_frags,
    q_ldm_addr,
    q_scales,
    k_off0,
    v_off,
    k_bias0,
    k_bias1,
    tile,
    tile_count,
    tid,
    tid4,
    zero_i32,
    zero_mask,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    is_boundary,
    sm_state,
    accs,
    threads: gl.constexpr,
    head_dim: gl.constexpr,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Prefetch tile+1 into alternate SMEM slot, wait for tile, and execute QK/Softmax/PV."""
    tile_bytes: gl.constexpr = 64 * head_dim
    stage_bytes: gl.constexpr = 2 * tile_bytes
    cur_slot = tile & 1
    pf_tile = tile + 1
    if pf_tile < tile_count:
        pf_slot = cur_slot ^ 1
        k_pf = kv_addr + pf_slot * stage_bytes
        _cp_async_kv_tile(
            key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
            kv_batch_head, key_storage,
            k_pf, k_pf + tile_bytes, meta_base + pf_slot * META_STAGE_BYTES,
            pf_tile, tid, zero_mask, threads, head_dim,
        )  # fmt: skip
    _cp_async_commit()
    _cp_async_wait(1)
    gl.barrier()

    cur_kv = kv_addr + cur_slot * stage_bytes
    meta_addr = meta_base + cur_slot * META_STAGE_BYTES
    sm_state, accs = run_dense_tile_step(
        q_frags, q_ldm_addr, q_scales, cur_kv, cur_kv + tile_bytes,
        k_off0, v_off, meta_addr, k_bias0, k_bias1, tile, tid4, zero_i32, zero_mask,
        k_lo0, k_hi0, k_lo1, k_hi1, is_boundary, sm_state, accs,
        head_dim, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    gl.barrier()
    return sm_state, accs


@gluon.jit(
    do_not_specialize=[
        "query_rows",
        "key_length",
        "query_storage",
        "key_storage",
        "heads",
        "key_chunks",
        "query_start",
        "global_query_start",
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
def piper_attention_nvidia_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    multiplier_ptr,
    value_mean_ptr,
    output_ptr,
    query_rows,
    key_length,
    query_storage,
    key_storage,
    heads,
    key_chunks,
    query_start,
    global_query_start,
    stride_ob,
    stride_oh,
    stride_om,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    block_m: gl.constexpr,
    aligned_output: gl.constexpr,
    lse_ptr=None,
    stride_lb=0,
    stride_lh=0,
    stride_lm=1,
    window_left=-1,
    window_right=-1,
    store_lse: gl.constexpr = False,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
):
    """Fused direct-MMA UINT8-P/INT8-V online attention with 2-stage ``cp.async``."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    peel_boundary: gl.constexpr = not safe_softmax
    n_warps: gl.constexpr = block_m // 16
    threads: gl.constexpr = n_warps * 32
    tile_bytes: gl.constexpr = 64 * head_dim
    stage_bytes: gl.constexpr = 2 * tile_bytes

    query_block = (
        (gl.num_programs(0) - 1 - gl.program_id(0)) if is_causal_mode else gl.program_id(0)
    )
    head = gl.program_id(1)
    batch = gl.program_id(2)
    batch_head = (batch * heads + head).to(gl.int64)
    kv_batch_head = (
        batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    ).to(gl.int64)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [n_warps], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    m_warp = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3
    zero_i32 = gl.zeros([threads], gl.int32, layout)
    zero_f32 = gl.zeros([threads], gl.float32, layout)
    neg_inf = gl.full([threads], -float("inf"), gl.float32, layout)

    # Double-buffered power-of-2 shared memory: KV stages, 512B metadata slots, Q SMEM for D=256.
    kv_smem = gl.allocate_shared_memory(gl.uint32, [2 * (stage_bytes // 4)], ID_SHARED)
    meta_smem = gl.allocate_shared_memory(gl.uint32, [2 * (META_STAGE_BYTES // 4)], ID_SHARED)
    aux_smem = gl.allocate_shared_memory(
        gl.uint32, [n_warps * 1024 if head_dim == 256 else 4], ID_SHARED
    )
    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    aux_addr = shared_address(aux_smem)

    q_scales, q_frags, q_ldm_addr = load_q_tile(
        query_ptr, query_scale_ptr, aux_addr, batch_head, query_start, query_storage,
        query_block, m_warp, lane, gid, tid4, zero_i32, block_m, head_dim,
    )  # fmt: skip

    first_tile, tile_count, boundary_lo, boundary_hi, k_lo0, k_hi0, k_lo1, k_hi1 = (
        compute_window_bounds(
            query_block, global_query_start, query_rows, key_length,
            window_left, window_right, m_warp, gid, tid4, zero_i32, block_m, window_mode,
        )
    )  # fmt: skip

    k_off0, v_off = kv_ldm_offsets(lane, head_dim)
    zero_mask = gl.where(query_rows < 0, 1, 0).to(gl.int32)

    z16 = (zero_f32,) * 16
    accs = (z16,) * (head_dim // 32)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32, zero_f32, zero_f32, zero_f32, zero_f32)

    if first_tile < tile_count:
        # Prefetch first_tile into slot (first_tile & 1) before entering the chunk/tile loop.
        init_slot = first_tile & 1
        k_init = kv_addr + init_slot * stage_bytes
        _cp_async_kv_tile(
            key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
            kv_batch_head, key_storage,
            k_init, k_init + tile_bytes, meta_base + init_slot * META_STAGE_BYTES,
            first_tile, tid, zero_mask, threads, head_dim,
        )  # fmt: skip
        _cp_async_commit()

        first_chunk = first_tile // _GL_TILES_PER_CHUNK
        chunk_count = gl.cdiv(tile_count, _GL_TILES_PER_CHUNK)
        for chunk in range(first_chunk, chunk_count):
            kc_base = key_center_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
            k_bias0, k_bias1 = compute_chunk_k_bias(
                q_frags, q_ldm_addr, q_scales, kc_base, chunk, tid4, zero_f32, head_dim
            )
            sm_state = (
                sm_state[0], sm_state[1], sm_state[2], sm_state[3],
                sm_state[4], sm_state[5], zero_f32, zero_f32,
            )  # fmt: skip
            chunk_tile_base = chunk * _GL_TILES_PER_CHUNK
            t_start = gl.maximum(chunk_tile_base, first_tile)
            t_stop = gl.minimum(chunk_tile_base + _GL_TILES_PER_CHUNK, tile_count)

            if peel_boundary:
                interior_stop = gl.maximum(t_start, gl.minimum(t_stop, boundary_hi))
                for tile in range(t_start, interior_stop):
                    sm_state, accs = _step_double_buffered_tile(
                        key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
                        kv_batch_head, key_storage, kv_addr, meta_base,
                        q_frags, q_ldm_addr, q_scales, k_off0, v_off, k_bias0, k_bias1,
                        tile, tile_count, tid, tid4, zero_i32, zero_mask,
                        k_lo0, k_hi0, k_lo1, k_hi1, False, sm_state, accs,
                        threads, head_dim, "none", False, safe_softmax,
                    )  # fmt: skip
                for tile in range(interior_stop, t_stop):
                    sm_state, accs = _step_double_buffered_tile(
                        key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
                        kv_batch_head, key_storage, kv_addr, meta_base,
                        q_frags, q_ldm_addr, q_scales, k_off0, v_off, k_bias0, k_bias1,
                        tile, tile_count, tid, tid4, zero_i32, zero_mask,
                        k_lo0, k_hi0, k_lo1, k_hi1, True, sm_state, accs,
                        threads, head_dim, "always", False, safe_softmax,
                    )  # fmt: skip
            else:
                for tile in range(t_start, t_stop):
                    is_boundary = (
                        ((tile + 1) * 64 > key_length)
                        | (tile < boundary_lo)
                        | (tile >= boundary_hi)
                    )
                    sm_state, accs = _step_double_buffered_tile(
                        key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
                        kv_batch_head, key_storage, kv_addr, meta_base,
                        q_frags, q_ldm_addr, q_scales, k_off0, v_off, k_bias0, k_bias1,
                        tile, tile_count, tid, tid4, zero_i32, zero_mask,
                        k_lo0, k_hi0, k_lo1, k_hi1, is_boundary, sm_state, accs,
                        threads, head_dim, "dynamic", is_windowed_mode, safe_softmax,
                    )  # fmt: skip

            vm_base = value_mean_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
            accs = fold_value_mean_chunk(
                accs, vm_base, chunk, sm_state[6], sm_state[7], tid4, head_dim, safe_softmax
            )
        _cp_async_wait(0)

    # Keep aux_smem live across the tile loop so Triton allocates disjoint SMEM offsets.
    if head_dim == 256:
        gl.inline_asm("", ("r", "r", "r"), [kv_smem, meta_smem, aux_smem], (), is_pure=False)

    store_epilogue(
        output_ptr, lse_ptr, sinks_ptr, accs, sm_state, query_rows,
        stride_ob, stride_oh, stride_om, stride_lb, stride_lh, stride_lm, stride_s,
        block_m, head_dim, window_mode, aligned_output, safe_softmax, store_lse, has_sink,
    )  # fmt: skip


__all__ = ["piper_attention_nvidia_kernel"]

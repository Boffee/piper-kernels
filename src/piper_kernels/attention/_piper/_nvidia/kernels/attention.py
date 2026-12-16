"""Pure NVIDIA SM80+ multi-stage ``cp.async`` direct-MMA Gluon kernel for dense Piper Attention.

Architecture:
- Supports ``D in {64, 128, 256}``, ``block_m in {64, 128}`` (4 or 8 warps),
  and ``num_stages in {2, 3}`` across SM80, SM86, SM89, SM120, and SM121.
- Uses direct ``mma.sync.aligned.m16n8k32`` (``s8.s8`` for QK, ``u8.s8`` for PV)
  with in-place tied FP32 accumulator updates (``acc4_update_inplace``) and zero
  LLVM patch hooks.
- Unified contracts: per-token FP32 Q/K scales, explicit 5-D tile-packed V
  ``[B, H_kv, T, D, 64]``, K1024/V1024 per-chunk centering, exact per-token
  ``log2(value_scale)`` shifted softmax, sliding window, attention sinks, and LSE.
- ``K`` and ``V`` tiles are staged into bank-conflict-free 64B/128B XOR-swizzled
  SMEM via unpredicated 16-byte ``cp.async.cg`` copies matching ``ldmatrix.x4``.
- For ``D == 256``, dims ``0..127`` of Q stay in registers while dims ``128..255``
  are staged once into warp-private 2 KB/warp SMEM (hybrid Q) to stay zero-spill
  within the 99 KB SMEM budget.
"""

# Gluon JIT kernels use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._nvidia.isa import (
    cp_async_cg_16,
    cp_async_commit,
    cp_async_wait,
    shared_address,
)

from ...kernels import TILES_PER_CHUNK
from ._tile_helpers import (
    ID_SHARED,
    META_STAGE_BYTES,
    compute_chunk_k_bias,
    compute_cta_tile_range,
    compute_lane_window_bounds,
    fold_value_mean_chunk,
    kv_ldm_offsets,
    load_q_tile,
    run_dense_tile_step,
    stage_tile_meta,
    store_epilogue,
)

_GL_TILES_PER_CHUNK = gl.constexpr(TILES_PER_CHUNK)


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
    key_length,
    tid,
    zero_mask,
    threads: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Issue unpredicated 16B ``cp.async.cg`` for K/V and stage per-token metadata."""
    # Anchor tid to tile so LLVM LICM cannot hoist swizzled copy offsets across QK/Softmax/PV.
    tid_c = tid ^ (tile & zero_mask)
    kv_tok_base = kv_batch_head * key_storage.to(gl.int64)
    tile64 = tile.to(gl.int64)
    k_tile_ptr = key_ptr + (kv_tok_base + tile64 * 64) * head_dim
    v_tile_ptr = value_ptr + (kv_tok_base + tile64 * 64) * head_dim
    key_scale_base = key_scale_ptr + kv_tok_base
    multiplier_base = multiplier_ptr + kv_tok_base

    # K copy: 64B swizzle for D=64, 128B swizzle for D=128 and each half of D=256.
    if head_dim == 64:
        n_k_steps: gl.constexpr = 256 // threads
        for s in range(n_k_steps):
            idx = s * threads + tid_c
            row = idx >> 2
            c = idx & 3
            smem = k_slot_addr + row * 64 + (c ^ ((row >> 1) & 3)) * 16
            cp_async_cg_16(smem, k_tile_ptr + (idx * 16).to(gl.int64))
    elif head_dim == 128:
        n_k_steps: gl.constexpr = 512 // threads
        for s in range(n_k_steps):
            idx = s * threads + tid_c
            row = idx >> 3
            c = idx & 7
            smem = k_slot_addr + row * 128 + (c ^ (row & 7)) * 16
            cp_async_cg_16(smem, k_tile_ptr + (idx * 16).to(gl.int64))
    else:
        n_k_steps: gl.constexpr = 512 // threads
        for s in range(n_k_steps):
            idx = s * threads + tid_c
            row = idx >> 3
            c = idx & 7
            sw_off = row * 128 + (c ^ (row & 7)) * 16
            g_off = (row * 256 + c * 16).to(gl.int64)
            cp_async_cg_16(k_slot_addr + sw_off, k_tile_ptr + g_off)
            cp_async_cg_16(k_slot_addr + 8192 + sw_off, k_tile_ptr + g_off + 128)

    # V copy: 5-D tile-packed [D, 64] -> 64B swizzle for all head dimensions.
    n_v_steps: gl.constexpr = (head_dim * 4) // threads
    for s in range(n_v_steps):
        idx = s * threads + tid_c
        d = idx >> 2
        c = idx & 3
        smem = v_slot_addr + d * 64 + (c ^ ((d >> 1) & 3)) * 16
        cp_async_cg_16(smem, v_tile_ptr + (idx * 16).to(gl.int64))

    stage_tile_meta(meta_slot_addr, key_scale_base, multiplier_base, tile64 * 64, key_length, tid_c)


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
    n_stages: gl.constexpr,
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
    """Fused direct-MMA UINT8-P/INT8-V online attention with multi-stage ``cp.async``."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    q_all_smem: gl.constexpr = head_dim == 256
    n_warps: gl.constexpr = block_m // 16
    threads: gl.constexpr = n_warps * 32
    tile_bytes: gl.constexpr = 64 * head_dim
    stage_bytes: gl.constexpr = 2 * tile_bytes
    alloc_stages: gl.constexpr = 2 if n_stages == 2 else 4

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

    # Power-of-2 shared memory buffers: KV stages (K + V contiguous per stage), metadata, Q_hi.
    kv_smem = gl.allocate_shared_memory(gl.uint32, [alloc_stages * (stage_bytes // 4)], ID_SHARED)
    meta_smem = gl.allocate_shared_memory(
        gl.uint32, [alloc_stages * (META_STAGE_BYTES // 4)], ID_SHARED
    )
    aux_smem = gl.allocate_shared_memory(
        gl.uint32, [n_warps * 1024 if q_all_smem else 4], ID_SHARED
    )
    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    aux_addr = shared_address(aux_smem)

    q_scales, q_frags, q_ldm_addr = load_q_tile(
        query_ptr, query_scale_ptr, aux_addr, batch_head, query_start, query_storage,
        query_block, m_warp, lane, gid, tid4, zero_i32, block_m, head_dim, q_all_smem,
    )  # fmt: skip

    first_tile, tile_count, _full_tile_end, boundary_lo, boundary_hi = compute_cta_tile_range(
        query_block, global_query_start, query_rows, key_length,
        window_left, window_right, block_m, window_mode,
    )  # fmt: skip
    k_lo0, k_hi0, k_lo1, k_hi1 = compute_lane_window_bounds(
        query_block, global_query_start, query_rows, key_length,
        window_left, window_right, m_warp, gid, tid4, zero_i32, block_m, window_mode,
    )  # fmt: skip

    k_off0, v_off = kv_ldm_offsets(lane, head_dim)
    zero_mask = gl.where(query_rows < 0, 1, 0).to(gl.int32)

    z16 = (zero_f32,) * 16
    accs = (z16, z16) if head_dim == 64 else (z16, z16, z16, z16)
    accs_hi = (z16, z16, z16, z16) if head_dim == 256 else (z16,)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32, zero_f32, zero_f32, zero_f32, zero_f32)

    if first_tile < tile_count:
        # Prefetch initial (n_stages - 1) tiles before entering the chunk/tile loop.
        for pf in gl.static_range(n_stages - 1):
            pf_tile = first_tile + pf
            if pf_tile < tile_count:
                k_slot = kv_addr + pf * stage_bytes
                v_slot = k_slot + tile_bytes
                m_slot = meta_base + pf * META_STAGE_BYTES
                _cp_async_kv_tile(
                    key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
                    kv_batch_head, key_storage,
                    k_slot, v_slot, m_slot, pf_tile, key_length, tid, zero_mask,
                    threads, head_dim,
                )  # fmt: skip
            cp_async_commit()

        first_chunk = first_tile // _GL_TILES_PER_CHUNK
        chunk_count = gl.cdiv(tile_count, _GL_TILES_PER_CHUNK)
        for chunk in range(first_chunk, chunk_count):
            kc_base = key_center_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
            k_bias0, k_bias1 = compute_chunk_k_bias(
                q_frags, q_ldm_addr, q_scales, kc_base, chunk, tid4, zero_f32, head_dim,
                q_all_smem,
            )  # fmt: skip
            sm_state = (
                sm_state[0], sm_state[1], sm_state[2], sm_state[3],
                sm_state[4], sm_state[5], zero_f32, zero_f32,
            )  # fmt: skip
            chunk_tile_base = chunk * _GL_TILES_PER_CHUNK
            t_start = gl.maximum(chunk_tile_base, first_tile)
            t_stop = gl.minimum(chunk_tile_base + _GL_TILES_PER_CHUNK, tile_count)

            for tile in range(t_start, t_stop):
                it = tile - first_tile
                cur_slot = (it & 1) if n_stages == 2 else (it % n_stages)
                pf_it = it + (n_stages - 1)
                pf_tile = tile + (n_stages - 1)
                if pf_tile < tile_count:
                    pf_slot = (pf_it & 1) if n_stages == 2 else (pf_it % n_stages)
                    k_pf = kv_addr + pf_slot * stage_bytes
                    v_pf = k_pf + tile_bytes
                    m_pf = meta_base + pf_slot * META_STAGE_BYTES
                    _cp_async_kv_tile(
                        key_ptr, value_ptr, key_scale_ptr, multiplier_ptr,
                        kv_batch_head, key_storage,
                        k_pf, v_pf, m_pf, pf_tile, key_length, tid, zero_mask,
                        threads, head_dim,
                    )  # fmt: skip
                cp_async_commit()
                cp_async_wait(n_stages - 1)
                gl.barrier()

                cur_kv = kv_addr + cur_slot * stage_bytes
                meta_addr = meta_base + cur_slot * META_STAGE_BYTES

                is_boundary = (tile + 1) * 64 > key_length
                if is_causal_mode:
                    is_boundary = is_boundary | (tile >= boundary_hi)
                elif is_windowed_mode:
                    is_boundary = is_boundary | (tile < boundary_lo) | (tile >= boundary_hi)

                sm_state, accs, accs_hi = run_dense_tile_step(
                    q_frags, q_ldm_addr, q_scales, cur_kv, cur_kv + tile_bytes,
                    k_off0, v_off, meta_addr,
                    k_bias0, k_bias1, tile, tid4, zero_i32, zero_mask,
                    k_lo0, k_hi0, k_lo1, k_hi1, is_boundary, sm_state, accs, accs_hi,
                    head_dim, "dynamic", is_windowed_mode, safe_softmax, q_all_smem,
                )  # fmt: skip
                gl.barrier()

            vm_base = value_mean_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
            accs, accs_hi = fold_value_mean_chunk(
                accs, accs_hi, vm_base, chunk, sm_state[6], sm_state[7],
                tid4, head_dim, safe_softmax,
            )  # fmt: skip
        cp_async_wait(0)

    # Keep aux_smem live across the tile loop so Triton allocates disjoint SMEM offsets.
    if q_all_smem:
        gl.inline_asm("", ("r", "r", "r"), [kv_smem, meta_smem, aux_smem], (), is_pure=False)

    store_epilogue(
        output_ptr, lse_ptr, sinks_ptr, accs, accs_hi, sm_state, query_rows,
        stride_ob, stride_oh, stride_om, stride_lb, stride_lh, stride_lm, stride_s,
        block_m, head_dim, window_mode, aligned_output, safe_softmax, store_lse, has_sink,
    )  # fmt: skip


__all__ = ["piper_attention_nvidia_kernel"]

"""Pure NVIDIA SM12x TMA ``warp_specialize`` direct-MMA Gluon kernel for dense Piper Attention.

Uses ``gl.warp_specialize`` with dynamic ``setmaxnreg`` reallocation, 2-D TMA
``cp.async.bulk.tensor`` loads, and an ``mbarrier`` ring to overlap global K/V +
metadata staging (4 producer warps at 32 regs/thread) directly against Tensor Core
QK/PV MMAs and online softmax (8 consumer warps, ``block_m = 128``):
- ``D == 64``:  3-stage ring (~28 KB SMEM), 1 TMA K ``[64, 64]`` + 1 TMA V ``[64, 64]``.
- ``D == 128``: 3-stage ring (~52 KB SMEM), 1 TMA K ``[64, 128]`` + 1 TMA V ``[128, 64]``.
- ``D == 256``: 2-stage ring + 16 KB hybrid ``Q_hi`` SMEM (~82 KB <= 99 KB SMEM),
  2 TMA K ``[64, 128]`` halves + 1 TMA V ``[256, 64]``.
"""

# Gluon JIT kernels use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma

from piper_kernels.attention._kernels.piper._nvidia.isa import shared_address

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
_PROD_WARPS = gl.constexpr(4)
_PROD_REGS = gl.constexpr(40)


@gluon.jit
def _ws_producer(
    k_desc,
    v_desc,
    key_scale_ptr,
    multiplier_ptr,
    k_ring,
    v_ring,
    meta_ring,
    full_bar,
    empty_bar,
    kv_batch_head,
    key_length,
    key_storage,
    first_tile,
    tile_count,
    head_dim: gl.constexpr,
    n_stages: gl.constexpr,
):
    """4-warp TMA producer: stream K/V tiles + exact per-token metadata into ring slots."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [_PROD_WARPS], [0])
    # Anchor tid to first_tile so LLVM cannot hoist indices into the 24-reg wait path.
    tid = gl.arange(0, _PROD_WARPS * 32, layout).to(gl.int32) ^ gl.where(first_tile < 0, 1, 0).to(
        gl.int32
    )
    meta_base = shared_address(meta_ring)
    key_scale_base = key_scale_ptr + kv_batch_head * key_storage.to(gl.int64)
    multiplier_base = multiplier_ptr + kv_batch_head * key_storage.to(gl.int64)
    kv_k_row_base = kv_batch_head * key_storage.to(gl.int64)
    kv_v_tile_base = kv_batch_head * (key_storage // 64).to(gl.int64)
    kv_tx_bytes: gl.constexpr = 2 * 64 * head_dim

    n_tiles = gl.maximum(0, tile_count - first_tile)
    for it in range(n_tiles):
        tile = first_tile + it
        slot = (it & 1) if n_stages == 2 else (it % n_stages)
        phase = ((it >> 1) & 1) if n_stages == 2 else ((it // n_stages) & 1)
        if it >= n_stages:
            mbarrier.wait(empty_bar.index(slot), phase ^ 1)

        bar = full_bar.index(slot)
        # Arrival 1/2: register expected TMA byte count and decrement pending count 2 -> 1.
        mbarrier.expect(bar, kv_tx_bytes)
        tile64 = tile.to(gl.int64)
        k_row = (kv_k_row_base + tile64 * 64).to(gl.int32)
        v_row = ((kv_v_tile_base + tile64) * head_dim).to(gl.int32)
        if head_dim == 256:
            tma.async_load(k_desc, [k_row, 0], bar, k_ring.index(slot * 2))
            tma.async_load(k_desc, [k_row, 128], bar, k_ring.index(slot * 2 + 1))
        else:
            tma.async_load(k_desc, [k_row, 0], bar, k_ring.index(slot))
        tma.async_load(v_desc, [v_row, 0], bar, v_ring.index(slot))

        # Overlap per-token scale + exact log2(value_scale) staging with in-flight TMA.
        stage_tile_meta(
            meta_base + slot * META_STAGE_BYTES,
            key_scale_base,
            multiplier_base,
            tile64 * 64,
            key_length,
            tid,
        )
        # Arrival 2/2: partition barrier + arrive so consumer sees both TMA K/V and meta_ring.
        mbarrier.arrive(bar, count=1)


@gluon.jit
def _ws_consumer(
    query_ptr,
    query_scale_ptr,
    key_center_ptr,
    value_mean_ptr,
    output_ptr,
    lse_ptr,
    sinks_ptr,
    k_ring,
    v_ring,
    meta_ring,
    aux_smem,
    full_bar,
    empty_bar,
    query_block,
    batch_head,
    kv_batch_head,
    query_rows,
    key_length,
    query_storage,
    key_chunks,
    query_start,
    global_query_start,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_s,
    window_left,
    window_right,
    first_tile,
    tile_count,
    boundary_lo,
    boundary_hi,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    n_stages: gl.constexpr,
    aligned_output: gl.constexpr,
    store_lse: gl.constexpr,
    has_sink: gl.constexpr,
):
    """8-warp consumer (``block_m = 128``): QK MMA, shifted online softmax, PV MMA, epilogue."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    q_all_smem: gl.constexpr = head_dim >= 128
    block_m: gl.constexpr = 128

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    tid = gl.arange(0, 256, layout).to(gl.int32)
    m_warp = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3
    zero_i32 = gl.zeros([256], gl.int32, layout)
    zero_f32 = gl.zeros([256], gl.float32, layout)
    neg_inf = gl.full([256], -float("inf"), gl.float32, layout)

    q_scales, q_frags, q_ldm_addr = load_q_tile(
        query_ptr, query_scale_ptr, shared_address(aux_smem), batch_head, query_start,
        query_storage, query_block, m_warp, lane, gid, tid4, zero_i32, block_m, head_dim,
        q_all_smem,
    )  # fmt: skip
    k_lo0, k_hi0, k_lo1, k_hi1 = compute_lane_window_bounds(
        query_block, global_query_start, query_rows, key_length,
        window_left, window_right, m_warp, gid, tid4, zero_i32, block_m, window_mode,
    )  # fmt: skip

    meta_base = shared_address(meta_ring)
    k_off0, v_off = kv_ldm_offsets(lane, head_dim)
    zero_mask = gl.where(query_rows < 0, 1, 0).to(gl.int32)

    z16 = (zero_f32,) * 16
    accs = (z16, z16) if head_dim == 64 else (z16, z16, z16, z16)
    accs_hi = (z16, z16, z16, z16) if head_dim == 256 else (z16,)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32, zero_f32, zero_f32, zero_f32, zero_f32)

    if first_tile < tile_count:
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
                slot = (it & 1) if n_stages == 2 else (it % n_stages)
                phase = ((it >> 1) & 1) if n_stages == 2 else ((it // n_stages) & 1)

                mbarrier.wait(full_bar.index(slot), phase)
                k_base = (
                    shared_address(k_ring.index(slot * 2))
                    if head_dim == 256
                    else shared_address(k_ring.index(slot))
                )
                v_base = shared_address(v_ring.index(slot))
                meta_addr = meta_base + slot * META_STAGE_BYTES

                is_boundary = (tile + 1) * 64 > key_length
                if is_causal_mode:
                    is_boundary = is_boundary | (tile >= boundary_hi)
                elif is_windowed_mode:
                    is_boundary = is_boundary | (tile < boundary_lo) | (tile >= boundary_hi)

                sm_state, accs, accs_hi = run_dense_tile_step(
                    q_frags, q_ldm_addr, q_scales, k_base, v_base, k_off0, v_off, meta_addr,
                    k_bias0, k_bias1, tile, tid4, zero_i32, zero_mask,
                    k_lo0, k_hi0, k_lo1, k_hi1, is_boundary, sm_state, accs, accs_hi,
                    head_dim, "dynamic", is_windowed_mode, safe_softmax, q_all_smem,
                )  # fmt: skip
                mbarrier.arrive(empty_bar.index(slot), count=1)

            vm_base = value_mean_ptr + kv_batch_head * key_chunks.to(gl.int64) * head_dim
            accs, accs_hi = fold_value_mean_chunk(
                accs, accs_hi, vm_base, chunk, sm_state[6], sm_state[7],
                tid4, head_dim, safe_softmax,
            )  # fmt: skip

    store_epilogue(
        output_ptr, lse_ptr, sinks_ptr, accs, accs_hi, sm_state, query_rows,
        stride_ob, stride_oh, stride_om, stride_lb, stride_lh, stride_lm, stride_s,
        block_m, head_dim, window_mode, aligned_output, safe_softmax, store_lse, has_sink,
    )  # fmt: skip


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
def piper_attention_ws_nvidia_kernel(
    query_ptr,
    k_desc,
    v_desc,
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
    """SM12x TMA warp-specialized dense Piper Attention (8 consumer + 4 producer warps)."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    k_tile_cols: gl.constexpr = 64 if head_dim == 64 else 128
    k_ring_slots: gl.constexpr = n_stages * 2 if head_dim == 256 else n_stages
    alloc_meta_stages: gl.constexpr = 2 if n_stages == 2 else 4
    k_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, k_tile_cols], gl.int8)
    v_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([head_dim, 64], gl.int8)

    query_block = (
        (gl.num_programs(0) - 1 - gl.program_id(0)) if is_causal_mode else gl.program_id(0)
    )
    head = gl.program_id(1)
    batch = gl.program_id(2)
    batch_head = (batch * heads + head).to(gl.int64)
    kv_batch_head = (
        batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    ).to(gl.int64)

    first_tile, tile_count, _full_tile_end, boundary_lo, boundary_hi = compute_cta_tile_range(
        query_block, global_query_start, query_rows, key_length,
        window_left, window_right, 128, window_mode,
    )  # fmt: skip

    k_ring = gl.allocate_shared_memory(gl.int8, [k_ring_slots, 64, k_tile_cols], k_layout)
    v_ring = gl.allocate_shared_memory(gl.int8, [n_stages, head_dim, 64], v_layout)
    meta_ring = gl.allocate_shared_memory(
        gl.uint32, [alloc_meta_stages * (META_STAGE_BYTES // 4)], ID_SHARED
    )
    aux_smem = gl.allocate_shared_memory(
        gl.uint32, [8192 if head_dim == 256 else (4096 if head_dim == 128 else 4)], ID_SHARED
    )
    full_bar = gl.allocate_shared_memory(gl.int64, [n_stages, 1], mbarrier.MBarrierLayout())
    empty_bar = gl.allocate_shared_memory(gl.int64, [n_stages, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(n_stages):
        mbarrier.init(full_bar.index(s), count=2)
        mbarrier.init(empty_bar.index(s), count=1)

    gl.warp_specialize(
        [
            (
                _ws_consumer,
                (
                    query_ptr, query_scale_ptr, key_center_ptr, value_mean_ptr,
                    output_ptr, lse_ptr, sinks_ptr,
                    k_ring, v_ring, meta_ring, aux_smem, full_bar, empty_bar,
                    query_block, batch_head, kv_batch_head,
                    query_rows, key_length, query_storage, key_chunks,
                    query_start, global_query_start,
                    stride_ob, stride_oh, stride_om, stride_lb, stride_lh, stride_lm, stride_s,
                    window_left, window_right, first_tile, tile_count, boundary_lo, boundary_hi,
                    head_dim, window_mode, n_stages, aligned_output, store_lse, has_sink,
                ),
            ),
            (
                _ws_producer,
                (
                    k_desc, v_desc, key_scale_ptr, multiplier_ptr,
                    k_ring, v_ring, meta_ring, full_bar, empty_bar,
                    kv_batch_head, key_length, key_storage, first_tile, tile_count,
                    head_dim, n_stages,
                ),
            ),
        ],
        worker_num_warps=[_PROD_WARPS],
        worker_num_regs=[_PROD_REGS],
    )  # fmt: skip

    for s in gl.static_range(n_stages):
        mbarrier.invalidate(full_bar.index(s))
        mbarrier.invalidate(empty_bar.index(s))


__all__ = ["piper_attention_ws_nvidia_kernel"]

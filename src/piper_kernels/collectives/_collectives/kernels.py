"""Pure ``@triton.jit`` GPU collective kernels shared across NVIDIA CUDA and AMD ROCm.

Uses non-RMW system-scope primitives (``tl.atomic_store`` with ``sem="release",
scope="sys"`` and ``tl.atomic_poll`` with ``sem="acquire", scope="sys"``) over
single-writer per-(slot, sender, block) ``int64`` flags so consumer GPUs and consumer
motherboards never execute PCIe read-modify-write atomics.

All per-rank and per-call runtime parameters (``rank``, ``num_blocks``, ``num_chunks``,
sizes, strides, ``skip_self_copy``, ``timeout_ns``) are passed as unspecialized runtime
scalars (``do_not_specialize``) so every ``CollectiveMailbox`` compiles a small closed
set of rank-agnostic, shape-invariant binaries.
"""

# Triton JIT kernels use Triton DSL types and constexpr annotations.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._norm.kernels import apply_norm_residual_tile, eval_norm_gate
from piper_kernels._triton.collectives import (
    _advance_step,
    _aligned_ptrs,
    _all_reduce_canonical_sum,
    _all_reduce_single_chunk_exchange,
    _peer_src_base,
    _signal_and_poll,
    _tile_offs,
)


@triton.jit
def _copy_chunk(
    src_base,
    dst_base,
    chunk_elems,
    pid_i64,
    grid_stride,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_vec16: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    tile_elems: tl.constexpr = block_elems * sub_tiles
    tile_off = pid_i64 * tile_elems
    while tile_off < chunk_elems:
        if sub_tiles == 1:
            offs = _tile_offs(tile_off, block_elems, vec_elems, is_vec16)
            mask = offs < chunk_elems
            x = tl.load(_aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0)
            tl.store(
                _aligned_ptrs(dst_base, offs, vec_elems, is_vec16),
                x,
                mask=mask,
                cache_modifier=".cs",
            )
        else:
            sub_off = tile_off
            sub_end = tl.minimum(tile_off + tile_elems, chunk_elems)
            while sub_off < sub_end:
                offs = _tile_offs(sub_off, block_elems, vec_elems, is_vec16)
                mask = offs < sub_end
                x = tl.load(src_base + offs, mask=mask, other=0)
                tl.store(dst_base + offs, x, mask=mask, cache_modifier=".cs")
                sub_off += block_elems
        tile_off += grid_stride


@triton.jit
def _push_chunk(
    src_base,
    data_ptrs_ptr,
    chunk_elems,
    slot_base_elems,
    pid_i64,
    grid_stride,
    slot_elems,
    rank,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    if is_p2p_push:
        lane_off = slot_base_elems + tl.cast(rank, tl.int64) * slot_elems
        if world_size == 2:
            dst_base = tl.load(data_ptrs_ptr + (1 - rank)).to(elem_ptr_ty) + lane_off
            _copy_chunk(
                src_base,
                dst_base,
                chunk_elems,
                pid_i64,
                grid_stride,
                block_elems,
                vec_elems,
                is_vec16,
                sub_tiles,
            )
        else:
            for peer in range(world_size):
                if peer != rank:
                    dst_base = tl.load(data_ptrs_ptr + peer).to(elem_ptr_ty) + lane_off
                    _copy_chunk(
                        src_base,
                        dst_base,
                        chunk_elems,
                        pid_i64,
                        grid_stride,
                        block_elems,
                        vec_elems,
                        is_vec16,
                        sub_tiles,
                    )
    else:
        dst_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base_elems
        _copy_chunk(
            src_base,
            dst_base,
            chunk_elems,
            pid_i64,
            grid_stride,
            block_elems,
            vec_elems,
            is_vec16,
            sub_tiles,
        )


@triton.jit
def _personalized_dst_base(
    data_ptrs_ptr,
    my_slot_base,
    slot_base_elems,
    slot_elems,
    sub_slot_elems,
    rank,
    dst,
    elem_ptr_ty: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Return the mailbox write pointer for data sent by ``rank`` to ``dst != rank``."""
    if is_p2p_push:
        return (
            tl.load(data_ptrs_ptr + dst).to(elem_ptr_ty)
            + slot_base_elems
            + tl.cast(rank, tl.int64) * slot_elems
        )
    lane = tl.where(dst < rank, dst, dst - 1)
    return my_slot_base + tl.cast(lane, tl.int64) * sub_slot_elems


@triton.jit
def _personalized_src_base(
    data_ptrs_ptr,
    my_slot_base,
    slot_base_elems,
    slot_elems,
    sub_slot_elems,
    rank,
    sender,
    elem_ptr_ty: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Return the mailbox read pointer for data sent by ``sender != rank`` to ``rank``."""
    if is_p2p_push:
        return my_slot_base + tl.cast(sender, tl.int64) * slot_elems
    lane = tl.where(rank < sender, rank, rank - 1)
    return (
        tl.load(data_ptrs_ptr + sender).to(elem_ptr_ty)
        + slot_base_elems
        + tl.cast(lane, tl.int64) * sub_slot_elems
    )


@triton.jit
def _strided_row_base(
    chunk_start,
    offs,
    inner_i64,
    use_i64_strided,
    world_size: tl.constexpr,
):
    if use_i64_strided:
        linear = chunk_start + offs
        row = linear // inner_i64
        col = linear - row * inner_i64
    else:
        linear_i32 = tl.cast(chunk_start, tl.int32) + tl.cast(offs, tl.int32)
        inner_i32 = tl.cast(inner_i64, tl.int32)
        row_i32 = linear_i32 // inner_i32
        row = row_i32.to(tl.int64)
        col = (linear_i32 - row_i32 * inner_i32).to(tl.int64)
    return row * (world_size * inner_i64) + col


@triton.jit
def _reduce_chunk(
    in_base,
    out_base,
    data_ptrs_ptr,
    chunk_elems,
    slot_base_elems,
    pid_i64,
    grid_stride,
    slot_elems,
    rank,
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    # Hoist fixed mailbox base outside the tile loop for p2p_push (all world sizes)
    # and 2-GPU host_mapped so inner iterations never reload data_ptrs_ptr.
    hoisted_idx = rank if (is_p2p_push or world_size != 2) else (1 - rank)
    hoisted_base = tl.load(data_ptrs_ptr + hoisted_idx).to(elem_ptr_ty) + slot_base_elems

    tile_off = pid_i64 * block_elems
    while tile_off < chunk_elems:
        offs = _tile_offs(tile_off, block_elems, vec_elems, is_vec16)
        mask = offs < chunk_elems
        if world_size == 2:
            # 2-term FP32 addition is strictly commutative, so both ranks match bit-for-bit.
            other_base = _peer_src_base(
                data_ptrs_ptr,
                hoisted_base,
                slot_base_elems,
                slot_elems,
                1 - rank,
                elem_ptr_ty,
                world_size,
                is_p2p_push,
            )
            a = tl.load(_aligned_ptrs(in_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
            b = tl.load(_aligned_ptrs(other_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
            acc = a.to(tl.float32) + b.to(tl.float32)
        else:
            # Accumulate in canonical rank order 0..world_size-1 so every GPU computes
            # bitwise-identical FP32 sums regardless of rank.
            if rank == 0:
                src0 = in_base
            else:
                src0 = _peer_src_base(
                    data_ptrs_ptr,
                    hoisted_base,
                    slot_base_elems,
                    slot_elems,
                    0,
                    elem_ptr_ty,
                    world_size,
                    is_p2p_push,
                )
            acc = tl.load(_aligned_ptrs(src0, offs, vec_elems, is_vec16), mask=mask, other=0.0).to(
                tl.float32
            )
            for peer in range(1, world_size):
                if peer == rank:
                    src_base = in_base
                else:
                    src_base = _peer_src_base(
                        data_ptrs_ptr,
                        hoisted_base,
                        slot_base_elems,
                        slot_elems,
                        peer,
                        elem_ptr_ty,
                        world_size,
                        is_p2p_push,
                    )
                y = tl.load(
                    _aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0.0
                )
                acc += y.to(tl.float32)
        tl.store(
            _aligned_ptrs(out_base, offs, vec_elems, is_vec16),
            acc.to(elem_ty),
            mask=mask,
            cache_modifier=".cs",
        )
        tile_off += grid_stride


@triton.jit
def _all_reduce_single_tile(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    pid,
    base_step,
    n_elems,
    slot_elems,
    timeout_ns,
    rank,
    flag_row_stride,
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    """Single-tile decode path keeping local input in registers across the peer barrier."""
    offs = _tile_offs(pid.to(tl.int64) * block_elems, block_elems, vec_elems, is_vec16)
    mask = offs < n_elems
    ok, x, slot_base = _all_reduce_single_chunk_exchange(
        in_ptr,
        data_ptrs_ptr,
        flag_ptrs_ptr,
        pid,
        base_step,
        tl.cast(0, tl.int64),
        offs,
        mask,
        slot_elems,
        timeout_ns,
        rank,
        flag_row_stride,
        elem_ptr_ty,
        world_size,
        num_slots,
        vec_elems,
        is_p2p_push,
        is_vec16,
    )
    if ok:
        acc = _all_reduce_canonical_sum(
            x,
            data_ptrs_ptr,
            slot_base,
            offs,
            mask,
            slot_elems,
            rank,
            elem_ptr_ty,
            world_size,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
        tl.store(_aligned_ptrs(out_ptr, offs, vec_elems, is_vec16), acc.to(elem_ty), mask=mask)
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")


@triton.jit
def _push_scatter_chunk(
    in_ptr,
    data_ptrs_ptr,
    chunk_start,
    chunk_elems,
    shard_elems,
    inner_i64,
    slot_base,
    slot_elems,
    sub_slot_elems,
    pid_i64,
    grid_stride,
    rank,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
):
    my_slot_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base
    if is_outer_1:
        for dst in tl.static_range(world_size):
            if dst != rank:
                dst_base = _personalized_dst_base(
                    data_ptrs_ptr,
                    my_slot_base,
                    slot_base,
                    slot_elems,
                    sub_slot_elems,
                    rank,
                    dst,
                    elem_ptr_ty,
                    is_p2p_push,
                )
                _copy_chunk(
                    in_ptr + tl.cast(dst, tl.int64) * shard_elems + chunk_start,
                    dst_base,
                    chunk_elems,
                    pid_i64,
                    grid_stride,
                    block_elems,
                    vec_elems,
                    is_vec16,
                )
    else:
        tile_off = pid_i64 * block_elems
        while tile_off < chunk_elems:
            offs = _tile_offs(tile_off, block_elems, vec_elems, is_vec16)
            mask = offs < chunk_elems
            row_base = _strided_row_base(chunk_start, offs, inner_i64, True, world_size)
            for dst in tl.static_range(world_size):
                if dst != rank:
                    dst_base = _personalized_dst_base(
                        data_ptrs_ptr,
                        my_slot_base,
                        slot_base,
                        slot_elems,
                        sub_slot_elems,
                        rank,
                        dst,
                        elem_ptr_ty,
                        is_p2p_push,
                    )
                    x = tl.load(
                        in_ptr + row_base + tl.cast(dst, tl.int64) * inner_i64,
                        mask=mask,
                        other=0.0,
                    )
                    tl.store(
                        _aligned_ptrs(dst_base, offs, vec_elems, is_vec16),
                        x,
                        mask=mask,
                        cache_modifier=".cs",
                    )
            tile_off += grid_stride


@triton.jit
def _load_scatter_input_tile(
    in_ptr,
    chunk_start,
    offs,
    mask,
    shard_elems,
    inner_i64,
    shard_idx,
    world_size: tl.constexpr,
    vec_elems: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
):
    shard_i64 = tl.cast(shard_idx, tl.int64)
    if is_outer_1:
        return tl.load(
            _aligned_ptrs(
                in_ptr + shard_i64 * shard_elems + chunk_start, offs, vec_elems, is_vec16
            ),
            mask=mask,
            other=0.0,
        )
    in_offs = _strided_row_base(chunk_start, offs, inner_i64, True, world_size) + (
        shard_i64 * inner_i64
    )
    return tl.load(in_ptr + in_offs, mask=mask, other=0.0)


@triton.jit
def _reduce_scatter_chunk(
    in_ptr,
    out_base,
    data_ptrs_ptr,
    chunk_start,
    chunk_elems,
    shard_elems,
    inner_i64,
    slot_base,
    slot_elems,
    sub_slot_elems,
    pid_i64,
    grid_stride,
    rank,
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
):
    my_slot_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base
    tile_off = pid_i64 * block_elems
    while tile_off < chunk_elems:
        offs = _tile_offs(tile_off, block_elems, vec_elems, is_vec16)
        mask = offs < chunk_elems
        if world_size == 2:
            a = _load_scatter_input_tile(
                in_ptr,
                chunk_start,
                offs,
                mask,
                shard_elems,
                inner_i64,
                rank,
                world_size,
                vec_elems,
                is_vec16,
                is_outer_1,
            )
            other_src = _personalized_src_base(
                data_ptrs_ptr,
                my_slot_base,
                slot_base,
                slot_elems,
                sub_slot_elems,
                rank,
                1 - rank,
                elem_ptr_ty,
                is_p2p_push,
            )
            b = tl.load(_aligned_ptrs(other_src, offs, vec_elems, is_vec16), mask=mask, other=0.0)
            acc = a.to(tl.float32) + b.to(tl.float32)
        else:
            # Canonical rank order 0..world_size-1 matches reduce_scatter_reference.
            if rank == 0:
                acc = _load_scatter_input_tile(
                    in_ptr,
                    chunk_start,
                    offs,
                    mask,
                    shard_elems,
                    inner_i64,
                    0,
                    world_size,
                    vec_elems,
                    is_vec16,
                    is_outer_1,
                ).to(tl.float32)
            else:
                src0 = _personalized_src_base(
                    data_ptrs_ptr,
                    my_slot_base,
                    slot_base,
                    slot_elems,
                    sub_slot_elems,
                    rank,
                    0,
                    elem_ptr_ty,
                    is_p2p_push,
                )
                acc = tl.load(
                    _aligned_ptrs(src0, offs, vec_elems, is_vec16), mask=mask, other=0.0
                ).to(tl.float32)

            for peer in tl.static_range(1, world_size):
                if peer == rank:
                    y = _load_scatter_input_tile(
                        in_ptr,
                        chunk_start,
                        offs,
                        mask,
                        shard_elems,
                        inner_i64,
                        rank,
                        world_size,
                        vec_elems,
                        is_vec16,
                        is_outer_1,
                    )
                else:
                    src_base = _personalized_src_base(
                        data_ptrs_ptr,
                        my_slot_base,
                        slot_base,
                        slot_elems,
                        sub_slot_elems,
                        rank,
                        peer,
                        elem_ptr_ty,
                        is_p2p_push,
                    )
                    y = tl.load(
                        _aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0.0
                    )
                acc += y.to(tl.float32)

        tl.store(
            _aligned_ptrs(out_base, offs, vec_elems, is_vec16),
            acc.to(elem_ty),
            mask=mask,
            cache_modifier=".cs",
        )
        tile_off += grid_stride


@triton.jit
def _gather_strided_tile(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    hoisted_base,
    chunk_start,
    sub_off,
    bound,
    inner_i64,
    slot_base,
    slot_bytes,
    rank,
    use_i64_strided,
    skip_self_copy,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    offs = _tile_offs(sub_off, block_elems, vec_elems, is_vec16)
    mask = offs < bound
    out_ptrs = out_ptr + _strided_row_base(
        chunk_start, offs, inner_i64, use_i64_strided, world_size
    )
    for peer in range(world_size):
        if not (skip_self_copy and peer == rank):
            if peer == rank:
                src_base = in_ptr + chunk_start
            else:
                src_base = _peer_src_base(
                    data_ptrs_ptr,
                    hoisted_base,
                    slot_base,
                    slot_bytes,
                    peer,
                    elem_ptr_ty,
                    world_size,
                    is_p2p_push,
                )
            val = tl.load(_aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0)
            tl.store(out_ptrs, val, mask=mask, cache_modifier=".cs")
        out_ptrs += inner_i64


@triton.jit
def _gather_chunk(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    chunk_start,
    chunk_bytes,
    shard_bytes,
    inner_i64,
    slot_base,
    slot_bytes,
    pid_i64,
    grid_stride,
    rank,
    use_i64_strided,
    skip_self_copy,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    hoisted_idx = rank if (is_p2p_push or world_size != 2) else (1 - rank)
    hoisted_base = tl.load(data_ptrs_ptr + hoisted_idx).to(elem_ptr_ty) + slot_base
    if is_outer_1:
        for peer in range(world_size):
            if not (skip_self_copy and peer == rank):
                if peer == rank:
                    src_base = in_ptr + chunk_start
                else:
                    src_base = _peer_src_base(
                        data_ptrs_ptr,
                        hoisted_base,
                        slot_base,
                        slot_bytes,
                        peer,
                        elem_ptr_ty,
                        world_size,
                        is_p2p_push,
                    )
                _copy_chunk(
                    src_base,
                    out_ptr + tl.cast(peer, tl.int64) * shard_bytes + chunk_start,
                    chunk_bytes,
                    pid_i64,
                    grid_stride,
                    block_elems,
                    vec_elems,
                    is_vec16,
                    sub_tiles,
                )
    else:
        tile_elems: tl.constexpr = block_elems * sub_tiles
        tile_off = pid_i64 * tile_elems
        while tile_off < chunk_bytes:
            if sub_tiles == 1:
                _gather_strided_tile(
                    in_ptr,
                    out_ptr,
                    data_ptrs_ptr,
                    hoisted_base,
                    chunk_start,
                    tile_off,
                    chunk_bytes,
                    inner_i64,
                    slot_base,
                    slot_bytes,
                    rank,
                    use_i64_strided,
                    skip_self_copy,
                    elem_ptr_ty,
                    world_size,
                    block_elems,
                    vec_elems,
                    is_p2p_push,
                    is_vec16,
                )
            else:
                sub_off = tile_off
                sub_end = tl.minimum(tile_off + tile_elems, chunk_bytes)
                while sub_off < sub_end:
                    _gather_strided_tile(
                        in_ptr,
                        out_ptr,
                        data_ptrs_ptr,
                        hoisted_base,
                        chunk_start,
                        sub_off,
                        sub_end,
                        inner_i64,
                        slot_base,
                        slot_bytes,
                        rank,
                        use_i64_strided,
                        skip_self_copy,
                        elem_ptr_ty,
                        world_size,
                        block_elems,
                        vec_elems,
                        is_p2p_push,
                        is_vec16,
                    )
                    sub_off += block_elems
            tile_off += grid_stride


@triton.jit
def _chunk_consume(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    chunk_start,
    chunk_elems,
    total_elems,
    inner_i64,
    slot_base,
    slot_elems,
    chunk_cap,
    pid_i64,
    grid_stride,
    rank,
    use_i64_strided,
    skip_self_copy,
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    op_kind: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
    sub_tiles: tl.constexpr,
):
    if op_kind == "all_reduce":
        _reduce_chunk(
            in_ptr + chunk_start,
            out_ptr + chunk_start,
            data_ptrs_ptr,
            chunk_elems,
            slot_base,
            pid_i64,
            grid_stride,
            slot_elems,
            rank,
            elem_ty,
            elem_ptr_ty,
            world_size,
            block_elems,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
    elif op_kind == "reduce_scatter":
        _reduce_scatter_chunk(
            in_ptr,
            out_ptr + chunk_start,
            data_ptrs_ptr,
            chunk_start,
            chunk_elems,
            total_elems,
            inner_i64,
            slot_base,
            slot_elems,
            chunk_cap,
            pid_i64,
            grid_stride,
            rank,
            elem_ty,
            elem_ptr_ty,
            world_size,
            block_elems,
            vec_elems,
            is_p2p_push,
            is_vec16,
            is_outer_1,
        )
    else:
        _gather_chunk(
            in_ptr,
            out_ptr,
            data_ptrs_ptr,
            chunk_start,
            chunk_elems,
            total_elems,
            inner_i64,
            slot_base,
            slot_elems,
            pid_i64,
            grid_stride,
            rank,
            use_i64_strided,
            skip_self_copy,
            elem_ptr_ty,
            world_size,
            block_elems,
            vec_elems,
            is_p2p_push,
            is_vec16,
            is_outer_1,
            sub_tiles,
        )


@triton.jit(
    do_not_specialize=(
        "in_ptr",
        "out_ptr",
        "data_ptrs_ptr",
        "flag_ptrs_ptr",
        "state_ptr",
        "rank",
        "total_units",
        "inner_elems",
        "slot_units",
        "chunk_cap_units",
        "num_chunks",
        "num_blocks",
        "flag_row_stride",
        "timeout_ns",
        "use_i64_strided",
        "skip_self_copy",
    ),
)
def collective_chunked_kernel(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    rank: tl.int32,
    total_units: tl.int64,
    inner_elems: tl.int64,
    slot_units: tl.int64,
    chunk_cap_units: tl.int64,
    num_chunks: tl.int64,
    num_blocks: tl.int32,
    flag_row_stride: tl.int32,
    timeout_ns: tl.int64,
    use_i64_strided: tl.int1,
    skip_self_copy: tl.int1,
    op_kind: tl.constexpr,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr = True,
    is_single_tile: tl.constexpr = False,
):
    """Shared GPU-driven collective kernel for ``all_reduce``, ``reduce_scatter``, ``all_gather``.

    Shares poison fast-fail, monotonic step/slot selection, chunked streaming, peer
    handshake, timeout latching, and final step advancement across all data collectives,
    selecting payload push/consume operations via ``op_kind: tl.constexpr``.
    """
    # Fast-fail if any previous step latched a timeout/fault so multi-node CUDA/HIP
    # Graph replays never burn num_nodes * timeout_ns and trip WDDM TDR.
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = in_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    # Byte-copy unaligned views use uint8 (512B per block_elems), so loop 4 sub-tiles
    # to keep 2048B per-CTA tile ownership identical to aligned int32 (512 * 4B) views.
    sub_tiles: tl.constexpr = 4 if elem_ty == tl.uint8 else 1
    total_elems = tl.cast(total_units, tl.int64) * unit_scale
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale

    if (op_kind == "all_reduce") and is_single_tile:
        _all_reduce_single_tile(
            in_ptr,
            out_ptr,
            data_ptrs_ptr,
            flag_ptrs_ptr,
            state_ptr,
            pid,
            base_step,
            total_elems,
            slot_elems,
            timeout_ns,
            rank,
            flag_row_stride,
            elem_ty,
            elem_ptr_ty,
            world_size,
            num_slots,
            block_elems,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
    else:
        pid_i64 = pid.to(tl.int64)
        inner_i64 = tl.cast(inner_elems, tl.int64)
        chunk_cap = (
            tl.cast(chunk_cap_units, tl.int64) * unit_scale
            if op_kind == "reduce_scatter"
            else slot_elems
        )
        grid_stride = tl.cast(num_blocks, tl.int64) * (block_elems * sub_tiles)
        faulted = False
        for chunk_idx in range(num_chunks):
            if (not faulted) and (chunk_idx > 0):
                faulted = tl.load(state_ptr + 2) != 0
            if not faulted:
                step = base_step + chunk_idx
                slot = step % num_slots
                slot_base = slot * (world_size * slot_elems) if is_p2p_push else slot * slot_elems
                chunk_start = tl.cast(chunk_idx, tl.int64) * chunk_cap
                chunk_elems = tl.minimum(chunk_cap, total_elems - chunk_start)
                if op_kind == "reduce_scatter":
                    _push_scatter_chunk(
                        in_ptr,
                        data_ptrs_ptr,
                        chunk_start,
                        chunk_elems,
                        total_elems,
                        inner_i64,
                        slot_base,
                        slot_elems,
                        chunk_cap,
                        pid_i64,
                        grid_stride,
                        rank,
                        elem_ptr_ty,
                        world_size,
                        block_elems,
                        vec_elems,
                        is_p2p_push,
                        is_vec16,
                        is_outer_1,
                    )
                else:
                    _push_chunk(
                        in_ptr + chunk_start,
                        data_ptrs_ptr,
                        chunk_elems,
                        slot_base,
                        pid_i64,
                        grid_stride,
                        slot_elems,
                        rank,
                        elem_ptr_ty,
                        world_size,
                        block_elems,
                        vec_elems,
                        is_p2p_push,
                        is_vec16,
                        sub_tiles,
                    )
                ok = _signal_and_poll(
                    flag_ptrs_ptr,
                    pid,
                    slot,
                    step,
                    timeout_ns,
                    rank,
                    flag_row_stride,
                    world_size,
                    is_p2p_push,
                )
                if ok:
                    _chunk_consume(
                        in_ptr,
                        out_ptr,
                        data_ptrs_ptr,
                        chunk_start,
                        chunk_elems,
                        total_elems,
                        inner_i64,
                        slot_base,
                        slot_elems,
                        chunk_cap,
                        pid_i64,
                        grid_stride,
                        rank,
                        use_i64_strided,
                        skip_self_copy,
                        elem_ty,
                        elem_ptr_ty,
                        op_kind,
                        world_size,
                        block_elems,
                        vec_elems,
                        is_p2p_push,
                        is_vec16,
                        is_outer_1,
                        sub_tiles,
                    )
                else:
                    tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")
                    faulted = True

    _advance_step(state_ptr, base_step + num_chunks - 1, num_blocks)


@triton.jit(
    do_not_specialize=(
        "flag_ptrs_ptr",
        "state_ptr",
        "rank",
        "flag_row_stride",
        "timeout_ns",
    ),
)
def collective_barrier_kernel(
    flag_ptrs_ptr,
    state_ptr,
    rank: tl.int32,
    flag_row_stride: tl.int32,
    timeout_ns: tl.int64,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Zero-payload GPU-driven barrier sharing ``CollectiveMailbox`` step/flag state."""
    if tl.load(state_ptr + 2) != 0:
        return

    step = tl.load(state_ptr) + 1
    slot = step % num_slots
    ok = _signal_and_poll(
        flag_ptrs_ptr,
        tl.program_id(0),
        slot,
        step,
        timeout_ns,
        rank,
        flag_row_stride,
        world_size,
        is_p2p_push,
    )
    if ok:
        tl.store(state_ptr, step)
    else:
        tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")


@triton.jit(
    do_not_specialize=(
        "x_ptr",
        "res_ptr",
        "w_ptr",
        "gate_ptr",
        "out_ptr",
        "data_ptrs_ptr",
        "flag_ptrs_ptr",
        "state_ptr",
        "rank",
        "rows",
        "row_units",
        "slot_units",
        "row_slot_units",
        "flag_row_stride",
        "sr_row",
        "sw",
        "sg_row",
        "timeout_ns",
        "in_w_ptr",
        "in_sw",
    ),
)
def collective_all_reduce_fused_rows_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    rank: tl.int32,
    rows: tl.int32,
    row_units: tl.int32,
    slot_units: tl.int64,
    row_slot_units: tl.int32,
    flag_row_stride: tl.int32,
    sr_row: tl.int64,
    sw: tl.int64,
    sg_row: tl.int64,
    eps,
    weight_offset,
    timeout_ns: tl.int64,
    in_w_ptr,
    in_sw: tl.int64,
    in_eps,
    in_weight_offset,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    block_k: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    w_is_unit_stride: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    store_out: tl.constexpr,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
    in_w_is_unit_stride: tl.constexpr = False,
):
    """Single-CTA-per-row fused ``all_reduce (+ input_norm + residual) (+ rms_norm)`` for decode."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    row = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = x_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    row_width = tl.cast(row_units, tl.int64) * unit_scale
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale
    row_stride_slot = tl.cast(row_slot_units, tl.int64) * vec_elems

    offs = _tile_offs(tl.cast(0, tl.int64), block_k, vec_elems, is_vec16)
    mask = offs < row_width
    x_row_off = row * row_width
    row_slot_off = row * row_stride_slot

    ok, x, slot_base_row = _all_reduce_single_chunk_exchange(
        x_ptr + x_row_off,
        data_ptrs_ptr,
        flag_ptrs_ptr,
        pid,
        base_step,
        row_slot_off,
        offs,
        mask,
        slot_elems,
        timeout_ns,
        rank,
        flag_row_stride,
        elem_ptr_ty,
        world_size,
        num_slots,
        vec_elems,
        is_p2p_push,
        is_vec16,
    )
    if ok:
        acc = _all_reduce_canonical_sum(
            x,
            data_ptrs_ptr,
            slot_base_row,
            offs,
            mask,
            slot_elems,
            rank,
            elem_ptr_ty,
            world_size,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
        # Round reduced sum to x.dtype before epilogue to match unfused all_reduce + norm.
        vals = acc.to(elem_ty).to(tl.float32)
        vals = apply_norm_residual_tile(
            vals,
            res_ptr,
            row * sr_row,
            in_w_ptr,
            in_w_ptr,
            offs,
            in_sw,
            in_sw,
            mask,
            row_width,
            in_eps,
            in_weight_offset,
            has_input_norm=has_input_norm,
            has_input_norm_weight=has_input_norm_weight,
            has_residual=has_residual,
            in_w_is_unit_stride=in_w_is_unit_stride,
        )
        if has_rms_norm:
            if has_norm_gate and not norm_before_gate:
                g_row_off = row * sg_row
                g_vals = tl.load(gate_ptr + g_row_off + offs, mask=mask, other=0.0).to(tl.float32)
                vals = vals * eval_norm_gate(g_vals, gate_is_sigmoid)
            vals = tl.where(mask, vals, 0.0)
            inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=0) / row_width.to(tl.float32) + eps)
            vals = vals * inv_rms
            if has_norm_weight:
                w_offs = offs if w_is_unit_stride else (offs * sw)
                w_vals = tl.load(w_ptr + w_offs, mask=mask, other=0.0).to(tl.float32)
                if has_norm_weight_offset:
                    w_vals = w_vals + weight_offset
                vals = vals * w_vals
            if has_norm_gate and norm_before_gate:
                g_row_off = row * sg_row
                g_vals = tl.load(gate_ptr + g_row_off + offs, mask=mask, other=0.0).to(tl.float32)
                vals = vals * eval_norm_gate(g_vals, gate_is_sigmoid)
        if store_out:
            tl.store(
                _aligned_ptrs(out_ptr + x_row_off, offs, vec_elems, is_vec16),
                vals.to(out_ptr.dtype.element_ty),
                mask=mask,
            )
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")

    _advance_step(state_ptr, base_step, rows)


__all__ = [
    "collective_all_reduce_fused_rows_kernel",
    "collective_barrier_kernel",
    "collective_chunked_kernel",
]

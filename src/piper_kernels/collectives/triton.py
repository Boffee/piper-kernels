"""Shared GPU-driven Triton collective kernels (NVIDIA CUDA & AMD ROCm).

Uses non-RMW system-scope primitives (``tl.atomic_store`` with ``sem="release",
scope="sys"`` and ``tl.atomic_poll`` with ``sem="acquire", scope="sys"``) over
single-writer per-(slot, sender, block) ``int64`` flags so consumer GPUs and consumer
motherboards never execute PCIe read-modify-write atomics.
"""

# Triton JIT kernels use Triton DSL types and launch-only kwargs (e.g. num_warps).
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

_TILE_BYTES = 2048  # 128 threads * 16 bytes (128-bit vector per thread)
_VEC16_ELEM_BYTES = 4  # int32 view for 16-byte-aligned byte-copy collectives
_VEC16_VEC_ELEMS = 4  # 4 * int32 = 16 bytes (128-bit)
_BYTE_BLOCK_ELEMS = 512  # 512 * int32 = 2048 bytes (aligned), 512 * uint8 = 512 bytes (unaligned)
_UNEQUAL_HEADER_BYTES = 16


@triton.jit
def _aligned_ptrs(base_ptr, offs, vec_elems: tl.constexpr, is_vec16: tl.constexpr):
    ptrs = base_ptr + offs
    if is_vec16:
        return tl.max_contiguous(tl.multiple_of(ptrs, 16), vec_elems)
    return ptrs


@triton.jit
def _tile_offs(
    tile_off, block_elems: tl.constexpr, vec_elems: tl.constexpr, is_vec16: tl.constexpr
):
    offs = tile_off + tl.arange(0, block_elems)
    if is_vec16:
        return tl.max_contiguous(tl.multiple_of(offs, vec_elems), vec_elems)
    return offs


@triton.jit
def _poll_peers(
    flag_ptrs_ptr,
    pid,
    slot,
    step,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    flag_row_stride: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Acquire-poll all peer flags for ``(slot, pid)`` until they reach ``step``."""
    pid_i64 = tl.cast(pid, tl.int64)
    slot_flag_off = tl.cast(slot, tl.int64) * (world_size * flag_row_stride)
    other_rank: tl.constexpr = 1 - rank

    if world_size == 2:
        poll_base = (
            tl.load(flag_ptrs_ptr + rank) if is_p2p_push else tl.load(flag_ptrs_ptr + other_rank)
        ).to(tl.pointer_type(tl.int64))
        return tl.atomic_poll(
            poll_base + slot_flag_off + (other_rank * flag_row_stride) + pid_i64,
            step,
            sem="acquire",
            scope="sys",
            timeout_ns=timeout_ns,
        )

    idx = tl.arange(0, poll_n)
    clamped = tl.minimum(idx, world_size - 2)
    peers = tl.where(clamped >= rank, clamped + 1, clamped).to(tl.int64)
    poll_bases = (
        tl.load(flag_ptrs_ptr + rank) if is_p2p_push else tl.load(flag_ptrs_ptr + peers)
    ).to(tl.pointer_type(tl.int64))
    poll_ptrs = poll_bases + slot_flag_off + peers * flag_row_stride + pid_i64
    ok_vec = tl.atomic_poll(
        poll_ptrs,
        step,
        sem="acquire",
        scope="sys",
        timeout_ns=timeout_ns,
    )
    return tl.min(ok_vec.to(tl.int32), axis=0) != 0


@triton.jit
def _signal_and_poll(
    flag_ptrs_ptr,
    pid,
    slot,
    step,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    flag_row_stride: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Release-store this rank's per-slot flag(s) and acquire-poll all peers for ``step``."""
    pid_i64 = tl.cast(pid, tl.int64)
    slot_flag_off = tl.cast(slot, tl.int64) * (world_size * flag_row_stride)

    if is_p2p_push:
        first_peer: tl.constexpr = 1 if rank == 0 else 0
        for peer in tl.static_range(world_size):
            if peer != rank:
                peer_flag_base = tl.load(flag_ptrs_ptr + peer).to(tl.pointer_type(tl.int64))
                peer_flag_ptr = peer_flag_base + slot_flag_off + (rank * flag_row_stride) + pid_i64
                # The first peer write issues the CTA barrier + system release fence,
                # flushing all prior mailbox writes before any peer flag becomes visible.
                if peer == first_peer:
                    tl.atomic_store(peer_flag_ptr, step, sem="release", scope="sys")
                else:
                    tl.atomic_store(peer_flag_ptr, step, sem="relaxed", scope="sys")
    else:
        my_flag_base = tl.load(flag_ptrs_ptr + rank).to(tl.pointer_type(tl.int64))
        tl.atomic_store(
            my_flag_base + slot_flag_off + (rank * flag_row_stride) + pid_i64,
            step,
            sem="release",
            scope="sys",
        )

    return _poll_peers(
        flag_ptrs_ptr,
        pid,
        slot,
        step,
        timeout_ns,
        rank,
        world_size,
        poll_n,
        flag_row_stride,
        is_p2p_push,
    )


@triton.jit
def _advance_step(state_ptr, final_step, num_blocks, single_block: tl.constexpr):
    """Advance ``state[0]`` once every CTA in the launch grid has completed."""
    if single_block:
        tl.store(state_ptr, final_step)
    else:
        done = tl.atomic_add(state_ptr + 1, tl.cast(1, tl.int64), sem="acq_rel", scope="gpu")
        if done == num_blocks - 1:
            tl.store(state_ptr + 1, tl.cast(0, tl.int64))
            tl.atomic_store(state_ptr, final_step, sem="release", scope="gpu")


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
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    if is_p2p_push:
        lane_off = slot_base_elems + rank * slot_elems
        for peer in tl.static_range(world_size):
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
def _peer_src_base(
    data_ptrs_ptr,
    hoisted_base,
    slot_base_elems,
    slot_elems,
    elem_ptr_ty: tl.constexpr,
    peer: tl.constexpr,
    world_size: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    if is_p2p_push:
        return hoisted_base + peer * slot_elems
    if world_size == 2:
        return hoisted_base
    return tl.load(data_ptrs_ptr + peer).to(elem_ptr_ty) + slot_base_elems


@triton.jit
def _personalized_dst_base(
    data_ptrs_ptr,
    my_slot_base,
    slot_base_elems,
    slot_elems,
    sub_slot_elems,
    header_elems: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    dst: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Return the mailbox write pointer for data sent by ``rank`` to ``dst != rank``."""
    if is_p2p_push:
        return (
            tl.load(data_ptrs_ptr + dst).to(elem_ptr_ty)
            + slot_base_elems
            + rank * slot_elems
            + header_elems
        )
    lane: tl.constexpr = dst if dst < rank else dst - 1
    return my_slot_base + lane * sub_slot_elems


@triton.jit
def _personalized_src_base(
    data_ptrs_ptr,
    my_slot_base,
    slot_base_elems,
    slot_elems,
    sub_slot_elems,
    header_elems: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    sender: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Return the mailbox read pointer for data sent by ``sender != rank`` to ``rank``."""
    if is_p2p_push:
        return my_slot_base + sender * slot_elems
    lane: tl.constexpr = rank if rank < sender else rank - 1
    return (
        tl.load(data_ptrs_ptr + sender).to(elem_ptr_ty)
        + slot_base_elems
        + header_elems
        + lane * sub_slot_elems
    )


@triton.jit
def _strided_row_base(
    chunk_start,
    offs,
    inner_i64,
    world_size: tl.constexpr,
    use_i64_strided: tl.constexpr,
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
def _select_i64(peer: tl.constexpr, v0, v1, v2, v3, v4, v5, v6, v7):
    val = (
        v0
        if peer == 0
        else (
            v1
            if peer == 1
            else (
                v2
                if peer == 2
                else (
                    v3
                    if peer == 3
                    else (v4 if peer == 4 else (v5 if peer == 5 else (v6 if peer == 6 else v7)))
                )
            )
        )
    )
    return tl.cast(val, tl.int64)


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
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    # Hoist fixed mailbox base outside the tile loop for p2p_push (all world sizes)
    # and 2-GPU host_mapped so inner iterations never reload data_ptrs_ptr.
    hoisted_idx: tl.constexpr = rank if (is_p2p_push or world_size != 2) else (1 - rank)
    hoisted_base = tl.load(data_ptrs_ptr + hoisted_idx).to(elem_ptr_ty) + slot_base_elems

    tile_off = pid_i64 * block_elems
    while tile_off < chunk_elems:
        offs = _tile_offs(tile_off, block_elems, vec_elems, is_vec16)
        mask = offs < chunk_elems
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
                elem_ptr_ty,
                0,
                world_size,
                is_p2p_push,
            )
        acc = tl.load(_aligned_ptrs(src0, offs, vec_elems, is_vec16), mask=mask, other=0.0).to(
            tl.float32
        )
        for peer in tl.static_range(1, world_size):
            if peer == rank:
                src_base = in_base
            else:
                src_base = _peer_src_base(
                    data_ptrs_ptr,
                    hoisted_base,
                    slot_base_elems,
                    slot_elems,
                    elem_ptr_ty,
                    peer,
                    world_size,
                    is_p2p_push,
                )
            y = tl.load(_aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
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
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    """Single-tile decode path keeping local input in registers across the peer barrier."""
    slot = base_step % num_slots
    slot_base_elems = slot * (world_size * slot_elems) if is_p2p_push else slot * slot_elems
    offs = _tile_offs(pid.to(tl.int64) * block_elems, block_elems, vec_elems, is_vec16)
    mask = offs < n_elems

    x = tl.load(_aligned_ptrs(in_ptr, offs, vec_elems, is_vec16), mask=mask, other=0.0)
    if is_p2p_push:
        lane_off = slot_base_elems + rank * slot_elems
        for peer in tl.static_range(world_size):
            if peer != rank:
                dst_base = tl.load(data_ptrs_ptr + peer).to(elem_ptr_ty) + lane_off
                tl.store(_aligned_ptrs(dst_base, offs, vec_elems, is_vec16), x, mask=mask)
    else:
        dst_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base_elems
        tl.store(_aligned_ptrs(dst_base, offs, vec_elems, is_vec16), x, mask=mask)

    ok = _signal_and_poll(
        flag_ptrs_ptr,
        pid,
        slot,
        base_step,
        timeout_ns,
        rank,
        world_size,
        poll_n,
        flag_row_stride,
        is_p2p_push,
    )
    if ok:
        # Accumulate in canonical rank order 0..world_size-1 so every GPU computes
        # bitwise-identical FP32 sums regardless of rank.
        hoisted_idx: tl.constexpr = rank if (is_p2p_push or world_size != 2) else (1 - rank)
        hoisted_base = tl.load(data_ptrs_ptr + hoisted_idx).to(elem_ptr_ty) + slot_base_elems
        if rank == 0:
            acc = x.to(tl.float32)
        else:
            src0 = _peer_src_base(
                data_ptrs_ptr,
                hoisted_base,
                slot_base_elems,
                slot_elems,
                elem_ptr_ty,
                0,
                world_size,
                is_p2p_push,
            )
            acc = tl.load(_aligned_ptrs(src0, offs, vec_elems, is_vec16), mask=mask, other=0.0).to(
                tl.float32
            )
        for peer in tl.static_range(1, world_size):
            if peer == rank:
                acc += x.to(tl.float32)
            else:
                src_base = _peer_src_base(
                    data_ptrs_ptr,
                    hoisted_base,
                    slot_base_elems,
                    slot_elems,
                    elem_ptr_ty,
                    peer,
                    world_size,
                    is_p2p_push,
                )
                y = tl.load(
                    _aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0.0
                )
                acc += y.to(tl.float32)
        tl.store(_aligned_ptrs(out_ptr, offs, vec_elems, is_vec16), acc.to(elem_ty), mask=mask)
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")


@triton.jit
def all_reduce_kernel(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    n_units,
    slot_units,
    num_chunks,
    num_blocks,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_single_tile: tl.constexpr,
    single_block: tl.constexpr,
):
    """GPU-driven FP32-accumulated SUM all-reduce over symmetric peer mailboxes.

    ``n_units`` and ``slot_units`` are expressed in 16-byte vector units when
    ``is_vec16`` is true (preserving exact 128-bit load/store vectorization) and in
    scalar elements when ``is_vec16`` is false.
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
    n_elems = tl.cast(n_units, tl.int64) * unit_scale
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale

    if is_single_tile:
        _all_reduce_single_tile(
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
            elem_ty,
            elem_ptr_ty,
            rank,
            world_size,
            poll_n,
            num_slots,
            flag_row_stride,
            block_elems,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
    else:
        pid_i64 = pid.to(tl.int64)
        grid_stride = tl.cast(num_blocks, tl.int64) * block_elems
        faulted = False
        for chunk_idx in range(num_chunks):
            if (not faulted) and (chunk_idx > 0):
                faulted = tl.load(state_ptr + 2) != 0
            if not faulted:
                step = base_step + chunk_idx
                slot = step % num_slots
                slot_base = slot * (world_size * slot_elems) if is_p2p_push else slot * slot_elems
                chunk_start = tl.cast(chunk_idx, tl.int64) * slot_elems
                chunk_elems = tl.minimum(slot_elems, n_elems - chunk_start)
                _push_chunk(
                    in_ptr + chunk_start,
                    data_ptrs_ptr,
                    chunk_elems,
                    slot_base,
                    pid_i64,
                    grid_stride,
                    slot_elems,
                    elem_ptr_ty,
                    rank,
                    world_size,
                    block_elems,
                    vec_elems,
                    is_p2p_push,
                    is_vec16,
                )
                ok = _signal_and_poll(
                    flag_ptrs_ptr,
                    pid,
                    slot,
                    step,
                    timeout_ns,
                    rank,
                    world_size,
                    poll_n,
                    flag_row_stride,
                    is_p2p_push,
                )
                if ok:
                    _reduce_chunk(
                        in_ptr + chunk_start,
                        out_ptr + chunk_start,
                        data_ptrs_ptr,
                        chunk_elems,
                        slot_base,
                        pid_i64,
                        grid_stride,
                        slot_elems,
                        elem_ty,
                        elem_ptr_ty,
                        rank,
                        world_size,
                        block_elems,
                        vec_elems,
                        is_p2p_push,
                        is_vec16,
                    )
                else:
                    tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")
                    faulted = True

    _advance_step(state_ptr, base_step + num_chunks - 1, num_blocks, single_block)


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
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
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
                    0,
                    elem_ptr_ty,
                    rank,
                    dst,
                    is_p2p_push,
                )
                _copy_chunk(
                    in_ptr + dst * shard_elems + chunk_start,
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
            row_base = _strided_row_base(chunk_start, offs, inner_i64, world_size, True)
            for dst in tl.static_range(world_size):
                if dst != rank:
                    dst_base = _personalized_dst_base(
                        data_ptrs_ptr,
                        my_slot_base,
                        slot_base,
                        slot_elems,
                        sub_slot_elems,
                        0,
                        elem_ptr_ty,
                        rank,
                        dst,
                        is_p2p_push,
                    )
                    x = tl.load(in_ptr + row_base + dst * inner_i64, mask=mask, other=0.0)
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
    shard_idx: tl.constexpr,
    world_size: tl.constexpr,
    vec_elems: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
):
    if is_outer_1:
        return tl.load(
            _aligned_ptrs(
                in_ptr + shard_idx * shard_elems + chunk_start, offs, vec_elems, is_vec16
            ),
            mask=mask,
            other=0.0,
        )
    in_offs = _strided_row_base(chunk_start, offs, inner_i64, world_size, True) + (
        shard_idx * inner_i64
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
    elem_ty: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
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
                0,
                elem_ptr_ty,
                rank,
                0,
                is_p2p_push,
            )
            acc = tl.load(_aligned_ptrs(src0, offs, vec_elems, is_vec16), mask=mask, other=0.0).to(
                tl.float32
            )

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
                    0,
                    elem_ptr_ty,
                    rank,
                    peer,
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
def reduce_scatter_kernel(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    shard_units,
    inner_elems,
    slot_units,
    sub_slot_units,
    num_chunks,
    num_blocks,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
    single_block: tl.constexpr,
):
    """GPU-driven FP32-accumulated SUM reduce-scatter in canonical rank order."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    pid_i64 = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = in_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    shard_elems = tl.cast(shard_units, tl.int64) * unit_scale
    inner_i64 = tl.cast(inner_elems, tl.int64)
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale
    sub_slot_elems = tl.cast(sub_slot_units, tl.int64) * unit_scale
    grid_stride = tl.cast(num_blocks, tl.int64) * block_elems

    faulted = False
    for chunk_idx in range(num_chunks):
        if (not faulted) and (chunk_idx > 0):
            faulted = tl.load(state_ptr + 2) != 0
        if not faulted:
            step = base_step + chunk_idx
            slot = step % num_slots
            slot_base = slot * (world_size * slot_elems) if is_p2p_push else slot * slot_elems
            chunk_start = tl.cast(chunk_idx, tl.int64) * sub_slot_elems
            chunk_elems = tl.minimum(sub_slot_elems, shard_elems - chunk_start)
            _push_scatter_chunk(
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
                elem_ptr_ty,
                rank,
                world_size,
                block_elems,
                vec_elems,
                is_p2p_push,
                is_vec16,
                is_outer_1,
            )
            ok = _signal_and_poll(
                flag_ptrs_ptr,
                pid,
                slot,
                step,
                timeout_ns,
                rank,
                world_size,
                poll_n,
                flag_row_stride,
                is_p2p_push,
            )
            if ok:
                _reduce_scatter_chunk(
                    in_ptr,
                    out_ptr + chunk_start,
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
                    elem_ty,
                    elem_ptr_ty,
                    rank,
                    world_size,
                    block_elems,
                    vec_elems,
                    is_p2p_push,
                    is_vec16,
                    is_outer_1,
                )
            else:
                tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")
                faulted = True

    _advance_step(state_ptr, base_step + num_chunks - 1, num_blocks, single_block)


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
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    use_i64_strided: tl.constexpr,
    skip_self_copy: tl.constexpr,
):
    offs = _tile_offs(sub_off, block_elems, vec_elems, is_vec16)
    mask = offs < bound
    out_ptrs = out_ptr + _strided_row_base(
        chunk_start, offs, inner_i64, world_size, use_i64_strided
    )
    for peer in tl.static_range(world_size):
        if not (skip_self_copy and peer == rank):
            if peer == rank:
                src_base = in_ptr + chunk_start
            else:
                src_base = _peer_src_base(
                    data_ptrs_ptr,
                    hoisted_base,
                    slot_base,
                    slot_bytes,
                    elem_ptr_ty,
                    peer,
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
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
    use_i64_strided: tl.constexpr,
    skip_self_copy: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    hoisted_idx: tl.constexpr = rank if (is_p2p_push or world_size != 2) else (1 - rank)
    hoisted_base = tl.load(data_ptrs_ptr + hoisted_idx).to(elem_ptr_ty) + slot_base
    if is_outer_1:
        for peer in tl.static_range(world_size):
            if not (skip_self_copy and peer == rank):
                if peer == rank:
                    src_base = in_ptr + chunk_start
                else:
                    src_base = _peer_src_base(
                        data_ptrs_ptr,
                        hoisted_base,
                        slot_base,
                        slot_bytes,
                        elem_ptr_ty,
                        peer,
                        world_size,
                        is_p2p_push,
                    )
                _copy_chunk(
                    src_base,
                    out_ptr + peer * shard_bytes + chunk_start,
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
                    elem_ptr_ty,
                    rank,
                    world_size,
                    block_elems,
                    vec_elems,
                    is_p2p_push,
                    is_vec16,
                    use_i64_strided,
                    skip_self_copy,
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
                        elem_ptr_ty,
                        rank,
                        world_size,
                        block_elems,
                        vec_elems,
                        is_p2p_push,
                        is_vec16,
                        use_i64_strided,
                        skip_self_copy,
                    )
                    sub_off += block_elems
            tile_off += grid_stride


@triton.jit
def all_gather_kernel(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    shard_units,
    inner_bytes,
    slot_units,
    num_chunks,
    num_blocks,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_outer_1: tl.constexpr,
    use_i64_strided: tl.constexpr,
    skip_self_copy: tl.constexpr,
    single_block: tl.constexpr,
):
    """GPU-driven byte-level all-gather over symmetric peer mailboxes."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    pid_i64 = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = in_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    sub_tiles: tl.constexpr = 1 if is_vec16 else 4
    shard_bytes = tl.cast(shard_units, tl.int64) * unit_scale
    inner_i64 = tl.cast(inner_bytes, tl.int64)
    slot_bytes = tl.cast(slot_units, tl.int64) * unit_scale
    grid_stride = tl.cast(num_blocks, tl.int64) * (block_elems * sub_tiles)

    faulted = False
    for chunk_idx in range(num_chunks):
        if (not faulted) and (chunk_idx > 0):
            faulted = tl.load(state_ptr + 2) != 0
        if not faulted:
            step = base_step + chunk_idx
            slot = step % num_slots
            slot_base = slot * (world_size * slot_bytes) if is_p2p_push else slot * slot_bytes
            chunk_start = tl.cast(chunk_idx, tl.int64) * slot_bytes
            chunk_bytes = tl.minimum(slot_bytes, shard_bytes - chunk_start)
            _push_chunk(
                in_ptr + chunk_start,
                data_ptrs_ptr,
                chunk_bytes,
                slot_base,
                pid_i64,
                grid_stride,
                slot_bytes,
                elem_ptr_ty,
                rank,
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
                world_size,
                poll_n,
                flag_row_stride,
                is_p2p_push,
            )
            if ok:
                _gather_chunk(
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
                    elem_ptr_ty,
                    rank,
                    world_size,
                    block_elems,
                    vec_elems,
                    is_p2p_push,
                    is_vec16,
                    is_outer_1,
                    use_i64_strided,
                    skip_self_copy,
                    sub_tiles,
                )
            else:
                tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")
                faulted = True

    _advance_step(state_ptr, base_step + num_chunks - 1, num_blocks, single_block)


@triton.jit
def broadcast_kernel(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    n_units,
    slot_units,
    num_chunks,
    num_blocks,
    timeout_ns,
    rank: tl.constexpr,
    src_rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_inplace: tl.constexpr,
    single_block: tl.constexpr,
):
    """GPU-driven byte-level broadcast from ``src_rank`` to all ranks."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    pid_i64 = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = in_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    sub_tiles: tl.constexpr = 1 if is_vec16 else 4
    n_bytes = tl.cast(n_units, tl.int64) * unit_scale
    slot_bytes = tl.cast(slot_units, tl.int64) * unit_scale
    grid_stride = tl.cast(num_blocks, tl.int64) * (block_elems * sub_tiles)

    faulted = False
    for chunk_idx in range(num_chunks):
        if (not faulted) and (chunk_idx > 0):
            faulted = tl.load(state_ptr + 2) != 0
        if not faulted:
            step = base_step + chunk_idx
            slot = step % num_slots
            slot_base = slot * (world_size * slot_bytes) if is_p2p_push else slot * slot_bytes
            chunk_start = tl.cast(chunk_idx, tl.int64) * slot_bytes
            chunk_bytes = tl.minimum(slot_bytes, n_bytes - chunk_start)

            if rank == src_rank:
                _push_chunk(
                    in_ptr + chunk_start,
                    data_ptrs_ptr,
                    chunk_bytes,
                    slot_base,
                    pid_i64,
                    grid_stride,
                    slot_bytes,
                    elem_ptr_ty,
                    rank,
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
                world_size,
                poll_n,
                flag_row_stride,
                is_p2p_push,
            )
            if ok:
                if rank == src_rank:
                    if not is_inplace:
                        _copy_chunk(
                            in_ptr + chunk_start,
                            out_ptr + chunk_start,
                            chunk_bytes,
                            pid_i64,
                            grid_stride,
                            block_elems,
                            vec_elems,
                            is_vec16,
                            sub_tiles,
                        )
                else:
                    if is_p2p_push:
                        src_base = (
                            tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty)
                            + slot_base
                            + src_rank * slot_bytes
                        )
                    else:
                        src_base = tl.load(data_ptrs_ptr + src_rank).to(elem_ptr_ty) + slot_base
                    _copy_chunk(
                        src_base,
                        out_ptr + chunk_start,
                        chunk_bytes,
                        pid_i64,
                        grid_stride,
                        block_elems,
                        vec_elems,
                        is_vec16,
                        sub_tiles,
                    )
            else:
                tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")
                faulted = True

    _advance_step(state_ptr, base_step + num_chunks - 1, num_blocks, single_block)


@triton.jit
def _write_chunks_header(
    data_ptrs_ptr,
    slot_base,
    slot_bytes,
    local_chunks,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    if is_p2p_push:
        lane_hdr_off = slot_base + rank * slot_bytes
        for dst in tl.static_range(world_size):
            if dst != rank:
                hdr_ptr = (tl.load(data_ptrs_ptr + dst) + lane_hdr_off).to(
                    tl.pointer_type(tl.int64)
                )
                tl.store(hdr_ptr, local_chunks)
    else:
        hdr_ptr = (tl.load(data_ptrs_ptr + rank) + slot_base).to(tl.pointer_type(tl.int64))
        tl.store(hdr_ptr, local_chunks)


@triton.jit
def _read_max_chunks_header(
    data_ptrs_ptr,
    slot_base,
    slot_bytes,
    total_chunks,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    for peer in tl.static_range(world_size):
        if peer != rank:
            if is_p2p_push:
                hdr_ptr = (tl.load(data_ptrs_ptr + rank) + slot_base + peer * slot_bytes).to(
                    tl.pointer_type(tl.int64)
                )
            else:
                hdr_ptr = (tl.load(data_ptrs_ptr + peer) + slot_base).to(tl.pointer_type(tl.int64))
            total_chunks = tl.maximum(total_chunks, tl.load(hdr_ptr))
    return total_chunks


@triton.jit
def _push_a2a_chunk(
    in_ptr,
    data_ptrs_ptr,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    chunk_start,
    slot_base,
    slot_bytes,
    eff_slot_bytes,
    pid_i64,
    grid_stride,
    unit_scale: tl.constexpr,
    header_bytes: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    my_slot_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base + header_bytes
    send_off = tl.cast(0, tl.int64)
    for dst in tl.static_range(world_size):
        send_len = _select_i64(dst, s0, s1, s2, s3, s4, s5, s6, s7) * unit_scale
        if dst != rank:
            rem = send_len - chunk_start
            if rem > 0:
                cbytes = tl.minimum(eff_slot_bytes, rem)
                dst_base = _personalized_dst_base(
                    data_ptrs_ptr,
                    my_slot_base,
                    slot_base,
                    slot_bytes,
                    eff_slot_bytes,
                    header_bytes,
                    elem_ptr_ty,
                    rank,
                    dst,
                    is_p2p_push,
                )
                _copy_chunk(
                    in_ptr + send_off + chunk_start,
                    dst_base,
                    cbytes,
                    pid_i64,
                    grid_stride,
                    block_elems,
                    vec_elems,
                    is_vec16,
                    sub_tiles,
                )
        send_off += send_len


@triton.jit
def _recv_a2a_chunk(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    self_send_off,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    chunk_idx,
    chunk_start,
    slot_base,
    slot_bytes,
    eff_slot_bytes,
    pid_i64,
    grid_stride,
    unit_scale: tl.constexpr,
    header_bytes: tl.constexpr,
    elem_ptr_ty: tl.constexpr,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_inplace: tl.constexpr,
    sub_tiles: tl.constexpr = 1,
):
    my_slot_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base + header_bytes
    recv_off = tl.cast(0, tl.int64)
    for src in tl.static_range(world_size):
        recv_len = _select_i64(src, r0, r1, r2, r3, r4, r5, r6, r7) * unit_scale
        if src == rank:
            if (not is_inplace) and (chunk_idx == 0) and (recv_len > 0):
                _copy_chunk(
                    in_ptr + self_send_off,
                    out_ptr + recv_off,
                    recv_len,
                    pid_i64,
                    grid_stride,
                    block_elems,
                    vec_elems,
                    is_vec16,
                    sub_tiles,
                )
        else:
            rem = recv_len - chunk_start
            if rem > 0:
                cbytes = tl.minimum(eff_slot_bytes, rem)
                src_base = _personalized_src_base(
                    data_ptrs_ptr,
                    my_slot_base,
                    slot_base,
                    slot_bytes,
                    eff_slot_bytes,
                    header_bytes,
                    elem_ptr_ty,
                    rank,
                    src,
                    is_p2p_push,
                )
                _copy_chunk(
                    src_base,
                    out_ptr + recv_off + chunk_start,
                    cbytes,
                    pid_i64,
                    grid_stride,
                    block_elems,
                    vec_elems,
                    is_vec16,
                    sub_tiles,
                )
        recv_off += recv_len


@triton.jit
def all_to_all_kernel(
    in_ptr,
    out_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    slot_units,
    eff_slot_units,
    local_num_chunks,
    num_blocks,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    is_unequal: tl.constexpr,
    is_inplace: tl.constexpr,
    single_block: tl.constexpr,
):
    """GPU-driven byte-level equal or unequal all-to-all over symmetric peer mailboxes.

    When ``is_unequal`` is true, the first 16 bytes of each mailbox slot carry each
    rank's ``local_num_chunks`` header on chunk 0 (written by CTA 0 and released by
    CTA 0's flag), so all ranks agree on ``global_num_chunks`` with zero extra barriers.
    """
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    pid_i64 = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty: tl.constexpr = in_ptr.dtype.element_ty
    elem_ptr_ty: tl.constexpr = tl.pointer_type(elem_ty)
    elem_bytes: tl.constexpr = 4 if is_vec16 else 1
    unit_scale: tl.constexpr = vec_elems if is_vec16 else 1
    sub_tiles: tl.constexpr = 1 if is_vec16 else 4
    header_elems: tl.constexpr = (16 // elem_bytes) if is_unequal else 0
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale
    eff_slot_elems = tl.cast(eff_slot_units, tl.int64) * unit_scale
    grid_stride = tl.cast(num_blocks, tl.int64) * (block_elems * sub_tiles)

    total_chunks = tl.cast(local_num_chunks, tl.int64)
    chunk_idx = tl.cast(0, tl.int64)
    faulted = False
    while chunk_idx < total_chunks:
        if (not faulted) and (chunk_idx > 0):
            faulted = tl.load(state_ptr + 2) != 0
        if faulted:
            chunk_idx = total_chunks
        else:
            step = base_step + chunk_idx
            slot = step % num_slots
            slot_base = slot * (world_size * slot_elems) if is_p2p_push else slot * slot_elems
            chunk_start = chunk_idx * eff_slot_elems

            if is_unequal and (chunk_idx == 0) and (pid == 0):
                _write_chunks_header(
                    data_ptrs_ptr,
                    slot_base * elem_bytes,
                    slot_elems * elem_bytes,
                    total_chunks,
                    rank,
                    world_size,
                    is_p2p_push,
                )

            _push_a2a_chunk(
                in_ptr,
                data_ptrs_ptr,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                chunk_start,
                slot_base,
                slot_elems,
                eff_slot_elems,
                pid_i64,
                grid_stride,
                unit_scale,
                header_elems,
                elem_ptr_ty,
                rank,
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
                world_size,
                poll_n,
                flag_row_stride,
                is_p2p_push,
            )
            # Non-zero CTAs also acquire CTA 0's peer flags on chunk 0 so peer
            # local_num_chunks headers written by peer CTA 0 are guaranteed visible.
            if is_unequal and (chunk_idx == 0) and (not single_block) and ok and (pid != 0):
                ok = _poll_peers(
                    flag_ptrs_ptr,
                    0,
                    slot,
                    step,
                    timeout_ns,
                    rank,
                    world_size,
                    poll_n,
                    flag_row_stride,
                    is_p2p_push,
                )

            if ok:
                if is_unequal and (chunk_idx == 0):
                    total_chunks = _read_max_chunks_header(
                        data_ptrs_ptr,
                        slot_base * elem_bytes,
                        slot_elems * elem_bytes,
                        total_chunks,
                        rank,
                        world_size,
                        is_p2p_push,
                    )
                self_send_off = tl.cast(0, tl.int64)
                if (not is_inplace) and (chunk_idx == 0):
                    for p in tl.static_range(rank):
                        self_send_off += _select_i64(p, s0, s1, s2, s3, s4, s5, s6, s7) * unit_scale
                _recv_a2a_chunk(
                    in_ptr,
                    out_ptr,
                    data_ptrs_ptr,
                    self_send_off,
                    r0,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                    r6,
                    r7,
                    chunk_idx,
                    chunk_start,
                    slot_base,
                    slot_elems,
                    eff_slot_elems,
                    pid_i64,
                    grid_stride,
                    unit_scale,
                    header_elems,
                    elem_ptr_ty,
                    rank,
                    world_size,
                    block_elems,
                    vec_elems,
                    is_p2p_push,
                    is_vec16,
                    is_inplace,
                    sub_tiles,
                )
                chunk_idx += 1
            else:
                tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")
                faulted = True
                chunk_idx = total_chunks

    _advance_step(state_ptr, base_step + total_chunks - 1, num_blocks, single_block)


@triton.jit
def barrier_kernel(
    flag_ptrs_ptr,
    state_ptr,
    timeout_ns,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    poll_n: tl.constexpr,
    num_slots: tl.constexpr,
    flag_row_stride: tl.constexpr,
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
        world_size,
        poll_n,
        flag_row_stride,
        is_p2p_push,
    )
    if ok:
        tl.store(state_ptr, step)
    else:
        tl.atomic_store(state_ptr + 2, step, sem="release", scope="gpu")


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _personalized_sub_slot_bytes(
    slot_bytes: int,
    world_size: int,
    *,
    is_p2p_push: bool,
    header_bytes: int = 0,
) -> int:
    """Return 16-byte-aligned per-peer payload capacity inside one ring slot."""
    usable = slot_bytes - header_bytes
    if is_p2p_push:
        return usable
    return ((usable // (world_size - 1)) // 16) * 16


def launch_all_reduce(
    inp: torch.Tensor,
    result: torch.Tensor,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    max_blocks: int,
    is_p2p_push: bool,
    timeout_ns: int,
) -> None:
    """Launch ``all_reduce_kernel`` on ``inp.device`` with 128-bit vector scheduling."""
    n_elems = inp.numel()
    elem_bytes = inp.element_size()
    vec_elems = 16 // elem_bytes
    # 4 warps = 128 threads; each thread handles one 128-bit vector (16 bytes) per tile.
    block_elems = 128 * vec_elems
    slot_elems = slot_bytes // elem_bytes
    num_chunks = _cdiv(n_elems, slot_elems)
    first_chunk_elems = min(n_elems, slot_elems)
    num_blocks = min(max_blocks, max(1, _cdiv(first_chunk_elems, block_elems)))

    is_vec16 = (
        (inp.data_ptr() % 16 == 0) and (result.data_ptr() % 16 == 0) and (n_elems % vec_elems == 0)
    )
    n_units = n_elems // vec_elems if is_vec16 else n_elems
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems
    is_single_tile = num_chunks == 1 and n_elems <= num_blocks * block_elems
    poll_n = _next_power_of_2(world_size - 1)

    with device_context(inp.device):
        all_reduce_kernel[(num_blocks,)](
            inp,
            result,
            data_ptrs,
            flag_ptrs,
            state,
            n_units,
            slot_units,
            num_chunks,
            num_blocks,
            timeout_ns,
            rank=rank,
            world_size=world_size,
            poll_n=poll_n,
            num_slots=num_slots,
            flag_row_stride=flag_row_stride,
            block_elems=block_elems,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_single_tile=is_single_tile,
            single_block=num_blocks == 1,
            num_warps=4,
        )


def launch_reduce_scatter(
    inp: torch.Tensor,
    result: torch.Tensor,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    outer: int,
    inner: int,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    max_blocks: int,
    is_p2p_push: bool,
    timeout_ns: int,
) -> None:
    """Launch ``reduce_scatter_kernel`` on ``inp.device``."""
    shard_elems = result.numel()
    elem_bytes = inp.element_size()
    vec_elems = 16 // elem_bytes
    block_elems = 128 * vec_elems
    slot_elems = slot_bytes // elem_bytes
    sub_slot_bytes = _personalized_sub_slot_bytes(slot_bytes, world_size, is_p2p_push=is_p2p_push)
    sub_slot_elems = sub_slot_bytes // elem_bytes
    num_chunks = _cdiv(shard_elems, sub_slot_elems)
    first_chunk_elems = min(shard_elems, sub_slot_elems)
    num_blocks = min(max_blocks, max(1, _cdiv(first_chunk_elems, block_elems)))

    is_outer_1 = outer == 1
    is_vec16 = (
        (result.data_ptr() % 16 == 0)
        and (shard_elems % vec_elems == 0)
        and ((not is_outer_1) or (inp.data_ptr() % 16 == 0))
    )
    shard_units = shard_elems // vec_elems if is_vec16 else shard_elems
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems
    sub_slot_units = sub_slot_elems // vec_elems if is_vec16 else sub_slot_elems
    poll_n = _next_power_of_2(world_size - 1)

    with device_context(inp.device):
        reduce_scatter_kernel[(num_blocks,)](
            inp,
            result,
            data_ptrs,
            flag_ptrs,
            state,
            shard_units,
            inner,
            slot_units,
            sub_slot_units,
            num_chunks,
            num_blocks,
            timeout_ns,
            rank=rank,
            world_size=world_size,
            poll_n=poll_n,
            num_slots=num_slots,
            flag_row_stride=flag_row_stride,
            block_elems=block_elems,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_outer_1=is_outer_1,
            single_block=num_blocks == 1,
            num_warps=4,
        )


def _prepare_byte_views(
    inp_u8: torch.Tensor,
    result_u8: torch.Tensor,
    *,
    is_vec16: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int, bool]:
    """Return ``(inp_view, result_view, byte_unit, vec_elems, is_vec16)`` for byte-copy kernels."""
    if (
        is_vec16
        and inp_u8.storage_offset() % _VEC16_ELEM_BYTES == 0
        and result_u8.storage_offset() % _VEC16_ELEM_BYTES == 0
    ):
        return inp_u8.view(torch.int32), result_u8.view(torch.int32), 16, _VEC16_VEC_ELEMS, True
    return inp_u8, result_u8, 1, 1, False


def launch_all_gather(
    inp: torch.Tensor,
    result: torch.Tensor,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    outer: int,
    inner_bytes: int,
    skip_self_copy: bool,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    max_blocks: int,
    is_p2p_push: bool,
    timeout_ns: int,
) -> None:
    """Launch ``all_gather_kernel`` on ``inp.device`` over aligned ``int32`` or ``uint8`` views."""
    inp_u8 = inp.reshape(-1).view(torch.uint8)
    result_u8 = result.reshape(-1).view(torch.uint8)
    shard_bytes = inp_u8.numel()
    num_chunks = _cdiv(shard_bytes, slot_bytes)
    first_chunk_bytes = min(shard_bytes, slot_bytes)
    num_blocks = min(max_blocks, max(1, _cdiv(first_chunk_bytes, _TILE_BYTES)))

    is_outer_1 = outer == 1
    can_vec16 = (
        (inp_u8.data_ptr() % 16 == 0)
        and (shard_bytes % 16 == 0)
        and (
            (result_u8.data_ptr() % 16 == 0)
            if is_outer_1
            else (
                result_u8.data_ptr() % _VEC16_ELEM_BYTES == 0
                and inner_bytes % _VEC16_ELEM_BYTES == 0
            )
        )
    )
    inp_view, result_view, byte_unit, vec_elems, is_vec16 = _prepare_byte_views(
        inp_u8, result_u8, is_vec16=can_vec16
    )
    elem_bytes = _VEC16_ELEM_BYTES if is_vec16 else 1
    shard_units = shard_bytes // byte_unit
    slot_units = slot_bytes // byte_unit
    inner_elems = inner_bytes // elem_bytes
    use_i64_strided = (not is_outer_1) and (
        (shard_bytes // elem_bytes) + _BYTE_BLOCK_ELEMS >= (1 << 31)
    )
    poll_n = _next_power_of_2(world_size - 1)

    with device_context(inp.device):
        all_gather_kernel[(num_blocks,)](
            inp_view,
            result_view,
            data_ptrs,
            flag_ptrs,
            state,
            shard_units,
            inner_elems,
            slot_units,
            num_chunks,
            num_blocks,
            timeout_ns,
            rank=rank,
            world_size=world_size,
            poll_n=poll_n,
            num_slots=num_slots,
            flag_row_stride=flag_row_stride,
            block_elems=_BYTE_BLOCK_ELEMS,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_outer_1=is_outer_1,
            use_i64_strided=use_i64_strided,
            skip_self_copy=skip_self_copy,
            single_block=num_blocks == 1,
            num_warps=4,
        )


def launch_broadcast(
    inp: torch.Tensor,
    result: torch.Tensor,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    src_rank: int,
    is_inplace: bool,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    max_blocks: int,
    is_p2p_push: bool,
    timeout_ns: int,
) -> None:
    """Launch ``broadcast_kernel`` on ``inp.device`` over ``int32`` (aligned) or ``uint8`` views."""
    inp_u8 = inp.reshape(-1).view(torch.uint8)
    result_u8 = result.reshape(-1).view(torch.uint8)
    n_bytes = inp_u8.numel()
    num_chunks = _cdiv(n_bytes, slot_bytes)
    first_chunk_bytes = min(n_bytes, slot_bytes)
    num_blocks = min(max_blocks, max(1, _cdiv(first_chunk_bytes, _TILE_BYTES)))

    can_vec16 = (
        (inp_u8.data_ptr() % 16 == 0) and (result_u8.data_ptr() % 16 == 0) and (n_bytes % 16 == 0)
    )
    inp_view, result_view, byte_unit, vec_elems, is_vec16 = _prepare_byte_views(
        inp_u8, result_u8, is_vec16=can_vec16
    )
    poll_n = _next_power_of_2(world_size - 1)

    with device_context(inp.device):
        broadcast_kernel[(num_blocks,)](
            inp_view,
            result_view,
            data_ptrs,
            flag_ptrs,
            state,
            n_bytes // byte_unit,
            slot_bytes // byte_unit,
            num_chunks,
            num_blocks,
            timeout_ns,
            rank=rank,
            src_rank=src_rank,
            world_size=world_size,
            poll_n=poll_n,
            num_slots=num_slots,
            flag_row_stride=flag_row_stride,
            block_elems=_BYTE_BLOCK_ELEMS,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_inplace=is_inplace,
            single_block=num_blocks == 1,
            num_warps=4,
        )


def launch_all_to_all(
    inp: torch.Tensor,
    result: torch.Tensor,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    send_bytes: Sequence[int],
    recv_bytes: Sequence[int],
    is_unequal: bool,
    is_inplace: bool,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    max_blocks: int,
    is_p2p_push: bool,
    timeout_ns: int,
) -> None:
    """Launch ``all_to_all_kernel`` on ``inp.device`` over aligned ``int32`` or ``uint8`` views."""
    inp_u8 = inp.reshape(-1).view(torch.uint8)
    result_u8 = result.reshape(-1).view(torch.uint8)
    header_bytes = _UNEQUAL_HEADER_BYTES if is_unequal else 0
    eff_slot_bytes = _personalized_sub_slot_bytes(
        slot_bytes,
        world_size,
        is_p2p_push=is_p2p_push,
        header_bytes=header_bytes,
    )

    if is_unequal:
        peer_sizes = [send_bytes[p] for p in range(world_size) if p != rank] + [
            recv_bytes[p] for p in range(world_size) if p != rank
        ]
        max_peer_bytes = max(peer_sizes, default=0)
        local_num_chunks = max(1, _cdiv(max_peer_bytes, eff_slot_bytes))
        # Derive grid size strictly from shared mailbox specs so every rank launches
        # the exact same num_blocks regardless of asymmetric split sizes.
        num_blocks = min(max_blocks, max(1, _cdiv(eff_slot_bytes, _TILE_BYTES)))
    else:
        shard_bytes = send_bytes[0]
        local_num_chunks = _cdiv(shard_bytes, eff_slot_bytes)
        first_chunk_bytes = min(shard_bytes, eff_slot_bytes)
        num_blocks = min(max_blocks, max(1, _cdiv(first_chunk_bytes, _TILE_BYTES)))

    can_vec16 = (
        (inp_u8.numel() == 0 or inp_u8.data_ptr() % 16 == 0)
        and (result_u8.numel() == 0 or result_u8.data_ptr() % 16 == 0)
        and all(b % 16 == 0 for b in send_bytes)
        and all(b % 16 == 0 for b in recv_bytes)
    )
    inp_view, result_view, byte_unit, vec_elems, is_vec16 = _prepare_byte_views(
        inp_u8, result_u8, is_vec16=can_vec16
    )
    s_padded = [*(b // byte_unit for b in send_bytes), *([0] * (8 - world_size))]
    r_padded = [*(b // byte_unit for b in recv_bytes), *([0] * (8 - world_size))]
    poll_n = _next_power_of_2(world_size - 1)

    with device_context(inp.device):
        all_to_all_kernel[(num_blocks,)](
            inp_view,
            result_view,
            data_ptrs,
            flag_ptrs,
            state,
            *s_padded,
            *r_padded,
            slot_bytes // byte_unit,
            eff_slot_bytes // byte_unit,
            local_num_chunks,
            num_blocks,
            timeout_ns,
            rank=rank,
            world_size=world_size,
            poll_n=poll_n,
            num_slots=num_slots,
            flag_row_stride=flag_row_stride,
            block_elems=_BYTE_BLOCK_ELEMS,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_unequal=is_unequal,
            is_inplace=is_inplace,
            single_block=num_blocks == 1,
            num_warps=4,
        )


def launch_barrier(
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    num_slots: int,
    flag_row_stride: int,
    is_p2p_push: bool,
    timeout_ns: int,
) -> None:
    """Launch ``barrier_kernel`` on ``device``."""
    poll_n = _next_power_of_2(world_size - 1)
    with device_context(device):
        barrier_kernel[(1,)](
            flag_ptrs,
            state,
            timeout_ns,
            rank=rank,
            world_size=world_size,
            poll_n=poll_n,
            num_slots=num_slots,
            flag_row_stride=flag_row_stride,
            is_p2p_push=is_p2p_push,
            num_warps=1,
        )

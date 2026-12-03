"""Shared GPU-driven Triton collective kernels (NVIDIA CUDA & AMD ROCm).

Uses non-RMW system-scope primitives (``tl.atomic_store`` with ``sem="release",
scope="sys"`` and ``tl.atomic_poll`` with ``sem="acquire", scope="sys"``) over
single-writer per-(slot, sender, block) ``int64`` flags so consumer GPUs and consumer
motherboards never execute PCIe read-modify-write atomics.

All per-rank and per-call runtime parameters (``rank``, ``num_blocks``, ``num_chunks``,
sizes, strides, ``skip_self_copy``, ``timeout_ns``) are passed as unspecialized runtime
scalars (``do_not_specialize``) so every ``CollectiveMailbox`` compiles a small closed
set of rank-agnostic, shape-invariant binaries.
"""

# Triton JIT kernels use Triton DSL types and launch-only kwargs (e.g. num_warps).
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import os
import threading
from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

_TILE_BYTES = 2048  # 128 threads * 16 bytes (128-bit vector per thread)
_VEC16_ELEM_BYTES = 4  # int32 view for 16-byte-aligned byte-copy collectives
_VEC16_VEC_ELEMS = 4  # 4 * int32 = 16 bytes (128-bit)
_BYTE_BLOCK_ELEMS = 512  # 512 * int32 = 2048 bytes (aligned), 512 * uint8 = 512 bytes (unaligned)

_LOAD_LOCKS_GUARD = threading.Lock()
_DEVICE_LOAD_LOCKS: dict[int, threading.Lock] = {}
_LOADED_KERNELS: set[tuple[object, ...]] = set()


def _device_load_lock(device_index: int) -> threading.Lock:
    lock = _DEVICE_LOAD_LOCKS.get(device_index)
    if lock is not None:
        return lock
    with _LOAD_LOCKS_GUARD:
        return _DEVICE_LOAD_LOCKS.setdefault(device_index, threading.Lock())


def _launch_kernel(
    kernel: object,
    *,
    device: torch.device,
    grid: tuple[int, ...],
    args: tuple[object, ...],
    constexprs: dict[str, object],
    num_warps: int,
    warmup_only: bool = False,
) -> None:
    """Compile/load once per device under a lock, then launch on ``device``.

    NVIDIA's ``cuModuleLoadData`` synchronizes the entire CUDA context across streams,
    and Triton's ``JITFunction.run`` does not lock cold compile/module-load calls.
    Serializing cold ``warmup`` + handle initialization per device guarantees that
    concurrent same-device streams never load a module while a peer kernel is already
    spinning in ``tl.atomic_poll``.
    """
    ptr_dtypes = tuple(
        arg.dtype if isinstance(arg, torch.Tensor) else arg
        for arg in args
        if isinstance(arg, (torch.Tensor, torch.dtype))
    )
    with device_context(device):
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        key = (
            os.getpid(),
            dev_idx,
            id(kernel),
            ptr_dtypes,
            tuple(sorted(constexprs.items())),
            num_warps,
        )
        if key not in _LOADED_KERNELS:
            with _device_load_lock(dev_idx):
                if key not in _LOADED_KERNELS:
                    compiled = kernel.warmup(*args, grid=grid, num_warps=num_warps, **constexprs)
                    if compiled is not None:
                        _ = compiled.run  # Force _init_handles() -> load_binary without launching.
                        _LOADED_KERNELS.add(key)
        if not warmup_only:
            kernel[grid](*args, num_warps=num_warps, **constexprs)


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
    rank,
    flag_row_stride,
    world_size: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Acquire-poll all peer flags for ``(slot, pid)`` until they reach ``step``."""
    pid_i64 = tl.cast(pid, tl.int64)
    stride_i64 = tl.cast(flag_row_stride, tl.int64)
    slot_flag_off = tl.cast(slot, tl.int64) * (world_size * stride_i64)

    if world_size == 2:
        other_rank = 1 - rank
        poll_base = (
            tl.load(flag_ptrs_ptr + rank) if is_p2p_push else tl.load(flag_ptrs_ptr + other_rank)
        ).to(tl.pointer_type(tl.int64))
        return tl.atomic_poll(
            poll_base + slot_flag_off + (tl.cast(other_rank, tl.int64) * stride_i64) + pid_i64,
            step,
            sem="acquire",
            scope="sys",
            timeout_ns=timeout_ns,
        )

    # world_size in {3, 4} -> 2 or 3 peers; 4-lane vector covers all peers cleanly.
    idx = tl.arange(0, 4)
    clamped = tl.minimum(idx, world_size - 2)
    peers = tl.where(clamped >= rank, clamped + 1, clamped).to(tl.int64)
    poll_bases = (
        tl.load(flag_ptrs_ptr + rank) if is_p2p_push else tl.load(flag_ptrs_ptr + peers)
    ).to(tl.pointer_type(tl.int64))
    poll_ptrs = poll_bases + slot_flag_off + peers * stride_i64 + pid_i64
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
    rank,
    flag_row_stride,
    world_size: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    """Release-store this rank's per-slot flag(s) and acquire-poll all peers for ``step``."""
    pid_i64 = tl.cast(pid, tl.int64)
    rank_i64 = tl.cast(rank, tl.int64)
    stride_i64 = tl.cast(flag_row_stride, tl.int64)
    slot_flag_off = tl.cast(slot, tl.int64) * (world_size * stride_i64)

    if is_p2p_push:
        if world_size == 2:
            peer_flag_base = tl.load(flag_ptrs_ptr + (1 - rank)).to(tl.pointer_type(tl.int64))
            tl.atomic_store(
                peer_flag_base + slot_flag_off + (rank_i64 * stride_i64) + pid_i64,
                step,
                sem="release",
                scope="sys",
            )
        else:
            first_peer = tl.where(rank == 0, 1, 0)
            for peer in tl.static_range(world_size):
                if peer != rank:
                    peer_flag_base = tl.load(flag_ptrs_ptr + peer).to(tl.pointer_type(tl.int64))
                    peer_flag_ptr = (
                        peer_flag_base + slot_flag_off + (rank_i64 * stride_i64) + pid_i64
                    )
                    # The first peer write issues the CTA barrier + system release fence,
                    # flushing all prior mailbox writes before any peer flag becomes visible.
                    if peer == first_peer:
                        tl.atomic_store(peer_flag_ptr, step, sem="release", scope="sys")
                    else:
                        tl.atomic_store(peer_flag_ptr, step, sem="relaxed", scope="sys")
    else:
        my_flag_base = tl.load(flag_ptrs_ptr + rank).to(tl.pointer_type(tl.int64))
        tl.atomic_store(
            my_flag_base + slot_flag_off + (rank_i64 * stride_i64) + pid_i64,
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
        flag_row_stride,
        world_size,
        is_p2p_push,
    )


@triton.jit
def _advance_step(state_ptr, final_step, num_blocks):
    """Advance ``state[0]`` once every CTA in the launch grid has completed."""
    if num_blocks == 1:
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
def _peer_src_base(
    data_ptrs_ptr,
    hoisted_base,
    slot_base_elems,
    slot_elems,
    peer,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    is_p2p_push: tl.constexpr,
):
    if is_p2p_push:
        return hoisted_base + tl.cast(peer, tl.int64) * slot_elems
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
def _all_reduce_single_chunk_exchange(
    in_base,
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
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    """Load local slice, publish into peer mailbox slot, and acquire-poll peers."""
    slot = base_step % num_slots
    slot_base_elems = slot * (world_size * slot_elems) if is_p2p_push else slot * slot_elems
    x = tl.load(_aligned_ptrs(in_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
    if is_p2p_push:
        lane_off = slot_base_elems + tl.cast(rank, tl.int64) * slot_elems + row_slot_off
        if world_size == 2:
            dst_base = tl.load(data_ptrs_ptr + (1 - rank)).to(elem_ptr_ty) + lane_off
            tl.store(_aligned_ptrs(dst_base, offs, vec_elems, is_vec16), x, mask=mask)
        else:
            for peer in tl.static_range(world_size):
                if peer != rank:
                    dst_base = tl.load(data_ptrs_ptr + peer).to(elem_ptr_ty) + lane_off
                    tl.store(_aligned_ptrs(dst_base, offs, vec_elems, is_vec16), x, mask=mask)
    else:
        dst_base = tl.load(data_ptrs_ptr + rank).to(elem_ptr_ty) + slot_base_elems + row_slot_off
        tl.store(_aligned_ptrs(dst_base, offs, vec_elems, is_vec16), x, mask=mask)

    ok = _signal_and_poll(
        flag_ptrs_ptr,
        pid,
        slot,
        base_step,
        timeout_ns,
        rank,
        flag_row_stride,
        world_size,
        is_p2p_push,
    )
    return ok, x, slot_base_elems + row_slot_off


@triton.jit
def _all_reduce_canonical_sum(
    x,
    data_ptrs_ptr,
    slot_base_row,
    offs,
    mask,
    slot_elems,
    rank,
    elem_ptr_ty: tl.constexpr,
    world_size: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
):
    """Accumulate ``x`` and all peer mailbox slices in canonical rank order ``0..W-1``."""
    if is_p2p_push or world_size == 2:
        hoisted_idx = rank if is_p2p_push else (1 - rank)
        hoisted_base = tl.load(data_ptrs_ptr + hoisted_idx).to(elem_ptr_ty) + slot_base_row
    else:
        hoisted_base = tl.load(data_ptrs_ptr).to(elem_ptr_ty) + slot_base_row
    if world_size == 2:
        other_base = _peer_src_base(
            data_ptrs_ptr,
            hoisted_base,
            slot_base_row,
            slot_elems,
            1 - rank,
            elem_ptr_ty,
            world_size,
            is_p2p_push,
        )
        y = tl.load(_aligned_ptrs(other_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
        return x.to(tl.float32) + y.to(tl.float32)

    if rank == 0:
        acc = x.to(tl.float32)
    else:
        src0 = _peer_src_base(
            data_ptrs_ptr,
            hoisted_base,
            slot_base_row,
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
            y = x
        else:
            src_base = _peer_src_base(
                data_ptrs_ptr,
                hoisted_base,
                slot_base_row,
                slot_elems,
                peer,
                elem_ptr_ty,
                world_size,
                is_p2p_push,
            )
            y = tl.load(_aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
        acc += y.to(tl.float32)
    return acc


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
def chunked_collective_kernel(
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
def barrier_kernel(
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


_FUSED_ROW_MAX_WIDTH = 8192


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
    ),
)
def all_reduce_fused_rows_kernel(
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
):
    """Single-CTA-per-row fused ``all_reduce (+ residual_add) (+ rms_norm)`` for decode."""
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
        # Round reduced sum to x.dtype before epilogue to match unfused all_reduce + rms_norm.
        vals = acc.to(elem_ty).to(tl.float32)
        if has_residual:
            r_row_off = row * sr_row
            r_vals = tl.load(res_ptr + r_row_off + offs, mask=mask, other=0.0).to(tl.float32)
            h_vals = (vals + r_vals).to(res_ptr.dtype.element_ty)
            tl.store(res_ptr + r_row_off + offs, h_vals, mask=mask)
            vals = h_vals.to(tl.float32)
        if has_rms_norm:
            vals = tl.where(mask, vals, 0.0)
            inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=0) / row_width.to(tl.float32) + eps)
            vals = vals * inv_rms
            if has_norm_weight:
                w_offs = offs if w_is_unit_stride else (offs * sw)
                w_vals = tl.load(w_ptr + w_offs, mask=mask, other=0.0).to(tl.float32)
                if has_norm_weight_offset:
                    w_vals = w_vals + weight_offset
                vals = vals * w_vals
            if has_norm_gate:
                g_row_off = row * sg_row
                g_vals = tl.load(gate_ptr + g_row_off + offs, mask=mask, other=0.0).to(tl.float32)
                g_act = tl.sigmoid(g_vals) if gate_is_sigmoid else (g_vals * tl.sigmoid(g_vals))
                vals = vals * g_act
        if store_out:
            tl.store(
                _aligned_ptrs(out_ptr + x_row_off, offs, vec_elems, is_vec16),
                vals.to(out_ptr.dtype.element_ty),
                mask=mask,
            )
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")

    _advance_step(state_ptr, base_step, rows)


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def can_fuse_all_reduce_rows(
    rows: int,
    row_width: int,
    elem_bytes: int,
    *,
    slot_bytes: int,
    max_blocks: int,
) -> bool:
    """Return whether a ``[rows, row_width]`` payload fits the 1-CTA-per-row fused path."""
    if rows <= 0 or row_width <= 0 or rows > max_blocks or row_width > _FUSED_ROW_MAX_WIDTH:
        return False
    vec_elems = 16 // elem_bytes
    row_stride_slot = _cdiv(row_width, vec_elems) * vec_elems
    return rows * row_stride_slot * elem_bytes <= slot_bytes


def _fused_row_block_and_warps(row_width: int) -> tuple[int, int]:
    block_k = max(128, _next_power_of_2(row_width))
    if block_k <= 256:
        return block_k, 2
    if block_k <= 1024:
        return block_k, 4
    if block_k <= 4096:
        return block_k, 8
    return block_k, 16


def _personalized_sub_slot_bytes(
    slot_bytes: int,
    world_size: int,
    *,
    is_p2p_push: bool,
) -> int:
    """Return 16-byte-aligned per-peer payload capacity inside one ring slot."""
    if is_p2p_push:
        return slot_bytes
    return ((slot_bytes // (world_size - 1)) // 16) * 16


def _chunked_constexprs(
    *,
    op_kind: str,
    world_size: int,
    num_slots: int,
    block_elems: int,
    vec_elems: int,
    is_p2p_push: bool,
    is_vec16: bool,
    is_outer_1: bool = True,
    is_single_tile: bool = False,
) -> dict[str, object]:
    return {
        "op_kind": op_kind,
        "world_size": world_size,
        "num_slots": num_slots,
        "block_elems": block_elems,
        "vec_elems": vec_elems,
        "is_p2p_push": is_p2p_push,
        "is_vec16": is_vec16,
        "is_outer_1": is_outer_1,
        "is_single_tile": is_single_tile,
    }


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
    warmup_only: bool = False,
) -> None:
    """Launch ``chunked_collective_kernel`` (all-reduce) with 128-bit vector scheduling."""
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

    _launch_kernel(
        chunked_collective_kernel,
        device=inp.device,
        grid=(num_blocks,),
        args=(
            inp,
            result,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            n_units,
            0,
            slot_units,
            0,
            num_chunks,
            num_blocks,
            flag_row_stride,
            timeout_ns,
            False,
            False,
        ),
        constexprs=_chunked_constexprs(
            op_kind="all_reduce",
            world_size=world_size,
            num_slots=num_slots,
            block_elems=block_elems,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_single_tile=is_single_tile,
        ),
        num_warps=4,
        warmup_only=warmup_only,
    )


def launch_all_reduce_fused_rows(
    inp_2d: torch.Tensor,
    result_2d: torch.Tensor,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    residual_2d: torch.Tensor | None,
    has_rms_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    norm_weight_offset: float,
    norm_gate_2d: torch.Tensor | None,
    norm_gate_type: str,
    store_out: bool,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    is_p2p_push: bool,
    timeout_ns: int,
    warmup_only: bool = False,
) -> None:
    """Launch ``all_reduce_fused_rows_kernel`` (1 CTA/row) on ``inp_2d.device``."""
    rows, row_width = inp_2d.shape
    elem_bytes = inp_2d.element_size()
    vec_elems = 16 // elem_bytes
    slot_elems = slot_bytes // elem_bytes
    row_slot_units = _cdiv(row_width, vec_elems)
    block_k, num_warps = _fused_row_block_and_warps(row_width)

    is_vec16 = (
        (inp_2d.data_ptr() % 16 == 0)
        and ((not store_out) or (result_2d.data_ptr() % 16 == 0))
        and (row_width % vec_elems == 0)
    )
    row_units = row_width // vec_elems if is_vec16 else row_width
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems

    has_residual = residual_2d is not None
    has_norm_weight = has_rms_norm and norm_weight is not None
    has_norm_weight_offset = has_norm_weight and norm_weight_offset != 0.0
    has_norm_gate = has_rms_norm and norm_gate_2d is not None

    res_arg = residual_2d if residual_2d is not None else result_2d
    w_arg = norm_weight if norm_weight is not None else inp_2d
    g_arg = norm_gate_2d if norm_gate_2d is not None else inp_2d
    sr_row = residual_2d.stride(0) if residual_2d is not None else row_width
    sw = norm_weight.stride(0) if norm_weight is not None else 0
    sg_row = norm_gate_2d.stride(0) if norm_gate_2d is not None else row_width

    _launch_kernel(
        all_reduce_fused_rows_kernel,
        device=inp_2d.device,
        grid=(rows,),
        args=(
            inp_2d,
            res_arg,
            w_arg,
            g_arg,
            result_2d,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            rows,
            row_units,
            slot_units,
            row_slot_units,
            flag_row_stride,
            sr_row,
            sw,
            sg_row,
            norm_eps,
            norm_weight_offset,
            timeout_ns,
        ),
        constexprs={
            "world_size": world_size,
            "num_slots": num_slots,
            "block_k": block_k,
            "vec_elems": vec_elems,
            "is_p2p_push": is_p2p_push,
            "is_vec16": is_vec16,
            "has_residual": has_residual,
            "has_rms_norm": has_rms_norm,
            "has_norm_weight": has_norm_weight,
            "has_norm_weight_offset": has_norm_weight_offset,
            "w_is_unit_stride": sw == 1,
            "has_norm_gate": has_norm_gate,
            "gate_is_sigmoid": norm_gate_type == "sigmoid",
            "store_out": store_out,
        },
        num_warps=num_warps,
        warmup_only=warmup_only,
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
    warmup_only: bool = False,
) -> None:
    """Launch ``chunked_collective_kernel`` (reduce-scatter) on ``inp.device``."""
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

    _launch_kernel(
        chunked_collective_kernel,
        device=inp.device,
        grid=(num_blocks,),
        args=(
            inp,
            result,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            shard_units,
            inner,
            slot_units,
            sub_slot_units,
            num_chunks,
            num_blocks,
            flag_row_stride,
            timeout_ns,
            False,
            False,
        ),
        constexprs=_chunked_constexprs(
            op_kind="reduce_scatter",
            world_size=world_size,
            num_slots=num_slots,
            block_elems=block_elems,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_outer_1=is_outer_1,
        ),
        num_warps=4,
        warmup_only=warmup_only,
    )


def _as_flat_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Return a unit-stride 1-D ``uint8`` alias without copying caller storage.

    Singleton dimensions can have non-unit strides while still reporting
    ``is_contiguous() == True``; normalizing the flat stride to ``(1,)`` keeps
    ``.view(torch.uint8)`` valid for 0-D, empty, and singleton tensors alike.
    """
    return tensor.as_strided((tensor.numel(),), (1,), tensor.storage_offset()).view(torch.uint8)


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
    warmup_only: bool = False,
) -> None:
    """Launch ``chunked_collective_kernel`` (all-gather) over ``int32`` or ``uint8`` views."""
    inp_u8 = _as_flat_u8(inp)
    result_u8 = _as_flat_u8(result)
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

    _launch_kernel(
        chunked_collective_kernel,
        device=inp.device,
        grid=(num_blocks,),
        args=(
            inp_view,
            result_view,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            shard_units,
            inner_elems,
            slot_units,
            0,
            num_chunks,
            num_blocks,
            flag_row_stride,
            timeout_ns,
            use_i64_strided,
            skip_self_copy,
        ),
        constexprs=_chunked_constexprs(
            op_kind="all_gather",
            world_size=world_size,
            num_slots=num_slots,
            block_elems=_BYTE_BLOCK_ELEMS,
            vec_elems=vec_elems,
            is_p2p_push=is_p2p_push,
            is_vec16=is_vec16,
            is_outer_1=is_outer_1,
        ),
        num_warps=4,
        warmup_only=warmup_only,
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
    warmup_only: bool = False,
) -> None:
    """Launch ``barrier_kernel`` on ``device``."""
    _launch_kernel(
        barrier_kernel,
        device=device,
        grid=(1,),
        args=(flag_ptrs, state, rank, flag_row_stride, timeout_ns),
        constexprs={
            "world_size": world_size,
            "num_slots": num_slots,
            "is_p2p_push": is_p2p_push,
        },
        num_warps=1,
        warmup_only=warmup_only,
    )


def _warmup_chunked_variant(
    *,
    device: torch.device,
    dtype: torch.dtype,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    flag_row_stride: int,
    constexprs: dict[str, object],
) -> None:
    _launch_kernel(
        chunked_collective_kernel,
        device=device,
        grid=(1,),
        args=(
            dtype,
            dtype,
            data_ptrs,
            flag_ptrs,
            state,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            flag_row_stride,
            0,
            False,
            False,
        ),
        constexprs=constexprs,
        num_warps=4,
        warmup_only=True,
    )


def warmup_mailbox_kernels(
    *,
    device: torch.device,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    world_size: int,
    num_slots: int,
    flag_row_stride: int,
    is_p2p_push: bool,
    ops: Sequence[str],
    dtypes: Sequence[torch.dtype],
    include_unaligned: bool,
) -> None:
    """Precompile and load all reachable plain collective Triton modules for a mailbox.

    Compiles using Triton ``MockTensor`` dtypes and initializes device module handles
    without allocating dummy GPU buffers, launching kernels, or mutating mailbox state.
    """
    vec16_flags = (True, False) if include_unaligned else (True,)
    shared_kwargs = {
        "world_size": world_size,
        "num_slots": num_slots,
        "is_p2p_push": is_p2p_push,
    }

    for op in ops:
        if op == "barrier":
            _launch_kernel(
                barrier_kernel,
                device=device,
                grid=(1,),
                args=(flag_ptrs, state, 0, flag_row_stride, 0),
                constexprs=dict(shared_kwargs),
                num_warps=1,
                warmup_only=True,
            )
            continue

        if op == "all_gather":
            variants = [
                (
                    torch.int32 if is_vec16 else torch.uint8,
                    _chunked_constexprs(
                        op_kind="all_gather",
                        block_elems=_BYTE_BLOCK_ELEMS,
                        vec_elems=_VEC16_VEC_ELEMS if is_vec16 else 1,
                        is_vec16=is_vec16,
                        is_outer_1=is_outer_1,
                        **shared_kwargs,
                    ),
                )
                for is_vec16 in vec16_flags
                for is_outer_1 in (True, False)
            ]
        else:
            flag_key = "is_single_tile" if op == "all_reduce" else "is_outer_1"
            variants = [
                (
                    dtype,
                    _chunked_constexprs(
                        op_kind=op,
                        block_elems=128 * (16 // dtype.itemsize),
                        vec_elems=16 // dtype.itemsize,
                        is_vec16=is_vec16,
                        **{flag_key: mode_flag},
                        **shared_kwargs,
                    ),
                )
                for dtype in dtypes
                for is_vec16 in vec16_flags
                for mode_flag in (True, False)
            ]

        for variant_dtype, constexprs in variants:
            _warmup_chunked_variant(
                device=device,
                dtype=variant_dtype,
                data_ptrs=data_ptrs,
                flag_ptrs=flag_ptrs,
                state=state,
                flag_row_stride=flag_row_stride,
                constexprs=constexprs,
            )

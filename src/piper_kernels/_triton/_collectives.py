"""Shared Layer 0 Triton collective-exchange primitives and serialized kernel loader.

Provides non-RMW system-scope mailbox exchange building blocks
(``tl.atomic_store`` / ``tl.atomic_poll``) and per-device serialized Triton
module loading so both ``collectives/`` and fused quantized input-preparation
kernels in ``weights/`` share one implementation without crossing domain layers.
"""

# Triton JIT helpers use Triton DSL types and launch-only kwargs (e.g. num_warps).
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import os
import threading

import torch
import triton
import triton.language as tl

from .runtime import device_context

_FUSED_ROW_MAX_WIDTH = 8192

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

"""Shared GPU-driven Triton collective kernels (NVIDIA CUDA & AMD ROCm).

Uses non-RMW system-scope primitives (``tl.atomic_store`` with ``sem="release",
scope="sys"`` and ``tl.atomic_poll`` with ``sem="acquire", scope="sys"``) over
single-writer per-(slot, sender, block) ``int64`` flags so consumer GPUs and consumer
motherboards never execute PCIe read-modify-write atomics.
"""

# Triton JIT kernels use Triton DSL types and launch-only kwargs (e.g. num_warps).
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context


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
    pid_i64 = pid.to(tl.int64)
    slot_flag_off = slot.to(tl.int64) * (world_size * flag_row_stride)
    other_rank: tl.constexpr = 1 - rank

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
def _copy_chunk(
    src_base,
    dst_base,
    chunk_elems,
    pid_i64,
    grid_stride,
    block_elems: tl.constexpr,
    vec_elems: tl.constexpr,
    is_vec16: tl.constexpr,
):
    tile_off = pid_i64 * block_elems
    while tile_off < chunk_elems:
        offs = _tile_offs(tile_off, block_elems, vec_elems, is_vec16)
        mask = offs < chunk_elems
        x = tl.load(_aligned_ptrs(src_base, offs, vec_elems, is_vec16), mask=mask, other=0.0)
        tl.store(
            _aligned_ptrs(dst_base, offs, vec_elems, is_vec16),
            x,
            mask=mask,
            cache_modifier=".cs",
        )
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

    final_step = base_step + num_chunks - 1
    if single_block:
        tl.store(state_ptr, final_step)
    else:
        done = tl.atomic_add(state_ptr + 1, tl.cast(1, tl.int64), sem="acq_rel", scope="gpu")
        if done == num_blocks - 1:
            tl.store(state_ptr + 1, tl.cast(0, tl.int64))
            tl.atomic_store(state_ptr, final_step, sem="release", scope="gpu")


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

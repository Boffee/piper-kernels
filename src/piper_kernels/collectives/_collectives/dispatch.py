"""Host chunking, warmup, and ``device_context`` kernel launch orchestration for collectives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton.language as tl

from piper_kernels._norm import norm_impl, plan_mod_launch, unpack_input_norm_launch_args
from piper_kernels._triton.runtime import cdiv, device_context, launch_serialized_kernel
from piper_kernels._tuning import row_reduction_num_warps

from .kernels import (
    collective_all_reduce_fused_rows_kernel,
    collective_barrier_kernel,
    collective_chunked_kernel,
)
from .validation import AllReduceEpilogue, as_2d_view, can_view_2d_unit_last

_TILE_BYTES = 2048  # 128 threads * 16 bytes (128-bit vector per thread)
_VEC16_ELEM_BYTES = 4  # int32 view for 16-byte-aligned byte-copy collectives
_VEC16_VEC_ELEMS = 4  # 4 * int32 = 16 bytes (128-bit)
_BYTE_BLOCK_ELEMS = 512  # 512 * int32 = 2048 bytes (aligned), 512 * uint8 = 512 bytes (unaligned)


@dataclass(frozen=True, slots=True)
class MailboxLaunchContext:
    """Validated per-launch mailbox buffer pointers, geometry, and runtime options."""

    device: torch.device
    data_ptrs: torch.Tensor
    flag_ptrs: torch.Tensor
    state: torch.Tensor
    rank: int
    world_size: int
    slot_bytes: int
    num_slots: int
    flag_row_stride: int
    max_blocks: int
    is_p2p_push: bool
    timeout_ns: int = 0
    warmup_only: bool = False


def triton_has_collective_primitives() -> bool:
    """Return whether the installed Triton exposes ``atomic_store`` and ``atomic_poll``."""
    return hasattr(tl, "atomic_store") and hasattr(tl, "atomic_poll")


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _fused_row_block_and_warps(row_width: int) -> tuple[int, int]:
    block_k = max(128, _next_power_of_2(row_width))
    return block_k, row_reduction_num_warps(block_k)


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


def _launch_collective_kernel(
    kernel: object,
    *,
    device: torch.device,
    grid: tuple[int, ...],
    args: tuple[object, ...],
    constexprs: dict[str, object],
    num_warps: int,
    warmup_only: bool,
) -> None:
    with device_context(device):
        launch_serialized_kernel(
            kernel,
            device=device,
            grid=grid,
            args=args,
            constexprs=constexprs,
            num_warps=num_warps,
            warmup_only=warmup_only,
        )


def launch_all_reduce(
    inp: torch.Tensor,
    result: torch.Tensor,
    ctx: MailboxLaunchContext,
) -> None:
    """Launch ``collective_chunked_kernel`` (all-reduce) with 128-bit vector scheduling."""
    n_elems = inp.numel()
    elem_bytes = inp.element_size()
    vec_elems = 16 // elem_bytes
    # 4 warps = 128 threads; each thread handles one 128-bit vector (16 bytes) per tile.
    block_elems = 128 * vec_elems
    slot_elems = ctx.slot_bytes // elem_bytes
    num_chunks = cdiv(n_elems, slot_elems)
    first_chunk_elems = min(n_elems, slot_elems)
    num_blocks = min(ctx.max_blocks, max(1, cdiv(first_chunk_elems, block_elems)))

    is_vec16 = (
        (inp.data_ptr() % 16 == 0) and (result.data_ptr() % 16 == 0) and (n_elems % vec_elems == 0)
    )
    n_units = n_elems // vec_elems if is_vec16 else n_elems
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems
    is_single_tile = num_chunks == 1 and n_elems <= num_blocks * block_elems

    _launch_collective_kernel(
        collective_chunked_kernel,
        device=inp.device,
        grid=(num_blocks,),
        args=(
            inp,
            result,
            ctx.data_ptrs,
            ctx.flag_ptrs,
            ctx.state,
            ctx.rank,
            n_units,
            0,
            slot_units,
            0,
            num_chunks,
            num_blocks,
            ctx.flag_row_stride,
            ctx.timeout_ns,
            False,
            False,
        ),
        constexprs=_chunked_constexprs(
            op_kind="all_reduce",
            world_size=ctx.world_size,
            num_slots=ctx.num_slots,
            block_elems=block_elems,
            vec_elems=vec_elems,
            is_p2p_push=ctx.is_p2p_push,
            is_vec16=is_vec16,
            is_single_tile=is_single_tile,
        ),
        num_warps=4,
        warmup_only=ctx.warmup_only,
    )


def _prepare_fused_gate_2d(
    gate: torch.Tensor | None,
    rows: int,
    hidden_dim: int,
    *,
    warmup_only: bool,
) -> torch.Tensor | None:
    if gate is None:
        return None
    if can_view_2d_unit_last(gate):
        return as_2d_view(gate, rows, hidden_dim)
    if warmup_only:
        return torch.empty((rows, hidden_dim), dtype=gate.dtype, device=gate.device)
    return as_2d_view(gate.contiguous(), rows, hidden_dim)


def launch_all_reduce_fused_rows(
    inp: torch.Tensor,
    out_tensor: torch.Tensor | None,
    ctx: MailboxLaunchContext,
    epilogue: AllReduceEpilogue,
    *,
    rows: int,
    hidden_dim: int,
) -> torch.Tensor | None:
    """Try 1-CTA/row ``collective_all_reduce_fused_rows_kernel``; return ``None`` to fall back."""
    norm = epilogue.norm
    if norm is not None and norm._affine_ref is not None and norm._affine_ref.ndim == 2:
        return None
    inp_2d = as_2d_view(inp, rows, hidden_dim)
    mod_plan = plan_mod_launch(norm, tuple(inp.shape[:-1]), inp_2d)
    if mod_plan is None:
        return None
    result = out_tensor if out_tensor is not None else torch.empty_like(inp)
    result_2d = as_2d_view(result, rows, hidden_dim)
    residual_2d = (
        None if epilogue.residual is None else as_2d_view(epilogue.residual, rows, hidden_dim)
    )
    norm_gate_2d = _prepare_fused_gate_2d(
        None if norm is None else norm._gate, rows, hidden_dim, warmup_only=ctx.warmup_only
    )
    store_out = not epilogue.out_is_residual

    elem_bytes = inp_2d.element_size()
    vec_elems = 16 // elem_bytes
    slot_elems = ctx.slot_bytes // elem_bytes
    row_slot_units = cdiv(hidden_dim, vec_elems)
    block_k, num_warps = _fused_row_block_and_warps(hidden_dim)

    is_vec16 = (
        (inp_2d.data_ptr() % 16 == 0)
        and ((not store_out) or (result_2d.data_ptr() % 16 == 0))
        and (hidden_dim % vec_elems == 0)
    )
    row_units = hidden_dim // vec_elems if is_vec16 else hidden_dim
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems

    has_residual = residual_2d is not None
    in_args = unpack_input_norm_launch_args(epilogue.input_norm, inp_2d)

    has_norm = norm is not None
    is_layer_norm = has_norm and norm is not None and norm.name == "layer"
    norm_weight = None if norm is None else norm._weight
    norm_bias = None if norm is None else norm._bias
    norm_eps = 1e-6 if norm is None else norm._eps_value
    norm_weight_offset = 0.0 if norm is None else norm._weight_offset_value
    norm_gate_type = "silu" if norm is None else norm._gate_type
    norm_before_gate = True if norm is None else norm._norm_before_gate
    has_norm_weight = has_norm and norm_weight is not None
    has_norm_bias = has_norm and norm_bias is not None
    has_norm_gate = has_norm and norm_gate_2d is not None

    res_arg = residual_2d if residual_2d is not None else result_2d
    w_arg = norm_weight if norm_weight is not None else inp_2d
    b_arg = norm_bias if norm_bias is not None else inp_2d
    g_arg = norm_gate_2d if norm_gate_2d is not None else inp_2d
    sr_row = residual_2d.stride(0) if residual_2d is not None else hidden_dim
    sw = norm_weight.stride(0) if norm_weight is not None else 0
    sb = norm_bias.stride(0) if norm_bias is not None else 0
    sg_row = norm_gate_2d.stride(0) if norm_gate_2d is not None else hidden_dim
    affine_unit_stride = (
        (not in_args.has_weight or in_args.is_unit_stride)
        and (not in_args.has_bias or in_args.bias_is_unit_stride)
        and (norm_weight is None or sw == 1)
        and (norm_bias is None or sb == 1)
    )

    _launch_collective_kernel(
        collective_all_reduce_fused_rows_kernel,
        device=inp_2d.device,
        grid=(rows,),
        args=(
            inp_2d,
            res_arg,
            w_arg,
            b_arg,
            g_arg,
            mod_plan.scale,
            mod_plan.shift,
            mod_plan.indices,
            result_2d,
            ctx.data_ptrs,
            ctx.flag_ptrs,
            ctx.state,
            ctx.rank,
            rows,
            int(mod_plan.num_cond),
            row_units,
            slot_units,
            row_slot_units,
            ctx.flag_row_stride,
            sr_row,
            sw,
            sb,
            sg_row,
            int(mod_plan.scale_row_stride),
            int(mod_plan.shift_row_stride),
            int(mod_plan.repeat),
            int(mod_plan.period),
            norm_eps,
            norm_weight_offset,
            mod_plan.scale_offset,
            ctx.timeout_ns,
            in_args.weight,
            in_args.stride,
            in_args.bias,
            in_args.bias_stride,
            in_args.eps,
            in_args.weight_offset,
        ),
        constexprs={
            "world_size": ctx.world_size,
            "num_slots": ctx.num_slots,
            "block_k": block_k,
            "vec_elems": vec_elems,
            "is_p2p_push": ctx.is_p2p_push,
            "is_vec16": is_vec16,
            "has_residual": has_residual,
            "has_norm": has_norm,
            "is_layer_norm": is_layer_norm,
            "has_norm_weight": has_norm_weight,
            "has_norm_bias": has_norm_bias,
            "has_norm_gate": has_norm_gate,
            "gate_is_sigmoid": norm_gate_type == "sigmoid",
            "has_mod_scale": has_norm and mod_plan.has_scale,
            "has_mod_shift": has_norm and mod_plan.has_shift,
            "mod_is_indexed": mod_plan.is_indexed,
            "mod_python_indexing": mod_plan.python_indexing,
            "mod_has_repeat": mod_plan.has_repeat,
            "mod_has_period": mod_plan.has_period,
            "store_out": store_out,
            "norm_before_gate": norm_before_gate,
            "has_input_norm": in_args.has_input_norm,
            "input_norm_is_layer": in_args.is_layer_norm,
            "has_input_norm_weight": in_args.has_weight,
            "has_input_norm_bias": in_args.has_bias,
            "affine_unit_stride": affine_unit_stride,
        },
        num_warps=num_warps,
        warmup_only=ctx.warmup_only,
    )
    return result


def run_all_reduce_epilogue_fallback(
    inp: torch.Tensor,
    out_tensor: torch.Tensor | None,
    ctx: MailboxLaunchContext,
    epilogue: AllReduceEpilogue,
) -> torch.Tensor:
    """Run chunked ``all_reduce`` followed by residual/norm epilogue for non-fused shapes."""
    # Reduce into a fresh buffer so residual/input aliasing is never clobbered before adding.
    reduced = torch.empty_like(inp)
    launch_all_reduce(inp, reduced, ctx)
    if ctx.warmup_only:
        return out_tensor if out_tensor is not None else reduced
    direct_out = (
        epilogue.residual
        if (epilogue.norm is None and epilogue.out_is_residual)
        else (out_tensor if (out_tensor is not None and out_tensor.is_contiguous()) else None)
    )
    result = norm_impl(
        reduced,
        epilogue.norm,
        residual=epilogue.residual,
        input_norm=epilogue.input_norm,
        out=direct_out,
    )
    if epilogue.residual is not None:
        torch.autograd.graph.increment_version(epilogue.residual)
    if out_tensor is not None:
        if result is out_tensor:
            if not epilogue.out_is_residual:
                torch.autograd.graph.increment_version(out_tensor)
            return out_tensor
        if not epilogue.out_is_residual:
            out_tensor.copy_(result)
        return out_tensor
    return result


def launch_reduce_scatter(
    inp: torch.Tensor,
    result: torch.Tensor,
    ctx: MailboxLaunchContext,
    *,
    outer: int,
    inner: int,
) -> None:
    """Launch ``collective_chunked_kernel`` (reduce-scatter) on ``inp.device``."""
    shard_elems = result.numel()
    elem_bytes = inp.element_size()
    vec_elems = 16 // elem_bytes
    block_elems = 128 * vec_elems
    slot_elems = ctx.slot_bytes // elem_bytes
    sub_slot_bytes = _personalized_sub_slot_bytes(
        ctx.slot_bytes, ctx.world_size, is_p2p_push=ctx.is_p2p_push
    )
    sub_slot_elems = sub_slot_bytes // elem_bytes
    num_chunks = cdiv(shard_elems, sub_slot_elems)
    first_chunk_elems = min(shard_elems, sub_slot_elems)
    num_blocks = min(ctx.max_blocks, max(1, cdiv(first_chunk_elems, block_elems)))

    is_outer_1 = outer == 1
    is_vec16 = (
        (result.data_ptr() % 16 == 0)
        and (shard_elems % vec_elems == 0)
        and ((not is_outer_1) or (inp.data_ptr() % 16 == 0))
    )
    shard_units = shard_elems // vec_elems if is_vec16 else shard_elems
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems
    sub_slot_units = sub_slot_elems // vec_elems if is_vec16 else sub_slot_elems

    _launch_collective_kernel(
        collective_chunked_kernel,
        device=inp.device,
        grid=(num_blocks,),
        args=(
            inp,
            result,
            ctx.data_ptrs,
            ctx.flag_ptrs,
            ctx.state,
            ctx.rank,
            shard_units,
            inner,
            slot_units,
            sub_slot_units,
            num_chunks,
            num_blocks,
            ctx.flag_row_stride,
            ctx.timeout_ns,
            False,
            False,
        ),
        constexprs=_chunked_constexprs(
            op_kind="reduce_scatter",
            world_size=ctx.world_size,
            num_slots=ctx.num_slots,
            block_elems=block_elems,
            vec_elems=vec_elems,
            is_p2p_push=ctx.is_p2p_push,
            is_vec16=is_vec16,
            is_outer_1=is_outer_1,
        ),
        num_warps=4,
        warmup_only=ctx.warmup_only,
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
    ctx: MailboxLaunchContext,
    *,
    outer: int,
    inner_bytes: int,
    skip_self_copy: bool,
) -> None:
    """Launch ``collective_chunked_kernel`` (all-gather) over ``int32`` or ``uint8`` views."""
    inp_u8 = _as_flat_u8(inp)
    result_u8 = _as_flat_u8(result)
    shard_bytes = inp_u8.numel()
    num_chunks = cdiv(shard_bytes, ctx.slot_bytes)
    first_chunk_bytes = min(shard_bytes, ctx.slot_bytes)
    num_blocks = min(ctx.max_blocks, max(1, cdiv(first_chunk_bytes, _TILE_BYTES)))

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
    slot_units = ctx.slot_bytes // byte_unit
    inner_elems = inner_bytes // elem_bytes
    use_i64_strided = (not is_outer_1) and (
        (shard_bytes // elem_bytes) + _BYTE_BLOCK_ELEMS >= (1 << 31)
    )

    _launch_collective_kernel(
        collective_chunked_kernel,
        device=inp.device,
        grid=(num_blocks,),
        args=(
            inp_view,
            result_view,
            ctx.data_ptrs,
            ctx.flag_ptrs,
            ctx.state,
            ctx.rank,
            shard_units,
            inner_elems,
            slot_units,
            0,
            num_chunks,
            num_blocks,
            ctx.flag_row_stride,
            ctx.timeout_ns,
            use_i64_strided,
            skip_self_copy,
        ),
        constexprs=_chunked_constexprs(
            op_kind="all_gather",
            world_size=ctx.world_size,
            num_slots=ctx.num_slots,
            block_elems=_BYTE_BLOCK_ELEMS,
            vec_elems=vec_elems,
            is_p2p_push=ctx.is_p2p_push,
            is_vec16=is_vec16,
            is_outer_1=is_outer_1,
        ),
        num_warps=4,
        warmup_only=ctx.warmup_only,
    )


def launch_barrier(ctx: MailboxLaunchContext) -> None:
    """Launch ``collective_barrier_kernel`` on ``ctx.device``."""
    _launch_collective_kernel(
        collective_barrier_kernel,
        device=ctx.device,
        grid=(1,),
        args=(ctx.flag_ptrs, ctx.state, ctx.rank, ctx.flag_row_stride, ctx.timeout_ns),
        constexprs={
            "world_size": ctx.world_size,
            "num_slots": ctx.num_slots,
            "is_p2p_push": ctx.is_p2p_push,
        },
        num_warps=1,
        warmup_only=ctx.warmup_only,
    )


def _warmup_chunked_variant(
    ctx: MailboxLaunchContext,
    *,
    dtype: torch.dtype,
    constexprs: dict[str, object],
) -> None:
    _launch_collective_kernel(
        collective_chunked_kernel,
        device=ctx.device,
        grid=(1,),
        args=(
            dtype,
            dtype,
            ctx.data_ptrs,
            ctx.flag_ptrs,
            ctx.state,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            ctx.flag_row_stride,
            0,
            False,
            False,
        ),
        constexprs=constexprs,
        num_warps=4,
        warmup_only=True,
    )


def warmup_mailbox_kernels(
    ctx: MailboxLaunchContext,
    *,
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
        "world_size": ctx.world_size,
        "num_slots": ctx.num_slots,
        "is_p2p_push": ctx.is_p2p_push,
    }

    for op in ops:
        if op == "barrier":
            _launch_collective_kernel(
                collective_barrier_kernel,
                device=ctx.device,
                grid=(1,),
                args=(ctx.flag_ptrs, ctx.state, 0, ctx.flag_row_stride, 0),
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
            _warmup_chunked_variant(ctx, dtype=variant_dtype, constexprs=constexprs)


__all__ = [
    "MailboxLaunchContext",
    "launch_all_gather",
    "launch_all_reduce",
    "launch_all_reduce_fused_rows",
    "launch_barrier",
    "launch_reduce_scatter",
    "run_all_reduce_epilogue_fallback",
    "triton_has_collective_primitives",
    "warmup_mailbox_kernels",
]

"""Shared host Triton launchers wrapped in ``device_context`` for Unified K64 Piper Attention."""

# Triton JIT launcher kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch
import triton
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels._grid import select_block_grid
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    dispatch as qk_quantization,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    kernels as qk_quantization_kernels,
)

from .contracts import (
    MEAN_ROUTING,
    TILE_ROWS,
    MinmaxScorePlan,
    PreparedAttentionOperands,
    value_storage_shape,
)
from .kernels import (
    MAX_MERGE_WAVES,
    MERGE_STRIDE_FIELDS,
    REDUCE_NUM_WARPS,
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    piper_merge_two_waves_kernel,
    sparse_piper_block_summary_kernel,
    sparse_piper_minmax_scores_kernel,
    sparse_piper_quantize_query_with_summary_kernel,
    sparse_piper_quantize_value_per_tile_kernel,
    sparse_piper_scatter_force_block_bits_kernel,
    sparse_piper_single_load_radix_select_packed_routes_kernel,
    sparse_piper_tiled_radix_select_packed_routes_kernel,
)
from .validation import coalesce_4d_strides, normalize_shared_force_blocks, valid_block_rows

_DEFAULT_SCORE_PLAN = MinmaxScorePlan(32, 64, 16)
_FUSED_QK_WARPS = {64: 2, 128: 4, 256: 4}

type LaunchPreparationKernels = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float, PreparedAttentionOperands],
    None,
]


class _JitKernel(Protocol):
    arg_names: list[str]


def _compile_pointer_attrs(
    arg_names: list[str],
    signature: dict[str, str],
) -> dict[tuple[int, ...], list[list[object]]]:
    """Attach live pointer divisibility and 32-bit range attrs for offline Triton compile."""
    ptr_attrs: list[list[object]] = [["tt.divisibility", 16], ["tt.pointer_range", 32]]
    return {
        (idx,): list(ptr_attrs)
        for idx, name in enumerate(arg_names)
        if isinstance(ty := signature.get(name), str) and ty.startswith("*")
    }


def _build_triton_source(
    kernel: _JitKernel,
    *,
    constants: dict[str, object],
    overrides: dict[str, str],
) -> ASTSource:
    """Construct a Triton ASTSource with i32 defaults and pointer attrs."""
    arg_names: list[str] = list(kernel.arg_names)
    sig: dict[str, str] = {name: "i32" for name in arg_names if name not in constants}
    sig.update(overrides)
    attrs: Any = _compile_pointer_attrs(arg_names, sig)
    jit_fn: Any = kernel
    return ASTSource(jit_fn, sig, constexprs=constants, attrs=attrs)


def select_single_load_block_k(sparse_key_blocks: int) -> int | None:
    """Choose a power-of-two single-load radix width when rows fit without spilling."""
    for block_k in SINGLE_LOAD_BLOCK_SIZES:
        if sparse_key_blocks <= block_k:
            return block_k
    return None


def build_force_block_bitmask(
    ids: torch.Tensor,
    counts: torch.Tensor,
    sparse_key_blocks: int,
) -> torch.Tensor:
    """Pack active IDs; membership is shared by every batch and query head."""
    ids, counts = normalize_shared_force_blocks(ids, counts)
    with device_context(ids.device):
        mask = torch.zeros(
            (ids.shape[0], triton.cdiv(sparse_key_blocks, 32)),
            dtype=torch.int32,
            device=ids.device,
        )
        if ids.numel():
            sparse_piper_scatter_force_block_bits_kernel[(triton.cdiv(ids.numel(), 256),)](
                ids,
                counts,
                mask,
                ids.shape[1],
                mask.shape[1],
                ids.shape[0],
                256,  # pyright: ignore[reportArgumentType]
            )
    return mask


def tiled_radix_select_packed_routes(
    scores: torch.Tensor,
    routes: torch.Tensor,
    head_keep_blocks: torch.Tensor,
    route_head_offsets: torch.Tensor,
    *,
    query_block_offset: int,
    force_block_mask: torch.Tensor | None = None,
) -> None:
    """Write exact stable FP32 top-k routes directly into packed UINT16 storage."""
    if scores.ndim != 4 or scores.stride(-1) != 1 or scores.dtype != torch.float32:
        raise ValueError("tiled radix selection requires rank-four FP32 scores with dense keys")
    if routes.ndim != 3 or routes.dtype != torch.uint16 or not routes.is_contiguous():
        raise ValueError(
            "packed tiled radix selection requires contiguous rank-three uint16 routes"
        )
    if (
        head_keep_blocks.ndim != 1
        or head_keep_blocks.shape[0] != scores.shape[1]
        or head_keep_blocks.dtype != torch.int32
        or head_keep_blocks.device != routes.device
        or not head_keep_blocks.is_contiguous()
    ):
        raise ValueError("tiled head keep blocks must be a contiguous device int32 head vector")
    if (
        route_head_offsets.shape != (scores.shape[1] + 1,)
        or route_head_offsets.dtype != torch.int32
        or route_head_offsets.device != routes.device
        or not route_head_offsets.is_contiguous()
    ):
        raise ValueError("packed tiled route head offsets must be a contiguous device int32 vector")
    if scores.device != routes.device or scores.device.type != "cuda":
        raise ValueError("tiled scores and routes must share a CUDA device")
    if not 0 <= query_block_offset <= routes.shape[1] - scores.shape[2]:
        raise ValueError("tiled query range must fit the packed route output")
    if routes.shape[0] != scores.shape[0]:
        raise ValueError("tiled scores and packed routes must share the batch dimension")
    batch, heads, query_blocks, sparse_key_blocks = scores.shape
    if force_block_mask is not None and (
        force_block_mask.shape != (routes.shape[1], triton.cdiv(sparse_key_blocks, 32))
        or force_block_mask.dtype is not torch.int32
        or force_block_mask.device != scores.device
        or not force_block_mask.is_contiguous()
    ):
        raise ValueError("forced membership must use contiguous INT32 [query_blocks,key_words]")
    common_args = (
        scores,
        routes,
        head_keep_blocks,
        route_head_offsets,
        head_keep_blocks if force_block_mask is None else force_block_mask,
        sparse_key_blocks,
        query_block_offset,
        scores.stride(0),
        scores.stride(1),
        scores.stride(2),
        routes.stride(0),
        routes.stride(1),
        routes.stride(2),
        0 if force_block_mask is None else force_block_mask.stride(0),
    )
    has_force = force_block_mask is not None
    single_load_block_k = select_single_load_block_k(sparse_key_blocks)
    with device_context(scores.device):
        if single_load_block_k is not None:
            sparse_piper_single_load_radix_select_packed_routes_kernel[
                (query_blocks, heads, batch)
            ](
                *common_args,
                block_k=single_load_block_k,
                has_force=has_force,
                num_warps=4,
                num_stages=1,
            )
        else:
            sparse_piper_tiled_radix_select_packed_routes_kernel[(query_blocks, heads, batch)](
                *common_args,
                selector_tile=SELECTOR_TILE,
                has_force=has_force,
                num_warps=4,
                num_stages=1,
            )


def minmax_scores(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    *,
    score_scale: float | None = None,
    plan: MinmaxScorePlan = _DEFAULT_SCORE_PLAN,
) -> torch.Tensor:
    """Contract validated D128/D256 summaries into one contiguous FP32 score tensor."""
    batch, heads, query_blocks, head_dim = query_summary.shape
    key_blocks = key_primary.shape[2]
    output = query_summary.new_empty((batch, heads, query_blocks, key_blocks))
    with device_context(query_summary.device):
        sparse_piper_minmax_scores_kernel[
            (
                triton.cdiv(query_blocks, plan.block_m),
                triton.cdiv(key_blocks, plan.block_n),
                batch * heads,
            )
        ](
            query_summary,
            key_primary,
            key_aux,
            output,
            query_blocks,
            key_blocks,
            heads,
            heads // key_primary.shape[1],
            *query_summary.stride()[:3],
            *key_primary.stride()[:3],
            *key_aux.stride()[:3],
            1.0 if score_scale is None else score_scale,
            has_score_scale=score_scale is not None,
            head_dim=head_dim,
            block_m=plan.block_m,
            block_n=plan.block_n,
            block_k=plan.block_k,
            num_warps=4,
            num_stages=1,
            **lds_only_fence_options(plan.lds_only_fences),
        )
    return output


def sequence_block_summaries(
    query: torch.Tensor,
    key: torch.Tensor,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summarize validated compact or valid-front padded Q/K blocks on GPU."""
    batch, heads, query_rows, head_dim = query.shape
    key_rows = key.shape[2]
    query_blocks = (query_rows + TILE_ROWS - 1) // TILE_ROWS
    key_blocks = (key_rows + TILE_ROWS - 1) // TILE_ROWS
    query_summary = torch.empty(
        (batch, heads, query_blocks, head_dim),
        device=query.device,
        dtype=torch.float32,
    )
    key_primary = torch.empty(
        (batch, key.shape[1], key_blocks, head_dim),
        device=key.device,
        dtype=torch.float32,
    )
    mean_pool_summary = routing_mode == MEAN_ROUTING
    key_aux = (
        torch.empty((batch, key.shape[1], 0, head_dim), device=key.device, dtype=torch.float32)
        if mean_pool_summary
        else torch.empty_like(key_primary)
    )

    with device_context(query.device):

        def launch(
            sequence: torch.Tensor,
            primary: torch.Tensor,
            aux: torch.Tensor,
            *,
            is_query: bool,
        ) -> None:
            logical_rows = sequence.shape[2]
            logical_blocks = (logical_rows + TILE_ROWS - 1) // TILE_ROWS
            grid, heads_inner = select_block_grid(sequence, logical_blocks)
            sparse_piper_block_summary_kernel[grid](
                sequence,
                primary,
                aux,
                sequence if block_lengths is None else block_lengths,
                logical_block_count=logical_blocks,
                logical_row_count=logical_rows,
                stride_ib=sequence.stride(0),
                stride_ih=sequence.stride(1),
                stride_il=TILE_ROWS * sequence.stride(2),
                stride_ir=sequence.stride(2),
                heads=sequence.shape[1],
                heads_inner=heads_inner,
                block_rows=TILE_ROWS,
                head_dim=head_dim,
                query_summary=is_query,
                mean_pool_summary=mean_pool_summary,
                mask_block_lengths=block_lengths is not None,
                mask_ragged_tail=block_lengths is None and logical_rows % TILE_ROWS != 0,
                num_warps=4,
                num_stages=1,
            )

        launch(query, query_summary, query_summary, is_query=True)
        launch(key, key_primary, key_aux, is_query=False)
        return query_summary, key_primary, key_aux


def _launch_triton_fused_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    scale: float,
    operands: PreparedAttentionOperands,
) -> None:
    """Launch fused Q/K quantization + min/max summary Triton kernels."""
    assert operands.query_summary is not None
    assert operands.key_summary is not None
    assert operands.key_aux is not None
    heads = query.shape[1]
    kv_heads = key.shape[1]
    head_dim = query.shape[-1]
    sequence_length = operands.logical_sequence_length
    storage_sequence_length = operands.key.shape[2]
    blocks = storage_sequence_length // TILE_ROWS
    block_lengths = operands.block_lengths
    lengths_or_placeholder = block_lengths if block_lengths is not None else operands.key_scale
    query_grid, query_heads_inner = select_block_grid(query, blocks)
    key_grid, key_heads_inner = select_block_grid(key, blocks)
    with device_context(query.device):
        sparse_piper_quantize_query_with_summary_kernel[query_grid](
            query,
            operands.query,
            operands.query_scale,
            operands.query_summary,
            lengths_or_placeholder,
            sequence_length,
            storage_sequence_length,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            heads,
            query_heads_inner,
            scale,
            mask_block_lengths=block_lengths is not None,
            head_dim=head_dim,
            block_m=TILE_ROWS,
            num_warps=_FUSED_QK_WARPS[head_dim],
        )
        qk_quantization_kernels.sage_quantize_key_tile_centered_per_block_kernel[key_grid](
            key,
            operands.key,
            operands.key_scale,
            operands.key_center,
            operands.key_center_scale,
            lengths_or_placeholder,
            sequence_length,
            storage_sequence_length,
            blocks,
            key.stride(0),
            key.stride(1),
            key.stride(2),
            operands.key.stride(0),
            operands.key.stride(1),
            operands.key.stride(2),
            operands.key_scale.stride(0),
            operands.key_scale.stride(1),
            kv_heads,
            key_heads_inner,
            mask_block_lengths=block_lengths is not None,
            head_dim=head_dim,
            block_n=TILE_ROWS,
            key_summary_ptr=operands.key_summary,
            key_aux_ptr=operands.key_aux,
            sparse_key_blocks=operands.sparse_key_blocks,
            emit_summaries=True,
            num_warps=_FUSED_QK_WARPS[head_dim],
        )


def _launch_triton_value(
    combined_value: torch.Tensor,
    operands: PreparedAttentionOperands,
) -> None:
    """Launch per-K64-tile Triton V mean-centering and 5-D packing kernel."""
    _batch, kv_heads, logical_sequence_length, head_dim = combined_value.shape
    tile_count = operands.value_mean.shape[2]
    block_lengths = operands.block_lengths
    value_grid, value_heads_inner = select_block_grid(combined_value, tile_count)
    with device_context(combined_value.device):
        sparse_piper_quantize_value_per_tile_kernel[value_grid](
            combined_value,
            operands.value_mean,
            operands.value_scale_multiplier,
            operands.value,
            block_lengths if block_lengths is not None else operands.value_scale_multiplier,
            logical_sequence_length,
            combined_value.stride(0),
            combined_value.stride(1),
            combined_value.stride(2),
            kv_heads,
            value_heads_inner,
            head_dim=head_dim,
            block_n=TILE_ROWS,
            mask_block_lengths=block_lengths is not None,
            num_warps=4,
        )


def prepare_sparse_piper_operands(
    query: torch.Tensor,
    scale: float,
    *,
    sparse_key_blocks: int,
    combined_key: torch.Tensor,
    combined_value: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    emit_summaries: bool = False,
    launch_kernels: LaunchPreparationKernels | None = None,
) -> PreparedAttentionOperands:
    """Allocate Unified K64 storage once and dispatch backend quantization kernels."""
    batch, kv_heads, logical_sequence_length, head_dim = combined_key.shape
    heads = query.shape[1]
    query_logical_sequence_length = query.shape[2]
    query_tile_count = (query_logical_sequence_length + TILE_ROWS - 1) // TILE_ROWS
    query_storage_sequence_length = query_tile_count * TILE_ROWS
    tile_count = (logical_sequence_length + TILE_ROWS - 1) // TILE_ROWS
    storage_sequence_length = tile_count * TILE_ROWS

    if launch_kernels is None and not emit_summaries and batch > 0 and tile_count > 0:
        if block_lengths is not None:
            valid_rows = valid_block_rows(block_lengths).reshape(-1)
            valid_rows = valid_rows[None, None, :, None]
            query = torch.where(valid_rows, query, 0)
        query_int8, query_scale = qk_quantization.prepare_query(
            query,
            scale,
            storage_query_length=query_storage_sequence_length,
        )
        key_int8, key_scale, key_center, key_center_scale = (
            qk_quantization.prepare_tile_centered_key(
                combined_key,
                storage_key_length=storage_sequence_length,
                block_lengths=block_lengths,
            )
        )
        query_summary = key_summary = key_aux = None
    else:
        query_int8 = torch.empty(
            (batch, heads, query_storage_sequence_length, head_dim),
            device=query.device,
            dtype=torch.int8,
        )
        query_scale = torch.empty(
            (batch, heads, query_storage_sequence_length),
            device=query.device,
            dtype=torch.float32,
        )
        key_int8 = torch.empty(
            (batch, kv_heads, storage_sequence_length, head_dim),
            device=combined_key.device,
            dtype=torch.int8,
        )
        key_scale = torch.empty(
            (batch, kv_heads, storage_sequence_length),
            device=combined_key.device,
            dtype=torch.float32,
        )
        key_center = torch.empty(
            (batch, kv_heads, tile_count, 2, head_dim),
            device=combined_key.device,
            dtype=torch.int8,
        )
        key_center_scale = torch.empty(
            (batch, kv_heads, tile_count, 2),
            device=combined_key.device,
            dtype=torch.float32,
        )
        query_summary = (
            torch.empty(
                (batch, heads, query_tile_count, head_dim),
                device=query.device,
                dtype=torch.float32,
            )
            if emit_summaries
            else None
        )
        key_summary = (
            torch.empty(
                (batch, kv_heads, sparse_key_blocks, head_dim),
                device=combined_key.device,
                dtype=torch.float32,
            )
            if emit_summaries
            else None
        )
        key_aux = torch.empty_like(key_summary) if key_summary is not None else None

    value_int8 = torch.empty(
        value_storage_shape(batch, kv_heads, storage_sequence_length, head_dim),
        device=combined_value.device,
        dtype=torch.int8,
    )
    value_scale_multiplier = torch.empty(
        (batch, kv_heads, storage_sequence_length),
        device=combined_value.device,
        dtype=torch.float32,
    )
    value_mean = torch.empty(
        (batch, kv_heads, tile_count, head_dim),
        device=combined_value.device,
        dtype=torch.bfloat16,
    )
    operands = PreparedAttentionOperands(
        key=key_int8,
        value=value_int8,
        key_scale=key_scale,
        key_center=key_center,
        key_center_scale=key_center_scale,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        query=query_int8,
        query_scale=query_scale,
        block_lengths=block_lengths,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        logical_sequence_length=logical_sequence_length,
        query_summary=query_summary,
        key_summary=key_summary,
        key_aux=key_aux,
        query_logical_sequence_length=(
            query_logical_sequence_length
            if query_logical_sequence_length != logical_sequence_length
            else None
        ),
    )
    if launch_kernels is not None:
        if batch > 0 and (tile_count > 0 or query_tile_count > 0):
            launch_kernels(query, combined_key, combined_value, scale, operands)
        return operands
    if emit_summaries and batch > 0 and tile_count > 0:
        _launch_triton_fused_qk(query, combined_key, scale, operands)
    if combined_value.numel() > 0 and tile_count > 0:
        _launch_triton_value(combined_value, operands)
    return operands


def launch_merge_attention_lse_chunk(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    out_dst: torch.Tensor,
    lse_dst: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    num_warps: int = REDUCE_NUM_WARPS,
) -> None:
    """Merge 1..8 waves (and optional sinks) into contiguous ``(out_dst, lse_dst)``."""
    num_waves = len(outputs)
    assert 1 <= num_waves <= MAX_MERGE_WAVES
    head_dim = out_dst.shape[-1]
    leading_dims = tuple(out_dst.shape[:-1])
    total_rows = 1
    for dim in leading_dims:
        total_rows *= dim
    if total_rows == 0 or head_dim == 0:
        return

    block_d = min(256, max(16, triton.next_power_of_2(head_dim)))
    exact_d = head_dim == block_d
    check_tensors = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    is_contiguous = all(t.is_contiguous() for t in check_tensors)
    if is_contiguous:
        dim1 = 1
        dim2 = 1
        dim3 = 1
        stride_args: list[object] = [None] * (MAX_MERGE_WAVES * 9)
        sink_stride_args: tuple[object, object, object, object] = (None, None, None, None)
    else:
        coalesced = coalesce_4d_strides(outputs, lses, leading_dims, sinks=sinks)
        assert coalesced is not None
        (dim1, dim2, dim3), per_wave, sink_4d = coalesced
        stride_args = []
        for idx in range(MAX_MERGE_WAVES):
            if idx < num_waves:
                stride_args.extend(per_wave[idx])
            else:
                stride_args.extend([None] * 9)
        sink_stride_args = (
            (sink_4d[0], sink_4d[1], sink_4d[2], sink_4d[3])
            if sinks is not None
            else (None, None, None, None)
        )

    ptr_args: list[object] = []
    for idx in range(MAX_MERGE_WAVES):
        if idx < num_waves:
            ptr_args.extend((outputs[idx], lses[idx]))
        else:
            ptr_args.extend((None, None))

    with device_context(out_dst.device):
        piper_merge_two_waves_kernel[(total_rows,)](
            out_dst,
            lse_dst,
            *ptr_args,
            dim1,
            dim2,
            dim3,
            head_dim,
            *stride_args,
            block_d=block_d,
            exact_d=exact_d,
            num_waves=num_waves,
            is_contiguous=is_contiguous,
            sinks_ptr=sinks,
            ss0=sink_stride_args[0],
            ss1=sink_stride_args[1],
            ss2=sink_stride_args[2],
            ss3=sink_stride_args[3],
            has_sink=sinks is not None,
            num_warps=num_warps,
        )


def launch_triton_lse_merge(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    sinks_expanded: torch.Tensor | None,
    *,
    ref_shape: tuple[int, ...],
    ref_lse_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
    num_warps: int = REDUCE_NUM_WARPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one or more fused 1..8-wave LSE merge kernel launches into fresh outputs."""
    total_rows = 1
    for dim in ref_lse_shape:
        total_rows *= dim
    merged_out = torch.empty(ref_shape, device=ref_device, dtype=ref_dtype)
    merged_lse = torch.empty(ref_lse_shape, device=ref_device, dtype=torch.float32)
    if total_rows == 0:
        return merged_out, merged_lse
    if len(outputs) <= MAX_MERGE_WAVES:
        launch_merge_attention_lse_chunk(
            outputs,
            lses,
            merged_out,
            merged_lse,
            sinks=sinks_expanded,
            num_warps=num_warps,
        )
        return merged_out, merged_lse
    remaining_out = list(outputs)
    remaining_lse = list(lses)
    while len(remaining_out) > MAX_MERGE_WAVES:
        acc_out = torch.empty(ref_shape, device=ref_device, dtype=torch.float32)
        acc_lse = torch.empty(ref_lse_shape, device=ref_device, dtype=torch.float32)
        launch_merge_attention_lse_chunk(
            remaining_out[:7],
            remaining_lse[:7],
            acc_out,
            acc_lse,
            num_warps=num_warps,
        )
        remaining_out = [acc_out, *remaining_out[7:]]
        remaining_lse = [acc_lse, *remaining_lse[7:]]
    launch_merge_attention_lse_chunk(
        remaining_out,
        remaining_lse,
        merged_out,
        merged_lse,
        sinks=sinks_expanded,
        num_warps=num_warps,
    )
    return merged_out, merged_lse


def pytorch_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None,
    ref_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
    acc_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch implementation for multi-wave attention LSE merging."""
    ref_lse_shape = ref_shape[:-1]
    autocast_ctx = (
        torch.amp.autocast(device_type=ref_device.type, enabled=False)
        if torch.amp.is_autocast_available(ref_device.type)
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        num_waves = len(outputs)
        out_stack = torch.stack([out.to(acc_dtype) for out in outputs], dim=0)
        lse_stack = torch.stack([lse.to(acc_dtype) for lse in lses], dim=0)
        lse_all = (
            lse_stack
            if sinks is None
            else torch.cat((lse_stack, sinks.to(acc_dtype).expand(ref_lse_shape).unsqueeze(0)), 0)
        )
        all_nan = torch.isnan(lse_all) | torch.isposinf(lse_all)
        valid = (lse_all != -float("inf")) & (~all_nan)
        has_nan = all_nan.any(dim=0)
        has_any = valid.any(dim=0)
        active = has_any & (~has_nan)
        max_lse = torch.where(valid, lse_all, -float("inf")).amax(dim=0)
        safe_max = torch.where(active, max_lse, 0.0)
        weights = torch.where(
            valid,
            torch.exp(torch.where(valid, lse_all - safe_max.unsqueeze(0), 0.0)),
            0.0,
        )
        safe_denom = torch.where(active, weights.sum(dim=0), 1.0)
        wave_weights = torch.where(active.unsqueeze(0), weights[:num_waves] / safe_denom, 0.0)
        safe_out = torch.where(valid[:num_waves].unsqueeze(-1), out_stack, 0.0)
        merged_out = torch.where(
            has_nan.unsqueeze(-1),
            float("nan"),
            torch.where(
                valid[:num_waves].any(dim=0).unsqueeze(-1),
                (wave_weights.unsqueeze(-1) * safe_out).sum(dim=0),
                0.0,
            ),
        )
        merged_lse = torch.where(
            has_nan,
            float("nan"),
            torch.where(has_any, safe_max + torch.log(safe_denom), -float("inf")),
        )
        return merged_out.to(ref_dtype), merged_lse


def compile_merge_attention_lse(  # noqa: PLR0912 - static signature specializations
    target: object,
    *,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
    num_waves: int = 2,
    is_contiguous: bool = True,
    has_sink: bool = False,
    num_warps: int = REDUCE_NUM_WARPS,
    compile_fn: Callable[[object, object, dict[str, object]], object] | None = None,
) -> object:
    """Offline-compile the unified 1..8-wave LSE merge kernel for ``target``."""
    if not 1 <= num_waves <= MAX_MERGE_WAVES:
        raise ValueError(f"num_waves must be in 1..{MAX_MERGE_WAVES}, got {num_waves}")
    if head_dim < 1:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    triton_dtype = (
        "bf16" if dtype is torch.bfloat16 else ("fp16" if dtype is torch.float16 else "fp32")
    )
    compiler = triton.compile if compile_fn is None else compile_fn
    block_d = min(256, max(16, triton.next_power_of_2(head_dim)))
    exact_d = head_dim == block_d
    constants: dict[str, object] = {
        "block_d": block_d,
        "exact_d": exact_d,
        "num_waves": num_waves,
        "is_contiguous": is_contiguous,
        "has_sink": has_sink,
    }
    overrides: dict[str, str] = {
        "out_dst_ptr": f"*{triton_dtype}",
        "lse_dst_ptr": "*fp32",
        "dim1": "i64",
        "dim2": "i64",
        "dim3": "i64",
        "head_dim": "i64",
    }
    for wave_idx in range(MAX_MERGE_WAVES):
        if wave_idx < num_waves:
            overrides[f"out_{wave_idx}_ptr"] = f"*{triton_dtype}"
            overrides[f"lse_{wave_idx}_ptr"] = "*fp32"
        else:
            constants[f"out_{wave_idx}_ptr"] = None
            constants[f"lse_{wave_idx}_ptr"] = None
            overrides[f"out_{wave_idx}_ptr"] = "constexpr"
            overrides[f"lse_{wave_idx}_ptr"] = "constexpr"
    if has_sink:
        overrides["sinks_ptr"] = "*fp32"
    else:
        constants["sinks_ptr"] = None
        overrides["sinks_ptr"] = "constexpr"
    if is_contiguous:
        for field in (*MERGE_STRIDE_FIELDS, "ss0", "ss1", "ss2", "ss3"):
            constants[field] = None
            overrides[field] = "constexpr"
    else:
        for wave_idx in range(MAX_MERGE_WAVES):
            wave_fields = MERGE_STRIDE_FIELDS[wave_idx * 9 : (wave_idx + 1) * 9]
            if wave_idx < num_waves:
                for field in wave_fields:
                    overrides[field] = "i64"
            else:
                for field in wave_fields:
                    constants[field] = None
                    overrides[field] = "constexpr"
        for field in ("ss0", "ss1", "ss2", "ss3"):
            if has_sink:
                overrides[field] = "i64"
            else:
                constants[field] = None
                overrides[field] = "constexpr"
    merge_source = _build_triton_source(
        piper_merge_two_waves_kernel,
        constants=constants,
        overrides=overrides,
    )
    return compiler(merge_source, target, {"num_warps": num_warps})


__all__ = [
    "LaunchPreparationKernels",
    "build_force_block_bitmask",
    "compile_merge_attention_lse",
    "launch_merge_attention_lse_chunk",
    "launch_triton_lse_merge",
    "minmax_scores",
    "prepare_sparse_piper_operands",
    "pytorch_merge_attention_lse",
    "select_single_load_block_k",
    "sequence_block_summaries",
    "tiled_radix_select_packed_routes",
]

"""Shared Triton host launchers and offline ASTSource compiler helpers for dense Piper."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch
import triton
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels._grid import select_block_grid

from .contracts import (
    KeyPrepOperands,
    PiperAttentionOperands,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
)
from .kernels import (
    BLOCK_N,
    CENTER_CHUNK,
    CHUNK_MEAN_SPLITS,
    MAX_MERGE_WAVES,
    MERGE_STRIDE_FIELDS,
    REDUCE_NUM_WARPS,
    piper_chunk_partial_sum_k1024_kernel,
    piper_merge_two_waves_kernel,
    piper_quantize_key_k1024_kernel,
    piper_quantize_value_k1024_kernel,
)
from .validation import (
    coalesce_4d_strides,
    normalize_window_bounds,
    resolve_attention_outputs,
)


class _JitKernel(Protocol):
    arg_names: list[str]


def compile_pointer_attrs(
    arg_names: list[str],
    signature: dict[str, str],
    *,
    div16_names: frozenset[str] = frozenset(),
) -> dict[tuple[int, ...], list[list[object]]]:
    """Attach live pointer divisibility/range attrs and selected stride attrs."""
    ptr_attrs: list[list[object]] = [["tt.divisibility", 16], ["tt.pointer_range", 32]]
    attrs: dict[tuple[int, ...], list[list[object]]] = {}
    for idx, name in enumerate(arg_names):
        ty = signature.get(name)
        if isinstance(ty, str) and ty.startswith("*"):
            attrs[(idx,)] = list(ptr_attrs)
        elif ty is not None and name in div16_names:
            attrs[(idx,)] = [["tt.divisibility", 16]]
    return attrs


def validate_compile_args(dtype: torch.dtype, head_dim: int) -> str:
    """Validate offline compile dtype/head_dim and return the Triton pointer dtype stem."""
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"dtype must be float16 or bfloat16, got {dtype}")
    if head_dim not in (64, 128, 256):
        raise ValueError(f"head_dim must be 64, 128, or 256, got {head_dim}")
    return "bf16" if dtype is torch.bfloat16 else "fp16"


def build_kernel_source(
    kernel: _JitKernel,
    *,
    constants: dict[str, object],
    overrides: dict[str, str],
    gluon: bool = False,
    div16_names: frozenset[str] = frozenset(),
) -> object:
    """Construct a Triton ASTSource or GluonASTSource with i32 defaults and pointer attrs."""
    arg_names: list[str] = list(kernel.arg_names)
    sig: dict[str, str] = {name: "i32" for name in arg_names if name not in constants}
    sig.update(overrides)
    resolved_attrs: Any = compile_pointer_attrs(arg_names, sig, div16_names=div16_names)
    jit_fn: Any = kernel
    if gluon:
        return GluonASTSource(jit_fn, sig, constexprs=constants, attrs=resolved_attrs)
    return ASTSource(jit_fn, sig, constexprs=constants, attrs=resolved_attrs)


def _launch_chunk_partial_sums(
    tensor: torch.Tensor,
    *,
    strides_bh_n: tuple[int, int, int],
    chunk_count: int,
) -> torch.Tensor:
    """Launch Pass 1 partial sums across ``CHUNK_MEAN_SPLITS`` blocks per K1024 chunk."""
    batch, heads, key_length, head_dim = tensor.shape
    partials = torch.empty(
        (batch, heads, chunk_count, CHUNK_MEAN_SPLITS, head_dim),
        device=tensor.device,
        dtype=torch.float32,
    )
    grid, heads_inner = select_block_grid(tensor, chunk_count * CHUNK_MEAN_SPLITS)
    with device_context(tensor.device):
        piper_chunk_partial_sum_k1024_kernel[grid](
            tensor,
            partials,
            key_length,
            *strides_bh_n,
            chunk_count,
            heads,
            heads_inner,
            head_dim=head_dim,
            split=CHUNK_MEAN_SPLITS,
            tile_rows=16 if head_dim == 256 else 32,
            num_warps=4,
        )
    return partials


def launch_quantize_key_k1024(operands: KeyPrepOperands) -> None:
    """Launch the shared 2-pass Triton K1024 key centering and per-token quantization kernels."""
    batch, heads, key_length, head_dim = operands.key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    if batch == 0 or heads == 0 or chunk_count == 0:
        return
    tile_rows = 16 if head_dim == 256 else 32
    active_k64 = int(triton.cdiv(key_length, BLOCK_N))
    subtiles = active_k64 * (BLOCK_N // tile_rows)
    grid, heads_inner = select_block_grid(operands.key, subtiles)
    with device_context(operands.key.device):
        partials = _launch_chunk_partial_sums(
            operands.key,
            strides_bh_n=(
                operands.key_strides[0],
                operands.key_strides[1],
                operands.key_strides[2],
            ),
            chunk_count=chunk_count,
        )
        piper_quantize_key_k1024_kernel[grid](
            operands.key,
            partials,
            operands.key_int8,
            operands.key_scale,
            operands.key_center,
            key_length,
            operands.storage_key_length,
            operands.key_scale.shape[2],
            *operands.key_strides,
            chunk_count,
            heads,
            heads_inner,
            head_dim=head_dim,
            split=CHUNK_MEAN_SPLITS,
            tile_rows=tile_rows,
            num_warps=4,
        )


def launch_quantize_value_k1024(operands: ValuePrepOperands) -> None:
    """Launch the shared 2-pass Triton V1024 value centering and 5-D tile-packing kernels."""
    batch, heads, key_length, head_dim = operands.value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    if batch == 0 or heads == 0 or chunk_count == 0:
        return
    tile_rows = 32 if head_dim == 256 else BLOCK_N
    active_k64 = min(int(triton.cdiv(key_length, BLOCK_N)), operands.value_int8.shape[2])
    subtiles = active_k64 * (BLOCK_N // tile_rows)
    grid, heads_inner = select_block_grid(operands.value, subtiles)
    with device_context(operands.value.device):
        partials = _launch_chunk_partial_sums(
            operands.value,
            strides_bh_n=(
                operands.value_strides[0],
                operands.value_strides[1],
                operands.value_strides[2],
            ),
            chunk_count=chunk_count,
        )
        piper_quantize_value_k1024_kernel[grid](
            operands.value,
            partials,
            operands.value_int8,
            operands.value_scale_multiplier,
            operands.value_mean,
            key_length,
            operands.meta_storage_length,
            *operands.value_strides,
            chunk_count,
            heads,
            heads_inner,
            head_dim=head_dim,
            split=CHUNK_MEAN_SPLITS,
            tile_rows=tile_rows,
            num_warps=4,
        )


def prepare_chunk_centered_key(
    key: torch.Tensor,
    *,
    storage_key_length: int,
    scale_storage_length: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    key_launcher: Callable[[KeyPrepOperands], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate K1024-centered key buffers, pack strides, and launch preparation once."""
    batch, heads, key_length, head_dim = key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    key_shape = (batch, heads, storage_key_length, head_dim)
    scale_length = key_length if scale_storage_length is None else scale_storage_length
    if out is None:
        key_int8 = torch.empty(key_shape, device=key.device, dtype=torch.int8)
        key_scale = torch.empty(
            (batch, heads, scale_length), device=key.device, dtype=torch.float32
        )
        key_center = torch.empty(
            (batch, heads, chunk_count, head_dim), device=key.device, dtype=torch.float32
        )
    else:
        key_int8, key_scale, key_center = out
    if batch == 0 or heads == 0 or chunk_count == 0:
        return key_int8, key_scale, key_center

    key_strides = (
        0 if batch <= 1 else key.stride(0),
        0 if heads <= 1 else key.stride(1),
        key.stride(2),
        0 if batch <= 1 else key_int8.stride(0),
        0 if heads <= 1 else key_int8.stride(1),
        key_int8.stride(2),
        0 if batch <= 1 else key_scale.stride(0),
        0 if heads <= 1 else key_scale.stride(1),
        0 if batch <= 1 else key_center.stride(0),
        0 if heads <= 1 else key_center.stride(1),
    )
    operands = KeyPrepOperands(
        key=key,
        key_int8=key_int8,
        key_scale=key_scale,
        key_center=key_center,
        storage_key_length=storage_key_length,
        key_strides=key_strides,
    )
    if key_launcher is not None:
        key_launcher(operands)
    else:
        launch_quantize_key_k1024(operands)
    return key_int8, key_scale, key_center


def prepare_chunk_centered_value(
    value: torch.Tensor,
    *,
    storage_key_length: int,
    scale_storage_length: int | None = None,
    value_launcher: Callable[[ValuePrepOperands], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate 5-D tile-packed V1024 value buffers, pack strides, and launch preparation once."""
    batch, heads, key_length, head_dim = value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    meta_length = key_length if scale_storage_length is None else scale_storage_length
    value_shape = (batch, heads, storage_key_length // BLOCK_N, head_dim, BLOCK_N)
    value_int8 = torch.empty(value_shape, device=value.device, dtype=torch.int8)
    value_scale_multiplier = torch.empty(
        (batch, heads, meta_length), device=value.device, dtype=torch.float32
    )
    value_mean = torch.empty(
        (batch, heads, chunk_count, head_dim), device=value.device, dtype=torch.float32
    )
    if batch == 0 or heads == 0 or chunk_count == 0:
        return value_int8, value_scale_multiplier, value_mean

    value_strides = (
        0 if batch <= 1 else value.stride(0),
        0 if heads <= 1 else value.stride(1),
        value.stride(2),
        0 if batch <= 1 else value_int8.stride(0),
        0 if heads <= 1 else value_int8.stride(1),
        0 if batch <= 1 else value_scale_multiplier.stride(0),
        0 if heads <= 1 else value_scale_multiplier.stride(1),
        0 if batch <= 1 else value_mean.stride(0),
        0 if heads <= 1 else value_mean.stride(1),
    )
    operands = ValuePrepOperands(
        value=value,
        value_int8=value_int8,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        meta_storage_length=meta_length,
        value_strides=value_strides,
    )
    if value_launcher is not None:
        value_launcher(operands)
    else:
        launch_quantize_value_k1024(operands)
    return value_int8, value_scale_multiplier, value_mean


def prepare_context_operands(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    plan: PiperAttentionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
    key_launcher: Callable[[KeyPrepOperands], None] | None = None,
    value_launcher: Callable[[ValuePrepOperands], None] | None = None,
) -> PreparedContextOperands:
    """Prepare validated K/V once into K64-padded per-token and 5-D tile-packed storage."""
    key_length = key.shape[2]
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, window_left, window_right)
    key_storage = int(triton.cdiv(key_length, BLOCK_N)) * BLOCK_N
    with device_context(key.device):
        key_int8, key_scale, key_center = prepare_chunk_centered_key(
            key,
            storage_key_length=key_storage,
            scale_storage_length=key_storage,
            key_launcher=key_launcher,
        )
        value_int8, value_scale_multiplier, value_mean = prepare_chunk_centered_value(
            value,
            storage_key_length=key_storage,
            scale_storage_length=key_storage,
            value_launcher=value_launcher,
        )
    return PreparedContextOperands(
        key=key_int8,
        value=value_int8,
        key_scale=key_scale,
        key_center=key_center,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        key_length=key_length,
        is_causal=is_causal,
        plan=plan,
        window_left=eff_left,
        window_right=eff_right,
    )


def run_attention_operands(
    operands: PiperAttentionOperands,
    *,
    plan: PiperAttentionPlan,
    prepare_query_fn: Callable[[torch.Tensor, float], PreparedQueryOperands],
    launch_into_fn: Callable[
        [
            PreparedContextOperands,
            PreparedQueryOperands,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
        torch.Tensor,
    ],
    key_launcher: Callable[[KeyPrepOperands], None] | None = None,
    value_launcher: Callable[[ValuePrepOperands], None] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run dense Piper preparation, output allocation, and recurrence once across vendors."""
    target_out, target_lse = resolve_attention_outputs(
        operands.query,
        return_lse=operands.return_lse,
        output=operands.output,
        lse=operands.lse,
    )
    if operands.query.shape[0] > 0:
        context = prepare_context_operands(
            operands.key,
            operands.value,
            is_causal=operands.is_causal,
            plan=plan,
            window_left=operands.window_left,
            window_right=operands.window_right,
            key_launcher=key_launcher,
            value_launcher=value_launcher,
        )
        prepared_query = prepare_query_fn(operands.query, operands.scale)
        launch_into_fn(context, prepared_query, target_out, target_lse, operands.sinks)
    if operands.return_lse:
        assert target_lse is not None
        return target_out, target_lse
    return target_out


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
    merge_source = build_kernel_source(
        piper_merge_two_waves_kernel,
        constants=constants,
        overrides=overrides,
    )
    return compiler(merge_source, target, {"num_warps": num_warps})


__all__ = [
    "build_kernel_source",
    "compile_merge_attention_lse",
    "compile_pointer_attrs",
    "launch_merge_attention_lse_chunk",
    "launch_quantize_key_k1024",
    "launch_quantize_value_k1024",
    "launch_triton_lse_merge",
    "prepare_chunk_centered_key",
    "prepare_chunk_centered_value",
    "prepare_context_operands",
    "run_attention_operands",
    "validate_compile_args",
]

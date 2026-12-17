"""Host launchers and alignment helpers for RDNA4 Gluon Q, K1024, and V1024 quantization."""

from __future__ import annotations

import torch
import triton
from torch._subclasses.fake_tensor import is_fake

from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    UNPINNED_WARP_PIPELINE_ATTRS,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels._grid import select_block_grid

from .quantization import (
    CENTER_CHUNK,
    PREP_LLVM_FN_ATTRS,
    TILE_ROWS,
    piper_prepare_key_k1024_amd_kernel,
    piper_prepare_query_amd_kernel,
    piper_prepare_value_k1024_amd_kernel,
)

WGP_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "-cumode"),
    *UNPINNED_WARP_PIPELINE_ATTRS,
    *LDS_ONLY_FENCE_ATTRS,
)
CU_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "+cumode"),
    *UNPINNED_WARP_PIPELINE_ATTRS,
    *LDS_ONLY_FENCE_ATTRS,
)


def build_attention_llvm_fn_attrs(*, wgp_mode: bool = True) -> tuple[tuple[str, str], ...]:
    """Return RDNA4 LLVM function attributes for WGP mode (``-cumode``) or CU mode."""
    return WGP_LLVM_FN_ATTRS if wgp_mode else CU_LLVM_FN_ATTRS


def is_output_aligned_16b(
    output: torch.Tensor,
    strides: tuple[int, int, int] | None = None,
) -> bool:
    """Return whether ``output`` supports 16-byte aligned vectorized stores."""
    elem_bytes = output.element_size()
    resolved = (
        (output.stride(0), output.stride(1), output.stride(2)) if strides is None else strides
    )
    return (
        output.stride(3) == 1
        and (output.shape[0] == 1 or (resolved[0] * elem_bytes) % 16 == 0)
        and (output.shape[1] == 1 or (resolved[1] * elem_bytes) % 16 == 0)
        and (resolved[2] * elem_bytes) % 16 == 0
        and (is_fake(output) or output.data_ptr() % 16 == 0)
    )


def is_aligned_16b(tensor: torch.Tensor) -> bool:
    """Return whether vector loads along features satisfy 16-byte address alignment."""
    element_bytes = tensor.element_size()
    return (
        (8 * element_bytes) % 16 == 0
        and tensor.stride(3) == 1
        and (is_fake(tensor) or tensor.data_ptr() % 16 == 0)
        and all((stride * element_bytes) % 16 == 0 for stride in tensor.stride()[:3])
    )


def _is_aligned_kv_strides(
    input_tensor: torch.Tensor,
    input_strides: tuple[int, int, int],
    output_tensor: torch.Tensor,
    output_strides: tuple[int, ...],
) -> bool:
    """Check 16-byte alignment on K/V inputs and 8-byte alignment on INT8 outputs."""
    element_bytes = input_tensor.element_size()
    input_aligned = (
        (8 * element_bytes) % 16 == 0
        and input_tensor.stride(-1) == 1
        and (is_fake(input_tensor) or input_tensor.data_ptr() % 16 == 0)
        and all((stride * element_bytes) % 16 == 0 for stride in input_strides)
    )
    output_aligned = (
        output_tensor.stride(-1) == 1
        and (is_fake(output_tensor) or output_tensor.data_ptr() % 8 == 0)
        and all(stride % 8 == 0 for stride in output_strides)
    )
    return input_aligned and output_aligned


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    storage_sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token quantize queries with signed Hadamard rotation into padded head-major storage."""
    batch, heads, logical_sequence_length, head_dim = query.shape
    storage_tiles = storage_sequence_length // TILE_ROWS
    query_int8 = torch.empty(
        (batch, heads, storage_sequence_length, head_dim),
        device=query.device,
        dtype=torch.int8,
    )
    query_scale = torch.empty(
        (batch, heads, storage_sequence_length),
        device=query.device,
        dtype=torch.float32,
    )
    if batch == 0 or heads == 0 or storage_tiles == 0:
        return query_int8, query_scale
    if logical_sequence_length == 0:
        with device_context(query.device):
            query_int8.zero_()
            query_scale.zero_()
        return query_int8, query_scale

    heads_per_program = 2 if head_dim == 64 else 1
    grid, heads_inner = select_block_grid(query, storage_tiles, heads_per_program=heads_per_program)
    with device_context(query.device):
        piper_prepare_query_amd_kernel[grid](
            query,
            query_int8,
            query_scale,
            query_scale,
            query_scale,
            logical_sequence_length,
            storage_tiles,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            heads,
            heads_inner,
            float(scale),
            head_dim,
            False,
            False,
            logical_sequence_length != storage_sequence_length,
            head_dim == 64 and (heads % 2 != 0),
            is_aligned_16b(query),
            num_warps=8,  # pyright: ignore[reportCallIssue]
            num_stages=1,  # pyright: ignore[reportCallIssue]
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,  # pyright: ignore[reportCallIssue]
        )
    return query_int8, query_scale


def launch_prepare_key_k1024(
    key: torch.Tensor,
    key_int8: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    *,
    storage_key_length: int,
    key_strides: tuple[int, ...],
) -> None:
    """Launch RDNA4 Gluon K1024-centered key quantization from normalized strides."""
    batch, heads, key_length, head_dim = key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    heads_per_program = 2 if head_dim == 64 else 1
    grid = (chunk_count, triton.cdiv(heads, heads_per_program), batch)
    aligned = _is_aligned_kv_strides(
        key,
        (key_strides[0], key_strides[1], key_strides[2]),
        key_int8,
        (key_strides[3], key_strides[4], key_strides[5]),
    )
    with device_context(key.device):
        piper_prepare_key_k1024_amd_kernel[grid](
            key,
            key_int8,
            key_scale,
            key_center,
            key_length,
            storage_key_length,
            key_scale.shape[2],
            *key_strides,
            heads,  # pyright: ignore[reportCallIssue]
            head_dim=head_dim,
            mask_heads=head_dim == 64 and (heads % 2 != 0),
            aligned_16b=aligned,
            num_warps=8,  # pyright: ignore[reportCallIssue]
            num_stages=1,  # pyright: ignore[reportCallIssue]
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,  # pyright: ignore[reportCallIssue]
        )


def launch_prepare_value_k1024(
    value: torch.Tensor,
    value_int8: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    meta_storage_length: int,
    value_strides: tuple[int, ...],
) -> None:
    """Launch RDNA4 Gluon V1024-centered WMMA value quantization from normalized strides."""
    batch, heads, key_length, head_dim = value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    heads_per_program = 2 if head_dim == 64 else 1
    grid = (chunk_count, triton.cdiv(heads, heads_per_program), batch)
    aligned = _is_aligned_kv_strides(
        value,
        (value_strides[0], value_strides[1], value_strides[2]),
        value_int8,
        (value_strides[3], value_strides[4]),
    )
    with device_context(value.device):
        piper_prepare_value_k1024_amd_kernel[grid](
            value,
            value_int8,
            value_scale_multiplier,
            value_mean,
            key_length,
            meta_storage_length,
            *value_strides,
            heads,  # pyright: ignore[reportCallIssue]
            head_dim=head_dim,
            mask_heads=head_dim == 64 and (heads % 2 != 0),
            aligned_16b=aligned,
            num_warps=8,  # pyright: ignore[reportCallIssue]
            num_stages=1,  # pyright: ignore[reportCallIssue]
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,  # pyright: ignore[reportCallIssue]
        )


__all__ = [
    "CU_LLVM_FN_ATTRS",
    "WGP_LLVM_FN_ATTRS",
    "build_attention_llvm_fn_attrs",
    "is_aligned_16b",
    "is_output_aligned_16b",
    "launch_prepare_key_k1024",
    "launch_prepare_value_k1024",
    "prepare_query",
]

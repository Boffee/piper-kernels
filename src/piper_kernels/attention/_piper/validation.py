"""Pure-Python metadata, window, budget, and route validation for Piper Attention."""

from __future__ import annotations

import torch

from piper_kernels._validation import validate_nonnegative_int, validate_positive_finite_float
from piper_kernels.attention._validation import (
    decode_op_window_bound,
    normalize_window_bounds,
    validate_attention_sinks,
)
from piper_kernels.attention._validation import (
    validate_attention_inputs as _validate_dense_attention_inputs,
)

from ._budget import _SparsePiperRatioProfile
from .contracts import SUPPORTED_HEAD_DIMS, TILE_ROWS

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_op_window_bound(value: int, name: str) -> None:
    """Validate an encoded custom-op window bound (``-1`` or nonnegative int64)."""
    decode_op_window_bound("Piper Attention", value, name)


def decode_op_window(window_left: int, window_right: int) -> tuple[int | None, int | None]:
    """Validate and decode custom-op sentinel ``-1`` window bounds to ``None``."""
    return (
        decode_op_window_bound("Piper Attention", window_left, "window_left"),
        decode_op_window_bound("Piper Attention", window_right, "window_right"),
    )


def validate_piper_attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    sinks: torch.Tensor | None,
    return_lse: bool,
) -> tuple[float, int, int]:
    """Validate public ``piper_attention`` args and return ``(scale, left, right)``."""
    if not isinstance(is_causal, bool):
        raise TypeError("Piper Attention is_causal must be a bool")
    if not isinstance(return_lse, bool):
        raise TypeError("Piper Attention return_lse must be a bool")
    converted_scale = _validate_dense_attention_inputs(
        "Piper Attention",
        query,
        key,
        value,
        scale,
        is_causal,
    )
    validate_attention_sinks(
        "Piper Attention",
        sinks,
        heads=query.shape[2],
        device=query.device,
    )
    resolved_left = (
        -1
        if window_left is None
        else validate_nonnegative_int(
            window_left,
            "Piper Attention window_left must be a nonnegative integer",
        )
    )
    resolved_right = (
        -1
        if window_right is None
        else validate_nonnegative_int(
            window_right,
            "Piper Attention window_right must be a nonnegative integer",
        )
    )
    return converted_scale, resolved_left, resolved_right


def validate_output_dtype(dtype: torch.dtype) -> None:
    """Validate the floating output types supported by the kernels."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError("sparse Piper output dtype must be float16, bfloat16, or float32")


def validate_block_lengths(
    block_lengths: torch.Tensor,
    *,
    sequence_length: int,
    device: torch.device,
    context: str,
    require_contiguous: bool = True,
    check_values: bool = False,
) -> int:
    """Validate metadata (and optionally value range) for one length per K64 block."""
    if (
        block_lengths.ndim != 1
        or block_lengths.numel() < 1
        or block_lengths.dtype is not torch.int32
        or block_lengths.device != device
        or sequence_length != block_lengths.numel() * TILE_ROWS
        or (require_contiguous and not block_lengths.is_contiguous())
    ):
        contiguity = " contiguous" if require_contiguous else ""
        raise ValueError(
            f"{context} block lengths must be one{contiguity} device INT32 value per K64"
        )
    if check_values and not torch.compiler.is_compiling():
        torch._assert_async(
            torch.all((block_lengths >= 1) & (block_lengths <= TILE_ROWS)),
            f"{context} block lengths must lie in [1, {TILE_ROWS}]",
        )
    return block_lengths.numel()


def valid_block_rows(block_lengths: torch.Tensor) -> torch.Tensor:
    """Return the valid-prefix mask ``[blocks, 64]`` described by lengths."""
    return torch.arange(TILE_ROWS, device=block_lengths.device)[None, :] < block_lengths[:, None]


def validate_sparse_key_blocks(
    sparse_key_blocks: int,
    *,
    available_sparse_key_blocks: int,
) -> None:
    """Validate the leading sparse key-block count."""
    if isinstance(sparse_key_blocks, bool):
        raise TypeError("sparse_key_blocks must be an integer")
    if torch.compiler.is_compiling():
        torch._check(
            sparse_key_blocks >= 1,
            lambda: "sparse_key_blocks must be positive",
        )
        torch._check(
            sparse_key_blocks <= available_sparse_key_blocks,
            lambda: "sparse_key_blocks cannot exceed the sequence block count",
        )
        return
    if not isinstance(sparse_key_blocks, int):
        raise TypeError("sparse_key_blocks must be an integer")
    if not 1 <= sparse_key_blocks <= available_sparse_key_blocks:
        raise ValueError("sparse_key_blocks must fit the sequence block count")


def validate_sparse_query_blocks(
    sparse_query_blocks: int | None,
    *,
    query_blocks: int,
    context: str,
) -> None:
    """Validate an optional leading sparse-query block count."""
    if sparse_query_blocks is None:
        return
    if isinstance(sparse_query_blocks, bool):
        raise TypeError(f"{context} sparse_query_blocks must be an integer or None")
    if torch.compiler.is_compiling():
        torch._check(
            sparse_query_blocks >= 0,
            lambda: f"{context} sparse_query_blocks must be nonnegative",
        )
        torch._check(
            sparse_query_blocks <= query_blocks,
            lambda: f"{context} sparse_query_blocks cannot exceed the query block count",
        )
        return
    if not isinstance(sparse_query_blocks, int):
        raise TypeError(f"{context} sparse_query_blocks must be an integer or None")
    if not 0 <= sparse_query_blocks <= query_blocks:
        raise ValueError(f"{context} sparse_query_blocks must fit the query block count")


def validate_force_blocks(
    indices: torch.Tensor | None,
    counts: torch.Tensor | None,
    *,
    query_blocks: int,
    device: torch.device,
    batch: int | None = None,
    heads: int | None = None,
    allow_per_query_routes: bool = False,
    required: bool = False,
) -> None:
    """Validate storage metadata for caller-supplied or forced K64 block lists."""
    if indices is None and counts is None:
        if required:
            raise ValueError("zero keep ratio requires force_block_indices and force_block_counts")
        return
    if indices is None or counts is None:
        raise ValueError("force_block_indices and force_block_counts must be supplied together")
    if (
        indices.ndim not in (2, 4)
        or counts.ndim != indices.ndim - 1
        or counts.shape != indices.shape[:-1]
    ):
        raise ValueError(
            "forced blocks require indices [query_blocks,capacity] or "
            "[B_route,H_route,query_blocks,capacity] with matching counts"
        )
    if any(t.dtype is not torch.int32 or t.device != device for t in (indices, counts)):
        raise ValueError("forced block indices and counts must be INT32 on the attention device")
    if not allow_per_query_routes and indices.ndim == 2:
        if any(t.layout is not torch.strided or not t.is_contiguous() for t in (indices, counts)):
            raise ValueError("forced block indices and counts must use contiguous strided storage")
    elif any(t.layout is not torch.strided or t.stride(-1) != 1 for t in (indices, counts)):
        raise ValueError(
            "forced block indices and counts must use strided storage with contiguous last axis"
        )
    b_route, h_route, q_route = (1, 1, indices.shape[0]) if indices.ndim == 2 else indices.shape[:3]
    if q_route != query_blocks:
        raise ValueError(
            "forced blocks require indices [query_blocks,capacity] or "
            "[B_route,H_route,query_blocks,capacity] with matching counts"
        )
    if not allow_per_query_routes and (b_route != 1 or h_route != 1):
        raise ValueError("per-batch or per-head force_block_indices requires zero keep ratio")
    if batch is not None and b_route not in (1, batch):
        raise ValueError(f"forced block batch dimension {b_route} must be 1 or match batch {batch}")
    if heads is not None and (h_route < 1 or heads % h_route != 0):
        raise ValueError(f"forced block head dimension {h_route} must divide query heads {heads}")


def normalize_per_query_routes(
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-copy ``[B_route, H_route, Q, cap]`` and ``[B_route, H_route, Q]`` views."""
    if indices.ndim == 2:
        return indices.unsqueeze(0).unsqueeze(0), counts.unsqueeze(0).unsqueeze(0)
    return indices, counts


def normalize_shared_force_blocks(
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous 2-D/1-D views for shared-across-heads bitmask construction."""
    if indices.ndim == 4:
        return (
            indices.squeeze(0).squeeze(0).contiguous(),
            counts.squeeze(0).squeeze(0).contiguous(),
        )
    return indices, counts


def slice_force_blocks_for_heads(
    indices: torch.Tensor | None,
    counts: torch.Tensor | None,
    *,
    start_head: int,
    end_head: int,
    total_heads: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Slice 4-D/3-D per-head block routes to ``[start_head, end_head)``."""
    if indices is None or counts is None or indices.ndim == 2 or indices.shape[1] == 1:
        return indices, counts
    h_route = indices.shape[1]
    group = total_heads // h_route
    if start_head % group != 0 or end_head % group != 0:
        raise ValueError(
            "head_slices must align with forced block head groups "
            f"(route heads={h_route}, query heads={total_heads})"
        )
    rh0, rh1 = start_head // group, end_head // group
    return indices[:, rh0:rh1], counts[:, rh0:rh1]


def build_portable_force_block_bitmask(
    indices: torch.Tensor, counts: torch.Tensor, sparse_key_blocks: int
) -> torch.Tensor:
    """Pack unique active block indices into 32-bit words without reading them on the host."""
    indices, counts = normalize_shared_force_blocks(indices, counts)
    active = torch.arange(indices.shape[1], device=indices.device)[None, :] < counts[:, None]
    safe_ids = torch.where(active, indices, 0).long()
    bits = (1 << (safe_ids % 32)) * active
    words = torch.zeros(
        (indices.shape[0], (sparse_key_blocks + 31) // 32), dtype=torch.int64, device=indices.device
    )
    words.scatter_add_(1, safe_ids // 32, bits)
    return words.to(torch.int32)


def validate_coarse_scale(coarse_scale: float) -> float:
    """Reject scales that do not preserve fine-route score ordering."""
    return validate_positive_finite_float(
        coarse_scale,
        "coarse attention scale must be finite and positive",
    )


def validate_coarse_key_blocks(
    sparse_key_blocks: int,
    coarse_key_blocks: int,
    *,
    available_coarse_key_blocks: int,
) -> None:
    """Check that a fused coarse scope covers the sparse prefix routing scores."""
    if not sparse_key_blocks <= coarse_key_blocks <= available_coarse_key_blocks:
        raise ValueError(
            "coarse_key_blocks must include the sparse prefix and fit the available K64 blocks"
        )


def validate_coarse_residual_inputs(  # noqa: PLR0912
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    coarse_gate: torch.Tensor,
    coarse_key_blocks: int | None,
    coarse_scale: float,
    block_lengths: torch.Tensor | None,
    *,
    routing_label: str,
) -> tuple[int, float]:
    """Validate the shared contract and resolve the coarse prefix length and scale."""
    tensors = (query, key, value, coarse_gate)
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError(
            f"{routing_label} coarse attention tensors must use [batch,sequence,heads,features]"
        )
    if query.shape[1] < 1 or query.shape[2] < 1 or key.shape[2] < 1:
        raise ValueError(
            f"{routing_label} coarse attention requires nonempty sequence and head dimensions"
        )
    if (
        query.shape[0] != key.shape[0]
        or query.shape[1] != key.shape[1]
        or query.shape[3] != key.shape[3]
        or key.shape != value.shape
        or query.shape[2] % key.shape[2] != 0
    ):
        raise ValueError(
            f"{routing_label} coarse attention requires matching batch/sequence/features, "
            "matching K/V shapes, and query heads divisible by KV heads"
        )
    if coarse_gate.shape != query.shape:
        raise ValueError(f"{routing_label} coarse attention gate must match query shape")
    if any(tensor.device != query.device for tensor in (key, value, coarse_gate)):
        raise ValueError(f"{routing_label} coarse attention tensors must share a device")
    if any(not tensor.is_floating_point() for tensor in (query, key, value)):
        raise TypeError(f"{routing_label} coarse attention tensors must be floating-point")
    if not coarse_gate.is_floating_point() or coarse_gate.dtype is not query.dtype:
        raise ValueError(f"{routing_label} coarse attention gate must share the Q/K/V dtype")
    if (
        query.layout is not torch.strided
        or key.layout is not torch.strided
        or query.stride(-1) != 1
        or key.stride(-1) != 1
    ):
        raise ValueError(f"{routing_label} coarse attention Q/K features must be contiguous")

    resolved_coarse_scale = validate_coarse_scale(coarse_scale)
    if block_lengths is None:
        available_coarse_key_blocks = (query.shape[1] + TILE_ROWS - 1) // TILE_ROWS
    else:
        available_coarse_key_blocks = validate_block_lengths(
            block_lengths,
            sequence_length=query.shape[1],
            device=query.device,
            context=f"{routing_label} coarse attention",
        )
    resolved_coarse_key_blocks = (
        available_coarse_key_blocks if coarse_key_blocks is None else coarse_key_blocks
    )
    if isinstance(resolved_coarse_key_blocks, bool):
        raise TypeError("coarse_key_blocks must be an integer")
    if torch.compiler.is_compiling():
        torch._check(
            resolved_coarse_key_blocks >= 1,
            lambda: "coarse_key_blocks must be positive",
        )
        torch._check(
            resolved_coarse_key_blocks <= available_coarse_key_blocks,
            lambda: "coarse_key_blocks cannot exceed the available K64 blocks",
        )
    elif not isinstance(resolved_coarse_key_blocks, int):
        raise TypeError("coarse_key_blocks must be an integer")
    elif not 1 <= resolved_coarse_key_blocks <= available_coarse_key_blocks:
        raise ValueError("coarse_key_blocks must fit the available K64 blocks")
    return resolved_coarse_key_blocks, resolved_coarse_scale


def _default_head_dim_scale(head_dim: int) -> float:
    """Return concrete default ``head_dim**-0.5`` so dynamic-shape compile caches stay disjoint."""
    if head_dim == 64:
        return 64.0**-0.5
    if head_dim == 128:
        return 128.0**-0.5
    return 256.0**-0.5


def validate_sparse_attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ratio_profile: _SparsePiperRatioProfile,
    *,
    sparse_key_blocks: int,
    sparse_query_blocks: int | None,
    scale: float | None,
    block_lengths: torch.Tensor | None,
    sinks: torch.Tensor | None = None,
) -> float:
    """Validate public ``sparse_piper_attention`` tensors and scalar parameters."""
    tensors = (query, key, value)
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError("sparse Piper Q/K/V must use [batch,sequence,heads,features]")
    if (
        query.shape[0] != key.shape[0]
        or query.shape[1] != key.shape[1]
        or query.shape[3] != key.shape[3]
        or key.shape != value.shape
        or query.shape[2] < 1
        or key.shape[2] < 1
        or query.shape[2] % key.shape[2]
    ):
        raise ValueError(
            "sparse Piper requires matching batch/sequence/features "
            "and query heads divisible by KV heads"
        )
    if query.dtype not in SUPPORTED_DTYPES or any(
        tensor.dtype is not query.dtype for tensor in tensors
    ):
        raise ValueError("sparse Piper Q/K/V must share float16, bfloat16, or float32 dtype")
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("sparse Piper Q/K/V must share a device")
    if any(tensor.layout is not torch.strided or tensor.stride(-1) != 1 for tensor in tensors):
        raise ValueError("sparse Piper Q/K/V must have contiguous feature dimensions")
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise RuntimeError("sparse Piper is inference-only and does not support autograd")

    _batch, sequence, heads, head_dim = query.shape
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError("sparse Piper requires head_dim=64, 128, or 256")
    if sequence < 64:
        raise ValueError("sparse Piper requires at least 64 sequence rows")
    if not ratio_profile.is_scalar and ratio_profile.num_heads != heads:
        raise ValueError("sparse Piper ratio profile must contain one value per head")
    if block_lengths is not None:
        validate_block_lengths(
            block_lengths,
            sequence_length=sequence,
            device=query.device,
            context="sparse Piper attention",
            require_contiguous=True,
        )
    validate_sparse_key_blocks(
        sparse_key_blocks,
        available_sparse_key_blocks=sequence // TILE_ROWS,
    )
    validate_sparse_query_blocks(
        sparse_query_blocks,
        query_blocks=(sequence + TILE_ROWS - 1) // TILE_ROWS,
        context="sparse Piper",
    )
    validate_attention_sinks(
        "sparse Piper",
        sinks,
        heads=heads,
        device=query.device,
    )
    if scale is None:
        return _default_head_dim_scale(head_dim)
    return validate_positive_finite_float(
        scale,
        "sparse Piper scale must be finite and positive",
    )


def quantized_attention_output_sequence_length(
    query: torch.Tensor,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None,
) -> int:
    """Resolve compact logical rows or valid-front padded physical rows."""
    return query.shape[2] if block_lengths is not None else logical_sequence_length


def validate_quantized_attention_output(
    attention_storage: torch.Tensor,
    logical_sequence_length: int,
    block_lengths: torch.Tensor | None,
    *,
    output_dtype: torch.dtype,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    batch: int | None = None,
    heads: int | None = None,
    allow_per_query_routes: bool = False,
    required: bool = False,
) -> int:
    """Validate output dtype and forced-route metadata, returning the output rows."""
    validate_output_dtype(output_dtype)
    sequence_length = quantized_attention_output_sequence_length(
        attention_storage, logical_sequence_length, block_lengths
    )
    validate_force_blocks(
        force_block_indices,
        force_block_counts,
        query_blocks=(sequence_length + TILE_ROWS - 1) // TILE_ROWS,
        device=attention_storage.device,
        batch=batch,
        heads=heads,
        allow_per_query_routes=allow_per_query_routes,
        required=required,
    )
    return sequence_length


__all__ = [
    "SUPPORTED_DTYPES",
    "build_portable_force_block_bitmask",
    "decode_op_window",
    "normalize_per_query_routes",
    "normalize_shared_force_blocks",
    "normalize_window_bounds",
    "quantized_attention_output_sequence_length",
    "slice_force_blocks_for_heads",
    "valid_block_rows",
    "validate_block_lengths",
    "validate_coarse_key_blocks",
    "validate_coarse_residual_inputs",
    "validate_coarse_scale",
    "validate_force_blocks",
    "validate_op_window_bound",
    "validate_output_dtype",
    "validate_piper_attention_inputs",
    "validate_quantized_attention_output",
    "validate_sparse_attention_inputs",
    "validate_sparse_key_blocks",
    "validate_sparse_query_blocks",
]

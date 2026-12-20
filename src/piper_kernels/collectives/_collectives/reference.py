"""Portable PyTorch reference oracles for collective operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels._rms_norm.reference import rms_norm_reference
from piper_kernels._rms_norm.validation import Norm, validate_input_norm, validate_norm_instance


def _validate_same_shape_dtype(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        raise ValueError("tensors must be non-empty")
    first = tensors[0]
    for rank_tensor in tensors[1:]:
        if rank_tensor.shape != first.shape:
            raise ValueError(
                f"all rank tensors must have shape {tuple(first.shape)}, "
                f"got {tuple(rank_tensor.shape)}"
            )
        if rank_tensor.dtype is not first.dtype:
            raise ValueError(
                f"all rank tensors must have dtype {first.dtype}, got {rank_tensor.dtype}"
            )
    return first


def all_reduce_reference(
    tensors: Sequence[torch.Tensor],
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Compute the FP32-accumulated SUM of per-rank tensors with optional sandwich norm.

    When ``residual`` is provided, returns the normalized (or post-residual) output
    without mutating ``residual``; callers checking updated residual values can compute
    ``(residual.float() + delta_f32).to(residual.dtype)``, where ``delta_f32`` is the
    reduced tensor (normalized in FP32 by ``input_norm`` when provided).
    """
    first = _validate_same_shape_dtype(tensors)
    resolved_input_norm = validate_input_norm(input_norm, residual, operator="all_reduce_reference")
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(norm, operator="all_reduce_reference", allowed_names=("rms",))
    )
    acc = torch.zeros_like(first, dtype=torch.float32)
    for rank_tensor in tensors:
        acc = acc + rank_tensor.to(device=first.device, dtype=torch.float32)
    reduced = acc.to(dtype=first.dtype)
    if residual is None and resolved_norm is None:
        return reduced
    return rms_norm_reference(
        reduced,
        None
        if (resolved_norm is None or resolved_norm._weight is None)
        else resolved_norm._weight.to(device=first.device),
        gate=None
        if (resolved_norm is None or resolved_norm._gate is None)
        else resolved_norm._gate.to(device=first.device),
        gate_type="silu" if resolved_norm is None else resolved_norm._gate_type,
        norm_before_gate=True if resolved_norm is None else resolved_norm._norm_before_gate,
        eps=1e-6 if resolved_norm is None else resolved_norm._eps_value,
        weight_offset=0.0 if resolved_norm is None else resolved_norm._weight_offset_value,
        residual=None
        if residual is None
        else residual.to(device=first.device, dtype=first.dtype, copy=True),
        input_norm=resolved_input_norm,
        has_rms_norm=resolved_norm is not None,
    )


def reduce_scatter_reference(
    tensors: Sequence[torch.Tensor],
    *,
    dim: int = 0,
) -> list[torch.Tensor]:
    """Compute per-rank shards of the FP32-accumulated SUM split evenly along ``dim``."""
    first = _validate_same_shape_dtype(tensors)
    if first.ndim == 0:
        raise ValueError("reduce_scatter_reference requires tensors with ndim >= 1")
    resolved_dim = dim % first.ndim if -first.ndim <= dim < first.ndim else None
    if resolved_dim is None:
        raise ValueError(f"dim {dim} out of range for {first.ndim}-D tensor")
    world_size = len(tensors)
    if first.shape[resolved_dim] % world_size != 0:
        raise ValueError(
            f"dimension {resolved_dim} (size {first.shape[resolved_dim]}) must be divisible "
            f"by world_size ({world_size})"
        )
    reduced = all_reduce_reference(tensors)
    shard_size = reduced.shape[resolved_dim] // world_size
    if shard_size == 0:
        out_shape = list(reduced.shape)
        out_shape[resolved_dim] = 0
        return [
            torch.empty(out_shape, dtype=reduced.dtype, device=reduced.device)
            for _ in range(world_size)
        ]
    return [shard.contiguous() for shard in torch.split(reduced, shard_size, dim=resolved_dim)]


def all_gather_reference(
    tensors: Sequence[torch.Tensor],
    *,
    dim: int = 0,
) -> torch.Tensor:
    """Concatenate per-rank tensors in rank order along ``dim``."""
    first = _validate_same_shape_dtype(tensors)
    if first.ndim == 0:
        raise ValueError("all_gather_reference requires tensors with ndim >= 1")
    if not (-first.ndim <= dim < first.ndim):
        raise ValueError(f"dim {dim} out of range for {first.ndim}-D tensor")
    resolved_dim = dim % first.ndim
    return torch.cat(
        [t.to(device=first.device) for t in tensors],
        dim=resolved_dim,
    ).contiguous()


__all__ = [
    "all_gather_reference",
    "all_reduce_reference",
    "reduce_scatter_reference",
]

"""Portable PyTorch reference oracles for collective operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch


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
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: str = "silu",
) -> torch.Tensor:
    """Compute the FP32-accumulated SUM of per-rank tensors with optional residual and RMSNorm.

    When ``residual`` is provided, returns the normalized (or post-residual) output
    without mutating ``residual``; callers checking updated residual values can compute
    ``(residual.float() + all_reduce_reference(tensors).float()).to(residual.dtype)``.
    """
    first = _validate_same_shape_dtype(tensors)
    acc = torch.zeros_like(first, dtype=torch.float32)
    for rank_tensor in tensors:
        acc = acc + rank_tensor.to(device=first.device, dtype=torch.float32)
    reduced = acc.to(dtype=first.dtype)
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    if residual is not None:
        reduced = (
            residual.to(device=first.device, dtype=torch.float32) + reduced.to(torch.float32)
        ).to(dtype=first.dtype)
    if not has_rms_norm:
        return reduced
    from piper_kernels.ops._recurrent.reference import rms_norm_reference  # noqa: PLC0415

    return rms_norm_reference(
        reduced,
        None if norm_weight is None else norm_weight.to(device=first.device),
        gate=None if norm_gate is None else norm_gate.to(device=first.device),
        gate_type="sigmoid" if norm_gate_type == "sigmoid" else "silu",
        eps=1e-6 if norm_eps is None else norm_eps,
        weight_offset=0.0 if norm_weight_offset is None else norm_weight_offset,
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


def broadcast_reference(
    tensors: Sequence[torch.Tensor],
    *,
    src: int = 0,
) -> torch.Tensor:
    """Return a clone of rank ``src``'s tensor after validating matching shapes and dtypes."""
    _validate_same_shape_dtype(tensors)
    if not (0 <= src < len(tensors)):
        raise ValueError(f"src must be in [0, {len(tensors) - 1}], got {src}")
    return tensors[src].clone()


def _resolve_reference_splits(
    tensors: Sequence[torch.Tensor],
    input_split_sizes: Sequence[Sequence[int]] | None,
) -> list[list[int]]:
    world_size = len(tensors)
    first = tensors[0]
    if input_split_sizes is None:
        splits_per_rank: list[list[int]] = []
        for rank_tensor in tensors:
            if rank_tensor.shape[0] != first.shape[0]:
                raise ValueError("equal all_to_all_reference requires matching dim-0 sizes")
            if rank_tensor.shape[0] % world_size != 0:
                raise ValueError(
                    f"dim 0 (size {rank_tensor.shape[0]}) must be divisible by "
                    f"world_size ({world_size})"
                )
            splits_per_rank.append([rank_tensor.shape[0] // world_size] * world_size)
        return splits_per_rank

    if len(input_split_sizes) != world_size:
        raise ValueError(
            f"input_split_sizes must have {world_size} entries, got {len(input_split_sizes)}"
        )
    splits_per_rank = [list(splits) for splits in input_split_sizes]
    for rank, splits in enumerate(splits_per_rank):
        if len(splits) != world_size:
            raise ValueError(f"rank {rank} splits must have length {world_size}")
        if sum(splits) != tensors[rank].shape[0]:
            raise ValueError(
                f"rank {rank} split sum ({sum(splits)}) must equal dim-0 size "
                f"({tensors[rank].shape[0]})"
            )
    return splits_per_rank


def all_to_all_reference(
    tensors: Sequence[torch.Tensor],
    *,
    input_split_sizes: Sequence[Sequence[int]] | None = None,
) -> list[torch.Tensor]:
    """Compute per-rank outputs of an equal or unequal dim-0 ``all_to_all`` exchange."""
    if not tensors:
        raise ValueError("tensors must be non-empty")
    world_size = len(tensors)
    first = tensors[0]
    if first.ndim == 0:
        raise ValueError("all_to_all_reference requires tensors with ndim >= 1")
    trailing = tuple(first.shape[1:])
    for rank_tensor in tensors[1:]:
        if rank_tensor.ndim != first.ndim or tuple(rank_tensor.shape[1:]) != trailing:
            raise ValueError(
                f"all rank tensors must share trailing shape {trailing}, "
                f"got {tuple(rank_tensor.shape)}"
            )
        if rank_tensor.dtype is not first.dtype:
            raise ValueError(
                f"all rank tensors must have dtype {first.dtype}, got {rank_tensor.dtype}"
            )

    splits_per_rank = _resolve_reference_splits(tensors, input_split_sizes)
    per_src_chunks = [
        list(torch.split(tensors[src].to(device=first.device), splits_per_rank[src], dim=0))
        for src in range(world_size)
    ]
    return [
        torch.cat([per_src_chunks[src][dst] for src in range(world_size)], dim=0).contiguous()
        for dst in range(world_size)
    ]

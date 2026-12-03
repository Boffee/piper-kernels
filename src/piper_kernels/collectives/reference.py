"""Portable FP32-accumulated PyTorch reference oracles for collective operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def all_reduce_reference(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Compute the FP32-accumulated SUM of per-rank tensors and cast back to input dtype."""
    if not tensors:
        raise ValueError("tensors must be non-empty")
    first = tensors[0]
    acc = torch.zeros_like(first, dtype=torch.float32)
    for rank_tensor in tensors:
        if rank_tensor.shape != first.shape:
            raise ValueError(
                f"all rank tensors must have shape {tuple(first.shape)}, "
                f"got {tuple(rank_tensor.shape)}"
            )
        if rank_tensor.dtype is not first.dtype:
            raise ValueError(
                f"all rank tensors must have dtype {first.dtype}, got {rank_tensor.dtype}"
            )
        acc = acc + rank_tensor.to(device=first.device, dtype=torch.float32)
    return acc.to(dtype=first.dtype)

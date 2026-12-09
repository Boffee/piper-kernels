"""Leaf Triton-free schedule contracts and shared sizing helpers for ``prepare_attention_qkv``."""

from __future__ import annotations

from dataclasses import dataclass

MAX_HEAD_DIM = 1024


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def resolve_num_warps(head_dim: int) -> int:
    """Choose warp/wave32 count: 1 warp for ``D <= 256`` avoids shared/LDS barriers."""
    if head_dim <= 256:
        return 1
    if head_dim <= 512:
        return 2
    return 4


@dataclass(frozen=True, slots=True)
class QKVPrepareSchedule:
    """Resolved launch schedule for ``_prepare_attention_qkv_kernel``."""

    num_warps: int
    tokens_per_cta: int = 1
    use_pdl: bool = False


__all__ = [
    "MAX_HEAD_DIM",
    "QKVPrepareSchedule",
    "next_power_of_2",
    "resolve_num_warps",
]

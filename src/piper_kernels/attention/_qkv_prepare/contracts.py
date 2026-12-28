"""Shared Triton-free launch contracts and operand bundles for ``prepare_attention_qkv``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from piper_kernels._rms_norm.validation import Norm
from piper_kernels._triton.targets import AcceleratorTarget, resolve_max_blocks_per_cu

if TYPE_CHECKING:
    import torch

MAX_HEAD_DIM = 1024
HEAD_DIM_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024)
SHARED_STAGES: frozenset[str] = frozenset({"prepare"})
# Cross-arch single-warp occupancy floor (14 CTAs/CU across all current SM80-SM121 and RDNA4
# GPUs, defensively bounded by 2 CTA slots below any target's hardware block limit).
_MAX_TARGET_CTAS_PER_CU = 14


def target_ctas_per_cu(target: AcceleratorTarget) -> int:
    """Return target resident CTAs/CU (14 on SM80-SM121/RDNA4, bounded by hardware block limit)."""
    return max(1, min(_MAX_TARGET_CTAS_PER_CU, resolve_max_blocks_per_cu(target) - 2))


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def head_dim_bucket(head_dim: int) -> int:
    """Map an even ``head_dim`` in ``[2, 1024]`` to its compile-time ``BLOCK_D`` trait bucket."""
    return max(HEAD_DIM_BUCKETS[0], next_power_of_2(head_dim))


@dataclass(frozen=True, slots=True)
class QKVPreparePlan:
    """Resolved launch plan for ``qkv_prepare_kernel``."""

    num_warps: int
    tokens_per_cta: int = 1
    use_pdl: bool = False

    def __post_init__(self) -> None:
        if type(self.num_warps) is not int or self.num_warps not in (1, 2, 4, 8):
            raise ValueError(
                f"QKVPreparePlan.num_warps must be 1, 2, 4, or 8, got {self.num_warps!r}"
            )
        if type(self.tokens_per_cta) is not int or self.tokens_per_cta < 1:
            raise ValueError(
                f"QKVPreparePlan.tokens_per_cta must be a positive int, got {self.tokens_per_cta!r}"
            )
        if not isinstance(self.use_pdl, bool):
            raise ValueError(f"QKVPreparePlan.use_pdl must be a bool, got {self.use_pdl!r}")


@dataclass(frozen=True, slots=True)
class QKVPrepareOperands:
    """Validated runtime tensor and scalar operands for ``qkv_prepare_kernel``."""

    query: torch.Tensor | None
    key: torch.Tensor | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    value: torch.Tensor | None
    q_norm: Norm | None
    k_norm: Norm | None
    positions: torch.Tensor | None
    q_out: torch.Tensor
    k_out: torch.Tensor
    k_cache: torch.Tensor | None
    v_cache: torch.Tensor | None
    slot_indices: torch.Tensor | None
    paged: bool
    return_k: bool


__all__ = [
    "HEAD_DIM_BUCKETS",
    "MAX_HEAD_DIM",
    "SHARED_STAGES",
    "QKVPrepareOperands",
    "QKVPreparePlan",
    "head_dim_bucket",
    "next_power_of_2",
    "target_ctas_per_cu",
]

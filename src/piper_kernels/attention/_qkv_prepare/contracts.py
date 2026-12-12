"""Shared Triton-free launch contracts and operand bundles for ``prepare_attention_qkv``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

MAX_HEAD_DIM = 1024
SHARED_STAGES: frozenset[str] = frozenset({"prepare"})


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


@dataclass(frozen=True, slots=True)
class QKVPreparePlan:
    """Resolved launch plan for ``prepare_attention_qkv_kernel``."""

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
    """Validated runtime tensor and scalar operands for ``prepare_attention_qkv_kernel``."""

    query: torch.Tensor | None
    key: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    value: torch.Tensor | None
    q_norm_weight: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    norm_eps: float
    norm_weight_offset: float
    positions: torch.Tensor | None
    q_out: torch.Tensor
    k_out: torch.Tensor
    k_cache: torch.Tensor | None
    v_cache: torch.Tensor | None
    slot_indices: torch.Tensor | None
    paged: bool
    return_k: bool


class QKVPrepareBackend(Protocol):
    """Vendor planner protocol resolving shape/occupancy metadata to ``QKVPreparePlan``."""

    def supports_target(self, target: AcceleratorTarget) -> bool: ...

    def select_plan(
        self,
        target: AcceleratorTarget,
        *,
        total_tokens: int,
        total_heads: int,
        head_dim: int,
        num_sms: int = 0,
    ) -> QKVPreparePlan: ...


__all__ = [
    "MAX_HEAD_DIM",
    "SHARED_STAGES",
    "QKVPrepareBackend",
    "QKVPrepareOperands",
    "QKVPreparePlan",
    "next_power_of_2",
]

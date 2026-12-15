"""Shared Triton-free contracts and ABI constants for ``moe_router``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

SHARED_STAGES: frozenset[str] = frozenset({"tc", "simt", "topk"})

# Register-resident top-k bounds verified zero-spill across supported NVIDIA and AMD GPUs.
TRITON_MAX_EXPERTS = 2048
TRITON_MAX_TOP_K = 64
TRITON_MAX_SHARED = 64


@dataclass(frozen=True, slots=True)
class MoERouterInputs:
    """CPU shape and dtype metadata needed to plan ``moe_router`` launches."""

    rows: int
    num_experts: int
    hidden_size: int
    top_k: int
    num_shared_experts: int = 0
    num_shared_gates: int = 0
    is_same_16bit: bool = True
    has_fp32_routed_weight: bool = False
    has_fp32_shared_gate: bool = False


@dataclass(frozen=True, slots=True)
class MoERouterSplitKPlan:
    """Resolved Stage-1 Split-K TC/WMMA or SIMT launch configuration."""

    mode: Literal["tc", "simt"]
    block_m: int
    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class MoERouterTopKPlan:
    """Resolved register-resident Stage-2 scoring and ``tl.topk`` launch configuration."""

    block_e: int
    block_k: int
    block_s: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class MoERouterPlan:
    """Complete execution plan for ``moe_router`` across Stage 1, Stage 2, and compiler opts."""

    splitk: MoERouterSplitKPlan | None
    topk: MoERouterTopKPlan | None
    use_pdl: bool = False
    lds_only_fences: bool = False
    wave32_prep_grid: bool = False
    fuse_topk: bool = False


class MoERouterBackend(Protocol):
    """Vendor planner protocol resolving shape/occupancy metadata into ``MoERouterPlan``."""

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: MoERouterInputs,
        *,
        num_sms: int = 0,
    ) -> MoERouterPlan: ...


__all__ = [
    "SHARED_STAGES",
    "TRITON_MAX_EXPERTS",
    "TRITON_MAX_SHARED",
    "TRITON_MAX_TOP_K",
    "MoERouterBackend",
    "MoERouterInputs",
    "MoERouterPlan",
    "MoERouterSplitKPlan",
    "MoERouterTopKPlan",
]

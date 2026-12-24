"""Shared Triton-free contracts and ABI constants for ``moe_router``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

SHARED_STAGES: frozenset[str] = frozenset(
    {"tc", "simt", "topk", "tc_max_rows", "simt_max_rows", "fused_simt_max_rows"}
)

# Register-resident top-k bounds verified zero-spill across supported NVIDIA and AMD GPUs.
TRITON_MAX_EXPERTS = 2048
TRITON_MAX_TOP_K = 64
TRITON_MAX_SHARED = 64
# Single-launch fused SIMT runs Stage-2 top-k inside Stage-1's 4-warp schedule; cap at E <= 1024
# so E > 1024 keeps 2-stage (4-warp Stage 1 + 8-warp Stage 2) without atomic/warp bloat.
FUSED_TOPK_MAX_EXPERTS = 1024

# Analytical Split-K occupancy & compile-count ABI bounds across NVIDIA SMs and AMD RDNA4 CUs:
# 16 warps/CU saturates RDNA4's 16-wave32/CU hardware ceiling (4x 4-warp or 2x 8-warp CTAs/CU).
ROUTER_TARGET_WARPS_PER_CU = 16
TC_MIN_BLOCK_K = 64
# Bounded powers-of-two Split-K caps compile specializations of tl.static_range(0, split_k).
TC_MAX_SPLIT_K = 16
SIMT_MAX_BLOCK_M = 16
SIMT_MIN_BLOCK_K = 64
SIMT_MAX_SPLIT_K = 8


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
    block_sg_k: int = 64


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
        num_multiprocessors: int = 0,
    ) -> MoERouterPlan: ...


__all__ = [
    "FUSED_TOPK_MAX_EXPERTS",
    "ROUTER_TARGET_WARPS_PER_CU",
    "SHARED_STAGES",
    "SIMT_MAX_BLOCK_M",
    "SIMT_MAX_SPLIT_K",
    "SIMT_MIN_BLOCK_K",
    "TC_MAX_SPLIT_K",
    "TC_MIN_BLOCK_K",
    "TRITON_MAX_EXPERTS",
    "TRITON_MAX_SHARED",
    "TRITON_MAX_TOP_K",
    "MoERouterBackend",
    "MoERouterInputs",
    "MoERouterPlan",
    "MoERouterSplitKPlan",
    "MoERouterTopKPlan",
]

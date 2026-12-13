"""Shared Triton-free contracts, plans, operands, and ABI helpers for Hyper-Connections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

SHARED_STAGES: frozenset[str] = frozenset(
    {"dense_m1", "dense_tc", "int8_m1", "int8_tc", "mhc_proj"}
)

HC_PREPARE_MAX_STREAMS = 8
HC_PREPARE_INT8_MAX_STREAMS = 8
HC_PREPARE_INT8_MAX_RANK = 1024
MHC_RMS_PROJ_MAX_STREAMS = 6
MHC_COMBINE_MAX_STREAMS = 8


@dataclass(frozen=True, slots=True)
class HcPrepareInputs:
    """CPU shape metadata needed to plan ``hc_prepare`` dense and ConvRot INT8 launches."""

    num_streams: int
    hidden_dim: int
    rank: int
    n_down: int
    total_rows: int | None = None


@dataclass(frozen=True, slots=True)
class MhcRmsProjInputs:
    """CPU shape and precision metadata needed to plan ``mhc_rms_proj_kernel``."""

    use_ieee_dot: bool
    split_fp32_w: bool
    block_n: int


@dataclass(frozen=True, slots=True)
class HcPrepareM1Plan:
    """Launch plan for the 2-kernel dense ``M=1`` fused ``hc_prepare`` path."""

    split_k: int
    down_block_n: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    up_block_h: int
    up_block_r: int
    up_num_warps: int
    up_num_stages: int


@dataclass(frozen=True, slots=True)
class HcPrepareTcPlan:
    """Launch plan for small-batch dense and ConvRot INT8 TC/WMMA ``hc_prepare``."""

    max_fused_rows: int
    split_k: int
    block_m: int
    down_block_n: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    reduce_block_n: int
    reduce_num_warps: int
    up_block_h: int
    up_block_r: int
    up_num_warps: int
    up_num_stages: int
    prep_default_warps: int = 8
    reduce_num_stages: int = 2
    use_pdl: bool = False
    lds_only_fences: bool = False


@dataclass(frozen=True, slots=True)
class HcPrepareInt8M1Operands:
    """Validated tensor operands handed from shared dispatch to a vendor ``M=1`` INT8 launcher."""

    x_flat: torch.Tensor
    down_qdata: torch.Tensor
    down_scale: torch.Tensor
    down_act_scale: torch.Tensor
    up_qdata: torch.Tensor
    up_scale: torch.Tensor
    up_act_scale: torch.Tensor
    down_bias: torch.Tensor | None
    up_bias: torch.Tensor | None
    inject_dense_weight: torch.Tensor | None
    inject_qdata: torch.Tensor | None
    inject_scale: torch.Tensor | None
    inject_bias: torch.Tensor | None
    branch_in: torch.Tensor
    inj_out: torch.Tensor
    num_streams: int
    hidden_dim: int
    rank: int
    flat_dim: int
    n_down: int
    inject_mode: int
    sw_inj_row: int
    use_silu: bool
    down_has_static_scale: bool
    up_has_static_scale: bool
    down_group_size: int
    up_group_size: int


@dataclass(frozen=True, slots=True)
class HcPrepareInt8M1Plan:
    """Launch plan for NVIDIA (3-kernel) and AMD RDNA4 (2-kernel) ``M=1`` INT8 paths."""

    down_block_n: int
    down_block_k: int
    down_num_warps: int
    up_block_h: int
    up_block_r_u32: int
    up_num_warps: int
    align_bytes: int
    launch: Callable[[HcPrepareInt8M1Operands], None] = field(compare=False, repr=False)
    active_split_k: int = 1
    reduce_split_k: int = 1
    down_one_shot: bool = False
    reduce_block_r: int = 0
    reduce_num_warps: int = 0
    use_pdl: bool = False


@dataclass(frozen=True, slots=True)
class MhcRmsProjPlan:
    """Resolved launch plan for ``mhc_rms_proj_kernel``."""

    block_m: int
    block_k: int
    num_warps: int
    num_stages: int


class HyperConnectionsBackend(Protocol):
    """Vendor planner protocol resolving Hyper-Connections shapes into launch plans."""

    def plan_dense_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareM1Plan: ...

    def plan_dense_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan: ...

    def plan_int8_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
    ) -> HcPrepareInt8M1Plan: ...

    def plan_int8_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan: ...

    def plan_mhc_rms_proj(
        self,
        target: AcceleratorTarget,
        inputs: MhcRmsProjInputs,
    ) -> MhcRmsProjPlan: ...


def snap_stream_aligned_split_k(
    desired_split_k: int, *, num_streams: int, hidden_dim: int, block_k: int
) -> int:
    """Snap ``split_k`` to ``num_streams * s`` with ``s`` dividing ``hidden_dim // block_k``.

    Guarantees every Split-K CTA stays inside a single stream so ``hc_down_int8_tc_kernel``
    accumulates in pure INT32 with one per-stream activation scale multiply at store time.
    """
    if hidden_dim % block_k != 0:
        return desired_split_k
    k_tiles_per_stream = hidden_dim // block_k
    max_per_stream = max(1, desired_split_k // num_streams)
    for per_stream in range(min(max_per_stream, k_tiles_per_stream), 0, -1):
        if k_tiles_per_stream % per_stream == 0:
            return num_streams * per_stream
    return num_streams


__all__ = [
    "HC_PREPARE_INT8_MAX_RANK",
    "HC_PREPARE_INT8_MAX_STREAMS",
    "HC_PREPARE_MAX_STREAMS",
    "MHC_COMBINE_MAX_STREAMS",
    "MHC_RMS_PROJ_MAX_STREAMS",
    "SHARED_STAGES",
    "HcPrepareInputs",
    "HcPrepareInt8M1Operands",
    "HcPrepareInt8M1Plan",
    "HcPrepareM1Plan",
    "HcPrepareTcPlan",
    "HyperConnectionsBackend",
    "MhcRmsProjInputs",
    "MhcRmsProjPlan",
    "snap_stream_aligned_split_k",
]

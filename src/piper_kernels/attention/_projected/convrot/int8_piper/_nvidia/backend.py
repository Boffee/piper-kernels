"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig, TraitTable

from ..._nvidia import _isa as nvidia_isa
from .._launch import launch_triton_key, launch_triton_query, launch_triton_value
from ..contracts import (
    HEAD_DIM_VALUES,
    ProjectionOperation,
    SparseKeyOperands,
    SparseProjectionInputs,
    SparseProjectionPlan,
    SparseQueryOperands,
    SparseValueOperands,
)
from .launch import (
    NvidiaProjectionLaunch,
    check_operands_aligned,
    launch_key,
    launch_query,
    launch_value,
)
from .tuning import (
    NvidiaArchTuning,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch


def _stage_table(
    arch: NvidiaArchTuning,
    operation: ProjectionOperation,
) -> TraitTable[TileConfig]:
    if operation == "query":
        return arch.query
    if operation == "key":
        return arch.key
    return arch.value


class NvidiaSparseProjectionBackend:
    """Flat 1-shot NVIDIA SM8x/SM12x planner backend for sparse ConvRot INT8 projections."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for_target(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported NVIDIA sparse projection target: {target}")
        return arch

    def _resolve_target_and_arch(
        self,
        device: torch.device,
        *,
        target: AcceleratorTarget | None = None,
    ) -> tuple[AcceleratorTarget, NvidiaArchTuning]:
        resolved = AcceleratorTarget.from_device(device) if target is None else target
        return resolved, self._arch_for_target(resolved)

    @staticmethod
    def _plan_for_arch(
        target: AcceleratorTarget,
        arch: NvidiaArchTuning,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        if inputs.head_dim not in HEAD_DIM_VALUES:
            raise ValueError(
                f"Unsupported NVIDIA sparse projection head_dim={inputs.head_dim} "
                f"(expected one of {HEAD_DIM_VALUES})"
            )
        if nvidia_isa.supports_gluon(
            inputs.operation,
            input_features=inputs.input_features,
            head_dim=inputs.head_dim,
            rotary_dim=inputs.rotary_dim,
            operands_aligned=inputs.operands_aligned,
        ):
            return SparseProjectionPlan(
                kernel="gluon_tma" if target.supports_tma else "gluon_async_copy",
                block_m=nvidia_isa.GLUON_BLOCK_M,
                block_k=nvidia_isa.GLUON_BLOCK_K,
                heads_per_program=1,
                num_warps=nvidia_isa.GLUON_NUM_WARPS,
                num_stages=nvidia_isa.GLUON_NUM_STAGES,
                group_m=0,
                round_rsqrt_to_nearest=True,
                lds_only_fences=False,
                packed_value_layout=False,
                waves_per_eu=None,
            )
        cfg = _stage_table(arch, inputs.operation).select(head_dim=inputs.head_dim)
        return SparseProjectionPlan(
            kernel="triton",
            block_m=cfg.block_m,
            block_k=cfg.block_k,
            heads_per_program=cfg.block_n // inputs.head_dim,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            group_m=cfg.group_size_m,
            round_rsqrt_to_nearest=True,
            lds_only_fences=False,
            packed_value_layout=False,
            waves_per_eu=None,
        )

    @property
    def overlap_streams(self) -> bool:
        """Overlap multi-chunk attention and output projection on NVIDIA CUDA side streams."""
        return True

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        """Resolve ``inputs`` into a complete NVIDIA ``SparseProjectionPlan``."""
        arch = self._arch_for_target(target)
        return self._plan_for_arch(target, arch, inputs)

    def _resolve_plan(
        self,
        input_qdata: torch.Tensor,
        weight_qdata: torch.Tensor,
        *,
        operation: ProjectionOperation,
        head_dim: int,
        rotary_dim: int = 0,
        target: AcceleratorTarget | None = None,
    ) -> SparseProjectionPlan:
        resolved_target, arch = self._resolve_target_and_arch(input_qdata.device, target=target)
        heads = (
            weight_qdata.shape[0] // head_dim
            if head_dim > 0 and weight_qdata.shape[0] % head_dim == 0
            else 0
        )
        inputs = SparseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_qdata.shape[2],
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=check_operands_aligned(input_qdata, weight_qdata),
        )
        return self._plan_for_arch(resolved_target, arch, inputs)

    def project_query(
        self,
        operands: SparseQueryOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project a query window via NVIDIA Gluon or shared Triton."""
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="query",
                head_dim=operands.out[0].shape[3],
                rotary_dim=operands.cos.shape[1],
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_query(operands, NvidiaProjectionLaunch.from_plan(resolved))
            return
        launch_triton_query(operands, resolved)

    def project_key(
        self,
        operands: SparseKeyOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project keys via NVIDIA Gluon or shared Triton."""
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="key",
                head_dim=operands.out[0].shape[3],
                rotary_dim=operands.cos.shape[1],
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_key(operands, NvidiaProjectionLaunch.from_plan(resolved))
            return
        launch_triton_key(operands, resolved)

    def project_value(
        self,
        operands: SparseValueOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project values via NVIDIA Gluon or shared Triton."""
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="value",
                head_dim=operands.out[2].shape[-1],
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_value(operands, NvidiaProjectionLaunch.from_plan(resolved))
            return
        launch_triton_value(operands, resolved)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaSparseProjectionBackend:
    """Create an NVIDIA sparse projection backend optionally pinned to ``arch``."""
    return NvidiaSparseProjectionBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaSparseProjectionBackend", "make_backend"]

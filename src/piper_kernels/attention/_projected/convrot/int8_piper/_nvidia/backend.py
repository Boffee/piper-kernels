"""NVIDIA SM89/SM12x 1-shot planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from ..._nvidia import _isa as nvidia_isa
from .._launch import launch_triton_key, launch_triton_query, launch_triton_value
from ..contracts import (
    DenseKeyOperands,
    DenseProjectionInputs,
    DenseProjectionPlan,
    DenseQueryOperands,
    DenseValueOperands,
    ProjectionOperation,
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
    NvidiaProjectionTuning,
    match_projection_rule,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch


def _stage_tuning(
    arch: NvidiaArchTuning,
    operation: ProjectionOperation,
) -> NvidiaProjectionTuning:
    if operation == "query":
        return arch.query
    if operation == "key":
        return arch.key
    return arch.value


def _plan_to_launch(plan: DenseProjectionPlan) -> NvidiaProjectionLaunch:
    return NvidiaProjectionLaunch(
        kernel=plan.kernel,
        num_warps=plan.num_warps,
        value_mean_block_n=plan.value_mean_block_n,
    )


class NvidiaDenseProjectionBackend:
    """1-shot NVIDIA SM89/SM12x planner backend for dense ConvRot INT8 projections."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Dense projections have no NVIDIA tuning for {target}")
        return arch

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: DenseProjectionInputs,
    ) -> DenseProjectionPlan:
        """Resolve NVIDIA Gluon or shared Triton execution plan for ``(target, inputs)``."""
        arch = self._arch_for(target)
        gluon_eligible = nvidia_isa.supports_gluon(
            inputs.operation,
            input_features=inputs.input_features,
            head_dim=inputs.head_dim,
            rotary_dim=inputs.rotary_dim,
            operands_aligned=inputs.operands_aligned,
        )
        cfg = match_projection_rule(
            _stage_tuning(arch, inputs.operation),
            head_dim=inputs.head_dim,
            gluon_eligible=gluon_eligible,
        )
        return DenseProjectionPlan(
            accel_backend="cuda",
            kernel=cfg.kernel,
            block_m=cfg.block_m,
            block_k=cfg.block_k,
            heads_per_program=cfg.heads_per_program,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            group_m=cfg.group_m,
            round_rsqrt_to_nearest=cfg.round_rsqrt_to_nearest,
            value_mean_block_n=cfg.value_mean_block_n,
            lds_only_fences=False,
            waves_per_eu=None,
            packed_value=False,
        )

    def _resolve_plan(
        self,
        input_qdata: torch.Tensor,
        weight_qdata: torch.Tensor,
        *,
        operation: ProjectionOperation,
        head_dim: int,
        rotary_dim: int,
        target: AcceleratorTarget | None,
        plan: DenseProjectionPlan | None,
    ) -> DenseProjectionPlan:
        if plan is not None:
            return plan
        resolved_target = (
            AcceleratorTarget.from_device(input_qdata.device) if target is None else target
        )
        heads = weight_qdata.shape[0] // head_dim if head_dim > 0 else 0
        return self.plan_projection(
            resolved_target,
            DenseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=input_qdata.shape[2],
                heads=heads,
                rotary_dim=rotary_dim,
                operands_aligned=check_operands_aligned(input_qdata, weight_qdata),
            ),
        )

    def project_query(
        self,
        operands: DenseQueryOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None:
        """Project a query window via NVIDIA Gluon when eligible, else shared Triton."""
        resolved = self._resolve_plan(
            operands.input_qdata,
            operands.weight_qdata,
            operation="query",
            head_dim=operands.out[0].shape[3],
            rotary_dim=operands.cos.shape[1],
            target=target,
            plan=plan,
        )
        if resolved.uses_gluon:
            launch_query(operands, _plan_to_launch(resolved))
            return
        launch_triton_query(operands, resolved)

    def project_key(
        self,
        operands: DenseKeyOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None:
        """Project K1024-centered keys via NVIDIA Gluon when eligible, else shared Triton."""
        resolved = self._resolve_plan(
            operands.input_qdata,
            operands.weight_qdata,
            operation="key",
            head_dim=operands.out[0].shape[3],
            rotary_dim=operands.cos.shape[1],
            target=target,
            plan=plan,
        )
        if resolved.uses_gluon:
            launch_key(operands, _plan_to_launch(resolved))
            return
        launch_triton_key(operands, resolved)

    def project_value(
        self,
        operands: DenseValueOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None:
        """Project V1024-centered values via NVIDIA Gluon when eligible, else shared Triton."""
        resolved = self._resolve_plan(
            operands.input_qdata,
            operands.weight_qdata,
            operation="value",
            head_dim=operands.out[0].shape[2],
            rotary_dim=0,
            target=target,
            plan=plan,
        )
        if resolved.uses_gluon:
            launch_value(operands, _plan_to_launch(resolved))
            return
        launch_triton_value(operands, resolved)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaDenseProjectionBackend:
    """Create an NVIDIA dense projection backend, optionally pinned to ``arch``."""
    return NvidiaDenseProjectionBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaDenseProjectionBackend", "make_backend"]

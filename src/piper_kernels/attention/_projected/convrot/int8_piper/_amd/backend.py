"""AMD RDNA4 1-shot planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    resolve_qk_quantization,
)

from ..._amd import _isa as amd_isa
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
    AmdProjectionLaunch,
    check_operands_aligned,
    launch_key,
    launch_query,
    launch_value,
)
from .tuning import (
    AmdArchTuning,
    AmdProjectionTuning,
    match_projection_rule,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch


def _stage_tuning(
    arch: AmdArchTuning,
    operation: ProjectionOperation,
) -> AmdProjectionTuning:
    if operation == "query":
        return arch.query
    if operation == "key":
        return arch.key
    return arch.value


def _plan_to_launch(plan: DenseProjectionPlan) -> AmdProjectionLaunch:
    return AmdProjectionLaunch(
        block_k=plan.block_k,
        heads_per_program=plan.heads_per_program,
        num_warps=plan.num_warps,
        group_m=plan.group_m,
        waves_per_eu=plan.waves_per_eu,
        lds_only_fences=plan.lds_only_fences,
    )


class AmdDenseProjectionBackend:
    """1-shot AMD RDNA4 (gfx1200/gfx1201) planner backend for dense ConvRot INT8 projections."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, target: AcceleratorTarget) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Dense projections have no AMD tuning for {target}")
        return arch

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: DenseProjectionInputs,
    ) -> DenseProjectionPlan:
        """Resolve AMD RDNA4 Gluon or shared Triton execution plan for ``(target, inputs)``."""
        arch = self._arch_for(target)
        gluon_eligible = not (
            inputs.operation == "query" and inputs.per_thread_scales
        ) and amd_isa.supports_gluon(
            inputs.operation,
            head_dim=inputs.head_dim,
            input_features=inputs.input_features,
            heads=inputs.heads,
            rotary_dim=inputs.rotary_dim,
            operands_aligned=inputs.operands_aligned,
        )
        cfg = match_projection_rule(
            _stage_tuning(arch, inputs.operation),
            head_dim=inputs.head_dim,
            gluon_eligible=gluon_eligible,
        )
        return DenseProjectionPlan(
            accel_backend="hip",
            kernel=cfg.kernel,
            block_m=cfg.block_m,
            block_k=cfg.block_k,
            heads_per_program=cfg.heads_per_program,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            group_m=cfg.group_m,
            round_rsqrt_to_nearest=False,
            value_mean_block_n=None,
            lds_only_fences=cfg.lds_only_fences,
            waves_per_eu=cfg.waves_per_eu,
            packed_value=True,
        )

    def _resolve_plan(
        self,
        input_qdata: torch.Tensor,
        weight_qdata: torch.Tensor,
        *,
        operation: ProjectionOperation,
        head_dim: int,
        rotary_dim: int,
        storage_sequence_length: int,
        per_thread_scales: bool,
        target: AcceleratorTarget | None,
        plan: DenseProjectionPlan | None,
    ) -> DenseProjectionPlan:
        if plan is not None:
            return plan
        resolved_target = (
            AcceleratorTarget.from_device(input_qdata.device) if target is None else target
        )
        heads = (
            weight_qdata.shape[0] // head_dim
            if head_dim > 0 and weight_qdata.shape[0] % head_dim == 0
            else 0
        )
        aligned = check_operands_aligned(
            input_qdata,
            weight_qdata,
            operation=operation,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            storage_sequence_length=storage_sequence_length,
        )
        return self.plan_projection(
            resolved_target,
            DenseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=input_qdata.shape[2],
                heads=heads,
                rotary_dim=rotary_dim,
                operands_aligned=aligned,
                per_thread_scales=per_thread_scales,
            ),
        )

    def project_query(
        self,
        operands: DenseQueryOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None:
        """Project a query window via RDNA4 Gluon when eligible, else shared Triton."""
        query, query_scale = operands.out
        storage_length = query.shape[2]
        head_dim = query.shape[3]
        per_thread_scales = resolve_qk_quantization(query_scale, storage_length) == "per_thread"
        resolved = self._resolve_plan(
            operands.input_qdata,
            operands.weight_qdata,
            operation="query",
            head_dim=head_dim,
            rotary_dim=operands.cos.shape[1],
            storage_sequence_length=storage_length,
            per_thread_scales=per_thread_scales,
            target=target,
            plan=plan,
        )
        if resolved.uses_gluon and not per_thread_scales:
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
        """Project K1024-centered keys via RDNA4 Gluon when eligible, else shared Triton."""
        key_int8, _key_scale, _key_center = operands.out
        storage_length = key_int8.shape[2]
        head_dim = key_int8.shape[3]
        resolved = self._resolve_plan(
            operands.input_qdata,
            operands.weight_qdata,
            operation="key",
            head_dim=head_dim,
            rotary_dim=operands.cos.shape[1],
            storage_sequence_length=storage_length,
            per_thread_scales=False,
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
        """Project V1024-centered AMD-WMMA values via RDNA4 Gluon when eligible, else Triton."""
        value, _multiplier, _mean = operands.out
        head_dim = value.shape[2]
        storage_length = value.shape[3]
        resolved = self._resolve_plan(
            operands.input_qdata,
            operands.weight_qdata,
            operation="value",
            head_dim=head_dim,
            rotary_dim=0,
            storage_sequence_length=storage_length,
            per_thread_scales=False,
            target=target,
            plan=plan,
        )
        if resolved.uses_gluon:
            launch_value(operands, _plan_to_launch(resolved))
            return
        launch_triton_value(operands, resolved)


def make_backend(arch: AmdArchTuning | None = None) -> AmdDenseProjectionBackend:
    """Create an AMD RDNA4 dense projection backend, optionally pinned to ``arch``."""
    return AmdDenseProjectionBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdDenseProjectionBackend", "make_backend"]

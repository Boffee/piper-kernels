"""Pure AMD RDNA4 planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import (
    TILE_ROWS,
    ValueFormat,
    padded_sequence_length,
)

from ..._amd import _isa as amd_isa
from .._launch import launch_triton_key, launch_triton_query, launch_triton_value
from ..contracts import (
    ProjectionOperation,
    SparseKeyOperands,
    SparseProjectionInputs,
    SparseProjectionPlan,
    SparseQueryOperands,
    SparseValueOperands,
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


class AmdSparseProjectionBackend:
    """Flat 1-shot AMD RDNA4 planner backend for sparse ConvRot INT8 projections."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for_target(self, target: AcceleratorTarget) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported AMD sparse projection target: {target}")
        return arch

    def _arch_for_device(
        self,
        device: torch.device,
        *,
        target: AcceleratorTarget | None = None,
    ) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        resolved = AcceleratorTarget.from_device(device) if target is None else target
        return self._arch_for_target(resolved)

    @staticmethod
    def _plan_for_arch(
        arch: AmdArchTuning,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        gluon_eligible = (
            inputs.operation != "value" or inputs.value_format is ValueFormat.AMD_WMMA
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
        return SparseProjectionPlan(
            accel_backend="hip",
            kernel=cfg.kernel,
            block_m=cfg.block_m,
            block_k=cfg.block_k,
            heads_per_program=cfg.heads_per_program,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            group_m=cfg.group_m,
            round_rsqrt_to_nearest=False,
            lds_only_fences=cfg.lds_only_fences,
            waves_per_eu=cfg.waves_per_eu,
        )

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        """Resolve ``inputs`` into a complete AMD RDNA4 ``SparseProjectionPlan``."""
        arch = self._arch_for_target(target)
        return self._plan_for_arch(arch, inputs)

    def _resolve_plan(
        self,
        input_qdata: torch.Tensor,
        weight_qdata: torch.Tensor,
        *,
        operation: ProjectionOperation,
        head_dim: int,
        rotary_dim: int = 0,
        storage_sequence_length: int | None = None,
        value_format: ValueFormat = ValueFormat.AMD_WMMA,
        target: AcceleratorTarget | None = None,
    ) -> SparseProjectionPlan:
        arch = self._arch_for_device(input_qdata.device, target=target)
        resolved_storage = (
            padded_sequence_length(input_qdata.shape[1])
            if storage_sequence_length is None
            else storage_sequence_length
        )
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
            operands_aligned=check_operands_aligned(
                input_qdata,
                weight_qdata,
                storage_sequence_length=resolved_storage,
                rotary_dim=rotary_dim,
                head_dim=head_dim,
            ),
            value_format=value_format,
        )
        return self._plan_for_arch(arch, inputs)

    def partial_row_block_size(
        self,
        input_qdata: torch.Tensor,
        weight_qdata: torch.Tensor,
        *,
        operation: Literal["key", "value"],
        head_dim: int,
        rotary_dim: int = 0,
        value_format: ValueFormat = ValueFormat.TRANSPOSED,
        target: AcceleratorTarget | None = None,
    ) -> int:
        """Return RDNA4's row block height for partial K/V launches."""
        return self._resolve_plan(
            input_qdata,
            weight_qdata,
            operation=operation,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            value_format=value_format,
            target=target,
        ).block_m

    def project_query(
        self,
        operands: SparseQueryOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project a query window via RDNA4 Gluon or shared Triton."""
        query = operands.out[0]
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="query",
                head_dim=query.shape[3],
                rotary_dim=operands.cos.shape[1],
                storage_sequence_length=query.shape[2],
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_query(operands, AmdProjectionLaunch.from_plan(resolved))
            return
        launch_triton_query(operands, resolved)

    def project_key(
        self,
        operands: SparseKeyOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project keys via RDNA4 Gluon or shared Triton."""
        key = operands.out[0]
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="key",
                head_dim=key.shape[3],
                rotary_dim=operands.cos.shape[1],
                storage_sequence_length=key.shape[2],
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_key(operands, AmdProjectionLaunch.from_plan(resolved))
            return
        launch_triton_key(operands, resolved)

    def project_value(
        self,
        operands: SparseValueOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project values via RDNA4 Gluon or shared Triton."""
        value_mean = operands.out[2]
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="value",
                head_dim=value_mean.shape[-1],
                storage_sequence_length=value_mean.shape[2] * TILE_ROWS,
                value_format=operands.value_format,
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon and operands.value_format is ValueFormat.AMD_WMMA:
            launch_value(operands, AmdProjectionLaunch.from_plan(resolved))
            return
        launch_triton_value(operands, resolved)


def make_backend(arch: AmdArchTuning | None = None) -> AmdSparseProjectionBackend:
    """Create an AMD RDNA4 sparse projection backend optionally pinned to ``arch``."""
    return AmdSparseProjectionBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdSparseProjectionBackend", "make_backend"]

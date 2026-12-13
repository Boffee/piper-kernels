"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat

from ..._nvidia import _isa as nvidia_isa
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

    def _arch_for_device(
        self,
        device: torch.device,
        *,
        target: AcceleratorTarget | None = None,
    ) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        resolved = AcceleratorTarget.from_device(device) if target is None else target
        return self._arch_for_target(resolved)

    @staticmethod
    def _plan_for_arch(
        arch: NvidiaArchTuning,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        gluon_eligible = (
            inputs.operation != "value" or inputs.value_format is ValueFormat.TRANSPOSED
        ) and nvidia_isa.supports_gluon(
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
        return SparseProjectionPlan(
            accel_backend="cuda",
            kernel=cfg.kernel,
            block_m=cfg.block_m,
            block_k=cfg.block_k,
            heads_per_program=cfg.heads_per_program,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            group_m=cfg.group_m,
            round_rsqrt_to_nearest=cfg.round_rsqrt_to_nearest,
            lds_only_fences=False,
            waves_per_eu=None,
        )

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        """Resolve ``inputs`` into a complete NVIDIA ``SparseProjectionPlan``."""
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
        value_format: ValueFormat = ValueFormat.TRANSPOSED,
        target: AcceleratorTarget | None = None,
    ) -> SparseProjectionPlan:
        arch = self._arch_for_device(input_qdata.device, target=target)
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
        """Return NVIDIA's row block height for partial K/V launches."""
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
                value_format=operands.value_format,
                target=target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon and operands.value_format is ValueFormat.TRANSPOSED:
            launch_value(operands, NvidiaProjectionLaunch.from_plan(resolved))
            return
        launch_triton_value(operands, resolved)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaSparseProjectionBackend:
    """Create an NVIDIA sparse projection backend optionally pinned to ``arch``."""
    return NvidiaSparseProjectionBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaSparseProjectionBackend", "make_backend"]

"""Pure AMD RDNA4 planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig, TraitTable

from .._launch import launch_triton_key, launch_triton_query, launch_triton_value
from ..contracts import (
    HEAD_DIM_VALUES,
    MEAN_ROUTING,
    TILE_ROWS,
    ProjectionOperation,
    SparseKeyOperands,
    SparseProjectionInputs,
    SparseProjectionPlan,
    SparseQueryOperands,
    SparseValueOperands,
)
from .launch import (
    GLUON_BLOCK_M,
    GLUON_BLOCK_N,
    AmdProjectionLaunch,
    check_operands_aligned,
    launch_key,
    launch_query,
    launch_value,
)
from .tuning import (
    AmdArchTuning,
    gluon_waves_per_eu,
    resolve_arch_tuning,
    resolve_gluon_compile_options,
)

if TYPE_CHECKING:
    import torch

_GLUON_BLOCK_K = 64
_GLUON_NUM_WARPS = 8
_GLUON_NUM_STAGES = 2
_GLUON_GROUP_M = 8
_GLUON_ROTARY_DIMS: dict[int, tuple[int, ...]] = {
    64: (0, 32, 48, 64),
    128: (0, 32, 64, 96, 128),
}


def _supports_gluon(
    operation: ProjectionOperation,
    *,
    head_dim: int,
    input_features: int,
    heads: int,
    rotary_dim: int = 0,
    operands_aligned: bool = True,
) -> bool:
    """Return whether RDNA4's 128x128 4x2 Gluon kernels cover these operands."""
    if not operands_aligned or head_dim not in HEAD_DIM_VALUES:
        return False
    if input_features < _GLUON_BLOCK_K or input_features % _GLUON_BLOCK_K != 0:
        return False
    heads_per_program = GLUON_BLOCK_N // head_dim
    if heads <= 0 or heads % heads_per_program != 0:
        return False
    if operation == "value":
        return True
    return rotary_dim in _GLUON_ROTARY_DIMS[head_dim]


def _stage_table(
    arch: AmdArchTuning,
    operation: ProjectionOperation,
) -> TraitTable[TileConfig]:
    if operation == "query":
        return arch.query
    if operation == "key":
        return arch.key
    return arch.value


def _build_gluon_launch(
    plan: SparseProjectionPlan,
    operation: ProjectionOperation,
    *,
    target: AcceleratorTarget,
    head_dim: int = 128,
    rotary_dim: int = 0,
    mask_block_lengths: bool = False,
    mean_pool_summary: bool = False,
    emit_summaries: bool = True,
    has_norm: bool = True,
) -> AmdProjectionLaunch:
    if plan.kernel != "gluon":
        raise ValueError(f"Unsupported AMD Gluon projection kernel: {plan.kernel!r}")
    fence_attrs = LDS_ONLY_FENCE_ATTRS if plan.lds_only_fences else ()
    options = resolve_gluon_compile_options(
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        mask_rows=False,
        mask_block_lengths=mask_block_lengths,
        mean_pool_summary=mean_pool_summary,
        emit_summaries=emit_summaries,
        has_norm=has_norm,
        waves_per_eu=plan.waves_per_eu,
        lds_only_fence_attrs=fence_attrs,
    )
    tail_options = (
        resolve_gluon_compile_options(
            "key",
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            mask_rows=True,
            mask_block_lengths=mask_block_lengths,
            mean_pool_summary=mean_pool_summary,
            emit_summaries=emit_summaries,
            has_norm=has_norm,
            waves_per_eu=plan.waves_per_eu,
            lds_only_fence_attrs=fence_attrs,
        )
        if operation == "key"
        else None
    )
    return AmdProjectionLaunch(
        num_warps=plan.num_warps,
        group_m=plan.group_m,
        options=options,
        target=target,
        tail_options=tail_options,
    )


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

    @property
    def overlap_streams(self) -> bool:
        """Run multi-chunk attention and output projection sequentially on AMD RDNA4."""
        return False

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        """Resolve ``inputs`` into a complete AMD RDNA4 ``SparseProjectionPlan``."""
        arch = self._arch_for_target(target)
        if inputs.head_dim not in HEAD_DIM_VALUES:
            raise ValueError(
                f"Unsupported AMD sparse projection head_dim={inputs.head_dim} "
                f"(expected one of {HEAD_DIM_VALUES})"
            )
        if _supports_gluon(
            inputs.operation,
            head_dim=inputs.head_dim,
            input_features=inputs.input_features,
            heads=inputs.heads,
            rotary_dim=inputs.rotary_dim,
            operands_aligned=inputs.operands_aligned,
        ):
            return SparseProjectionPlan(
                kernel="gluon",
                block_m=GLUON_BLOCK_M,
                block_k=_GLUON_BLOCK_K,
                heads_per_program=GLUON_BLOCK_N // inputs.head_dim,
                num_warps=_GLUON_NUM_WARPS,
                num_stages=_GLUON_NUM_STAGES,
                group_m=_GLUON_GROUP_M,
                round_rsqrt_to_nearest=False,
                lds_only_fences=True,
                packed_value_layout=True,
                waves_per_eu=gluon_waves_per_eu(inputs.operation),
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
            round_rsqrt_to_nearest=False,
            lds_only_fences=True,
            packed_value_layout=True,
            waves_per_eu=None,
        )

    def _resolve_plan(
        self,
        input_qdata: torch.Tensor,
        weight_qdata: torch.Tensor,
        *,
        operation: ProjectionOperation,
        head_dim: int,
        target: AcceleratorTarget,
        rotary_dim: int = 0,
        storage_sequence_length: int | None = None,
    ) -> SparseProjectionPlan:
        resolved_storage = (
            ((input_qdata.shape[1] + TILE_ROWS - 1) // TILE_ROWS) * TILE_ROWS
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
        )
        return self.plan_projection(target, inputs)

    def project_query(
        self,
        operands: SparseQueryOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Project a query window via RDNA4 Gluon or shared Triton."""
        query = operands.out[0]
        resolved_target = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="query",
                head_dim=query.shape[3],
                rotary_dim=0 if operands.cos is None else operands.cos.shape[1],
                storage_sequence_length=query.shape[2],
                target=resolved_target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_query(operands, _build_gluon_launch(resolved, "query", target=resolved_target))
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
        resolved_target = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        rotary_dim = 0 if operands.cos is None else operands.cos.shape[1]
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="key",
                head_dim=key.shape[3],
                rotary_dim=rotary_dim,
                storage_sequence_length=key.shape[2],
                target=resolved_target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_key(
                operands,
                _build_gluon_launch(
                    resolved,
                    "key",
                    target=resolved_target,
                    head_dim=key.shape[3],
                    rotary_dim=rotary_dim,
                    mask_block_lengths=operands.block_lengths is not None,
                    mean_pool_summary=operands.routing_mode == MEAN_ROUTING,
                    emit_summaries=operands.emit_summaries,
                    has_norm=operands.norm_epsilon is not None,
                ),
            )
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
        resolved_target = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        resolved = (
            self._resolve_plan(
                operands.input_qdata,
                operands.weight_qdata,
                operation="value",
                head_dim=value_mean.shape[-1],
                storage_sequence_length=value_mean.shape[2] * TILE_ROWS,
                target=resolved_target,
            )
            if plan is None
            else plan
        )
        if resolved.uses_gluon:
            launch_value(operands, _build_gluon_launch(resolved, "value", target=resolved_target))
            return
        launch_triton_value(operands, resolved)


def make_backend(arch: AmdArchTuning | None = None) -> AmdSparseProjectionBackend:
    """Create an AMD RDNA4 sparse projection backend optionally pinned to ``arch``."""
    return AmdSparseProjectionBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdSparseProjectionBackend", "make_backend"]

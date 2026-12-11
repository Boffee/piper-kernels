"""NVIDIA SM80+ 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8._packing import (
    fused_preparation_chunks,
    fused_preparation_warps,
)

from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    ResidualOperands,
    SwigluOperands,
)
from . import launch
from .launch import NvidiaGemmLaunch
from .tuning import (
    BASELINE_GEMM_CONFIG,
    FUSED_NUM_WARPS_VALUES,
    GROUPED_TRITON_FALLBACK,
    QUANTIZATION_NUM_WARPS_VALUES,
    ROTATION_NUM_WARPS_VALUES,
    NvidiaArchTuning,
    NvidiaGemmConfig,
    match_gemm_config,
    resolve_arch_tuning,
    validate_gemm_config,
)
from .tuning import supports_target as _tuning_supports_target

if TYPE_CHECKING:
    import torch


def _choices(values: tuple[int, ...]) -> str:
    *leading, last = values
    return f"{', '.join(map(str, leading))}, or {last}"


def _is_fp16_or_bf16(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and dtype.itemsize == 2


def _preparation_schedule(in_features: int) -> tuple[bool, int]:
    """Select single-pass fusion and warp count without consulting rows or output width."""
    fused_chunks = fused_preparation_chunks(in_features)
    if fused_chunks is None:
        return False, 4
    _, chunk_size = fused_chunks
    return True, fused_preparation_warps(chunk_size)


def _gemm_config_to_plan(in_features: int, cfg: NvidiaGemmConfig) -> LinearExecutionPlan:
    fused, fused_num_warps = _preparation_schedule(in_features)
    return LinearExecutionPlan(
        fuse_rotation_quantization=fused,
        fused_num_warps=fused_num_warps,
        rotation_num_warps=4,
        quantization_num_warps=8,
        matmul_block_m=cfg.block_m,
        matmul_block_n=cfg.block_n,
        matmul_block_k=cfg.block_k,
        matmul_num_warps=cfg.num_warps,
        matmul_num_stages=cfg.num_stages,
        matmul_group_m=cfg.group_m,
        matmul_kernel=cfg.kernel,
        triton_specialize_m=cfg.specialize_m,
        triton_explicit_bias_fma=cfg.explicit_bias_fma,
    )


def _replace_gemm_config(plan: LinearExecutionPlan, cfg: NvidiaGemmConfig) -> LinearExecutionPlan:
    return replace(
        plan,
        matmul_block_m=cfg.block_m,
        matmul_block_n=cfg.block_n,
        matmul_block_k=cfg.block_k,
        matmul_num_warps=cfg.num_warps,
        matmul_num_stages=cfg.num_stages,
        matmul_group_m=cfg.group_m,
        matmul_kernel=cfg.kernel,
        triton_specialize_m=cfg.specialize_m,
        triton_explicit_bias_fma=cfg.explicit_bias_fma,
    )


def _plan_to_gemm_config(plan: LinearExecutionPlan) -> NvidiaGemmConfig:
    return NvidiaGemmConfig(
        kernel=plan.matmul_kernel,
        block_m=plan.matmul_block_m,
        block_n=plan.matmul_block_n,
        block_k=plan.matmul_block_k,
        num_warps=plan.matmul_num_warps,
        num_stages=plan.matmul_num_stages,
        group_m=plan.matmul_group_m,
        specialize_m=plan.triton_specialize_m,
        explicit_bias_fma=plan.triton_explicit_bias_fma,
    )


def _plan_to_launch(plan: LinearExecutionPlan) -> NvidiaGemmLaunch:
    return NvidiaGemmLaunch(
        block_m=plan.matmul_block_m,
        block_n=plan.matmul_block_n,
        block_k=plan.matmul_block_k,
        num_warps=plan.matmul_num_warps,
        num_stages=plan.matmul_num_stages,
        group_m=plan.matmul_group_m,
        specialize_m=plan.matmul_specialize_m,
        explicit_bias_fma=plan.matmul_explicit_bias_fma,
    )


def validate_execution_plan(
    plan: LinearExecutionPlan, *, arch: str | None = None
) -> LinearExecutionPlan:
    """Validate NVIDIA preparation warp limits and GEMM kernel capabilities for ``plan``."""
    if plan.fused_num_warps not in FUSED_NUM_WARPS_VALUES:
        raise ValueError(
            f"ConvRot fused preparation num_warps must be {_choices(FUSED_NUM_WARPS_VALUES)}"
        )
    if plan.rotation_num_warps not in ROTATION_NUM_WARPS_VALUES:
        raise ValueError(
            f"ConvRot split rotation num_warps must be {_choices(ROTATION_NUM_WARPS_VALUES)}"
        )
    if plan.quantization_num_warps not in QUANTIZATION_NUM_WARPS_VALUES:
        raise ValueError(
            "ConvRot split quantization num_warps must be "
            f"{_choices(QUANTIZATION_NUM_WARPS_VALUES)}"
        )
    validate_gemm_config(_plan_to_gemm_config(plan), arch=arch)
    return plan


def baseline_execution_plan(*, in_features: int) -> LinearExecutionPlan:
    """Build the historical fixed schedule for explicit benchmark comparisons."""
    return _gemm_config_to_plan(in_features, BASELINE_GEMM_CONFIG)


def grouped_triton_plan(plan: LinearExecutionPlan) -> LinearExecutionPlan:
    """Keep preparation while selecting the rounding-compatible alignment fallback."""
    return _replace_gemm_config(plan, GROUPED_TRITON_FALLBACK)


class NvidiaBackend:
    """1-shot NVIDIA planner and launcher bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        if self._arch is not None:
            return self._arch if _tuning_supports_target(target) else None
        return resolve_arch_tuning(target)

    def supports_target(self, target: AcceleratorTarget) -> bool:
        """Return whether the NVIDIA INT8 linear implementation supports ``target``."""
        return _tuning_supports_target(target)

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int,
        rows: int | None = None,
        out_features: int | None = None,
    ) -> LinearExecutionPlan:
        """Select preparation and a concrete GEMM schedule, then build one execution plan."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 execution has no optimized policy for {target}")
        cfg = match_gemm_config(arch, rows=rows, out_features=out_features)
        return _gemm_config_to_plan(in_features, cfg)

    def supports_residual_epilogue(
        self,
        target: AcceleratorTarget,
        plan: LinearExecutionPlan,
        logical_dtype: torch.dtype,
    ) -> bool:
        """Return whether ``plan`` fuses the 16-bit residual epilogue on ``target``."""
        if not _is_fp16_or_bf16(logical_dtype):
            return False
        arch = self._resolve_arch(target)
        return arch is not None and plan.matmul_kernel in arch.gemm.residual_kernels

    def supports_swiglu_epilogue(
        self,
        target: AcceleratorTarget,
        plan: LinearExecutionPlan,
        logical_dtype: torch.dtype,
    ) -> bool:
        """Return whether ``plan`` fuses the 16-bit SwiGLU epilogue on ``target``."""
        if not _is_fp16_or_bf16(logical_dtype):
            return False
        arch = self._resolve_arch(target)
        return arch is not None and plan.matmul_kernel in arch.gemm.swiglu_kernels

    def _can_use_dp4a_gemv(
        self,
        target: AcceleratorTarget | None,
        plan: LinearExecutionPlan,
        operands: GemmOperands,
    ) -> bool:
        if (
            plan.matmul_kernel != "triton"
            or plan.matmul_block_m != 16
            or plan.matmul_block_n != 64
            or plan.matmul_specialize_m
            or not plan.matmul_explicit_bias_fma
        ):
            return False
        tensors = (
            (operands.input_qdata, operands.weight_qdata, operands.second_weight)
            if operands.paired
            else (operands.input_qdata, operands.weight_qdata)
        )
        if not launch.dp4a_operands_aligned(*tensors):
            return False
        resolved = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        arch = self._resolve_arch(resolved)
        if arch is None:
            return False
        gv = arch.gemv
        m, k = operands.input_qdata.shape
        total_n = operands.weight_qdata.shape[0] * (2 if operands.paired else 1)
        return (
            1 <= m <= gv.max_rows
            and total_n >= gv.min_out_features
            and k >= 16
            and k % 16 == 0
            and total_n * k >= gv.min_weight_bytes
        )

    def fused_rotate_quantize_input(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        group_size: int,
        *,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        num_warps: int,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Launch shared fused ConvRot rotation + INT8 quantization."""
        launch.fused_rotate_quantize_input(
            input,
            input_qdata,
            row_scales,
            group_size,
            activation_fn=activation_fn,
            input_scale=input_scale,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            num_warps=num_warps,
            target=target,
        )

    def quantize_input(
        self,
        rotated: torch.Tensor,
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        *,
        input_scale: torch.Tensor | None = None,
        num_warps: int,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Launch shared standalone INT8 input quantization."""
        launch.quantize_input(
            rotated,
            input_qdata,
            row_scales,
            input_scale=input_scale,
            num_warps=num_warps,
            target=target,
        )

    def launch_prepared_linear(
        self,
        operands: GemmOperands,
        *,
        logical_dtype: torch.dtype,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Launch the plan's NVIDIA GEMM kernel, falling back to grouped Triton if unaligned."""
        del logical_dtype
        plan = validate_execution_plan(execution_plan)
        if self._can_use_dp4a_gemv(target, plan, operands):
            launch.launch_dp4a_gemv(operands)
            return
        if plan.matmul_kernel in ("gluon_async_copy", "gluon_tma"):
            aligned_tensors = (
                (operands.input_qdata, operands.weight_qdata, operands.second_weight)
                if operands.paired
                else (operands.input_qdata, operands.weight_qdata)
            )
            if launch.operands_aligned(*aligned_tensors):
                spec = _plan_to_launch(plan)
                if plan.matmul_kernel == "gluon_tma":
                    launch.launch_gluon_tma_matmul(operands, spec)
                else:
                    launch.launch_gluon_async_copy_matmul(operands, spec)
                return
            plan = grouped_triton_plan(plan)
        launch.launch_triton_matmul(operands, plan)

    def supports_prepared_swiglu(
        self,
        weight_qdata: torch.Tensor,
        second_weight: torch.Tensor,
        logical_dtype: torch.dtype,
        *,
        rows: int | None = None,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Return whether paired INT8 projections can fuse SwiGLU via Gluon TMA or async copy."""
        del rows
        if not self.supports_swiglu_epilogue(target, execution_plan, logical_dtype):
            return False
        return launch.operands_aligned(weight_qdata, second_weight)

    def try_launch_prepared_swiglu(
        self,
        operands: SwigluOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch the dual-accumulator Gluon SwiGLU GEMM when supported; else False."""
        plan = validate_execution_plan(execution_plan)
        if not self.supports_prepared_swiglu(
            operands.weight_qdata,
            operands.second_weight,
            operands.output.dtype,
            execution_plan=plan,
            target=target,
        ):
            return False
        if not launch.operands_aligned(operands.input_qdata):
            return False
        m, _k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        if m and n:
            spec = _plan_to_launch(plan)
            if plan.matmul_kernel == "gluon_tma":
                launch.launch_gluon_tma_swiglu_matmul(operands, spec)
            else:
                launch.launch_gluon_async_copy_swiglu_matmul(operands, spec)
        return True

    def try_launch_prepared_residual(
        self,
        operands: ResidualOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch an SM8x/SM12x fused residual GEMM when supported; return False for fallback."""
        plan = validate_execution_plan(execution_plan)
        if not self.supports_residual_epilogue(target, plan, operands.residual_add.base.dtype):
            return False
        m, _k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        if m and n:
            arch = self._resolve_arch(target)
            if plan.matmul_kernel in ("gluon_tma", "gluon_async_copy"):
                if launch.operands_aligned(operands.input_qdata, operands.weight_qdata):
                    spec = _plan_to_launch(plan)
                    if plan.matmul_kernel == "gluon_tma":
                        launch.launch_gluon_tma_residual_matmul(operands, spec)
                    else:
                        launch.launch_gluon_async_copy_residual_matmul(operands, spec)
                    return True
                if arch is None or "triton" not in arch.gemm.residual_kernels:
                    return False
                plan = _replace_gemm_config(plan, arch.gemm.fallback)
            launch.launch_triton_residual_matmul(operands, _plan_to_launch(plan))
        return True

    def try_launch_multi_gemv(
        self,
        target: AcceleratorTarget,
        weight_qdata: Sequence[torch.Tensor],
        operands: MultiGemmOperands,
    ) -> bool:
        """Launch SM8x zero-SMEM Gluon ``dp4a`` multi-GEMV when eligible; else False."""
        arch = self._resolve_arch(target)
        if arch is None:
            return False
        gv = arch.gemv
        m, k = operands.input_qdata.shape
        total_n = sum(w.shape[0] for w in weight_qdata)
        if (
            not 1 <= m <= gv.max_rows
            or total_n < gv.min_out_features
            or k < 16
            or k % 16 != 0
            or total_n * k < gv.min_weight_bytes
            or not launch.dp4a_operands_aligned(operands.input_qdata, *weight_qdata)
        ):
            return False
        launch.launch_dp4a_multi_gemv(operands)
        return True


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Build an NVIDIA backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether the NVIDIA INT8 linear implementation supports ``target``."""
    return BACKEND.supports_target(target)


def select_execution_plan(
    target: AcceleratorTarget,
    *,
    in_features: int,
    rows: int | None = None,
    out_features: int | None = None,
) -> LinearExecutionPlan:
    """Select preparation and a concrete NVIDIA GEMM schedule for ``target``."""
    return BACKEND.select_execution_plan(
        target, in_features=in_features, rows=rows, out_features=out_features
    )


def supports_residual_epilogue(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    logical_dtype: torch.dtype,
) -> bool:
    """Return whether ``plan`` fuses the 16-bit residual epilogue on ``target``."""
    return BACKEND.supports_residual_epilogue(target, plan, logical_dtype)


def supports_swiglu_epilogue(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    logical_dtype: torch.dtype,
) -> bool:
    """Return whether ``plan`` fuses the 16-bit SwiGLU epilogue on ``target``."""
    return BACKEND.supports_swiglu_epilogue(target, plan, logical_dtype)


__all__ = [
    "BACKEND",
    "NvidiaBackend",
    "NvidiaGemmLaunch",
    "baseline_execution_plan",
    "grouped_triton_plan",
    "make_backend",
    "select_execution_plan",
    "supports_residual_epilogue",
    "supports_swiglu_epilogue",
    "supports_target",
    "validate_execution_plan",
]

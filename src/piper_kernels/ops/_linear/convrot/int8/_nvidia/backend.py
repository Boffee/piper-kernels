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

from .._launch import try_launch_int8_multi
from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    MultiGemmPlan,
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
    NvidiaGemvTuning,
    match_gemm_config,
    resolve_arch_tuning,
    validate_gemm_config,
)

if TYPE_CHECKING:
    import torch


def _choices(values: tuple[int, ...]) -> str:
    *leading, last = values
    return f"{', '.join(map(str, leading))}, or {last}"


def _is_fp16_or_bf16(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and dtype.itemsize == 2


def _dp4a_shape_eligible(gv: NvidiaGemvTuning, m: int, total_n: int, k: int) -> bool:
    return (
        1 <= m <= gv.max_rows
        and total_n >= gv.min_out_features
        and k >= 16
        and k % 16 == 0
        and total_n * k >= gv.min_weight_bytes
    )


def _gemm_config_to_plan(
    in_features: int, cfg: NvidiaGemmConfig, *, allow_dp4a_gemv: bool = False
) -> LinearExecutionPlan:
    fused_chunks = fused_preparation_chunks(in_features)
    fused_num_warps = 4 if fused_chunks is None else fused_preparation_warps(fused_chunks[1])
    return LinearExecutionPlan(
        fuse_rotation_quantization=fused_chunks is not None,
        fused_num_warps=fused_num_warps,
        rotation_num_warps=4,
        quantization_num_warps=8,
        gemm_block_m=cfg.block_m,
        gemm_block_n=cfg.block_n,
        gemm_block_k=cfg.block_k,
        gemm_num_warps=cfg.num_warps,
        gemm_num_stages=cfg.num_stages,
        gemm_group_m=cfg.group_m,
        gemm_kernel=cfg.kernel,
        triton_specialize_m=cfg.specialize_m,
        triton_explicit_bias_fma=cfg.explicit_bias_fma,
        allow_dp4a_gemv=allow_dp4a_gemv,
    )


def _replace_gemm_config(plan: LinearExecutionPlan, cfg: NvidiaGemmConfig) -> LinearExecutionPlan:
    return replace(
        plan,
        gemm_block_m=cfg.block_m,
        gemm_block_n=cfg.block_n,
        gemm_block_k=cfg.block_k,
        gemm_num_warps=cfg.num_warps,
        gemm_num_stages=cfg.num_stages,
        gemm_group_m=cfg.group_m,
        gemm_kernel=cfg.kernel,
        triton_specialize_m=cfg.specialize_m,
        triton_explicit_bias_fma=cfg.explicit_bias_fma,
        allow_dp4a_gemv=False,
    )


def _plan_to_launch(plan: LinearExecutionPlan) -> NvidiaGemmLaunch:
    return NvidiaGemmLaunch(
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        num_warps=plan.gemm_num_warps,
        num_stages=plan.gemm_num_stages,
        group_m=plan.gemm_group_m,
        specialize_m=plan.gemm_specialize_m,
        explicit_bias_fma=plan.gemm_explicit_bias_fma,
    )


class NvidiaBackend:
    """1-shot NVIDIA planner and launcher bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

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
            raise ValueError(f"ConvRot INT8 execution has no optimized tuning for {target}")
        cfg = match_gemm_config(arch, rows=rows, out_features=out_features)
        allow_gemv = (
            arch.gemv.max_rows > 0
            and bool(rows)
            and bool(out_features)
            and cfg == match_gemm_config(arch, rows=1, out_features=out_features)
        )
        return _gemm_config_to_plan(in_features, cfg, allow_dp4a_gemv=allow_gemv)

    @staticmethod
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
        validate_gemm_config(
            NvidiaGemmConfig(
                kernel=plan.gemm_kernel,
                block_m=plan.gemm_block_m,
                block_n=plan.gemm_block_n,
                block_k=plan.gemm_block_k,
                num_warps=plan.gemm_num_warps,
                num_stages=plan.gemm_num_stages,
                group_m=plan.gemm_group_m,
                specialize_m=plan.triton_specialize_m,
                explicit_bias_fma=plan.triton_explicit_bias_fma,
            ),
            arch=arch,
        )
        return plan

    @staticmethod
    def baseline_execution_plan(*, in_features: int) -> LinearExecutionPlan:
        """Build the historical fixed schedule for explicit benchmark comparisons."""
        return _gemm_config_to_plan(in_features, BASELINE_GEMM_CONFIG)

    @staticmethod
    def grouped_triton_plan(plan: LinearExecutionPlan) -> LinearExecutionPlan:
        """Keep preparation while selecting the rounding-compatible alignment fallback."""
        return _replace_gemm_config(plan, GROUPED_TRITON_FALLBACK)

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
        return arch is not None and plan.gemm_kernel in arch.gemm.residual_kernels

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
        return arch is not None and plan.gemm_kernel in arch.gemm.swiglu_kernels

    def _resolve_dp4a_gemv_arch(
        self,
        target: AcceleratorTarget | None,
        plan: LinearExecutionPlan,
        operands: GemmOperands,
    ) -> NvidiaArchTuning | None:
        m, k = operands.input_qdata.shape
        if (
            not plan.allow_dp4a_gemv
            or plan.gemm_kernel != "triton"
            or operands.input_qdata.device.type != "cuda"
        ):
            return None
        resolved = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        arch = self._resolve_arch(resolved)
        total_n = operands.weight_qdata.shape[0] * (2 if operands.paired else 1)
        if arch is None or not _dp4a_shape_eligible(arch.gemv, m, total_n, k):
            return None
        tensors = (
            (operands.input_qdata, operands.weight_qdata, operands.second_weight)
            if operands.paired
            else (operands.input_qdata, operands.weight_qdata)
        )
        return arch if launch.dp4a_operands_aligned(*tensors) else None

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
        plan = execution_plan
        gemv_arch = self._resolve_dp4a_gemv_arch(target, plan, operands)
        if gemv_arch is not None:
            launch.launch_dp4a_gemv(operands, use_pdl=gemv_arch.use_pdl)
            return
        if plan.gemm_kernel != "triton":
            aligned_tensors = (
                (operands.input_qdata, operands.weight_qdata, operands.second_weight)
                if operands.paired
                else (operands.input_qdata, operands.weight_qdata)
            )
            if launch.operands_aligned(*aligned_tensors):
                spec = _plan_to_launch(plan)
                if plan.gemm_kernel == "gluon_tma":
                    launch.launch_gluon_tma_gemm(operands, spec)
                else:
                    launch.launch_gluon_async_copy_gemm(operands, spec)
                return
            resolved = (
                AcceleratorTarget.from_device(operands.input_qdata.device)
                if target is None
                else target
            )
            arch = self._resolve_arch(resolved)
            plan = (
                self.grouped_triton_plan(plan)
                if arch is None
                else _replace_gemm_config(plan, arch.gemm.fallback)
            )
        launch.launch_triton_gemm(operands, plan)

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
        return self.supports_swiglu_epilogue(
            target, execution_plan, logical_dtype
        ) and launch.operands_aligned(weight_qdata, second_weight)

    def try_launch_prepared_swiglu(
        self,
        operands: SwigluOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch the dual-accumulator Gluon SwiGLU GEMM when supported; else False."""
        if not self.supports_swiglu_epilogue(target, execution_plan, operands.output.dtype):
            return False
        if not launch.operands_aligned(
            operands.input_qdata, operands.weight_qdata, operands.second_weight
        ):
            return False
        spec = _plan_to_launch(execution_plan)
        if execution_plan.gemm_kernel == "gluon_tma":
            launch.launch_gluon_tma_swiglu_gemm(operands, spec)
        else:
            launch.launch_gluon_async_copy_swiglu_gemm(operands, spec)
        return True

    def try_launch_prepared_residual(
        self,
        operands: ResidualOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch an NVIDIA fused residual GEMM when supported; return False for fallback."""
        if not _is_fp16_or_bf16(operands.residual_add.base.dtype):
            return False
        arch = self._resolve_arch(target)
        plan = execution_plan
        if arch is None or plan.gemm_kernel not in arch.gemm.residual_kernels:
            return False
        if plan.gemm_kernel != "triton":
            if launch.operands_aligned(operands.input_qdata, operands.weight_qdata):
                spec = _plan_to_launch(plan)
                if plan.gemm_kernel == "gluon_tma":
                    launch.launch_gluon_tma_residual_gemm(operands, spec)
                else:
                    launch.launch_gluon_async_copy_residual_gemm(operands, spec)
                return True
            if "triton" not in arch.gemm.residual_kernels:
                return False
            plan = _replace_gemm_config(plan, arch.gemm.fallback)
        launch.launch_triton_residual_gemm(operands, _plan_to_launch(plan))
        return True

    def try_launch_prepared_multi(
        self,
        operands: MultiGemmOperands,
        *,
        weight_qdata: Sequence[torch.Tensor],
        target: AcceleratorTarget,
    ) -> bool:
        """Launch NVIDIA ``dp4a`` multi-GEMV or shared Triton multi-GEMV/GEMM."""
        arch = self._resolve_arch(target)
        if arch is None:
            return False
        m, k = operands.input_qdata.shape
        total_n = sum(w.shape[0] for w in weight_qdata)
        if _dp4a_shape_eligible(arch.gemv, m, total_n, k) and launch.dp4a_operands_aligned(
            operands.input_qdata, *weight_qdata
        ):
            launch.launch_dp4a_multi_gemv(operands, use_pdl=arch.use_pdl)
            return True
        plan = self.multi_gemm_plan(target)
        return False if plan is None else try_launch_int8_multi(operands, plan)

    def multi_gemm_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int = 0,
        output_tiles: int = 0,
    ) -> MultiGemmPlan | None:
        """Return resolved NVIDIA multi-GEMM launch plan for ``target``, or ``None``."""
        del in_features, output_tiles
        arch = self._resolve_arch(target)
        if arch is None:
            return None
        mg = arch.multi_gemm
        return MultiGemmPlan(
            block_m=mg.block_m,
            block_n=mg.block_n,
            block_k=mg.block_k,
            num_warps=mg.num_warps,
            num_stages=mg.num_stages,
            explicit_bias_fma=mg.explicit_bias_fma,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Build an NVIDIA backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaBackend",
    "make_backend",
]

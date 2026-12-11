"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from collections.abc import Sequence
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
from .launch import AmdPairedLaunch, AmdResidualLaunch, AmdSharedLaunch
from .tuning import (
    PREP_NUM_WARPS_VALUES,
    AmdArchTuning,
    AmdGemmConfig,
    accumulator_seed,
    match_gemm_config,
    resolve_arch_tuning,
    validate_gemm_config,
)
from .tuning import supports_target as _tuning_supports_target

if TYPE_CHECKING:
    import torch


def _is_fp16_or_bf16(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and dtype.itemsize == 2


def supports_fused_preparation(in_features: int) -> bool:
    """Return whether AMD fuses rotation and quantization for ``in_features``."""
    return fused_preparation_chunks(in_features) is not None


def matmul_group_m(plan: LinearExecutionPlan) -> int:
    """Return the AMD cache-grouping factor stored on ``plan``."""
    return plan.matmul_group_m


def validate_execution_plan(
    plan: LinearExecutionPlan, *, arch: str | None = None
) -> LinearExecutionPlan:
    """Validate AMD wave32 preparation warp limits and GEMM tile constraints for ``plan``."""
    for name in ("fused_num_warps", "rotation_num_warps", "quantization_num_warps"):
        if getattr(plan, name) not in PREP_NUM_WARPS_VALUES:
            raise ValueError(f"AMD {name} must be a power of two from 1 through 32")
    validate_gemm_config(
        AmdGemmConfig(
            block_m=plan.matmul_block_m,
            block_n=plan.matmul_block_n,
            block_k=plan.matmul_block_k,
            num_warps=plan.matmul_num_warps,
            num_stages=plan.matmul_num_stages,
            group_m=plan.matmul_group_m,
        ),
        arch=arch,
    )
    return plan


def _supports_rdna4_128m_fast_path(
    arch: AmdArchTuning | None,
    plan: LinearExecutionPlan,
    *,
    in_features: int,
    out_features: int,
    rows: int | None = None,
    output_row_bytes: int | None = None,
) -> bool:
    """Check shared RDNA4 128-row schedule and signed-INT32 SRD byte bounds."""
    if (
        arch is None
        or not arch.gemm.enable_128m_fast_path
        or plan.matmul_block_m != 128
        or plan.matmul_num_warps != 8
        or plan.matmul_num_stages != 2
        or out_features <= 0
        or in_features <= 0
        or in_features * out_features >= 2**31
    ):
        return False
    if rows is None:
        return True
    if rows <= 64:
        return False
    if output_row_bytes is None:
        return False
    padded_rows = (rows + 127) // 128 * 128
    # Keep input, weight, and output byte/element offsets within signed INT32
    # so AMDGPU lowers memory ops to SRD buffer instructions.
    return padded_rows * max(in_features, output_row_bytes) < 2**31


class AmdBackend:
    """1-shot AMD RDNA4 planner and launcher bound to ``tuning.json`` (or an override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        if self._arch is not None:
            return self._arch if _tuning_supports_target(target) else None
        return resolve_arch_tuning(target)

    def supports_target(self, target: AcceleratorTarget) -> bool:
        """Select supported RDNA4 HIP architectures on Linux and Windows."""
        return _tuning_supports_target(target)

    def matmul_accumulator_seed(
        self, target: AcceleratorTarget, in_features: int, output_tiles: int
    ) -> int:
        """Return the ``0x155555`` zero-crossing seed for long INT8 reductions when enabled."""
        arch = self._resolve_arch(target)
        if arch is None:
            return 0
        return accumulator_seed(arch, in_features, output_tiles)

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int,
        rows: int | None = None,
        out_features: int | None = None,
    ) -> LinearExecutionPlan:
        """Select preparation by input width and GEMM tiling by operand shape."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 execution has no optimized policy for {target}")
        if in_features <= 0:
            raise ValueError("ConvRot preparation row width must be positive")
        fused_chunks = fused_preparation_chunks(in_features)
        fused_num_warps = 4 if fused_chunks is None else fused_preparation_warps(fused_chunks[1])
        cfg = match_gemm_config(arch, in_features=in_features, rows=rows, out_features=out_features)
        return LinearExecutionPlan(
            fuse_rotation_quantization=fused_chunks is not None,
            fused_num_warps=fused_num_warps,
            rotation_num_warps=4,
            quantization_num_warps=4,
            matmul_block_m=cfg.block_m,
            matmul_block_n=cfg.block_n,
            matmul_block_k=cfg.block_k,
            matmul_num_warps=cfg.num_warps,
            matmul_num_stages=cfg.num_stages,
            matmul_group_m=cfg.group_m,
        )

    def supports_paired_matmul(
        self,
        target: AcceleratorTarget,
        plan: LinearExecutionPlan,
        logical_dtype: torch.dtype,
        *,
        rows: int,
        in_features: int,
        out_features: int,
        output_row_stride: int,
    ) -> bool:
        """Select the shared-activation dual-accumulator GEMM on enabled RDNA4 GPUs."""
        arch = self._resolve_arch(target)
        return (
            (plan.matmul_block_n, plan.matmul_block_k) == (256, 64)
            and out_features % 128 == 0
            and in_features % 64 == 0
            and _supports_rdna4_128m_fast_path(
                arch,
                plan,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                output_row_bytes=logical_dtype.itemsize * output_row_stride,
            )
        )

    def supports_swiglu_epilogue(
        self,
        target: AcceleratorTarget,
        plan: LinearExecutionPlan,
        logical_dtype: torch.dtype,
        *,
        in_features: int,
        out_features: int,
        rows: int | None = None,
        output_row_stride: int | None = None,
    ) -> bool:
        """Return whether aligned RDNA4 16-bit paired GEMMs fuse the SwiGLU epilogue."""
        if not _is_fp16_or_bf16(logical_dtype):
            return False
        arch = self._resolve_arch(target)
        stride = out_features if output_row_stride is None else output_row_stride
        return (
            (plan.matmul_block_n, plan.matmul_block_k) == (256, 64)
            and out_features % 128 == 0
            and in_features % 64 == 0
            and _supports_rdna4_128m_fast_path(
                arch,
                plan,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                output_row_bytes=logical_dtype.itemsize * stride,
            )
        )

    def supports_residual_epilogue(
        self,
        target: AcceleratorTarget,
        plan: LinearExecutionPlan,
        logical_dtype: torch.dtype,
        *,
        rows: int,
        in_features: int,
        out_features: int,
    ) -> bool:
        """Return whether aligned RDNA4 16-bit GEMMs fuse the residual epilogue."""
        arch = self._resolve_arch(target)
        return (
            _is_fp16_or_bf16(logical_dtype)
            and (plan.matmul_block_n, plan.matmul_block_k) in ((128, 128), (256, 64))
            and out_features % plan.matmul_block_n == 0
            and in_features % plan.matmul_block_k == 0
            and _supports_rdna4_128m_fast_path(
                arch,
                plan,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                output_row_bytes=logical_dtype.itemsize * out_features,
            )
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
        """Launch RDNA4 paired SRD GEMM or shared INT8 GEMM for validated 2-D operands."""
        plan = validate_execution_plan(execution_plan)
        m, k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        resolved = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        arch = self._resolve_arch(resolved)
        use_lds = arch.gemm.use_lds_only_fences if arch is not None else False
        if operands.paired and self.supports_paired_matmul(
            resolved,
            plan,
            logical_dtype,
            rows=m,
            in_features=k,
            out_features=n,
            output_row_stride=operands.output.stride(0),
        ):
            output_tiles = ((m + 127) // 128) * (n // 128)
            spec = AmdPairedLaunch(
                accumulator_seed=self.matmul_accumulator_seed(resolved, k, output_tiles),
                use_lds_only_fences=use_lds,
                fuse_swiglu=False,
            )
            launch.launch_paired_matmul(operands, spec)
            return
        launch.launch_shared_matmul(
            operands,
            AmdSharedLaunch(
                plan=plan,
                group_m=plan.matmul_group_m,
                use_lds_only_fences=use_lds,
                target=resolved,
            ),
        )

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
        """Return whether paired INT8 projections can fuse SwiGLU on this target."""
        if (
            weight_qdata.ndim != 2
            or second_weight.shape != weight_qdata.shape
            or not weight_qdata.is_contiguous()
            or not second_weight.is_contiguous()
        ):
            return False
        out_features, in_features = weight_qdata.shape
        return self.supports_swiglu_epilogue(
            target,
            execution_plan,
            logical_dtype,
            in_features=in_features,
            out_features=out_features,
            rows=rows,
        )

    def try_launch_prepared_swiglu(
        self,
        operands: SwigluOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch fused RDNA4 SwiGLU GEMM when supported; return False for fallback."""
        plan = validate_execution_plan(execution_plan)
        if (
            not operands.input_qdata.is_contiguous()
            or not operands.weight_qdata.is_contiguous()
            or not operands.second_weight.is_contiguous()
            or operands.second_weight.shape != operands.weight_qdata.shape
        ):
            return False
        m, k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        if not self.supports_swiglu_epilogue(
            target,
            plan,
            operands.output.dtype,
            in_features=k,
            out_features=n,
            rows=m,
            output_row_stride=operands.output.stride(0),
        ):
            return False
        arch = self._resolve_arch(target)
        use_lds = arch.gemm.use_lds_only_fences if arch is not None else False
        output_tiles = ((m + 127) // 128) * (n // 128)
        launch.launch_swiglu_matmul(
            operands,
            AmdPairedLaunch(
                accumulator_seed=self.matmul_accumulator_seed(target, k, output_tiles),
                use_lds_only_fences=use_lds,
                fuse_swiglu=True,
            ),
        )
        return True

    def try_launch_prepared_residual(
        self,
        operands: ResidualOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch the RDNA4 fused residual GEMM when supported; return False for fallback."""
        plan = validate_execution_plan(execution_plan)
        m, k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        if not self.supports_residual_epilogue(
            target,
            plan,
            operands.residual_add.base.dtype,
            rows=m,
            in_features=k,
            out_features=n,
        ):
            return False
        if m and n:
            arch = self._resolve_arch(target)
            use_lds = arch.gemm.use_lds_only_fences if arch is not None else False
            output_tiles = ((m + 127) // 128) * (n // plan.matmul_block_n)
            launch.launch_residual_matmul(
                operands,
                AmdResidualLaunch(
                    block_n=plan.matmul_block_n,
                    block_k=plan.matmul_block_k,
                    accumulator_seed=self.matmul_accumulator_seed(target, k, output_tiles),
                    use_lds_only_fences=use_lds,
                ),
            )
        return True

    def try_launch_multi_gemv(
        self,
        target: AcceleratorTarget,
        weight_qdata: Sequence[torch.Tensor],
        operands: MultiGemmOperands,
    ) -> bool:
        """AMD uses the shared multi-projection Triton kernels."""
        del target, weight_qdata, operands
        return False


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Build an AMD backend, either resolving tuning per-target or pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()


def supports_target(target: AcceleratorTarget) -> bool:
    """Select supported RDNA4 HIP architectures on Linux and Windows."""
    return BACKEND.supports_target(target)


def select_execution_plan(
    target: AcceleratorTarget,
    *,
    in_features: int,
    rows: int | None = None,
    out_features: int | None = None,
) -> LinearExecutionPlan:
    """Select AMD RDNA4 preparation and GEMM schedule for ``target``."""
    return BACKEND.select_execution_plan(
        target, in_features=in_features, rows=rows, out_features=out_features
    )


def matmul_accumulator_seed(target: AcceleratorTarget, in_features: int, output_tiles: int) -> int:
    """Return the ``0x155555`` zero-crossing seed for long INT8 reductions when enabled."""
    return BACKEND.matmul_accumulator_seed(target, in_features, output_tiles)


def supports_paired_matmul(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    logical_dtype: torch.dtype,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    output_row_stride: int,
) -> bool:
    """Select the shared-activation dual-accumulator GEMM on enabled RDNA4 GPUs."""
    return BACKEND.supports_paired_matmul(
        target,
        plan,
        logical_dtype,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        output_row_stride=output_row_stride,
    )


def supports_swiglu_epilogue(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    logical_dtype: torch.dtype,
    *,
    in_features: int,
    out_features: int,
    rows: int | None = None,
    output_row_stride: int | None = None,
) -> bool:
    """Return whether aligned RDNA4 16-bit paired GEMMs fuse the SwiGLU epilogue."""
    return BACKEND.supports_swiglu_epilogue(
        target,
        plan,
        logical_dtype,
        in_features=in_features,
        out_features=out_features,
        rows=rows,
        output_row_stride=output_row_stride,
    )


def supports_residual_epilogue(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    logical_dtype: torch.dtype,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    """Return whether aligned RDNA4 16-bit GEMMs fuse the residual epilogue."""
    return BACKEND.supports_residual_epilogue(
        target,
        plan,
        logical_dtype,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )


__all__ = [
    "BACKEND",
    "AmdBackend",
    "AmdPairedLaunch",
    "AmdResidualLaunch",
    "AmdSharedLaunch",
    "make_backend",
    "matmul_accumulator_seed",
    "matmul_group_m",
    "select_execution_plan",
    "supports_fused_preparation",
    "supports_paired_matmul",
    "supports_residual_epilogue",
    "supports_swiglu_epilogue",
    "supports_target",
    "validate_execution_plan",
]

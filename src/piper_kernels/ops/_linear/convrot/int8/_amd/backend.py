"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import select_tile
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks

from .._launch import try_launch_int8_multi
from .._planning import select_int8_split_k
from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    MultiGemmPlan,
    ResidualOperands,
    SwigluOperands,
)
from . import launch
from .launch import AmdPairedLaunch, AmdResidualLaunch, AmdSharedLaunch
from .tuning import (
    AmdArchTuning,
    is_full_vgpr_gemm_tile,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch

_SRD_INT32_LIMIT = 2**31


def _is_fp16_or_bf16(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and dtype.itemsize == 2


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _supports_rdna4_srd_bounds(
    target: AcceleratorTarget,
    *,
    block_m: int,
    in_features: int,
    out_features: int,
    rows: int | None = None,
    output_row_bytes: int | None = None,
) -> bool:
    """Check signed-INT32 SRD byte bounds for RDNA4 specialized INT8 GEMM kernels."""
    if (
        not (target.is_amd_hip and target.is_supported)
        or out_features <= 0
        or in_features <= 0
        or in_features * out_features >= _SRD_INT32_LIMIT
    ):
        return False
    if rows is None:
        return True
    if rows <= 0 or output_row_bytes is None:
        return False
    padded_rows = (rows + block_m - 1) // block_m * block_m
    # Keep input, weight, and output byte/element offsets within signed INT32
    # so AMDGPU lowers memory ops to SRD buffer instructions.
    return padded_rows * max(in_features, output_row_bytes) < _SRD_INT32_LIMIT


def _supports_rdna4_specialized_tile(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    *,
    col_step: int,
    half_n: int,
    in_features: int,
    out_features: int,
    rows: int | None,
    output_row_bytes: int,
) -> bool:
    """Validate common RDNA4 WMMA tile-per-warp, alignment, and SRD bounds."""
    if (
        plan.gemm_split_k != 1
        or plan.gemm_block_m < 16
        or half_n < 16
        or plan.gemm_block_k < 16
        or not (
            _is_power_of_two(plan.gemm_block_m)
            and _is_power_of_two(half_n)
            and _is_power_of_two(plan.gemm_block_k)
        )
    ):
        return False
    # Require >=1 16x16 RDNA4 WMMA tile per warp so Triton avoids warp-split-K LDS reductions.
    if (plan.gemm_block_m // 16) * (half_n // 16) < plan.gemm_num_warps:
        return False
    return (
        out_features % col_step == 0
        and in_features % plan.gemm_block_k == 0
        and _supports_rdna4_srd_bounds(
            target,
            block_m=plan.gemm_block_m,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_row_bytes=output_row_bytes,
        )
    )


def _supports_paired_tile(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    *,
    in_features: int,
    out_features: int,
    rows: int | None,
    output_row_bytes: int,
) -> bool:
    if plan.gemm_block_n < 32 or plan.gemm_block_n % 2 != 0:
        return False
    half_n = plan.gemm_block_n // 2
    return _supports_rdna4_specialized_tile(
        target,
        plan,
        col_step=half_n,
        half_n=half_n,
        in_features=in_features,
        out_features=out_features,
        rows=rows,
        output_row_bytes=output_row_bytes,
    )


def _supports_residual_tile(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    logical_dtype: torch.dtype,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    if not _is_fp16_or_bf16(logical_dtype) or not 16 <= plan.gemm_block_n <= 256:
        return False
    half_n = 128 if plan.gemm_block_n == 256 else plan.gemm_block_n
    return _supports_rdna4_specialized_tile(
        target,
        plan,
        col_step=plan.gemm_block_n,
        half_n=half_n,
        in_features=in_features,
        out_features=out_features,
        rows=rows,
        output_row_bytes=logical_dtype.itemsize * out_features,
    )


def _paired_launch_spec(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    fuse_swiglu: bool,
) -> AmdPairedLaunch:
    half_n = plan.gemm_block_n // 2
    output_tiles = ((rows + plan.gemm_block_m - 1) // plan.gemm_block_m) * (out_features // half_n)
    return AmdPairedLaunch(
        block_m=plan.gemm_block_m,
        half_n=half_n,
        block_k=plan.gemm_block_k,
        group_m=plan.gemm_group_m,
        num_warps=plan.gemm_num_warps,
        num_stages=plan.gemm_num_stages,
        accumulator_seed=gfx1201_int8_accumulator_seed(target, in_features, output_tiles),
        fuse_swiglu=fuse_swiglu,
    )


class AmdBackend:
    """1-shot AMD RDNA4 planner and launcher bound to ``tuning.json`` (or an override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int,
        rows: int | None = None,
        out_features: int | None = None,
        num_sms: int | None = None,
        swiglu: bool = False,
    ) -> LinearExecutionPlan:
        """Select preparation by input width and GEMM tile via wave-occupancy cost."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 execution has no optimized tuning for {target}")
        if in_features <= 0:
            raise ValueError("ConvRot preparation row width must be positive")
        fused_chunks = fused_preparation_chunks(in_features)
        if not rows or not out_features:
            cfg = max(
                arch.gemm.tiles,
                key=lambda e: (e.config.block_m * e.config.block_n, e.wave_cost or 0.0),
            ).config
            gemm_split_k = 1
        else:
            del swiglu
            num_mps = resolve_multiprocessor_count(target, num_sms or 0)
            cfg = select_tile(arch.gemm, rows=rows, cols=out_features, num_multiprocessors=num_mps)
            gemm_split_k = select_int8_split_k(
                num_mps,
                rows=rows,
                out_features=out_features,
                in_features=in_features,
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                group_m=cfg.group_size_m,
            )
        return LinearExecutionPlan(
            fuse_rotation_quantization=fused_chunks is not None,
            gemm_block_m=cfg.block_m,
            gemm_block_n=cfg.block_n,
            gemm_block_k=cfg.block_k,
            gemm_num_warps=cfg.num_warps,
            gemm_num_stages=cfg.num_stages,
            gemm_group_m=cfg.group_size_m,
            gemm_split_k=gemm_split_k,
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
        if not _is_fp16_or_bf16(logical_dtype) or self._resolve_arch(target) is None:
            return False
        stride = out_features if output_row_stride is None else output_row_stride
        return _supports_paired_tile(
            target,
            plan,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_row_bytes=logical_dtype.itemsize * stride,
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
        m, k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        resolved = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        if (
            operands.paired
            and self._resolve_arch(resolved) is not None
            and _supports_paired_tile(
                resolved,
                execution_plan,
                rows=m,
                in_features=k,
                out_features=n,
                output_row_bytes=logical_dtype.itemsize * operands.output.stride(0),
            )
        ):
            launch.launch_paired_gemm(
                operands,
                _paired_launch_spec(
                    resolved,
                    execution_plan,
                    rows=m,
                    out_features=n,
                    in_features=k,
                    fuse_swiglu=False,
                ),
            )
            return
        full_vgpr_tile = is_full_vgpr_gemm_tile(
            execution_plan.gemm_block_m,
            execution_plan.gemm_block_n,
            execution_plan.gemm_num_warps,
        )
        launch.launch_shared_gemm(
            operands,
            AmdSharedLaunch(
                plan=execution_plan,
                target=resolved,
                aligned_m=False if full_vgpr_tile else None,
                per_tile_tail=False if full_vgpr_tile else None,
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
            execution_plan,
            operands.output.dtype,
            in_features=k,
            out_features=n,
            rows=m,
            output_row_stride=operands.output.stride(0),
        ):
            return False
        launch.launch_paired_gemm(
            operands,
            _paired_launch_spec(
                target,
                execution_plan,
                rows=m,
                out_features=n,
                in_features=k,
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
        m, k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        if self._resolve_arch(target) is None or not _supports_residual_tile(
            target,
            execution_plan,
            operands.residual_add.base.dtype,
            rows=m,
            in_features=k,
            out_features=n,
        ):
            return False
        output_tiles = ((m + execution_plan.gemm_block_m - 1) // execution_plan.gemm_block_m) * (
            n // execution_plan.gemm_block_n
        )
        launch.launch_residual_gemm(
            operands,
            AmdResidualLaunch(
                block_m=execution_plan.gemm_block_m,
                block_n=execution_plan.gemm_block_n,
                block_k=execution_plan.gemm_block_k,
                group_m=execution_plan.gemm_group_m,
                num_warps=execution_plan.gemm_num_warps,
                num_stages=execution_plan.gemm_num_stages,
                accumulator_seed=gfx1201_int8_accumulator_seed(target, k, output_tiles),
            ),
        )
        return True

    def try_launch_prepared_multi(
        self,
        operands: MultiGemmOperands,
        *,
        weight_qdata: Sequence[torch.Tensor],
        target: AcceleratorTarget,
    ) -> bool:
        """Launch shared Triton multi-GEMV/GEMM under AMD RDNA4 tuning and attrs."""
        del weight_qdata
        arch = self._resolve_arch(target)
        if arch is None:
            return False
        rows, in_features = operands.input_qdata.shape
        mg = arch.multi_gemm
        m_tiles = (rows + mg.block_m - 1) // mg.block_m
        n_tiles = sum((n + mg.block_n - 1) // mg.block_n for n in operands.ns[: operands.num_projs])
        plan = self.multi_gemm_plan(target, in_features=in_features, output_tiles=m_tiles * n_tiles)
        return False if plan is None else try_launch_int8_multi(operands, plan)

    def multi_gemm_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int = 0,
        output_tiles: int = 0,
    ) -> MultiGemmPlan | None:
        """Return resolved AMD RDNA4 multi-GEMM launch plan for ``target``, or ``None``."""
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
            explicit_bias_fma=False,
            accumulator_seed=gfx1201_int8_accumulator_seed(target, in_features, output_tiles),
            gemm_llvm_fn_attrs=launch.gemm_llvm_fn_attrs(),
            gemv_llvm_fn_attrs=launch.gemv_llvm_fn_attrs(),
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Build an AMD backend, either resolving tuning per-target or pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdBackend",
    "make_backend",
]

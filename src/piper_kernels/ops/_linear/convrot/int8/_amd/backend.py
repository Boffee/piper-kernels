"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    gfx1201_int8_accumulator_seed,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import select_tile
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
from .launch import AmdPairedLaunch, AmdResidualLaunch, AmdSharedLaunch
from .tuning import (
    AmdArchTuning,
    is_full_vgpr_gemm_tile,
    resolve_arch_tuning,
    supports_128m_fast_path,
)

if TYPE_CHECKING:
    import torch

_SRD_INT32_LIMIT = 2**31
# Fused 128x256 paired SwiGLU uses half the CTAs of unfused 128x128; once fused CTAs reach
# half the GPU's CUs, unfused Triton spills past 1 wave and loses to fusion.
_SWIGLU_MIN_CU_FILL_DENOM = 2


def _is_fp16_or_bf16(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and dtype.itemsize == 2


def _supports_rdna4_128m_fast_path(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    *,
    in_features: int,
    out_features: int,
    rows: int | None = None,
    output_row_bytes: int | None = None,
) -> bool:
    """Check shared RDNA4 128-row schedule eligibility and signed-INT32 SRD byte bounds."""
    if (
        not supports_128m_fast_path(target)
        or plan.gemm_block_m != 128
        or out_features <= 0
        or in_features <= 0
        or in_features * out_features >= _SRD_INT32_LIMIT
    ):
        return False
    if rows is None:
        return True
    if rows <= 0 or output_row_bytes is None:
        return False
    padded_rows = (rows + 127) // 128 * 128
    # Keep input, weight, and output byte/element offsets within signed INT32
    # so AMDGPU lowers memory ops to SRD buffer instructions.
    return padded_rows * max(in_features, output_row_bytes) < _SRD_INT32_LIMIT


def _supports_paired_tile(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    *,
    in_features: int,
    out_features: int,
    rows: int | None,
    output_row_bytes: int,
) -> bool:
    return (
        out_features % 128 == 0
        and in_features % 64 == 0
        and _supports_rdna4_128m_fast_path(
            target,
            plan,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_row_bytes=output_row_bytes,
        )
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
    return (
        _is_fp16_or_bf16(logical_dtype)
        and plan.gemm_num_warps == 8
        and plan.gemm_num_stages == 2
        and (plan.gemm_block_n, plan.gemm_block_k) in ((128, 128), (256, 64))
        and out_features % plan.gemm_block_n == 0
        and in_features % plan.gemm_block_k == 0
        and _supports_rdna4_128m_fast_path(
            target,
            plan,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_row_bytes=logical_dtype.itemsize * out_features,
        )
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
        fused_num_warps = 4 if fused_chunks is None else fused_preparation_warps(fused_chunks[1])
        if not rows or not out_features:
            cfg = max(
                arch.gemm.tiles,
                key=lambda e: (e.config.block_m * e.config.block_n, e.wave_cost or 0.0),
            ).config
        else:
            mps = resolve_multiprocessor_count(target, num_sms or 0)
            cfg = None
            if (
                swiglu
                and supports_128m_fast_path(target)
                and any(e.config.block_m == 128 for e in arch.gemm.tiles)
            ):
                # Paired SwiGLU passes out_features = 2*I; int8_paired_gemm_amd_kernel launches
                # 128x128 dual tiles (cdiv(M, 128) * (I // 128) == cdiv(M, 128) * (2*I // 256)).
                fused_ctas = ((rows + 127) // 128) * (out_features // 256)
                if fused_ctas * _SWIGLU_MIN_CU_FILL_DENOM >= mps:
                    cfg = select_tile(
                        arch.gemm,
                        rows=rows,
                        cols=out_features,
                        num_multiprocessors=mps,
                        predicate=lambda t: t.block_m == 128,
                    )
            if cfg is None:
                cfg = select_tile(arch.gemm, rows=rows, cols=out_features, num_multiprocessors=mps)
        return LinearExecutionPlan(
            fuse_rotation_quantization=fused_chunks is not None,
            fused_num_warps=fused_num_warps,
            rotation_num_warps=4,
            quantization_num_warps=4,
            gemm_block_m=cfg.block_m,
            gemm_block_n=cfg.block_n,
            gemm_block_k=cfg.block_k,
            gemm_num_warps=cfg.num_warps,
            gemm_num_stages=cfg.num_stages,
            gemm_group_m=cfg.group_size_m,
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
            output_tiles = ((m + 127) // 128) * (n // 128)
            launch.launch_paired_gemm(
                operands,
                AmdPairedLaunch(
                    accumulator_seed=gfx1201_int8_accumulator_seed(resolved, k, output_tiles),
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
            not _is_fp16_or_bf16(operands.output.dtype)
            or not operands.input_qdata.is_contiguous()
            or not operands.weight_qdata.is_contiguous()
            or not operands.second_weight.is_contiguous()
            or operands.second_weight.shape != operands.weight_qdata.shape
        ):
            return False
        m, k = operands.input_qdata.shape
        n = operands.weight_qdata.shape[0]
        if self._resolve_arch(target) is None or not _supports_paired_tile(
            target,
            execution_plan,
            rows=m,
            in_features=k,
            out_features=n,
            output_row_bytes=operands.output.dtype.itemsize * operands.output.stride(0),
        ):
            return False
        output_tiles = ((m + 127) // 128) * (n // 128)
        launch.launch_paired_gemm(
            operands,
            AmdPairedLaunch(
                accumulator_seed=gfx1201_int8_accumulator_seed(target, k, output_tiles),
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
        output_tiles = ((m + 127) // 128) * (n // execution_plan.gemm_block_n)
        launch.launch_residual_gemm(
            operands,
            AmdResidualLaunch(
                block_n=execution_plan.gemm_block_n,
                block_k=execution_plan.gemm_block_k,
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

"""NVIDIA SM80+ 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import (
    WARP_SIZE,
    AcceleratorTarget,
    device_multiprocessor_count,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import TileConfig, select_tile
from piper_kernels.weights._convrot.int8._packing import (
    fused_preparation_chunks,
    fused_preparation_warps,
)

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
from .launch import NvidiaGemmLaunch
from .tuning import (
    TRITON_RESIDUAL_MAX_ACCS_PER_THREAD,
    TRITON_UNALIGNED_MAX_ACCS_PER_THREAD,
    NvidiaArchTuning,
    resolve_arch_tuning,
    triton_tile_options,
    triton_tile_within_acc_budget,
)

if TYPE_CHECKING:
    import torch

# Unfused 128x128 Triton uses 2x the CTAs of fused 128x128 (= 128x256 paired) Gluon SwiGLU;
# once fused CTAs reach half the GPU's SMs, unfused Triton spills past 1 wave and loses to fusion.
_SWIGLU_MIN_SM_FILL_DENOM = 2
# Zero-SMEM dp4a GEMV uses 4 warps/CTA; yield to Split-K Triton GEMM when under 2 CTAs/SM
# (8 warps/SM) and Split-K actually activates to populate idle SMs.
_DP4A_MIN_CTAS_PER_SM = 2


def _supports_swiglu_variant(target: AcceleratorTarget, variant: str) -> bool:
    return variant == "gluon_async_copy" or (target.supports_tma and variant == "gluon_tma")


def _supports_residual_variant(target: AcceleratorTarget, variant: str) -> bool:
    if target.supports_tma:
        return variant in ("triton", "gluon_tma")
    return variant == "gluon_async_copy"


def _select_gemm_tile(
    target: AcceleratorTarget,
    arch: NvidiaArchTuning,
    *,
    rows: int | None,
    out_features: int | None,
    num_sms: int | None,
    swiglu: bool = False,
) -> TileConfig:
    if not rows or not out_features:
        return max(
            arch.gemm.tiles,
            key=lambda e: (e.config.block_m * e.config.block_n, e.wave_cost or 0.0),
        ).config
    sms = resolve_multiprocessor_count(target, num_sms or 0)
    if swiglu:
        has_swiglu = any(
            e.config.variant is not None and _supports_swiglu_variant(target, e.config.variant)
            for e in arch.gemm.tiles
        )
        if has_swiglu:
            best_gluon = select_tile(
                arch.gemm,
                rows=rows,
                cols=out_features,
                num_multiprocessors=sms,
                predicate=lambda t: (
                    t.variant is not None and _supports_swiglu_variant(target, t.variant)
                ),
            )
            # Paired SwiGLU passes out_features = 2*I and launches fused tiles at block_n // 2,
            # so cdiv(2*I, block_n) == cdiv(I, block_n // 2) is the exact fused CTA count too.
            gluon_ctas = ((rows + best_gluon.block_m - 1) // best_gluon.block_m) * (
                (out_features + best_gluon.block_n - 1) // best_gluon.block_n
            )
            if gluon_ctas * _SWIGLU_MIN_SM_FILL_DENOM >= sms:
                return best_gluon
    return select_tile(arch.gemm, rows=rows, cols=out_features, num_multiprocessors=sms)


def _is_fp16_or_bf16(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and dtype.itemsize == 2


def _tile_to_plan(
    target: AcceleratorTarget,
    in_features: int,
    cfg: TileConfig,
    *,
    allow_dp4a_gemv: bool = False,
    gemm_split_k: int = 1,
) -> LinearExecutionPlan:
    fused_chunks = fused_preparation_chunks(in_features)
    fused_num_warps = 4 if fused_chunks is None else fused_preparation_warps(fused_chunks[1])
    variant = cfg.variant or "triton"
    if variant == "triton":
        specialize_m, explicit_bias_fma = triton_tile_options(target, cfg.group_size_m)
    else:
        specialize_m, explicit_bias_fma = False, True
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
        gemm_group_m=cfg.group_size_m,
        gemm_kernel=variant,
        triton_specialize_m=specialize_m,
        triton_explicit_bias_fma=explicit_bias_fma,
        allow_dp4a_gemv=allow_dp4a_gemv,
        gemm_split_k=gemm_split_k,
    )


def _replace_triton_tile(
    target: AcceleratorTarget,
    plan: LinearExecutionPlan,
    cfg: TileConfig,
    *,
    specialize_m: bool | None = None,
    gemm_split_k: int = 1,
) -> LinearExecutionPlan:
    default_specialize_m, default_bias_fma = triton_tile_options(target, cfg.group_size_m)
    resolved_specialize_m = default_specialize_m if specialize_m is None else specialize_m
    explicit_bias_fma = default_bias_fma or (not resolved_specialize_m)
    return replace(
        plan,
        gemm_block_m=cfg.block_m,
        gemm_block_n=cfg.block_n,
        gemm_block_k=cfg.block_k,
        gemm_num_warps=cfg.num_warps,
        gemm_num_stages=cfg.num_stages,
        gemm_group_m=cfg.group_size_m,
        gemm_kernel="triton",
        triton_specialize_m=resolved_specialize_m,
        triton_explicit_bias_fma=explicit_bias_fma,
        allow_dp4a_gemv=False,
        gemm_split_k=gemm_split_k,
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

    def _triton_fallback_plan(
        self,
        target: AcceleratorTarget,
        arch: NvidiaArchTuning,
        plan: LinearExecutionPlan,
        *,
        rows: int,
        cols: int,
        device: torch.device,
        in_features: int | None = None,
        max_accs_per_thread: int = TRITON_UNALIGNED_MAX_ACCS_PER_THREAD,
        specialize_m: bool | None = None,
    ) -> LinearExecutionPlan:
        sms = resolve_multiprocessor_count(target, device_multiprocessor_count(device))
        cfg = select_tile(
            arch.gemm,
            rows=rows,
            cols=cols,
            num_multiprocessors=sms,
            predicate=lambda t: triton_tile_within_acc_budget(t, max_accs_per_thread),
        )
        split_k = (
            1
            if in_features is None
            else select_int8_split_k(
                sms,
                rows=rows,
                out_features=cols,
                in_features=in_features,
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                group_m=cfg.group_size_m,
            )
        )
        return _replace_triton_tile(
            target, plan, cfg, specialize_m=specialize_m, gemm_split_k=split_k
        )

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
        """Select preparation and a concrete GEMM schedule, then build one execution plan."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 execution has no optimized tuning for {target}")
        cfg = _select_gemm_tile(
            target, arch, rows=rows, out_features=out_features, num_sms=num_sms, swiglu=swiglu
        )
        variant = cfg.variant or "triton"
        split_k = 1
        if rows and out_features and variant == "triton":
            sms = resolve_multiprocessor_count(target, num_sms or 0)
            split_k = select_int8_split_k(
                sms,
                rows=rows,
                out_features=out_features,
                in_features=in_features,
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                group_m=cfg.group_size_m,
            )
        allow_gemv = (
            arch.dp4a_gemv_max_rows.limit > 0
            and rows is not None
            and 0 < rows <= arch.dp4a_gemv_max_rows.limit
            and bool(out_features)
        )
        return _tile_to_plan(
            target, in_features, cfg, allow_dp4a_gemv=allow_gemv, gemm_split_k=split_k
        )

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
        return arch is not None and _supports_swiglu_variant(target, plan.gemm_kernel)

    def _should_launch_dp4a_gemv(
        self,
        target: AcceleratorTarget | None,
        plan: LinearExecutionPlan,
        operands: GemmOperands,
    ) -> AcceleratorTarget | None:
        m, k = operands.input_qdata.shape
        if (
            not plan.allow_dp4a_gemv
            or plan.gemm_kernel != "triton"
            or operands.input_qdata.device.type != "cuda"
            or k <= 0
            or k % 16 != 0
        ):
            return None
        resolved = (
            AcceleratorTarget.from_device(operands.input_qdata.device) if target is None else target
        )
        arch = self._resolve_arch(resolved)
        if arch is None or not (1 <= m <= arch.dp4a_gemv_max_rows.limit):
            return None
        tensors = (
            (operands.input_qdata, operands.weight_qdata, operands.second_weight)
            if operands.paired
            else (operands.input_qdata, operands.weight_qdata)
        )
        if not launch.dp4a_operands_aligned(*tensors):
            return None
        n = operands.weight_qdata.shape[0]
        total_n = n * (2 if operands.paired else 1)
        sms = resolve_multiprocessor_count(
            resolved, device_multiprocessor_count(operands.input_qdata.device)
        )
        dp4a_ctas = (total_n + launch.GEMV_WARPS_N - 1) // launch.GEMV_WARPS_N
        if dp4a_ctas < _DP4A_MIN_CTAS_PER_SM * sms and plan.gemm_split_k > 1:
            return None
        return resolved

    def launch_prepared_linear(
        self,
        operands: GemmOperands,
        *,
        logical_dtype: torch.dtype,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Launch the plan's NVIDIA GEMM kernel, falling back to Triton if unaligned."""
        del logical_dtype
        plan = execution_plan
        gemv_target = self._should_launch_dp4a_gemv(target, plan, operands)
        if gemv_target is not None:
            launch.launch_dp4a_gemv(operands, use_pdl=gemv_target.supports_pdl)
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
            if arch is None:
                raise ValueError(f"ConvRot INT8 execution has no optimized tuning for {resolved}")
            total_n = operands.weight_qdata.shape[0] * (2 if operands.paired else 1)
            plan = self._triton_fallback_plan(
                resolved,
                arch,
                plan,
                rows=operands.input_qdata.shape[0],
                cols=total_n,
                device=operands.input_qdata.device,
                in_features=operands.input_qdata.shape[1],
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
        if arch is None or not _supports_residual_variant(target, plan.gemm_kernel):
            return False
        aligned = launch.operands_aligned(operands.input_qdata, operands.weight_qdata)
        if plan.gemm_kernel != "triton":
            if aligned:
                spec = _plan_to_launch(plan)
                if plan.gemm_kernel == "gluon_tma":
                    launch.launch_gluon_tma_residual_gemm(operands, spec)
                else:
                    launch.launch_gluon_async_copy_residual_gemm(operands, spec)
                return True
            if not _supports_residual_variant(target, "triton"):
                return False
            # Keep unaligned TMA residual fallback 0-spill and single-compile across dynamic M.
            plan = self._triton_fallback_plan(
                target,
                arch,
                plan,
                rows=operands.input_qdata.shape[0],
                cols=operands.weight_qdata.shape[0],
                device=operands.input_qdata.device,
                max_accs_per_thread=TRITON_UNALIGNED_MAX_ACCS_PER_THREAD,
                specialize_m=False,
            )
        else:
            max_accs = (
                TRITON_RESIDUAL_MAX_ACCS_PER_THREAD
                if aligned
                else TRITON_UNALIGNED_MAX_ACCS_PER_THREAD
            )
            if plan.gemm_block_m * plan.gemm_block_n > max_accs * WARP_SIZE * plan.gemm_num_warps:
                plan = self._triton_fallback_plan(
                    target,
                    arch,
                    plan,
                    rows=operands.input_qdata.shape[0],
                    cols=operands.weight_qdata.shape[0],
                    device=operands.input_qdata.device,
                    max_accs_per_thread=max_accs,
                    specialize_m=None if aligned else False,
                )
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
        if (
            1 <= m <= arch.dp4a_gemv_max_rows.limit
            and k > 0
            and k % 16 == 0
            and launch.dp4a_operands_aligned(operands.input_qdata, *weight_qdata)
        ):
            launch.launch_dp4a_multi_gemv(operands, use_pdl=target.supports_pdl)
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
            explicit_bias_fma=not target.supports_tma,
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

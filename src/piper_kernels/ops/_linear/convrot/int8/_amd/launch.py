"""Thin mechanical GPU launchers for AMD RDNA4 ConvRot INT8 linear kernels."""

# Triton launch options are not represented in static Python call signatures.
# pyright: reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import triton

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    ResidualOperands,
    SwigluOperands,
)
from ..triton import launch_int8_gemm
from .kernels import (
    LOG2E_FLOAT,
    amd_int8_residual_gemm_kernel,
    amd_paired_int8_gemm_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdPairedLaunch:
    """Resolved AMD RDNA4 paired/SwiGLU GEMM launch parameters."""

    accumulator_seed: int
    fuse_swiglu: bool = False


@dataclass(frozen=True, slots=True)
class AmdResidualLaunch:
    """Resolved AMD RDNA4 fused residual GEMM launch parameters."""

    block_n: int
    block_k: int
    accumulator_seed: int


@dataclass(frozen=True, slots=True)
class AmdSharedLaunch:
    """Resolved AMD RDNA4 shared Triton INT8 GEMM launch parameters."""

    plan: LinearExecutionPlan
    target: AcceleratorTarget
    aligned_m: bool | None = None
    per_tile_tail: bool | None = None


def gemm_compiler_options() -> dict[str, object]:
    """Return RDNA4 scheduling and LDS-only barrier attributes."""
    fence_attrs = amd_compiler_workarounds.lds_only_fence_options(True).get("llvm_fn_attrs", ())
    assert isinstance(fence_attrs, tuple)
    return {
        "llvm_fn_attrs": (
            ("amdgpu-sched-strategy", "iterative-ilp"),
            # Barriers here only guard LDS tile reuse, so prefetches need not drain.
            *fence_attrs,
        )
    }


def multi_compiler_options(*, is_gemm: bool) -> dict[str, object]:
    """Return RDNA4 compiler options for multi-projection GEMV or small-batch GEMM."""
    return (
        gemm_compiler_options()
        if is_gemm
        else amd_compiler_workarounds.lds_only_fence_options(True)
    )


def launch_paired_gemm(operands: GemmOperands | SwigluOperands, spec: AmdPairedLaunch) -> None:
    """Launch the RDNA4 paired dual-accumulator INT8 GEMM (with optional fused SwiGLU)."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    act = (
        operands.activation_spec
        if isinstance(operands, SwigluOperands) and operands.activation_spec is not None
        else ActivationSpec(activation_fn="swiglu")
    )
    output_tiles = triton.cdiv(m, 128) * (n // 128)
    with device_context(operands.input_qdata.device):
        amd_paired_int8_gemm_kernel[(output_tiles,)](
            operands.input_qdata,
            operands.weight_qdata,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_weight,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            m,
            operands.output.stride(0),
            act.gate_bound_value,
            act.up_bound_value,
            act.gate_alpha_value * LOG2E_FLOAT,
            act.up_bias_value,
            n=n,
            k=k,
            has_bias=operands.bias is not None,
            second_has_bias=operands.second_bias is not None,
            full_rows=m % 128 == 0,
            accumulator_seed=spec.accumulator_seed,
            fuse_swiglu=spec.fuse_swiglu,
            is_clamped=act.is_clamped,
            has_affine=act.has_affine,
            **gemm_compiler_options(),
            num_stages=2,
            num_warps=8,
        )


def launch_residual_gemm(operands: ResidualOperands, spec: AmdResidualLaunch) -> None:
    """Launch the RDNA4 fused residual INT8 GEMM kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    residual_add = operands.residual_add
    base = residual_add.base.view(-1, n)[operands.row_offset : operands.row_offset + m]
    output_tiles = triton.cdiv(m, 128) * (n // spec.block_n)
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = gate if reusable is None else reusable.gate
    with device_context(operands.input_qdata.device):
        amd_int8_residual_gemm_kernel[(output_tiles,)](
            operands.input_qdata,
            operands.weight_qdata,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            base,
            gate,
            reusable_gate,
            residual_add.gate_indices,
            operands.row_offset,
            gate.shape[0],
            0 if reusable is None else reusable.gate.shape[0],
            m,
            n=n,
            k=k,
            block_n=spec.block_n,
            block_k=spec.block_k,
            has_bias=operands.bias is not None,
            full_rows=m % 128 == 0,
            gate_row_stride=gate.stride(0),
            reusable_gate_row_stride=0 if reusable is None else reusable.gate.stride(0),
            has_reusable_update=reusable is not None,
            python_indexing=residual_add.python_indexing,
            accumulator_seed=spec.accumulator_seed,
            **gemm_compiler_options(),
            num_stages=2,
            num_warps=8,
        )


def launch_shared_gemm(operands: GemmOperands, spec: AmdSharedLaunch) -> None:
    """Launch the shared Triton INT8 GEMM kernel under AMD RDNA4 options."""
    launch_int8_gemm(
        operands.input_qdata,
        operands.weight_qdata,
        operands.output,
        operands.input_scale,
        operands.weight_scale,
        operands.bias,
        operands.second_weight,
        operands.second_scale,
        operands.second_bias,
        paired=operands.paired,
        execution_plan=spec.plan,
        group_m=spec.plan.gemm_group_m,
        aligned_m=spec.aligned_m,
        per_tile_tail=spec.per_tile_tail,
        target=spec.target,
        compiler_options=gemm_compiler_options(),
    )


__all__ = [
    "AmdPairedLaunch",
    "AmdResidualLaunch",
    "AmdSharedLaunch",
    "gemm_compiler_options",
    "launch_paired_gemm",
    "launch_residual_gemm",
    "launch_shared_gemm",
    "multi_compiler_options",
]

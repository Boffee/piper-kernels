"""Thin mechanical GPU launchers for AMD RDNA4 ConvRot INT8 linear kernels."""

# Triton launch options are not represented in static Python call signatures.
# pyright: reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import triton

from piper_kernels._input_activations import DEFAULT_SWIGLU_ACTIVATION
from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import launch_int8_gemm
from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    ResidualOperands,
    SwigluOperands,
)
from .kernels import (
    LOG2E_FLOAT,
    int8_paired_gemm_amd_kernel,
    int8_residual_gemm_amd_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdPairedLaunch:
    """Resolved AMD RDNA4 paired/SwiGLU GEMM launch parameters."""

    block_m: int
    half_n: int
    block_k: int
    group_m: int
    num_warps: int
    num_stages: int
    accumulator_seed: int
    fuse_swiglu: bool = False


@dataclass(frozen=True, slots=True)
class AmdResidualLaunch:
    """Resolved AMD RDNA4 fused residual GEMM launch parameters."""

    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_warps: int
    num_stages: int
    accumulator_seed: int


@dataclass(frozen=True, slots=True)
class AmdSharedLaunch:
    """Resolved AMD RDNA4 shared Triton INT8 GEMM launch parameters."""

    plan: LinearExecutionPlan
    target: AcceleratorTarget
    aligned_m: bool | None = None
    per_tile_tail: bool | None = None


_GEMM_SCHED_ATTRS: tuple[tuple[str, str], ...] = (("amdgpu-sched-strategy", "iterative-ilp"),)


def gemv_llvm_fn_attrs() -> tuple[tuple[str, str], ...]:
    """Return RDNA4 LDS-only barrier attributes for multi-projection GEMV."""
    return amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS


def gemm_llvm_fn_attrs() -> tuple[tuple[str, str], ...]:
    """Return RDNA4 scheduling and LDS-only barrier attributes for GEMM."""
    return (
        *_GEMM_SCHED_ATTRS,
        # Barriers here only guard LDS tile reuse, so prefetches need not drain.
        *amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS,
    )


def gemm_compiler_options() -> dict[str, object]:
    """Return RDNA4 scheduling and LDS-only barrier compiler options."""
    return amd_compiler_workarounds.lds_only_fence_options(True, extra_attrs=_GEMM_SCHED_ATTRS)


def launch_paired_gemm(operands: GemmOperands | SwigluOperands, spec: AmdPairedLaunch) -> None:
    """Launch the RDNA4 paired dual-accumulator INT8 GEMM (with optional fused SwiGLU)."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    act = (
        operands.activation
        if isinstance(operands, SwigluOperands) and operands.activation is not None
        else DEFAULT_SWIGLU_ACTIVATION
    )
    output_tiles = triton.cdiv(m, spec.block_m) * (n // spec.half_n)
    with device_context(operands.input_qdata.device):
        int8_paired_gemm_amd_kernel[(output_tiles,)](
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
            act._gate_bound_value,
            act._up_bound_value,
            act._gate_alpha_value * LOG2E_FLOAT,
            act._up_bias_value,
            n=n,
            k=k,
            block_m=spec.block_m,
            half_n=spec.half_n,
            block_k=spec.block_k,
            group_m=spec.group_m,
            has_bias=operands.bias is not None,
            second_has_bias=operands.second_bias is not None,
            full_rows=m % spec.block_m == 0,
            accumulator_seed=spec.accumulator_seed,
            fuse_swiglu=spec.fuse_swiglu,
            is_clamped=act._is_clamped,
            has_affine=act._has_affine,
            **gemm_compiler_options(),
            num_stages=spec.num_stages,
            num_warps=spec.num_warps,
        )


def launch_residual_gemm(operands: ResidualOperands, spec: AmdResidualLaunch) -> None:
    """Launch the RDNA4 fused residual INT8 GEMM kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    residual_add = operands.residual_add
    base = residual_add.base.view(-1, n)[operands.row_offset : operands.row_offset + m]
    output_tiles = triton.cdiv(m, spec.block_m) * (n // spec.block_n)
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = gate if reusable is None else reusable.gate
    with device_context(operands.input_qdata.device):
        int8_residual_gemm_amd_kernel[(output_tiles,)](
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
            block_m=spec.block_m,
            block_n=spec.block_n,
            block_k=spec.block_k,
            group_m=spec.group_m,
            has_bias=operands.bias is not None,
            full_rows=m % spec.block_m == 0,
            gate_row_stride=gate.stride(0),
            reusable_gate_row_stride=0 if reusable is None else reusable.gate.stride(0),
            has_reusable_update=reusable is not None,
            python_indexing=residual_add.python_indexing,
            accumulator_seed=spec.accumulator_seed,
            **gemm_compiler_options(),
            num_stages=spec.num_stages,
            num_warps=spec.num_warps,
        )


def launch_shared_gemm(operands: GemmOperands, spec: AmdSharedLaunch) -> None:
    """Launch the shared Triton INT8 GEMM kernel under AMD RDNA4 options."""
    launch_int8_gemm(
        operands,
        spec.plan,
        accelerator_backend="hip",
        aligned_m=spec.aligned_m,
        per_tile_tail=spec.per_tile_tail,
        compiler_options=gemm_compiler_options(),
        accumulator_seed_fn=partial(gfx1201_int8_accumulator_seed, spec.target),
    )


__all__ = [
    "AmdPairedLaunch",
    "AmdResidualLaunch",
    "AmdSharedLaunch",
    "gemm_compiler_options",
    "gemm_llvm_fn_attrs",
    "gemv_llvm_fn_attrs",
    "launch_paired_gemm",
    "launch_residual_gemm",
    "launch_shared_gemm",
]

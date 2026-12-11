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
from piper_kernels.weights._convrot.int8.triton import (
    fused_rotate_quantize_input,
    quantize_input,
)

from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    ResidualOperands,
    SwigluOperands,
)
from ..triton import launch_int8_matmul
from .kernels import (
    LOG2E_FLOAT,
    _amd_int8_residual_matmul_kernel,
    _paired_int8_matmul_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdPairedLaunch:
    """Resolved AMD RDNA4 paired/SwiGLU GEMM launch parameters."""

    accumulator_seed: int
    use_lds_only_fences: bool
    fuse_swiglu: bool = False


@dataclass(frozen=True, slots=True)
class AmdResidualLaunch:
    """Resolved AMD RDNA4 fused residual GEMM launch parameters."""

    block_n: int
    block_k: int
    accumulator_seed: int
    use_lds_only_fences: bool


@dataclass(frozen=True, slots=True)
class AmdSharedLaunch:
    """Resolved AMD RDNA4 shared Triton INT8 GEMM launch parameters."""

    plan: LinearExecutionPlan
    group_m: int
    use_lds_only_fences: bool
    target: AcceleratorTarget


def amd_matmul_compiler_options(*, use_lds_only_fences: bool = True) -> dict[str, object]:
    """Return RDNA4 scheduling and LDS-only barrier attributes."""
    if not use_lds_only_fences:
        return {}
    fence_attrs = amd_compiler_workarounds.lds_only_fence_options(True).get("llvm_fn_attrs", ())
    assert isinstance(fence_attrs, tuple)
    return {
        "llvm_fn_attrs": (
            ("amdgpu-sched-strategy", "iterative-ilp"),
            # Barriers here only guard LDS tile reuse, so prefetches need not drain.
            *fence_attrs,
        )
    }


def launch_paired_matmul(operands: GemmOperands, spec: AmdPairedLaunch) -> None:
    """Launch the RDNA4 paired dual-accumulator INT8 GEMM kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    act = ActivationSpec(activation_fn="swiglu")
    output_tiles = triton.cdiv(m, 128) * (n // 128)
    with device_context(operands.input_qdata.device):
        _paired_int8_matmul_kernel[(output_tiles,)](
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
            fuse_swiglu=False,
            is_clamped=act.is_clamped,
            has_affine=act.has_affine,
            **amd_matmul_compiler_options(use_lds_only_fences=spec.use_lds_only_fences),
            num_stages=2,
            num_warps=8,
        )


def launch_swiglu_matmul(operands: SwigluOperands, spec: AmdPairedLaunch) -> None:
    """Launch the RDNA4 dual-accumulator fused SwiGLU INT8 GEMM kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    act = (
        ActivationSpec(activation_fn="swiglu")
        if operands.activation_spec is None
        else operands.activation_spec
    )
    output_tiles = triton.cdiv(m, 128) * (n // 128)
    with device_context(operands.input_qdata.device):
        _paired_int8_matmul_kernel[(output_tiles,)](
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
            fuse_swiglu=True,
            is_clamped=act.is_clamped,
            has_affine=act.has_affine,
            **amd_matmul_compiler_options(use_lds_only_fences=spec.use_lds_only_fences),
            num_stages=2,
            num_warps=8,
        )


def launch_residual_matmul(operands: ResidualOperands, spec: AmdResidualLaunch) -> None:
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
        _amd_int8_residual_matmul_kernel[(output_tiles,)](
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
            **amd_matmul_compiler_options(use_lds_only_fences=spec.use_lds_only_fences),
            num_stages=2,
            num_warps=8,
        )


def launch_shared_matmul(operands: GemmOperands, spec: AmdSharedLaunch) -> None:
    """Launch the shared Triton INT8 GEMM kernel under AMD RDNA4 options."""
    launch_int8_matmul(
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
        group_m=spec.group_m,
        target=spec.target,
        compiler_options=amd_matmul_compiler_options(use_lds_only_fences=spec.use_lds_only_fences),
    )


__all__ = [
    "AmdPairedLaunch",
    "AmdResidualLaunch",
    "AmdSharedLaunch",
    "amd_matmul_compiler_options",
    "fused_rotate_quantize_input",
    "launch_paired_matmul",
    "launch_residual_matmul",
    "launch_shared_matmul",
    "launch_swiglu_matmul",
    "quantize_input",
]

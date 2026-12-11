"""Thin mechanical GPU launchers for NVIDIA ConvRot INT8 linear kernels."""

# Triton/Gluon launch options are not represented in static Python call signatures.
# pyright: reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._triton._nvidia_gluon_int8 import build_matrix_descriptor
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights._convrot.int8.triton import (
    fused_rotate_quantize_input,
    quantize_input,
)

from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    ResidualOperands,
    SwigluOperands,
)
from ..triton import (
    dynamic_m_int8_matmul_kernel,
    int8_residual_matmul_kernel,
    launch_int8_matmul,
)
from .kernels import (
    ASYNC_COPY_SWIGLU_BLOCK_N,
    ASYNC_COPY_SWIGLU_NUM_WARPS,
    ASYNC_COPY_SWIGLU_WARPS_M,
    ASYNC_COPY_SWIGLU_WIDE_BLOCK_N,
    ASYNC_COPY_SWIGLU_WIDE_WARPS_M,
    ASYNC_COPY_SWIGLU_WIDE_WARPS_N,
    ASYNC_COPY_WARPS_N,
    GEMV_STEP_U32,
    GEMV_WARPS_N,
    TMA_BLOCK_K,
    TMA_BLOCK_M,
    TMA_BLOCK_N,
    TMA_MAX_STAGES,
    TMA_NUM_WARPS,
    TMA_SWIGLU_BLOCK_N,
    _int8_dp4a_gemv_kernel,
    _int8_dp4a_multi_gemv_kernel,
    _int8_matmul_kernel,
    _int8_residual_matmul_kernel,
    _int8_swiglu_matmul_kernel,
    _int8_tma_matmul_kernel,
    _int8_tma_residual_matmul_kernel,
    _int8_tma_swiglu_matmul_kernel,
    dynamic_m_int8_residual_matmul_kernel,
)


@dataclass(frozen=True, slots=True)
class NvidiaGemmLaunch:
    """Resolved NVIDIA GEMM launch parameters handed from ``backend.py`` to ``launch.py``."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    specialize_m: bool = True
    explicit_bias_fma: bool = False


def operands_aligned(*operands: torch.Tensor) -> bool:
    """Return whether 2-D INT8 GEMM operands satisfy 16-byte Gluon contiguity and alignment."""
    return all(
        operand.ndim == 2
        and operand.is_contiguous()
        and operand.shape[1] > 0
        and operand.shape[1] % 16 == 0
        and operand.data_ptr() % 16 == 0
        for operand in operands
    )


def dp4a_operands_aligned(*operands: torch.Tensor) -> bool:
    """Return whether INT8 operands live on CUDA and satisfy 16-byte ``dp4a`` GEMV alignment."""
    return all(
        operand.device.type == "cuda"
        and operand.dtype is torch.int8
        and operand.is_contiguous()
        and operand.data_ptr() % 16 == 0
        for operand in operands
    )


def _compute_tma_k_schedule(k: int) -> tuple[int, int, int]:
    num_k_tiles = triton.cdiv(k, TMA_BLOCK_K)
    stages = min(TMA_MAX_STAGES, num_k_tiles)
    refill_tiles = num_k_tiles - stages
    return stages, refill_tiles // stages, refill_tiles % stages


def launch_triton_matmul(operands: GemmOperands, plan: LinearExecutionPlan) -> None:
    """Launch the shared Triton INT8 GEMM kernel under NVIDIA execution options."""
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
        execution_plan=plan,
        group_m=plan.matmul_group_m,
        specialize_m=plan.matmul_specialize_m,
        explicit_bias_fma=plan.matmul_explicit_bias_fma,
    )


def launch_triton_residual_matmul(operands: ResidualOperands, spec: NvidiaGemmLaunch) -> None:
    """Project into validated residual storage using the shared Triton residual kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    num_n_tiles = triton.cdiv(n, spec.block_n)
    row_block_count = triton.cdiv(m, spec.block_m)
    group_m = spec.group_m
    grid = (row_block_count * num_n_tiles,) if group_m else (row_block_count, num_n_tiles)
    kernel = (
        int8_residual_matmul_kernel if spec.specialize_m else dynamic_m_int8_residual_matmul_kernel
    )
    residual_add = operands.residual_add
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = None if reusable is None else reusable.gate
    with device_context(operands.input_qdata.device):
        kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            m,
            n,
            k,
            block_m=spec.block_m,
            block_n=spec.block_n,
            block_k=spec.block_k,
            has_bias=operands.bias is not None,
            aligned_m=spec.specialize_m and m % spec.block_m == 0,
            aligned_nk=n % spec.block_n == 0 and k % spec.block_k == 0,
            group_m=group_m,
            explicit_bias_fma=spec.explicit_bias_fma,
            per_tile_tail=bool(group_m) or not spec.specialize_m,
            residual_base_ptr=residual_add.base.view(-1, n)[operands.row_offset :],
            residual_gate_ptr=gate,
            residual_indices_ptr=residual_add.gate_indices,
            residual_reusable_gate_ptr=reusable_gate,
            residual_row_offset=operands.row_offset,
            residual_gate_row_stride=gate.stride(0),
            residual_gate_rows=gate.shape[0],
            residual_reusable_gate_row_stride=0
            if reusable_gate is None
            else reusable_gate.stride(0),
            residual_reusable_gate_rows=0 if reusable_gate is None else reusable_gate.shape[0],
            residual_has_reusable_update=reusable is not None,
            residual_python_indexing=residual_add.python_indexing,
            num_stages=spec.num_stages,
            num_warps=spec.num_warps,
        )


def launch_gluon_async_copy_matmul(operands: GemmOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one async-copy Gluon GEMM over ``[m, k]`` inputs and ``[n, k]`` weights."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    warps_m, warps_n = spec.block_m // 64, spec.block_n // 64
    grid = (
        triton.cdiv(m, spec.block_m) * triton.cdiv(n, spec.block_n) * (2 if operands.paired else 1),
    )
    with device_context(operands.input_qdata.device):
        _int8_matmul_kernel[grid](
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
            n,
            k,
            operands.output.stride(0),
            spec.block_m,
            spec.block_n,
            spec.block_k,
            spec.num_stages,
            spec.group_m,
            warps_m,
            operands.bias is not None,
            operands.paired,
            operands.second_bias is not None,
            k % spec.block_k == 0,
            warps_n,
            num_warps=spec.num_warps,
        )


def launch_gluon_async_copy_residual_matmul(
    operands: ResidualOperands, spec: NvidiaGemmLaunch
) -> None:
    """Launch one 16-bit async-copy Gluon GEMM with fused residual epilogue."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    warps_m, warps_n = spec.block_m // 64, spec.block_n // 64
    residual_add = operands.residual_add
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = None if reusable is None else reusable.gate
    grid = (triton.cdiv(m, spec.block_m) * triton.cdiv(n, spec.block_n),)
    with device_context(operands.input_qdata.device):
        _int8_residual_matmul_kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            m,
            n,
            k,
            residual_add.base.view(-1, n)[operands.row_offset :],
            gate,
            residual_add.gate_indices,
            reusable_gate if reusable_gate is not None else gate,
            operands.row_offset,
            gate.shape[0],
            0 if reusable_gate is None else reusable_gate.shape[0],
            spec.block_m,
            spec.block_n,
            spec.block_k,
            spec.num_stages,
            spec.group_m,
            warps_m,
            warps_n,
            operands.bias is not None,
            k % spec.block_k == 0,
            gate.stride(0),
            0 if reusable_gate is None else reusable_gate.stride(0),
            reusable is not None,
            residual_add.python_indexing,
            num_warps=spec.num_warps,
        )


def launch_gluon_async_copy_swiglu_matmul(operands: SwigluOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one dual-accumulator async-copy Gluon GEMM with fused 16-bit SwiGLU."""
    act = (
        ActivationSpec(activation_fn="swiglu")
        if operands.activation_spec is None
        else operands.activation_spec
    )
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    wide_n = spec.block_n == 256
    block_n = ASYNC_COPY_SWIGLU_WIDE_BLOCK_N if wide_n else ASYNC_COPY_SWIGLU_BLOCK_N
    warps_m = ASYNC_COPY_SWIGLU_WIDE_WARPS_M if wide_n else ASYNC_COPY_SWIGLU_WARPS_M
    warps_n = ASYNC_COPY_SWIGLU_WIDE_WARPS_N if wide_n else ASYNC_COPY_WARPS_N
    # 128x128 dual-accumulator SwiGLU uses 72 KiB at 3 stages (fits SM86/SM89 99 KiB SMEM).
    stages = min(spec.num_stages, 3) if wide_n else spec.num_stages
    grid = (triton.cdiv(m, spec.block_m) * triton.cdiv(n, block_n),)
    with device_context(operands.input_qdata.device):
        _int8_swiglu_matmul_kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.second_weight,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            m,
            n,
            k,
            operands.output.stride(0),
            act.gate_bound_value,
            act.up_bound_value,
            act.gate_alpha_value,
            act.up_bias_value,
            spec.block_m,
            spec.block_k,
            stages,
            spec.group_m,
            operands.bias is not None,
            operands.second_bias is not None,
            k % spec.block_k == 0,
            act.is_clamped,
            act.has_affine,
            block_n,
            warps_m,
            warps_n,
            num_warps=ASYNC_COPY_SWIGLU_NUM_WARPS,
        )


def launch_gluon_tma_matmul(operands: GemmOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one TMA Gluon GEMM over ``[m, k]`` inputs and ``[n, k]`` weights."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    stages, full_groups, tail_refills = _compute_tma_k_schedule(k)
    input_descriptor = build_matrix_descriptor(operands.input_qdata, TMA_BLOCK_M)
    weight_descriptor = build_matrix_descriptor(operands.weight_qdata, TMA_BLOCK_N)
    second_weight_descriptor = (
        build_matrix_descriptor(operands.second_weight, TMA_BLOCK_N)
        if operands.paired
        else weight_descriptor
    )
    grid = (
        triton.cdiv(m, TMA_BLOCK_M) * triton.cdiv(n, TMA_BLOCK_N) * (2 if operands.paired else 1),
    )
    with device_context(operands.input_qdata.device):
        _int8_tma_matmul_kernel[grid](
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            m,
            n,
            operands.output.stride(0),
            full_groups,
            stages,
            tail_refills,
            spec.group_m,
            operands.bias is not None,
            operands.paired,
            operands.second_bias is not None,
            num_warps=TMA_NUM_WARPS,
        )


def launch_gluon_tma_residual_matmul(operands: ResidualOperands, spec: NvidiaGemmLaunch) -> None:
    """Project into validated residual storage under a TMA native-epilogue plan."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    stages, full_groups, tail_refills = _compute_tma_k_schedule(k)
    input_descriptor = build_matrix_descriptor(operands.input_qdata, TMA_BLOCK_M)
    weight_descriptor = build_matrix_descriptor(operands.weight_qdata, TMA_BLOCK_N)
    residual_add = operands.residual_add
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = operands.output if reusable is None else reusable.gate
    grid = (triton.cdiv(m, TMA_BLOCK_M) * triton.cdiv(n, TMA_BLOCK_N),)
    with device_context(operands.input_qdata.device):
        _int8_tma_residual_matmul_kernel[grid](
            input_descriptor,
            weight_descriptor,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            m,
            n,
            full_groups,
            residual_add.base.view(-1, n)[operands.row_offset :],
            gate,
            residual_add.gate_indices,
            reusable_gate,
            operands.row_offset,
            gate.shape[0],
            0 if reusable is None else reusable.gate.shape[0],
            stages,
            tail_refills,
            spec.group_m,
            operands.bias is not None,
            gate.stride(0),
            0 if reusable is None else reusable.gate.stride(0),
            reusable is not None,
            residual_add.python_indexing,
            num_warps=TMA_NUM_WARPS,
        )


def launch_gluon_tma_swiglu_matmul(operands: SwigluOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one dual-accumulator SM120 TMA GEMM with fused BF16/FP16 SwiGLU."""
    act = (
        ActivationSpec(activation_fn="swiglu")
        if operands.activation_spec is None
        else operands.activation_spec
    )
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    stages, full_groups, tail_refills = _compute_tma_k_schedule(k)
    input_descriptor = build_matrix_descriptor(operands.input_qdata, TMA_BLOCK_M)
    weight_descriptor = build_matrix_descriptor(operands.weight_qdata, TMA_SWIGLU_BLOCK_N)
    second_weight_descriptor = build_matrix_descriptor(operands.second_weight, TMA_SWIGLU_BLOCK_N)
    grid = (triton.cdiv(m, TMA_BLOCK_M) * triton.cdiv(n, TMA_SWIGLU_BLOCK_N),)
    with device_context(operands.input_qdata.device):
        _int8_tma_swiglu_matmul_kernel[grid](
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            m,
            n,
            operands.output.stride(0),
            full_groups,
            act.gate_bound_value,
            act.up_bound_value,
            act.gate_alpha_value,
            act.up_bias_value,
            stages,
            tail_refills,
            spec.group_m,
            operands.bias is not None,
            operands.second_bias is not None,
            act.is_clamped,
            act.has_affine,
            num_warps=TMA_NUM_WARPS,
        )


def launch_dp4a_gemv(operands: GemmOperands) -> None:
    """Launch SM8x zero-SMEM Gluon ``dp4a`` GEMV for ``M = 1..4``."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    k_u32 = k // 4
    grid = (triton.cdiv(n, GEMV_WARPS_N) * (2 if operands.paired else 1),)
    with device_context(operands.input_qdata.device):
        _int8_dp4a_gemv_kernel[grid](
            operands.input_qdata.view(torch.uint32),
            operands.weight_qdata.view(torch.uint32),
            operands.output,
            operands.input_scale,
            operands.weight_scale.reshape(-1),
            operands.bias if operands.bias is not None else operands.output,
            operands.second_weight.view(torch.uint32),
            operands.second_scale.reshape(-1),
            operands.second_bias if operands.second_bias is not None else operands.output,
            m,
            n,
            k_u32,
            operands.output.stride(0),
            operands.bias is not None,
            operands.paired,
            operands.second_bias is not None,
            n % GEMV_WARPS_N != 0,
            k_u32 % GEMV_STEP_U32 != 0,
            num_warps=GEMV_WARPS_N,
        )


def launch_dp4a_multi_gemv(operands: MultiGemmOperands) -> None:
    """Launch SM8x zero-SMEM Gluon ``dp4a`` multi-projection GEMV for ``M = 1..4``."""
    m, k = operands.input_qdata.shape
    k_u32 = k // 4
    total_tiles = sum(triton.cdiv(n, GEMV_WARPS_N) for n in operands.ns[: operands.num_projs])
    u32_packed = tuple((w.view(torch.uint32), s, b, o, n) for w, s, b, o, n in operands.packed)
    p0, p1, p2, p3 = u32_packed
    with device_context(operands.input_qdata.device):
        _int8_dp4a_multi_gemv_kernel[(total_tiles,)](
            operands.input_qdata.view(torch.uint32),
            operands.input_scale,
            *p0,
            *p1,
            *p2,
            *p3,
            m,
            k_u32,
            operands.num_projs,
            operands.bias_mask,
            k_u32 % GEMV_STEP_U32 != 0,
            num_warps=GEMV_WARPS_N,
        )


__all__ = [
    "NvidiaGemmLaunch",
    "dp4a_operands_aligned",
    "dynamic_m_int8_matmul_kernel",
    "dynamic_m_int8_residual_matmul_kernel",
    "fused_rotate_quantize_input",
    "int8_residual_matmul_kernel",
    "launch_dp4a_gemv",
    "launch_dp4a_multi_gemv",
    "launch_gluon_async_copy_matmul",
    "launch_gluon_async_copy_residual_matmul",
    "launch_gluon_async_copy_swiglu_matmul",
    "launch_gluon_tma_matmul",
    "launch_gluon_tma_residual_matmul",
    "launch_gluon_tma_swiglu_matmul",
    "launch_triton_matmul",
    "launch_triton_residual_matmul",
    "operands_aligned",
    "quantize_input",
]

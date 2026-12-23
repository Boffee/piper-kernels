"""Thin mechanical GPU launchers for NVIDIA ConvRot INT8 linear kernels."""

# Triton/Gluon launch options are not represented in static Python call signatures.
# pyright: reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from piper_kernels._input_activations import DEFAULT_SWIGLU_ACTIVATION
from piper_kernels._triton._nvidia.tma import build_matrix_descriptor
from piper_kernels._triton.runtime import device_context

from .._launch import launch_int8_gemm
from ..contracts import (
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    ResidualOperands,
    SwigluOperands,
)
from ..kernels import int8_residual_gemm_kernel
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
    int8_async_copy_gemm_nvidia_kernel,
    int8_async_copy_residual_gemm_nvidia_kernel,
    int8_async_copy_swiglu_gemm_nvidia_kernel,
    int8_descriptor_swiglu_gemm_nvidia_kernel,
    int8_dp4a_gemv_nvidia_kernel,
    int8_dp4a_multi_gemv_nvidia_kernel,
    int8_dynamic_m_residual_gemm_nvidia_kernel,
    int8_swiglu_gemm_nvidia_kernel,
    int8_tma_gemm_nvidia_kernel,
    int8_tma_residual_gemm_nvidia_kernel,
    int8_tma_swiglu_gemm_nvidia_kernel,
)


def _swiglu_epilogue_args(
    operands: SwigluOperands,
) -> tuple[torch.Tensor, torch.Tensor, float, float, float, float, bool, bool, bool, bool]:
    act = DEFAULT_SWIGLU_ACTIVATION if operands.activation is None else operands.activation
    return (
        operands.bias if operands.bias is not None else operands.output,
        operands.second_bias if operands.second_bias is not None else operands.output,
        act._gate_bound_value,
        act._up_bound_value,
        act._gate_alpha_value,
        act._up_bias_value,
        operands.bias is not None,
        operands.second_bias is not None,
        act._is_clamped,
        act._has_affine,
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


def launch_triton_gemm(operands: GemmOperands, plan: LinearExecutionPlan) -> None:
    """Launch the shared Triton INT8 GEMM kernel under NVIDIA execution options."""
    launch_int8_gemm(operands, plan)


def launch_triton_residual_gemm(operands: ResidualOperands, spec: NvidiaGemmLaunch) -> None:
    """Project into validated residual storage using the shared Triton residual kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    num_n_tiles = triton.cdiv(n, spec.block_n)
    row_block_count = triton.cdiv(m, spec.block_m)
    group_m = spec.group_m
    grid = (row_block_count * num_n_tiles,) if group_m else (row_block_count, num_n_tiles)
    kernel = (
        int8_residual_gemm_kernel
        if spec.specialize_m
        else int8_dynamic_m_residual_gemm_nvidia_kernel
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


def launch_gluon_async_copy_gemm(operands: GemmOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one async-copy Gluon GEMM over ``[m, k]`` inputs and ``[n, k]`` weights."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    warps_m, warps_n = spec.block_m // 64, spec.block_n // 64
    grid = (
        triton.cdiv(m, spec.block_m) * triton.cdiv(n, spec.block_n) * (2 if operands.paired else 1),
    )
    with device_context(operands.input_qdata.device):
        int8_async_copy_gemm_nvidia_kernel[grid](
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


def launch_gluon_async_copy_residual_gemm(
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
        int8_async_copy_residual_gemm_nvidia_kernel[grid](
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


def launch_gluon_async_copy_swiglu_gemm(operands: SwigluOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one dual-accumulator async-copy Gluon GEMM with fused 16-bit SwiGLU."""
    up_bias_ptr, gate_bias_ptr, gb, ub, ga, ubias, has_up, has_gate, clamped, affine = (
        _swiglu_epilogue_args(operands)
    )
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    wide_n = spec.block_n == 256
    block_n = ASYNC_COPY_SWIGLU_WIDE_BLOCK_N if wide_n else ASYNC_COPY_SWIGLU_BLOCK_N
    warps_m = ASYNC_COPY_SWIGLU_WIDE_WARPS_M if wide_n else ASYNC_COPY_SWIGLU_WARPS_M
    warps_n = ASYNC_COPY_SWIGLU_WIDE_WARPS_N if wide_n else ASYNC_COPY_WARPS_N
    block_k = 64
    # 128x128 dual-accumulator SwiGLU uses 72 KiB at 3 stages (fits SM86/SM89 99 KiB SMEM).
    stages = min(max(spec.num_stages, 3), 3 if wide_n else 4)
    grid = (triton.cdiv(m, spec.block_m) * triton.cdiv(n, block_n),)
    with device_context(operands.input_qdata.device):
        int8_async_copy_swiglu_gemm_nvidia_kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.second_weight,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            up_bias_ptr,
            operands.second_scale,
            gate_bias_ptr,
            m,
            n,
            k,
            operands.output.stride(0),
            gb,
            ub,
            ga,
            ubias,
            spec.block_m,
            block_k,
            stages,
            spec.group_m,
            has_up,
            has_gate,
            k % block_k == 0,
            clamped,
            affine,
            block_n,
            warps_m,
            warps_n,
            num_warps=ASYNC_COPY_SWIGLU_NUM_WARPS,
        )


def launch_descriptor_swiglu_gemm(operands: SwigluOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one host-side TMA descriptor Triton GEMM with fused 16-bit SwiGLU."""
    up_bias_ptr, gate_bias_ptr, gb, ub, ga, ubias, has_up, has_gate, clamped, affine = (
        _swiglu_epilogue_args(operands)
    )
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    block_m = spec.block_m
    block_n = min(max(16, spec.block_n // 2), 64)
    # Cap block_k=64 on 64x64+ tiles so dual-weight TMA SMEM stays at 24-32 KiB (2 CTAs/SM).
    block_k = min(spec.block_k, 64) if block_m >= 64 and block_n >= 64 else spec.block_k
    num_warps = max(spec.num_warps, 4)
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    with device_context(operands.input_qdata.device):
        # Pass explicit contiguous strides [k, 1]: PyTorch keeps non-16B stride(0) on 1-row views.
        input_desc = TensorDescriptor(operands.input_qdata, [m, k], [k, 1], [block_m, block_k])
        up_weight_desc = TensorDescriptor(operands.weight_qdata, [n, k], [k, 1], [block_n, block_k])
        gate_weight_desc = TensorDescriptor(
            operands.second_weight, [n, k], [k, 1], [block_n, block_k]
        )
        int8_descriptor_swiglu_gemm_nvidia_kernel[grid](
            input_desc,
            up_weight_desc,
            gate_weight_desc,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            up_bias_ptr,
            operands.second_scale,
            gate_bias_ptr,
            m,
            n,
            k,
            operands.output.stride(0),
            gb,
            ub,
            ga,
            ubias,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            group_m=spec.group_m,
            has_up_bias=has_up,
            has_gate_bias=has_gate,
            is_clamped=clamped,
            has_affine=affine,
            num_warps=num_warps,
            num_stages=spec.num_stages,
        )


def launch_triton_swiglu_gemm(operands: SwigluOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one non-TMA fused 16-bit SwiGLU GEMM across SM80-SM89 sub-128M Triton tiles."""
    up_bias_ptr, gate_bias_ptr, gb, ub, ga, ubias, has_up, has_gate, clamped, affine = (
        _swiglu_epilogue_args(operands)
    )
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    block_m = spec.block_m
    if block_m >= 64:
        # 64x32x64/8-warps/3-stages is the widest 64-row plain Triton SwiGLU tile with 0 B
        # register spills across SM80/SM86/SM89 (aligned and unaligned).
        block_n = 32
        block_k = min(spec.block_k, 64)
        num_warps = 8
        num_stages = min(spec.num_stages, 3)
    else:
        # Cap block_n=32 so any valid custom sub-64M plan stays 0-spill on SM80-SM89.
        block_n = min(max(16, spec.block_n // 2), 32)
        block_k = spec.block_k
        num_warps = max(spec.num_warps, 4)
        num_stages = spec.num_stages
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    with device_context(operands.input_qdata.device):
        int8_swiglu_gemm_nvidia_kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.second_weight,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            up_bias_ptr,
            operands.second_scale,
            gate_bias_ptr,
            m,
            n,
            k,
            operands.output.stride(0),
            gb,
            ub,
            ga,
            ubias,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            group_m=spec.group_m,
            has_up_bias=has_up,
            has_gate_bias=has_gate,
            aligned_nk=n % block_n == 0 and k % block_k == 0,
            is_clamped=clamped,
            has_affine=affine,
            num_warps=num_warps,
            num_stages=num_stages,
        )


def launch_gluon_tma_gemm(operands: GemmOperands, spec: NvidiaGemmLaunch) -> None:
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
        int8_tma_gemm_nvidia_kernel[grid](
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


def launch_gluon_tma_residual_gemm(operands: ResidualOperands, spec: NvidiaGemmLaunch) -> None:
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
        int8_tma_residual_gemm_nvidia_kernel[grid](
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


def launch_gluon_tma_swiglu_gemm(operands: SwigluOperands, spec: NvidiaGemmLaunch) -> None:
    """Launch one dual-accumulator SM120 TMA GEMM with fused BF16/FP16 SwiGLU."""
    up_bias_ptr, gate_bias_ptr, gb, ub, ga, ubias, has_up, has_gate, clamped, affine = (
        _swiglu_epilogue_args(operands)
    )
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    stages, full_groups, tail_refills = _compute_tma_k_schedule(k)
    input_descriptor = build_matrix_descriptor(operands.input_qdata, TMA_BLOCK_M)
    weight_descriptor = build_matrix_descriptor(operands.weight_qdata, TMA_SWIGLU_BLOCK_N)
    second_weight_descriptor = build_matrix_descriptor(operands.second_weight, TMA_SWIGLU_BLOCK_N)
    grid = (triton.cdiv(m, TMA_BLOCK_M) * triton.cdiv(n, TMA_SWIGLU_BLOCK_N),)
    with device_context(operands.input_qdata.device):
        int8_tma_swiglu_gemm_nvidia_kernel[grid](
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            up_bias_ptr,
            operands.second_scale,
            gate_bias_ptr,
            m,
            n,
            operands.output.stride(0),
            full_groups,
            gb,
            ub,
            ga,
            ubias,
            stages,
            tail_refills,
            spec.group_m,
            has_up,
            has_gate,
            clamped,
            affine,
            num_warps=TMA_NUM_WARPS,
        )


def launch_dp4a_gemv(operands: GemmOperands, *, use_pdl: bool = False) -> None:
    """Launch NVIDIA zero-SMEM Gluon ``dp4a`` GEMV for ``M = 1..4``."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    k_u32 = k // 4
    grid = (triton.cdiv(n, GEMV_WARPS_N) * (2 if operands.paired else 1),)
    pdl_kw = {"launch_pdl": True} if use_pdl else {}
    with device_context(operands.input_qdata.device):
        int8_dp4a_gemv_nvidia_kernel[grid](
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
            use_pdl,
            num_warps=GEMV_WARPS_N,
            **pdl_kw,
        )


def launch_dp4a_multi_gemv(operands: MultiGemmOperands, *, use_pdl: bool = False) -> None:
    """Launch NVIDIA zero-SMEM Gluon ``dp4a`` multi-projection GEMV for ``M = 1..4``."""
    m, k = operands.input_qdata.shape
    k_u32 = k // 4
    total_tiles = sum(triton.cdiv(n, GEMV_WARPS_N) for n in operands.ns[: operands.num_projs])
    u32_packed = tuple((w.view(torch.uint32), s, b, o, n) for w, s, b, o, n in operands.packed)
    p0, p1, p2, p3 = u32_packed
    pdl_kw = {"launch_pdl": True} if use_pdl else {}
    with device_context(operands.input_qdata.device):
        int8_dp4a_multi_gemv_nvidia_kernel[(total_tiles,)](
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
            use_pdl,
            num_warps=GEMV_WARPS_N,
            **pdl_kw,
        )


__all__ = [
    "NvidiaGemmLaunch",
    "dp4a_operands_aligned",
    "launch_descriptor_swiglu_gemm",
    "launch_dp4a_gemv",
    "launch_dp4a_multi_gemv",
    "launch_gluon_async_copy_gemm",
    "launch_gluon_async_copy_residual_gemm",
    "launch_gluon_async_copy_swiglu_gemm",
    "launch_gluon_tma_gemm",
    "launch_gluon_tma_residual_gemm",
    "launch_gluon_tma_swiglu_gemm",
    "launch_triton_gemm",
    "launch_triton_residual_gemm",
    "launch_triton_swiglu_gemm",
    "operands_aligned",
]

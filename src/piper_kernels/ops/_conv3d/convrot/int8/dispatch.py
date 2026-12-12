"""Shared host orchestration, target routing, and kernel launches for ConvRot INT8 Conv3D.

Vendor-specific SM8x/SM12x and RDNA4 tuning tables and 1-shot planners live in
``_nvidia/`` and ``_amd/``; pure ``@triton.jit`` compute lives in ``kernels.py``.
"""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from . import kernels
from ._amd import backend as _amd_backend
from ._amd.tuning import resolve_arch_tuning as _resolve_amd_tuning
from ._nvidia import backend as _nvidia_backend
from ._nvidia.tuning import resolve_arch_tuning as _resolve_nvidia_tuning
from .contracts import (
    Conv3dOperands,
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    Int8Conv3dBackend,
    Padding,
    PreparationPlan,
    output_shape,
)

_NVIDIA_VENDOR: Int8Conv3dBackend = _nvidia_backend.BACKEND
_AMD_VENDOR: Int8Conv3dBackend = _amd_backend.BACKEND


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` has optimized native ConvRot INT8 Conv3D tuning."""
    return (_resolve_nvidia_tuning(target) or _resolve_amd_tuning(target)) is not None


def require_target(input: torch.Tensor) -> AcceleratorTarget:  # noqa: A002
    """Resolve and validate a supported CUDA or ROCm target for ``input``."""
    target = AcceleratorTarget.from_device(input.device)
    if not supports_target(target):
        raise ValueError(
            f"ConvRot INT8 Conv3D requires a supported CUDA or ROCm GPU, got {input.device}"
        )
    return target


def select_execution_plan(
    target: AcceleratorTarget,
    inputs: Conv3dPlanInputs,
    *,
    convolution_plan: ConvolutionPlan | None = None,
) -> ConvolutionExecutionPlan:
    """Resolve preparation, convolution, and weight-load choices once before launch.

    An explicit ``convolution_plan`` lets tuning reuse production preparation
    and recompute weight-descriptor / accumulator-seed eligibility for the
    candidate's tile shape.
    """
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR.select_execution_plan(
            target,
            inputs,
            convolution_plan=convolution_plan,
        )
    if target.is_amd_hip:
        return _AMD_VENDOR.select_execution_plan(
            target,
            inputs,
            convolution_plan=convolution_plan,
        )
    raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")


def default_execution_plan(
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    stride: tuple[int, int, int],
    *,
    group_norm: bool,
    padding: Padding,
    target: AcceleratorTarget | None = None,
    convolution_plan: ConvolutionPlan | None = None,
) -> ConvolutionExecutionPlan:
    """Resolve the production plan from validated operand metadata."""
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    batch, channels, frames, height, width = input.shape
    outputs = weight_qdata.shape[0]
    shape = output_shape(input.shape, outputs, stride, padding)
    return select_execution_plan(
        resolved,
        Conv3dPlanInputs(
            channels=channels,
            outputs=outputs,
            input_rows=batch * frames * height * width,
            output_rows=batch * math.prod(shape[2:]),
            output_height=shape[3],
            weight_aligned=weight_qdata.data_ptr() % 16 == 0,
            group_norm=group_norm,
        ),
        convolution_plan=convolution_plan,
    )


def _launch_prepare_channelwise(
    input: torch.Tensor,  # noqa: A002
    group_size: int,
    input_scale: torch.Tensor,
    *,
    plan: PreparationPlan,
    accelerator_backend: str,
    norm_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
) -> torch.Tensor:
    batch, channels, frames, height, width = input.shape
    token_volume = frames * height * width
    token_count = batch * token_volume
    qdata = torch.empty(
        (batch, frames, height, width, channels),
        device=input.device,
        dtype=torch.int8,
    )
    has_group_norm = norm_stats is not None
    if norm_stats is not None:
        norm_weight, norm_bias, mean, rstd, norm_groups = norm_stats
        affine_weight_stride = norm_weight.stride(0)
        affine_bias_stride = norm_bias.stride(0)
    else:
        norm_weight = norm_bias = mean = rstd = None
        norm_groups = 1
        affine_weight_stride = affine_bias_stride = 1
    with device_context(input.device):
        kernels.prepare_channelwise_kernel[(triton.cdiv(token_count, plan.block_m),)](
            input,
            qdata,
            token_count,
            token_volume=token_volume,
            input_height=height,
            input_width=width,
            stride_batch=input.stride(0),
            stride_channel=input.stride(1),
            stride_frame=input.stride(2),
            stride_height=input.stride(3),
            stride_width=input.stride(4),
            channels=channels,
            group_size=group_size,
            input_scale=input_scale,
            accelerator_backend=accelerator_backend,
            block_m=plan.block_m,
            has_group_norm_silu=has_group_norm,
            affine_weight_ptr=norm_weight,
            affine_bias_ptr=norm_bias,
            mean_ptr=mean,
            rstd_ptr=rstd,
            affine_weight_stride=affine_weight_stride,
            affine_bias_stride=affine_bias_stride,
            frames=frames if has_group_norm else 1,
            groups=norm_groups if has_group_norm else 1,
            channels_per_group=(channels // norm_groups) if has_group_norm else 1,
            num_warps=plan.num_warps,
        )
    return qdata


def prepare_input(
    input: torch.Tensor,  # noqa: A002
    group_size: int,
    input_scale: torch.Tensor,
    *,
    plan: PreparationPlan,
    accelerator_backend: str,
) -> torch.Tensor:
    """Convert NCTHW activations to rotated, quantized NTHWC INT8 storage."""
    return _launch_prepare_channelwise(
        input,
        group_size,
        input_scale,
        plan=plan,
        accelerator_backend=accelerator_backend,
    )


def prepare_group_norm_silu_input(
    input: torch.Tensor,  # noqa: A002
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_groups: int,
    norm_epsilon: float,
    group_size: int,
    input_scale: torch.Tensor,
    *,
    plan: PreparationPlan,
    accelerator_backend: str,
) -> torch.Tensor:
    """Run framewise GroupNorm + SiLU fused with Hadamard rotation and INT8 quantization."""
    batch, channels, frames, height, width = input.shape
    channels_per_group = channels // norm_groups
    reduction_size = channels_per_group * height * width
    stats_rows = batch * frames * norm_groups
    stats_block = kernels.GROUP_NORM_STATS_BLOCK
    chunk_count = int(triton.cdiv(reduction_size, stats_block))
    partial_mean = torch.empty(
        (stats_rows, chunk_count),
        device=input.device,
        dtype=torch.float32,
    )
    partial_m2 = torch.empty_like(partial_mean)
    mean = torch.empty(stats_rows, device=input.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    with device_context(input.device):
        kernels.group_norm_partial_stats_kernel[(stats_rows, chunk_count)](
            input,
            partial_mean,
            partial_m2,
            spatial_size=height * width,
            input_width=width,
            frames=frames,
            groups=norm_groups,
            channels_per_group=channels_per_group,
            stride_batch=input.stride(0),
            stride_channel=input.stride(1),
            stride_frame=input.stride(2),
            stride_height=input.stride(3),
            stride_width=input.stride(4),
            stats_block=stats_block,
            num_warps=8,
        )
        finalize_block = triton.next_power_of_2(chunk_count)
        kernels.group_norm_finalize_stats_kernel[(stats_rows,)](
            partial_mean,
            partial_m2,
            mean,
            rstd,
            reduction_size=reduction_size,
            chunk_count=chunk_count,
            finalize_block=finalize_block,
            stats_block=stats_block,
            epsilon=norm_epsilon,
            num_warps=4,
        )
    return _launch_prepare_channelwise(
        input,
        group_size,
        input_scale,
        plan=plan,
        accelerator_backend=accelerator_backend,
        norm_stats=(norm_weight, norm_bias, mean, rstd, norm_groups),
    )


def conv3d_prepared(
    input_qdata: torch.Tensor,
    operands: Conv3dOperands,
    *,
    execution_plan: ConvolutionExecutionPlan,
) -> torch.Tensor:
    """Execute the INT8 3x3x3 convolution kernel on prepared NTHWC INT8 activations."""
    batch, input_frames, input_height, input_width, input_channels = input_qdata.shape
    output_channels = operands.weight_qdata.shape[0]
    shape = output_shape(
        (batch, input_channels, input_frames, input_height, input_width),
        output_channels,
        operands.stride,
        operands.padding,
    )
    _, _, output_frames, output_height, output_width = shape
    output = torch.empty(shape, device=input_qdata.device, dtype=torch.float16)
    bias = operands.bias
    residual = operands.residual
    bias_pointer = bias if bias is not None else output
    residual_pointer = residual if residual is not None else output
    residual_strides = residual.stride() if residual is not None else output.stride()
    rows = batch * output_frames * output_height * output_width
    conv_plan = execution_plan.convolution
    use_weight_descriptor = execution_plan.use_weight_descriptor
    with device_context(input_qdata.device):
        weight_argument = (
            TensorDescriptor(
                base=operands.weight_qdata,
                shape=[output_channels, 27 * input_channels],
                strides=[27 * input_channels, 1],
                block_shape=[conv_plan.block_n, conv_plan.block_k],
            )
            if use_weight_descriptor
            else operands.weight_qdata
        )
        kernels.conv3d_kernel[
            (triton.cdiv(rows, conv_plan.block_m), triton.cdiv(output_channels, conv_plan.block_n))
        ](
            input_qdata,
            weight_argument,
            operands.weight_scale,
            bias_pointer,
            residual_pointer,
            output,
            rows,
            output_channels,
            operands.input_scale,
            input_channels=input_channels,
            input_frames=input_frames,
            input_height=input_height,
            input_width=input_width,
            output_frames=output_frames,
            output_height=output_height,
            output_width=output_width,
            stride_frames=operands.stride[0],
            stride_height=operands.stride[1],
            stride_width=operands.stride[2],
            block_m=conv_plan.block_m,
            block_n=conv_plan.block_n,
            block_k=conv_plan.block_k,
            bias_stride=bias.stride(0) if bias is not None else 1,
            has_bias=bias is not None,
            has_residual=residual is not None,
            residual_contiguous=residual is not None and residual.is_contiguous(),
            padding_front=operands.padding[4],
            padding_top=operands.padding[2],
            padding_left=operands.padding[0],
            spatial_reflection=operands.spatial_reflection,
            use_weight_descriptor=use_weight_descriptor,
            residual_stride_batch=residual_strides[0],
            residual_stride_channel=residual_strides[1],
            residual_stride_frame=residual_strides[2],
            residual_stride_height=residual_strides[3],
            residual_stride_width=residual_strides[4],
            loop_num_stages=conv_plan.num_stages,
            accumulator_seed=execution_plan.accumulator_seed,
            num_warps=conv_plan.num_warps,
            num_stages=conv_plan.num_stages,
            **lds_only_fence_options(execution_plan.lds_only_fences),
        )
    return output


def conv3d(
    input: torch.Tensor,  # noqa: A002
    operands: Conv3dOperands,
    *,
    group_size: int,
    execution_plan: ConvolutionExecutionPlan | None = None,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Prepare input activations and run ConvRot INT8 3x3x3 convolution."""
    resolved = require_target(input) if target is None else target
    plan = (
        default_execution_plan(
            input,
            operands.weight_qdata,
            operands.stride,
            group_norm=False,
            padding=operands.padding,
            target=resolved,
        )
        if execution_plan is None
        else execution_plan
    )
    prepared = prepare_input(
        input,
        group_size,
        operands.input_scale,
        plan=plan.preparation,
        accelerator_backend=resolved.backend,
    )
    return conv3d_prepared(prepared, operands, execution_plan=plan)


def group_norm_silu_conv3d(
    input: torch.Tensor,  # noqa: A002
    operands: Conv3dOperands,
    *,
    group_size: int,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_groups: int,
    norm_epsilon: float,
    execution_plan: ConvolutionExecutionPlan | None = None,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Run fused framewise GroupNorm + SiLU input preparation and ConvRot INT8 3x3x3 conv."""
    resolved = require_target(input) if target is None else target
    plan = (
        default_execution_plan(
            input,
            operands.weight_qdata,
            operands.stride,
            group_norm=True,
            padding=operands.padding,
            target=resolved,
        )
        if execution_plan is None
        else execution_plan
    )
    prepared = prepare_group_norm_silu_input(
        input,
        norm_weight,
        norm_bias,
        norm_groups,
        norm_epsilon,
        group_size,
        operands.input_scale,
        plan=plan.preparation,
        accelerator_backend=resolved.backend,
    )
    return conv3d_prepared(prepared, operands, execution_plan=plan)


__all__ = [
    "conv3d",
    "conv3d_prepared",
    "default_execution_plan",
    "group_norm_silu_conv3d",
    "prepare_group_norm_silu_input",
    "prepare_input",
    "require_target",
    "select_execution_plan",
    "supports_target",
]

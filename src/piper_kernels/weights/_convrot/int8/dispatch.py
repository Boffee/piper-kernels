"""Activation rotation and rowwise quantization launchers for ConvRot INT8."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._input_activations import (
    Activation,
    activation_kernel_kwargs,
    activation_name,
    activation_width,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import supports_warp32_rotation, warp32_launch_config
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks

from ._backend import select_vendor_backend
from ._head_epilogue import (
    ConvRotHeadEpilogue,
    ConvRotHeadEpiloguePlan,
    convrot_head_needs_rot_buf,
    plan_convrot_head_epilogue,
)
from .kernels.quantize import (
    convrot_int8_quantize_rows_kernel,
    convrot_int8_quantize_split_k_rows_kernel,
    convrot_int8_rotate_quantize_rows_kernel,
    convrot_int8_rotate_quantize_split_k_kernel,
    convrot_int8_rotate_quantize_streaming_rows_kernel,
)

_SPLIT_K_BLOCK_K = 1024
_SPLIT_K_REDUCE_BLOCK = 256
_SPLIT_K_NUM_WARPS = 4
_SPLIT_K_WORKSPACE_BYTES = 32 * 1024 * 1024
_STREAMING_K_BLOCK_K = 2048
_STREAMING_K_NUM_WARPS = 8
_DEFAULT_STREAMING_MIN_ROWS = 128


def fused_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
) -> None:
    """Rotate and quantize to ``input_qdata`` in a single in-register pass.

    Shared by NVIDIA SM80+ and AMD RDNA4 launchers. ``input_qdata`` defines the
    activated row width; SwiGLU requires a raw ``[gate | up]`` (or ``[up | gate]``
    when ``up_first=True``) input with twice that width.
    """
    if input.ndim != 2 or input_qdata.ndim != 2:
        raise ValueError(
            "fused preparation tensors must be 2-D, "
            f"got shapes {tuple(input.shape)} and {tuple(input_qdata.shape)}"
        )
    m, k = input_qdata.shape
    expected_input_shape = (m, k * activation_width(activation))
    if tuple(input.shape) != expected_input_shape:
        raise ValueError(
            f"fused preparation input must have shape {expected_input_shape}, "
            f"got {tuple(input.shape)}"
        )
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is None:
        raise ValueError(f"fused preparation does not support row width {k}")
    chunk_count, chunk_size = fused_chunks
    use_warp32, launch_warps, grid_x = warp32_launch_config(
        resolved,
        m,
        chunk_size,
        group_size,
        default_num_warps=4,
        num_wgps=device_multiprocessor_count(input.device),
    )
    if not use_warp32:
        raise ValueError(f"ConvRot INT8 preparation has no optimized policy for {resolved}")
    backend = select_vendor_backend(resolved)
    rows_arg: int | None = m if backend.pass_fused_rotate_rows else None
    with device_context(input.device):
        convrot_int8_rotate_quantize_rows_kernel[(grid_x,)](
            input,
            input_qdata,
            row_scales,
            k,
            chunk_size=chunk_size,
            num_chunks=chunk_count,
            group_size=group_size,
            activation_fn=activation_name(activation),
            accelerator_backend=resolved.backend,
            static_scale_ptr=input_scale,
            up_first=False if activation is None else activation._up_first,
            **activation_kernel_kwargs(activation),
            rows=rows_arg,
            pdl_launch_dependents=backend.use_pdl(resolved),
            num_warps=launch_warps,
            **lds_only_fence_options(resolved),
        )


def _fill_empty_k_scales(
    row_scales: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> None:
    if input_scale is None:
        row_scales.fill_(1e-30)
    else:
        row_scales.copy_(input_scale.reshape(()).expand_as(row_scales))


def rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize any supported width via single-pass or split/streaming-K."""
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        _fill_empty_k_scales(row_scales, input_scale)
        return
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is not None and supports_warp32_rotation(resolved, fused_chunks[1], group_size):
        fused_rotate_quantize_input(
            input,
            input_qdata,
            row_scales,
            group_size,
            activation=activation,
            input_scale=input_scale,
            target=resolved,
        )
        return
    split_rotate_quantize_input(
        input,
        input_qdata,
        row_scales,
        group_size,
        activation=activation,
        input_scale=input_scale,
        target=resolved,
        streaming_min_rows=streaming_min_rows,
    )


def split_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize wide rows via single-pass static, streaming-K, or split-K tiling."""
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        _fill_empty_k_scales(row_scales, input_scale)
        return
    num_tiles = triton.cdiv(k, _SPLIT_K_BLOCK_K)
    has_static = input_scale is not None
    act_fn = activation_name(activation)
    up_first = False if activation is None else activation._up_first
    act_kwargs = activation_kernel_kwargs(activation)
    split_warp32 = supports_warp32_rotation(resolved, _SPLIT_K_BLOCK_K, group_size)
    fence_opts = lds_only_fence_options(resolved)
    with device_context(input.device):
        if has_static:
            convrot_int8_rotate_quantize_split_k_kernel[(m, num_tiles)](
                input,
                None,
                None,
                input_qdata,
                row_scales,
                input_scale,
                m,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                has_static_scale=True,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )
            return

        if m >= streaming_min_rows:
            stream_warp32 = supports_warp32_rotation(resolved, _STREAMING_K_BLOCK_K, group_size)
            convrot_int8_rotate_quantize_streaming_rows_kernel[(m,)](
                input,
                input_qdata,
                row_scales,
                m,
                k,
                block_k=_STREAMING_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                **act_kwargs,
                use_warp32=stream_warp32,
                num_warps=_STREAMING_K_NUM_WARPS,
                **fence_opts,
            )
            return

        chunk_rows = min(m, max(1, _SPLIT_K_WORKSPACE_BYTES // (k * 4)))
        rot_buf = torch.empty((chunk_rows, k), device=input.device, dtype=torch.float32)
        partial_amax = torch.empty(
            (chunk_rows, num_tiles), device=input.device, dtype=torch.float32
        )
        for start in range(0, m, chunk_rows):
            stop = min(start + chunk_rows, m)
            n_rows = stop - start
            convrot_int8_rotate_quantize_split_k_kernel[(n_rows, num_tiles)](
                input[start:stop],
                rot_buf,
                partial_amax,
                None,
                None,
                None,
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                has_static_scale=False,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )
            convrot_int8_quantize_split_k_rows_kernel[(n_rows, num_tiles)](
                rot_buf,
                partial_amax,
                input_qdata[start:stop],
                row_scales[start:stop],
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                reduce_block=_SPLIT_K_REDUCE_BLOCK,
                accelerator_backend=resolved.backend,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )


def quantize_input(
    rotated: torch.Tensor,
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
) -> None:
    """Apply the portable split-path rowwise quantization."""
    resolved = AcceleratorTarget.from_device(rotated.device) if target is None else target
    backend = select_vendor_backend(resolved)
    m, k = rotated.shape
    with device_context(rotated.device):
        convrot_int8_quantize_rows_kernel[(m,)](
            rotated,
            input_qdata,
            row_scales,
            k,
            block_size=max(128, triton.next_power_of_2(k)),
            reciprocal_scale=backend.reciprocal_scale,
            static_scale_ptr=input_scale,
            num_warps=4,
            **lds_only_fence_options(resolved),
        )


__all__ = [
    "ConvRotHeadEpilogue",
    "ConvRotHeadEpiloguePlan",
    "convrot_head_needs_rot_buf",
    "fused_preparation_chunks",
    "fused_rotate_quantize_input",
    "plan_convrot_head_epilogue",
    "quantize_input",
    "rotate_quantize_input",
    "split_rotate_quantize_input",
]

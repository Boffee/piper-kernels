"""Triton W8A8 execution for ConvRot Trellis linear.

All supported CUDA and ROCm targets execute W8A8 bit-exact with ``ConvRotInt8``:
small batches run fused in-register INT8 GEMV (zero-SMEM Gluon ``dp4a`` for
``M = 1..8`` on NVIDIA SM80+; fused ``v_dot4_i32_i8`` for ``M = 1..8`` on AMD
RDNA4), medium batches run fused Gluon tensor-core W8A8 (SMEM ``mma_v2`` for
``M = 9..256`` on SM80+; LDS WMMA for ``M = 5..512`` / ``M = 9..512`` on RDNA4),
and remaining shapes/targets stream bounded scratch-decoded N chunks through
``ConvRotInt8``.
"""

from __future__ import annotations

import math

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._dispatch import empty_linear_output
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.int8 import _backend as convrot_int8_backend
from piper_kernels.weights.trellis._triton import decode_variable_rows_int8_out

from ._policy import (
    prepare_gluon_w8a8_launch,
    w8a8_chunk_rows,
    w8a8_scratch_budget,
)


def _try_launch_amd_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_sms: int,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Resolve and launch RDNA4 INT8 GEMV (M <= 8) or Gluon W8A8 WMMA (M = 9..512)."""
    from ._amd import policy as amd_policy  # noqa: PLC0415

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    int8_gemv_schedule = amd_policy.select_int8_gemv_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        input_dtype=output.dtype,
        stream_bytes=bitstreams.numel(),
    )
    if int8_gemv_schedule is not None:
        from ._amd import gemv_int8 as amd_gemv_int8  # noqa: PLC0415

        launch = prepare_gluon_w8a8_launch(
            m=m,
            n=n,
            k=k,
            blocks_per_row=blocks_per_row,
            block_size=block_size,
            block_m=int8_gemv_schedule.block_m,
            block_n=int8_gemv_schedule.block_n,
            has_bias=bias is not None,
        )
        return amd_gemv_int8.launch_w8a8_gemv(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            launch=launch,
            schedule=int8_gemv_schedule,
        )

    amd_schedule = amd_policy.select_gluon_w8a8_schedule(
        target,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        num_sms=num_sms,
        stream_bytes=bitstreams.numel(),
    )
    if amd_schedule is None:
        return False
    from ._amd import gluon as amd_gluon  # noqa: PLC0415

    launch = prepare_gluon_w8a8_launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        block_m=amd_schedule.block_m,
        block_n=amd_schedule.block_n,
        has_bias=bias is not None,
    )
    return amd_gluon.launch_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        launch=launch,
        schedule=amd_schedule,
        target=target,
    )


def _try_launch_nvidia_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_sms: int,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Resolve SM12x ``dp4a`` W8A8 GEMV or Gluon SMEM ``mma_v2`` schedule and launch."""
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    gemv_schedule = nvidia_policy.select_w8a8_gemv_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        input_dtype=output.dtype,
    )
    if gemv_schedule is not None:
        from ._nvidia import gemv_w8a8 as nvidia_gemv_w8a8  # noqa: PLC0415

        return nvidia_gemv_w8a8.launch_w8a8_gemv(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            block_size=block_size,
            schedule=gemv_schedule,
        )

    nvidia_schedule = nvidia_policy.select_gluon_w8a8_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        stream_bytes=bitstreams.numel(),
    )
    if nvidia_schedule is None:
        return False
    launch = prepare_gluon_w8a8_launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        block_m=nvidia_schedule.block_m,
        block_n=nvidia_schedule.block_n,
        has_bias=bias is not None,
    )
    from ._nvidia import gluon as nvidia_gluon  # noqa: PLC0415

    bias_arg = bias if bias is not None else output
    return nvidia_gluon.launch_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias_arg,
        output,
        launch=launch,
        schedule=nvidia_schedule,
    )


def _try_launch_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Validate shared W8A8 operands and launch fused vendor INT8 GEMV or Gluon WMMA."""
    n = block_scales.shape[0]
    if (
        input_qdata.ndim != 2
        or output.ndim != 2
        or input_qdata.dtype != torch.int8
        or input_scale.dtype != torch.float32
        or bitstreams.dtype != torch.uint8
        or bitstreams.ndim != 1
        or bitstreams.numel() % 4 != 0
        or block_scales.dtype != torch.uint8
        or scale.dtype != torch.float32
        or row_offsets.dtype != torch.int32
        or row_offsets.ndim != 1
        or row_offsets.shape[0] != n + 1
        or not input_qdata.is_contiguous()
        or not input_scale.is_contiguous()
        or not bitstreams.is_contiguous()
        or not block_scales.is_contiguous()
        or not scale.is_contiguous()
        or not row_offsets.is_contiguous()
        or not output.is_contiguous()
        or output.shape != (input_qdata.shape[0], n)
        or input_scale.numel() != input_qdata.shape[0]
        or scale.numel() != n
        or (bias is not None and (bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()))
    ):
        return False

    num_sms = device_sm_count(input_qdata.device)
    if target.is_amd_hip:
        return _try_launch_amd_fused_w8a8(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            num_sms=num_sms,
            block_size=block_size,
            target=target,
        )

    if not target.is_nvidia_cuda:
        return False
    return _try_launch_nvidia_fused_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        num_sms=num_sms,
        block_size=block_size,
        target=target,
    )


def _linear_w8a8_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    int8_backend: convrot_int8_backend.LinearBackend,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear on a rotated, quantized INT8 input."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    leading_shape = input_qdata.shape[:-1]
    rows = math.prod(leading_shape)
    if rows == 0 or out_features == 0:
        return input_qdata.new_empty((*leading_shape, out_features), dtype=logical_dtype)
    if in_features == 0:
        if bias is None:
            return input_qdata.new_zeros((*leading_shape, out_features), dtype=logical_dtype)
        return bias.to(logical_dtype).expand(*leading_shape, out_features).clone()
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )

    q_2d = input_qdata.reshape(rows, in_features).contiguous()
    s_1d = input_scale.reshape(rows).contiguous()
    output = torch.empty((rows, out_features), device=input_qdata.device, dtype=logical_dtype)
    if _try_launch_fused_w8a8(
        q_2d,
        s_1d,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        block_size=block_size,
        target=resolved_target,
    ):
        return output.reshape(*leading_shape, out_features)

    scratch_budget = w8a8_scratch_budget(resolved_target, rows, in_features, out_features)
    chunk_rows = w8a8_chunk_rows(scratch_budget, out_features, in_features)
    q_scratch = torch.empty((chunk_rows, in_features), device=input_qdata.device, dtype=torch.int8)
    block_scales_u8 = block_scales

    for start in range(0, out_features, chunk_rows):
        end = min(start + chunk_rows, out_features)
        q_view = q_scratch[: end - start]
        decode_variable_rows_int8_out(
            bitstreams,
            block_scales_u8[start:end],
            row_offsets,
            block_size,
            q_view,
            row_start=start,
        )
        chunk_bias = None if bias is None else bias[start:end]
        int8_backend.linear_prepared(
            q_2d,
            s_1d,
            q_view,
            scale[start:end],
            chunk_bias,
            logical_dtype,
            out=output[:, start:end],
            target=resolved_target,
        )
    return output.reshape(*leading_shape, out_features)


def linear_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear on an already prepared INT8 input."""
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )
    int8_backend = convrot_int8_backend.select_linear_backend(input_qdata, target=resolved_target)
    if int8_backend is None:
        raise ValueError(
            "Prepared INT8 ConvRot Trellis linear requires a supported ConvRot INT8 GPU backend, "
            f"got {input_qdata.device}"
        )
    return _linear_w8a8_prepared(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        logical_dtype,
        int8_backend=int8_backend,
        target=resolved_target,
    )


def _linear_w8a8(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    *,
    int8_backend: convrot_int8_backend.LinearBackend,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute prefill ConvRot Trellis linear via fused W8A8 or chunked scratch decode."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    empty = empty_linear_output(input, out_features, in_features, bias)
    if empty is not None:
        return empty
    leading_shape = input.shape[:-1]
    rows = math.prod(leading_shape)
    resolved_target = AcceleratorTarget.from_device(input.device) if target is None else target

    input_2d = input.reshape(rows, in_features).contiguous()
    input_qdata, input_scale = int8_backend.prepare_input(
        input_2d, group_size, target=resolved_target
    )
    return _linear_w8a8_prepared(
        input_qdata.reshape(*leading_shape, in_features),
        input_scale.reshape(leading_shape),
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        input.dtype,
        int8_backend=int8_backend,
        target=resolved_target,
    )


def linear(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear via fused kernels or chunked scratch decode."""
    target = AcceleratorTarget.from_device(input.device)
    int8_backend = convrot_int8_backend.select_linear_backend(input, target=target)
    if int8_backend is None:
        raise ValueError(
            "ConvRot Trellis linear requires a supported ConvRot INT8 GPU backend, "
            f"got {input.device}"
        )
    return _linear_w8a8(
        input,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        group_size,
        int8_backend=int8_backend,
        target=target,
    )


__all__ = [
    "linear",
    "linear_prepared",
]

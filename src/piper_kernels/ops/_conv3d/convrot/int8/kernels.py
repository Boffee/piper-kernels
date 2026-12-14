"""Pure Triton GPU kernels for ConvRot INT8 3x3x3 convolution and input preparation.

Arithmetic invariants:
- GroupNorm statistics, affine transforms, SiLU, Hadamard rotation, rescaling,
  bias, and residual addition use FP32 intermediates; INT8 products accumulate
  in INT32 (the ``[64, 4096]`` power-of-two channel limit bounds the complete
  ``27 * channels`` INT32 sum). Fused preparation avoids eliminated FP16
  intermediate rounding and retains FP32 precision through normalization.
- Padding uses six nonnegative ``F.pad``-order counts ``(W_l, W_r, H_t, H_b,
  T_f, T_b)``: temporal borders supply zeros and spatial borders supply zeros
  or reflection (each reflection amount strictly smaller than its dimension).
  Kernel loads synthesize boundaries directly so preparation runs only on
  original pixels without materializing padded activations.
"""

# Triton specializes Python literals as constexpr arguments inside JIT functions.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels.weights._convrot import triton as rotation_backend
from piper_kernels.weights._convrot.int8 import triton as int8_kernels

GROUP_NORM_STATS_BLOCK = 4096


@triton.jit
def conv3d_int8_prepare_channelwise_kernel(
    input_ptr,
    output_ptr,
    token_count,
    token_volume: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    stride_batch,
    stride_channel,
    stride_frame,
    stride_height,
    stride_width,
    channels: tl.constexpr,
    group_size: tl.constexpr,
    input_scale,
    accelerator_backend: tl.constexpr,
    block_m: tl.constexpr,
    has_group_norm_silu: tl.constexpr = False,
    affine_weight_ptr=None,
    affine_bias_ptr=None,
    mean_ptr=None,
    rstd_ptr=None,
    affine_weight_stride: tl.constexpr = 1,
    affine_bias_stride: tl.constexpr = 1,
    frames: tl.constexpr = 1,
    groups: tl.constexpr = 1,
    channels_per_group: tl.constexpr = 1,
):
    """Fuse NCTHW-to-NTHWC conversion, optional GroupNorm+SiLU, rotation, and quantization."""
    token_offsets = tl.program_id(0) * block_m + tl.arange(0, block_m)
    channel_offsets = tl.arange(0, channels)
    batch = token_offsets // token_volume
    position = token_offsets % token_volume
    frame = position // (input_height * input_width)
    spatial = position % (input_height * input_width)
    y = spatial // input_width
    x = spatial % input_width
    pointers = input_ptr + (
        batch[:, None].to(tl.int64) * stride_batch
        + channel_offsets[None, :].to(tl.int64) * stride_channel
        + frame[:, None].to(tl.int64) * stride_frame
        + y[:, None].to(tl.int64) * stride_height
        + x[:, None].to(tl.int64) * stride_width
    )
    valid = token_offsets < token_count
    values = tl.load(pointers, mask=valid[:, None], other=0.0).to(tl.float32)
    if has_group_norm_silu:
        group = channel_offsets // channels_per_group
        stats_row = (batch[:, None] * frames + frame[:, None]) * groups + group[None, :]
        mean = tl.load(mean_ptr + stats_row, mask=valid[:, None], other=0.0)
        rstd = tl.load(rstd_ptr + stats_row, mask=valid[:, None], other=0.0)
        affine_weight = tl.load(affine_weight_ptr + channel_offsets * affine_weight_stride)
        affine_bias = tl.load(affine_bias_ptr + channel_offsets * affine_bias_stride)
        values = (values - mean) * rstd * affine_weight[None, :] + affine_bias[None, :]
        values = values * tl.sigmoid(values)
    values = tl.reshape(values, (block_m * channels,))
    values = rotation_backend.rotate_hadamard_groups(
        values,
        block_m * channels,
        group_size,
    )
    values = tl.reshape(values, (block_m, channels))
    values = values * (group_size**-0.5)
    quantized = int8_kernels._quantize_int8(values, tl.load(input_scale), accelerator_backend)
    tl.store(
        output_ptr + token_offsets[:, None].to(tl.int64) * channels + channel_offsets[None, :],
        quantized,
        mask=valid[:, None],
    )


@triton.jit
def conv3d_int8_group_norm_partial_stats_kernel(
    input_ptr,
    partial_mean_ptr,
    partial_m2_ptr,
    spatial_size: tl.constexpr,
    input_width: tl.constexpr,
    frames: tl.constexpr,
    groups: tl.constexpr,
    channels_per_group: tl.constexpr,
    stride_batch,
    stride_channel,
    stride_frame,
    stride_height,
    stride_width,
    stats_block: tl.constexpr,
):
    """Accumulate frame-isolated GroupNorm statistics without a transpose."""
    stats_row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * stats_block + tl.arange(0, stats_block)
    reduction_size: tl.constexpr = channels_per_group * spatial_size
    valid = offsets < reduction_size
    group = stats_row % groups
    frame_row = stats_row // groups
    frame = frame_row % frames
    batch = frame_row // frames
    channel = group * channels_per_group + offsets // spatial_size
    spatial = offsets % spatial_size
    y = spatial // input_width
    x = spatial % input_width
    pointers = input_ptr + (
        batch.to(tl.int64) * stride_batch
        + channel.to(tl.int64) * stride_channel
        + frame.to(tl.int64) * stride_frame
        + y.to(tl.int64) * stride_height
        + x.to(tl.int64) * stride_width
    )
    values = tl.load(pointers, mask=valid, other=0.0).to(tl.float32)
    chunk_count: tl.constexpr = tl.cdiv(reduction_size, stats_block)
    output_offset = stats_row * chunk_count + chunk
    count = tl.minimum(reduction_size - chunk * stats_block, stats_block)
    mean = tl.sum(values, axis=0) / count
    centered = tl.where(valid, values - mean, 0.0)
    tl.store(partial_mean_ptr + output_offset, mean)
    tl.store(partial_m2_ptr + output_offset, tl.sum(centered * centered, axis=0))


@triton.jit
def conv3d_int8_group_norm_finalize_stats_kernel(
    partial_mean_ptr,
    partial_m2_ptr,
    mean_ptr,
    rstd_ptr,
    reduction_size: tl.constexpr,
    chunk_count: tl.constexpr,
    finalize_block: tl.constexpr,
    stats_block: tl.constexpr,
    epsilon: tl.constexpr,
):
    """Merge per-chunk GroupNorm mean and M2 partials into framewise mean and rstd."""
    stats_row = tl.program_id(0)
    offsets = tl.arange(0, finalize_block)
    valid = offsets < chunk_count
    partial_offsets = stats_row * chunk_count + offsets
    counts = tl.where(valid, tl.minimum(reduction_size - offsets * stats_block, stats_block), 0)
    partial_means = tl.load(partial_mean_ptr + partial_offsets, mask=valid, other=0.0)
    partial_m2 = tl.load(partial_m2_ptr + partial_offsets, mask=valid, other=0.0)
    mean = tl.sum(partial_means * counts, axis=0) / reduction_size
    delta = partial_means - mean
    variance = tl.sum(partial_m2 + delta * delta * counts, axis=0) / reduction_size
    tl.store(mean_ptr + stats_row, mean)
    tl.store(rstd_ptr + stats_row, tl.rsqrt(variance + epsilon))


@triton.jit
def _store_conv3d_epilogue(
    accumulator,
    channel_offsets,
    valid_channels,
    valid_rows,
    output_channels,
    output_volume: tl.constexpr,
    batch,
    output_position,
    output_frame,
    output_y,
    output_x,
    in_scale,
    weight_scale_ptr,
    bias_ptr,
    bias_stride: tl.constexpr,
    has_bias: tl.constexpr,
    has_residual: tl.constexpr,
    residual_contiguous: tl.constexpr,
    residual_ptr,
    residual_stride_batch,
    residual_stride_channel,
    residual_stride_frame,
    residual_stride_height,
    residual_stride_width,
    output_ptr,
    accumulator_seed: tl.constexpr,
):
    """Dequantize, apply optional bias/residual in FP32, and store one output column tile."""
    if accumulator_seed != 0:
        accumulator -= accumulator_seed
    output = accumulator.to(tl.float32) * in_scale
    weight_scale = tl.load(
        weight_scale_ptr + channel_offsets,
        mask=valid_channels,
        other=0.0,
    )
    output *= weight_scale[None, :]
    if has_bias:
        bias = tl.load(bias_ptr + channel_offsets * bias_stride, mask=valid_channels, other=0.0)
        output += bias[None, :]
    output_offset = (
        batch[:, None].to(tl.int64) * output_channels + channel_offsets[None, :]
    ) * output_volume + output_position[:, None]
    mask = valid_rows[:, None] & valid_channels[None, :]
    if has_residual:
        if residual_contiguous:
            residual = tl.load(
                residual_ptr + output_offset,
                mask=mask,
                other=0.0,
            )
        else:
            residual_row = (
                batch.to(tl.int64) * residual_stride_batch
                + output_frame.to(tl.int64) * residual_stride_frame
                + output_y.to(tl.int64) * residual_stride_height
                + output_x.to(tl.int64) * residual_stride_width
            )
            residual_pointers = (
                residual_ptr
                + residual_row[:, None]
                + channel_offsets[None, :].to(tl.int64) * residual_stride_channel
            )
            residual = tl.load(
                residual_pointers,
                mask=mask,
                other=0.0,
            )
        output += residual.to(tl.float32)
    tl.store(
        output_ptr + output_offset,
        output,
        mask=mask,
    )


@triton.jit
def conv3d_int8_kernel(  # noqa: PLR0915
    input_ptr,
    weight_ptr,
    weight_scale_ptr,
    bias_ptr,
    residual_ptr,
    output_ptr,
    output_rows,
    output_channels,
    input_scale,
    input_channels: tl.constexpr,
    input_frames: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    output_frames: tl.constexpr,
    output_height: tl.constexpr,
    output_width: tl.constexpr,
    stride_frames: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    bias_stride: tl.constexpr,
    has_bias: tl.constexpr,
    has_residual: tl.constexpr,
    residual_contiguous: tl.constexpr,
    padding_front: tl.constexpr,
    padding_top: tl.constexpr,
    padding_left: tl.constexpr,
    spatial_reflection: tl.constexpr,
    use_weight_descriptor: tl.constexpr,
    residual_stride_batch,
    residual_stride_channel,
    residual_stride_frame,
    residual_stride_height,
    residual_stride_width,
    loop_num_stages: tl.constexpr,
    accumulator_seed: tl.constexpr,
):
    """Apply 3x3x3 ConvRot with explicit padding and one INT32 reduction."""
    # Split full-VGPR 128x256 residual tiles into two 128x128 accumulators sharing the
    # activation gather so FP32 output + FP32 residual epilogue fits within 256 VGPRs/lane.
    split_n: tl.constexpr = tl.constexpr(
        has_residual and (not use_weight_descriptor) and (block_m >= 128) and (block_n >= 256)
    )
    row_offsets = tl.program_id(0) * block_m + tl.arange(0, block_m)
    valid_rows = row_offsets < output_rows
    output_volume: tl.constexpr = output_frames * output_height * output_width
    batch = row_offsets // output_volume
    output_position = row_offsets % output_volume
    output_frame = output_position // (output_height * output_width)
    output_spatial = output_position % (output_height * output_width)
    output_y = output_spatial // output_width
    output_x = output_spatial % output_width
    reduction: tl.constexpr = 27 * input_channels
    reduction_offsets = tl.arange(0, block_k)
    tile_n: tl.constexpr = (block_n // 2) if split_n else block_n
    cols0 = tl.program_id(1) * block_n + tl.arange(0, tile_n)
    valid_cols0 = cols0 < output_channels
    acc0 = tl.full((block_m, tile_n), accumulator_seed, dtype=tl.int32)
    cols1 = cols0 + tile_n
    valid_cols1 = cols1 < output_channels
    acc1 = tl.full((block_m, tile_n), accumulator_seed, dtype=tl.int32)

    for reduction_start in tl.range(  # pyright: ignore[reportGeneralTypeIssues]
        0,
        reduction,
        block_k,
        num_stages=loop_num_stages,
    ):
        k = reduction_start + reduction_offsets
        kernel_position = k // input_channels
        input_channel = k % input_channels
        kernel_frame = kernel_position // 9
        kernel_spatial = kernel_position % 9
        kernel_y = kernel_spatial // 3
        kernel_x = kernel_spatial % 3
        input_frame = output_frame[:, None] * stride_frames + kernel_frame[None, :] - padding_front
        input_y = output_y[:, None] * stride_height + kernel_y[None, :] - padding_top
        input_x = output_x[:, None] * stride_width + kernel_x[None, :] - padding_left
        valid_input = (input_frame >= 0) & (input_frame < input_frames)
        if spatial_reflection:
            input_y = tl.where(
                input_y < 0,
                -input_y,
                tl.where(input_y >= input_height, 2 * input_height - 2 - input_y, input_y),
            )
            input_x = tl.where(
                input_x < 0,
                -input_x,
                tl.where(input_x >= input_width, 2 * input_width - 2 - input_x, input_x),
            )
        else:
            valid_input &= (input_y >= 0) & (input_y < input_height)
            valid_input &= (input_x >= 0) & (input_x < input_width)
        input_token = (
            (batch[:, None].to(tl.int64) * input_frames + input_frame) * input_height + input_y
        ) * input_width + input_x
        input_values = tl.load(
            input_ptr + input_token * input_channels + input_channel[None, :],
            mask=valid_rows[:, None] & valid_input,
            other=0,
        )
        if use_weight_descriptor:
            weight_values0 = weight_ptr.load([tl.program_id(1) * block_n, reduction_start]).T
        else:
            weight_pointers0 = weight_ptr + cols0[None, :].to(tl.int64) * reduction + k[:, None]
            weight_values0 = tl.load(
                weight_pointers0,
                mask=(k[:, None] < reduction) & valid_cols0[None, :],
                other=0,
            )
        if accumulator_seed != 0:
            acc0 = tl.dot(input_values, weight_values0, acc0)
        else:
            acc0 += tl.dot(input_values, weight_values0)
        if split_n:
            weight_pointers1 = weight_ptr + cols1[None, :].to(tl.int64) * reduction + k[:, None]
            weight_values1 = tl.load(
                weight_pointers1,
                mask=(k[:, None] < reduction) & valid_cols1[None, :],
                other=0,
            )
            if accumulator_seed != 0:
                acc1 = tl.dot(input_values, weight_values1, acc1)
            else:
                acc1 += tl.dot(input_values, weight_values1)

    in_scale = tl.load(input_scale)
    _store_conv3d_epilogue(
        acc0,
        cols0,
        valid_cols0,
        valid_rows,
        output_channels,
        output_volume,
        batch,
        output_position,
        output_frame,
        output_y,
        output_x,
        in_scale,
        weight_scale_ptr,
        bias_ptr,
        bias_stride,
        has_bias,
        has_residual,
        residual_contiguous,
        residual_ptr,
        residual_stride_batch,
        residual_stride_channel,
        residual_stride_frame,
        residual_stride_height,
        residual_stride_width,
        output_ptr,
        accumulator_seed,
    )
    if split_n:
        tl.debug_barrier()
        _store_conv3d_epilogue(
            acc1,
            cols1,
            valid_cols1,
            valid_rows,
            output_channels,
            output_volume,
            batch,
            output_position,
            output_frame,
            output_y,
            output_x,
            in_scale,
            weight_scale_ptr,
            bias_ptr,
            bias_stride,
            has_bias,
            has_residual,
            residual_contiguous,
            residual_ptr,
            residual_stride_batch,
            residual_stride_channel,
            residual_stride_frame,
            residual_stride_height,
            residual_stride_width,
            output_ptr,
            accumulator_seed,
        )


__all__ = [
    "GROUP_NORM_STATS_BLOCK",
    "conv3d_int8_group_norm_finalize_stats_kernel",
    "conv3d_int8_group_norm_partial_stats_kernel",
    "conv3d_int8_kernel",
    "conv3d_int8_prepare_channelwise_kernel",
]

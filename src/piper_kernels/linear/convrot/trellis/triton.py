"""Triton hybrid execution for ConvRot Trellis linear.

On AMD RDNA4 (``gfx1200``/``gfx1201``), all batch sizes with an INT8 backend execute
W8A8 bit-exact with ``ConvRotInt8``: ``M = 1..8`` runs fused in-register INT8
``v_dot4_i32_i8`` GEMV, ``M = 9..512`` runs fused Gluon LDS W8A8 WMMA, and larger
batches stream bounded scratch-decoded N chunks through ``ConvRotInt8``. On other
accelerators, small batches (``M <= 4``) and GPUs without an optimized INT8 backend
execute fused in-register ``Trellis -> A16`` Split-K GEMV without per-weight INT8
rounding (using fused Gluon ``FP16x2`` ``shfl.sync`` + ``dp4a`` + ``fma.rn.f16x2`` on
uniform NVIDIA SM12x for 16-bit inputs with ``block_size`` in ``(64, 128, 192, 256)``,
and FP32 elsewhere), while larger batches rotate/quantize inputs once and run fused
Gluon SMEM W8A8 (uniform SM12x ``M = 5..256`` / ``5..128``) or bounded scratch-decoded
``ConvRotInt8`` W8A8 execution.
"""

# Triton's JIT launcher and constexpr options are not fully represented by its typing surface.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportOptionalSubscript=false

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import TRITON_FLOAT_POINTER_TYPES
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.linear._dispatch import empty_linear_output
from piper_kernels.linear._splitk import device_sm_count
from piper_kernels.linear.convrot.int8 import _backend as convrot_int8_backend
from piper_kernels.trellis._layout import WRAP_GUARD_BYTES, TrellisLayout, stored_bytes_bounds
from piper_kernels.trellis.triton import (
    decode_int8_out,
    decode_variable_rows_int8_out,
    gemv_accumulate_k_blocks,
    le_step_bits_4,
)
from piper_kernels.weights.convrot.triton import prepare_fp16_input, rotate_input

from ._policy import (
    TRELLIS_DEFAULT_GEMV_MAX_ROWS,
    Fp16GemvLaunch,
    prepare_gluon_w8a8_launch,
    select_schedule,
    w8a8_chunk_rows,
    w8a8_scratch_budget,
)

REDUCE_BLOCK_N = 256
_WRAP_GUARD_BYTES = tl.constexpr(WRAP_GUARD_BYTES)


@triton.jit
def _trellis_row_params(
    row_offsets_ptr,
    pid_n,
    blocks_per_row,
    denom,
    block_size,
    first_step,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    variable_rows: tl.constexpr,
    exact_pow2: tl.constexpr,
):
    """Resolve per-row bitstream offsets, byte stride, and step bit offsets for GEMV."""
    if variable_rows:
        base_offset = tl.load(row_offsets_ptr).to(tl.int64)
        row_offset = tl.load(row_offsets_ptr + pid_n).to(tl.int64)
        row_next = tl.load(row_offsets_ptr + pid_n + 1).to(tl.int64)
        rel_offset = row_offset - base_offset
        width = (row_next - row_offset).to(tl.int32)
        row_base_bytes = tl.maximum(rel_offset, 0) * blocks_per_row
        width64 = width.to(tl.int64)
        eff_code_bits = tl.maximum(width - _WRAP_GUARD_BYTES, 0) * 8
        eff_step_bits = eff_code_bits // denom
        eff_wide_steps = eff_code_bits - eff_step_bits * denom
        non_empty = (rel_offset >= 0) & (width > _WRAP_GUARD_BYTES)
    else:
        width64 = bytes_per_block.to(tl.int64)
        row_base_bytes = pid_n.to(tl.int64) * blocks_per_row * width64
        eff_step_bits = step_bits
        eff_wide_steps = num_wide_steps
        non_empty = True
    sbit0, sbit1, sbit2, sbit3 = le_step_bits_4(
        first_step, eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    first_byte = sbit0 >> 3
    row_blk_base = pid_n.to(tl.int64) * blocks_per_row
    return (
        row_blk_base,
        row_base_bytes,
        width64,
        sbit0,
        sbit1,
        sbit2,
        sbit3,
        first_byte,
        non_empty,
    )


@triton.jit
def _store_gemv_row(
    acc,
    row_scale_ptr,
    bias_ptr,
    output_ptr,
    ms,
    m_mask,
    pid_k,
    pid_n,
    n_in_bounds,
    rows,
    out_features,
    stride_om,
    is_splitk: tl.constexpr,
    has_bias: tl.constexpr,
):
    """Reduce K-group accumulators for one output row and store Split-K partials or outputs."""
    sums = tl.sum(acc, axis=1)
    n_valid = m_mask & n_in_bounds
    if is_splitk:
        partial_offsets = (pid_k.to(tl.int64) * rows + ms.to(tl.int64)) * out_features + pid_n
        tl.store(output_ptr + partial_offsets, sums, mask=n_valid)
    else:
        row_scale = tl.load(row_scale_ptr + pid_n, mask=n_in_bounds, other=0.0).to(tl.float32)
        result = sums * row_scale
        if has_bias:
            result += tl.load(bias_ptr + pid_n, mask=n_in_bounds, other=0.0).to(tl.float32)
        tl.store(
            output_ptr + ms.to(tl.int64) * stride_om + pid_n,
            result.to(output_ptr.dtype.element_ty),
            mask=n_valid,
        )


@triton.jit(
    do_not_specialize=[
        "rows",
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "block_size",
        "step_bits",
        "num_wide_steps",
        "bytes_per_block",
        "stride_xm",
        "stride_om",
        "split_k",
    ]
)
def trellis_gemv_splitk_kernel(
    x_rot_ptr,
    bitstreams_ptr,
    block_scales_ptr,
    row_scale_ptr,
    bias_ptr,
    row_offsets_ptr,
    output_ptr,
    rows,
    out_features,
    blocks_per_row,
    bitstreams_bytes,
    block_size,
    step_bits,
    num_wide_steps,
    bytes_per_block,
    stride_xm,
    stride_om,
    split_k,
    tile_steps: tl.constexpr,
    block_m: tl.constexpr,
    is_splitk: tl.constexpr,
    variable_rows: tl.constexpr,
    exact_pow2: tl.constexpr,
    has_bias: tl.constexpr,
    needs_w2: tl.constexpr,
    use_dp4a: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    ptr_aligned: tl.constexpr,
    x_mul4: tl.constexpr,
    unroll_k: tl.constexpr = 1,
    block_n: tl.constexpr = 1,
    use_sad_u8: tl.constexpr = False,
    split_x_loads: tl.constexpr = False,
):
    """Fused in-register LE Trellis -> A16 Split-K GEMV over one or two output rows per CTA."""
    tl.static_assert((block_n == 1) | (block_n == 2))
    n_tiles = tl.cdiv(out_features, block_n)
    pid_mn = tl.program_id(0)
    pid_n_tile = pid_mn % n_tiles
    pid_m = pid_mn // n_tiles
    pid_k = tl.program_id(1)
    n0 = pid_n_tile * block_n
    ms = pid_m * block_m + tl.arange(0, block_m)
    m_mask = ms < rows

    denom = tile_steps if exact_pow2 else block_size
    first_step = tl.arange(0, tile_steps // 4) * 4
    row_blk0, row_base0, width64_0, sb0_0, sb0_1, sb0_2, sb0_3, fb0, ne0 = _trellis_row_params(
        row_offsets_ptr,
        n0,
        blocks_per_row,
        denom,
        block_size,
        first_step,
        step_bits,
        num_wide_steps,
        bytes_per_block,
        variable_rows=variable_rows,
        exact_pow2=exact_pow2,
    )

    if block_n == 2:
        n1_in_bounds = (n0 + 1) < out_features
        n1 = tl.minimum(n0 + 1, out_features - 1)
        if variable_rows:
            row_blk1, row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, fb1, ne1_raw = (
                _trellis_row_params(
                    row_offsets_ptr,
                    n1,
                    blocks_per_row,
                    denom,
                    block_size,
                    first_step,
                    step_bits,
                    num_wide_steps,
                    bytes_per_block,
                    variable_rows=True,
                    exact_pow2=exact_pow2,
                )
            )
            ne1 = ne1_raw & n1_in_bounds
        else:
            row_blk1 = n1.to(tl.int64) * blocks_per_row
            width64_1 = width64_0
            row_base1 = row_blk1 * width64_1
            sb1_0, sb1_1, sb1_2, sb1_3, fb1 = sb0_0, sb0_1, sb0_2, sb0_3, fb0
            ne1 = n1_in_bounds
    else:
        n1_in_bounds = False
        n1 = n0
        row_blk1, row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, fb1, ne1 = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    acc0, acc1 = gemv_accumulate_k_blocks(
        x_rot_ptr, bitstreams_ptr, block_scales_ptr, row_blk0, row_base0, width64_0,
        sb0_0, sb0_1, sb0_2, sb0_3, fb0, pid_m, ms, m_mask, pid_k, blocks_per_row,
        bitstreams_bytes.to(tl.int64), block_size, stride_xm, split_k, ne0,
        row_blk1, row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, fb1, ne1,
        tile_steps=tile_steps, block_m=block_m, exact_pow2=exact_pow2, needs_w2=needs_w2,
        use_dp4a=use_dp4a, has_tail_bytes=has_tail_bytes, ptr_aligned=ptr_aligned,
        x_mul4=x_mul4, unroll_k=unroll_k, block_n=block_n, use_sad_u8=use_sad_u8,
        split_x_loads=split_x_loads,
        uniform_aligned=(not variable_rows) and ptr_aligned and (not has_tail_bytes),
    )  # fmt: skip
    _store_gemv_row(
        acc0,
        row_scale_ptr,
        bias_ptr,
        output_ptr,
        ms,
        m_mask,
        pid_k,
        n0,
        n0 < out_features,
        rows,
        out_features,
        stride_om,
        is_splitk=is_splitk,
        has_bias=has_bias,
    )
    if block_n == 2:
        _store_gemv_row(
            acc1,
            row_scale_ptr,
            bias_ptr,
            output_ptr,
            ms,
            m_mask,
            pid_k,
            n1,
            n1_in_bounds,
            rows,
            out_features,
            stride_om,
            is_splitk=is_splitk,
            has_bias=has_bias,
        )


@triton.jit(do_not_specialize=["rows", "out_features", "split_k"])
def trellis_splitk_reduce_kernel(
    partial_ptr,
    row_scale_ptr,
    bias_ptr,
    output_ptr,
    rows,
    out_features,
    split_k,
    block_n: tl.constexpr,
    has_bias: tl.constexpr,
):
    """Reduce Split-K partial sums in fixed K order and apply row scale + bias epilogue."""
    pid_n = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    n_offs = pid_n * block_n + tl.arange(0, block_n)
    n_offs_i64 = n_offs.to(tl.int64)
    n_valid = n_offs < out_features

    acc = tl.zeros((block_n,), dtype=tl.float32)
    split_stride = tl.full((), rows, tl.int64) * out_features
    ptr = partial_ptr + row * out_features + n_offs_i64
    for _ in range(split_k):
        acc += tl.load(ptr, mask=n_valid, other=0.0)
        ptr += split_stride

    acc *= tl.load(row_scale_ptr + n_offs_i64, mask=n_valid, other=0.0).to(tl.float32)
    if has_bias:
        acc += tl.load(bias_ptr + n_offs_i64, mask=n_valid, other=0.0).to(tl.float32)
    tl.store(
        output_ptr + row * out_features + n_offs_i64,
        acc.to(output_ptr.dtype.element_ty),
        mask=n_valid,
    )


def _launch_splitk_reduce(
    partial: torch.Tensor,
    row_scale: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    rows: int,
    out_features: int,
    split_k: int,
) -> None:
    reduce_grid = (triton.cdiv(out_features, REDUCE_BLOCK_N), rows)
    with device_context(output.device):
        trellis_splitk_reduce_kernel[reduce_grid](
            partial,
            row_scale,
            bias,
            output,
            rows,
            out_features,
            split_k,
            block_n=REDUCE_BLOCK_N,
            has_bias=bias is not None,
            num_warps=4,
        )


def _try_launch_a16_fp16(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Validate shared A16 FP16x2 operands, resolve NVIDIA SM12x schedule, and launch."""
    if (
        not target.is_nvidia_cuda
        or input_2d.ndim != 2
        or output.ndim != 2
        or input_2d.dtype not in (torch.float16, torch.bfloat16)
        or output.dtype != input_2d.dtype
        or bitstreams.dtype != torch.uint8
        or block_scales.dtype != torch.uint8
        or scale.dtype != torch.float32
        or not input_2d.is_contiguous()
        or not bitstreams.is_contiguous()
        or not block_scales.is_contiguous()
        or not scale.is_contiguous()
        or not output.is_contiguous()
        or bitstreams.data_ptr() % 4 != 0
        or bitstreams.numel() < 4
        or bitstreams.numel() % 4 != 0
    ):
        return False

    rows, in_features = input_2d.shape
    out_features, blocks_per_row = block_scales.shape
    variable_rows = row_offsets is not None
    if (
        in_features != blocks_per_row * block_size
        or output.shape != (rows, out_features)
        or scale.numel() != out_features
        or (
            bias is not None
            and (
                bias.ndim != 1
                or bias.shape[0] != out_features
                or not bias.is_contiguous()
                or bias.dtype not in TRITON_FLOAT_POINTER_TYPES
            )
        )
    ):
        return False

    if row_offsets is None:
        if bitstreams.ndim != 3 or bitstreams.shape[:2] != (out_features, blocks_per_row):
            return False
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[2])
        bytes_per_block = layout.bytes_per_block
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        needs_w2 = layout.block_bits > 5 * layout.block_size
    else:
        min_stored, _ = stored_bytes_bounds(block_size)
        if (
            bitstreams.ndim != 1
            or bitstreams.numel() < out_features * blocks_per_row * min_stored
            or row_offsets.ndim != 1
            or row_offsets.shape[0] != out_features + 1
            or row_offsets.dtype != torch.int32
            or not row_offsets.is_contiguous()
        ):
            return False
        bytes_per_block = 0
        step_bits = num_wide_steps = 0
        needs_w2 = True

    num_sms = device_sm_count(input_2d.device)
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    nvidia_schedule = nvidia_policy.select_fp16_gemv_schedule(
        target,
        num_sms,
        rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        input_dtype=input_2d.dtype,
        variable_rows=variable_rows,
    )
    if nvidia_schedule is None:
        return False

    launch = Fp16GemvLaunch(
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        step_bits=step_bits,
        num_wide_steps=num_wide_steps,
        variable_rows=variable_rows,
        needs_w2=needs_w2,
        has_bias=bias is not None,
    )
    x_f16, x_scales = prepare_fp16_input(
        input_2d,
        block_size=block_size,
        group_size=group_size,
    )
    row_scale = scale.reshape(-1)
    is_splitk = nvidia_schedule.split_k > 1
    out_target = (
        torch.empty(
            (nvidia_schedule.split_k, rows, out_features),
            device=input_2d.device,
            dtype=torch.float32,
        )
        if is_splitk
        else output
    )
    from ._nvidia import gemv_fp16 as nvidia_gemv_fp16  # noqa: PLC0415

    launched = nvidia_gemv_fp16.launch_a16_fp16(
        x_f16,
        x_scales,
        bitstreams,
        block_scales,
        row_scale,
        bias,
        out_target,
        launch=launch,
        schedule=nvidia_schedule,
    )
    if launched and is_splitk:
        _launch_splitk_reduce(
            out_target, row_scale, bias, output, rows, out_features, nvidia_schedule.split_k
        )
    return launched


def linear_a16(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    *,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis linear via fused in-register A16 Split-K GEMV."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    empty = empty_linear_output(input, out_features, in_features, bias)
    if empty is not None:
        return empty
    leading_shape = input.shape[:-1]
    rows = math.prod(leading_shape)

    input_2d = input.reshape(rows, in_features).contiguous()
    output = torch.empty((rows, out_features), device=input.device, dtype=input.dtype)
    accel = AcceleratorTarget.from_device(input.device) if target is None else target
    if _try_launch_a16_fp16(
        input_2d,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        block_size=block_size,
        group_size=group_size,
        target=accel,
    ):
        return output.reshape(*leading_shape, out_features)

    rotated = torch.empty((rows, in_features), device=input.device, dtype=torch.float32)
    rotate_input(input_2d, rotated, group_size, num_warps=4)

    variable_rows = row_offsets is not None
    if variable_rows:
        step_bits = num_wide_steps = bytes_per_block = 0
        needs_w2 = True
        bitstreams_ptr = bitstreams
    else:
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[2])
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        bytes_per_block = layout.bytes_per_block
        needs_w2 = layout.block_bits > 5 * layout.block_size
        bitstreams_ptr = bitstreams.view(-1)

    tile_steps = triton.next_power_of_2(block_size)
    schedule = select_schedule(
        accel,
        device_sm_count(input.device),
        rows,
        out_features,
        blocks_per_row,
        bitstreams_ptr.numel(),
    )
    ptr_aligned = bitstreams_ptr.is_contiguous() and bitstreams_ptr.data_ptr() % 4 == 0
    has_tail_bytes = bitstreams_ptr.numel() % 4 != 0
    x_mul4 = block_size % 4 == 0 and rotated.stride(0) % 4 == 0
    is_splitk = schedule.split_k > 1
    exact_pow2 = block_size == tile_steps
    has_bias = bias is not None
    row_scale = scale.reshape(-1)
    out_target = (
        torch.empty(
            (schedule.split_k, rows, out_features),
            device=input.device,
            dtype=torch.float32,
        )
        if is_splitk
        else output
    )
    grid = (
        triton.cdiv(out_features, schedule.block_n) * triton.cdiv(rows, schedule.block_m),
        schedule.split_k,
    )
    with device_context(input.device):
        trellis_gemv_splitk_kernel[grid](
            rotated,
            bitstreams_ptr,
            block_scales,
            row_scale,
            bias,
            row_offsets,
            out_target,
            rows,
            out_features,
            blocks_per_row,
            bitstreams_ptr.numel(),
            block_size,
            step_bits,
            num_wide_steps,
            bytes_per_block,
            rotated.stride(0),
            output.stride(0),
            schedule.split_k,
            tile_steps=tile_steps,
            block_m=schedule.block_m,
            is_splitk=is_splitk,
            variable_rows=variable_rows,
            exact_pow2=exact_pow2,
            has_bias=has_bias,
            needs_w2=needs_w2,
            use_dp4a=schedule.use_dp4a,
            has_tail_bytes=has_tail_bytes,
            ptr_aligned=ptr_aligned,
            x_mul4=x_mul4,
            unroll_k=schedule.unroll_k,
            block_n=schedule.block_n,
            use_sad_u8=schedule.use_sad_u8,
            split_x_loads=schedule.split_x_loads,
            num_warps=schedule.num_warps,
            num_stages=schedule.num_stages,
        )
    if is_splitk:
        _launch_splitk_reduce(
            out_target, row_scale, bias, output, rows, out_features, schedule.split_k
        )
    return output.reshape(*leading_shape, out_features)


def _try_launch_amd_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_sms: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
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
        bytes_per_block=bytes_per_block,
        input_dtype=output.dtype,
        variable_rows=variable_rows,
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
            bytes_per_block=bytes_per_block,
            block_m=int8_gemv_schedule.block_m,
            block_n=int8_gemv_schedule.block_n,
            has_bias=bias is not None,
            variable_rows=variable_rows,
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
        bytes_per_block=bytes_per_block,
        variable_rows=variable_rows,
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
        bytes_per_block=bytes_per_block,
        block_m=amd_schedule.block_m,
        block_n=amd_schedule.block_n,
        has_bias=bias is not None,
        variable_rows=variable_rows,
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


def _try_launch_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Validate shared W8A8 operands and launch fused vendor INT8 GEMV or Gluon WMMA."""
    if (
        input_qdata.ndim != 2
        or output.ndim != 2
        or input_qdata.dtype != torch.int8
        or input_scale.dtype != torch.float32
        or bitstreams.dtype != torch.uint8
        or block_scales.dtype != torch.uint8
        or scale.dtype != torch.float32
        or not input_qdata.is_contiguous()
        or not input_scale.is_contiguous()
        or not bitstreams.is_contiguous()
        or not block_scales.is_contiguous()
        or not scale.is_contiguous()
        or not output.is_contiguous()
        or output.shape != (input_qdata.shape[0], block_scales.shape[0])
        or input_scale.numel() != input_qdata.shape[0]
        or scale.numel() != block_scales.shape[0]
        or (
            bias is not None
            and (
                bias.ndim != 1 or bias.shape[0] != block_scales.shape[0] or not bias.is_contiguous()
            )
        )
    ):
        return False

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape

    variable_rows = row_offsets is not None
    if variable_rows:
        valid_layout = (
            bitstreams.ndim == 1
            and row_offsets.ndim == 1
            and row_offsets.shape[0] == n + 1
            and row_offsets.dtype == torch.int32
            and row_offsets.is_contiguous()
        )
        bytes_per_block = 0
    else:
        valid_layout = bitstreams.ndim == 3 and bitstreams.shape[:2] == (n, blocks_per_row)
        bytes_per_block = bitstreams.shape[2] if valid_layout else 0
    if not valid_layout:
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
            bytes_per_block=bytes_per_block,
            variable_rows=variable_rows,
            target=target,
        )

    if not target.is_nvidia_cuda:
        return False
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    nvidia_schedule = nvidia_policy.select_gluon_w8a8_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        variable_rows=variable_rows,
    )
    if nvidia_schedule is None:
        return False
    launch = prepare_gluon_w8a8_launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        block_m=nvidia_schedule.block_m,
        block_n=nvidia_schedule.block_n,
        has_bias=bias is not None,
        variable_rows=variable_rows,
    )
    from ._nvidia import gluon as nvidia_gluon  # noqa: PLC0415

    bias_arg = bias if bias is not None else output
    return nvidia_gluon.launch_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        bias_arg,
        output,
        launch=launch,
        schedule=nvidia_schedule,
    )


def _linear_w8a8(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    *,
    int8_backend: convrot_int8_backend.LinearBackend,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute prefill ConvRot Trellis linear via bounded N-chunked scratch decode + W8A8."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    empty = empty_linear_output(input, out_features, in_features, bias)
    if empty is not None:
        return empty
    leading_shape = input.shape[:-1]
    rows = math.prod(leading_shape)
    resolved_target = AcceleratorTarget.from_device(input.device) if target is None else target

    input_2d = input.reshape(rows, in_features).contiguous()
    output = torch.empty((rows, out_features), device=input.device, dtype=input.dtype)
    input_qdata, input_scale = int8_backend.prepare_input(
        input_2d, group_size, target=resolved_target
    )
    if _try_launch_fused_w8a8(
        input_qdata,
        input_scale,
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
    q_scratch = torch.empty((chunk_rows, in_features), device=input.device, dtype=torch.int8)
    block_scales_u8 = block_scales

    layout = (
        TrellisLayout.from_storage(block_size, bitstreams.shape[2]) if row_offsets is None else None
    )

    for start in range(0, out_features, chunk_rows):
        end = min(start + chunk_rows, out_features)
        q_view = q_scratch[: end - start]
        if row_offsets is None:
            assert layout is not None
            decode_int8_out(
                bitstreams[start:end].view(-1, layout.bytes_per_block),
                block_scales_u8[start:end].view(-1),
                layout,
                q_view,
            )
        else:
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
            input_qdata,
            input_scale,
            q_view,
            scale[start:end],
            chunk_bias,
            input.dtype,
            out=output[:, start:end],
            target=resolved_target,
        )
    return output.reshape(*leading_shape, out_features)


def linear(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Dispatch ConvRot Trellis linear between fused A16 GEMV and W8A8 execution."""
    rows = math.prod(input.shape[:-1])
    target = AcceleratorTarget.from_device(input.device)
    use_w8a8 = rows > TRELLIS_DEFAULT_GEMV_MAX_ROWS or target.is_hip_architecture(
        *GFX120X_ARCHITECTURES
    )
    int8_backend = (
        convrot_int8_backend.select_linear_backend(input, target=target) if use_w8a8 else None
    )
    if int8_backend is not None:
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
    return linear_a16(
        input,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        group_size,
        target=target,
    )


__all__ = [
    "REDUCE_BLOCK_N",
    "linear",
    "linear_a16",
    "trellis_gemv_splitk_kernel",
    "trellis_splitk_reduce_kernel",
]

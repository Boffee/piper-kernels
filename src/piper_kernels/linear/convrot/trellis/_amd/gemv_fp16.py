"""RDNA4 fused FP16x2 (v_sad_u8 + v_pk_add_f16 + v_dot2_f32_f16) continuous A16 GEMV."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import device_sm_count
from piper_kernels.trellis._amd.gemv_fp16 import fp16x2_gemv_accumulate_k_blocks
from piper_kernels.trellis._layout import WRAP_GUARD_BYTES, TrellisLayout
from piper_kernels.trellis.triton import compute_row_offsets, le_step_bits_4
from piper_kernels.weights.convrot.triton import prepare_fp16_input

from .policy import Rdna4Fp16GemvSchedule, select_fp16_gemv_schedule

_WRAP_GUARD = tl.constexpr(WRAP_GUARD_BYTES)


@triton.jit
def _store_fp16_row(
    acc,
    out_ptr,
    rs,
    bi,
    row_idx,
    rows,
    out_features,
    pid_n,
    pid_k,
    n_valid,
    is_splitk: tl.constexpr,
):
    """Finalize one output scalar for ``(row_idx, pid_n)`` or store Split-K partial."""
    total = tl.sum(acc, axis=0)
    valid = n_valid & (row_idx < rows)
    if is_splitk:
        partial_off = (pid_k.to(tl.int64) * rows + row_idx.to(tl.int64)) * out_features + pid_n
        tl.store(out_ptr + partial_off, total, mask=valid)
    else:
        out_val = total * rs + bi
        tl.store(
            out_ptr + row_idx.to(tl.int64) * out_features + pid_n,
            out_val.to(out_ptr.dtype.element_ty),
            mask=valid,
        )


@triton.jit(
    do_not_specialize=[
        "rows",
        "out_features",
        "blocks_per_row",
        "bitstreams_words",
        "block_size",
        "step_bits",
        "num_wide_steps",
        "words_per_block",
        "split_k",
    ]
)
def trellis_fp16x2_gemv_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_u32_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_widths_ptr,
    row_offsets_ptr,
    out_ptr,
    rows,
    out_features,
    blocks_per_row,
    bitstreams_words,
    block_size,
    step_bits,
    num_wide_steps,
    words_per_block,
    split_k,
    tile_steps: tl.constexpr,
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    variable_rows: tl.constexpr,
    is_splitk: tl.constexpr,
    has_bias: tl.constexpr,
    needs_w2: tl.constexpr,
):
    """Fused RDNA4 FP16x2 continuous A16 Split-K GEMV over 1..4 activation rows."""
    tl.static_assert((block_m >= 1) & (block_m <= 4))
    tl.static_assert((block_n == 1) | (block_n == 2))
    tl.static_assert((not variable_rows) | (block_n == 1))

    n_tiles = tl.cdiv(out_features, block_n)
    pid_mn = tl.program_id(0)
    pid_n = (pid_mn % n_tiles) * block_n
    pid_m = pid_mn // n_tiles
    pid_k = tl.program_id(1)
    n0_in = pid_n < out_features

    num_groups: tl.constexpr = tile_steps // 4
    first_step = tl.arange(0, num_groups) * 4
    denom = tile_steps if exact_pow2 else block_size

    row0_blk = pid_n.to(tl.int64) * blocks_per_row
    if variable_rows:
        width = tl.load(row_widths_ptr + pid_n, mask=n0_in, other=0).to(tl.int32)
        row_off_bytes = tl.load(row_offsets_ptr + pid_n, mask=n0_in, other=0).to(tl.int64)
        row_base0 = row_off_bytes * blocks_per_row
        width64_0 = width.to(tl.int64)
        eff_code_bits = tl.maximum(width - _WRAP_GUARD, 0) * 8
        eff_step_bits = eff_code_bits // denom
        eff_wide_steps = eff_code_bits - eff_step_bits * denom
        non_empty0 = n0_in & (width > _WRAP_GUARD)
    else:
        width64_0 = words_per_block.to(tl.int64) << 2
        row_base0 = row0_blk * width64_0
        eff_step_bits = step_bits
        eff_wide_steps = num_wide_steps
        non_empty0 = n0_in

    sb0, sb1, sb2, sb3 = le_step_bits_4(
        first_step, eff_step_bits, eff_wide_steps, denom, block_size, exact_pow2
    )
    if block_n == 2:
        n1_in = (pid_n + 1) < out_features
        n1 = tl.minimum(pid_n + 1, out_features - 1)
        row1_blk = n1.to(tl.int64) * blocks_per_row
        row1_base = row1_blk * width64_0
    else:
        n1_in = False
        n1 = pid_n
        row1_blk = row0_blk
        row1_base = row_base0

    m0 = pid_m * block_m
    m1 = tl.minimum(m0 + 1, rows - 1)
    m2 = tl.minimum(m0 + 2, rows - 1)
    m3 = tl.minimum(m0 + 3, rows - 1)

    a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3 = fp16x2_gemv_accumulate_k_blocks(
        x_u32_ptr,
        x_scale_ptr,
        bs_u32_ptr,
        None,
        bscale_u8_ptr,
        row0_blk,
        row_base0,
        width64_0,
        sb0,
        sb1,
        sb2,
        sb3,
        non_empty0,
        m0,
        m1,
        m2,
        m3,
        pid_k,
        blocks_per_row,
        bitstreams_words.to(tl.int64) << 2,
        block_size,
        split_k,
        row_blk1=row1_blk,
        row_base1=row1_base,
        width64_1=width64_0,
        sb1_0=sb0,
        sb1_1=sb1,
        sb1_2=sb2,
        sb1_3=sb3,
        non_empty1=True,
        tile_steps=tile_steps,
        exact_pow2=exact_pow2,
        block_m=block_m,
        block_n=block_n,
        variable_rows=variable_rows,
        word_aligned_rows=True,
        needs_w2=needs_w2,
        has_tail_bytes=False,
    )

    rs0 = 1.0 if is_splitk else tl.load(rscale_ptr + pid_n, mask=n0_in, other=0.0)
    bi0 = (
        tl.load(bias_ptr + pid_n, mask=n0_in, other=0.0).to(tl.float32)
        if (has_bias and not is_splitk)
        else 0.0
    )
    _store_fp16_row(a0_0, out_ptr, rs0, bi0, m0, rows, out_features, pid_n, pid_k, n0_in, is_splitk)
    if block_m >= 2:
        _store_fp16_row(
            a0_1, out_ptr, rs0, bi0, m0 + 1, rows, out_features, pid_n, pid_k, n0_in, is_splitk
        )
    if block_m >= 3:
        _store_fp16_row(
            a0_2, out_ptr, rs0, bi0, m0 + 2, rows, out_features, pid_n, pid_k, n0_in, is_splitk
        )
    if block_m >= 4:
        _store_fp16_row(
            a0_3, out_ptr, rs0, bi0, m0 + 3, rows, out_features, pid_n, pid_k, n0_in, is_splitk
        )

    if block_n == 2:
        rs1 = 1.0 if is_splitk else tl.load(rscale_ptr + n1, mask=n1_in, other=0.0)
        bi1 = (
            tl.load(bias_ptr + n1, mask=n1_in, other=0.0).to(tl.float32)
            if (has_bias and not is_splitk)
            else 0.0
        )
        _store_fp16_row(
            a1_0, out_ptr, rs1, bi1, m0, rows, out_features, n1, pid_k, n1_in, is_splitk
        )
        if block_m >= 2:
            _store_fp16_row(
                a1_1, out_ptr, rs1, bi1, m0 + 1, rows, out_features, n1, pid_k, n1_in, is_splitk
            )
        if block_m >= 3:
            _store_fp16_row(
                a1_2, out_ptr, rs1, bi1, m0 + 2, rows, out_features, n1, pid_k, n1_in, is_splitk
            )
        if block_m >= 4:
            _store_fp16_row(
                a1_3, out_ptr, rs1, bi1, m0 + 3, rows, out_features, n1, pid_k, n1_in, is_splitk
            )


def try_launch_a16_fp16(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_widths: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Launch RDNA4 FP16x2 continuous A16 GEMV when eligible; return False to fall back."""
    if (
        input_2d.ndim != 2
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
    variable_rows = row_widths is not None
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
    if row_widths is None:
        if bitstreams.ndim != 3 or bitstreams.shape[:2] != (out_features, blocks_per_row):
            return False
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[2])
        bytes_per_block = layout.bytes_per_block
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        needs_w2 = layout.block_bits > 5 * layout.block_size
    else:
        if (
            bitstreams.ndim != 1
            or row_widths.ndim != 1
            or row_widths.shape[0] != out_features
            or row_widths.dtype != torch.uint8
            or not row_widths.is_contiguous()
        ):
            return False
        bytes_per_block = 0
        step_bits = num_wide_steps = 0
        needs_w2 = True

    schedule = select_fp16_gemv_schedule(
        target,
        device_sm_count(input_2d.device),
        rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        input_dtype=input_2d.dtype,
        variable_rows=variable_rows,
    )
    if schedule is None:
        return False

    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps
    is_splitk = schedule.split_k > 1
    row_scale = scale.reshape(-1)
    x_f16, x_scales = prepare_fp16_input(
        input_2d,
        block_size=block_size,
        group_size=group_size,
    )
    out_target = (
        torch.empty(
            (schedule.split_k, rows, out_features),
            device=input_2d.device,
            dtype=torch.float32,
        )
        if is_splitk
        else output
    )
    grid = (
        triton.cdiv(out_features, schedule.block_n) * triton.cdiv(rows, schedule.block_m),
        schedule.split_k,
    )
    with device_context(input_2d.device):
        row_offsets = compute_row_offsets(row_widths) if row_widths is not None else None
        trellis_fp16x2_gemv_kernel[grid](
            x_f16.view(torch.uint32),
            x_scales.view(-1),
            bitstreams.view(-1).view(torch.uint32),
            block_scales,
            row_scale,
            bias,
            row_widths,
            row_offsets,
            out_target,
            rows,
            out_features,
            blocks_per_row,
            bitstreams.numel() >> 2,
            block_size,
            step_bits,
            num_wide_steps,
            bytes_per_block >> 2,
            schedule.split_k,
            tile_steps=tile_steps,
            exact_pow2=exact_pow2,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            variable_rows=variable_rows,
            is_splitk=is_splitk,
            has_bias=bias is not None,
            needs_w2=needs_w2,
            num_warps=schedule.num_warps,
        )
        if is_splitk:
            from ..triton import REDUCE_BLOCK_N, trellis_splitk_reduce_kernel  # noqa: PLC0415

            trellis_splitk_reduce_kernel[(triton.cdiv(out_features, REDUCE_BLOCK_N), rows)](
                out_target,
                row_scale,
                bias,
                output,
                rows,
                out_features,
                schedule.split_k,
                block_n=REDUCE_BLOCK_N,
                has_bias=bias is not None,
                num_warps=4,
            )
    return True


def compile_fp16_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4Fp16GemvSchedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 FP16x2 A16 GEMV kernel offline for ``target``."""
    if input_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported RDNA4 FP16 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    is_splitk = schedule.split_k > 1
    out_ty = "*fp32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    has_bias = bias_dtype is not None
    needs_w2 = True if variable_rows else (layout.block_bits > 5 * layout.block_size)
    tile_steps = triton.next_power_of_2(block_size)
    exact_pow2 = block_size == tile_steps

    signature: dict[str, str] = {
        "x_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_u32_ptr": "*u32",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        **({} if bias_dtype is None else {"bias_ptr": TRITON_FLOAT_POINTER_TYPES[bias_dtype]}),
        **({"row_widths_ptr": "*u8", "row_offsets_ptr": "*i64"} if variable_rows else {}),
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_words": "i64",
        "block_size": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "words_per_block": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({"bias_ptr": None} if bias_dtype is None else {}),
        **({} if variable_rows else {"row_widths_ptr": None, "row_offsets_ptr": None}),
        "tile_steps": tile_steps,
        "exact_pow2": exact_pow2,
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "variable_rows": variable_rows,
        "is_splitk": is_splitk,
        "has_bias": has_bias,
        "needs_w2": needs_w2,
    }
    attrs = {
        (trellis_fp16x2_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in (
            "x_u32_ptr",
            "x_scale_ptr",
            "bs_u32_ptr",
            "bscale_u8_ptr",
            "rscale_ptr",
            "out_ptr",
        )
    }
    return compile_fn(
        ASTSource(
            trellis_fp16x2_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_fp16_gemv",
    "trellis_fp16x2_gemv_kernel",
    "try_launch_a16_fp16",
]

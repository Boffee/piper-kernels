"""RDNA4 fused INT8 (``v_sad_u8`` + magic-float pack + ``v_dot4_i32_i8``) W8A8 GEMV."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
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
from piper_kernels.linear.convrot.int8.triton import (
    INT8_SPLITK_REDUCE_BLOCK_N,
    int8_splitk_reduce_kernel,
)
from piper_kernels.trellis._amd.gemv_int8 import int8_dot4_gemv_accumulate_k_blocks
from piper_kernels.trellis._layout import WRAP_GUARD_BYTES, TrellisLayout
from piper_kernels.trellis.triton import le_step_bits_4

from .._policy import GluonW8A8Launch
from .policy import Rdna4Int8GemvSchedule

_WRAP_GUARD = tl.constexpr(WRAP_GUARD_BYTES)


@triton.jit
def _store_int8_row(
    acc,
    x_scale_ptr,
    out_ptr,
    rscale,
    bias_val,
    row_m,
    rows,
    out_features,
    col_n,
    pid_k,
    n_in,
    is_splitk: tl.constexpr,
):
    """Finalize one linear output scalar for ``(row_m, col_n)`` or store Split-K INT32 partial."""
    total_i32 = tl.sum(acc, axis=0)
    m_in = row_m < rows
    mask = n_in & m_in
    if is_splitk:
        off = (pid_k.to(tl.int64) * rows.to(tl.int64) + row_m.to(tl.int64)) * out_features + col_n
        tl.store(out_ptr + off, total_i32, mask=mask)
    else:
        xs = tl.load(x_scale_ptr + row_m, mask=m_in, other=0.0)
        val = (total_i32.to(tl.float32) * xs) * rscale + bias_val
        off = row_m.to(tl.int64) * out_features + col_n
        tl.store(out_ptr + off, val.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _load_linear_row_meta(
    row_offsets_ptr,
    col_n,
    n_in,
    blocks_per_row,
    denom,
    block_size,
    first_step,
    step_bits,
    num_wide_steps,
    words_per_block,
    exact_pow2: tl.constexpr,
    variable_rows: tl.constexpr,
):
    """Resolve one linear output row's block base, byte offset, width, and LE step bits."""
    row_blk = col_n.to(tl.int64) * blocks_per_row
    if variable_rows:
        base_off = tl.load(row_offsets_ptr).to(tl.int64)
        row_off = tl.load(row_offsets_ptr + col_n, mask=n_in, other=0).to(tl.int64)
        row_next = tl.load(row_offsets_ptr + col_n + 1, mask=n_in, other=0).to(tl.int64)
        rel_off = row_off - base_off
        width = (row_next - row_off).to(tl.int32)
        row_base = tl.maximum(rel_off, 0) * blocks_per_row
        width64 = width.to(tl.int64)
        eff_code_bits = tl.maximum(width - _WRAP_GUARD, 0) * 8
        eff_sb = eff_code_bits // denom
        eff_ws = eff_code_bits - eff_sb * denom
        non_empty = n_in & (rel_off >= 0) & (width > _WRAP_GUARD)
    else:
        width64 = words_per_block.to(tl.int64) << 2
        row_base = row_blk * width64
        eff_sb = step_bits
        eff_ws = num_wide_steps
        non_empty = n_in
    sb0, sb1, sb2, sb3 = le_step_bits_4(first_step, eff_sb, eff_ws, denom, block_size, exact_pow2)
    return row_blk, row_base, width64, sb0, sb1, sb2, sb3, non_empty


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
def trellis_int8_dot4_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u32_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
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
    unroll_k: tl.constexpr,
):
    """Fused RDNA4 INT8 ``v_dot4_i32_i8`` Split-K W8A8 GEMV over 1..8 activation rows."""
    tl.static_assert((block_m >= 1) & (block_m <= 8))
    tl.static_assert((block_n == 1) | (block_n == 2))

    pid_n = tl.program_id(0) * block_n
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2) if is_splitk else tl.full((), 0, tl.int32)
    n0_in = pid_n < out_features
    n0 = tl.minimum(pid_n, out_features - 1)

    num_groups: tl.constexpr = tile_steps // 4
    first_step = tl.arange(0, num_groups) * 4
    denom = tile_steps if exact_pow2 else block_size

    row0_blk, row0_base, width64_0, sb0_0, sb0_1, sb0_2, sb0_3, ne0 = _load_linear_row_meta(
        row_offsets_ptr,
        n0,
        n0_in,
        blocks_per_row,
        denom,
        block_size,
        first_step,
        step_bits,
        num_wide_steps,
        words_per_block,
        exact_pow2=exact_pow2,
        variable_rows=variable_rows,
    )
    if block_n == 2:
        n1_in = (pid_n + 1) < out_features
        n1 = tl.minimum(pid_n + 1, out_features - 1)
        if variable_rows:
            row1_blk, row1_base, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, ne1 = _load_linear_row_meta(
                row_offsets_ptr,
                n1,
                n1_in,
                blocks_per_row,
                denom,
                block_size,
                first_step,
                step_bits,
                num_wide_steps,
                words_per_block,
                exact_pow2=exact_pow2,
                variable_rows=True,
            )
        else:
            row1_blk = n1.to(tl.int64) * blocks_per_row
            row1_base = row1_blk * width64_0
            width64_1 = width64_0
            sb1_0, sb1_1, sb1_2, sb1_3 = sb0_0, sb0_1, sb0_2, sb0_3
            ne1 = n1_in
    else:
        n1_in = False
        n1 = n0
        row1_blk, row1_base, width64_1 = row0_blk, row0_base, width64_0
        sb1_0, sb1_1, sb1_2, sb1_3 = sb0_0, sb0_1, sb0_2, sb0_3
        ne1 = False

    m0 = pid_m * block_m
    m1 = tl.minimum(m0 + 1, rows - 1)
    m2 = tl.minimum(m0 + 2, rows - 1)
    m3 = tl.minimum(m0 + 3, rows - 1)
    m4 = tl.minimum(m0 + 4, rows - 1)
    m5 = tl.minimum(m0 + 5, rows - 1)
    m6 = tl.minimum(m0 + 6, rows - 1)
    m7 = tl.minimum(m0 + 7, rows - 1)

    (
        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
        a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
    ) = int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bs_u32_ptr,
        None,
        bscale_u8_ptr,
        row0_blk,
        row0_base,
        width64_0,
        sb0_0,
        sb0_1,
        sb0_2,
        sb0_3,
        ne0,
        m0,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        pid_k,
        blocks_per_row,
        bitstreams_words.to(tl.int64) << 2,
        block_size,
        split_k,
        row_blk1=row1_blk,
        row_base1=row1_base,
        width64_1=width64_1,
        sb1_0=sb1_0,
        sb1_1=sb1_1,
        sb1_2=sb1_2,
        sb1_3=sb1_3,
        non_empty1=ne1,
        tile_steps=tile_steps,
        exact_pow2=exact_pow2,
        block_m=block_m,
        block_n=block_n,
        variable_rows=variable_rows,
        word_aligned_rows=True,
        needs_w2=needs_w2,
        has_tail_bytes=False,
        is_splitk=is_splitk,
        unroll_k=unroll_k,
    )  # fmt: skip

    rs0 = tl.load(rscale_ptr + n0, mask=n0_in, other=0.0) if not is_splitk else 0.0
    bi0 = (
        tl.load(bias_ptr + n0, mask=n0_in, other=0.0).to(tl.float32)
        if (has_bias and not is_splitk)
        else 0.0
    )
    for mi in tl.static_range(block_m):
        acc0 = (
            a0_0 if mi == 0 else
            a0_1 if mi == 1 else
            a0_2 if mi == 2 else
            a0_3 if mi == 3 else
            a0_4 if mi == 4 else
            a0_5 if mi == 5 else
            a0_6 if mi == 6 else
            a0_7
        )  # fmt: skip
        _store_int8_row(
            acc0, x_scale_ptr, out_ptr, rs0, bi0, m0 + mi, rows, out_features, n0, pid_k, n0_in,
            is_splitk,
        )  # fmt: skip

    if block_n == 2:
        rs1 = tl.load(rscale_ptr + n1, mask=n1_in, other=0.0) if not is_splitk else 0.0
        bi1 = (
            tl.load(bias_ptr + n1, mask=n1_in, other=0.0).to(tl.float32)
            if (has_bias and not is_splitk)
            else 0.0
        )
        for mi in tl.static_range(block_m):
            acc1 = (
                a1_0 if mi == 0 else
                a1_1 if mi == 1 else
                a1_2 if mi == 2 else
                a1_3 if mi == 3 else
                a1_4 if mi == 4 else
                a1_5 if mi == 5 else
                a1_6 if mi == 6 else
                a1_7
            )  # fmt: skip
            _store_int8_row(
                acc1, x_scale_ptr, out_ptr, rs1, bi1, m0 + mi, rows, out_features, n1, pid_k,
                n1_in, is_splitk,
            )  # fmt: skip


def launch_w8a8_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    launch: GluonW8A8Launch,
    schedule: Rdna4Int8GemvSchedule,
) -> bool:
    """Launch RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 GEMV when aligned; return False to fall back."""
    if (
        bitstreams.data_ptr() % 4 != 0
        or input_qdata.data_ptr() % 4 != 0
        or bitstreams.numel() < 8
        or bitstreams.numel() % 4 != 0
    ):
        return False

    tile_steps = triton.next_power_of_2(launch.block_size)
    exact_pow2 = launch.block_size == tile_steps
    is_splitk = schedule.split_k > 1
    row_scale = scale.reshape(-1)
    grid = (
        triton.cdiv(launch.n, schedule.block_n),
        triton.cdiv(launch.m, schedule.block_m),
        schedule.split_k,
    )
    with device_context(input_qdata.device):
        if is_splitk:
            partial = torch.empty(
                (schedule.split_k, launch.m, launch.n),
                device=input_qdata.device,
                dtype=torch.int32,
            )
            kernel_out = partial
            kernel_bias = None
        else:
            partial = None
            kernel_out = output
            kernel_bias = bias

        trellis_int8_dot4_gemv_kernel[grid](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1).view(torch.uint32),
            block_scales,
            row_scale,
            kernel_bias,
            row_offsets,
            kernel_out,
            launch.m,
            launch.n,
            launch.blocks_per_row,
            bitstreams.numel() >> 2,
            launch.block_size,
            launch.step_bits,
            launch.num_wide_steps,
            launch.bytes_per_block >> 2,
            schedule.split_k,
            tile_steps=tile_steps,
            exact_pow2=exact_pow2,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            variable_rows=launch.variable_rows,
            is_splitk=is_splitk,
            has_bias=(not is_splitk) and launch.has_bias,
            needs_w2=launch.needs_w2,
            unroll_k=schedule.unroll_k,
            num_warps=schedule.num_warps,
        )
        if partial is not None:
            reduce_tiles = triton.cdiv(launch.n, INT8_SPLITK_REDUCE_BLOCK_N)
            int8_splitk_reduce_kernel[(reduce_tiles, launch.m)](
                partial,
                input_scale.reshape(-1),
                row_scale,
                bias if bias is not None else output,
                row_scale,
                bias if bias is not None else output,
                output,
                launch.m,
                launch.n,
                schedule.split_k,
                output.stride(0),
                block_n=INT8_SPLITK_REDUCE_BLOCK_N,
                has_bias=launch.has_bias,
                paired=False,
                second_has_bias=False,
                explicit_bias_fma=False,
                num_warps=4,
            )
    return True


def compile_int8_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4Int8GemvSchedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 GEMV kernel offline for ``target``."""
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported RDNA4 INT8 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported RDNA4 INT8 GEMV bias dtype: {bias_dtype}")

    tile_steps = triton.next_power_of_2(block_size)
    is_splitk = schedule.split_k > 1
    out_ty = "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    has_bias = (not is_splitk) and (bias_dtype is not None)
    needs_w2 = True if variable_rows else (layout.block_bits > 5 * layout.block_size)
    signature: dict[str, str] = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_u32_ptr": "*u32",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        **({"bias_ptr": TRITON_FLOAT_POINTER_TYPES[bias_dtype]} if has_bias and bias_dtype else {}),
        **({"row_offsets_ptr": "*i32"} if variable_rows else {}),
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_words": "i32",
        "block_size": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "words_per_block": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if has_bias else {"bias_ptr": None}),
        **({} if variable_rows else {"row_offsets_ptr": None}),
        "tile_steps": tile_steps,
        "exact_pow2": block_size == tile_steps,
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "variable_rows": variable_rows,
        "is_splitk": is_splitk,
        "has_bias": has_bias,
        "needs_w2": needs_w2,
        "unroll_k": schedule.unroll_k,
    }
    attrs = {
        (trellis_int8_dot4_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        ASTSource(
            trellis_int8_dot4_gemv_kernel,
            signature,
            constexprs=constexprs,
            attrs=attrs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_int8_gemv",
    "launch_w8a8_gemv",
    "trellis_int8_dot4_gemv_kernel",
]

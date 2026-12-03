"""NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV kernel and offline compiler for Trellis v4."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._layout import TrellisLayout
from piper_kernels.weights.trellis._nvidia.gemv_w8a8 import dp4a_w8a8_gemv_accumulate
from piper_kernels.weights.trellis._nvidia.isa import is_one_win_layout

from .gluon import REDUCE_BLOCK_N, trellis_gluon_w8a8_reduce_kernel
from .policy import NvidiaW8A8GemvSchedule


@gluon.jit
def _store_w8a8_row(
    acc_2d,
    m_idx: gl.constexpr,
    m,
    n,
    rn,
    n_mask,
    pid_k,
    x_scale_ptr,
    r_sc,
    bias_val,
    out_ptr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
):
    acc_1d = gl.sum(acc_2d, axis=1)
    if is_splitk:
        partial_base = (pid_k.to(gl.int64) * m + m_idx) * n + rn.to(gl.int64)
        gl.store(out_ptr + partial_base, acc_1d, mask=n_mask)
    else:
        a_sc = gl.load(x_scale_ptr + m_idx)
        row_scaled = acc_1d.to(gl.float32) * a_sc
        out = gl.fma(row_scaled, r_sc, bias_val) if has_bias else (row_scaled * r_sc)
        out_row = gl.full((), m_idx, gl.int64) * n + rn.to(gl.int64)
        gl.store(out_ptr + out_row, out.to(out_ptr.dtype.element_ty), mask=n_mask)


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bitstreams_bytes",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "split_k",
    ]
)
def trellis_dp4a_w8a8_gemv_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    blocks_per_row,
    bitstreams_bytes,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    split_k,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    variable_rows: gl.constexpr,
    one_win: gl.constexpr,
    whole_blk: gl.constexpr,
    is_splitk: gl.constexpr,
):
    """Fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 Split-K GEMV for Trellis v4."""
    gl.static_assert(
        (block_size == 64) | (block_size == 128) | (block_size == 192) | (block_size == 256)
    )
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 8))

    block_u32: gl.constexpr = block_size // 4
    num_steps: gl.constexpr = block_size // 2
    k_u32: gl.constexpr = 32
    block_n: gl.constexpr = rows_per_warp * num_warps_cfg

    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))

    acc0 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout)
    acc1 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 2 else acc0
    acc2 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 3 else acc0
    acc3 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 4 else acc0
    acc4 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 5 else acc0
    acc5 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 6 else acc0
    acc6 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 7 else acc0
    acc7 = gl.zeros([block_n, k_u32], gl.int32, layout=b_layout) if block_m >= 8 else acc0

    rn = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_layout))
    n_mask = rn < n

    if b_start < b_end:
        rn_safe = gl.minimum(rn, n - 1)
        bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
        zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_layout)
        k_u32_stride = blocks_per_row.to(gl.int64) * block_u32

        if variable_rows:
            base_off = gl.load(row_offsets_ptr).to(gl.int64)
            row_off = gl.load(row_offsets_ptr + rn_safe).to(gl.int64)
            row_next = gl.load(row_offsets_ptr + rn_safe + 1).to(gl.int64)
            rel_off = row_off - base_off
            width = (row_next - row_off).to(gl.int32)
            max_width: gl.constexpr = (6 * block_size) // 8
            valid_w = (width >= 4) & (width <= max_width)
            safe_rel_off = gl.maximum(rel_off, 0)
            safe_width = gl.where(valid_w, width, 0)
            eff_bits = safe_width * 8
            eff_step_bits = eff_bits // num_steps
            eff_wide_steps = eff_bits - eff_step_bits * num_steps
            row_base_bytes = safe_rel_off * blocks_per_row.to(gl.int64)
            row_end_bytes = row_base_bytes + blocks_per_row.to(gl.int64) * safe_width.to(gl.int64)
            row_safe_1d = (
                (base_off >= 0)
                & (rel_off >= 0)
                & valid_w
                & n_mask
                & (row_end_bytes <= bitstreams_bytes)
            )
            row_safe_2d = row_safe_1d[:, None]
            row_wb = gl.where(row_safe_2d, (row_base_bytes >> 2)[:, None], 0).to(gl.int32)
            wpb = gl.where(row_safe_2d, (safe_width >> 2)[:, None], 0)
        else:
            wpb = bytes_per_block >> 2
            row_wb = 0
            eff_step_bits = step_bits
            eff_wide_steps = num_wide_steps
            row_safe_1d = True
            row_safe_2d = True

        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = dp4a_w8a8_gemv_accumulate(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, 0, 0, 0, g_u32,
            eff_step_bits, eff_wide_steps, zero_b,
            0, k_u32_stride, 2 * k_u32_stride, 3 * k_u32_stride,
            4 * k_u32_stride, 5 * k_u32_stride, 6 * k_u32_stride, 7 * k_u32_stride,
            b_start, b_end,
            block_size=block_size,
            block_m=block_m,
            variable_rows=variable_rows,
            one_win=one_win,
            has_tail_bytes=False,
            has_align=False,
            single_warp=(num_warps_cfg == 1),
            whole_blk=whole_blk,
        )  # fmt: skip

    r_sc = (
        gl.full([block_n], 1.0, gl.float32, layout=gl.SliceLayout(1, b_layout))
        if is_splitk
        else gl.load(r_scale_ptr + rn, mask=n_mask, other=0.0).to(gl.float32)
    )
    bias_val = (
        gl.load(bias_ptr + rn, mask=n_mask, other=0.0).to(gl.float32)
        if (has_bias and not is_splitk)
        else gl.zeros([block_n], gl.float32, layout=gl.SliceLayout(1, b_layout))
    )
    _store_w8a8_row(
        acc0, 0, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk, has_bias
    )
    if block_m >= 2:
        _store_w8a8_row(
            acc1, 1, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip
    if block_m >= 3:
        _store_w8a8_row(
            acc2, 2, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip
    if block_m >= 4:
        _store_w8a8_row(
            acc3, 3, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip
    if block_m >= 5:
        _store_w8a8_row(
            acc4, 4, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip
    if block_m >= 6:
        _store_w8a8_row(
            acc5, 5, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip
    if block_m >= 7:
        _store_w8a8_row(
            acc6, 6, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip
    if block_m >= 8:
        _store_w8a8_row(
            acc7, 7, m, n, rn, n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr, is_splitk,
            has_bias,
        )  # fmt: skip


def launch_w8a8_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    schedule: NvidiaW8A8GemvSchedule,
) -> bool:
    """Launch SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV when aligned; return False to fall back."""
    if (
        input_qdata.data_ptr() % 4 != 0
        or bitstreams.data_ptr() % 4 != 0
        or bitstreams.numel() < 4
        or bitstreams.numel() % 4 != 0
    ):
        return False

    m = input_qdata.shape[0]
    n, blocks_per_row = block_scales.shape
    variable_rows = row_offsets is not None
    if variable_rows:
        row_offsets_arg = row_offsets.contiguous()
        bytes_per_block = step_bits = num_wide_steps = 0
        one_win = False
        whole_blk = False
    else:
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[2])
        row_offsets_arg = None
        bytes_per_block = layout.bytes_per_block
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        one_win = is_one_win_layout(block_size, bytes_per_block) and (
            input_qdata.data_ptr() % 8 == 0
        )
        whole_blk = block_size == 256 and bytes_per_block <= 128

    is_splitk = schedule.split_k > 1
    has_bias = bias is not None
    bias_arg = bias if bias is not None else output
    n_tiles = triton.cdiv(n, schedule.block_n)
    grid: tuple[int, ...] = (n_tiles, schedule.split_k) if is_splitk else (n_tiles,)
    launch_opts: dict[str, int] = {"num_warps": schedule.num_warps}
    if schedule.maxnreg is not None and (is_splitk or not has_bias):
        launch_opts["maxnreg"] = schedule.maxnreg

    with device_context(input_qdata.device):
        partial = (
            torch.empty((schedule.split_k, m, n), device=input_qdata.device, dtype=torch.int32)
            if is_splitk
            else None
        )
        trellis_dp4a_w8a8_gemv_kernel[grid](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            bitstreams,
            block_scales,
            row_scale.reshape(-1),
            row_offsets_arg,
            bias_arg,
            partial if partial is not None else output,
            m,
            n,
            blocks_per_row,
            bitstreams.numel(),
            bytes_per_block,
            step_bits,
            num_wide_steps,
            schedule.split_k,
            block_m=schedule.block_m,
            block_k=schedule.block_k,
            block_size=block_size,
            rows_per_warp=schedule.rows_per_warp,
            num_warps_cfg=schedule.num_warps,
            has_bias=False if is_splitk else has_bias,
            variable_rows=variable_rows,
            one_win=one_win,
            whole_blk=whole_blk,
            is_splitk=is_splitk,
            **launch_opts,
        )
        if partial is not None:
            trellis_gluon_w8a8_reduce_kernel[(triton.cdiv(n, REDUCE_BLOCK_N), m)](
                partial,
                input_scale,
                row_scale.reshape(-1),
                bias_arg,
                output,
                m,
                n,
                schedule.split_k,
                block_n=REDUCE_BLOCK_N,
                has_bias=has_bias,
                num_warps=4,
            )
    return True


def compile_w8a8_gemv(
    target: GPUTarget,
    *,
    schedule: NvidiaW8A8GemvSchedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV (and Split-K reducer) offline."""
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported SM80+ W8A8 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    is_splitk = schedule.split_k > 1
    has_bias = bias_dtype is not None
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    one_win = (not variable_rows) and is_one_win_layout(block_size, layout.bytes_per_block)
    whole_blk = (not variable_rows) and block_size == 256 and layout.bytes_per_block <= 128
    signature: dict[str, str] = {
        "x_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        **({"row_offsets_ptr": "*i32"} if variable_rows else {}),
        "bias_ptr": bias_ty,
        "out_ptr": "*i32" if is_splitk else out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if variable_rows else {"row_offsets_ptr": None}),
        "block_m": schedule.block_m,
        "block_k": schedule.block_k,
        "block_size": block_size,
        "rows_per_warp": schedule.rows_per_warp,
        "num_warps_cfg": schedule.num_warps,
        "has_bias": False if is_splitk else has_bias,
        "variable_rows": variable_rows,
        "one_win": one_win,
        "whole_blk": whole_blk,
        "is_splitk": is_splitk,
    }
    attrs = {
        (trellis_dp4a_w8a8_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    compile_opts: dict[str, int] = {"num_warps": schedule.num_warps}
    if schedule.maxnreg is not None and (is_splitk or not has_bias):
        compile_opts["maxnreg"] = schedule.maxnreg
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "gemv_w8a8": compile_fn(
            GluonASTSource(
                trellis_dp4a_w8a8_gemv_kernel,
                signature,
                attrs=attrs,
                constexprs=constexprs,
            ),
            target,
            compile_opts,
        )
    }
    if is_splitk:
        reduce_signature: dict[str, str] = {
            "partial_ptr": "*i32",
            "a_scale_ptr": "*fp32",
            "r_scale_ptr": "*fp32",
            "bias_ptr": bias_ty,
            "out_ptr": out_ty,
            "m": "i32",
            "n": "i32",
            "split_k": "i32",
        }
        compiled["gluon_w8a8_reduce"] = compile_fn(
            ASTSource(
                trellis_gluon_w8a8_reduce_kernel,
                reduce_signature,
                attrs={(i,): [["tt.divisibility", 16]] for i in range(5)},
                constexprs={"block_n": REDUCE_BLOCK_N, "has_bias": has_bias},
            ),
            target,
            {"num_warps": 4},
        )
    return compiled


__all__ = [
    "compile_w8a8_gemv",
    "launch_w8a8_gemv",
    "trellis_dp4a_w8a8_gemv_kernel",
]

"""NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` kernel and compiler for Trellis v4 linear."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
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
from piper_kernels.weights.trellis._nvidia.gluon_w8a8 import gluon_w8a8_tile_matmul

from .._policy import GluonW8A8Launch
from .policy import NvidiaGluonW8A8Schedule

REDUCE_BLOCK_N = 128
_GROUP_M = gl.constexpr(8)
_MMA_K = 32
_MMA_K_128 = 64


def _mma_k_for_schedule(schedule: NvidiaGluonW8A8Schedule) -> int:
    return _MMA_K_128 if schedule.block_m == 128 and schedule.block_k == 128 else _MMA_K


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
def trellis_gluon_w8a8_kernel(
    a_ptr,
    a_scale_ptr,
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
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr,
    variable_rows: gl.constexpr = False,
):
    """Decode uniform or variable-row Trellis v4 blocks via ``shfl.sync`` and run ``mma_v2``."""
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    if is_splitk:
        pid_k = gl.program_id(0)
        pid = gl.program_id(1)
    else:
        pid_k = 0
        pid = gl.program_id(0)
    num_pid_in_group = _GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * _GROUP_M
    group_size_m = gl.minimum(num_pid_m - first_pid_m, _GROUP_M)
    pid_in_group = pid - group_id * num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    m_start = pid_m * block_m
    tile_len = m - m_start
    if tile_len <= 0:
        return

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row
    out_ptr_slice = (
        out_ptr + pid_k.to(gl.int64) * (m.to(gl.int64) * n.to(gl.int64)) if is_splitk else out_ptr
    )

    gluon_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr_slice,
        row_offsets_ptr,
        None,
        pid_n,
        m_start,
        tile_len,
        n,
        blocks_per_row,
        bitstreams_bytes,
        bytes_per_block,
        step_bits,
        num_wide_steps,
        b_start,
        b_end,
        1,
        0,
        0,
        0,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        mma_k=mma_k,
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        has_bias=has_bias,
        write_raw_int32=is_splitk,
        variable_rows=variable_rows,
        gather_free=False,
        has_tail_bytes=False,
        has_align=False,
    )


@triton.jit
def trellis_gluon_w8a8_reduce_kernel(
    partial_ptr,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    split_k,
    block_n: tl.constexpr,
    has_bias: tl.constexpr,
):
    """Reduce ``int32`` Split-K partials and apply ``row_scaled * r_scale + bias`` FMA."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n
    acc = tl.zeros([block_n], dtype=tl.int32)
    stride_sk = m * n
    row_base = pid_m * n + offs_n
    for sk in range(split_k):
        acc += tl.load(partial_ptr + sk * stride_sk + row_base, mask=n_mask, other=0)
    a_sc = tl.load(a_scale_ptr + pid_m)
    r_sc = tl.load(r_scale_ptr + offs_n, mask=n_mask, other=0.0)
    row_scaled = acc.to(tl.float32) * a_sc
    if has_bias:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        out = tl.fma(row_scaled, r_sc, bias)
    else:
        out = row_scaled * r_sc
    tl.store(out_ptr + row_base, out.to(out_ptr.dtype.element_ty), mask=n_mask)


def launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias_arg: torch.Tensor,
    output: torch.Tensor,
    *,
    launch: GluonW8A8Launch,
    schedule: NvidiaGluonW8A8Schedule,
) -> bool:
    """Launch SM80+ Gluon SMEM W8A8 ``mma_v2`` when aligned; return False to fall back."""
    if (
        input_qdata.data_ptr() % 16 != 0
        or bitstreams.data_ptr() % 4 != 0
        or bitstreams.numel() < 4
        or bitstreams.numel() % 4 != 0
        or (not launch.variable_rows and launch.layout is None)
        or (launch.variable_rows and row_offsets is None)
    ):
        return False

    is_splitk = schedule.split_k > 1
    mma_k = _mma_k_for_schedule(schedule)
    grid: tuple[int, ...] = (
        (schedule.split_k, launch.m_tiles * launch.n_tiles)
        if is_splitk
        else (launch.m_tiles * launch.n_tiles,)
    )
    bytes_per_block = 0 if launch.layout is None else launch.layout.bytes_per_block
    step_bits = 0 if launch.layout is None else launch.layout.step_bits
    num_wide_steps = 0 if launch.layout is None else launch.layout.num_wide_steps

    with device_context(input_qdata.device):
        partial = (
            torch.empty(
                (schedule.split_k, launch.m, launch.n),
                device=input_qdata.device,
                dtype=torch.int32,
            )
            if is_splitk
            else None
        )
        trellis_gluon_w8a8_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets if launch.variable_rows else None,
            bias_arg,
            partial if partial is not None else output,
            launch.m,
            launch.n,
            launch.blocks_per_row,
            bitstreams.numel(),
            bytes_per_block,
            step_bits,
            num_wide_steps,
            schedule.split_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            mma_k=mma_k,
            warps_m=schedule.warps_m,
            warps_n=schedule.warps_n,
            block_size=launch.block_size,
            has_bias=False if is_splitk else launch.has_bias,
            is_splitk=is_splitk,
            variable_rows=launch.variable_rows,
            num_warps=schedule.num_warps,
        )
        if partial is not None:
            trellis_gluon_w8a8_reduce_kernel[(triton.cdiv(launch.n, REDUCE_BLOCK_N), launch.m)](
                partial,
                input_scale,
                scale,
                bias_arg,
                output,
                launch.m,
                launch.n,
                schedule.split_k,
                block_n=REDUCE_BLOCK_N,
                has_bias=launch.has_bias,
                num_warps=4,
            )
    return True


def compile_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaGluonW8A8Schedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile the SM80+ Gluon W8A8 kernel (and Split-K reducer if used) offline."""
    del layout
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    is_splitk = schedule.split_k > 1
    has_bias = bias_dtype is not None

    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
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
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "mma_k": _mma_k_for_schedule(schedule),
        "warps_m": schedule.warps_m,
        "warps_n": schedule.warps_n,
        "block_size": block_size,
        "has_bias": False if is_splitk else has_bias,
        "is_splitk": is_splitk,
        "variable_rows": variable_rows,
    }
    attrs = {
        (trellis_gluon_w8a8_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "gluon_w8a8": compile_fn(
            GluonASTSource(
                trellis_gluon_w8a8_kernel,
                signature,
                attrs=attrs,
                constexprs=constexprs,
            ),
            target,
            {"num_warps": schedule.num_warps},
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
        reduce_constexprs: dict[str, object] = {
            "block_n": REDUCE_BLOCK_N,
            "has_bias": has_bias,
        }
        compiled["gluon_w8a8_reduce"] = compile_fn(
            ASTSource(
                trellis_gluon_w8a8_reduce_kernel,
                reduce_signature,
                attrs={(i,): [["tt.divisibility", 16]] for i in range(5)},
                constexprs=reduce_constexprs,
            ),
            target,
            {"num_warps": 4},
        )
    return compiled


__all__ = [
    "REDUCE_BLOCK_N",
    "compile_gluon_w8a8",
    "launch_w8a8",
    "trellis_gluon_w8a8_kernel",
    "trellis_gluon_w8a8_reduce_kernel",
]

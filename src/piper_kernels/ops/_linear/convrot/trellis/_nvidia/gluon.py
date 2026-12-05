"""NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` kernel and compiler for Trellis v4 linear."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_launch_opts, gluon_w8a8_mma_k
from piper_kernels.weights.trellis._nvidia.gluon_w8a8 import gluon_w8a8_tile_matmul

from .._policy import GluonW8A8Launch
from .._splitk_reduce import launch_w8a8_splitk_reduce
from .policy import NvidiaGluonW8A8Schedule

_GROUP_M = gl.constexpr(8)


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bitstreams_bytes",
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
):
    """Decode variable-row Trellis v4 blocks via ``shfl.sync`` and run ``mma_v2``."""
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
        b_start,
        b_end,
        1,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        mma_k=mma_k,
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        has_bias=has_bias,
        write_raw_int32=is_splitk,
        gather_free=False,
    )


def launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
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
    ):
        return False

    is_splitk = schedule.split_k > 1
    mma_k = gluon_w8a8_mma_k(schedule.block_m, schedule.block_k)
    grid: tuple[int, ...] = (
        (schedule.split_k, launch.m_tiles * launch.n_tiles)
        if is_splitk
        else (launch.m_tiles * launch.n_tiles,)
    )
    launch_opts = gluon_w8a8_launch_opts(schedule.num_warps, schedule.maxnreg)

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
            row_offsets,
            bias_arg,
            partial if partial is not None else output,
            launch.m,
            launch.n,
            launch.blocks_per_row,
            bitstreams.numel(),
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
            **launch_opts,
        )
        if partial is not None:
            launch_w8a8_splitk_reduce(
                partial,
                input_scale,
                scale,
                bias_arg if launch.has_bias else None,
                output,
                m=launch.m,
                n=launch.n,
                split_k=schedule.split_k,
                explicit_bias_fma=True,
            )
    return True


def compile_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaGluonW8A8Schedule,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon W8A8 kernel offline for ``target``."""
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
        "row_offsets_ptr": "*i32",
        "bias_ptr": bias_ty,
        "out_ptr": "*i32" if is_splitk else out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "mma_k": gluon_w8a8_mma_k(schedule.block_m, schedule.block_k),
        "warps_m": schedule.warps_m,
        "warps_n": schedule.warps_n,
        "block_size": block_size,
        "has_bias": False if is_splitk else has_bias,
        "is_splitk": is_splitk,
    }
    attrs = {
        (trellis_gluon_w8a8_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(
            trellis_gluon_w8a8_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        gluon_w8a8_launch_opts(schedule.num_warps, schedule.maxnreg),
    )


__all__ = [
    "compile_gluon_w8a8",
    "launch_w8a8",
    "trellis_gluon_w8a8_kernel",
]

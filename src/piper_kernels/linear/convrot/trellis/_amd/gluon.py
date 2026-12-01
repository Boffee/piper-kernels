"""RDNA4 Gluon LDS W8A8 WMMA kernel, Split-K orchestration, and offline compiler."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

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
from piper_kernels._triton.targets import AcceleratorTarget, rdna4_int8_accumulator_seed
from piper_kernels.linear.convrot.int8.triton import (
    INT8_SPLITK_REDUCE_BLOCK_N,
    int8_splitk_reduce_kernel,
)
from piper_kernels.trellis._amd.isa import gluon_w8a8_compiler_options, gluon_w8a8_tile_matmul
from piper_kernels.trellis._layout import TrellisLayout

from .._policy import GluonW8A8Launch
from .policy import Rdna4GluonW8A8Schedule


def _gluon_split_reduction(
    in_features: int,
    blocks_per_row: int,
    block_size: int,
    split_k: int,
) -> int:
    if split_k <= 1:
        return in_features
    blks_per_split = triton.cdiv(blocks_per_row, split_k)
    return min(in_features, blks_per_split * block_size)


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "full_words",
        "blk_per_split",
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
    bytes_per_block,
    step_bits,
    num_wide_steps,
    full_words,
    blk_per_split,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    needs_w2: gl.constexpr,
    accumulator_seed: gl.constexpr,
    variable_rows: gl.constexpr = False,
    write_raw_int32: gl.constexpr = False,
    group_m: gl.constexpr = 0,
    b_threads_m: gl.constexpr = 2,
    decode_pos: gl.constexpr = 0,
    evict_b: gl.constexpr = False,
):
    """Decode uniform or variable-row Trellis blocks into LDS and accumulate INT8 WMMAs."""
    if group_m > 0 and not write_raw_int32:
        pid = gl.program_id(0)
        num_pid_m = (m + block_m - 1) // block_m
        num_pid_n = (n + block_n - 1) // block_n
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        actual_group_m = gl.minimum(num_pid_m - first_pid_m, group_m)
        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + pid_in_group % actual_group_m
        pid_n = pid_in_group // actual_group_m
    else:
        pid_n = gl.program_id(0)
        pid_m = gl.program_id(1)
    m_start = pid_m * block_m
    if write_raw_int32:
        pid_k = gl.program_id(2)
        blk_start = pid_k * blk_per_split
        blk_end = gl.minimum(blk_start + blk_per_split, blocks_per_row)
        slice_out_ptr = out_ptr + pid_k.to(gl.int64) * m.to(gl.int64) * n.to(gl.int64)
    else:
        blk_start = 0
        blk_end = blocks_per_row
        slice_out_ptr = out_ptr
    gluon_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        slice_out_ptr,
        row_offsets_ptr,
        pid_n,
        m_start,
        m - m_start,
        n,
        blocks_per_row,
        bytes_per_block,
        step_bits,
        num_wide_steps,
        full_words,
        blk_start,
        blk_end,
        slice_out_ptr,
        1,
        0,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        has_bias=has_bias,
        needs_w2=needs_w2,
        accumulator_seed=accumulator_seed,
        variable_rows=variable_rows,
        write_raw_int32=write_raw_int32,
        gather_free=False,
        b_threads_m=b_threads_m,
        decode_pos=decode_pos,
        evict_b=evict_b,
    )


def launch_w8a8(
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
    schedule: Rdna4GluonW8A8Schedule,
    target: AcceleratorTarget,
) -> bool:
    """Launch the RDNA4 Gluon LDS W8A8 WMMA kernel when aligned; return False for fallback."""
    if (
        bitstreams.data_ptr() % 4 != 0
        or bitstreams.numel() % 4 != 0
        or input_qdata.data_ptr() % 16 != 0
    ):
        return False

    write_raw_int32 = schedule.split_k > 1
    blk_per_split = triton.cdiv(launch.blocks_per_row, schedule.split_k)
    split_reduction = _gluon_split_reduction(
        launch.k, launch.blocks_per_row, launch.block_size, schedule.split_k
    )
    accumulator_seed = rdna4_int8_accumulator_seed(
        target, split_reduction, launch.m_tiles * launch.n_tiles * schedule.split_k
    )
    compiler_options = gluon_w8a8_compiler_options()

    with device_context(input_qdata.device):
        if write_raw_int32:
            partial = torch.empty(
                (schedule.split_k, launch.m, launch.n),
                device=input_qdata.device,
                dtype=torch.int32,
            )
            kernel_out = partial
            kernel_bias = partial
            grid: tuple[int, ...] = (launch.n_tiles, launch.m_tiles, schedule.split_k)
        else:
            partial = None
            kernel_out = output
            kernel_bias = bias if bias is not None else output
            grid = (
                (launch.m_tiles * launch.n_tiles,)
                if schedule.group_m > 0
                else (launch.n_tiles, launch.m_tiles)
            )

        trellis_gluon_w8a8_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            kernel_bias,
            kernel_out,
            launch.m,
            launch.n,
            launch.blocks_per_row,
            launch.bytes_per_block,
            launch.step_bits,
            launch.num_wide_steps,
            bitstreams.numel() >> 2,
            blk_per_split,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            warps_m=schedule.warps_m,
            num_warps_cfg=schedule.num_warps,
            block_size=launch.block_size,
            has_bias=(not write_raw_int32) and launch.has_bias,
            needs_w2=launch.needs_w2,
            accumulator_seed=accumulator_seed,
            variable_rows=launch.variable_rows,
            write_raw_int32=write_raw_int32,
            group_m=schedule.group_m,
            b_threads_m=schedule.b_threads_m,
            decode_pos=schedule.decode_pos,
            evict_b=schedule.evict_b,
            **compiler_options,
            num_warps=schedule.num_warps,
        )
        if partial is not None:
            reduce_tiles = triton.cdiv(launch.n, INT8_SPLITK_REDUCE_BLOCK_N)
            int8_splitk_reduce_kernel[(reduce_tiles, launch.m)](
                partial,
                input_scale,
                scale,
                bias if bias is not None else output,
                scale,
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


def compile_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: Rdna4GluonW8A8Schedule,
    out_features: int,
    input_features: int,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    rows: int,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 WMMA kernel offline for ``target``."""
    write_raw_int32 = schedule.split_k > 1
    out_ty = "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = (
        "*i32"
        if write_raw_int32
        else (out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype])
    )
    needs_w2 = True if variable_rows else (layout.block_bits > 5 * layout.block_size)
    accel = AcceleratorTarget.from_compiler_target(target)
    blocks_per_row = input_features // block_size
    output_tiles = (
        triton.cdiv(rows, schedule.block_m)
        * triton.cdiv(out_features, schedule.block_n)
        * schedule.split_k
    )
    split_reduction = _gluon_split_reduction(
        input_features, blocks_per_row, block_size, schedule.split_k
    )
    accumulator_seed = rdna4_int8_accumulator_seed(accel, split_reduction, output_tiles)
    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        **({"row_offsets_ptr": "*i32"} if variable_rows else {}),
        "bias_ptr": bias_ty,
        "out_ptr": out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "full_words": "i32",
        "blk_per_split": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if variable_rows else {"row_offsets_ptr": None}),
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "warps_m": schedule.warps_m,
        "num_warps_cfg": schedule.num_warps,
        "block_size": block_size,
        "has_bias": False if write_raw_int32 else (bias_dtype is not None),
        "needs_w2": needs_w2,
        "accumulator_seed": accumulator_seed,
        "variable_rows": variable_rows,
        "write_raw_int32": write_raw_int32,
        "group_m": schedule.group_m,
        "b_threads_m": schedule.b_threads_m,
        "decode_pos": schedule.decode_pos,
        "evict_b": schedule.evict_b,
    }
    attrs = {
        (trellis_gluon_w8a8_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    options: dict[str, object] = {
        "num_warps": schedule.num_warps,
        **gluon_w8a8_compiler_options(),
    }
    return compile_fn(
        GluonASTSource(
            trellis_gluon_w8a8_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        options,
    )


def compile_gluon_w8a8_reduce(
    target: GPUTarget,
    *,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the deterministic INT32 Split-K reduction kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    return compile_fn(
        ASTSource(
            int8_splitk_reduce_kernel,
            {
                "partial_ptr": "*i32",
                "input_scale_ptr": "*fp32",
                "weight_scale_ptr": "*fp32",
                "bias_ptr": bias_ty,
                "second_scale_ptr": "*fp32",
                "second_bias_ptr": out_ty,
                "output_ptr": out_ty,
                "m": "i32",
                "n": "i32",
                "split_k": "i32",
                "output_row_stride": "i32",
            },
            constexprs={
                "block_n": INT8_SPLITK_REDUCE_BLOCK_N,
                "has_bias": bias_dtype is not None,
                "paired": False,
                "second_has_bias": False,
                "explicit_bias_fma": False,
            },
        ),
        target,
        {"num_warps": 4},
    )


__all__ = [
    "compile_gluon_w8a8",
    "compile_gluon_w8a8_reduce",
    "launch_w8a8",
    "trellis_gluon_w8a8_kernel",
]

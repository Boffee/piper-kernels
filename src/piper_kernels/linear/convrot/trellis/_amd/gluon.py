"""RDNA4 1-stage Gluon LDS W8A8 WMMA kernel and offline compiler for ConvRot Trellis linear."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, rdna4_int8_accumulator_seed
from piper_kernels.trellis._amd.isa import gluon_w8a8_tile_matmul
from piper_kernels.trellis._layout import TrellisLayout

from .policy import Rdna4GluonW8A8Schedule, select_gluon_w8a8_schedule


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "k",
        "blocks_per_row",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "full_words",
    ]
)
def trellis_gluon_w8a8_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    k,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    full_words,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    needs_w2: gl.constexpr,
    accumulator_seed: gl.constexpr,
):
    """Decode Trellis blocks on the fly into 1-stage LDS and accumulate INT8 WMMAs."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    m_start = pid_m * block_m
    gluon_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        pid_n,
        m_start,
        m - m_start,
        n,
        k,
        blocks_per_row,
        bytes_per_block,
        step_bits,
        num_wide_steps,
        full_words,
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        has_bias=has_bias,
        needs_w2=needs_w2,
        accumulator_seed=accumulator_seed,
    )


def try_launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_widths: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Launch the RDNA4 Gluon LDS W8A8 WMMA kernel when eligible; return False for fallback."""
    if (
        row_widths is not None
        or bitstreams.ndim != 3
        or input_qdata.ndim != 2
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
        or bitstreams.data_ptr() % 4 != 0
        or input_qdata.data_ptr() % 8 != 0
    ):
        return False

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    if (
        bitstreams.shape[:2] != (n, blocks_per_row)
        or output.shape != (m, n)
        or input_scale.numel() != m
        or scale.numel() != n
        or (bias is not None and (bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()))
    ):
        return False

    bytes_per_block = bitstreams.shape[2]
    schedule = select_gluon_w8a8_schedule(
        target,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        variable_rows=False,
    )
    if schedule is None:
        return False

    layout = TrellisLayout.from_storage(block_size, bytes_per_block)
    needs_w2 = layout.block_bits > 5 * layout.block_size
    m_tiles = triton.cdiv(m, schedule.block_m)
    n_tiles = triton.cdiv(n, schedule.block_n)
    accumulator_seed = rdna4_int8_accumulator_seed(target, k, m_tiles * n_tiles)

    with device_context(input_qdata.device):
        trellis_gluon_w8a8_kernel[(n_tiles, m_tiles)](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            bias if bias is not None else output,
            output,
            m,
            n,
            k,
            blocks_per_row,
            layout.bytes_per_block,
            layout.step_bits,
            layout.num_wide_steps,
            bitstreams.numel() >> 2,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            warps_m=schedule.warps_m,
            num_warps_cfg=schedule.num_warps,
            block_size=block_size,
            has_bias=bias is not None,
            needs_w2=needs_w2,
            accumulator_seed=accumulator_seed,
            **lds_only_fence_options(True),
            num_warps=schedule.num_warps,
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
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 WMMA kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    needs_w2 = layout.block_bits > 5 * layout.block_size
    accel = AcceleratorTarget.from_compiler_target(target)
    output_tiles = triton.cdiv(rows, schedule.block_m) * triton.cdiv(out_features, schedule.block_n)
    accumulator_seed = rdna4_int8_accumulator_seed(accel, input_features, output_tiles)
    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "out_ptr": out_ty,
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "blocks_per_row": "i32",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "full_words": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "warps_m": schedule.warps_m,
        "num_warps_cfg": schedule.num_warps,
        "block_size": block_size,
        "has_bias": bias_dtype is not None,
        "needs_w2": needs_w2,
        "accumulator_seed": accumulator_seed,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(7)}
    options: dict[str, object] = {"num_warps": schedule.num_warps, **lds_only_fence_options(True)}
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


__all__ = [
    "compile_gluon_w8a8",
    "trellis_gluon_w8a8_kernel",
    "try_launch_w8a8",
]

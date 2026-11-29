"""RDNA4 1-stage Gluon LDS W8A8 WMMA grouped kernel and compiler for ConvRot Trellis MoE."""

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

from .._routing_triton import PrefillBuckets
from .policy import Rdna4MoeGluonW8A8Schedule


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "in_features",
        "blocks_per_row",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "slot_words",
    ]
)
def trellis_moe_gluon_w8a8_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    out_ptr,
    out_features,
    in_features,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    slot_words,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    needs_w2: gl.constexpr,
    accumulator_seed: gl.constexpr,
):
    """Decode uniform MoE Trellis blocks into 1-stage LDS and accumulate INT8 WMMAs."""
    pid_n = gl.program_id(0)
    pid_tile = gl.program_id(1)
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    tile_len = gl.where(slot >= 0, gl.load(tile_m_len_ptr + pid_tile), 0)
    m_start = gl.load(tile_m_start_ptr + pid_tile)
    slot_rows = gl.maximum(slot, 0) * out_features.to(gl.int64)
    row_words = blocks_per_row * (bytes_per_block >> 2)
    slot_bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32)) + slot_rows * row_words.to(gl.int64)
    slot_bscale_ptr = b_scale_ptr + slot_rows * blocks_per_row.to(gl.int64)
    slot_rscale_ptr = r_scale_ptr + slot_rows
    gluon_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        slot_bs_u32_ptr,
        slot_bscale_ptr,
        slot_rscale_ptr,
        None,
        out_ptr,
        pid_n,
        m_start,
        tile_len,
        out_features,
        in_features,
        blocks_per_row,
        bytes_per_block,
        step_bits,
        num_wide_steps,
        slot_words,
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        has_bias=False,
        needs_w2=needs_w2,
        accumulator_seed=accumulator_seed,
    )


def launch_moe_gluon_w8a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    buckets: PrefillBuckets,
    output: torch.Tensor,
    *,
    block_size: int,
    schedule: Rdna4MoeGluonW8A8Schedule,
    accumulator_seed: int,
) -> None:
    """Launch RDNA4 Gluon LDS W8A8 grouped WMMA kernel for ``schedule``."""
    _num_pairs, in_features = x_q.shape
    _num_slots, out_features, blocks_per_row = block_scales.shape
    layout = TrellisLayout.from_storage(block_size, qdata.shape[3])
    needs_w2 = layout.block_bits > 5 * layout.block_size
    slot_words = out_features * blocks_per_row * (layout.bytes_per_block >> 2)
    n_tiles = triton.cdiv(out_features, schedule.block_n)

    with device_context(x_q.device):
        trellis_moe_gluon_w8a8_kernel[(n_tiles, buckets.max_tiles)](
            x_q,
            x_scale,
            qdata,
            block_scales,
            row_scale,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            output,
            out_features,
            in_features,
            blocks_per_row,
            layout.bytes_per_block,
            layout.step_bits,
            layout.num_wide_steps,
            slot_words,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            warps_m=schedule.warps_m,
            num_warps_cfg=schedule.num_warps,
            block_size=block_size,
            needs_w2=needs_w2,
            accumulator_seed=accumulator_seed,
            **lds_only_fence_options(True),
            num_warps=schedule.num_warps,
        )


def compile_moe_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: Rdna4MoeGluonW8A8Schedule,
    out_features: int,
    input_features: int,
    block_size: int,
    layout: TrellisLayout,
    out_dtype: torch.dtype,
    expected_tiles: int,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 MoE grouped WMMA kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[out_dtype]
    needs_w2 = layout.block_bits > 5 * layout.block_size
    accel = AcceleratorTarget.from_compiler_target(target)
    output_tiles = expected_tiles * triton.cdiv(out_features, schedule.block_n)
    accumulator_seed = rdna4_int8_accumulator_seed(accel, input_features, output_tiles)
    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "tile_slots_ptr": "*i32",
        "tile_m_start_ptr": "*i32",
        "tile_m_len_ptr": "*i32",
        "out_ptr": out_ty,
        "out_features": "i32",
        "in_features": "i32",
        "blocks_per_row": "i32",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "slot_words": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "warps_m": schedule.warps_m,
        "num_warps_cfg": schedule.num_warps,
        "block_size": block_size,
        "needs_w2": needs_w2,
        "accumulator_seed": accumulator_seed,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(9)}
    options: dict[str, object] = {"num_warps": schedule.num_warps, **lds_only_fence_options(True)}
    return compile_fn(
        GluonASTSource(
            trellis_moe_gluon_w8a8_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        options,
    )


__all__ = [
    "compile_moe_gluon_w8a8",
    "launch_moe_gluon_w8a8",
    "trellis_moe_gluon_w8a8_kernel",
]

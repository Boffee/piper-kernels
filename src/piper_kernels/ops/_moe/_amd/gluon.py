"""RDNA4 Gluon LDS W8A8 WMMA grouped kernel and compiler for ConvRot Trellis MoE."""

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

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, rdna4_int8_accumulator_seed
from piper_kernels.weights.trellis._amd.isa import (
    gluon_w8a8_compiler_options,
    gluon_w8a8_tile_matmul,
)
from piper_kernels.weights.trellis._layout import TrellisLayout

from .. import _ops
from .._routing_triton import PrefillBuckets
from .policy import Rdna4MoeGluonW8A8Schedule


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "blocks_per_row",
        "qdata_slot_stride",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "slot_bytes",
        "total_words",
        "top_k",
    ]
)
def trellis_moe_gluon_w8a8_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    out_ptr,
    compact_to_pair_ptr,
    out_features,
    blocks_per_row,
    qdata_slot_stride,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    slot_bytes,
    total_words,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    accumulator_seed: gl.constexpr,
    variable_rows: gl.constexpr = False,
    has_slot_offsets: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    b_threads_m: gl.constexpr = 2,
    decode_pos: gl.constexpr = 0,
    evict_b: gl.constexpr = False,
):
    """Decode uniform or variable-row MoE Trellis blocks into LDS and accumulate INT8 WMMAs."""
    pid_n = gl.program_id(0)
    pid_tile = gl.program_id(1)
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    tile_len = gl.where(slot >= 0, gl.load(tile_m_len_ptr + pid_tile), 0)
    if tile_len <= 0:
        return
    m_start = gl.load(tile_m_start_ptr + pid_tile)
    safe_slot = gl.maximum(slot, 0)
    if variable_rows:
        if has_slot_offsets:
            raw_slot_base = gl.load(slot_offsets_ptr + safe_slot).to(gl.int64)
            valid_slot = raw_slot_base >= 0
            slot_base_bytes = gl.where(valid_slot, raw_slot_base, 0)
            slot_align_bits = ((slot_base_bytes & 3) << 3).to(gl.int32)
            slot_bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32)) + (slot_base_bytes >> 2)
            max_words = gl.maximum(total_words.to(gl.int64) - (slot_base_bytes >> 2), 1).to(
                gl.int32
            )
            blk_end = gl.where(valid_slot, blocks_per_row, 0)
        else:
            slot_base_bytes = safe_slot * qdata_slot_stride
            slot_align_bits = 0
            slot_bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32)) + (slot_base_bytes >> 2)
            max_words = gl.maximum(slot_bytes >> 2, 1)
            blk_end = blocks_per_row
        slot_roff_ptr = row_offsets_ptr + safe_slot * roff_slot_stride
    else:
        row_words = blocks_per_row * (bytes_per_block >> 2)
        slot_bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32)) + (
            (safe_slot * qdata_slot_stride) >> 2
        )
        slot_roff_ptr = None
        slot_align_bits = 0
        max_words = out_features * row_words
        blk_end = blocks_per_row
    slot_bscale_ptr = b_scale_ptr + safe_slot * bscale_slot_stride
    slot_rscale_ptr = r_scale_ptr + safe_slot * rscale_slot_stride
    gluon_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        slot_bs_u32_ptr,
        slot_bscale_ptr,
        slot_rscale_ptr,
        None,
        out_ptr,
        slot_roff_ptr,
        pid_n,
        m_start,
        tile_len,
        out_features,
        blocks_per_row,
        bytes_per_block,
        step_bits,
        num_wide_steps,
        max_words,
        0,
        blk_end,
        compact_to_pair_ptr,
        top_k,
        slot_align_bits,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        has_bias=False,
        accumulator_seed=accumulator_seed,
        variable_rows=variable_rows,
        has_align=has_slot_offsets,
        write_raw_int32=False,
        gather_free=gather_free,
        b_threads_m=b_threads_m,
        decode_pos=decode_pos,
        evict_b=evict_b,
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
    row_offsets: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    """Launch RDNA4 Gluon LDS W8A8 grouped WMMA kernel for ``schedule``."""
    _num_slots, out_features, blocks_per_row = block_scales.shape
    variable_rows = row_offsets is not None
    has_slot_offsets = variable_rows and slot_offsets is not None
    if variable_rows:
        assert row_offsets is not None
        bytes_per_block = step_bits = num_wide_steps = 0
        slot_bytes = 0 if has_slot_offsets else qdata.shape[1]
        roff_slot_stride = row_offsets.stride(0)
    else:
        layout = TrellisLayout.from_storage(block_size, qdata.shape[3])
        bytes_per_block = layout.bytes_per_block
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        slot_bytes = 0
        roff_slot_stride = 0
    qdata_slot_stride = 0 if has_slot_offsets else qdata.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    total_words = _ops._slot_backing_numel(qdata) >> 2
    n_tiles = triton.cdiv(out_features, schedule.block_n)

    with device_context(x_q.device):
        trellis_moe_gluon_w8a8_kernel[(n_tiles, buckets.max_tiles)](
            x_q,
            x_scale,
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets if has_slot_offsets else None,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            output,
            buckets.compact_to_pair,
            out_features,
            blocks_per_row,
            qdata_slot_stride,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            bytes_per_block,
            step_bits,
            num_wide_steps,
            slot_bytes,
            total_words,
            top_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            warps_m=schedule.warps_m,
            num_warps_cfg=schedule.num_warps,
            block_size=block_size,
            accumulator_seed=accumulator_seed,
            variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets,
            gather_free=gather_free,
            b_threads_m=schedule.b_threads_m,
            decode_pos=schedule.decode_pos,
            evict_b=schedule.evict_b,
            **gluon_w8a8_compiler_options(),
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
    variable_rows: bool = False,
    has_slot_offsets: bool = False,
    gather_free: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 MoE grouped WMMA kernel offline for ``target``."""
    del layout
    out_ty = TRITON_FLOAT_POINTER_TYPES[out_dtype]
    accel = AcceleratorTarget.from_compiler_target(target)
    output_tiles = expected_tiles * triton.cdiv(out_features, schedule.block_n)
    accumulator_seed = rdna4_int8_accumulator_seed(accel, input_features, output_tiles)
    eff_slot_offsets = variable_rows and has_slot_offsets
    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        **({"row_offsets_ptr": "*i32"} if variable_rows else {}),
        **({"slot_offsets_ptr": "*i64"} if eff_slot_offsets else {}),
        "tile_slots_ptr": "*i32",
        "tile_m_start_ptr": "*i32",
        "tile_m_len_ptr": "*i32",
        "out_ptr": out_ty,
        "compact_to_pair_ptr": "*i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "qdata_slot_stride": "i64",
        "bscale_slot_stride": "i64",
        "rscale_slot_stride": "i64",
        "roff_slot_stride": "i64",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "slot_bytes": "i32",
        "total_words": "i64",
        "top_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if variable_rows else {"row_offsets_ptr": None}),
        **({} if eff_slot_offsets else {"slot_offsets_ptr": None}),
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "warps_m": schedule.warps_m,
        "num_warps_cfg": schedule.num_warps,
        "block_size": block_size,
        "accumulator_seed": accumulator_seed,
        "variable_rows": variable_rows,
        "has_slot_offsets": eff_slot_offsets,
        "gather_free": gather_free,
        "b_threads_m": schedule.b_threads_m,
        "decode_pos": schedule.decode_pos,
        "evict_b": schedule.evict_b,
    }
    attrs = {
        (trellis_moe_gluon_w8a8_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    options: dict[str, object] = {
        "num_warps": schedule.num_warps,
        **gluon_w8a8_compiler_options(),
    }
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

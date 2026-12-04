"""NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` grouped MoE kernel and offline compiler (Trellis v4)."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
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
from piper_kernels.weights.trellis._nvidia.gluon_w8a8 import gluon_w8a8_tile_matmul

from .._routing_triton import PrefillBuckets
from .policy import NvidiaMoeGluonW8A8Schedule

_MMA_K = 32
_MMA_K_128 = 64


def _mma_k_for_schedule(schedule: NvidiaMoeGluonW8A8Schedule) -> int:
    return _MMA_K_128 if schedule.block_m == 128 and schedule.block_k == 128 else _MMA_K


@gluon.jit(
    do_not_specialize=[
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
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
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    gather_free: gl.constexpr = False,
):
    """Decode variable-row Trellis v4 MoE blocks into SMEM and run SM80+ ``mma_v2``."""
    pid_n = gl.program_id(0)
    pid_tile = gl.program_id(1)
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    tile_len = gl.where(slot >= 0, gl.load(tile_m_len_ptr + pid_tile), 0)
    if tile_len <= 0:
        return
    m_start = gl.load(tile_m_start_ptr + pid_tile)
    safe_slot = gl.maximum(slot, 0)
    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))

    raw_slot_base = gl.load(slot_offsets_ptr + safe_slot).to(gl.int64)
    valid_slot = (
        (raw_slot_base >= 0) & (raw_slot_base < bitstreams_bytes) & ((raw_slot_base & 3) == 0)
    )
    slot_base_bytes = gl.where(valid_slot, raw_slot_base, 0)
    slot_avail_bytes = gl.where(valid_slot, bitstreams_bytes - slot_base_bytes, 0)
    blk_end = gl.where(valid_slot, blocks_per_row, 0)
    slot_bs_u32_ptr = bs_u32_ptr + (slot_base_bytes >> 2)
    slot_roff_ptr = row_offsets_ptr + safe_slot * roff_slot_stride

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
        compact_to_pair_ptr,
        pid_n,
        m_start,
        tile_len,
        out_features,
        blocks_per_row,
        slot_avail_bytes,
        0,
        blk_end,
        top_k,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        mma_k=mma_k,
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        has_bias=False,
        write_raw_int32=False,
        gather_free=gather_free,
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
    schedule: NvidiaMoeGluonW8A8Schedule,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    """Launch SM80+ Gluon SMEM W8A8 grouped ``mma_v2`` MoE kernel for ``schedule``."""
    _num_slots, out_features, blocks_per_row = block_scales.shape
    roff_slot_stride = row_offsets.stride(0)
    bscale_slot_stride = block_scales.stride(0)
    rscale_slot_stride = row_scale.stride(0)
    bitstreams_bytes = qdata.numel()
    n_tiles = triton.cdiv(out_features, schedule.block_n)
    mma_k = _mma_k_for_schedule(schedule)

    with device_context(x_q.device):
        trellis_moe_gluon_w8a8_kernel[(n_tiles, buckets.max_tiles)](
            x_q,
            x_scale,
            qdata,
            block_scales,
            row_scale,
            row_offsets,
            slot_offsets,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            output,
            buckets.compact_to_pair if gather_free else None,
            out_features,
            blocks_per_row,
            bitstreams_bytes,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            top_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            mma_k=mma_k,
            warps_m=schedule.warps_m,
            warps_n=schedule.warps_n,
            block_size=block_size,
            gather_free=gather_free,
            num_warps=schedule.num_warps,
        )


def compile_moe_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaMoeGluonW8A8Schedule,
    block_size: int,
    out_dtype: torch.dtype,
    gather_free: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon SMEM W8A8 MoE grouped ``mma_v2`` kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[out_dtype]
    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "row_offsets_ptr": "*i32",
        "slot_offsets_ptr": "*i64",
        "tile_slots_ptr": "*i32",
        "tile_m_start_ptr": "*i32",
        "tile_m_len_ptr": "*i32",
        "out_ptr": out_ty,
        **({"compact_to_pair_ptr": "*i32"} if gather_free else {}),
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "bscale_slot_stride": "i64",
        "rscale_slot_stride": "i64",
        "roff_slot_stride": "i64",
        "top_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if gather_free else {"compact_to_pair_ptr": None}),
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "mma_k": _mma_k_for_schedule(schedule),
        "warps_m": schedule.warps_m,
        "warps_n": schedule.warps_n,
        "block_size": block_size,
        "gather_free": gather_free,
    }
    attrs = {
        (trellis_moe_gluon_w8a8_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(
            trellis_moe_gluon_w8a8_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_moe_gluon_w8a8",
    "launch_moe_gluon_w8a8",
    "trellis_moe_gluon_w8a8_kernel",
]

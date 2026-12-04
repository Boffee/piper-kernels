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
from piper_kernels.weights.trellis._layout import TrellisLayout
from piper_kernels.weights.trellis._nvidia.gluon_w8a8 import gluon_w8a8_tile_matmul
from piper_kernels.weights.trellis._nvidia.isa import gluon_load_tail_word

from .. import _ops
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
        "qdata_slot_stride",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "slot_bytes",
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
    qdata_slot_stride,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    slot_bytes,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    variable_rows: gl.constexpr = False,
    has_slot_offsets: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    has_tail_bytes: gl.constexpr = False,
):
    """Decode uniform or variable-row Trellis v4 MoE blocks into SMEM and run SM80+ ``mma_v2``."""
    pid_n = gl.program_id(0)
    pid_tile = gl.program_id(1)
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    tile_len = gl.where(slot >= 0, gl.load(tile_m_len_ptr + pid_tile), 0)
    if tile_len <= 0:
        return
    m_start = gl.load(tile_m_start_ptr + pid_tile)
    safe_slot = gl.maximum(slot, 0)
    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))

    if variable_rows:
        if has_slot_offsets:
            raw_slot_base = gl.load(slot_offsets_ptr + safe_slot).to(gl.int64)
            valid_slot = (raw_slot_base >= 0) & (raw_slot_base < bitstreams_bytes)
            slot_base_bytes = gl.where(valid_slot, raw_slot_base, 0)
            slot_avail_bytes = gl.where(valid_slot, bitstreams_bytes - slot_base_bytes, 0)
            blk_end = gl.where(valid_slot, blocks_per_row, 0)
        else:
            raw_slot_base = safe_slot * qdata_slot_stride
            valid_slot = (raw_slot_base >= 0) & (raw_slot_base < bitstreams_bytes)
            slot_base_bytes = gl.where(valid_slot, raw_slot_base, 0)
            slot_avail_bytes = gl.where(
                valid_slot,
                gl.minimum(slot_bytes.to(gl.int64), bitstreams_bytes - slot_base_bytes),
                0,
            )
            blk_end = gl.where(valid_slot, blocks_per_row, 0)
        slot_word_base = slot_base_bytes >> 2
        bit_align = ((slot_base_bytes & 3).to(gl.int32)) << 3
        slot_bs_u32_ptr = bs_u32_ptr + slot_word_base
        if has_tail_bytes or has_slot_offsets:
            full_words = bitstreams_bytes >> 2
            rem_full_words = gl.minimum(full_words - slot_word_base, 0x7FFFFFFF).to(gl.int32)
            tail_word = gluon_load_tail_word(bs_ptr, full_words, bitstreams_bytes)
        else:
            rem_full_words = 0
            tail_word = 0
        slot_roff_ptr = row_offsets_ptr + safe_slot * roff_slot_stride
    else:
        slot_bs_u32_ptr = bs_u32_ptr + ((safe_slot * qdata_slot_stride) >> 2)
        slot_roff_ptr = None
        slot_avail_bytes = bitstreams_bytes
        bit_align = 0
        rem_full_words = 0
        tail_word = 0
        blk_end = blocks_per_row

    slot_bscale_ptr = b_scale_ptr + safe_slot * bscale_slot_stride
    slot_rscale_ptr = r_scale_ptr + safe_slot * rscale_slot_stride
    has_align: gl.constexpr = variable_rows and (has_slot_offsets or has_tail_bytes)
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
        bytes_per_block,
        step_bits,
        num_wide_steps,
        0,
        blk_end,
        top_k,
        bit_align,
        rem_full_words,
        tail_word,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        mma_k=mma_k,
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        has_bias=False,
        write_raw_int32=False,
        variable_rows=variable_rows,
        gather_free=gather_free,
        has_tail_bytes=has_tail_bytes,
        has_align=has_align,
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
    row_offsets: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    """Launch SM80+ Gluon SMEM W8A8 grouped ``mma_v2`` MoE kernel for ``schedule``."""
    num_slots, out_features, blocks_per_row = block_scales.shape
    variable_rows = row_offsets is not None
    has_slot_offsets = variable_rows and slot_offsets is not None
    per_slot_2d = variable_rows and not has_slot_offsets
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
    bitstreams_bytes = _ops._slot_backing_numel(qdata)
    has_tail_bytes = (
        (bitstreams_bytes < 4)
        or (bitstreams_bytes % 4 != 0)
        or (
            per_slot_2d
            and (
                qdata.shape[1] % 4 != 0
                or qdata.shape[1] < 4
                or (num_slots > 1 and qdata_slot_stride % 4 != 0)
            )
        )
    )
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
            slot_offsets if has_slot_offsets else None,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            output,
            buckets.compact_to_pair if gather_free else None,
            out_features,
            blocks_per_row,
            bitstreams_bytes,
            qdata_slot_stride,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            bytes_per_block,
            step_bits,
            num_wide_steps,
            slot_bytes,
            top_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            mma_k=mma_k,
            warps_m=schedule.warps_m,
            warps_n=schedule.warps_n,
            block_size=block_size,
            variable_rows=variable_rows,
            has_slot_offsets=has_slot_offsets,
            gather_free=gather_free,
            has_tail_bytes=has_tail_bytes,
            num_warps=schedule.num_warps,
        )


def compile_moe_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaMoeGluonW8A8Schedule,
    block_size: int,
    layout: TrellisLayout,
    out_dtype: torch.dtype,
    variable_rows: bool = False,
    has_slot_offsets: bool = False,
    gather_free: bool = False,
    has_tail_bytes: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon SMEM W8A8 MoE grouped ``mma_v2`` kernel offline for ``target``."""
    del layout
    out_ty = TRITON_FLOAT_POINTER_TYPES[out_dtype]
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
        **({"compact_to_pair_ptr": "*i32"} if gather_free else {}),
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "qdata_slot_stride": "i64",
        "bscale_slot_stride": "i64",
        "rscale_slot_stride": "i64",
        "roff_slot_stride": "i64",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "slot_bytes": "i64",
        "top_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if variable_rows else {"row_offsets_ptr": None}),
        **({} if eff_slot_offsets else {"slot_offsets_ptr": None}),
        **({} if gather_free else {"compact_to_pair_ptr": None}),
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "mma_k": _mma_k_for_schedule(schedule),
        "warps_m": schedule.warps_m,
        "warps_n": schedule.warps_n,
        "block_size": block_size,
        "variable_rows": variable_rows,
        "has_slot_offsets": eff_slot_offsets,
        "gather_free": gather_free,
        "has_tail_bytes": has_tail_bytes,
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

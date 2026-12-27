"""Pure NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` grouped MoE kernel (Trellis v4)."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.weights.trellis._nvidia.gemm_w8a8 import (
    gemm_w8a8_tile_accumulate,
    gemm_w8a8_tile_epilogue,
)
from piper_kernels.weights.trellis._nvidia.isa import gluon_resolve_slot_base

from ...kernels._tile_helpers import _gluon_unpack_2d_tile_pid


@gluon.jit(
    do_not_specialize=[
        "max_tiles",
        "out_features",
        "blocks_per_row",
        "bitstreams_bytes",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "top_k",
    ]
)
def moe_trellis_w8a8_gemm_nvidia_kernel(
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
    max_tiles,
    out_features,
    blocks_per_row,
    bitstreams_bytes,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    gather_free: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
):
    """Decode variable-row Trellis v4 MoE blocks into SMEM and run SM80+ ``mma_v2``."""
    n_tiles = (out_features + block_n - 1) // block_n
    pid_n, pid_tile = _gluon_unpack_2d_tile_pid(n_tiles)
    if pid_tile >= max_tiles:
        return
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    tile_len = gl.where(slot >= 0, gl.load(tile_m_len_ptr + pid_tile), 0)
    if tile_len <= 0:
        return
    m_start = gl.load(tile_m_start_ptr + pid_tile)
    safe_slot = gl.maximum(slot, 0)
    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))

    valid_slot, slot_base_bytes, slot_avail_bytes = gluon_resolve_slot_base(
        slot_offsets_ptr,
        safe_slot,
        True,
        bitstreams_bytes,
        slot_byte_stride,
        block_size=block_size,
        has_row_offsets=has_row_offsets,
    )
    slot_roff_ptr = (row_offsets_ptr + safe_slot * roff_slot_stride) if has_row_offsets else None
    blk_end = gl.where(valid_slot, blocks_per_row, 0)
    slot_bs_u32_ptr = bs_u32_ptr + (slot_base_bytes >> 2)

    slot_bscale_ptr = b_scale_ptr + safe_slot * bscale_slot_stride
    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        slot_bs_u32_ptr,
        slot_bscale_ptr,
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
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        gather_free=gather_free,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    slot_rscale_ptr = r_scale_ptr + safe_slot * rscale_slot_stride
    gemm_w8a8_tile_epilogue(
        acc,
        a_scale_ptr,
        slot_rscale_ptr,
        None,
        out_ptr,
        compact_to_pair_ptr,
        pid_n,
        m_start,
        tile_len,
        out_features,
        top_k,
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        warps_n=warps_n,
        has_bias=False,
        gather_free=gather_free,
    )

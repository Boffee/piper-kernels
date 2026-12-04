"""Shared NVIDIA INT8 Gluon ``cp.async`` and 2D TMA accumulation helpers.

Pure ``@gluon.jit`` tile accumulation and descriptor builders shared across
``ops/_linear/convrot/int8/_nvidia/`` and
``attention/_kernels/convrot_int8_projection/_nvidia/`` with zero runtime overhead.
"""

# Gluon exposes low-level signatures that are not fully modeled by type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from piper_kernels._triton.runtime import device_context

_TMA_BLOCK_M = 128
_TMA_BLOCK_N = 256
_TMA_BLOCK_K = 64
_TMA_MMA_K = 64
_TMA_MAX_STAGES = 3

_GL_TMA_BLOCK_M = gl.constexpr(_TMA_BLOCK_M)
_GL_TMA_BLOCK_N = gl.constexpr(_TMA_BLOCK_N)
_GL_TMA_BLOCK_K = gl.constexpr(_TMA_BLOCK_K)
_GL_TMA_MMA_K = gl.constexpr(_TMA_MMA_K)
_GL_TMA_MAX_STAGES = gl.constexpr(_TMA_MAX_STAGES)


@gluon.jit
def _stage_buffers(
    block_rows: gl.constexpr,
    block_k: gl.constexpr,
    stages: gl.constexpr,
):
    """Allocate one shared-memory buffer per pipeline stage."""
    layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([block_rows, block_k], gl.int8)
    buffers = (
        gl.allocate_shared_memory(gl.int8, [block_rows, block_k], layout),
        gl.allocate_shared_memory(gl.int8, [block_rows, block_k], layout),
        gl.allocate_shared_memory(gl.int8, [block_rows, block_k], layout),
    )
    if stages == 4:
        # Gluon's frontend has no starred unpacking; tuple concatenation is supported.
        fourth = gl.allocate_shared_memory(gl.int8, [block_rows, block_k], layout)
        buffers = buffers + (fourth,)  # noqa: RUF005
    return buffers


@gluon.jit
def _copy_tile(
    buffer, pointers, rows_valid, columns, k_offset, k, num_k, tile, masked: gl.constexpr
):
    """Start one K tile's copy; missing rows, columns, and tiles are zero-filled."""
    mask = rows_valid[:, None] & (columns[None, :] < k - k_offset) if masked else tile < num_k
    async_copy.async_load(buffer, pointers + k_offset, mask=mask)


@gluon.jit
def _accumulate_pair(
    input_pointers,
    weight_pointers,
    second_weight_pointers,
    input_valid,
    weight_valid,
    columns,
    k,
    num_k,
    accumulator,
    second_accumulator,
    block_k: gl.constexpr,
    stages: gl.constexpr,
    input_layout: gl.constexpr,
    weight_layout: gl.constexpr,
    masked: gl.constexpr,
    mma_k: gl.constexpr,
    dual: gl.constexpr = False,
):
    """Accumulate one or two exact INT32 tile products through a copy pipeline.

    Each K tile's operands load and multiply in ``mma_k``-wide slices. Slices narrower
    than ``block_k`` hold fewer operand registers at once, for callers whose warp tiles
    or dual accumulators leave little room beside the accumulators.
    """
    # Buffers allocated here end before the epilogue, which reuses their shared memory.
    input_buffers = _stage_buffers(accumulator.shape[0], block_k, stages)
    weight_buffers = _stage_buffers(accumulator.shape[1], block_k, stages)
    second_weight_buffers = (
        _stage_buffers(accumulator.shape[1], block_k, stages) if dual else weight_buffers
    )
    for stage in gl.static_range(stages - 1):
        offset = stage * block_k
        _copy_tile(
            input_buffers[stage],
            input_pointers,
            input_valid,
            columns,
            offset,
            k,
            num_k,
            stage,
            masked,
        )
        _copy_tile(
            weight_buffers[stage],
            weight_pointers,
            weight_valid,
            columns,
            offset,
            k,
            num_k,
            stage,
            masked,
        )
        if dual:
            _copy_tile(
                second_weight_buffers[stage],
                second_weight_pointers,
                weight_valid,
                columns,
                offset,
                k,
                num_k,
                stage,
                masked,
            )
        async_copy.commit_group()
    # Stage indices stay static within each group of K tiles.
    for first_tile in range(0, num_k, stages):
        for stage in gl.static_range(stages):
            async_copy.wait_group(stages - 2)
            gl.barrier()
            tile = first_tile + stage + stages - 1
            offset = tile * block_k
            _copy_tile(
                input_buffers[(stage + stages - 1) % stages],
                input_pointers,
                input_valid,
                columns,
                offset,
                k,
                num_k,
                tile,
                masked,
            )
            _copy_tile(
                weight_buffers[(stage + stages - 1) % stages],
                weight_pointers,
                weight_valid,
                columns,
                offset,
                k,
                num_k,
                tile,
                masked,
            )
            if dual:
                _copy_tile(
                    second_weight_buffers[(stage + stages - 1) % stages],
                    second_weight_pointers,
                    weight_valid,
                    columns,
                    offset,
                    k,
                    num_k,
                    tile,
                    masked,
                )
            async_copy.commit_group()
            for first_column in gl.static_range(0, block_k, mma_k):
                values = input_buffers[stage].slice(first_column, mma_k, dim=1).load(input_layout)
                weight = weight_buffers[stage].slice(first_column, mma_k, dim=1).permute([1, 0])
                accumulator = mma_v2(values, weight.load(weight_layout), accumulator)
                if dual:
                    second_weight = (
                        second_weight_buffers[stage]
                        .slice(first_column, mma_k, dim=1)
                        .permute([1, 0])
                    )
                    second_accumulator = mma_v2(
                        values, second_weight.load(weight_layout), second_accumulator
                    )
    async_copy.wait_group(0)
    return accumulator, second_accumulator


@gluon.jit
def _accumulate(
    input_pointers,
    weight_pointers,
    input_valid,
    weight_valid,
    columns,
    k,
    num_k,
    accumulator,
    block_k: gl.constexpr,
    stages: gl.constexpr,
    input_layout: gl.constexpr,
    weight_layout: gl.constexpr,
    masked: gl.constexpr,
    mma_k: gl.constexpr,
):
    """Accumulate the exact INT32 tile product through a ``stages``-deep copy pipeline."""
    accumulator, _ = _accumulate_pair(
        input_pointers,
        weight_pointers,
        weight_pointers,
        input_valid,
        weight_valid,
        columns,
        k,
        num_k,
        accumulator,
        0,
        block_k,
        stages,
        input_layout,
        weight_layout,
        masked,
        mma_k,
        False,
    )
    return accumulator


@gluon.jit
def _load_operands(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    barrier,
    input_tile,
    weight_tile,
    second_weight_tile,
    row_m,
    row_n,
    k_offset,
    paired: gl.constexpr,
    second,
    dual: gl.constexpr = False,
):
    expected_bytes: gl.constexpr = (
        input_descriptor.block_type.nbytes
        + weight_descriptor.block_type.nbytes
        + (second_weight_descriptor.block_type.nbytes if dual else 0)
    )
    mbarrier.expect(barrier, expected_bytes)
    tma.async_load(input_descriptor, [row_m, k_offset], barrier, input_tile)
    if dual:
        tma.async_load(weight_descriptor, [row_n, k_offset], barrier, weight_tile)
        tma.async_load(second_weight_descriptor, [row_n, k_offset], barrier, second_weight_tile)
    elif paired:
        if second:
            tma.async_load(second_weight_descriptor, [row_n, k_offset], barrier, weight_tile)
        else:
            tma.async_load(weight_descriptor, [row_n, k_offset], barrier, weight_tile)
    else:
        tma.async_load(weight_descriptor, [row_n, k_offset], barrier, weight_tile)


@gluon.jit
def _accumulate_tile(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    input_ring,
    weight_ring,
    second_weight_ring,
    barriers,
    row_m,
    row_n,
    accumulator,
    second_accumulator,
    group,
    slot: gl.constexpr,
    stages: gl.constexpr,
    refill: gl.constexpr,
    paired: gl.constexpr,
    second,
    mma_k: gl.constexpr,
    dual: gl.constexpr = False,
):
    input_layout: gl.constexpr = gl.DotOperandLayout(0, accumulator.type.layout, k_width=4)
    weight_layout: gl.constexpr = gl.DotOperandLayout(1, accumulator.type.layout, k_width=4)
    barrier = barriers.index(slot)
    input_tile = input_ring.index(slot)
    weight_tile = weight_ring.index(slot)
    second_weight_tile = second_weight_ring.index(slot) if dual else weight_tile
    mbarrier.wait(barrier, phase=group & 1)
    for k_slice in gl.static_range(0, _GL_TMA_BLOCK_K, mma_k):
        lhs = input_tile.slice(k_slice, mma_k, dim=1).load(input_layout)
        rhs = weight_tile.slice(k_slice, mma_k, dim=1).permute([1, 0]).load(weight_layout)
        accumulator = mma_v2(lhs, rhs, accumulator)
        if dual:
            second_rhs = (
                second_weight_tile.slice(k_slice, mma_k, dim=1).permute([1, 0]).load(weight_layout)
            )
            second_accumulator = mma_v2(lhs, second_rhs, second_accumulator)
    gl.barrier()
    if refill:
        _load_operands(
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            barrier,
            input_tile,
            weight_tile,
            second_weight_tile,
            row_m,
            row_n,
            ((group + 1) * stages + slot) * _GL_TMA_BLOCK_K,
            paired,
            second,
            dual,
        )
    return accumulator, second_accumulator


@gluon.jit
def _accumulate_tma_pair(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    row_m,
    row_n,
    full_groups,
    mma_layout: gl.constexpr,
    stages: gl.constexpr,
    tail_refills: gl.constexpr,
    paired: gl.constexpr,
    second,
    block_n: gl.constexpr = _GL_TMA_BLOCK_N,
    mma_k: gl.constexpr = _GL_TMA_MMA_K,
    dual: gl.constexpr = False,
):
    """Accumulate one or two exact INT32 ``[128, block_n]`` tiles through a TMA ring."""
    # Reuse one weight ring for paired mode and add a second 128x64 ring only in dual mode.
    input_ring = gl.allocate_shared_memory(
        gl.int8, [stages, _GL_TMA_BLOCK_M, _GL_TMA_BLOCK_K], input_descriptor.layout
    )
    weight_ring = gl.allocate_shared_memory(
        gl.int8, [stages, block_n, _GL_TMA_BLOCK_K], weight_descriptor.layout
    )
    second_weight_ring = (
        gl.allocate_shared_memory(
            gl.int8, [stages, block_n, _GL_TMA_BLOCK_K], second_weight_descriptor.layout
        )
        if dual
        else weight_ring
    )
    barriers = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    for slot in gl.static_range(stages):
        mbarrier.init(barriers.index(slot), count=1)
    gl.barrier()
    for slot in gl.static_range(stages):
        _load_operands(
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            barriers.index(slot),
            input_ring.index(slot),
            weight_ring.index(slot),
            second_weight_ring.index(slot) if dual else weight_ring.index(slot),
            row_m,
            row_n,
            slot * _GL_TMA_BLOCK_K,
            paired,
            second,
            dual,
        )

    accumulator = gl.full([_GL_TMA_BLOCK_M, block_n], 0, gl.int32, mma_layout)
    second_accumulator = (
        gl.full([_GL_TMA_BLOCK_M, block_n], 0, gl.int32, mma_layout) if dual else accumulator
    )
    for group in range(full_groups):
        for slot in gl.static_range(stages):
            accumulator, second_accumulator = _accumulate_tile(
                input_descriptor,
                weight_descriptor,
                second_weight_descriptor,
                input_ring,
                weight_ring,
                second_weight_ring,
                barriers,
                row_m,
                row_n,
                accumulator,
                second_accumulator,
                group,
                slot,
                stages,
                True,
                paired,
                second,
                mma_k,
                dual,
            )
    for slot in gl.static_range(tail_refills):
        accumulator, second_accumulator = _accumulate_tile(
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            input_ring,
            weight_ring,
            second_weight_ring,
            barriers,
            row_m,
            row_n,
            accumulator,
            second_accumulator,
            full_groups,
            slot,
            stages,
            True,
            paired,
            second,
            mma_k,
            dual,
        )
    for slot in gl.static_range(tail_refills, stages):
        accumulator, second_accumulator = _accumulate_tile(
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            input_ring,
            weight_ring,
            second_weight_ring,
            barriers,
            row_m,
            row_n,
            accumulator,
            second_accumulator,
            full_groups,
            slot,
            stages,
            False,
            paired,
            second,
            mma_k,
            dual,
        )
        mbarrier.invalidate(barriers.index(slot))
    for slot in gl.static_range(tail_refills):
        accumulator, second_accumulator = _accumulate_tile(
            input_descriptor,
            weight_descriptor,
            second_weight_descriptor,
            input_ring,
            weight_ring,
            second_weight_ring,
            barriers,
            row_m,
            row_n,
            accumulator,
            second_accumulator,
            full_groups + 1,
            slot,
            stages,
            False,
            paired,
            second,
            mma_k,
            dual,
        )
        mbarrier.invalidate(barriers.index(slot))
    return accumulator, second_accumulator


@gluon.jit
def _accumulate_tma(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    row_m,
    row_n,
    full_groups,
    mma_layout: gl.constexpr,
    stages: gl.constexpr,
    tail_refills: gl.constexpr,
    paired: gl.constexpr,
    second,
    block_n: gl.constexpr = _GL_TMA_BLOCK_N,
    mma_k: gl.constexpr = _GL_TMA_MMA_K,
):
    accumulator, _ = _accumulate_tma_pair(
        input_descriptor,
        weight_descriptor,
        second_weight_descriptor,
        row_m,
        row_n,
        full_groups,
        mma_layout,
        stages,
        tail_refills,
        paired,
        second,
        block_n,
        mma_k,
        False,
    )
    return accumulator


@gluon.jit
def accumulate_tma(
    input_descriptor,
    weight_descriptor,
    row_m,
    row_n,
    input_features: gl.constexpr,
    mma_layout: gl.constexpr,
    block_n: gl.constexpr,
    mma_k: gl.constexpr,
):
    """Accumulate one ``[128, block_n]`` INT32 tile for a compile-time ``input_features``.

    Supports any ``input_features`` divisible by 64 using ``min(3, k_tiles)``
    shared-memory ring stages and exact ring-order tail refilling and draining.
    """
    gl.static_assert(input_features >= _GL_TMA_BLOCK_K and input_features % _GL_TMA_BLOCK_K == 0)
    num_k_tiles: gl.constexpr = input_features // _GL_TMA_BLOCK_K
    stages: gl.constexpr = _GL_TMA_MAX_STAGES if num_k_tiles >= _GL_TMA_MAX_STAGES else num_k_tiles
    refill_tiles: gl.constexpr = num_k_tiles - stages
    full_groups: gl.constexpr = refill_tiles // stages
    tail_refills: gl.constexpr = refill_tiles % stages
    return _accumulate_tma(
        input_descriptor,
        weight_descriptor,
        weight_descriptor,
        row_m,
        row_n,
        full_groups,
        mma_layout,
        stages,
        tail_refills,
        False,
        False,
        block_n,
        mma_k,
    )


def async_copy_operands_aligned(*operands: torch.Tensor) -> bool:
    """Return whether INT8 GEMM operands start and step in whole 16-byte copies."""
    return all(operand.data_ptr() % 16 == 0 and operand.stride(0) % 16 == 0 for operand in operands)


def build_matrix_descriptor(
    matrix: torch.Tensor, block_rows: int = _TMA_BLOCK_M
) -> TensorDescriptor:
    """Build a 2D TMA descriptor over contiguous INT8 rows (flattening leading dims)."""
    if not matrix.is_contiguous():
        raise ValueError("TMA operands must be contiguous")
    width = matrix.shape[-1]
    tile = [block_rows, _TMA_BLOCK_K]
    layout = gl.NVMMASharedLayout.get_default_for(tile, gl.int8)
    with device_context(matrix.device):
        return TensorDescriptor(
            matrix,
            [matrix.numel() // width, width],
            [width, 1],
            tile,
            layout,
        )

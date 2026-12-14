"""Thin NVIDIA SM89/SM12x Gluon host launchers for dense ConvRot INT8 Piper projections."""

# Gluon JITFunction grid launches pass constexprs and descriptor operands dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    resolve_qk_quantization,
)
from piper_kernels.attention._piper import dispatch as piper_quantization

from ..._nvidia import _gluon_host as gluon_host
from .._launch import project_value_chunk_means
from ..contracts import DenseKeyOperands, DenseQueryOperands, DenseValueOperands
from .kernels import (
    int8_piper_project_key_nvidia_kernel,
    int8_piper_project_query_nvidia_kernel,
    int8_piper_project_value_nvidia_kernel,
)

_TILE_ROWS = 64
_MEAN_BLOCK_K = 128


@dataclass(frozen=True, slots=True)
class NvidiaProjectionLaunch:
    """Resolved NVIDIA Gluon launch parameters for one dense projection."""

    kernel: str
    num_warps: int
    value_mean_block_n: int | None = 32

    def resolve_value_mean_block_n(self, head_dim: int) -> int:
        """Return explicit chunk-mean N tiling or fall back to one CTA per head."""
        return head_dim if self.value_mean_block_n is None else self.value_mean_block_n


def check_operands_aligned(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
) -> bool:
    """Return whether operands satisfy contiguous 16-byte async-copy / TMA alignment."""
    return gluon_host.operands_aligned(input_qdata, weight_qdata)


def launch_query(
    operands: DenseQueryOperands,
    launch: NvidiaProjectionLaunch,
) -> None:
    """Fill INT8 queries with Q32 or per-row scales via NVIDIA Gluon."""
    query, query_scale = operands.out
    batch, heads, storage_length, _head_dim = query.shape
    chunk_rows = (
        operands.input_qdata.shape[1] if operands.chunk_rows is None else operands.chunk_rows
    )
    if batch == 0:
        return

    with device_context(operands.input_qdata.device):
        input_operand, weight_operand = gluon_host.resolve_operands(
            operands.input_qdata, operands.weight_qdata, launch.kernel
        )

        def run_blocks(row_blocks: int, row_block_offset: int, *, mask_rows: bool) -> None:
            int8_piper_project_query_nvidia_kernel[(heads, row_blocks, batch)](
                input_operand,
                operands.input_scale,
                weight_operand,
                operands.weight_scale,
                operands.bias,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                query,
                query_scale,
                operands.input_qdata.shape[1],
                row_block_offset,
                operands.chunk_start,
                operands.chunk_start + chunk_rows,
                storage_length // _TILE_ROWS,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                per_thread_scales=resolve_qk_quantization(query_scale, storage_length)
                == "per_thread",
                mask_rows=mask_rows,
                num_warps=launch.num_warps,
            )

        gluon_host.launch_row_blocks(chunk_rows, run_blocks, mask_full_tiles=False)


def launch_key(
    operands: DenseKeyOperands,
    launch: NvidiaProjectionLaunch,
) -> None:
    """Fill K1024-centered INT8 keys, scales, and rotated centers via NVIDIA Gluon."""
    key, key_scale, key_center = operands.out
    batch, heads, storage_length, head_dim = key.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0:
        return
    stored = operands.input_qdata.new_empty(
        (batch, heads, storage_length, head_dim), dtype=torch.bfloat16
    )

    with device_context(operands.input_qdata.device):
        input_operand, weight_operand = gluon_host.resolve_operands(
            operands.input_qdata, operands.weight_qdata, launch.kernel
        )

        def run_blocks(row_blocks: int, row_block_offset: int, *, mask_rows: bool) -> None:
            int8_piper_project_key_nvidia_kernel[(heads, row_blocks, batch)](
                input_operand,
                operands.input_scale,
                weight_operand,
                operands.weight_scale,
                operands.bias,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                stored,
                sequence_length,
                row_block_offset,
                storage_length // _TILE_ROWS,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                mask_rows=mask_rows,
                num_warps=launch.num_warps,
            )

        gluon_host.launch_row_blocks(sequence_length, run_blocks, mask_full_tiles=False)
        piper_quantization.prepare_chunk_centered_key(
            stored.narrow(2, 0, sequence_length),
            grouped=resolve_qk_quantization(key_scale, storage_length) == "per_warp",
            storage_key_length=storage_length,
            out=(key, key_scale, key_center),
        )


def launch_value(
    operands: DenseValueOperands,
    launch: NvidiaProjectionLaunch,
) -> None:
    """Fill transposed per-token V1024-centered INT8 values, multipliers, and means."""
    value, multiplier, mean = operands.out
    batch, heads, head_dim, storage_length = value.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0:
        return

    with device_context(operands.input_qdata.device):
        # Gluon plans tile K by 64 for the GEMM; the compact chunk means keep K128 tiles.
        project_value_chunk_means(
            operands.input_qdata,
            operands.input_scale,
            operands.weight_qdata,
            operands.weight_scale,
            operands.bias,
            block_n=launch.resolve_value_mean_block_n(head_dim),
            block_k=_MEAN_BLOCK_K,
            out=mean,
        )
        input_operand, weight_operand = gluon_host.resolve_operands(
            operands.input_qdata, operands.weight_qdata, launch.kernel
        )

        def run_blocks(row_blocks: int, row_block_offset: int, *, mask_rows: bool) -> None:
            int8_piper_project_value_nvidia_kernel[(heads, row_blocks, batch)](
                input_operand,
                operands.input_scale,
                weight_operand,
                operands.weight_scale,
                operands.bias,
                mean,
                value,
                multiplier,
                sequence_length,
                row_block_offset,
                storage_length // _TILE_ROWS,
                mean.shape[2],
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                mask_rows=mask_rows,
                num_warps=launch.num_warps,
            )

        gluon_host.launch_row_blocks(sequence_length, run_blocks, mask_full_tiles=False)


__all__ = [
    "NvidiaProjectionLaunch",
    "check_operands_aligned",
    "launch_key",
    "launch_query",
    "launch_value",
]

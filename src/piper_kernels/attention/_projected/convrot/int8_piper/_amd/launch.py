"""Thin AMD RDNA4 Gluon host launchers for dense ConvRot INT8 Piper projections."""

# Gluon JITFunction grid launches pass constexprs and LLVM attributes dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    resolve_qk_quantization,
)
from piper_kernels.attention._piper import dispatch as piper_quantization

from ..._amd import _gluon_host as gluon_host
from ..._amd._isa import TILE_ROWS
from .._launch import project_value_chunk_means
from ..contracts import (
    DenseKeyOperands,
    DenseQueryOperands,
    DenseValueOperands,
    ProjectionOperation,
)
from .kernels import (
    int8_piper_project_key_amd_kernel,
    int8_piper_project_query_amd_kernel,
    int8_piper_project_value_amd_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdProjectionLaunch:
    """Resolved AMD RDNA4 Gluon launch parameters for one dense projection."""

    block_k: int
    heads_per_program: int
    num_warps: int
    group_m: int = 8
    waves_per_eu: str | None = None
    lds_only_fences: bool = True

    def resolve_value_mean_block_n(self, head_dim: int) -> int:
        """Return chunk-mean N tiling matching one CTA per head group."""
        return head_dim * self.heads_per_program


def _kernel_options(launch: AmdProjectionLaunch) -> dict[str, object]:
    if launch.lds_only_fences:
        return gluon_host.build_kernel_options(waves_per_eu=launch.waves_per_eu)
    if launch.waves_per_eu is not None:
        return {"llvm_fn_attrs": (("amdgpu-waves-per-eu", launch.waves_per_eu),)}
    return {}


def check_operands_aligned(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    operation: ProjectionOperation,
    head_dim: int,
    rotary_dim: int = 0,
    storage_sequence_length: int | None = None,
) -> bool:
    """Return whether operands are contiguous and fit RDNA4 signed 32-bit buffer offsets."""
    sequence_length = input_qdata.shape[1]
    resolved_storage = (
        (sequence_length + TILE_ROWS - 1) // TILE_ROWS * TILE_ROWS
        if storage_sequence_length is None
        else storage_sequence_length
    )
    return gluon_host.operands_aligned(
        input_qdata,
        weight_qdata,
        storage_sequence_length=resolved_storage,
        rotary_dim=rotary_dim,
        head_dim=head_dim,
        output_element_bytes=2 if operation == "key" else 1,
    )


def launch_query(
    operands: DenseQueryOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Project a query window into INT8 Q and Q32 base-2 scales via RDNA4 Gluon."""
    query, query_scale = operands.out
    batch, heads, storage_length, head_dim = query.shape
    resolved_chunk_rows = (
        operands.input_qdata.shape[1] if operands.chunk_rows is None else operands.chunk_rows
    )
    if batch == 0 or resolved_chunk_rows == 0:
        return
    options = _kernel_options(launch)
    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in gluon_host.iter_row_block_launches(
            resolved_chunk_rows, heads, head_dim
        ):
            int8_piper_project_query_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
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
                operands.chunk_start + resolved_chunk_rows,
                storage_length // TILE_ROWS,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                num_warps=launch.num_warps,
                **options,
            )


def launch_key(
    operands: DenseKeyOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Project K1024-centered keys via RDNA4 Gluon and shared K1024 quantization."""
    key_int8, key_scale, key_center = operands.out
    batch, heads, storage_length, head_dim = key_int8.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    stored = operands.input_qdata.new_empty(
        (batch, heads, storage_length, head_dim), dtype=torch.bfloat16
    )
    options = _kernel_options(launch)
    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in gluon_host.iter_row_block_launches(
            sequence_length, heads, head_dim
        ):
            int8_piper_project_key_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                stored,
                sequence_length,
                row_block_offset,
                storage_length // TILE_ROWS,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                num_warps=launch.num_warps,
                **options,
            )
        grouped = resolve_qk_quantization(key_scale, storage_length) == "per_warp"
        piper_quantization.prepare_chunk_centered_key(
            stored.narrow(2, 0, sequence_length),
            grouped=grouped,
            storage_key_length=storage_length,
            out=(key_int8, key_scale, key_center),
            use_amd_gluon=grouped,
        )


def launch_value(
    operands: DenseValueOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Project V1024-centered AMD-WMMA values via RDNA4 Gluon."""
    value, multiplier, mean = operands.out
    batch, heads, head_dim, storage_length = value.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    options = _kernel_options(launch)
    with device_context(operands.input_qdata.device):
        project_value_chunk_means(
            operands.input_qdata,
            operands.input_scale,
            operands.weight_qdata,
            operands.weight_scale,
            operands.bias,
            block_n=launch.resolve_value_mean_block_n(head_dim),
            block_k=launch.block_k,
            out=mean,
        )
        for grid_x, row_blocks, row_block_offset, mask_rows in gluon_host.iter_row_block_launches(
            sequence_length, heads, head_dim
        ):
            int8_piper_project_value_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                mean,
                value,
                multiplier,
                sequence_length,
                row_block_offset,
                storage_length // TILE_ROWS,
                mean.shape[2],
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                num_warps=launch.num_warps,
                **options,
            )


__all__ = [
    "AmdProjectionLaunch",
    "check_operands_aligned",
    "launch_key",
    "launch_query",
    "launch_value",
]

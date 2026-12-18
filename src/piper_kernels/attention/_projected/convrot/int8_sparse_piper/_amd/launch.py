"""Thin host launchers wrapped in ``device_context`` for AMD RDNA4 Gluon sparse projections."""

# Gluon launch kwargs (num_warps, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._sparse_piper.contracts import MEAN_ROUTING as _MEAN_ROUTING
from piper_kernels.attention._sparse_piper.contracts import TILE_ROWS

from ..._amd import _gluon_host as gluon_host
from ..contracts import (
    SparseKeyOperands,
    SparseProjectionPlan,
    SparseQueryOperands,
    SparseValueOperands,
)
from .kernels import (
    int8_sparse_piper_project_key_amd_kernel,
    int8_sparse_piper_project_query_amd_kernel,
    int8_sparse_piper_project_value_amd_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdProjectionLaunch:
    """Resolved dynamic launch parameters for AMD RDNA4 Gluon sparse projections."""

    num_warps: int
    group_m: int
    lds_only_fences: bool = True
    waves_per_eu: str | None = None

    @classmethod
    def from_plan(cls, plan: SparseProjectionPlan) -> AmdProjectionLaunch:
        """Build an RDNA4 Gluon launch spec from a planned ``SparseProjectionPlan``."""
        if plan.kernel != "gluon":
            raise ValueError(f"Unsupported AMD Gluon projection kernel: {plan.kernel!r}")
        return cls(
            num_warps=plan.num_warps,
            group_m=plan.group_m,
            lds_only_fences=plan.lds_only_fences,
            waves_per_eu=plan.waves_per_eu,
        )


def build_kernel_options(
    *,
    waves_per_eu: str | None = None,
    lds_only_fences: bool = True,
) -> dict[str, object]:
    """Build RDNA4 LLVM function attributes for LDS-only fences and optional occupancy hints."""
    attrs: tuple[tuple[str, str], ...] = LDS_ONLY_FENCE_ATTRS if lds_only_fences else ()
    if waves_per_eu is not None:
        attrs = (("amdgpu-waves-per-eu", waves_per_eu), *attrs)
    return {"llvm_fn_attrs": attrs} if attrs else {}


def build_key_kernel_options(
    head_dim: int,
    rotary_dim: int,
    *,
    mask_rows: bool,
    mask_block_lengths: bool,
    mean_pool_summary: bool,
    emit_summaries: bool = True,
    waves_per_eu: str | None = "6,8",
    lds_only_fences: bool = True,
) -> dict[str, object]:
    """Apply ``waves_per_eu`` on D64 and D128 R<=96 fast paths; relax ragged minmax tails/R128."""
    use_occupancy_hint = head_dim == 64 or (
        rotary_dim < 128
        and (not mask_rows or mask_block_lengths or mean_pool_summary or not emit_summaries)
    )
    return {
        **build_kernel_options(
            waves_per_eu=waves_per_eu if use_occupancy_hint else None,
            lds_only_fences=lds_only_fences,
        ),
        "enable_fp_fusion": False,
    }


def check_operands_aligned(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    storage_sequence_length: int,
    rotary_dim: int = 0,
    head_dim: int = 128,
) -> bool:
    """Return whether operands are contiguous and fit signed 32-bit buffer offsets."""
    return gluon_host.operands_aligned(
        input_qdata,
        weight_qdata,
        storage_sequence_length=storage_sequence_length,
        rotary_dim=rotary_dim,
        head_dim=head_dim,
    )


def launch_query(
    operands: SparseQueryOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Fill per-token INT8 queries, scales, and Q64 summaries via RDNA4 Gluon."""
    query, query_scale, query_summary = operands.out
    batch, heads, storage_sequence_length, head_dim = query.shape
    if batch == 0 or operands.chunk_rows == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    options = build_kernel_options(
        waves_per_eu=launch.waves_per_eu,
        lds_only_fences=launch.lds_only_fences,
    )

    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in gluon_host.iter_row_block_launches(
            operands.chunk_rows, heads, head_dim, mask_full_tiles=mask_block_lengths
        ):
            int8_sparse_piper_project_query_amd_kernel[(grid_x, batch)](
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
                query_summary if operands.emit_summaries else query_scale,
                operands.block_lengths if mask_block_lengths else query_scale,
                operands.input_qdata.shape[1],
                row_block_offset,
                operands.chunk_start,
                operands.chunk_start + operands.chunk_rows,
                storage_sequence_length // TILE_ROWS,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                mean_pool_summary=operands.routing_mode == _MEAN_ROUTING,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                emit_summaries=operands.emit_summaries,
                num_warps=launch.num_warps,
                **options,
            )


def launch_key(
    operands: SparseKeyOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Fill K64-centered INT8 keys, scales, centers, and summaries via RDNA4 Gluon."""
    key, key_scale, key_center, key_center_scale, key_summary, key_aux = operands.out
    batch, heads, storage_sequence_length, head_dim = key.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    rotary_dim = operands.cos.shape[1]
    mean_pool_summary = operands.routing_mode == _MEAN_ROUTING

    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in gluon_host.iter_row_block_launches(
            sequence_length,
            heads,
            head_dim,
            mask_full_tiles=mask_block_lengths,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        ):
            options = build_key_kernel_options(
                head_dim,
                rotary_dim,
                mask_rows=mask_rows,
                mask_block_lengths=mask_block_lengths,
                mean_pool_summary=mean_pool_summary,
                emit_summaries=operands.emit_summaries,
                waves_per_eu=launch.waves_per_eu,
                lds_only_fences=launch.lds_only_fences,
            )
            int8_sparse_piper_project_key_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                key,
                key_scale,
                key_center,
                key_center_scale,
                key_summary if operands.emit_summaries else key_scale,
                key_aux if operands.emit_summaries else key_scale,
                operands.block_lengths if mask_block_lengths else key_scale,
                sequence_length,
                row_block_offset,
                storage_sequence_length // TILE_ROWS,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                norm_epsilon=operands.norm_epsilon,
                mean_pool_summary=mean_pool_summary,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                emit_summaries=operands.emit_summaries,
                num_warps=launch.num_warps,
                **options,
            )


def launch_value(
    operands: SparseValueOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Fill 5-D tile-packed INT8 values, per-token multipliers, and BF16 means via RDNA4 Gluon."""
    value, value_scale_multiplier, value_mean = operands.out
    batch, heads, storage_tiles, head_dim = value_mean.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    options = build_kernel_options(
        waves_per_eu=launch.waves_per_eu,
        lds_only_fences=launch.lds_only_fences,
    )

    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in gluon_host.iter_row_block_launches(
            sequence_length,
            heads,
            head_dim,
            mask_full_tiles=mask_block_lengths,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        ):
            int8_sparse_piper_project_value_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                value,
                value_scale_multiplier,
                value_mean,
                operands.block_lengths if mask_block_lengths else value_scale_multiplier,
                sequence_length,
                row_block_offset,
                storage_tiles,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                num_warps=launch.num_warps,
                **options,
            )


__all__ = [
    "AmdProjectionLaunch",
    "build_kernel_options",
    "build_key_kernel_options",
    "check_operands_aligned",
    "launch_key",
    "launch_query",
    "launch_value",
]

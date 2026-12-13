"""Pure shared Triton GPU kernels and ABI constants for Sparse Piper Attention."""

from __future__ import annotations

from .preparation import (
    FUSED_PREP_DO_NOT_SPECIALIZE,
    quantize_query_with_summary_kernel,
    quantize_value_per_tile_kernel,
)
from .routes import (
    RADIX_BINS,
    RADIX_DO_NOT_SPECIALIZE,
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    fill_full_keep_routes_kernel,
    scatter_force_block_bits_kernel,
    single_load_radix_select_packed_routes_kernel,
    tiled_radix_select_packed_routes_kernel,
)
from .scores import minmax_scores_kernel
from .summaries import block_summary_kernel

ATTENTION_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    "query_block_offset",
    "global_query_block_offset",
    "logical_sequence_length",
    "sparse_key_blocks",
    "sparse_query_blocks",
    "stride_rb",
    "stride_rh",
    "stride_rq",
    "stride_cnt_b",
    "stride_cnt_h",
    "stride_cnt_q",
    "stride_s",
)

__all__ = [
    "ATTENTION_DO_NOT_SPECIALIZE",
    "FUSED_PREP_DO_NOT_SPECIALIZE",
    "RADIX_BINS",
    "RADIX_DO_NOT_SPECIALIZE",
    "SELECTOR_TILE",
    "SINGLE_LOAD_BLOCK_SIZES",
    "block_summary_kernel",
    "fill_full_keep_routes_kernel",
    "minmax_scores_kernel",
    "quantize_query_with_summary_kernel",
    "quantize_value_per_tile_kernel",
    "scatter_force_block_bits_kernel",
    "single_load_radix_select_packed_routes_kernel",
    "tiled_radix_select_packed_routes_kernel",
]

"""Pure shared Triton GPU kernels and ABI constants for Unified K64 Piper Attention."""

from __future__ import annotations

from .lse_merge import (
    MAX_MERGE_WAVES,
    MERGE_STRIDE_FIELDS,
    REDUCE_NUM_WARPS,
    piper_merge_two_waves_kernel,
)
from .preparation import (
    FUSED_PREP_DO_NOT_SPECIALIZE,
    sparse_piper_quantize_query_with_summary_kernel,
    sparse_piper_quantize_value_per_tile_kernel,
)
from .routes import (
    RADIX_BINS,
    RADIX_DO_NOT_SPECIALIZE,
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    sparse_piper_scatter_force_block_bits_kernel,
    sparse_piper_single_load_radix_select_packed_routes_kernel,
    sparse_piper_tiled_radix_select_packed_routes_kernel,
)
from .scores import sparse_piper_minmax_scores_kernel
from .summaries import sparse_piper_block_summary_kernel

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
    "MAX_MERGE_WAVES",
    "MERGE_STRIDE_FIELDS",
    "RADIX_BINS",
    "RADIX_DO_NOT_SPECIALIZE",
    "REDUCE_NUM_WARPS",
    "SELECTOR_TILE",
    "SINGLE_LOAD_BLOCK_SIZES",
    "piper_merge_two_waves_kernel",
    "sparse_piper_block_summary_kernel",
    "sparse_piper_minmax_scores_kernel",
    "sparse_piper_quantize_query_with_summary_kernel",
    "sparse_piper_quantize_value_per_tile_kernel",
    "sparse_piper_scatter_force_block_bits_kernel",
    "sparse_piper_single_load_radix_select_packed_routes_kernel",
    "sparse_piper_tiled_radix_select_packed_routes_kernel",
]

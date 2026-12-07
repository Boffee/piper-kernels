"""Shared Triton compute kernels for sparse indexer scoring, radix top-k, and key compression.

- ``_common.py``: int64/fp32 scalar casts, symmetric INT8 rounding, visibility bounds, and tails.
- ``score.py``: fused ReLU-sum block scoring (float and INT8 W8A8) and decode fused score+hist.
- ``radix.py``: short-fill, 2-pass 1-CTA, and parallel radix top-k selection kernels.
- ``compress.py``: Qwen4 block-key pooling, RMSNorm, group-start M-RoPE, INT8 quant, and tails.
"""

from __future__ import annotations

from .compress import (
    _compress_and_update_small_kernel,
    _compress_blocks_parallel_kernel,
    _finalize_tail_and_counts_kernel,
)
from .radix import (
    _sparse_indexer_radix_1cta_kernel,
    _sparse_indexer_radix_filter_kernel,
    _sparse_indexer_radix_finalize_kernel,
    _sparse_indexer_radix_hist_kernel,
    _sparse_indexer_short_fill_kernel,
    _sparse_indexer_zero_hist_kernel,
    hist_workspace_stride,
)
from .score import (
    _sparse_indexer_quantize_q_int8_kernel,
    _sparse_indexer_score_hist_kernel,
    _sparse_indexer_score_kernel,
)

__all__ = [
    "_compress_and_update_small_kernel",
    "_compress_blocks_parallel_kernel",
    "_finalize_tail_and_counts_kernel",
    "_sparse_indexer_quantize_q_int8_kernel",
    "_sparse_indexer_radix_1cta_kernel",
    "_sparse_indexer_radix_filter_kernel",
    "_sparse_indexer_radix_finalize_kernel",
    "_sparse_indexer_radix_hist_kernel",
    "_sparse_indexer_score_hist_kernel",
    "_sparse_indexer_score_kernel",
    "_sparse_indexer_short_fill_kernel",
    "_sparse_indexer_zero_hist_kernel",
    "hist_workspace_stride",
]

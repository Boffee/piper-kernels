"""Shared Triton compute kernels for sparse indexer scoring, radix top-k, and key compression.

- ``_common.py``: int64/fp32 scalar casts, visibility bounds, and open-tail range helpers.
- ``score.py``: fused ReLU-sum block scoring into order-preserving ``uint32`` scores.
- ``radix.py``: short-fill, 1-CTA (8-bit / 11-11-10), and 2-pass parallel 11-bit radix top-k.
- ``compress.py``: Qwen4 block-key pooling, RMSNorm, group-start M-RoPE, and open-tail commits.
"""

from __future__ import annotations

from .compress import (
    _compress_and_update_small_kernel,
    _compress_blocks_parallel_kernel,
    _finalize_tail_and_counts_kernel,
)
from .radix import (
    _HIST_11BIT_STRIDE,
    _sparse_indexer_radix_1cta_kernel,
    _sparse_indexer_radix_filter_kernel,
    _sparse_indexer_radix_finalize_kernel,
    _sparse_indexer_radix_hist_kernel,
    _sparse_indexer_short_fill_kernel,
)
from .score import _sparse_indexer_score_kernel

__all__ = [
    "_HIST_11BIT_STRIDE",
    "_compress_and_update_small_kernel",
    "_compress_blocks_parallel_kernel",
    "_finalize_tail_and_counts_kernel",
    "_sparse_indexer_radix_1cta_kernel",
    "_sparse_indexer_radix_filter_kernel",
    "_sparse_indexer_radix_finalize_kernel",
    "_sparse_indexer_radix_hist_kernel",
    "_sparse_indexer_score_kernel",
    "_sparse_indexer_short_fill_kernel",
]

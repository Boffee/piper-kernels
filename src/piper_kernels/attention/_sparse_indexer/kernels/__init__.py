"""Shared Triton compute kernels for sparse indexer scoring, radix top-k, and key compression.

- ``_bounds.py``: int64/fp32 scalar casts, symmetric INT8 rounding, visibility bounds, and tails.
- ``score.py``: fused ReLU-sum block scoring (float and INT8 W8A8) and decode fused score+hist.
- ``radix.py``: short-fill, 2-pass 1-CTA, and parallel radix top-k selection kernels.
- ``compress.py``: Qwen4 block-key pooling, RMSNorm, group-start M-RoPE, INT8 quant, and tails.
"""

from __future__ import annotations

from .compress import (
    sparse_indexer_compress_keys_kernel,
    sparse_indexer_finalize_tail_and_counts_kernel,
)
from .radix import (
    sparse_indexer_radix_1cta_kernel,
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_short_fill_kernel,
    sparse_indexer_zero_hist_kernel,
)
from .score import (
    sparse_indexer_quantize_q_int8_kernel,
    sparse_indexer_score_hist_kernel,
    sparse_indexer_score_kernel,
)

__all__ = [
    "sparse_indexer_compress_keys_kernel",
    "sparse_indexer_finalize_tail_and_counts_kernel",
    "sparse_indexer_quantize_q_int8_kernel",
    "sparse_indexer_radix_1cta_kernel",
    "sparse_indexer_radix_filter_kernel",
    "sparse_indexer_radix_finalize_kernel",
    "sparse_indexer_radix_hist_kernel",
    "sparse_indexer_score_hist_kernel",
    "sparse_indexer_score_kernel",
    "sparse_indexer_short_fill_kernel",
    "sparse_indexer_zero_hist_kernel",
]

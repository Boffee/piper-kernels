"""Pure Triton JIT kernels for vocabulary sampling and speculative verification."""

from __future__ import annotations

from .sample import sampling_sample_fallback_kernel
from .topk import (
    sampling_topk_compact_kernel,
    sampling_topk_fallback_kernel,
    sampling_topk_reduce_kernel,
    sampling_topk_stats_kernel,
    sampling_topk_top64_kernel,
)
from .verify import (
    sampling_verify_accept_and_sample_kernel,
    sampling_verify_block_residual_fallback_kernel,
    sampling_verify_fallback_sample_kernel,
    sampling_verify_fallback_thresholds_kernel,
)
from .vocab import (
    sampling_vocab_compact_kernel,
    sampling_vocab_reduce_kernel,
    sampling_vocab_stats_kernel,
    sampling_vocab_top64_kernel,
)

__all__ = [
    "sampling_sample_fallback_kernel",
    "sampling_topk_compact_kernel",
    "sampling_topk_fallback_kernel",
    "sampling_topk_reduce_kernel",
    "sampling_topk_stats_kernel",
    "sampling_topk_top64_kernel",
    "sampling_verify_accept_and_sample_kernel",
    "sampling_verify_block_residual_fallback_kernel",
    "sampling_verify_fallback_sample_kernel",
    "sampling_verify_fallback_thresholds_kernel",
    "sampling_vocab_compact_kernel",
    "sampling_vocab_reduce_kernel",
    "sampling_vocab_stats_kernel",
    "sampling_vocab_top64_kernel",
]

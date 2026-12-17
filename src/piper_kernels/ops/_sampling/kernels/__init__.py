"""Pure Triton JIT kernels for vocabulary sampling and speculative verification."""

from __future__ import annotations

from .sample import sampling_stage5_fallback_kernel
from .topk import (
    sampling_topk_stage1_reduce_kernel,
    sampling_topk_stage1_stats_kernel,
    sampling_topk_stage3_compact_kernel,
    sampling_topk_stage4_top64_kernel,
    sampling_topk_stage5_fallback_kernel,
)
from .verify import (
    sampling_verify_stage4b_fallback_kernel,
    sampling_verify_stage4c_block_residual_fallback_kernel,
    sampling_verify_stage5_accept_and_sample_kernel,
    sampling_verify_stage5b_fallback_sample_kernel,
)
from .vocab import (
    sampling_vocab_stage1_reduce_kernel,
    sampling_vocab_stage1_stats_kernel,
    sampling_vocab_stage3_compact_kernel,
    sampling_vocab_stage4_top64_kernel,
)

__all__ = [
    "sampling_stage5_fallback_kernel",
    "sampling_topk_stage1_reduce_kernel",
    "sampling_topk_stage1_stats_kernel",
    "sampling_topk_stage3_compact_kernel",
    "sampling_topk_stage4_top64_kernel",
    "sampling_topk_stage5_fallback_kernel",
    "sampling_verify_stage4b_fallback_kernel",
    "sampling_verify_stage4c_block_residual_fallback_kernel",
    "sampling_verify_stage5_accept_and_sample_kernel",
    "sampling_verify_stage5b_fallback_sample_kernel",
    "sampling_vocab_stage1_reduce_kernel",
    "sampling_vocab_stage1_stats_kernel",
    "sampling_vocab_stage3_compact_kernel",
    "sampling_vocab_stage4_top64_kernel",
]

"""Pure Triton JIT kernels for vocabulary sampling and speculative verification."""

from __future__ import annotations

from .pipeline import (
    vocab_stage1_reduce_kernel,
    vocab_stage1_stats_kernel,
    vocab_stage3_compact_kernel,
    vocab_stage4_top64_kernel,
)
from .sample import sample_stage5_fallback_kernel
from .verify import (
    verify_stage4b_fallback_kernel,
    verify_stage5_accept_and_sample_kernel,
    verify_stage5b_fallback_sample_kernel,
)

__all__ = [
    "sample_stage5_fallback_kernel",
    "verify_stage4b_fallback_kernel",
    "verify_stage5_accept_and_sample_kernel",
    "verify_stage5b_fallback_sample_kernel",
    "vocab_stage1_reduce_kernel",
    "vocab_stage1_stats_kernel",
    "vocab_stage3_compact_kernel",
    "vocab_stage4_top64_kernel",
]

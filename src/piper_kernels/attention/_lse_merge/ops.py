"""Public front-door operator for multi-wave attention LSE merging."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from . import dispatch
from .validation import validate_lse_waves


def merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge multi-wave attention outputs, natural-log LSE values, and optional sinks.

    Args:
        outputs: Non-empty sequence of strided attention outputs sharing shape
            ``[..., head_dim]`` (at least 1-D), device, and dtype in
            ``{float16, bfloat16, float32, float64}``.
        lses: Matching-length sequence of strided natural-log LSE tensors sharing
            shape ``outputs[0].shape[:-1]`` and device, each independently using a dtype
            in ``{float16, bfloat16, float32, float64}``.
        sinks: Optional strided natural-log attention sink tensor on the same device
            with dtype in ``{float16, bfloat16, float32, float64}`` and same-rank shape
            matching or broadcasting (via size-1 axes, e.g., ``[1, 1, H]`` for
            ``[B, S, H]``) to ``outputs[0].shape[:-1]``. Adds ``exp(sinks)`` once to
            the merged softmax denominator with zero value contribution.

    Returns:
        ``(merged_out, merged_lse)`` with ``merged_out`` cast back to
        ``outputs[0].dtype`` and ``merged_lse`` in ``float64`` if any input uses
        ``float64``, otherwise ``float32``. Accumulates under disabled autocast with
        exact ``-inf`` wave/sink masking and ``NaN`` propagation (``+inf`` LSE or sink
        yields ``NaN``), supporting differentiable autograd, eager execution, and
        ``torch.compile(fullgraph=True)``.
    """
    ref_shape, ref_dtype, ref_device = validate_lse_waves(outputs, lses, sinks)
    return dispatch.run_merge_attention_lse(
        outputs,
        lses,
        sinks=sinks,
        ref_shape=ref_shape,
        ref_dtype=ref_dtype,
        ref_device=ref_device,
    )


__all__ = ["merge_attention_lse"]

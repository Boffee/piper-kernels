"""NVIDIA SM8x/SM12x execution schedules for ``prepare_attention_qkv`` (Triton-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    from ..policy import QKVPrepareSchedule

_PDL_MAX_TOKENS = 16


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses NVIDIA SM8x/SM12x ``prepare_attention_qkv`` schedules."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def select_schedule(
    target: AcceleratorTarget,
    *,
    total_tokens: int,
    total_heads: int,
    head_dim: int,
    num_sms: int = 0,
) -> QKVPrepareSchedule:
    """Resolve warp count, token grouping, and SM12x PDL policy for NVIDIA GPUs."""
    from ..policy import (  # noqa: PLC0415
        QKVPrepareSchedule,
        resolve_num_warps,
        resolve_tokens_per_cta,
    )

    return QKVPrepareSchedule(
        num_warps=resolve_num_warps(head_dim),
        tokens_per_cta=resolve_tokens_per_cta(
            total_tokens=total_tokens,
            total_heads=total_heads,
            target_ctas=max(128, num_sms * 4),
        ),
        use_pdl=target.supports_pdl and 0 < total_tokens <= _PDL_MAX_TOKENS,
    )


__all__ = ["select_schedule", "supports_target"]

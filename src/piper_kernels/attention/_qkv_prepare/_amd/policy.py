"""AMD ROCm / RDNA4 execution schedules for ``prepare_attention_qkv`` (Triton-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

if TYPE_CHECKING:
    from ..policy import QKVPrepareSchedule


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses AMD RDNA4 ``prepare_attention_qkv`` schedules."""
    return target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def select_schedule(
    target: AcceleratorTarget,
    *,
    total_tokens: int,
    total_heads: int,
    head_dim: int,
    num_sms: int = 0,
) -> QKVPrepareSchedule:
    """Resolve wave32 warp count and token grouping for AMD RDNA4 GPUs."""
    from ..policy import (  # noqa: PLC0415
        QKVPrepareSchedule,
        resolve_num_warps,
        resolve_tokens_per_cta,
    )

    _ = target
    # ROCm reports WGP count in multi_processor_count on RDNA4 (2 CUs per WGP).
    eff_cus = max(32, num_sms * 2)
    return QKVPrepareSchedule(
        num_warps=resolve_num_warps(head_dim),
        tokens_per_cta=resolve_tokens_per_cta(
            total_tokens=total_tokens,
            total_heads=total_heads,
            target_ctas=eff_cus * 4,
        ),
        use_pdl=False,
    )


__all__ = ["select_schedule", "supports_target"]

"""AMD ROCm / RDNA4 execution schedules for ``prepare_attention_qkv`` (Triton-free)."""

from __future__ import annotations

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from ..contracts import QKVPrepareSchedule, resolve_num_warps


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
    """Resolve wave32 warp count for AMD RDNA4 GPUs."""
    _ = (target, total_tokens, total_heads, num_sms)
    return QKVPrepareSchedule(
        num_warps=resolve_num_warps(head_dim), tokens_per_cta=1, use_pdl=False
    )


__all__ = ["select_schedule", "supports_target"]

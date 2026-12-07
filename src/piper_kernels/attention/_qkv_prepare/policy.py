"""Shared Triton-free schedule dataclass and routing for ``prepare_attention_qkv``.

Kept Triton-free so scheduling decisions can be inspected and unit-tested without
importing Triton. NVIDIA SM8x/SM12x overrides live in ``_nvidia/policy.py`` and
AMD ROCm / RDNA4 overrides live in ``_amd/policy.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget

from ._amd import policy as amd_policy
from ._nvidia import policy as nvidia_policy

MAX_HEAD_DIM = 1024


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def resolve_num_warps(head_dim: int) -> int:
    """Choose warp/wave32 count: 1 warp for ``D <= 256`` avoids shared/LDS barriers."""
    if head_dim <= 256:
        return 1
    if head_dim <= 512:
        return 2
    return 4


def resolve_tokens_per_cta(*, total_tokens: int, total_heads: int, target_ctas: int) -> int:
    """Choose ``tokens_per_cta`` to amortize norm-weight loads without underfilling GPUs."""
    if total_tokens <= 16 or total_heads <= 0:
        return 1
    for tpc, min_tok in ((8, 256), (4, 64), (2, 32)):
        if total_tokens >= min_tok and (total_tokens // tpc) * total_heads >= target_ctas:
            return tpc
    return 1


@dataclass(frozen=True, slots=True)
class QKVPrepareSchedule:
    """Resolved launch schedule for ``_prepare_attention_qkv_kernel``."""

    num_warps: int
    tokens_per_cta: int
    use_pdl: bool = False


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native ``prepare_attention_qkv`` kernels."""
    return nvidia_policy.supports_target(target) or amd_policy.supports_target(target)


def select_schedule(
    target: AcceleratorTarget,
    *,
    total_tokens: int,
    total_heads: int,
    head_dim: int,
    num_sms: int = 0,
) -> QKVPrepareSchedule:
    """Select the accelerator-specific execution schedule for ``target``."""
    if nvidia_policy.supports_target(target):
        return nvidia_policy.select_schedule(
            target,
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_sms=num_sms,
        )
    if amd_policy.supports_target(target):
        return amd_policy.select_schedule(
            target,
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_sms=num_sms,
        )
    return QKVPrepareSchedule(
        num_warps=resolve_num_warps(head_dim),
        tokens_per_cta=resolve_tokens_per_cta(
            total_tokens=total_tokens,
            total_heads=total_heads,
            target_ctas=max(64, num_sms * 4),
        ),
        use_pdl=False,
    )


__all__ = [
    "MAX_HEAD_DIM",
    "QKVPrepareSchedule",
    "next_power_of_2",
    "resolve_num_warps",
    "resolve_tokens_per_cta",
    "select_schedule",
    "supports_target",
]

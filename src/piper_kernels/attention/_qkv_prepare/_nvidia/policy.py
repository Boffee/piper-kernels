"""NVIDIA SM8x/SM12x execution schedules for ``prepare_attention_qkv`` (Triton-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    from ..policy import QKVPrepareSchedule

_PDL_MAX_TOKENS = 16
# Target ~512 elements (~2 KiB BF16 read+write) per CTA so high-bandwidth NVIDIA GPUs
# (SM8x/SM12x) avoid GigaThread CTA launch-rate bottlenecks on small head_dim prefills.
_TARGET_ELEMENTS_PER_CTA = 512
_MIN_CTAS_PER_SM = 14
_DEFAULT_SM_COUNT = 64


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses NVIDIA SM8x/SM12x ``prepare_attention_qkv`` schedules."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def _resolve_tokens_per_cta(
    *, total_tokens: int, total_heads: int, head_dim: int, num_sms: int
) -> int:
    if total_tokens <= _PDL_MAX_TOKENS or total_heads <= 0 or head_dim >= _TARGET_ELEMENTS_PER_CTA:
        return 1
    max_tpc = min(8, _TARGET_ELEMENTS_PER_CTA // head_dim)
    target_ctas = max(_DEFAULT_SM_COUNT, num_sms) * _MIN_CTAS_PER_SM
    for tpc in (8, 4, 2):
        if (
            tpc <= max_tpc
            and total_tokens >= tpc
            and (total_tokens // tpc) * total_heads >= target_ctas
        ):
            return tpc
    return 1


def select_schedule(
    target: AcceleratorTarget,
    *,
    total_tokens: int,
    total_heads: int,
    head_dim: int,
    num_sms: int = 0,
) -> QKVPrepareSchedule:
    """Resolve warp count, work-per-CTA grouping, and SM12x PDL policy for NVIDIA GPUs."""
    from ..policy import QKVPrepareSchedule, resolve_num_warps  # noqa: PLC0415

    return QKVPrepareSchedule(
        num_warps=resolve_num_warps(head_dim),
        tokens_per_cta=_resolve_tokens_per_cta(
            total_tokens=total_tokens,
            total_heads=total_heads,
            head_dim=head_dim,
            num_sms=num_sms,
        ),
        use_pdl=target.supports_pdl and 0 < total_tokens <= _PDL_MAX_TOKENS,
    )


__all__ = ["select_schedule", "supports_target"]

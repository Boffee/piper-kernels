"""NVIDIA SM8x/SM12x tuning schema, invariants, and JSON loader for ``prepare_attention_qkv``.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    NUM_WARPS_VALUES,
    TOKENS_PER_CTA_VALUES,
    PrepareConfig,
    PrepareRule,
    match_prepare_config,
    validate_prepare_config,
    validate_prepare_rules,
)


@dataclass(frozen=True, slots=True)
class NvidiaPrepareTuning:
    """Per-GPU NVIDIA ``prepare_attention_qkv`` rule table, occupancy floor, and PDL cap."""

    rules: tuple[PrepareRule, ...]
    pdl_max_tokens: int = 0
    min_ctas_per_sm: int = 14
    default_sm_count: int = 64


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA tuning table for ``prepare_attention_qkv``."""

    prepare: NvidiaPrepareTuning


def clamp_tokens_per_cta(
    tokens_per_cta: int,
    *,
    total_tokens: int,
    total_heads: int,
    num_sms: int,
    min_ctas_per_sm: int,
    default_sm_count: int,
) -> int:
    """Clamp ``tokens_per_cta`` to preserve active tokens and NVIDIA SM CTA occupancy."""
    if tokens_per_cta <= 1 or total_tokens <= 1 or total_heads <= 0:
        return 1
    tpc = tokens_per_cta
    while tpc > total_tokens and tpc > 1:
        tpc //= 2
    if min_ctas_per_sm <= 0:
        return max(1, tpc)
    target_ctas = max(default_sm_count, num_sms) * min_ctas_per_sm
    while tpc > 1 and (total_tokens // tpc) * total_heads < target_ctas:
        tpc //= 2
    return tpc


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA ``qkv_prepare`` table."""
    label = arch or "nvidia"
    prep = tuning.prepare
    if type(prep.pdl_max_tokens) is not int or prep.pdl_max_tokens < 0:
        raise ValueError(f"{label}: pdl_max_tokens must be a non-negative int: {prep}")
    if arch is not None and not arch.startswith("sm12") and prep.pdl_max_tokens > 0:
        raise ValueError(f"{label}: pdl_max_tokens > 0 requires SM12x PDL support: {prep}")
    if type(prep.min_ctas_per_sm) is not int or prep.min_ctas_per_sm < 0:
        raise ValueError(f"{label}: min_ctas_per_sm must be a non-negative int: {prep}")
    if type(prep.default_sm_count) is not int or prep.default_sm_count < 1:
        raise ValueError(f"{label}: default_sm_count must be a positive int: {prep}")
    validate_prepare_rules(prep.rules, label=label)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native NVIDIA SM8x/SM12x ``prepare_attention_qkv``."""
    return target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    if not supports_target(target):
        return None
    if target.is_cuda_capability(12, 1):
        return ARCH_TUNINGS["sm121"]
    if target.is_sm12x:
        return ARCH_TUNINGS["sm120"]
    if target.is_cuda_capability(8, 9):
        return ARCH_TUNINGS["sm89"]
    if target.is_cuda_capability(8, 6):
        return ARCH_TUNINGS["sm86"]
    return ARCH_TUNINGS["sm80"]


__all__ = [
    "ARCH_TUNINGS",
    "NUM_WARPS_VALUES",
    "TOKENS_PER_CTA_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaPrepareTuning",
    "PrepareConfig",
    "PrepareRule",
    "clamp_tokens_per_cta",
    "match_prepare_config",
    "resolve_arch_tuning",
    "supports_target",
    "validate_prepare_config",
    "validate_tuning",
]

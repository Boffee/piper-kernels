"""AMD RDNA4 tuning schema, invariants, and JSON loader for ``prepare_attention_qkv``.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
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
class AmdPrepareTuning:
    """Per-GPU AMD RDNA4 ``prepare_attention_qkv`` rule table."""

    rules: tuple[PrepareRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for ``prepare_attention_qkv``."""

    prepare: AmdPrepareTuning


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD ``qkv_prepare`` table."""
    validate_prepare_rules(tuning.prepare.rules, label=arch or "amd")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native AMD RDNA4 ``prepare_attention_qkv``."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    if not supports_target(target):
        return None
    if target.is_hip_architecture("gfx1200"):
        return ARCH_TUNINGS["gfx1200"]
    return ARCH_TUNINGS["gfx1201"]


__all__ = [
    "ARCH_TUNINGS",
    "NUM_WARPS_VALUES",
    "TOKENS_PER_CTA_VALUES",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdPrepareTuning",
    "PrepareConfig",
    "PrepareRule",
    "match_prepare_config",
    "resolve_arch_tuning",
    "supports_target",
    "validate_prepare_config",
    "validate_tuning",
]

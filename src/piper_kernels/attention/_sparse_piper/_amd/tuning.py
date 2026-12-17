"""AMD RDNA4 tuning schema, matchers, and JSON loader for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
    match_head_dim_rule,
    match_minmax_score_config,
    validate_minmax_score_tuning,
    validate_paired_attention_rules,
)


@dataclass(frozen=True, slots=True)
class AmdAttentionConfig:
    """AMD RDNA4 wave32 Gluon attention workgroup-mode and K64/K128 schedule config."""

    wgp_mode: bool = True
    paired_k128: bool = False


@dataclass(frozen=True, slots=True)
class AmdAttentionRule:
    """First-match RDNA4 attention compiler rule keyed by ``d``."""

    d: int
    cfg: AmdAttentionConfig


@dataclass(frozen=True, slots=True)
class AmdAttentionTuning:
    """Ordered first-match RDNA4 attention rule table."""

    rules: tuple[AmdAttentionRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning profile for Sparse Piper Attention."""

    minmax_score: MinmaxScoreTuning
    attention: AmdAttentionTuning


def match_attention_rule(
    tuning: AmdAttentionTuning,
    *,
    head_dim: int,
) -> AmdAttentionConfig:
    """Return the first ``AmdAttentionConfig`` matching ``head_dim``."""
    return match_head_dim_rule(tuning.rules, head_dim=head_dim, vendor_label="AMD")


def _validate_attention_cfg(cfg: AmdAttentionConfig, label: str) -> None:
    if type(cfg.wgp_mode) is not bool:
        raise ValueError(f"{label}: wgp_mode must be a bool, got {cfg.wgp_mode!r}")


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and hardware invariants for an AMD RDNA4 tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD RDNA4 architecture {arch!r}")
    label = arch or "amd"
    validate_minmax_score_tuning(
        tuning.minmax_score,
        label=f"{label}.minmax_score",
        allow_disabled=False,
        allow_enabled=True,
        require_lds_only_fences=None,
    )
    validate_paired_attention_rules(
        tuning.attention.rules,
        label=f"{label}.attention",
        validate_cfg=_validate_attention_cfg,
    )


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD RDNA4 tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdAttentionConfig",
    "AmdAttentionRule",
    "AmdAttentionTuning",
    "MinmaxScoreConfig",
    "MinmaxScoreRule",
    "MinmaxScoreTuning",
    "match_attention_rule",
    "match_minmax_score_config",
    "resolve_arch_tuning",
    "validate_tuning",
]

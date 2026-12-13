"""AMD RDNA4 tuning schema, matchers, and JSON loader for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    SUPPORTED_TUNING_HEAD_DIMS,
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
    match_minmax_score_config,
    validate_minmax_score_tuning,
)

_AMD_ATTENTION_WARPS = 4
_AMD_ATTENTION_STAGE_VALUES: tuple[int, ...] = (1, 2)
_AMD_WAVES_PER_EU_VALUES: tuple[str | None, ...] = (None, "4,8", "6,8")


@dataclass(frozen=True, slots=True)
class AmdAttentionConfig:
    """AMD RDNA4 wave32 Gluon attention recurrence compiler configuration."""

    num_warps: int
    num_stages: int
    unpinned_warp_pipeline: bool = True
    lds_only_fences: bool = True
    waves_per_eu: str | None = None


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
    for rule in tuning.rules:
        if rule.d == head_dim:
            return rule.cfg
    raise ValueError(f"No AMD attention rule matched head_dim={head_dim}")


def _validate_attention_config(cfg: AmdAttentionConfig, *, label: str) -> None:
    if isinstance(cfg.num_warps, bool) or cfg.num_warps != _AMD_ATTENTION_WARPS:
        raise ValueError(
            f"{label}: num_warps must be {_AMD_ATTENTION_WARPS}, got {cfg.num_warps!r}"
        )
    if isinstance(cfg.num_stages, bool) or cfg.num_stages not in _AMD_ATTENTION_STAGE_VALUES:
        raise ValueError(
            f"{label}: num_stages must be one of {_AMD_ATTENTION_STAGE_VALUES}, "
            f"got {cfg.num_stages!r}"
        )
    if not isinstance(cfg.unpinned_warp_pipeline, bool):
        raise ValueError(f"{label}: unpinned_warp_pipeline must be a bool")
    if not isinstance(cfg.lds_only_fences, bool):
        raise ValueError(f"{label}: lds_only_fences must be a bool")
    if cfg.waves_per_eu not in _AMD_WAVES_PER_EU_VALUES:
        raise ValueError(
            f"{label}: waves_per_eu must be one of {_AMD_WAVES_PER_EU_VALUES}, "
            f"got {cfg.waves_per_eu!r}"
        )


def _validate_attention_tuning(tuning: AmdAttentionTuning, *, label: str) -> None:
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    seen_dims: set[int] = set()
    for idx, rule in enumerate(tuning.rules):
        if rule.d not in SUPPORTED_TUNING_HEAD_DIMS:
            raise ValueError(
                f"{label}.rules[{idx}]: d must be one of {SUPPORTED_TUNING_HEAD_DIMS}, "
                f"got {rule.d!r}"
            )
        _validate_attention_config(rule.cfg, label=f"{label}.rules[{idx}]")
        seen_dims.add(rule.d)
    missing = set(SUPPORTED_TUNING_HEAD_DIMS) - seen_dims
    if missing:
        raise ValueError(f"{label}: missing attention rules for head_dims {sorted(missing)}")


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
    _validate_attention_tuning(tuning.attention, label=f"{label}.attention")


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

"""Triton-free AMD RDNA4 (gfx1200/gfx1201) tuning schemas and tables for dense Piper Attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    HEAD_DIM_VALUES,
    LseMergeConfig,
    validate_head_dim,
    validate_lse_merge_config,
    validate_window_mode,
)
from ..contracts import WINDOW_MODES, WindowMode

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class AmdAttentionConfig:
    """Leaf AMD RDNA4 dense Piper Gluon launch choices for one workload regime."""

    peel_boundary: bool = False
    wgp_mode: bool = True


@dataclass(frozen=True, slots=True)
class AmdAttentionRule:
    """First-match rule over ``(head_dim, window_mode)``."""

    head_dim: int
    cfg: AmdAttentionConfig
    window_mode: str | None = None


@dataclass(frozen=True, slots=True)
class AmdAttentionTuning:
    """Per-architecture AMD RDNA4 dense Piper attention rules."""

    rules: tuple[AmdAttentionRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete AMD per-architecture tuning bundle for dense Piper Attention."""

    attention: AmdAttentionTuning
    lse_merge: LseMergeConfig


def _rule_matches(
    rule: AmdAttentionRule,
    *,
    head_dim: int,
    window_mode: WindowMode,
) -> bool:
    return rule.head_dim == head_dim and (
        rule.window_mode is None or rule.window_mode == window_mode
    )


def match_attention_rule(
    tuning: AmdAttentionTuning,
    *,
    head_dim: int,
    window_mode: WindowMode,
) -> AmdAttentionConfig:
    """Return the first matching ``AmdAttentionConfig`` for ``(head_dim, window_mode)``."""
    for rule in tuning.rules:
        if _rule_matches(rule, head_dim=head_dim, window_mode=window_mode):
            return rule.cfg
    raise ValueError(
        "No matching AMD dense Piper attention rule for "
        f"(head_dim={head_dim}, window_mode={window_mode!r})"
    )


def validate_attention_config(
    cfg: AmdAttentionConfig,
    *,
    window_mode: str | None = None,
    label: str = "amd",
) -> None:
    """Validate peeled-boundary and WGP-mode invariants for one config."""
    if type(cfg.peel_boundary) is not bool:
        raise ValueError(f"{label}: peel_boundary must be bool, got {cfg.peel_boundary!r}")
    if type(cfg.wgp_mode) is not bool:
        raise ValueError(f"{label}: wgp_mode must be bool, got {cfg.wgp_mode!r}")
    if cfg.peel_boundary and window_mode not in ("none", "causal"):
        raise ValueError(
            f"{label}: peel_boundary=True requires window_mode 'none' or 'causal' "
            f"(got window_mode={window_mode!r})"
        )


def validate_tuning(arch_tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate all AMD RDNA4 dense Piper tuning invariants for one architecture table."""
    label = f"piper_attention._amd[{arch or '?'}]"
    attn = arch_tuning.attention
    if not attn.rules:
        raise ValueError(f"{label}: attention.rules must be non-empty")
    for idx, rule in enumerate(attn.rules):
        rule_label = f"{label}.attention.rules[{idx}]"
        validate_head_dim(rule.head_dim, label=rule_label)
        validate_window_mode(rule.window_mode, label=rule_label)
        validate_attention_config(rule.cfg, window_mode=rule.window_mode, label=rule_label)
    for head_dim in HEAD_DIM_VALUES:
        for window_mode in WINDOW_MODES:
            cfg = match_attention_rule(attn, head_dim=head_dim, window_mode=window_mode)
            if window_mode == "windowed" and cfg.peel_boundary:
                raise ValueError(
                    f"{label}: matched peel_boundary=True for window_mode='windowed' "
                    f"at head_dim={head_dim}"
                )
    validate_lse_merge_config(arch_tuning.lse_merge, label=label)


ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)
for _arch_name, _arch_table in ARCH_TUNINGS.items():
    validate_tuning(_arch_table, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the AMD RDNA4 dense Piper tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdAttentionConfig",
    "AmdAttentionRule",
    "AmdAttentionTuning",
    "match_attention_rule",
    "resolve_arch_tuning",
    "validate_attention_config",
    "validate_tuning",
]

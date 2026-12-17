"""Shared Triton-free and torch-free tuning types and matchers for Sparse Piper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

MINMAX_BLOCK_M_VALUES: tuple[int, ...] = (32, 64, 128)
MINMAX_BLOCK_N_VALUES: tuple[int, ...] = (32, 64)
MINMAX_BLOCK_K_VALUES: tuple[int, ...] = (16, 32)
SUPPORTED_TUNING_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)


@dataclass(frozen=True, slots=True)
class MinmaxScoreConfig:
    """Tile dimensions and fence policy for fused FP32 min/max routing scores."""

    block_m: int
    block_n: int
    block_k: int
    lds_only_fences: bool = False


@dataclass(frozen=True, slots=True)
class MinmaxScoreRule:
    """First-match rule selecting a min/max score config by ``query_blocks``."""

    cfg: MinmaxScoreConfig | None
    max_query_blocks: int | None = None


@dataclass(frozen=True, slots=True)
class MinmaxScoreTuning:
    """Ordered first-match rule table for fused FP32 min/max routing scores."""

    rules: tuple[MinmaxScoreRule, ...]


def match_minmax_score_config(
    tuning: MinmaxScoreTuning,
    *,
    query_blocks: int,
) -> MinmaxScoreConfig | None:
    """Return the first ``MinmaxScoreConfig`` (or ``None``) matching ``query_blocks``."""
    for rule in tuning.rules:
        if rule.max_query_blocks is None or query_blocks <= rule.max_query_blocks:
            return rule.cfg
    raise ValueError(f"No minmax_score rule matched query_blocks={query_blocks}")


def validate_minmax_score_config(
    cfg: MinmaxScoreConfig,
    *,
    label: str,
    require_lds_only_fences: bool | None = None,
) -> None:
    """Validate physical tile and fence invariants for a fused min/max score config."""
    if cfg.block_m not in MINMAX_BLOCK_M_VALUES:
        raise ValueError(
            f"{label}: block_m must be one of {MINMAX_BLOCK_M_VALUES}, got {cfg.block_m}"
        )
    if cfg.block_n not in MINMAX_BLOCK_N_VALUES:
        raise ValueError(
            f"{label}: block_n must be one of {MINMAX_BLOCK_N_VALUES}, got {cfg.block_n}"
        )
    if cfg.block_k not in MINMAX_BLOCK_K_VALUES:
        raise ValueError(
            f"{label}: block_k must be one of {MINMAX_BLOCK_K_VALUES}, got {cfg.block_k}"
        )
    if not isinstance(cfg.lds_only_fences, bool):
        raise ValueError(f"{label}: lds_only_fences must be a bool, got {cfg.lds_only_fences!r}")
    if require_lds_only_fences is not None and cfg.lds_only_fences is not require_lds_only_fences:
        raise ValueError(
            f"{label}: lds_only_fences must be {require_lds_only_fences}, got {cfg.lds_only_fences}"
        )


def validate_minmax_score_tuning(
    tuning: MinmaxScoreTuning,
    *,
    label: str,
    allow_disabled: bool,
    allow_enabled: bool = True,
    require_lds_only_fences: bool | None = None,
) -> None:
    """Validate completeness and config invariants for a ``MinmaxScoreTuning`` table."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    if tuning.rules[-1].max_query_blocks is not None:
        raise ValueError(f"{label}: final rule must be a catch-all with max_query_blocks=None")
    for idx, rule in enumerate(tuning.rules):
        if rule.max_query_blocks is not None and (
            isinstance(rule.max_query_blocks, bool) or rule.max_query_blocks < 1
        ):
            raise ValueError(
                f"{label}.rules[{idx}]: max_query_blocks must be >= 1, "
                f"got {rule.max_query_blocks!r}"
            )
        if rule.cfg is None:
            if not allow_disabled:
                raise ValueError(f"{label}.rules[{idx}]: disabled minmax_score is not allowed")
        else:
            if not allow_enabled:
                raise ValueError(f"{label}.rules[{idx}]: fused minmax_score is not enabled")
            validate_minmax_score_config(
                rule.cfg,
                label=f"{label}.rules[{idx}]",
                require_lds_only_fences=require_lds_only_fences,
            )


class _PairedAttentionCfg(Protocol):
    @property
    def paired_k128(self) -> bool: ...


_CfgT = TypeVar("_CfgT", bound=_PairedAttentionCfg)
_CfgT_co = TypeVar("_CfgT_co", bound=_PairedAttentionCfg, covariant=True)


class _HeadDimRule(Protocol[_CfgT_co]):
    @property
    def d(self) -> int: ...

    @property
    def cfg(self) -> _CfgT_co: ...


def match_head_dim_rule(
    rules: Sequence[_HeadDimRule[_CfgT]],
    *,
    head_dim: int,
    vendor_label: str,
) -> _CfgT:
    """Return the first attention config matching ``head_dim``."""
    for rule in rules:
        if rule.d == head_dim:
            return rule.cfg
    raise ValueError(f"No {vendor_label} attention rule matched head_dim={head_dim}")


def validate_paired_attention_rules(
    rules: Sequence[_HeadDimRule[_CfgT]],
    *,
    label: str,
    validate_cfg: Callable[[_CfgT, str], None] | None = None,
) -> None:
    """Validate completeness and shared ``paired_k128`` invariants for head-dim attention rules."""
    if not rules:
        raise ValueError(f"{label}: rules must be non-empty")
    seen_dims: set[int] = set()
    for idx, rule in enumerate(rules):
        rule_label = f"{label}.rules[{idx}]"
        if rule.d not in SUPPORTED_TUNING_HEAD_DIMS:
            raise ValueError(
                f"{rule_label}: d must be one of {SUPPORTED_TUNING_HEAD_DIMS}, got {rule.d!r}"
            )
        cfg = rule.cfg
        if type(cfg.paired_k128) is not bool:
            raise ValueError(f"{rule_label}: paired_k128 must be a bool, got {cfg.paired_k128!r}")
        if cfg.paired_k128 and rule.d == 256:
            raise ValueError(f"{rule_label}: paired_k128=True is unsupported for d=256")
        if validate_cfg is not None:
            validate_cfg(cfg, rule_label)
        seen_dims.add(rule.d)
    missing = set(SUPPORTED_TUNING_HEAD_DIMS) - seen_dims
    if missing:
        raise ValueError(f"{label}: missing attention rules for head_dims {sorted(missing)}")


__all__ = [
    "MINMAX_BLOCK_K_VALUES",
    "MINMAX_BLOCK_M_VALUES",
    "MINMAX_BLOCK_N_VALUES",
    "SUPPORTED_TUNING_HEAD_DIMS",
    "MinmaxScoreConfig",
    "MinmaxScoreRule",
    "MinmaxScoreTuning",
    "match_head_dim_rule",
    "match_minmax_score_config",
    "validate_minmax_score_config",
    "validate_minmax_score_tuning",
    "validate_paired_attention_rules",
]

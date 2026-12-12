"""Shared Triton-free tuning config, rule matcher, and validation for ``qkv_prepare``."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import MAX_HEAD_DIM

NUM_WARPS_VALUES: tuple[int, ...] = (1, 2, 4, 8)
TOKENS_PER_CTA_VALUES: tuple[int, ...] = (1, 2, 4, 8)


@dataclass(frozen=True, slots=True)
class PrepareConfig:
    """Static leaf launch knobs for one ``prepare_attention_qkv`` regime."""

    num_warps: int
    tokens_per_cta: int = 1


@dataclass(frozen=True, slots=True)
class PrepareRule:
    """First-match workload rule over ``(head_dim <= max_head_dim, total_tokens <= max_tokens)``."""

    cfg: PrepareConfig
    max_head_dim: int | None = None
    max_tokens: int | None = None


def validate_prepare_config(cfg: PrepareConfig, *, label: str) -> None:
    """Validate physical warp and token-grouping bounds for one ``PrepareConfig``."""
    if type(cfg.num_warps) is not int or cfg.num_warps not in NUM_WARPS_VALUES:
        raise ValueError(f"{label}: num_warps must be 1, 2, 4, or 8, got {cfg.num_warps!r}")
    if type(cfg.tokens_per_cta) is not int or cfg.tokens_per_cta not in TOKENS_PER_CTA_VALUES:
        raise ValueError(
            f"{label}: tokens_per_cta must be 1, 2, 4, or 8, got {cfg.tokens_per_cta!r}"
        )


def validate_prepare_rules(rules: tuple[PrepareRule, ...], *, label: str) -> None:
    """Validate physical, ABI, and completeness invariants for a ``PrepareRule`` table."""
    if not rules:
        raise ValueError(f"{label}: prepare.rules must be non-empty")
    for rule in rules:
        if rule.max_head_dim is not None and (
            type(rule.max_head_dim) is not int
            or not (2 <= rule.max_head_dim <= MAX_HEAD_DIM)
            or rule.max_head_dim % 2 != 0
        ):
            raise ValueError(
                f"{label}: PrepareRule max_head_dim must be an even int in [2, {MAX_HEAD_DIM}], "
                f"got {rule.max_head_dim!r}"
            )
        if rule.max_tokens is not None and (
            type(rule.max_tokens) is not int or rule.max_tokens < 1
        ):
            raise ValueError(
                f"{label}: PrepareRule max_tokens must be a positive int, got {rule.max_tokens!r}"
            )
        validate_prepare_config(rule.cfg, label=label)
        if rule.max_tokens is not None and rule.cfg.tokens_per_cta > rule.max_tokens:
            raise ValueError(
                f"{label}: tokens_per_cta ({rule.cfg.tokens_per_cta}) cannot exceed rule "
                f"max_tokens ({rule.max_tokens}): {rule}"
            )
    last = rules[-1]
    if last.max_head_dim is not None or last.max_tokens is not None:
        raise ValueError(f"{label}: prepare.rules must end with an unconditional catch-all rule")


def match_prepare_config(
    rules: tuple[PrepareRule, ...],
    *,
    head_dim: int,
    total_tokens: int,
) -> PrepareConfig:
    """Match the first ``PrepareRule`` covering ``(head_dim, total_tokens)``."""
    for rule in rules:
        if (rule.max_head_dim is None or head_dim <= rule.max_head_dim) and (
            rule.max_tokens is None or total_tokens <= rule.max_tokens
        ):
            return rule.cfg
    return rules[-1].cfg


__all__ = [
    "NUM_WARPS_VALUES",
    "TOKENS_PER_CTA_VALUES",
    "PrepareConfig",
    "PrepareRule",
    "match_prepare_config",
    "validate_prepare_config",
    "validate_prepare_rules",
]

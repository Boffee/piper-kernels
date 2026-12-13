"""Triton-free NVIDIA SM8x/SM12x tuning schemas and tables for dense Piper Attention.

Every supported NVIDIA target (SM8x and SM12x) runs the ``cp.async`` Gluon
kernel with per-thread Q/K scales, derived V log-scale bounds, per-chunk FP32
``k_bias`` computed directly from SMEM Q and ``key_center``, and packed UINT8
probability conversion. Ragged lengths reuse one compiled kernel.
"""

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
from ..contracts import BLOCK_M_VALUES, WINDOW_MODES, WindowMode

TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class NvidiaAttentionConfig:
    """Leaf NVIDIA dense Piper Gluon launch choices for one workload regime."""

    block_m: int
    max_registers: int | None = None
    fuse_query_quantization: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaAttentionRule:
    """First-match rule over ``(head_dim, window_mode, quantized_query)``."""

    head_dim: int
    cfg: NvidiaAttentionConfig
    window_mode: str | None = None
    quantized_query: bool | None = None


@dataclass(frozen=True, slots=True)
class NvidiaAttentionTuning:
    """Per-architecture NVIDIA dense Piper attention rules and occupancy flags."""

    rules: tuple[NvidiaAttentionRule, ...]
    supports_quantized_query: bool = False
    output_ctas_per_sm: int = 0


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete NVIDIA per-architecture tuning bundle for dense Piper Attention."""

    attention: NvidiaAttentionTuning
    lse_merge: LseMergeConfig


def _rule_matches(
    rule: NvidiaAttentionRule,
    *,
    head_dim: int,
    window_mode: WindowMode,
    quantized_query: bool,
) -> bool:
    return (
        rule.head_dim == head_dim
        and (rule.window_mode is None or rule.window_mode == window_mode)
        and (rule.quantized_query is None or rule.quantized_query is quantized_query)
    )


def match_attention_rule(
    tuning: NvidiaAttentionTuning,
    *,
    head_dim: int,
    window_mode: WindowMode,
    quantized_query: bool,
) -> NvidiaAttentionConfig:
    """Return the first matching ``NvidiaAttentionConfig`` for ``(head_dim, window_mode, qq)``."""
    for rule in tuning.rules:
        if _rule_matches(
            rule,
            head_dim=head_dim,
            window_mode=window_mode,
            quantized_query=quantized_query,
        ):
            return rule.cfg
    raise ValueError(
        "No matching NVIDIA dense Piper attention rule for "
        f"(head_dim={head_dim}, window_mode={window_mode!r}, quantized_query={quantized_query})"
    )


def validate_attention_config(
    cfg: NvidiaAttentionConfig,
    *,
    quantized_query: bool | None = None,
    label: str = "nvidia",
) -> None:
    """Validate register cap, tile size, and fused-Q invariants for one config."""
    if type(cfg.block_m) is not int or cfg.block_m not in BLOCK_M_VALUES:
        raise ValueError(f"{label}: block_m must be in {BLOCK_M_VALUES}, got {cfg.block_m!r}")
    if cfg.max_registers is not None and (
        type(cfg.max_registers) is not int or not (64 <= cfg.max_registers <= 255)
    ):
        raise ValueError(
            f"{label}: max_registers must be None or int in 64..255, got {cfg.max_registers!r}"
        )
    if type(cfg.fuse_query_quantization) is not bool:
        raise ValueError(
            f"{label}: fuse_query_quantization must be bool, got {cfg.fuse_query_quantization!r}"
        )
    if cfg.fuse_query_quantization and quantized_query is not False:
        raise ValueError(
            f"{label}: fuse_query_quantization=True requires quantized_query=False "
            f"(got quantized_query={quantized_query!r})"
        )


def validate_tuning(arch_tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate all NVIDIA dense Piper tuning invariants for one architecture table."""
    label = f"piper_attention._nvidia[{arch or '?'}]"
    attn = arch_tuning.attention
    if type(attn.supports_quantized_query) is not bool:
        raise ValueError(
            f"{label}: supports_quantized_query must be bool, got {attn.supports_quantized_query!r}"
        )
    if type(attn.output_ctas_per_sm) is not int or attn.output_ctas_per_sm < 0:
        raise ValueError(
            f"{label}: output_ctas_per_sm must be a nonnegative int, "
            f"got {attn.output_ctas_per_sm!r}"
        )
    if not attn.rules:
        raise ValueError(f"{label}: attention.rules must be non-empty")
    for idx, rule in enumerate(attn.rules):
        rule_label = f"{label}.attention.rules[{idx}]"
        validate_head_dim(rule.head_dim, label=rule_label)
        validate_window_mode(rule.window_mode, label=rule_label)
        if rule.quantized_query is not None and type(rule.quantized_query) is not bool:
            raise ValueError(
                f"{rule_label}: quantized_query must be None or bool, got {rule.quantized_query!r}"
            )
        validate_attention_config(
            rule.cfg,
            quantized_query=rule.quantized_query,
            label=rule_label,
        )
    for head_dim in HEAD_DIM_VALUES:
        for window_mode in WINDOW_MODES:
            for quantized_query in (False, True):
                cfg = match_attention_rule(
                    attn,
                    head_dim=head_dim,
                    window_mode=window_mode,
                    quantized_query=quantized_query,
                )
                if quantized_query and cfg.fuse_query_quantization:
                    raise ValueError(
                        f"{label}: matched fuse_query_quantization=True for quantized_query=True "
                        f"at (head_dim={head_dim}, window_mode={window_mode!r})"
                    )
    validate_lse_merge_config(arch_tuning.lse_merge, label=label)


ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = load_arch_tunings(TUNING_DATA_PATH, NvidiaArchTuning)
for _arch_name, _arch_table in ARCH_TUNINGS.items():
    validate_tuning(_arch_table, arch=_arch_name)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the NVIDIA dense Piper tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "NvidiaAttentionConfig",
    "NvidiaAttentionRule",
    "NvidiaAttentionTuning",
    "match_attention_rule",
    "resolve_arch_tuning",
    "validate_attention_config",
    "validate_tuning",
]

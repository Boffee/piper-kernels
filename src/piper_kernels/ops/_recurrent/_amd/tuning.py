"""AMD RDNA4 tuning schemas, invariants, and JSON loader for recurrent operators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from .._tuning import (
    GDN_BLOCK_V_VALUES,
    GDN_WARP_COUNTS,
    Conv1dConfig,
    Conv1dRule,
    Conv1dTuning,
    GdnChunkConfig,
    GdnChunkRule,
    GdnChunkTuning,
    match_conv1d_config,
    match_gdn_chunk_config,
    next_pow2,
    validate_conv1d_tuning,
    validate_gdn_chunk_tuning,
)

_RECURRENT_BLOCK_K_VALUES: tuple[int, ...] = (16, 32, 64, 128, 256)


@dataclass(frozen=True, slots=True)
class AmdGdnRecurrentConfig:
    """AMD RDNA4 leaf launch knobs for one ``(block_k, seq_len)`` bucket of recurrent GDN."""

    block_v: int
    num_warps: int
    prefer_full_rms_norm: bool = True
    fuse_norm_split_v: bool = False


@dataclass(frozen=True, slots=True)
class AmdGdnRecurrentRule:
    """First-match ``(block_k, seq_len)`` rule selecting an ``AmdGdnRecurrentConfig``."""

    cfg: AmdGdnRecurrentConfig
    max_block_k: int | None = None
    max_seq_len: int | None = None


@dataclass(frozen=True, slots=True)
class AmdGdnRecurrentTuning:
    """Per-GPU AMD RDNA4 recurrent GDN decode tuning table."""

    rms_norm_max_d_v: int
    rules: tuple[AmdGdnRecurrentRule, ...]


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD RDNA4 tuning table for recurrent operators."""

    conv1d: Conv1dTuning
    gdn_recurrent: AmdGdnRecurrentTuning
    gdn_chunk: GdnChunkTuning


def _validate_recurrent_config(cfg: AmdGdnRecurrentConfig, *, label: str) -> None:
    if type(cfg.block_v) is not int or cfg.block_v not in GDN_BLOCK_V_VALUES:
        raise ValueError(f"{label}: block_v must be in {GDN_BLOCK_V_VALUES}, got {cfg.block_v!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in GDN_WARP_COUNTS:
        raise ValueError(f"{label}: num_warps must be in {GDN_WARP_COUNTS}, got {cfg.num_warps!r}")
    if not isinstance(cfg.prefer_full_rms_norm, bool):
        raise ValueError(
            f"{label}: prefer_full_rms_norm must be a bool, got {cfg.prefer_full_rms_norm!r}"
        )
    if not isinstance(cfg.fuse_norm_split_v, bool):
        raise ValueError(
            f"{label}: fuse_norm_split_v must be a bool, got {cfg.fuse_norm_split_v!r}"
        )


def _validate_recurrent_tuning(tuning: AmdGdnRecurrentTuning, *, label: str) -> None:
    if type(tuning.rms_norm_max_d_v) is not int or tuning.rms_norm_max_d_v not in (0, 32, 64, 128):
        raise ValueError(
            f"{label}: rms_norm_max_d_v must be in (0, 32, 64, 128), "
            f"got {tuning.rms_norm_max_d_v!r}"
        )
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    for rule in tuning.rules:
        if rule.max_block_k is not None and (
            type(rule.max_block_k) is not int or rule.max_block_k not in _RECURRENT_BLOCK_K_VALUES
        ):
            raise ValueError(
                f"{label}: max_block_k must be in {_RECURRENT_BLOCK_K_VALUES} or None, "
                f"got {rule.max_block_k!r}"
            )
        if rule.max_seq_len is not None and (
            type(rule.max_seq_len) is not int or rule.max_seq_len < 1
        ):
            raise ValueError(
                f"{label}: max_seq_len must be a positive int or None, got {rule.max_seq_len!r}"
            )
        _validate_recurrent_config(rule.cfg, label=label)
    last = tuning.rules[-1]
    if last.max_block_k is not None or last.max_seq_len is not None:
        raise ValueError(f"{label}: rules must end with an unconditional catch-all rule")


def match_gdn_recurrent_config(
    rules: tuple[AmdGdnRecurrentRule, ...],
    *,
    block_k: int,
    seq_len: int,
) -> AmdGdnRecurrentConfig:
    """Match the first ``AmdGdnRecurrentRule`` covering ``(block_k, seq_len)``."""
    for rule in rules:
        if (rule.max_block_k is None or block_k <= rule.max_block_k) and (
            rule.max_seq_len is None or seq_len <= rule.max_seq_len
        ):
            return rule.cfg
    return rules[-1].cfg


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an AMD recurrent tuning table."""
    if arch is not None and arch not in SUPPORTED_AMD_ARCHITECTURES:
        raise ValueError(f"Unsupported AMD architecture {arch!r}")
    label = arch or "amd"
    validate_conv1d_tuning(tuning.conv1d, label=f"{label}.conv1d")
    _validate_recurrent_tuning(tuning.gdn_recurrent, label=f"{label}.gdn_recurrent")
    validate_gdn_chunk_tuning(tuning.gdn_chunk, label=f"{label}.gdn_chunk")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "AmdArchTuning",
    "AmdGdnRecurrentConfig",
    "AmdGdnRecurrentRule",
    "AmdGdnRecurrentTuning",
    "Conv1dConfig",
    "Conv1dRule",
    "Conv1dTuning",
    "GdnChunkConfig",
    "GdnChunkRule",
    "GdnChunkTuning",
    "match_conv1d_config",
    "match_gdn_chunk_config",
    "match_gdn_recurrent_config",
    "next_pow2",
    "resolve_arch_tuning",
    "validate_tuning",
]

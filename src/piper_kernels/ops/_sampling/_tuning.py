"""Shared Triton-free tuning schemas, validation helpers, and chunk math for sampling."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import MAX_VOCAB_CHUNKS, MIN_CHUNK_ELEMS

WARP_COUNTS: tuple[int, ...] = (1, 2, 4, 8, 16)
BLOCK_V_VALUES: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Shared 2-pass histogram-pruned vocabulary pipeline tuning knobs."""

    block_v: int
    ctas_per_sm: int
    stage1_warps: int
    compact_warps: int
    reduce_warps: int


@dataclass(frozen=True, slots=True)
class FallbackConfig:
    """Shared exact radix/CDF fallback tuning knobs."""

    block_v: int
    warps: int


def validate_pipeline_config(cfg: PipelineConfig, *, label: str = "pipeline") -> None:
    """Validate physical and ABI invariants for a ``PipelineConfig``."""
    if type(cfg.block_v) is not int or cfg.block_v not in BLOCK_V_VALUES:
        raise ValueError(f"{label}: block_v must be in {BLOCK_V_VALUES}, got {cfg.block_v!r}")
    if type(cfg.ctas_per_sm) is not int or not (1 <= cfg.ctas_per_sm <= 32):
        raise ValueError(f"{label}: ctas_per_sm must be an int in [1, 32], got {cfg.ctas_per_sm!r}")
    for field_name, val in (
        ("stage1_warps", cfg.stage1_warps),
        ("compact_warps", cfg.compact_warps),
        ("reduce_warps", cfg.reduce_warps),
    ):
        if type(val) is not int or val not in WARP_COUNTS:
            raise ValueError(f"{label}: {field_name} must be in {WARP_COUNTS}, got {val!r}")


def validate_fallback_config(cfg: FallbackConfig, *, label: str = "fallback") -> None:
    """Validate physical and ABI invariants for a ``FallbackConfig``."""
    if type(cfg.block_v) is not int or cfg.block_v not in BLOCK_V_VALUES:
        raise ValueError(f"{label}: block_v must be in {BLOCK_V_VALUES}, got {cfg.block_v!r}")
    if type(cfg.warps) is not int or cfg.warps not in WARP_COUNTS:
        raise ValueError(f"{label}: warps must be in {WARP_COUNTS}, got {cfg.warps!r}")


def compute_num_chunks(
    pipeline: PipelineConfig,
    *,
    num_rows: int,
    vocab_size: int,
    sm_count: int,
) -> int:
    """Choose per-row chunk count to saturate SMs/WGPs while keeping chunks >= MIN_CHUNK_ELEMS."""
    eff_rows = max(1, num_rows)
    eff_sms = max(1, sm_count)
    max_by_vocab = max(1, (vocab_size + MIN_CHUNK_ELEMS - 1) // MIN_CHUNK_ELEMS)
    target_chunks = max(1, (pipeline.ctas_per_sm * eff_sms + eff_rows - 1) // eff_rows)
    return min(MAX_VOCAB_CHUNKS, max_by_vocab, target_chunks)


__all__ = [
    "BLOCK_V_VALUES",
    "WARP_COUNTS",
    "FallbackConfig",
    "PipelineConfig",
    "compute_num_chunks",
    "validate_fallback_config",
    "validate_pipeline_config",
]

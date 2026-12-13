"""Shared Triton-free tuning config and validation helpers for dense Piper Attention."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import WINDOW_MODES

HEAD_DIM_VALUES: tuple[int, ...] = (64, 128)
LSE_MERGE_NUM_WARPS_VALUES: tuple[int, ...] = (1, 2, 4, 8)


@dataclass(frozen=True, slots=True)
class LseMergeConfig:
    """Static launch knobs for the shared multi-wave LSE merge kernel."""

    num_warps: int = 4


def validate_head_dim(head_dim: int, *, label: str) -> None:
    """Validate that a dense Piper tuning rule targets head_dim 64 or 128."""
    if type(head_dim) is not int or head_dim not in HEAD_DIM_VALUES:
        raise ValueError(f"{label}: head_dim must be 64 or 128, got {head_dim!r}")


def validate_window_mode(window_mode: str | None, *, label: str) -> None:
    """Validate that a dense Piper tuning rule window_mode is None or canonical."""
    if window_mode is not None and (
        type(window_mode) is not str or window_mode not in WINDOW_MODES
    ):
        raise ValueError(
            f"{label}: window_mode must be None or one of {WINDOW_MODES}, got {window_mode!r}"
        )


def validate_lse_merge_config(cfg: LseMergeConfig, *, label: str) -> None:
    """Validate warp count bounds for one ``LseMergeConfig``."""
    if type(cfg.num_warps) is not int or cfg.num_warps not in LSE_MERGE_NUM_WARPS_VALUES:
        raise ValueError(
            f"{label}: lse_merge.num_warps must be in {LSE_MERGE_NUM_WARPS_VALUES}, "
            f"got {cfg.num_warps!r}"
        )


__all__ = [
    "HEAD_DIM_VALUES",
    "LSE_MERGE_NUM_WARPS_VALUES",
    "LseMergeConfig",
    "validate_head_dim",
    "validate_lse_merge_config",
    "validate_window_mode",
]

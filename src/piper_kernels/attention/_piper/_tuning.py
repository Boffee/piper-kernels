"""Shared Triton-free tuning validation helpers for dense Piper Attention."""

from __future__ import annotations

from .contracts import WINDOW_MODES

HEAD_DIM_VALUES: tuple[int, ...] = (64, 128, 256)


def validate_head_dim(head_dim: int, *, label: str) -> None:
    """Validate that a dense Piper tuning rule targets head_dim 64, 128, or 256."""
    if type(head_dim) is not int or head_dim not in HEAD_DIM_VALUES:
        raise ValueError(f"{label}: head_dim must be 64, 128, or 256, got {head_dim!r}")


def validate_window_mode(window_mode: str | None, *, label: str) -> None:
    """Validate that a dense Piper tuning rule window_mode is None or canonical."""
    if window_mode is not None and (
        type(window_mode) is not str or window_mode not in WINDOW_MODES
    ):
        raise ValueError(
            f"{label}: window_mode must be None or one of {WINDOW_MODES}, got {window_mode!r}"
        )


__all__ = [
    "HEAD_DIM_VALUES",
    "validate_head_dim",
    "validate_window_mode",
]

"""Leaf Triton-free window and execution-plan contracts for dense Piper Attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

type WindowMode = Literal["none", "causal", "windowed"]

BLOCK_M_VALUES = (64, 128)


def resolve_window_mode(is_causal: bool, window_mode: WindowMode | None) -> WindowMode:
    """Return explicit ``window_mode`` or infer ``'causal'``/``'none'`` from ``is_causal``."""
    return ("causal" if is_causal else "none") if window_mode is None else window_mode


@dataclass(frozen=True, slots=True)
class PiperAttentionExecutionPlan:
    """Host-side launch choices for NVIDIA dense Piper Attention."""

    block_m: int
    max_registers: int | None = None
    fuse_query_quantization: bool = False
    output_ctas_per_sm: int = 0

    def __post_init__(self) -> None:
        if self.block_m not in BLOCK_M_VALUES:
            raise ValueError("Piper Attention block_m must be 64 or 128")
        if self.max_registers is not None and (
            isinstance(self.max_registers, bool)
            or not isinstance(self.max_registers, int)
            or not 64 <= self.max_registers <= 255
        ):
            raise ValueError("Piper Attention max_registers must be None or an integer in 64..255")
        if (
            isinstance(self.output_ctas_per_sm, bool)
            or not isinstance(self.output_ctas_per_sm, int)
            or self.output_ctas_per_sm < 0
        ):
            raise ValueError("Piper Attention output_ctas_per_sm must be a nonnegative integer")

    def as_dict(self) -> dict[str, object]:
        """Return execution choices as serializable benchmark metadata."""
        return asdict(self)


__all__ = [
    "BLOCK_M_VALUES",
    "PiperAttentionExecutionPlan",
    "WindowMode",
    "resolve_window_mode",
]

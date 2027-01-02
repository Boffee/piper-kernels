"""Direct format-polymorphic single- and multi-stream projected attention operators."""

from __future__ import annotations

from ._specs import AttentionStream
from .ops import joint_projected_attention, projected_attention

__all__ = ["AttentionStream", "joint_projected_attention", "projected_attention"]

"""Offload-first unquantized and quantized MoE FFN operators over 3-D slot weights."""

from __future__ import annotations

from .ops import moe_ffn

__all__ = ["moe_ffn"]

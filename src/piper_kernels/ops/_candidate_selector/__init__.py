"""Fused GPU pairwise candidate path selector for block-diffusion speculative decoding."""

from __future__ import annotations

from .ops import candidate_selector

__all__ = ["candidate_selector"]

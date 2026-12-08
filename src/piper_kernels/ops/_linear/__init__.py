"""Optimized linear operators and reusable prepared-input projections."""

from ._ops import (
    LinearProjectionSpec,
    PreparedActivation,
    PreparedActivationFormat,
    linear,
    linear_projections,
    prepare_input,
)

__all__ = [
    "LinearProjectionSpec",
    "PreparedActivation",
    "PreparedActivationFormat",
    "linear",
    "linear_projections",
    "prepare_input",
]

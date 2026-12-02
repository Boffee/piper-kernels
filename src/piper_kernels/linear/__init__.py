"""Optimized linear operators and reusable prepared-input projections."""

from ._ops import (
    LinearProjectionSpec,
    PreparedLinearFormat,
    PreparedLinearInput,
    linear_prepared,
    linear_projections,
    prepare_linear_input,
)

__all__ = [
    "LinearProjectionSpec",
    "PreparedLinearFormat",
    "PreparedLinearInput",
    "linear_prepared",
    "linear_projections",
    "prepare_linear_input",
]

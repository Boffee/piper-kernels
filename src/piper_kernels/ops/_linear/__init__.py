"""Optimized linear operators and reusable prepared-input projections."""

from ._ops import (
    LinearProjectionSpec,
    PreparedInput,
    PreparedInputFormat,
    linear_prepared,
    linear_projections,
    prepare_input,
)

__all__ = [
    "LinearProjectionSpec",
    "PreparedInput",
    "PreparedInputFormat",
    "linear_prepared",
    "linear_projections",
    "prepare_input",
]

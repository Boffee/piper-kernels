"""Optimized linear operators and reusable prepared-input projections."""

from piper_kernels._input_activations import PreparedActivation

from ._ops import (
    LinearProjectionSpec,
    linear,
    linear_projections,
    prepare_input,
)

__all__ = [
    "LinearProjectionSpec",
    "PreparedActivation",
    "linear",
    "linear_projections",
    "prepare_input",
]

"""Layer 0 residual-update validation, dispatch, and operand exports."""

from __future__ import annotations

from .dispatch import (
    apply_optional_residual,
    apply_residual_add,
    apply_residual_add_triton,
    build_fused_residual,
    can_use_fused_residual,
    prepare_residual_target,
)
from .validation import ResidualAdd, ReusableUpdate, validate_residual_add

__all__ = [
    "ResidualAdd",
    "ReusableUpdate",
    "apply_optional_residual",
    "apply_residual_add",
    "apply_residual_add_triton",
    "build_fused_residual",
    "can_use_fused_residual",
    "prepare_residual_target",
    "validate_residual_add",
]

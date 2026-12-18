"""Layer 0 generalized RMSNorm validation, reference, dispatch, and kernel exports.

Shared across ``ops/`` (public ``rms_norm``, fused ``prepare_input``) and
``collectives/`` (``all_reduce`` epilogue fallback) so every domain uses one
exact mathematical and validation contract without crossing layer boundaries.
"""

from __future__ import annotations

from .dispatch import (
    can_launch_rms_norm,
    collapse_1d_elem_stride,
    collapse_2d_row_stride,
    collapse_outer_dims,
    collapse_outer_dims_with_residual,
    rms_norm,
    rms_norm_impl,
    rms_norm_triton,
)
from .kernels import rms_norm_kernel
from .reference import (
    NormGateType,
    ResidualScaleMode,
    apply_rms_norm_reference,
    rms_norm_reference,
)
from .validation import (
    Norm,
    NormName,
    validate_norm_instance,
    validate_rms_norm,
    validate_rms_norm_residual,
)

__all__ = [
    "Norm",
    "NormGateType",
    "NormName",
    "ResidualScaleMode",
    "apply_rms_norm_reference",
    "can_launch_rms_norm",
    "collapse_1d_elem_stride",
    "collapse_2d_row_stride",
    "collapse_outer_dims",
    "collapse_outer_dims_with_residual",
    "rms_norm",
    "rms_norm_impl",
    "rms_norm_kernel",
    "rms_norm_reference",
    "rms_norm_triton",
    "validate_norm_instance",
    "validate_rms_norm",
    "validate_rms_norm_residual",
]

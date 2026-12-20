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
from .kernels import (
    apply_rms_norm_residual_tile,
    apply_rms_scale_and_gate,
    compute_row_inv_rms_two_pass,
    eval_norm_gate,
    load_scaled_optional_residual_tile,
    rms_norm_kernel,
)
from .reference import NormGateType, rms_norm_reference
from .validation import (
    InputNormLaunchArgs,
    Norm,
    NormName,
    unpack_input_norm_launch_args,
    validate_input_norm,
    validate_norm_instance,
    validate_rms_norm,
    validate_rms_norm_residual,
    validate_rms_norm_weight,
)

__all__ = [
    "InputNormLaunchArgs",
    "Norm",
    "NormGateType",
    "NormName",
    "apply_rms_norm_residual_tile",
    "apply_rms_scale_and_gate",
    "can_launch_rms_norm",
    "collapse_1d_elem_stride",
    "collapse_2d_row_stride",
    "collapse_outer_dims",
    "collapse_outer_dims_with_residual",
    "compute_row_inv_rms_two_pass",
    "eval_norm_gate",
    "load_scaled_optional_residual_tile",
    "rms_norm",
    "rms_norm_impl",
    "rms_norm_kernel",
    "rms_norm_reference",
    "rms_norm_triton",
    "unpack_input_norm_launch_args",
    "validate_input_norm",
    "validate_norm_instance",
    "validate_rms_norm",
    "validate_rms_norm_residual",
    "validate_rms_norm_weight",
]

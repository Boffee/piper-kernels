"""Layer 0 generalized normalization validation, reference, dispatch, and kernel exports.

Shared across ``ops/`` (public ``norm``, fused ``prepare_input`` / ``linear_projections``)
and ``collectives/`` (``all_reduce`` epilogue fallback) so every domain uses one exact
mathematical and validation contract without crossing layer boundaries.
"""

from __future__ import annotations

from .dispatch import (
    ModLaunchPlan,
    apply_grouped_norm,
    can_launch_norm,
    collapse_1d_elem_stride,
    collapse_2d_row_stride,
    collapse_outer_dims_with_residual,
    norm,
    norm_impl,
    norm_triton,
    plan_mod_launch,
    require_norm_device,
    slice_norm_rows,
    slice_seq_norm,
)
from .kernels import (
    apply_norm_affine_and_post,
    apply_norm_residual_tile,
    apply_norm_weight,
    compute_row_stats_two_pass,
    eval_norm_gate,
    load_norm_gate_act,
    load_scaled_optional_residual_tile,
    norm_kernel,
    resolve_mod_row_offsets,
)
from .reference import (
    NormGateType,
    apply_core_norm,
    apply_grouped_norm_reference,
    norm_reference,
)
from .validation import (
    InputNormLaunchArgs,
    Norm,
    NormName,
    norm_per_group_dim,
    norm_row_alignment,
    unflatten_grouped_in_row,
    unpack_input_norm_launch_args,
    validate_grouped_input_norm,
    validate_input_norm,
    validate_norm,
    validate_norm_instance,
    validate_norm_residual,
    validate_norm_weight,
)

__all__ = [
    "InputNormLaunchArgs",
    "ModLaunchPlan",
    "Norm",
    "NormGateType",
    "NormName",
    "apply_core_norm",
    "apply_grouped_norm",
    "apply_grouped_norm_reference",
    "apply_norm_affine_and_post",
    "apply_norm_residual_tile",
    "apply_norm_weight",
    "can_launch_norm",
    "collapse_1d_elem_stride",
    "collapse_2d_row_stride",
    "collapse_outer_dims_with_residual",
    "compute_row_stats_two_pass",
    "eval_norm_gate",
    "load_norm_gate_act",
    "load_scaled_optional_residual_tile",
    "norm",
    "norm_impl",
    "norm_kernel",
    "norm_per_group_dim",
    "norm_reference",
    "norm_row_alignment",
    "norm_triton",
    "plan_mod_launch",
    "require_norm_device",
    "resolve_mod_row_offsets",
    "slice_norm_rows",
    "slice_seq_norm",
    "unflatten_grouped_in_row",
    "unpack_input_norm_launch_args",
    "validate_grouped_input_norm",
    "validate_input_norm",
    "validate_norm",
    "validate_norm_instance",
    "validate_norm_residual",
    "validate_norm_weight",
]

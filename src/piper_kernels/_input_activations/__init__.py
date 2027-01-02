"""Portable activations that linear, FFN, and MoE operators can fuse during execution.

Import ``piper_kernels._input_activations.kernels`` for Triton activation primitives
and ``piper_kernels._input_activations.gated_rounding`` for Gluon SwiGLU / rounding primitives.
"""

from __future__ import annotations

from .activations import (
    DEFAULT_SWIGLU_ACTIVATION,
    LOGICAL_DTYPE_KINDS,
    Activation,
    InputActivation,
    PreparedActivation,
    PreparedActivationFormat,
    activation_kernel_kwargs,
    activation_name,
    activation_width,
    apply_activation,
    pack_activation_op_params,
    parse_activation,
    slice_prepared_seq,
    validate_activation_args,
    validate_activation_op_args,
)

__all__ = [
    "DEFAULT_SWIGLU_ACTIVATION",
    "LOGICAL_DTYPE_KINDS",
    "Activation",
    "InputActivation",
    "PreparedActivation",
    "PreparedActivationFormat",
    "activation_kernel_kwargs",
    "activation_name",
    "activation_width",
    "apply_activation",
    "pack_activation_op_params",
    "parse_activation",
    "slice_prepared_seq",
    "validate_activation_args",
    "validate_activation_op_args",
]

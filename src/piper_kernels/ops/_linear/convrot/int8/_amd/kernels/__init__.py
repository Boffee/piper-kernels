"""Pure GPU compute kernels for AMD RDNA4 ConvRot INT8 linear."""

from .paired import (
    LOG2E_FLOAT,
    _amd_fast_swiglu,
    _amd_rcp_f32,
    _fence_register_value,
    _paired_int8_matmul_kernel,
)
from .residual import _amd_int8_residual_matmul_kernel, _store_amd_residual_half

__all__ = [
    "LOG2E_FLOAT",
    "_amd_fast_swiglu",
    "_amd_int8_residual_matmul_kernel",
    "_amd_rcp_f32",
    "_fence_register_value",
    "_paired_int8_matmul_kernel",
    "_store_amd_residual_half",
]

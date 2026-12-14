"""Pure AMD Gluon GPU compute kernels for ConvRot Trellis linear (zero torch/host glue)."""

from .gemm import trellis_w8a8_gemm_amd_kernel
from .gemv import trellis_int8_dot4_gemv_amd_kernel, trellis_int8_dot4_multi_gemv_amd_kernel
from .gemv_fused import trellis_fused_rotquant_gemv_amd_kernel
from .gemv_multiwarp import (
    trellis_int8_dot4_lds_gemv_amd_kernel,
    trellis_int8_dot4_multi_lds_gemv_amd_kernel,
    trellis_int8_dot4_splitk_gemv_amd_kernel,
)

__all__ = [
    "trellis_fused_rotquant_gemv_amd_kernel",
    "trellis_int8_dot4_gemv_amd_kernel",
    "trellis_int8_dot4_lds_gemv_amd_kernel",
    "trellis_int8_dot4_multi_gemv_amd_kernel",
    "trellis_int8_dot4_multi_lds_gemv_amd_kernel",
    "trellis_int8_dot4_splitk_gemv_amd_kernel",
    "trellis_w8a8_gemm_amd_kernel",
]

"""Pure AMD Gluon GPU compute kernels for ConvRot Trellis linear (zero torch/host glue)."""

from .fused_rotquant_gemv import trellis_fused_rotquant_gemv_kernel
from .gemv_int8 import trellis_int8_dot4_gemv_kernel, trellis_int8_dot4_multi_gemv_kernel
from .gemv_multiwarp import (
    trellis_int8_dot4_lds_gemv_kernel,
    trellis_int8_dot4_multi_lds_gemv_kernel,
    trellis_int8_dot4_splitk_gemv_kernel,
)
from .gluon import trellis_gluon_w8a8_kernel

__all__ = [
    "trellis_fused_rotquant_gemv_kernel",
    "trellis_gluon_w8a8_kernel",
    "trellis_int8_dot4_gemv_kernel",
    "trellis_int8_dot4_lds_gemv_kernel",
    "trellis_int8_dot4_multi_gemv_kernel",
    "trellis_int8_dot4_multi_lds_gemv_kernel",
    "trellis_int8_dot4_splitk_gemv_kernel",
]

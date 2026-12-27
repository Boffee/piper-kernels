"""Pure NVIDIA Gluon GPU compute kernels for ConvRot Trellis linear (zero torch/host glue)."""

from .gemm import trellis_w8a8_gemm_nvidia_kernel, trellis_w8a8_multi_gemm_nvidia_kernel
from .gemv import trellis_dp4a_w8a8_gemv_nvidia_kernel, trellis_dp4a_w8a8_multi_gemv_nvidia_kernel

__all__ = [
    "trellis_dp4a_w8a8_gemv_nvidia_kernel",
    "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel",
    "trellis_w8a8_gemm_nvidia_kernel",
    "trellis_w8a8_multi_gemm_nvidia_kernel",
]

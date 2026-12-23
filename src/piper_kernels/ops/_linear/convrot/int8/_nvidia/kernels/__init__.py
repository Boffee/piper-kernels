"""Pure GPU compute kernels for NVIDIA ConvRot INT8 linear."""

from .gemm_async_copy import (
    ASYNC_COPY_SWIGLU_BLOCK_N,
    ASYNC_COPY_SWIGLU_NUM_WARPS,
    ASYNC_COPY_SWIGLU_WARPS_M,
    ASYNC_COPY_SWIGLU_WIDE_BLOCK_N,
    ASYNC_COPY_SWIGLU_WIDE_WARPS_M,
    ASYNC_COPY_SWIGLU_WIDE_WARPS_N,
    ASYNC_COPY_WARPS_N,
    int8_async_copy_gemm_nvidia_kernel,
    int8_async_copy_residual_gemm_nvidia_kernel,
    int8_async_copy_swiglu_gemm_nvidia_kernel,
)
from .gemm_tma import (
    TMA_BLOCK_K,
    TMA_BLOCK_M,
    TMA_BLOCK_N,
    TMA_MAX_STAGES,
    TMA_NUM_WARPS,
    TMA_SWIGLU_BLOCK_N,
    int8_tma_gemm_nvidia_kernel,
    int8_tma_residual_gemm_nvidia_kernel,
    int8_tma_swiglu_gemm_nvidia_kernel,
)
from .gemv import (
    GEMV_STEP_U32,
    GEMV_VEC_U32,
    GEMV_WARPS_N,
    int8_dp4a_gemv_nvidia_kernel,
    int8_dp4a_multi_gemv_nvidia_kernel,
)
from .residual import int8_dynamic_m_residual_gemm_nvidia_kernel
from .swiglu import (
    int8_descriptor_swiglu_gemm_nvidia_kernel,
    int8_swiglu_gemm_nvidia_kernel,
)

__all__ = [
    "ASYNC_COPY_SWIGLU_BLOCK_N",
    "ASYNC_COPY_SWIGLU_NUM_WARPS",
    "ASYNC_COPY_SWIGLU_WARPS_M",
    "ASYNC_COPY_SWIGLU_WIDE_BLOCK_N",
    "ASYNC_COPY_SWIGLU_WIDE_WARPS_M",
    "ASYNC_COPY_SWIGLU_WIDE_WARPS_N",
    "ASYNC_COPY_WARPS_N",
    "GEMV_STEP_U32",
    "GEMV_VEC_U32",
    "GEMV_WARPS_N",
    "TMA_BLOCK_K",
    "TMA_BLOCK_M",
    "TMA_BLOCK_N",
    "TMA_MAX_STAGES",
    "TMA_NUM_WARPS",
    "TMA_SWIGLU_BLOCK_N",
    "int8_async_copy_gemm_nvidia_kernel",
    "int8_async_copy_residual_gemm_nvidia_kernel",
    "int8_async_copy_swiglu_gemm_nvidia_kernel",
    "int8_descriptor_swiglu_gemm_nvidia_kernel",
    "int8_dp4a_gemv_nvidia_kernel",
    "int8_dp4a_multi_gemv_nvidia_kernel",
    "int8_dynamic_m_residual_gemm_nvidia_kernel",
    "int8_swiglu_gemm_nvidia_kernel",
    "int8_tma_gemm_nvidia_kernel",
    "int8_tma_residual_gemm_nvidia_kernel",
    "int8_tma_swiglu_gemm_nvidia_kernel",
]

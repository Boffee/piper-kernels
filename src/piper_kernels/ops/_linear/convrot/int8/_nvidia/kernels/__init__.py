"""Pure GPU compute kernels for NVIDIA ConvRot INT8 linear."""

from .gemv import (
    GEMV_STEP_U32,
    GEMV_VEC_U32,
    GEMV_WARPS_N,
    _int8_dp4a_gemv_kernel,
    _int8_dp4a_multi_gemv_kernel,
)
from .gluon_async_copy import (
    ASYNC_COPY_SWIGLU_BLOCK_N,
    ASYNC_COPY_SWIGLU_NUM_WARPS,
    ASYNC_COPY_SWIGLU_WARPS_M,
    ASYNC_COPY_SWIGLU_WIDE_BLOCK_N,
    ASYNC_COPY_SWIGLU_WIDE_WARPS_M,
    ASYNC_COPY_SWIGLU_WIDE_WARPS_N,
    ASYNC_COPY_WARPS_N,
    _int8_matmul_kernel,
    _int8_residual_matmul_kernel,
    _int8_swiglu_matmul_kernel,
)
from .gluon_tma import (
    TMA_BLOCK_K,
    TMA_BLOCK_M,
    TMA_BLOCK_N,
    TMA_MAX_STAGES,
    TMA_NUM_WARPS,
    TMA_SWIGLU_BLOCK_N,
    _int8_tma_matmul_kernel,
    _int8_tma_residual_matmul_kernel,
    _int8_tma_swiglu_matmul_kernel,
)
from .residual import dynamic_m_int8_residual_matmul_kernel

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
    "_int8_dp4a_gemv_kernel",
    "_int8_dp4a_multi_gemv_kernel",
    "_int8_matmul_kernel",
    "_int8_residual_matmul_kernel",
    "_int8_swiglu_matmul_kernel",
    "_int8_tma_matmul_kernel",
    "_int8_tma_residual_matmul_kernel",
    "_int8_tma_swiglu_matmul_kernel",
    "dynamic_m_int8_residual_matmul_kernel",
]

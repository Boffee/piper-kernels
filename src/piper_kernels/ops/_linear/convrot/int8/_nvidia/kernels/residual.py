"""Dynamic-M NVIDIA Triton residual GEMM kernel specialization."""

from __future__ import annotations

import triton

from ...kernels import int8_residual_gemm_kernel

# A runtime M and per-tile tail branch keep one compiled kernel per schedule.
dynamic_m_int8_residual_gemm_kernel = triton.jit(do_not_specialize=["m"])(
    int8_residual_gemm_kernel.fn
)

__all__ = ["dynamic_m_int8_residual_gemm_kernel"]

"""Shared deterministic INT32 Split-K reduction launch and offline compile for Trellis linear."""

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.ops._linear.convrot.int8.kernels import (
    INT8_SPLITK_REDUCE_BLOCK_N,
    int8_splitk_reduce_kernel,
)


def launch_w8a8_splitk_reduce(
    partial: torch.Tensor,
    input_scale: torch.Tensor,
    row_scale: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    m: int,
    n: int,
    split_k: int,
    explicit_bias_fma: bool,
) -> None:
    """Launch deterministic INT32 Split-K reduction for Trellis W8A8 linear."""
    bias_arg = bias if bias is not None else output
    scale_1d = row_scale.reshape(-1)
    reduce_tiles = triton.cdiv(n, INT8_SPLITK_REDUCE_BLOCK_N)
    with device_context(partial.device):
        int8_splitk_reduce_kernel[(reduce_tiles, m)](
            partial,
            input_scale.reshape(-1),
            scale_1d,
            bias_arg,
            scale_1d,
            bias_arg,
            output,
            m,
            n,
            split_k,
            output.stride(0),
            block_n=INT8_SPLITK_REDUCE_BLOCK_N,
            has_bias=bias is not None,
            paired=False,
            second_has_bias=False,
            explicit_bias_fma=explicit_bias_fma,
            num_warps=4,  # pyright: ignore[reportCallIssue]
        )


def compile_w8a8_splitk_reduce(
    target: GPUTarget,
    *,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    explicit_bias_fma: bool,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the deterministic INT32 Split-K reduction kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    return compile_fn(
        ASTSource(
            int8_splitk_reduce_kernel,
            {
                "partial_ptr": "*i32",
                "input_scale_ptr": "*fp32",
                "weight_scale_ptr": "*fp32",
                "bias_ptr": bias_ty,
                "second_scale_ptr": "*fp32",
                "second_bias_ptr": out_ty,
                "output_ptr": out_ty,
                "m": "i32",
                "n": "i32",
                "split_k": "i32",
                "output_row_stride": "i32",
            },
            constexprs={
                "block_n": INT8_SPLITK_REDUCE_BLOCK_N,
                "has_bias": bias_dtype is not None,
                "paired": False,
                "second_has_bias": False,
                "explicit_bias_fma": explicit_bias_fma,
            },
        ),
        target,
        {"num_warps": 4},
    )


__all__ = [
    "compile_w8a8_splitk_reduce",
    "launch_w8a8_splitk_reduce",
]

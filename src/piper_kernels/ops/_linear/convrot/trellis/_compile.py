"""Offline multi-target ISA compilation for ConvRot Trellis linear kernels."""

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._decode.dispatch import decode_stream_flags
from piper_kernels.weights.trellis._decode.kernels import trellis_decode_int8_kernel
from piper_kernels.weights.trellis._layout import validate_block_size

from ._splitk_reduce import compile_w8a8_splitk_reduce
from .contracts import MAX_MULTI_GEMV_PROJS, LinearPlanInputs
from .dispatch import select_backend


def _compile_decode_kernel(
    target: GPUTarget,
    accel: AcceleratorTarget,
    *,
    block_size: int,
    compile_fn: TritonCompileFn,
) -> triton.compiler.CompiledKernel:
    use_dp4a, use_rdna4_dot4, num_warps = decode_stream_flags(accel)
    return compile_fn(
        ASTSource(
            trellis_decode_int8_kernel,
            {
                "bitstreams": "*u8",
                "block_scales": "*u8",
                "qdata": "*i8",
                "row_offsets": "*i32",
                "num_blocks": "i32",
                "blocks_per_row": "i32",
                "bitstreams_bytes": "i64",
                "row_start": "i32",
            },
            constexprs={
                "tile_steps": block_size,
                "tile_blocks": 4,
                "use_dp4a": use_dp4a,
                "q_u32_aligned": True,
                "use_rdna4_dot4": use_rdna4_dot4,
                "row_indices": None,
                "has_row_indices": False,
            },
        ),
        target,
        {"num_warps": num_warps},
    )


def compile_trellis_kernels(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 64,
    num_projs: int = 1,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile production Trellis W8A8 linear kernels (vendor Gluon or INT8 scratch decode)."""
    if rows <= 0 or out_features <= 0 or input_features <= 0 or num_sms <= 0:
        raise ValueError("Workload dimensions and SM count must be positive integers")
    if not 1 <= num_projs <= MAX_MULTI_GEMV_PROJS:
        raise ValueError(f"num_projs must be in 1..{MAX_MULTI_GEMV_PROJS}, got {num_projs}")
    validate_block_size(block_size)
    if input_features % block_size:
        raise ValueError(
            f"input_features {input_features} must be divisible by block_size {block_size}"
        )
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    accel = AcceleratorTarget.from_compiler_target(target)
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
    backend = select_backend(accel)
    if backend is not None:
        bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
        inp = LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=input_features,
            block_size=block_size,
            num_sms=num_sms,
            group_size=block_size,
            num_projs=num_projs,
            has_bias=bias_dtype is not None,
            bias_mask=bias_mask,
        )
        for cand in backend.plan_compile_candidates(inp):
            compiled[cand.name] = cand.compile(target, input_dtype, bias_dtype, compile_fn)
            if cand.reduce_key is not None:
                compiled[cand.reduce_key] = compile_w8a8_splitk_reduce(
                    target,
                    input_dtype=input_dtype,
                    bias_dtype=bias_dtype,
                    explicit_bias_fma=cand.explicit_bias_fma,
                    compile_fn=compile_fn,
                )

    if not compiled and num_projs == 1:
        compiled["decode"] = _compile_decode_kernel(
            target, accel, block_size=block_size, compile_fn=compile_fn
        )
    return compiled


__all__ = ["compile_trellis_kernels"]

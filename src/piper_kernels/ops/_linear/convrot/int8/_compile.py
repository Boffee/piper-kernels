"""Offline multi-target ISA compilation for ConvRot INT8 multi-projection kernels."""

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
from piper_kernels._triton.targets import AcceleratorTarget

from .contracts import (
    MAX_INT8_MULTI_GEMM_ROWS,
    MAX_INT8_MULTI_GEMV_ROWS,
    MAX_INT8_MULTI_PROJS,
)
from .dispatch import select_linear_backend_for_target
from .kernels import int8_multi_gemm_kernel, int8_multi_gemv_kernel


def compile_int8_multi_kernel(
    target: GPUTarget,
    *,
    rows: int,
    num_projs: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    aligned_nk: bool = True,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the ConvRot INT8 multi-projection GEMV (M<=2) or GEMM (M=3..16) offline."""
    if not 1 <= rows <= MAX_INT8_MULTI_GEMM_ROWS:
        raise ValueError(f"rows must be in 1..{MAX_INT8_MULTI_GEMM_ROWS}, got {rows}")
    if not 2 <= num_projs <= MAX_INT8_MULTI_PROJS:
        raise ValueError(f"num_projs must be in 2..{MAX_INT8_MULTI_PROJS}, got {num_projs}")
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
    accel = AcceleratorTarget.from_compiler_target(target)
    backend = select_linear_backend_for_target(accel)
    plan = (
        None
        if backend is None
        else backend.vendor.multi_gemm_plan(accel, in_features=2048, output_tiles=64)
    )
    if backend is None or plan is None:
        raise ValueError(f"Unsupported ConvRot INT8 multi-projection target: {accel}")
    block_m = plan.block_m
    block_n = plan.block_n
    block_k = plan.block_k
    num_warps = plan.num_warps
    num_stages = plan.num_stages
    explicit_bias_fma = plan.explicit_bias_fma

    sig: dict[str, str] = {"x_ptr": "*i8", "x_scale_ptr": "*fp32"}
    for i in range(MAX_INT8_MULTI_PROJS):
        sig.update(
            {
                f"w{i}_ptr": "*i8",
                f"s{i}_ptr": "*fp32",
                f"b{i}_ptr": bias_ty,
                f"o{i}_ptr": out_ty,
                f"n{i}": "i32",
            }
        )

    if rows <= MAX_INT8_MULTI_GEMV_ROWS:
        sig["k"] = "i32"
        attrs = {
            (int8_multi_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
            for name, ty in sig.items()
            if ty.startswith("*") or name == "k"
        }
        consts: dict[str, object] = {
            "num_projs": num_projs,
            "block_m": rows,
            "block_k": 512,
            "bias_mask": bias_mask,
            "explicit_bias_fma": explicit_bias_fma,
        }
        opts: dict[str, object] = {"num_warps": 2 if rows == 1 else 1}
        if plan.gemv_llvm_fn_attrs:
            opts["llvm_fn_attrs"] = plan.gemv_llvm_fn_attrs
        return compile_fn(ASTSource(int8_multi_gemv_kernel, sig, consts, attrs), target, opts)

    sig.update({"m": "i32", "k": "i32"})
    attrs = {
        (int8_multi_gemm_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in sig.items()
        if ty.startswith("*") or name in ("n0", "n1", "n2", "n3", "k")
    }
    consts = {
        "num_projs": num_projs,
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "aligned_m": rows % block_m == 0,
        "aligned_nk": aligned_nk,
        "bias_mask": bias_mask,
        "explicit_bias_fma": explicit_bias_fma,
        "accumulator_seed": plan.accumulator_seed,
    }
    opts = {
        "num_warps": num_warps,
        "num_stages": num_stages,
    }
    if plan.gemm_llvm_fn_attrs:
        opts["llvm_fn_attrs"] = plan.gemm_llvm_fn_attrs
    return compile_fn(ASTSource(int8_multi_gemm_kernel, sig, consts, attrs), target, opts)


__all__ = ["compile_int8_multi_kernel"]

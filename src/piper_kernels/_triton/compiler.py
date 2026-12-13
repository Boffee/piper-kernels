"""Host offline/online Triton and Gluon compiler helpers and pointer-type tables."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon import GluonASTSource

from .amd_compiler_workarounds import lds_only_fence_options

type TritonCompileFn = Callable[
    [ASTSource, GPUTarget, dict[str, object]],
    triton.compiler.CompiledKernel,
]

TRITON_FLOAT_POINTER_TYPES: dict[torch.dtype, str] = {
    torch.float16: "*fp16",
    torch.bfloat16: "*bf16",
    torch.float32: "*fp32",
}


def default_triton_compile(
    source: ASTSource,
    target: GPUTarget,
    options: dict[str, object],
) -> triton.compiler.CompiledKernel:
    """Invoke Triton's standard offline/online kernel compiler."""
    return triton.compile(source, target=target, options=options)


class _GluonJITKernel(Protocol):
    arg_names: Sequence[str]


def compile_rdna4_lds_gluon_kernel(
    kernel: _GluonJITKernel,
    target: GPUTarget,
    signature: Mapping[str, str],
    constexprs: Mapping[str, object],
    *,
    num_warps: int,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile an RDNA4 LDS Gluon kernel offline with pointer divisibility and LDS-only fences."""
    arg_names = kernel.arg_names
    attrs = {
        (arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    options: dict[str, object] = {
        "num_warps": num_warps,
        **lds_only_fence_options(True),
    }
    return compile_fn(
        GluonASTSource(kernel, dict(signature), constexprs=dict(constexprs), attrs=attrs),
        target,
        options,
    )


__all__ = [
    "TRITON_FLOAT_POINTER_TYPES",
    "TritonCompileFn",
    "compile_rdna4_lds_gluon_kernel",
    "default_triton_compile",
]

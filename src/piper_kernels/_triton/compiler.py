"""Host offline/online Triton and Gluon compiler helpers and pointer-type tables."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon import GluonASTSource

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


class JITKernel(Protocol):
    @property
    def arg_names(self) -> Sequence[str]: ...


def opt_ptr(flag: bool, ty: str) -> str | None:
    """Return pointer type ``ty`` when ``flag`` is True, else ``None`` (constexpr null)."""
    return ty if flag else None


def build_kernel_source(
    kernel: JITKernel,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    default_arg_type: Callable[[str], str] | None = None,
    div16_ints: Sequence[str] = (),
    align_ptrs: bool = False,
    is_gluon: bool = False,
) -> ASTSource:
    """Build a Triton or Gluon AST source with declarative pointer/scalar overrides."""
    resolved = dict(constexprs)
    ov = overrides or {}
    sig: dict[str, str] = {}
    for name in kernel.arg_names:
        if name in resolved:
            continue
        if name in ov:
            ty = ov[name]
            if ty is None:
                resolved[name] = None
            else:
                sig[name] = ty
        else:
            sig[name] = default_arg_type(name) if default_arg_type is not None else "i32"
    attrs: dict[tuple[int, ...], list[list[object]]] | None = None
    if align_ptrs or div16_ints:
        arg_index = {name: idx for idx, name in enumerate(kernel.arg_names)}
        aligned = [name for name, ty in sig.items() if ty.startswith("*")] if align_ptrs else []
        aligned.extend(div16_ints)
        attrs = {(arg_index[name],): [["tt.divisibility", 16]] for name in aligned}
    return (GluonASTSource if is_gluon else ASTSource)(
        kernel, sig, constexprs=resolved, attrs=attrs
    )


def compile_gluon_kernel(
    kernel: JITKernel,
    target: GPUTarget,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    default_arg_type: Callable[[str], str] | None = None,
    options: Mapping[str, object] | None = None,
    num_warps: int | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile a Gluon kernel offline with declarative pointer/scalar defaults."""
    src = build_kernel_source(
        kernel,
        constexprs=constexprs,
        overrides=overrides,
        default_arg_type=default_arg_type,
        align_ptrs=True,
        is_gluon=True,
    )
    resolved_options: dict[str, object] = dict(options) if options is not None else {}
    if num_warps is not None:
        resolved_options.setdefault("num_warps", num_warps)
    else:
        resolved_options.setdefault("num_warps", 4)
    return compile_fn(src, target, resolved_options)


__all__ = [
    "TRITON_FLOAT_POINTER_TYPES",
    "JITKernel",
    "TritonCompileFn",
    "build_kernel_source",
    "compile_gluon_kernel",
    "default_triton_compile",
    "opt_ptr",
]

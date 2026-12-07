"""Shared format-independent Triton primitives and compiler defaults."""

# Triton's JIT DSL types are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core as gl_core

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


@triton.jit
def splitk_tile_bounds(total_tiles, pid_k, split_k):
    """Return balanced Split-K tile interval ``[tile_start, tile_end)`` for ``pid_k``."""
    base_tiles = total_tiles // split_k
    remainder_tiles = total_tiles % split_k
    tile_start = pid_k * base_tiles + tl.minimum(pid_k, remainder_tiles)
    tile_end = tile_start + base_tiles + tl.where(pid_k < remainder_tiles, 1, 0)
    return tile_start, tile_end


@triton.jit
def swizzle_grouped_pid(pid, max_tiles, num_pid_n, group_m: tl.constexpr):
    """Map linear 1-D ``pid`` to ``(tile_idx, pid_n)`` with optional L2 group swizzling."""
    if group_m > 0:
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * group_m
        actual_group_m = tl.minimum(max_tiles - first_pid_m, group_m)
        tile_idx = first_pid_m + pid_in_group % actual_group_m
        pid_n = pid_in_group // actual_group_m
    else:
        tile_idx = pid // num_pid_n
        pid_n = pid % num_pid_n
    return tile_idx, pid_n


@triton.jit
def gdc_wait(enabled: tl.constexpr):
    """Wait for the primary PDL grid's global writes to become visible when enabled."""
    if enabled:
        tl.extra.cuda.gdc_wait()


@triton.jit
def gdc_launch_dependents(enabled: tl.constexpr, max_grid_x: tl.constexpr = 0):
    """Trigger launch of dependent PDL grids when enabled (and within optional grid cap)."""
    if enabled:  # noqa: SIM102 - keep constexpr guard outer so disabled emits zero IR
        if max_grid_x <= 0 or tl.num_programs(0) <= max_grid_x:
            tl.extra.cuda.gdc_launch_dependents()


@gl_core.builtin
def _gl_gdc_wait(_semantic=None):
    assert _semantic is not None
    _semantic.grid_dependency_wait()


@gl_core.builtin
def _gl_gdc_launch_dependents(_semantic=None):
    assert _semantic is not None
    _semantic.grid_dependency_launch_dependents()


@gluon.jit
def gluon_gdc_wait(enabled: gl.constexpr):
    """Wait for the primary PDL grid's global writes to become visible when enabled."""
    if enabled:
        _gl_gdc_wait()


@gluon.jit
def gluon_gdc_launch_dependents(enabled: gl.constexpr):
    """Trigger launch of dependent PDL grids on NVIDIA SM90+/SM100+ GPUs when enabled."""
    if enabled:
        _gl_gdc_launch_dependents()


__all__ = [
    "TRITON_FLOAT_POINTER_TYPES",
    "TritonCompileFn",
    "default_triton_compile",
    "gdc_launch_dependents",
    "gdc_wait",
    "gluon_gdc_launch_dependents",
    "gluon_gdc_wait",
    "splitk_tile_bounds",
    "swizzle_grouped_pid",
]

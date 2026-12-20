"""Host orchestration, Triton launches, and offline compilation for grouped dynamic conv1d."""

# Triton JIT launcher kwargs (num_warps) are outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import itertools
from collections.abc import Iterator

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    build_kernel_source,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context

from .kernels import dynamic_conv1d_kernel, dynamic_conv1d_norm_kernel

_MAX_STATIC_K = 8
_SINGLE_PASS_MAX_CHANNELS = 8192
_TWO_PASS_BLOCK_C = 1024
_TILED_MAX_BLOCK_C = 512


def _select_tiled_schedule(channels: int) -> tuple[int, int]:
    block_c = min(_TILED_MAX_BLOCK_C, max(32, triton.next_power_of_2(channels)))
    return block_c, 2


def _select_norm_schedule(channels: int) -> tuple[bool, int, int]:
    if channels > _SINGLE_PASS_MAX_CHANNELS:
        return False, _TWO_PASS_BLOCK_C, 4
    block_c = max(16, triton.next_power_of_2(channels))
    if block_c <= 256:
        num_warps = 2
    elif block_c <= 1024:
        num_warps = 4
    elif block_c <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    return True, block_c, num_warps


def _group_shift_for(group_size: int) -> int:
    if group_size > 0 and (group_size & (group_size - 1)) == 0:
        return group_size.bit_length() - 1
    return -1


def _try_view_3d(t: torch.Tensor | None, *, trailing_dims: int) -> torch.Tensor | None:
    if t is None:
        return None
    if t.ndim == trailing_dims:
        return t.unsqueeze(0)
    if t.ndim == trailing_dims + 1:
        return t
    return t.view(-1, *t.shape[-trailing_dims:])


def _iter_3d_views(
    x: torch.Tensor,
    delta: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    """Yield zero-copy 3-D ``[B, S, C]`` (and 4-D ``delta``) views across arbitrary leading dims."""
    try:
        x3 = _try_view_3d(x, trailing_dims=2)
        d4 = _try_view_3d(delta, trailing_dims=3)
        r3 = _try_view_3d(residual, trailing_dims=2)
        o3 = _try_view_3d(out, trailing_dims=2)
        assert x3 is not None
        assert d4 is not None
        yield x3, d4, r3, o3
        return
    except RuntimeError:
        pass

    # Non-collapsible 4-D+ transposed outer batch dims: dispatch each 3-D slice in-place.
    for idx in itertools.product(*(range(int(d)) for d in x.shape[:-3])):
        yield (
            x[idx],
            delta[idx],
            None if residual is None else residual[idx],
            None if out is None else out[idx],
        )


def _launch_3d(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor | None,
    *,
    block_size: int,
    has_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    norm_weight_offset: float,
) -> None:
    batch, seq_len, channels = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    total_tokens = batch * seq_len
    if total_tokens == 0:
        return

    kernel_size = int(delta_kernel.shape[2])
    group_size = channels // int(delta_kernel.shape[3])
    static_k = kernel_size if kernel_size <= _MAX_STATIC_K else 0
    group_shift = _group_shift_for(group_size)
    has_base = base_kernel is not None
    base_ptr = base_kernel if base_kernel is not None else x
    stride_bk = int(base_kernel.stride(0)) if base_kernel is not None else 0
    has_residual = residual is not None
    res_ptr = residual if residual is not None else x
    out_ptr = out if out is not None else x
    stride_rb, stride_rs, stride_rc = (
        (int(residual.stride(0)), int(residual.stride(1)), int(residual.stride(2)))
        if residual is not None
        else (0, 0, 1)
    )
    stride_ob, stride_os, stride_oc = (
        (int(out.stride(0)), int(out.stride(1)), int(out.stride(2)))
        if out is not None
        else (0, 0, 1)
    )
    d_unit_g = int(delta_kernel.stride(3)) == 1

    with device_context(x.device):
        if not has_norm:
            block_c, num_warps = _select_tiled_schedule(channels)
            num_c_tiles = triton.cdiv(channels, block_c)
            dynamic_conv1d_kernel[(total_tokens * num_c_tiles,)](
                x,
                base_ptr,
                delta_kernel,
                res_ptr,
                out_ptr,
                seq_len,
                block_size,
                channels,
                num_c_tiles,
                kernel_size,
                group_size,
                int(x.stride(0)),
                int(x.stride(1)),
                stride_bk,
                int(delta_kernel.stride(0)),
                int(delta_kernel.stride(1)),
                int(delta_kernel.stride(2)),
                int(delta_kernel.stride(3)),
                stride_rb,
                stride_rs,
                stride_rc,
                stride_ob,
                stride_os,
                stride_oc,
                block_c=block_c,
                static_k=static_k,
                group_shift=group_shift,
                has_base=has_base,
                d_unit_g=d_unit_g,
                has_residual=has_residual,
                res_unit_c=stride_rc == 1,
                out_unit_c=stride_oc == 1,
                num_warps=num_warps,
            )
            return

        single_pass, block_c, num_warps = _select_norm_schedule(channels)
        has_norm_weight = norm_weight is not None
        w_ptr = norm_weight if norm_weight is not None else x
        stride_w = int(norm_weight.stride(0)) if norm_weight is not None else 0
        dynamic_conv1d_norm_kernel[(total_tokens,)](
            x,
            base_ptr,
            delta_kernel,
            res_ptr,
            out_ptr,
            w_ptr,
            seq_len,
            block_size,
            channels,
            kernel_size,
            group_size,
            int(x.stride(0)),
            int(x.stride(1)),
            stride_bk,
            int(delta_kernel.stride(0)),
            int(delta_kernel.stride(1)),
            int(delta_kernel.stride(2)),
            int(delta_kernel.stride(3)),
            stride_rb,
            stride_rs,
            stride_rc,
            stride_ob,
            stride_os,
            stride_oc,
            stride_w,
            float(norm_eps),
            float(norm_weight_offset),
            block_c=block_c,
            static_k=static_k,
            group_shift=group_shift,
            has_base=has_base,
            d_unit_g=d_unit_g,
            has_residual=has_residual,
            res_unit_c=stride_rc == 1,
            out_unit_c=stride_oc == 1,
            has_norm_weight=has_norm_weight,
            w_unit_stride=(not has_norm_weight) or (stride_w == 1),
            single_pass=single_pass,
            num_warps=num_warps,
        )


def launch_grouped_dynamic_conv1d(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int,
    residual: torch.Tensor | None = None,
    has_norm: bool = False,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
) -> torch.Tensor:
    """Launch grouped dynamic causal 1-D conv on GPU, handling arbitrary outer strides."""
    needs_out = (residual is None) or has_norm
    if x.numel() == 0:
        return (
            torch.empty(x.shape, dtype=x.dtype, device=x.device) if needs_out else x.new_empty((0,))
        )

    x_launch = x if x.stride(-1) == 1 else x.contiguous()
    base_launch = (
        None
        if base_kernel is None
        else (base_kernel if base_kernel.stride(-1) == 1 else base_kernel.contiguous())
    )
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device) if needs_out else None

    for x3, d4, r3, o3 in _iter_3d_views(x_launch, delta_kernel, residual, out):
        _launch_3d(
            x3,
            base_launch,
            d4,
            r3,
            o3,
            block_size=block_size,
            has_norm=has_norm,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
        )
    return out if out is not None else x.new_empty((0,))


def compile_dynamic_conv1d_kernel(
    target: GPUTarget,
    *,
    channels: int,
    kernel_size: int = 2,
    group_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    has_base: bool = True,
    has_residual: bool = False,
    has_norm: bool = False,
    has_norm_weight: bool = True,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Offline-compile the active grouped dynamic conv1d kernel for ``target``."""
    static_k = kernel_size if kernel_size <= _MAX_STATIC_K else 0
    group_shift = _group_shift_for(group_size)
    ptr_ty = TRITON_FLOAT_POINTER_TYPES[dtype]
    common_constexprs: dict[str, object] = {
        "static_k": static_k,
        "group_shift": group_shift,
        "has_base": has_base,
        "d_unit_g": True,
        "has_residual": has_residual,
        "res_unit_c": True,
        "out_unit_c": True,
    }
    common_overrides: dict[str, str | None] = {
        "x_ptr": ptr_ty,
        "base_ptr": ptr_ty,
        "delta_ptr": ptr_ty,
        "res_ptr": ptr_ty,
        "out_ptr": ptr_ty,
    }
    if not has_norm:
        block_c, num_warps = _select_tiled_schedule(channels)
        src = build_kernel_source(
            dynamic_conv1d_kernel,
            constexprs={**common_constexprs, "block_c": block_c},
            overrides=common_overrides,
            align_ptrs=True,
        )
        return compile_fn(src, target, {"num_warps": num_warps})

    single_pass, block_c, num_warps = _select_norm_schedule(channels)
    src = build_kernel_source(
        dynamic_conv1d_norm_kernel,
        constexprs={
            **common_constexprs,
            "block_c": block_c,
            "has_norm_weight": has_norm_weight,
            "w_unit_stride": True,
            "single_pass": single_pass,
        },
        overrides={
            **common_overrides,
            "w_ptr": ptr_ty,
            "norm_eps": "fp32",
            "norm_weight_offset": "fp32",
        },
        align_ptrs=True,
    )
    return compile_fn(src, target, {"num_warps": num_warps})


__all__ = [
    "compile_dynamic_conv1d_kernel",
    "launch_grouped_dynamic_conv1d",
]

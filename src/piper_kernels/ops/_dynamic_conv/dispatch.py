"""Host orchestration, Triton launches, and offline compilation for grouped dynamic conv1d."""

# Triton JIT launcher kwargs (num_warps) are outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import itertools
from collections.abc import Iterator

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    build_kernel_source,
    default_triton_compile,
)
from piper_kernels._triton.grid import warp32_launch_config
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import row_reduction_num_warps
from piper_kernels.weights._convrot.int8.dispatch import use_convrot_pdl

from .kernels import dynamic_conv1d_kernel, dynamic_conv1d_row_kernel

_MAX_STATIC_K = 8
_SINGLE_PASS_MAX_CHANNELS = 8192
_WARP32_MAX_CHUNK = 4096
_TWO_PASS_BLOCK_C = 4096
_TWO_PASS_NUM_WARPS = 8
_TILED_MAX_BLOCK_C = 512


def _select_tiled_schedule(channels: int) -> tuple[int, int]:
    block_c = min(_TILED_MAX_BLOCK_C, max(32, triton.next_power_of_2(channels)))
    return block_c, 2


def _select_row_schedule(
    channels: int,
    *,
    has_norm: bool,
    convrot_group_size: int = 0,
    has_static_scale: bool = False,
) -> tuple[bool, int, int, int]:
    """Return ``(single_pass, num_chunks, block_c, default_num_warps)``."""
    if channels > _SINGLE_PASS_MAX_CHANNELS:
        return False, 1, _TWO_PASS_BLOCK_C, _TWO_PASS_NUM_WARPS
    if convrot_group_size > 0 and channels > _WARP32_MAX_CHUNK:
        # Static-scale without norm needs no row reduction: stream in 1 pass at half the regs.
        if not has_norm and has_static_scale:
            return False, 1, _WARP32_MAX_CHUNK, 16
        # 2-chunk warp32 single-pass keeps H=4097..8192 (e.g. H=6656) at 0B rotation LDS & 0 spills.
        return True, 2, _WARP32_MAX_CHUNK, 16
    block_c = max(16, convrot_group_size, triton.next_power_of_2(channels))
    return True, 1, block_c, row_reduction_num_warps(block_c, dual_read=True)


def _group_shift_for(group_size: int) -> int:
    if group_size > 0 and (group_size & (group_size - 1)) == 0:
        return group_size.bit_length() - 1
    return -1


def _plan_row_kernel(  # noqa: PLR0913 - shared launch and offline-compile planner
    target: AcceleratorTarget,
    total_tokens: int,
    channels: int,
    *,
    kernel_size: int,
    group_size: int,
    has_base: bool,
    has_residual: bool,
    has_norm: bool,
    has_norm_weight: bool,
    convrot_group_size: int,
    has_static_scale: bool,
    num_wgps: int = 0,
) -> tuple[int, int, dict[str, object], dict[str, object]]:
    """Return ``(grid_x, num_warps, constexprs, compiler_options)`` for the fused row kernel."""
    single_pass, num_chunks, block_c, num_warps = _select_row_schedule(
        channels,
        has_norm=has_norm,
        convrot_group_size=convrot_group_size,
        has_static_scale=has_static_scale,
    )
    if convrot_group_size > 0:
        use_warp32, num_warps, grid_x_raw = warp32_launch_config(
            target,
            total_tokens,
            block_c,
            convrot_group_size,
            default_num_warps=num_warps,
            num_wgps=num_wgps,
        )
        grid_x = int(grid_x_raw)
    else:
        use_warp32, grid_x = False, total_tokens
    needs_first_pass = has_norm or (convrot_group_size > 0 and not has_static_scale)
    reloads_global = (
        (not single_pass) and needs_first_pass and (has_residual or convrot_group_size == 0)
    )
    compiler_options = lds_only_fence_options(target, allow=not reloads_global)
    constexprs: dict[str, object] = {
        "block_c": block_c,
        "static_k": kernel_size if kernel_size <= _MAX_STATIC_K else 0,
        "group_shift": _group_shift_for(group_size),
        "has_base": has_base,
        "has_residual": has_residual,
        "has_norm": has_norm,
        "has_norm_weight": has_norm and has_norm_weight,
        "single_pass": single_pass,
        "num_chunks": num_chunks,
        "convrot_group_size": convrot_group_size,
        "has_static_scale": convrot_group_size > 0 and has_static_scale,
        "use_warp32": use_warp32,
        "accelerator_backend": target.backend,
        "pdl_launch_dependents": convrot_group_size > 0 and use_convrot_pdl(target),
    }
    return grid_x, num_warps, constexprs, compiler_options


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
    qscale: torch.Tensor | None,
) -> Iterator[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]
]:
    """Yield zero-copy 3-D ``[B, S, C]`` (and 4-D ``delta``, 2-D ``qscale``) views."""
    try:
        x3 = _try_view_3d(x, trailing_dims=2)
        d4 = _try_view_3d(delta, trailing_dims=3)
        r3 = _try_view_3d(residual, trailing_dims=2)
        o3 = _try_view_3d(out, trailing_dims=2)
        s2 = _try_view_3d(qscale, trailing_dims=1)
        assert x3 is not None
        assert d4 is not None
        yield x3, d4, r3, o3, s2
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
            None if qscale is None else qscale[idx],
        )


def _launch_3d(  # noqa: PLR0913 - validated 3-D kernel launch arguments
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor | None,
    qscale: torch.Tensor | None,
    *,
    block_size: int,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float,
    convrot_group_size: int,
    convrot_input_scale: torch.Tensor | None,
    target: AcceleratorTarget,
) -> None:
    batch, seq_len, channels = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    total_tokens = batch * seq_len
    if total_tokens == 0:
        return

    kernel_size = int(delta_kernel.shape[2])
    group_size = channels // int(delta_kernel.shape[3])
    stride_rb, stride_rs, stride_rc = (
        (int(residual.stride(0)), int(residual.stride(1)), int(residual.stride(2)))
        if residual is not None
        else (0, 0, 1)
    )
    common_strides = (
        seq_len,
        block_size,
        channels,
        kernel_size,
        group_size,
        int(x.stride(0)),
        int(x.stride(1)),
        int(base_kernel.stride(0)) if base_kernel is not None else 0,
        int(delta_kernel.stride(0)),
        int(delta_kernel.stride(1)),
        int(delta_kernel.stride(2)),
        int(delta_kernel.stride(3)),
        stride_rb,
        stride_rs,
        stride_rc,
    )

    with device_context(x.device):
        if norm_eps is None and convrot_group_size == 0:
            block_c, num_warps = _select_tiled_schedule(channels)
            num_c_tiles = triton.cdiv(channels, block_c)
            dynamic_conv1d_kernel[(total_tokens * num_c_tiles,)](
                x,
                base_kernel if base_kernel is not None else x,
                delta_kernel,
                residual if residual is not None else x,
                out if out is not None else x,
                *common_strides,
                num_c_tiles,
                block_c=block_c,
                static_k=kernel_size if kernel_size <= _MAX_STATIC_K else 0,
                group_shift=_group_shift_for(group_size),
                has_base=base_kernel is not None,
                has_residual=residual is not None,
                store_out=out is not None,
                num_warps=num_warps,
            )
            return

        grid_x, num_warps, constexprs, compiler_options = _plan_row_kernel(
            target,
            total_tokens,
            channels,
            kernel_size=kernel_size,
            group_size=group_size,
            has_base=base_kernel is not None,
            has_residual=residual is not None,
            has_norm=norm_eps is not None,
            has_norm_weight=norm_weight is not None,
            convrot_group_size=convrot_group_size,
            has_static_scale=convrot_input_scale is not None,
            num_wgps=device_multiprocessor_count(x.device),
        )
        assert out is not None
        scale_arg = qscale if qscale is not None else out
        static_arg = convrot_input_scale if convrot_input_scale is not None else scale_arg
        dynamic_conv1d_row_kernel[(grid_x,)](
            x,
            base_kernel if base_kernel is not None else x,
            delta_kernel,
            residual if residual is not None else out,
            out,
            scale_arg,
            static_arg,
            total_tokens,
            *common_strides,
            norm_weight if norm_weight is not None else x,
            int(norm_weight.stride(0)) if norm_weight is not None else 0,
            float(norm_eps) if norm_eps is not None else 0.0,
            float(norm_weight_offset),
            **constexprs,
            num_warps=num_warps,
            **compiler_options,
        )


def launch_grouped_dynamic_conv1d(  # noqa: PLR0913 - validated kernel launch arguments
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: int,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float = 0.0,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    return_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch grouped dynamic causal 1-D conv on GPU, handling arbitrary outer strides."""
    is_convrot = convrot_group_size > 0
    needs_out = is_convrot or (residual is None) or (norm_eps is not None) or return_output
    out = (
        torch.empty(x.shape, dtype=torch.int8 if is_convrot else x.dtype, device=x.device)
        if needs_out
        else None
    )
    qscale = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device) if is_convrot else None
    if x.numel() > 0:
        x_launch = x if x.stride(-1) == 1 else x.contiguous()
        base_launch = (
            None
            if base_kernel is None
            else (base_kernel if base_kernel.stride(-1) == 1 else base_kernel.contiguous())
        )
        target = AcceleratorTarget.from_device(x.device)
        for x3, d4, r3, o3, s2 in _iter_3d_views(x_launch, delta_kernel, residual, out, qscale):
            _launch_3d(
                x3,
                base_launch,
                d4,
                r3,
                o3,
                s2,
                block_size=block_size,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                norm_weight_offset=norm_weight_offset,
                convrot_group_size=convrot_group_size,
                convrot_input_scale=convrot_input_scale,
                target=target,
            )
    return (
        out if out is not None else x.new_empty((0,)),
        qscale if qscale is not None else torch.empty((0,), dtype=torch.float32, device=x.device),
    )


def compile_dynamic_conv1d_kernel(  # noqa: PLR0913 - offline compile probe parameters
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
    convrot_group_size: int = 0,
    has_static_scale: bool = False,
    return_output: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Offline-compile the active grouped dynamic conv1d kernel for ``target``."""
    ptr_ty = TRITON_FLOAT_POINTER_TYPES[dtype]
    if not has_norm and convrot_group_size == 0:
        block_c, num_warps = _select_tiled_schedule(channels)
        src = build_kernel_source(
            dynamic_conv1d_kernel,
            constexprs={
                "block_c": block_c,
                "static_k": kernel_size if kernel_size <= _MAX_STATIC_K else 0,
                "group_shift": _group_shift_for(group_size),
                "has_base": has_base,
                "has_residual": has_residual,
                "store_out": (not has_residual) or return_output,
            },
            overrides={
                "x_ptr": ptr_ty,
                "base_ptr": ptr_ty,
                "delta_ptr": ptr_ty,
                "res_ptr": ptr_ty,
                "out_ptr": ptr_ty,
            },
            align_ptrs=True,
        )
        return compile_fn(src, target, {"num_warps": num_warps})

    accel = AcceleratorTarget.from_compiler_target(target)
    _, num_warps, constexprs, compiler_options = _plan_row_kernel(
        accel,
        16,
        channels,
        kernel_size=kernel_size,
        group_size=group_size,
        has_base=has_base,
        has_residual=has_residual,
        has_norm=has_norm,
        has_norm_weight=has_norm_weight,
        convrot_group_size=convrot_group_size,
        has_static_scale=has_static_scale,
    )
    out_ptr_ty = "*i8" if convrot_group_size > 0 else ptr_ty
    scale_ptr_ty = "*fp32" if convrot_group_size > 0 else out_ptr_ty
    src = build_kernel_source(
        dynamic_conv1d_row_kernel,
        constexprs=constexprs,
        overrides={
            "x_ptr": ptr_ty,
            "base_ptr": ptr_ty,
            "delta_ptr": ptr_ty,
            "res_ptr": ptr_ty if has_residual else out_ptr_ty,
            "out_ptr": out_ptr_ty,
            "scale_ptr": scale_ptr_ty,
            "static_scale_ptr": "*fp32"
            if (convrot_group_size > 0 and has_static_scale)
            else scale_ptr_ty,
            "w_ptr": ptr_ty,
            "norm_eps": "fp32",
            "norm_weight_offset": "fp32",
        },
        align_ptrs=True,
    )
    return compile_fn(src, target, {"num_warps": num_warps, **compiler_options})


__all__ = [
    "compile_dynamic_conv1d_kernel",
    "launch_grouped_dynamic_conv1d",
]

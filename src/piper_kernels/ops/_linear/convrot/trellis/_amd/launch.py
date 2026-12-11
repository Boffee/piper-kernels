"""Thin mechanical AMD gfx1200/gfx1201 launchers and offline ISA compilers (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon import GluonASTSource

from piper_kernels._triton._amd_gluon_wave32 import (
    compile_rdna4_lds_gluon_kernel,
    dodge_rdna4_wave_cliff,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd.gluon_w8a8 import gluon_w8a8_compiler_options

from .._splitk_reduce import launch_w8a8_splitk_reduce
from ..contracts import MAX_MULTI_GEMV_PROJS, TrellisMultiGemvSlots
from .kernels import (
    trellis_fused_rotquant_gemv_kernel,
    trellis_gluon_w8a8_kernel,
    trellis_int8_dot4_gemv_kernel,
    trellis_int8_dot4_lds_gemv_kernel,
    trellis_int8_dot4_multi_gemv_kernel,
    trellis_int8_dot4_multi_lds_gemv_kernel,
    trellis_int8_dot4_splitk_gemv_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdGemvLaunch:
    """Resolved AMD wave32 ``v_dot4_i32_i8`` W8A8 GEMV launch spec."""

    block_m: int
    grid_n: int
    split_k: int = 1
    block_n: int = 1
    num_warps: int = 1
    unroll_k: int = 2


@dataclass(frozen=True, slots=True)
class AmdMultiWarpSplitkLaunch:
    """Resolved AMD multi-warp in-CTA Split-K prepared INT8 GEMV launch spec."""

    block_m: int
    num_warps: int
    bpw_k: int


@dataclass(frozen=True, slots=True)
class AmdMultiWarpLdsLaunch:
    """Resolved AMD multi-warp LDS-cached prepared INT8 GEMV launch spec."""

    block_m: int
    num_warps: int
    rows_per_warp: int = 1


type AmdMultiWarpLaunch = AmdMultiWarpSplitkLaunch | AmdMultiWarpLdsLaunch


@dataclass(frozen=True, slots=True)
class AmdFusedRotQuantLaunch:
    """Resolved AMD single-launch ConvRot H4(256) + INT8 quant + Trellis GEMV launch spec."""

    block_m: int
    num_warps: int
    rows_per_warp: int
    grid_n: int


@dataclass(frozen=True, slots=True)
class AmdGemmLaunch:
    """Resolved AMD LDS W8A8 WMMA GEMM launch spec."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int = 64
    split_k: int = 1
    group_m: int = 0
    num_stages: int = 1
    evict_b: bool = False
    accumulator_seed: int = 0


class _GluonKernel(Protocol):
    arg_names: list[str]


def _compile_gluon(
    kernel: _GluonKernel,
    signature: dict[str, str],
    constexprs: dict[str, object],
    *,
    target: GPUTarget,
    options: dict[str, object],
    compile_fn: TritonCompileFn,
) -> triton.compiler.CompiledKernel:
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(kernel, signature, attrs=attrs, constexprs=constexprs),
        target,
        options,
    )


def _float_tys(input_dtype: torch.dtype, bias_dtype: torch.dtype | None) -> tuple[str, str]:
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    return out_ty, out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]


def _multi_proj_args(slots: TrellisMultiGemvSlots) -> list[object]:
    return [
        arg
        for i in range(MAX_MULTI_GEMV_PROJS)
        for arg in (
            slots.bitstreams[i],
            slots.block_scales[i],
            slots.scales[i],
            slots.biases[i],
            slots.row_offsets[i],
            slots.outputs[i],
            slots.ns[i],
        )
    ]


def _multi_proj_signature(out_ty: str, bias_ty: str, *, include_bpr: bool) -> dict[str, str]:
    sig: dict[str, str] = {"xq_u32_ptr": "*u32", "x_scale_ptr": "*fp32"}
    for i in range(MAX_MULTI_GEMV_PROJS):
        sig.update(
            {
                f"bs{i}_ptr": "*u8",
                f"bscale{i}_ptr": "*u8",
                f"rscale{i}_ptr": "*fp32",
                f"bias{i}_ptr": bias_ty,
                f"roff{i}_ptr": "*i32",
                f"out{i}_ptr": out_ty,
                f"n{i}": "i32",
            }
        )
    sig["rows"] = "i32"
    if include_bpr:
        sig["blocks_per_row"] = "i32"
    return sig


def _multiwarp_single_signature(out_ty: str, bias_ty: str) -> dict[str, str]:
    return {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_u8_ptr": "*u8",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "row_offsets_ptr": "*i32",
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
    }


def _gemv_fused_constexprs(
    spec: AmdFusedRotQuantLaunch, *, in_features: int, has_bias: bool
) -> dict[str, object]:
    return {
        "in_features": in_features,
        "block_m": spec.block_m,
        "nw": spec.num_warps,
        "has_bias": has_bias,
    }


def _gemv_constexprs(
    spec: AmdGemvLaunch, *, block_size: int, blocks_per_row: int, has_bias: bool
) -> dict[str, object]:
    is_splitk = spec.split_k > 1
    return {
        "block_size": block_size,
        "block_m": spec.block_m,
        "is_splitk": is_splitk,
        "has_bias": (not is_splitk) and has_bias,
        "unroll_k": spec.unroll_k,
        "fast_bpr2": (not is_splitk) and (spec.block_m == 1) and (blocks_per_row == 2),
    }


def _gemv_multi_constexprs(
    spec: AmdGemvLaunch,
    *,
    num_projs: int,
    block_size: int,
    blocks_per_row: int,
    bias_mask: int,
) -> dict[str, object]:
    return {
        "num_projs": num_projs,
        "block_size": block_size,
        "block_m": spec.block_m,
        "bias_mask": bias_mask,
        "unroll_k": spec.unroll_k,
        "fast_bpr2": (spec.block_m == 1) and (blocks_per_row == 2),
    }


def _multiwarp_splitk_constexprs(
    spec: AmdMultiWarpSplitkLaunch, *, has_bias: bool
) -> dict[str, object]:
    return {
        "warps_k": spec.num_warps,
        "bpw_k": spec.bpw_k,
        "block_m": spec.block_m,
        "has_bias": has_bias,
    }


def _multiwarp_lds_constexprs(
    spec: AmdMultiWarpLdsLaunch, *, blocks_per_row: int, has_bias: bool
) -> dict[str, object]:
    return {
        "nw": spec.num_warps,
        "block_m": spec.block_m,
        "rows_per_warp": spec.rows_per_warp,
        "bpr": blocks_per_row,
        "has_bias": has_bias,
    }


def _multi_lds_constexprs(
    spec: AmdMultiWarpLdsLaunch, *, num_projs: int, blocks_per_row: int, bias_mask: int
) -> dict[str, object]:
    return {
        "num_projs": num_projs,
        "nw": spec.num_warps,
        "block_m": spec.block_m,
        "rows_per_warp": spec.rows_per_warp,
        "bpr": blocks_per_row,
        "bias_mask": bias_mask,
    }


def _gemm_constexprs(spec: AmdGemmLaunch, *, block_size: int, has_bias: bool) -> dict[str, object]:
    write_raw_int32 = spec.split_k > 1
    return {
        "block_m": spec.block_m,
        "block_n": spec.block_n,
        "block_k": spec.block_k,
        "warps_m": spec.warps_m,
        "num_warps_cfg": spec.num_warps,
        "block_size": block_size,
        "has_bias": (not write_raw_int32) and has_bias,
        "accumulator_seed": spec.accumulator_seed,
        "write_raw_int32": write_raw_int32,
        "group_m": spec.group_m,
        "num_stages": spec.num_stages,
        "evict_b": spec.evict_b,
    }


def launch_gemv_fused(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdFusedRotQuantLaunch,
) -> None:
    """Launch the single-kernel AMD fused rotate+quant+Trellis GEMV."""
    rows, in_features = input_2d.shape
    constexprs = _gemv_fused_constexprs(spec, in_features=in_features, has_bias=bias is not None)
    with device_context(input_2d.device):
        trellis_fused_rotquant_gemv_kernel[(spec.grid_n,)](
            input_2d,
            bitstreams.view(-1),
            block_scales,
            scale.reshape(-1),
            bias if bias is not None else output,
            row_offsets,
            output,
            rows,
            block_scales.shape[0],
            spec.rows_per_warp,
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def compile_gemv_fused(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdFusedRotQuantLaunch,
    in_features: int,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD single-launch fused rotate+quant+Trellis GEMV offline."""
    in_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    sig = {
        "x_ptr": in_ty,
        "bs_u8_ptr": "*u8",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "row_offsets_ptr": "*i32",
        "out_ptr": in_ty,
        "rows": "i32",
        "out_features": "i32",
        "rows_per_warp": "i32",
    }
    return compile_rdna4_lds_gluon_kernel(
        trellis_fused_rotquant_gemv_kernel,
        target,
        sig,
        _gemv_fused_constexprs(spec, in_features=in_features, has_bias=bias_dtype is not None),
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


def launch_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdGemvLaunch,
) -> None:
    """Launch AMD wave32 ``v_dot4_i32_i8`` W8A8 GEMV."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    is_splitk = spec.split_k > 1
    row_scale = scale.reshape(-1)
    grid = (spec.grid_n, triton.cdiv(m, spec.block_m), spec.split_k)
    constexprs = _gemv_constexprs(
        spec,
        block_size=in_features // blocks_per_row,
        blocks_per_row=blocks_per_row,
        has_bias=bias is not None,
    )
    with device_context(input_qdata.device):
        partial = (
            torch.empty((spec.split_k, m, n), device=input_qdata.device, dtype=torch.int32)
            if is_splitk
            else None
        )
        trellis_int8_dot4_gemv_kernel[grid](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1),
            block_scales,
            row_scale,
            None if is_splitk else bias,
            row_offsets,
            partial if partial is not None else output,
            m,
            n,
            blocks_per_row,
            spec.split_k,
            **constexprs,
            num_warps=spec.num_warps,
        )
        if partial is not None:
            launch_w8a8_splitk_reduce(
                partial,
                input_scale,
                row_scale,
                bias,
                output,
                m=m,
                n=n,
                split_k=spec.split_k,
                explicit_bias_fma=False,
            )


def compile_gemv(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdGemvLaunch,
    block_size: int,
    blocks_per_row: int,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD wave32 ``v_dot4_i32_i8`` W8A8 GEMV kernel offline."""
    constexprs = _gemv_constexprs(
        spec, block_size=block_size, blocks_per_row=blocks_per_row, has_bias=bias_dtype is not None
    )
    is_splitk = bool(constexprs["is_splitk"])
    has_bias = bool(constexprs["has_bias"])
    out_ty = "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    sig: dict[str, str] = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_u8_ptr": "*u8",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        **({"bias_ptr": TRITON_FLOAT_POINTER_TYPES[bias_dtype]} if has_bias and bias_dtype else {}),
        "row_offsets_ptr": "*i32",
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "split_k": "i32",
    }
    if not has_bias:
        constexprs = {"bias_ptr": None, **constexprs}
    return _compile_gluon(
        trellis_int8_dot4_gemv_kernel,
        sig,
        constexprs,
        target=target,
        options={"num_warps": spec.num_warps},
        compile_fn=compile_fn,
    )


def launch_gemv_multi(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvSlots,
    *,
    spec: AmdGemvLaunch,
) -> None:
    """Launch fused AMD multi-projection W8A8 GEMV across 2..4 aligned siblings."""
    grid = (spec.grid_n, triton.cdiv(slots.m, spec.block_m))
    constexprs = _gemv_multi_constexprs(
        spec,
        num_projs=slots.num_projs,
        block_size=slots.block_size,
        blocks_per_row=slots.blocks_per_row,
        bias_mask=slots.bias_mask,
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_multi_gemv_kernel[grid](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            *_multi_proj_args(slots),
            slots.m,
            slots.blocks_per_row,
            **constexprs,
            num_warps=spec.num_warps,
        )


def compile_gemv_multi(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdGemvLaunch,
    num_projs: int,
    block_size: int,
    blocks_per_row: int,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD multi-projection W8A8 GEMV kernel offline."""
    out_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
    return _compile_gluon(
        trellis_int8_dot4_multi_gemv_kernel,
        _multi_proj_signature(out_ty, bias_ty, include_bpr=True),
        _gemv_multi_constexprs(
            spec,
            num_projs=num_projs,
            block_size=block_size,
            blocks_per_row=blocks_per_row,
            bias_mask=bias_mask,
        ),
        target=target,
        options={"num_warps": spec.num_warps},
        compile_fn=compile_fn,
    )


def launch_gemv_multiwarp_splitk(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdMultiWarpSplitkLaunch,
) -> None:
    """Launch AMD multi-warp in-CTA Split-K prepared Trellis GEMV."""
    n = block_scales.shape[0]
    grid_n = dodge_rdna4_wave_cliff(n, spec.num_warps)
    constexprs = _multiwarp_splitk_constexprs(spec, has_bias=bias is not None)
    with device_context(input_qdata.device):
        trellis_int8_dot4_splitk_gemv_kernel[(grid_n,)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1),
            block_scales,
            scale.reshape(-1),
            bias if bias is not None else output,
            row_offsets,
            output,
            input_qdata.shape[0],
            n,
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def compile_gemv_multiwarp_splitk(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdMultiWarpSplitkLaunch,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD multi-warp in-CTA Split-K prepared Trellis GEMV kernel offline."""
    out_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    return compile_rdna4_lds_gluon_kernel(
        trellis_int8_dot4_splitk_gemv_kernel,
        target,
        _multiwarp_single_signature(out_ty, bias_ty),
        _multiwarp_splitk_constexprs(spec, has_bias=bias_dtype is not None),
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


def launch_gemv_multiwarp_lds(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdMultiWarpLdsLaunch,
) -> None:
    """Launch AMD multi-warp LDS-cached prepared Trellis GEMV."""
    n, blocks_per_row = block_scales.shape
    grid_n = dodge_rdna4_wave_cliff(
        triton.cdiv(n, spec.num_warps * spec.rows_per_warp), spec.num_warps
    )
    constexprs = _multiwarp_lds_constexprs(
        spec, blocks_per_row=blocks_per_row, has_bias=bias is not None
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_lds_gemv_kernel[(grid_n,)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1),
            block_scales,
            scale.reshape(-1),
            bias if bias is not None else output,
            row_offsets,
            output,
            input_qdata.shape[0],
            n,
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def compile_gemv_multiwarp_lds(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdMultiWarpLdsLaunch,
    blocks_per_row: int,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD multi-warp LDS-cached prepared Trellis GEMV kernel offline."""
    out_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    return compile_rdna4_lds_gluon_kernel(
        trellis_int8_dot4_lds_gemv_kernel,
        target,
        _multiwarp_single_signature(out_ty, bias_ty),
        _multiwarp_lds_constexprs(
            spec, blocks_per_row=blocks_per_row, has_bias=bias_dtype is not None
        ),
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


def launch_gemv_multi_lds(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvSlots,
    *,
    spec: AmdMultiWarpLdsLaunch,
) -> None:
    """Launch AMD multi-warp LDS-cached ``x_q`` GEMV across 2..4 sibling projections."""
    cta_n = spec.num_warps * spec.rows_per_warp
    total_ctas = sum(triton.cdiv(slots.ns[i], cta_n) for i in range(slots.num_projs))
    grid_n = dodge_rdna4_wave_cliff(total_ctas, spec.num_warps)
    constexprs = _multi_lds_constexprs(
        spec,
        num_projs=slots.num_projs,
        blocks_per_row=slots.blocks_per_row,
        bias_mask=slots.bias_mask,
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_multi_lds_gemv_kernel[(grid_n,)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            *_multi_proj_args(slots),
            slots.m,
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def compile_gemv_multi_lds(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdMultiWarpLdsLaunch,
    num_projs: int,
    blocks_per_row: int,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD multi-warp LDS sibling-projection GEMV kernel offline."""
    out_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
    return compile_rdna4_lds_gluon_kernel(
        trellis_int8_dot4_multi_lds_gemv_kernel,
        target,
        _multi_proj_signature(out_ty, bias_ty, include_bpr=False),
        _multi_lds_constexprs(
            spec, num_projs=num_projs, blocks_per_row=blocks_per_row, bias_mask=bias_mask
        ),
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


def launch_gemm(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdGemmLaunch,
) -> None:
    """Launch the AMD LDS W8A8 WMMA GEMM kernel."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    m_tiles = triton.cdiv(m, spec.block_m)
    n_tiles = triton.cdiv(n, spec.block_n)
    write_raw_int32 = spec.split_k > 1
    blk_per_split = triton.cdiv(blocks_per_row, spec.split_k)
    constexprs = _gemm_constexprs(
        spec, block_size=in_features // blocks_per_row, has_bias=bias is not None
    )
    compiler_options = gluon_w8a8_compiler_options()

    with device_context(input_qdata.device):
        if write_raw_int32:
            partial = torch.empty(
                (spec.split_k, m, n), device=input_qdata.device, dtype=torch.int32
            )
            kernel_out = kernel_bias = partial
            grid: tuple[int, ...] = (n_tiles, m_tiles, spec.split_k)
        else:
            partial = None
            kernel_out = output
            kernel_bias = bias if bias is not None else output
            grid = (m_tiles * n_tiles,) if spec.group_m > 0 else (n_tiles, m_tiles)

        trellis_gluon_w8a8_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            kernel_bias,
            kernel_out,
            m,
            n,
            blocks_per_row,
            blk_per_split,
            **constexprs,
            **compiler_options,
            num_warps=spec.num_warps,
        )
        if partial is not None:
            launch_w8a8_splitk_reduce(
                partial,
                input_scale,
                scale,
                bias,
                output,
                m=m,
                n=n,
                split_k=spec.split_k,
                explicit_bias_fma=False,
            )


def compile_gemm(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdGemmLaunch,
    block_size: int,
) -> triton.compiler.CompiledKernel:
    """Compile the AMD LDS W8A8 WMMA GEMM kernel offline."""
    write_raw_int32 = spec.split_k > 1
    out_ty, bias_ty = ("*i32", "*i32") if write_raw_int32 else _float_tys(input_dtype, bias_dtype)
    sig: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "row_offsets_ptr": "*i32",
        "bias_ptr": bias_ty,
        "out_ptr": out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "blk_per_split": "i32",
    }
    return _compile_gluon(
        trellis_gluon_w8a8_kernel,
        sig,
        _gemm_constexprs(spec, block_size=block_size, has_bias=bias_dtype is not None),
        target=target,
        options={"num_warps": spec.num_warps, **gluon_w8a8_compiler_options()},
        compile_fn=compile_fn,
    )


__all__ = [
    "AmdFusedRotQuantLaunch",
    "AmdGemmLaunch",
    "AmdGemvLaunch",
    "AmdMultiWarpLaunch",
    "AmdMultiWarpLdsLaunch",
    "AmdMultiWarpSplitkLaunch",
    "compile_gemm",
    "compile_gemv",
    "compile_gemv_fused",
    "compile_gemv_multi",
    "compile_gemv_multi_lds",
    "compile_gemv_multiwarp_lds",
    "compile_gemv_multiwarp_splitk",
    "launch_gemm",
    "launch_gemv",
    "launch_gemv_fused",
    "launch_gemv_multi",
    "launch_gemv_multi_lds",
    "launch_gemv_multiwarp_lds",
    "launch_gemv_multiwarp_splitk",
]

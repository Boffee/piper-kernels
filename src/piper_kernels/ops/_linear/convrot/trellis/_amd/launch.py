"""Thin mechanical AMD gfx1200/gfx1201 launchers and offline ISA compiler (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton._amd.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    compile_gluon_kernel,
    default_triton_compile,
    opt_ptr,
)
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels.weights.trellis._amd import gemm_w8a8_compiler_options
from piper_kernels.weights.trellis._layout import uniform_bpb

from ..contracts import MAX_MULTI_GEMV_PROJS, TrellisMultiGemvOperands
from .kernels import (
    trellis_fused_rotquant_gemv_amd_kernel,
    trellis_int8_dot4_gemv_amd_kernel,
    trellis_int8_dot4_lds_gemv_amd_kernel,
    trellis_int8_dot4_multi_gemv_amd_kernel,
    trellis_int8_dot4_multi_lds_gemv_amd_kernel,
    trellis_int8_dot4_splitk_gemv_amd_kernel,
    trellis_w8a8_gemm_amd_kernel,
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
class AmdGemvSplitkLaunch:
    """Resolved AMD multi-warp in-CTA Split-K prepared INT8 GEMV launch spec."""

    block_m: int
    num_warps: int
    bpw_k: int


@dataclass(frozen=True, slots=True)
class AmdGemvLdsLaunch:
    """Resolved AMD multi-warp LDS-cached prepared INT8 GEMV launch spec."""

    block_m: int
    num_warps: int
    rows_per_warp: int = 1
    tile_b: int = 0


type AmdGemvMultiWarpLaunch = AmdGemvSplitkLaunch | AmdGemvLdsLaunch


@dataclass(frozen=True, slots=True)
class AmdGemvFusedLaunch:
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


type AmdLaunchSpec = (
    AmdGemvLaunch | AmdGemvSplitkLaunch | AmdGemvLdsLaunch | AmdGemvFusedLaunch | AmdGemmLaunch
)


def _amd_arg_type(name: str) -> str:
    if name == "a_ptr":
        return "*i8"
    if name.endswith("_u32_ptr"):
        return "*u32"
    if name.endswith("_ptr"):
        if name.startswith(("bs", "bscale", "b_scale")):
            return "*u8"
        if "scale" in name:
            return "*fp32"
        return "*i32"
    return "i32"


def _float_tys(input_dtype: torch.dtype, bias_dtype: torch.dtype | None) -> tuple[str, str]:
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    return out_ty, out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]


def _alloc_splitk_scratch(
    dev: torch.device,
    *,
    is_splitk: bool,
    split_k: int,
    m: int,
    n: int,
    num_tiles: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not is_splitk:
        return None, None
    return (
        torch.empty((split_k, m, n), device=dev, dtype=torch.int32),
        acquire_last_cta_counters(dev, num_tiles),
    )


def _multi_proj_args(slots: TrellisMultiGemvOperands) -> list[object]:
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
            slots.uniform_bpbs[i],
        )
    ]


def _multi_proj_overrides(
    out_ty: str, bias_ty: str, *, has_row_offsets: bool
) -> dict[str, str | None]:
    ov: dict[str, str | None] = {}
    for i in range(MAX_MULTI_GEMV_PROJS):
        ov[f"bias{i}_ptr"] = bias_ty
        ov[f"roff{i}_ptr"] = opt_ptr(has_row_offsets, "*i32")
        ov[f"out{i}_ptr"] = out_ty
    return ov


def _gemv_fused_constexprs(
    spec: AmdGemvFusedLaunch, *, in_features: int, has_bias: bool, has_row_offsets: bool
) -> dict[str, object]:
    return {
        "in_features": in_features,
        "block_m": spec.block_m,
        "nw": spec.num_warps,
        "has_bias": has_bias,
        "has_row_offsets": has_row_offsets,
    }


def _gemv_constexprs(
    spec: AmdGemvLaunch,
    *,
    block_size: int,
    blocks_per_row: int,
    has_row_offsets: bool,
    has_bias: bool = False,
    num_projs: int = 1,
    bias_mask: int = 0,
) -> dict[str, object]:
    is_splitk = num_projs == 1 and spec.split_k > 1
    out: dict[str, object] = {
        "block_size": block_size,
        "block_m": spec.block_m,
        "unroll_k": spec.unroll_k,
        "fast_bpr2": (not is_splitk) and (spec.block_m == 1) and (blocks_per_row == 2),
        "has_row_offsets": has_row_offsets,
    }
    if num_projs > 1:
        out.update(num_projs=num_projs, bias_mask=bias_mask)
    else:
        out.update(is_splitk=is_splitk, has_bias=has_bias)
    return out


def _multiwarp_splitk_constexprs(
    spec: AmdGemvSplitkLaunch, *, has_bias: bool, has_row_offsets: bool
) -> dict[str, object]:
    return {
        "warps_k": spec.num_warps,
        "bpw_k": spec.bpw_k,
        "block_m": spec.block_m,
        "has_bias": has_bias,
        "has_row_offsets": has_row_offsets,
    }


def resolve_lds_bscale_mode(
    blocks_per_row: int,
    *,
    row_counts: Sequence[int] = (),
    ptr_aligned: bool = True,
) -> int:
    """Resolve LDS ``bscale_mode`` (``2`` bulk u32, ``1`` shifted u32, ``0`` u8 fallback)."""
    if not ptr_aligned:
        return 0
    if blocks_per_row % 4 == 0:
        return 2
    if all((n * blocks_per_row) % 4 == 0 for n in row_counts):
        return 1
    return 0


def _lds_constexprs(
    spec: AmdGemvLdsLaunch,
    *,
    blocks_per_row: int,
    bscale_mode: int,
    has_row_offsets: bool,
    has_bias: bool = False,
    num_projs: int = 1,
    bias_mask: int = 0,
) -> dict[str, object]:
    tile_b = spec.tile_b
    out: dict[str, object] = {
        "nw": spec.num_warps,
        "block_m": spec.block_m,
        "multi_row": tile_b == 0 and spec.rows_per_warp > 1,
        "bpr_static": blocks_per_row if tile_b == 0 else 0,
        "tile_b": tile_b,
        "rem_b": (blocks_per_row % tile_b) if tile_b > 0 else 0,
        "bscale_mode": bscale_mode,
        "has_row_offsets": has_row_offsets,
    }
    if num_projs > 1:
        out.update(num_projs=num_projs, bias_mask=bias_mask)
    else:
        out["has_bias"] = has_bias
    return out


def _gemm_constexprs(
    spec: AmdGemmLaunch, *, block_size: int, has_bias: bool, has_row_offsets: bool
) -> dict[str, object]:
    return {
        "block_m": spec.block_m,
        "block_n": spec.block_n,
        "block_k": spec.block_k,
        "warps_m": spec.warps_m,
        "num_warps_cfg": spec.num_warps,
        "block_size": block_size,
        "has_bias": has_bias,
        "accumulator_seed": spec.accumulator_seed,
        "is_splitk": spec.split_k > 1,
        "group_m": spec.group_m,
        "num_stages": spec.num_stages,
        "evict_b": spec.evict_b,
        "has_row_offsets": has_row_offsets,
    }


def launch_gemv_fused(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdGemvFusedLaunch,
) -> None:
    """Launch the single-kernel AMD fused rotate+quant+Trellis GEMV."""
    rows, in_features = input_2d.shape
    constexprs = _gemv_fused_constexprs(
        spec,
        in_features=in_features,
        has_bias=bias is not None,
        has_row_offsets=row_offsets is not None,
    )
    with device_context(input_2d.device):
        trellis_fused_rotquant_gemv_amd_kernel[(spec.grid_n,)](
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
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def launch_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdGemvLaunch,
) -> None:
    """Launch AMD wave32 ``v_dot4_i32_i8`` W8A8 GEMV."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    m_tiles = triton.cdiv(m, spec.block_m)
    constexprs = _gemv_constexprs(
        spec,
        block_size=in_features // blocks_per_row,
        blocks_per_row=blocks_per_row,
        has_bias=bias is not None,
        has_row_offsets=row_offsets is not None,
    )
    dev = input_qdata.device
    with device_context(dev):
        partial, done_cnt = _alloc_splitk_scratch(
            dev, is_splitk=spec.split_k > 1, split_k=spec.split_k, m=m, n=n, num_tiles=n * m_tiles
        )
        trellis_int8_dot4_gemv_amd_kernel[(spec.grid_n, m_tiles, spec.split_k)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1),
            block_scales,
            scale.reshape(-1),
            bias,
            row_offsets,
            output,
            partial,
            done_cnt,
            m,
            n,
            blocks_per_row,
            spec.split_k,
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            num_warps=spec.num_warps,
        )


def launch_gemv_multi(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvOperands,
    *,
    spec: AmdGemvLaunch,
) -> None:
    """Launch fused AMD multi-projection W8A8 GEMV across 2..4 aligned siblings."""
    grid = (spec.grid_n, triton.cdiv(slots.m, spec.block_m))
    constexprs = _gemv_constexprs(
        spec,
        num_projs=slots.num_projs,
        block_size=slots.block_size,
        blocks_per_row=slots.blocks_per_row,
        bias_mask=slots.bias_mask,
        has_row_offsets=slots.has_row_offsets,
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_multi_gemv_amd_kernel[grid](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            *_multi_proj_args(slots),
            slots.m,
            slots.blocks_per_row,
            **constexprs,
            num_warps=spec.num_warps,
        )


def launch_gemv_multiwarp_splitk(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdGemvSplitkLaunch,
) -> None:
    """Launch AMD multi-warp in-CTA Split-K prepared Trellis GEMV."""
    n, blocks_per_row = block_scales.shape
    grid_n = dodge_rdna4_wave_cliff(n, spec.num_warps)
    constexprs = _multiwarp_splitk_constexprs(
        spec, has_bias=bias is not None, has_row_offsets=row_offsets is not None
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_splitk_gemv_amd_kernel[(grid_n,)](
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
            blocks_per_row,
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def launch_gemv_multiwarp_lds(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: AmdGemvLdsLaunch,
) -> None:
    """Launch AMD multi-warp LDS-cached prepared Trellis GEMV."""
    n, blocks_per_row = block_scales.shape
    grid_n = dodge_rdna4_wave_cliff(
        triton.cdiv(n, spec.num_warps * spec.rows_per_warp), spec.num_warps
    )
    constexprs = _lds_constexprs(
        spec,
        blocks_per_row=blocks_per_row,
        bscale_mode=resolve_lds_bscale_mode(
            blocks_per_row,
            row_counts=(n,),
            ptr_aligned=block_scales.data_ptr() % 4 == 0,
        ),
        has_bias=bias is not None,
        has_row_offsets=row_offsets is not None,
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_lds_gemv_amd_kernel[(grid_n,)](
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
            blocks_per_row,
            spec.rows_per_warp,
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def launch_gemv_multi_lds(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvOperands,
    *,
    spec: AmdGemvLdsLaunch,
) -> None:
    """Launch AMD multi-warp LDS-cached ``x_q`` GEMV across 2..4 sibling projections."""
    cta_n = spec.num_warps * spec.rows_per_warp
    total_ctas = sum(triton.cdiv(slots.ns[i], cta_n) for i in range(slots.num_projs))
    grid_n = dodge_rdna4_wave_cliff(total_ctas, spec.num_warps)
    constexprs = _lds_constexprs(
        spec,
        num_projs=slots.num_projs,
        blocks_per_row=slots.blocks_per_row,
        bscale_mode=resolve_lds_bscale_mode(
            slots.blocks_per_row,
            row_counts=slots.ns[: slots.num_projs],
            ptr_aligned=all(t.data_ptr() % 4 == 0 for t in slots.block_scales[: slots.num_projs]),
        ),
        bias_mask=slots.bias_mask,
        has_row_offsets=slots.has_row_offsets,
    )
    with device_context(input_qdata.device):
        trellis_int8_dot4_multi_lds_gemv_amd_kernel[(grid_n,)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            *_multi_proj_args(slots),
            slots.m,
            slots.blocks_per_row,
            spec.rows_per_warp,
            **constexprs,
            num_warps=spec.num_warps,
            **lds_only_fence_options(True),
        )


def launch_gemm(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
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
    is_splitk = spec.split_k > 1
    blk_per_split = triton.cdiv(blocks_per_row, spec.split_k)
    constexprs = _gemm_constexprs(
        spec,
        block_size=in_features // blocks_per_row,
        has_bias=bias is not None,
        has_row_offsets=row_offsets is not None,
    )
    dev = input_qdata.device

    with device_context(dev):
        partial, done_cnt = _alloc_splitk_scratch(
            dev,
            is_splitk=is_splitk,
            split_k=spec.split_k,
            m=m,
            n=n,
            num_tiles=m_tiles * n_tiles,
        )
        grid: tuple[int, ...] = (
            (n_tiles, m_tiles, spec.split_k)
            if is_splitk
            else ((m_tiles * n_tiles,) if spec.group_m > 0 else (n_tiles, m_tiles))
        )
        trellis_w8a8_gemm_amd_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams.view(-1),
            block_scales,
            scale,
            row_offsets,
            bias if bias is not None else output,
            output,
            partial,
            done_cnt,
            m,
            n,
            blocks_per_row,
            blk_per_split,
            spec.split_k,
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            **gemm_w8a8_compiler_options(),
            num_warps=spec.num_warps,
        )


def compile_spec(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdLaunchSpec,
    block_size: int,
    in_features: int,
    num_projs: int = 1,
    has_row_offsets: bool = True,
    bscale_mode: int | None = None,
) -> triton.compiler.CompiledKernel:
    """Compile any resolved AMD Trellis linear launch spec offline."""
    out_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    has_bias = bias_dtype is not None
    blocks_per_row = in_features // block_size
    options: dict[str, object] | None = None
    overrides: dict[str, str | None]

    if isinstance(spec, AmdGemvFusedLaunch):
        kernel = trellis_fused_rotquant_gemv_amd_kernel
        constexprs = _gemv_fused_constexprs(
            spec, in_features=in_features, has_bias=has_bias, has_row_offsets=has_row_offsets
        )
        overrides = {
            "x_ptr": out_ty,
            "bias_ptr": bias_ty,
            "row_offsets_ptr": opt_ptr(has_row_offsets, "*i32"),
            "out_ptr": out_ty,
        }
        options = lds_only_fence_options(True)
    elif isinstance(spec, AmdGemvSplitkLaunch):
        kernel = trellis_int8_dot4_splitk_gemv_amd_kernel
        constexprs = _multiwarp_splitk_constexprs(
            spec, has_bias=has_bias, has_row_offsets=has_row_offsets
        )
        overrides = {
            "bias_ptr": bias_ty,
            "row_offsets_ptr": opt_ptr(has_row_offsets, "*i32"),
            "out_ptr": out_ty,
        }
        options = lds_only_fence_options(True)
    elif isinstance(spec, AmdGemvLdsLaunch):
        is_multi = num_projs > 1
        kernel = (
            trellis_int8_dot4_multi_lds_gemv_amd_kernel
            if is_multi
            else trellis_int8_dot4_lds_gemv_amd_kernel
        )
        bias_mask = ((1 << num_projs) - 1) if has_bias else 0
        resolved_bscale_mode = (
            resolve_lds_bscale_mode(blocks_per_row) if bscale_mode is None else bscale_mode
        )
        constexprs = _lds_constexprs(
            spec,
            blocks_per_row=blocks_per_row,
            bscale_mode=resolved_bscale_mode,
            has_bias=has_bias,
            num_projs=num_projs,
            bias_mask=bias_mask,
            has_row_offsets=has_row_offsets,
        )
        overrides = (
            _multi_proj_overrides(out_ty, bias_ty, has_row_offsets=has_row_offsets)
            if is_multi
            else {
                "bias_ptr": bias_ty,
                "row_offsets_ptr": opt_ptr(has_row_offsets, "*i32"),
                "out_ptr": out_ty,
            }
        )
        options = lds_only_fence_options(True)
    elif isinstance(spec, AmdGemvLaunch):
        is_multi = num_projs > 1
        kernel = (
            trellis_int8_dot4_multi_gemv_amd_kernel
            if is_multi
            else trellis_int8_dot4_gemv_amd_kernel
        )
        bias_mask = ((1 << num_projs) - 1) if has_bias else 0
        constexprs = _gemv_constexprs(
            spec,
            block_size=block_size,
            blocks_per_row=blocks_per_row,
            has_bias=has_bias,
            num_projs=num_projs,
            bias_mask=bias_mask,
            has_row_offsets=has_row_offsets,
        )
        if is_multi:
            overrides = _multi_proj_overrides(out_ty, bias_ty, has_row_offsets=has_row_offsets)
        else:
            is_splitk = spec.split_k > 1
            overrides = {
                "bias_ptr": None if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype],
                "row_offsets_ptr": opt_ptr(has_row_offsets, "*i32"),
                "out_ptr": out_ty,
                "partial_ptr": opt_ptr(is_splitk, "*i32"),
                "done_cnt_ptr": opt_ptr(is_splitk, "*i32"),
            }
    else:
        kernel = trellis_w8a8_gemm_amd_kernel
        is_splitk = spec.split_k > 1
        constexprs = _gemm_constexprs(
            spec, block_size=block_size, has_bias=has_bias, has_row_offsets=has_row_offsets
        )
        overrides = {
            "row_offsets_ptr": opt_ptr(has_row_offsets, "*i32"),
            "bias_ptr": bias_ty,
            "out_ptr": out_ty,
            "partial_ptr": opt_ptr(is_splitk, "*i32"),
            "done_cnt_ptr": opt_ptr(is_splitk, "*i32"),
        }
        options = gemm_w8a8_compiler_options()

    return compile_gluon_kernel(
        kernel,
        target,
        constexprs=constexprs,
        overrides=overrides,
        default_arg_type=_amd_arg_type,
        options=options,
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


__all__ = [
    "AmdGemmLaunch",
    "AmdGemvFusedLaunch",
    "AmdGemvLaunch",
    "AmdGemvLdsLaunch",
    "AmdGemvMultiWarpLaunch",
    "AmdGemvSplitkLaunch",
    "AmdLaunchSpec",
    "compile_spec",
    "launch_gemm",
    "launch_gemv",
    "launch_gemv_fused",
    "launch_gemv_multi",
    "launch_gemv_multi_lds",
    "launch_gemv_multiwarp_lds",
    "launch_gemv_multiwarp_splitk",
    "resolve_lds_bscale_mode",
]

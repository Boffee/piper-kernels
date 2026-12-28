"""Thin mechanical NVIDIA SM80+ launchers and offline ISA compiler (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    compile_gluon_kernel,
    default_triton_compile,
    opt_ptr,
)
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels.weights.trellis._layout import uniform_bpb
from piper_kernels.weights.trellis._nvidia.gemm_w8a8 import gemm_w8a8_launch_opts

from ..contracts import MAX_MULTI_GEMV_PROJS, TrellisMultiGemvOperands
from .kernels import (
    trellis_dp4a_w8a8_gemv_nvidia_kernel,
    trellis_dp4a_w8a8_multi_gemv_nvidia_kernel,
    trellis_w8a8_gemm_nvidia_kernel,
    trellis_w8a8_multi_gemm_nvidia_kernel,
)


@dataclass(frozen=True, slots=True)
class NvidiaGemvLaunch:
    """Resolved NVIDIA SM80+ ``dp4a`` W8A8 GEMV launch spec."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    split_k: int
    warps_k: int = 1
    maxnreg: int | None = None
    use_pdl: bool = False

    @property
    def warps_n(self) -> int:
        """Row-parallel warps per CTA."""
        return self.num_warps // self.warps_k

    @property
    def block_n(self) -> int:
        """Output rows computed per CTA."""
        return self.warps_n * self.rows_per_warp


@dataclass(frozen=True, slots=True)
class NvidiaGemmLaunch:
    """Resolved NVIDIA SM80+ SMEM W8A8 ``mma_v2`` GEMM launch spec."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    split_k: int
    maxnreg: int | None = None

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


type NvidiaLaunchSpec = NvidiaGemvLaunch | NvidiaGemmLaunch


def _nvidia_arg_type(name: str) -> str:
    if name == "a_ptr":
        return "*i8"
    if name.endswith("_u32_ptr"):
        return "*u32"
    if name.endswith("_bytes"):
        return "i64"
    if not name.endswith("_ptr"):
        return "i32"
    if name.startswith(("bs", "b_scale")):
        return "*u8"
    return "*fp32" if "scale" in name else "*i32"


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


def _gemv_constexprs(
    spec: NvidiaGemvLaunch,
    *,
    block_size: int,
    has_row_offsets: bool,
    has_bias: bool = False,
    num_projs: int = 1,
    bias_mask: int = 0,
) -> dict[str, object]:
    out: dict[str, object] = {
        "block_m": spec.block_m,
        "block_k": spec.block_k,
        "block_size": block_size,
        "rows_per_warp": spec.rows_per_warp,
        "num_warps_cfg": spec.num_warps,
        "warps_k": spec.warps_k,
        "pdl_wait": spec.use_pdl,
        "has_row_offsets": has_row_offsets,
    }
    if num_projs > 1:
        out.update(num_projs=num_projs, bias_mask=bias_mask)
    else:
        out.update(has_bias=has_bias, is_splitk=spec.split_k > 1)
    return out


def _multi_proj_args(slots: TrellisMultiGemvOperands) -> list[object]:
    return [
        arg
        for i in range(MAX_MULTI_GEMV_PROJS)
        for arg in (
            slots.bitstreams[i],
            slots.block_scales[i],
            slots.scales[i],
            slots.row_offsets[i],
            slots.biases[i],
            slots.outputs[i],
            slots.ns[i],
            slots.bs_bytes[i],
            slots.uniform_bpbs[i],
        )
    ]


def _multi_proj_overrides(
    out_ty: str, bias_ty: str, *, has_row_offsets: bool
) -> dict[str, str | None]:
    overrides: dict[str, str | None] = {}
    for i in range(MAX_MULTI_GEMV_PROJS):
        overrides[f"row_offsets{i}_ptr"] = opt_ptr(has_row_offsets, "*i32")
        overrides[f"bias{i}_ptr"] = bias_ty
        overrides[f"out{i}_ptr"] = out_ty
    return overrides


def _gemm_constexprs(
    spec: NvidiaGemmLaunch,
    *,
    block_size: int,
    has_row_offsets: bool,
    has_bias: bool = False,
    num_projs: int = 1,
    bias_mask: int = 0,
) -> dict[str, object]:
    out: dict[str, object] = {
        "block_m": spec.block_m,
        "block_n": spec.block_n,
        "block_k": spec.block_k,
        "warps_m": spec.warps_m,
        "warps_n": spec.warps_n,
        "block_size": block_size,
        "is_splitk": spec.split_k > 1,
        "has_row_offsets": has_row_offsets,
    }
    if num_projs > 1:
        out["bias_mask"] = bias_mask
    else:
        out["has_bias"] = has_bias
    return out


def launch_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: NvidiaGemvLaunch,
) -> None:
    """Launch SM80+ ``dp4a`` W8A8 GEMV."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    is_splitk = spec.split_k > 1
    n_tiles = triton.cdiv(n, spec.block_n)
    grid: tuple[int, ...] = (n_tiles, spec.split_k) if is_splitk else (n_tiles,)
    constexprs = _gemv_constexprs(
        spec,
        block_size=in_features // blocks_per_row,
        has_bias=bias is not None,
        has_row_offsets=row_offsets is not None,
    )
    launch_opts = gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg, launch_pdl=spec.use_pdl)
    dev = input_qdata.device

    with device_context(dev):
        partial, done_cnt = _alloc_splitk_scratch(
            dev, is_splitk=is_splitk, split_k=spec.split_k, m=m, n=n, num_tiles=n_tiles
        )
        trellis_dp4a_w8a8_gemv_nvidia_kernel[grid](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            bitstreams,
            block_scales,
            row_scale.reshape(-1),
            row_offsets,
            bias if bias is not None else output,
            output,
            partial,
            done_cnt,
            m,
            n,
            blocks_per_row,
            bitstreams.numel(),
            spec.split_k,
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            **launch_opts,
        )


def launch_gemv_multi(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvOperands,
    *,
    spec: NvidiaGemvLaunch,
) -> None:
    """Launch SM80+ ``dp4a`` W8A8 GEMV across 2..4 aligned siblings."""
    total_tiles = sum(triton.cdiv(n, spec.block_n) for n in slots.ns[: slots.num_projs])
    constexprs = _gemv_constexprs(
        spec,
        num_projs=slots.num_projs,
        block_size=slots.block_size,
        bias_mask=slots.bias_mask,
        has_row_offsets=slots.has_row_offsets,
    )
    launch_opts = gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg, launch_pdl=spec.use_pdl)
    with device_context(input_qdata.device):
        trellis_dp4a_w8a8_multi_gemv_nvidia_kernel[(total_tiles,)](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            *_multi_proj_args(slots),
            slots.m,
            slots.blocks_per_row,
            **constexprs,
            **launch_opts,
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
    spec: NvidiaGemmLaunch,
) -> None:
    """Launch SM80+ SMEM W8A8 ``mma_v2`` GEMM."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    tiles = triton.cdiv(m, spec.block_m) * triton.cdiv(n, spec.block_n)
    is_splitk = spec.split_k > 1
    grid: tuple[int, ...] = (tiles, spec.split_k) if is_splitk else (tiles,)
    constexprs = _gemm_constexprs(
        spec,
        block_size=in_features // blocks_per_row,
        has_bias=bias is not None,
        has_row_offsets=row_offsets is not None,
    )
    dev = input_qdata.device

    with device_context(dev):
        partial, done_cnt = _alloc_splitk_scratch(
            dev, is_splitk=is_splitk, split_k=spec.split_k, m=m, n=n, num_tiles=tiles
        )
        trellis_w8a8_gemm_nvidia_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams,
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
            bitstreams.numel(),
            spec.split_k,
            uniform_bpb(bitstreams, block_scales, row_offsets),
            **constexprs,
            **gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg),
        )


def launch_gemm_multi(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvOperands,
    *,
    spec: NvidiaGemmLaunch,
) -> None:
    """Launch SM80+ SMEM W8A8 ``mma_v2`` GEMM across 2..4 aligned siblings."""
    total_n_tiles = sum(triton.cdiv(n, spec.block_n) for n in slots.ns[: slots.num_projs])
    tiles = triton.cdiv(slots.m, spec.block_m) * total_n_tiles
    is_splitk = spec.split_k > 1
    grid: tuple[int, ...] = (tiles, spec.split_k) if is_splitk else (tiles,)
    constexprs = _gemm_constexprs(
        spec,
        block_size=slots.block_size,
        num_projs=slots.num_projs,
        bias_mask=slots.bias_mask,
        has_row_offsets=slots.has_row_offsets,
    )
    dev = input_qdata.device

    with device_context(dev):
        partial, done_cnt = _alloc_splitk_scratch(
            dev,
            is_splitk=is_splitk,
            split_k=spec.split_k,
            m=slots.m,
            n=slots.total_n,
            num_tiles=tiles,
        )
        trellis_w8a8_multi_gemm_nvidia_kernel[grid](
            input_qdata,
            input_scale,
            *_multi_proj_args(slots),
            partial,
            done_cnt,
            slots.m,
            slots.blocks_per_row,
            spec.split_k,
            **constexprs,
            **gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg),
        )


def compile_spec(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaLaunchSpec,
    block_size: int,
    num_projs: int = 1,
    has_row_offsets: bool = True,
) -> triton.compiler.CompiledKernel:
    """Compile any resolved NVIDIA SM80+ Trellis linear launch spec offline."""
    out_ty, bias_ty = _float_tys(input_dtype, bias_dtype)
    has_bias = bias_dtype is not None
    is_multi = num_projs > 1
    is_splitk = spec.split_k > 1
    bias_mask = ((1 << num_projs) - 1) if has_bias else 0
    if isinstance(spec, NvidiaGemvLaunch):
        kernel = (
            trellis_dp4a_w8a8_multi_gemv_nvidia_kernel
            if is_multi
            else trellis_dp4a_w8a8_gemv_nvidia_kernel
        )
        constexprs = _gemv_constexprs(
            spec,
            num_projs=num_projs,
            block_size=block_size,
            has_bias=has_bias,
            bias_mask=bias_mask,
            has_row_offsets=has_row_offsets,
        )
        options = gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg, launch_pdl=spec.use_pdl)
    else:
        kernel = (
            trellis_w8a8_multi_gemm_nvidia_kernel if is_multi else trellis_w8a8_gemm_nvidia_kernel
        )
        constexprs = _gemm_constexprs(
            spec,
            num_projs=num_projs,
            block_size=block_size,
            has_bias=has_bias,
            bias_mask=bias_mask,
            has_row_offsets=has_row_offsets,
        )
        options = gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg)

    overrides: dict[str, str | None] = (
        _multi_proj_overrides(out_ty, bias_ty, has_row_offsets=has_row_offsets)
        if is_multi
        else {
            "row_offsets_ptr": opt_ptr(has_row_offsets, "*i32"),
            "bias_ptr": bias_ty,
            "out_ptr": out_ty,
        }
    )
    if not (isinstance(spec, NvidiaGemvLaunch) and is_multi):
        overrides["partial_ptr"] = opt_ptr(is_splitk, "*i32")
        overrides["done_cnt_ptr"] = opt_ptr(is_splitk, "*i32")
    return compile_gluon_kernel(
        kernel,
        target,
        constexprs=constexprs,
        overrides=overrides,
        default_arg_type=_nvidia_arg_type,
        options=options,
        compile_fn=compile_fn,
    )


__all__ = [
    "NvidiaGemmLaunch",
    "NvidiaGemvLaunch",
    "NvidiaLaunchSpec",
    "compile_spec",
    "launch_gemm",
    "launch_gemm_multi",
    "launch_gemv",
    "launch_gemv_multi",
]

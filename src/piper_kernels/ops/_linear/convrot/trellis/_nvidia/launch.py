"""Thin mechanical NVIDIA SM80+ launchers and offline ISA compilers (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon import GluonASTSource

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_launch_opts

from .._splitk_reduce import launch_w8a8_splitk_reduce
from ..contracts import MAX_MULTI_GEMV_PROJS, TrellisMultiGemvSlots
from .kernels import (
    trellis_dp4a_w8a8_gemv_kernel,
    trellis_dp4a_w8a8_multi_gemv_kernel,
    trellis_gluon_w8a8_kernel,
)


@dataclass(frozen=True, slots=True)
class NvidiaW8A8GemvLaunch:
    """Resolved NVIDIA SM80+ Gluon ``dp4a`` W8A8 GEMV launch spec."""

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
class NvidiaGluonW8A8Launch:
    """Resolved NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` launch spec."""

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


class _GluonKernel(Protocol):
    arg_names: list[str]


def _compile_gluon(
    kernel: _GluonKernel,
    signature: dict[str, str],
    constexprs: dict[str, object],
    *,
    target: GPUTarget,
    num_warps: int,
    maxnreg: int | None,
    launch_pdl: bool = False,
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
        gluon_w8a8_launch_opts(num_warps, maxnreg, launch_pdl=launch_pdl),
    )


def _single_w8a8_signature(
    input_name: str,
    input_ty: str,
    scale_name: str,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    *,
    is_splitk: bool,
) -> dict[str, str]:
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    return {
        input_name: input_ty,
        scale_name: "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "row_offsets_ptr": "*i32",
        "bias_ptr": bias_ty,
        "out_ptr": "*i32" if is_splitk else out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "split_k": "i32",
    }


def launch_w8a8_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: NvidiaW8A8GemvLaunch,
) -> None:
    """Launch SM80+ Gluon ``dp4a`` W8A8 GEMV."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    is_splitk = spec.split_k > 1
    n_tiles = triton.cdiv(n, spec.block_n)
    grid: tuple[int, ...] = (n_tiles, spec.split_k) if is_splitk else (n_tiles,)
    launch_opts = gluon_w8a8_launch_opts(spec.num_warps, spec.maxnreg, launch_pdl=spec.use_pdl)

    with device_context(input_qdata.device):
        partial = (
            torch.empty((spec.split_k, m, n), device=input_qdata.device, dtype=torch.int32)
            if is_splitk
            else None
        )
        trellis_dp4a_w8a8_gemv_kernel[grid](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            bitstreams,
            block_scales,
            row_scale.reshape(-1),
            row_offsets.contiguous(),
            bias if bias is not None else output,
            partial if partial is not None else output,
            m,
            n,
            blocks_per_row,
            bitstreams.numel(),
            spec.split_k,
            block_m=spec.block_m,
            block_k=spec.block_k,
            block_size=in_features // blocks_per_row,
            rows_per_warp=spec.rows_per_warp,
            num_warps_cfg=spec.num_warps,
            has_bias=(not is_splitk) and (bias is not None),
            is_splitk=is_splitk,
            warps_k=spec.warps_k,
            pdl_wait=spec.use_pdl,
            **launch_opts,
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
                explicit_bias_fma=True,
            )


def compile_w8a8_gemv(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaW8A8GemvLaunch,
    block_size: int,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon ``dp4a`` W8A8 GEMV kernel offline."""
    is_splitk = spec.split_k > 1
    return _compile_gluon(
        trellis_dp4a_w8a8_gemv_kernel,
        _single_w8a8_signature(
            "x_u32_ptr", "*u32", "x_scale_ptr", input_dtype, bias_dtype, is_splitk=is_splitk
        ),
        {
            "block_m": spec.block_m,
            "block_k": spec.block_k,
            "block_size": block_size,
            "rows_per_warp": spec.rows_per_warp,
            "num_warps_cfg": spec.num_warps,
            "has_bias": (not is_splitk) and (bias_dtype is not None),
            "is_splitk": is_splitk,
            "warps_k": spec.warps_k,
            "pdl_wait": spec.use_pdl,
        },
        target=target,
        num_warps=spec.num_warps,
        maxnreg=spec.maxnreg,
        launch_pdl=spec.use_pdl,
        compile_fn=compile_fn,
    )


def launch_w8a8_multi_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvSlots,
    *,
    spec: NvidiaW8A8GemvLaunch,
) -> None:
    """Launch SM80+ Gluon ``dp4a`` W8A8 GEMV across 2..4 aligned siblings."""
    total_tiles = sum(triton.cdiv(n, spec.block_n) for n in slots.ns[: slots.num_projs])
    launch_opts = gluon_w8a8_launch_opts(spec.num_warps, spec.maxnreg, launch_pdl=spec.use_pdl)
    proj_args = [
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
        )
    ]
    with device_context(input_qdata.device):
        trellis_dp4a_w8a8_multi_gemv_kernel[(total_tiles,)](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            *proj_args,
            slots.m,
            slots.blocks_per_row,
            num_projs=slots.num_projs,
            block_m=spec.block_m,
            block_k=spec.block_k,
            block_size=slots.block_size,
            rows_per_warp=spec.rows_per_warp,
            num_warps_cfg=spec.num_warps,
            bias_mask=slots.bias_mask,
            warps_k=spec.warps_k,
            pdl_wait=spec.use_pdl,
            **launch_opts,
        )


def compile_w8a8_multi_gemv(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaW8A8GemvLaunch,
    num_projs: int,
    block_size: int,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ multi-projection Gluon ``dp4a`` W8A8 GEMV kernel offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    sig: dict[str, str] = {"x_u32_ptr": "*u32", "x_scale_ptr": "*fp32"}
    for i in range(MAX_MULTI_GEMV_PROJS):
        sig.update(
            {
                f"bs{i}_ptr": "*u8",
                f"b_scale{i}_ptr": "*u8",
                f"r_scale{i}_ptr": "*fp32",
                f"row_offsets{i}_ptr": "*i32",
                f"bias{i}_ptr": bias_ty,
                f"out{i}_ptr": out_ty,
                f"n{i}": "i32",
                f"bs{i}_bytes": "i64",
            }
        )
    sig.update({"m": "i32", "blocks_per_row": "i32"})
    return _compile_gluon(
        trellis_dp4a_w8a8_multi_gemv_kernel,
        sig,
        {
            "num_projs": num_projs,
            "block_m": spec.block_m,
            "block_k": spec.block_k,
            "block_size": block_size,
            "rows_per_warp": spec.rows_per_warp,
            "num_warps_cfg": spec.num_warps,
            "bias_mask": ((1 << num_projs) - 1) if bias_dtype is not None else 0,
            "warps_k": spec.warps_k,
            "pdl_wait": spec.use_pdl,
        },
        target=target,
        num_warps=spec.num_warps,
        maxnreg=spec.maxnreg,
        launch_pdl=spec.use_pdl,
        compile_fn=compile_fn,
    )


def launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    spec: NvidiaGluonW8A8Launch,
) -> None:
    """Launch SM80+ Gluon SMEM W8A8 ``mma_v2``."""
    m, in_features = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    tiles = triton.cdiv(m, spec.block_m) * triton.cdiv(n, spec.block_n)
    is_splitk = spec.split_k > 1
    grid: tuple[int, ...] = (spec.split_k, tiles) if is_splitk else (tiles,)

    with device_context(input_qdata.device):
        partial = (
            torch.empty((spec.split_k, m, n), device=input_qdata.device, dtype=torch.int32)
            if is_splitk
            else None
        )
        trellis_gluon_w8a8_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias if bias is not None else output,
            partial if partial is not None else output,
            m,
            n,
            blocks_per_row,
            bitstreams.numel(),
            spec.split_k,
            block_m=spec.block_m,
            block_n=spec.block_n,
            block_k=spec.block_k,
            warps_m=spec.warps_m,
            warps_n=spec.warps_n,
            block_size=in_features // blocks_per_row,
            has_bias=(not is_splitk) and (bias is not None),
            is_splitk=is_splitk,
            **gluon_w8a8_launch_opts(spec.num_warps, spec.maxnreg),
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
                explicit_bias_fma=True,
            )


def compile_gluon_w8a8(
    target: GPUTarget,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaGluonW8A8Launch,
    block_size: int,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon W8A8 kernel offline."""
    is_splitk = spec.split_k > 1
    return _compile_gluon(
        trellis_gluon_w8a8_kernel,
        _single_w8a8_signature(
            "a_ptr", "*i8", "a_scale_ptr", input_dtype, bias_dtype, is_splitk=is_splitk
        ),
        {
            "block_m": spec.block_m,
            "block_n": spec.block_n,
            "block_k": spec.block_k,
            "warps_m": spec.warps_m,
            "warps_n": spec.warps_n,
            "block_size": block_size,
            "has_bias": (not is_splitk) and (bias_dtype is not None),
            "is_splitk": is_splitk,
        },
        target=target,
        num_warps=spec.num_warps,
        maxnreg=spec.maxnreg,
        compile_fn=compile_fn,
    )


__all__ = [
    "NvidiaGluonW8A8Launch",
    "NvidiaW8A8GemvLaunch",
    "compile_gluon_w8a8",
    "compile_w8a8_gemv",
    "compile_w8a8_multi_gemv",
    "launch_w8a8",
    "launch_w8a8_gemv",
    "launch_w8a8_multi_gemv",
]

"""Thin mechanical NVIDIA SM80+ launchers and offline ISA compilers for MoE (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import LOGICAL_DTYPE_KINDS, ActivationSpec
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._layout import resolve_trellis_3d_slot_meta, trellis_slot_align
from piper_kernels.weights.trellis._nvidia import gemm_w8a8_launch_opts

from .._launch import alloc_fused_splitk_scratch, compile_gluon, opt_ptr
from ..contracts import (
    MAX_GRID_Y,
    MoECompileInputs,
    TrellisDownFusedOperands,
    TrellisGluonOperands,
    TrellisProjLaunchOperands,
    TrellisProjOperands,
    TrellisUpSwigluOperands,
    moe_2d_tile_grid,
)
from .kernels import (
    FUSED_DOWN_ROWS_PER_WARP,
    FUSED_DOWN_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel,
    moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
    moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel,
    moe_trellis_w8a8_gemm_nvidia_kernel,
)


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGemvLaunch:
    """Resolved NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV launch spec."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    maxnreg: int | None = None
    fused_up_maxnreg: int | None = None
    fused_down_maxnreg: int | None = None
    fused_down_has_full: bool = True
    fused_down_tail_mode: int = 0
    is_down: bool = False
    batched: bool = False
    use_pdl: bool = False

    @property
    def block_n(self) -> int:
        """Number of output rows computed by one CTA."""
        return self.rows_per_warp * self.num_warps


@dataclass(frozen=True, slots=True)
class NvidiaTrellisUpSwigluLaunch:
    """Resolved NVIDIA SM80+ fused M=1 ``up_proj`` + SwiGLU launch spec."""

    maxnreg: int | None = None
    use_pdl: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaTrellisDownFusedLaunch:
    """Resolved NVIDIA SM80+ fused M=1 parallel-expert ``down_proj`` launch spec."""

    maxnreg: int | None = None
    has_full: bool = True
    tail_mode: int = 0
    use_pdl: bool = False


@dataclass(frozen=True, slots=True)
class NvidiaTrellisGluonLaunch:
    """Resolved NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` grouped prefill launch spec."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    block_size: int
    maxnreg: int | None = None

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


def _is_slot_strided(w: TrellisProjOperands) -> bool:
    return (
        not w.block_scales.is_contiguous()
        or not w.row_scale.is_contiguous()
        or (w.row_offsets is not None and not w.row_offsets.is_contiguous())
    )


def _gemv_opts(
    spec: NvidiaTrellisGemvLaunch,
    bs: int,
    bpr: int,
    slot_map: bool,
    is_splitk: bool,
    slot_stride: bool,
    pdl_w: bool,
    pdl_d: bool,
    *,
    has_row_offsets: bool = True,
) -> tuple[dict[str, object], dict[str, int | bool]]:
    static_bpr = bpr if (bs in (128, 256) and not is_splitk and 1 <= bpr <= 2) else 0
    return (
        {
            "block_m": spec.block_m,
            "block_k": spec.block_k,
            "block_size": bs,
            "rows_per_warp": spec.rows_per_warp,
            "num_warps_cfg": spec.num_warps,
            "batched": spec.batched,
            "has_slot_map": False if spec.batched else slot_map,
            "per_expert_input": spec.is_down,
            "is_splitk": is_splitk,
            "write_raw_int32": spec.is_down,
            "has_slot_stride": slot_stride,
            "pdl_wait": pdl_w,
            "pdl_launch_dependents": pdl_d,
            "static_bpr": static_bpr,
            "has_row_offsets": has_row_offsets,
        },
        gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg, launch_pdl=pdl_w),
    )


def _up_swiglu_opts(
    spec: NvidiaTrellisUpSwigluLaunch,
    bs: int,
    slot_map: bool,
    slot_stride: bool,
    act: ActivationSpec,
    dtype: torch.dtype,
    pdl_w: bool,
    pdl_d: bool,
    *,
    has_row_offsets: bool = True,
) -> tuple[dict[str, object], dict[str, int | bool]]:
    return (
        {
            "block_size": bs,
            "has_slot_map": slot_map,
            "has_slot_stride": slot_stride,
            "up_first": act.up_first,
            "is_clamped": act.is_clamped,
            "has_affine": act.has_affine,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[dtype],
            "pdl_wait": pdl_w,
            "pdl_launch_dependents": pdl_d,
            "has_row_offsets": has_row_offsets,
        },
        gemm_w8a8_launch_opts(FUSED_UP_SWIGLU_WARPS, spec.maxnreg, launch_pdl=pdl_w),
    )


def _down_fused_opts(
    spec: NvidiaTrellisDownFusedLaunch,
    bs: int,
    slot_map: bool,
    acc: bool,
    slot_stride: bool,
    pdl_w: bool,
    *,
    has_row_offsets: bool = True,
) -> tuple[dict[str, object], dict[str, int | bool]]:
    return (
        {
            "block_size": bs,
            "has_slot_map": slot_map,
            "accumulate": acc,
            "has_slot_stride": slot_stride,
            "has_full": spec.has_full,
            "tail_mode": spec.tail_mode,
            "pdl_wait": pdl_w,
            "has_row_offsets": has_row_offsets,
        },
        gemm_w8a8_launch_opts(FUSED_DOWN_WARPS_K, spec.maxnreg, launch_pdl=pdl_w),
    )


def _gluon_opts(
    spec: NvidiaTrellisGluonLaunch, gather_free: bool, *, has_row_offsets: bool = True
) -> tuple[dict[str, object], dict[str, int | bool]]:
    return (
        {
            "block_m": spec.block_m,
            "block_n": spec.block_n,
            "block_k": spec.block_k,
            "warps_m": spec.warps_m,
            "warps_n": spec.warps_n,
            "block_size": spec.block_size,
            "gather_free": gather_free,
            "has_row_offsets": has_row_offsets,
        },
        gemm_w8a8_launch_opts(spec.num_warps, spec.maxnreg),
    )


def launch_trellis_proj(
    operands: TrellisProjLaunchOperands, *, spec: NvidiaTrellisGemvLaunch
) -> None:
    """Launch the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel."""
    r, w = operands.routing, operands.weight
    bpr = int(w.block_scales.shape[2])
    if operands.batched:
        assert r.tile_slots is not None
        assert r.tile_pair_ids is not None
        assert r.tile_pair_ids.shape[1] == spec.block_m
        grid_tiles = r.tile_slots.shape[0]
    else:
        grid_tiles = r.top_k
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    n_tiles = triton.cdiv(operands.out_features, spec.block_n)
    grid = moe_2d_tile_grid(
        n_tiles,
        grid_tiles,
        num_warps=spec.num_warps,
        is_amd_hip=False,
        split_k=operands.split_k if operands.is_splitk else 1,
    )
    const, opts = _gemv_opts(
        spec,
        w.block_size,
        bpr,
        r.has_slot_map,
        operands.is_splitk,
        _is_slot_strided(w),
        operands.pdl_wait,
        operands.pdl_launch_dependents,
        has_row_offsets=meta.has_row_offsets,
    )
    dev = operands.x_q.device
    with device_context(dev):
        partial, done_cnt = alloc_fused_splitk_scratch(
            dev,
            enabled=(not spec.is_down) and operands.is_splitk,
            split_k=operands.split_k,
            num_pairs=r.num_pairs,
            out_features=operands.out_features,
            num_tiles=n_tiles * grid_tiles,
        )
        moe_trellis_dp4a_w8a8_gemv_nvidia_kernel[grid](
            operands.x_q.view(-1).view(torch.uint32), operands.x_scale.view(-1), w.qdata,
            w.block_scales, w.row_scale, w.row_offsets, w.slot_offsets,
            None if operands.batched else r.topk_ids_flat,
            None if operands.batched else r.expert_to_slot,
            r.tile_slots, r.tile_pair_ids, operands.output, partial, done_cnt,
            operands.out_features, bpr, meta.bs_bytes, w.block_scales.stride(0),
            w.row_scale.stride(0), meta.roff_slot_stride, meta.slot_byte_stride, meta.uniform_bpb,
            r.num_experts, operands.num_slots, r.num_pairs, r.top_k, grid_tiles, operands.split_k,
            **const, **opts,
        )  # fmt: skip


def launch_trellis_up_swiglu(
    operands: TrellisUpSwigluOperands, *, spec: NvidiaTrellisUpSwigluLaunch
) -> None:
    """Launch fused M=1 zero-SMEM Gluon ``dp4a`` W8A8 Trellis ``up_proj`` + SwiGLU."""
    r, w = operands.routing, operands.weight
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    if min(
        operands.inter_size, r.top_k, operands.num_slots
    ) <= 0 or meta.bs_bytes < trellis_slot_align(w.block_size):
        return
    grid_y = min(r.top_k, MAX_GRID_Y)
    grid = (
        triton.cdiv(operands.inter_size, FUSED_UP_SWIGLU_WARPS),
        grid_y,
        triton.cdiv(r.top_k, grid_y),
    )
    act = operands.activation
    const, opts = _up_swiglu_opts(
        spec,
        w.block_size,
        r.has_slot_map,
        _is_slot_strided(w),
        act,
        operands.logical_dtype,
        operands.pdl_wait,
        operands.pdl_launch_dependents,
        has_row_offsets=meta.has_row_offsets,
    )
    with device_context(operands.x_q.device):
        moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel[grid](
            operands.x_q.view(-1).view(torch.uint32), operands.x_scale.view(-1), w.qdata,
            w.block_scales, w.row_scale, w.row_offsets, w.slot_offsets,
            r.topk_ids_flat, r.expert_to_slot, operands.output, operands.inter_size,
            w.block_scales.shape[2], meta.bs_bytes, w.block_scales.stride(0),
            w.row_scale.stride(0), meta.roff_slot_stride, meta.slot_byte_stride, meta.uniform_bpb,
            r.num_experts, operands.num_slots, r.top_k, float(act.gate_bound_value),
            float(act.up_bound_value), float(act.gate_alpha_value), float(act.up_bias_value),
            **const, **opts,
        )  # fmt: skip


def launch_trellis_down_fused(
    operands: TrellisDownFusedOperands, *, spec: NvidiaTrellisDownFusedLaunch
) -> None:
    """Launch fused M=1 parallel-expert Gluon ``dp4a`` W8A8 Trellis ``down_proj`` + reduce."""
    if operands.out_features <= 0 or operands.output.shape[0] <= 0:
        return
    r, w = operands.routing, operands.weight
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    if operands.num_slots <= 0 or meta.bs_bytes < trellis_slot_align(w.block_size):
        if not operands.accumulate:
            operands.output.zero_()
        return
    grid = (triton.cdiv(operands.out_features, FUSED_DOWN_ROWS_PER_WARP), operands.output.shape[0])
    const, opts = _down_fused_opts(
        spec,
        w.block_size,
        r.has_slot_map,
        operands.accumulate,
        _is_slot_strided(w),
        operands.pdl_wait,
        has_row_offsets=meta.has_row_offsets,
    )
    with device_context(operands.x_q.device):
        moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel[grid](
            operands.x_q.view(-1).view(torch.uint32), operands.x_scale.view(-1), w.qdata,
            w.block_scales, w.row_scale, w.row_offsets, w.slot_offsets,
            r.topk_ids_flat, operands.topk_weights_flat, r.expert_to_slot, operands.output,
            operands.out_features, operands.output.stride(0), w.block_scales.shape[2],
            meta.bs_bytes, w.block_scales.stride(0), w.row_scale.stride(0), meta.roff_slot_stride,
            meta.slot_byte_stride, meta.uniform_bpb, r.num_experts, operands.num_slots, r.top_k,
            **const, **opts,
        )  # fmt: skip


def launch_trellis_gluon(operands: TrellisGluonOperands, *, spec: NvidiaTrellisGluonLaunch) -> None:
    """Launch SM80+ Gluon SMEM W8A8 grouped ``mma_v2`` MoE kernel for ``spec``."""
    w, b = operands.weight, operands.buckets
    _slots, out_f, bpr = w.block_scales.shape
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    grid = moe_2d_tile_grid(
        triton.cdiv(out_f, spec.block_n), b.max_tiles, num_warps=spec.num_warps, is_amd_hip=False
    )
    const, opts = _gluon_opts(spec, operands.gather_free, has_row_offsets=meta.has_row_offsets)
    with device_context(operands.x_q.device):
        moe_trellis_w8a8_gemm_nvidia_kernel[grid](
            operands.x_q, operands.x_scale, w.qdata, w.block_scales,
            w.row_scale, w.row_offsets, w.slot_offsets, b.tile_slots,
            b.tile_m_start, b.tile_m_len, operands.output,
            b.compact_to_pair if operands.gather_free else None, b.max_tiles, out_f, bpr,
            meta.bs_bytes, w.block_scales.stride(0), w.row_scale.stride(0), meta.roff_slot_stride,
            meta.slot_byte_stride, meta.uniform_bpb, operands.top_k,
            **const, **opts,
        )  # fmt: skip


def compile_trellis_gemv(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaTrellisGemvLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel offline."""
    bpr = (inp.intermediate_size if spec.is_down else inp.hidden_size) // inp.block_size
    const, opts = _gemv_opts(
        spec,
        inp.block_size,
        bpr,
        inp.has_slot_map,
        inp.is_splitk,
        False,
        spec.use_pdl and (spec.is_down or spec.batched),
        spec.use_pdl,
        has_row_offsets=inp.has_row_offsets,
    )
    fuse_splitk = (not spec.is_down) and inp.is_splitk
    out_ty = "*i32" if spec.is_down else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    return compile_gluon(
        moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
        target,
        constexprs=const,
        overrides={
            "topk_ids_ptr": opt_ptr(not spec.batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not spec.batched and inp.has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(spec.batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(spec.batched, "*i32"),
            "output_ptr": out_ty,
            "partial_ptr": opt_ptr(fuse_splitk, "*i32"),
            "done_cnt_ptr": opt_ptr(fuse_splitk, "*i32"),
        },
        options=opts,
        compile_fn=compile_fn,
    )


def compile_trellis_up_swiglu(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaTrellisUpSwigluLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ fused M=1 Gluon ``dp4a`` W8A8 Trellis ``up_proj`` + SwiGLU kernel."""
    const, opts = _up_swiglu_opts(
        spec,
        inp.block_size,
        inp.has_slot_map,
        False,
        inp.activation,
        logical_dtype,
        spec.use_pdl,
        spec.use_pdl,
        has_row_offsets=inp.has_row_offsets,
    )
    return compile_gluon(
        moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel,
        target,
        constexprs=const,
        overrides={
            "topk_ids_ptr": "*i64",
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": "*fp32",
        },
        options=opts,
        compile_fn=compile_fn,
    )


def compile_trellis_down_fused(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaTrellisDownFusedLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ fused M=1 parallel-expert Gluon ``dp4a`` W8A8 Trellis ``down_proj``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    const, opts = _down_fused_opts(
        spec,
        inp.block_size,
        inp.has_slot_map,
        inp.accumulate,
        False,
        spec.use_pdl,
        has_row_offsets=inp.has_row_offsets,
    )
    return compile_gluon(
        moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel,
        target,
        constexprs=const,
        overrides={
            "topk_ids_ptr": "*i64",
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": out_ty,
            "out_row_stride": "i64",
        },
        options=opts,
        compile_fn=compile_fn,
    )


def compile_trellis_gluon(
    target: GPUTarget,
    out_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaTrellisGluonLaunch,
    gather_free: bool = False,
    has_row_offsets: bool = True,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon SMEM W8A8 MoE grouped ``mma_v2`` kernel offline."""
    const, opts = _gluon_opts(spec, gather_free, has_row_offsets=has_row_offsets)
    return compile_gluon(
        moe_trellis_w8a8_gemm_nvidia_kernel,
        target,
        constexprs=const,
        overrides={
            "out_ptr": TRITON_FLOAT_POINTER_TYPES[out_dtype],
            "compact_to_pair_ptr": opt_ptr(gather_free, "*i32"),
        },
        options=opts,
        compile_fn=compile_fn,
    )


__all__ = [
    "NvidiaTrellisDownFusedLaunch",
    "NvidiaTrellisGemvLaunch",
    "NvidiaTrellisGluonLaunch",
    "NvidiaTrellisUpSwigluLaunch",
    "compile_trellis_down_fused",
    "compile_trellis_gemv",
    "compile_trellis_gluon",
    "compile_trellis_up_swiglu",
    "launch_trellis_down_fused",
    "launch_trellis_gluon",
    "launch_trellis_proj",
    "launch_trellis_up_swiglu",
]

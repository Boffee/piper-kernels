"""Thin mechanical NVIDIA SM80+ launchers and offline ISA compilers for MoE (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import LOGICAL_DTYPE_KINDS
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_launch_opts

from .._launch import compile_gluon, opt_ptr
from ..contracts import (
    MAX_GRID_Y,
    MoECompileInputs,
    TrellisDownFusedOperands,
    TrellisGluonOperands,
    TrellisProjLaunchOperands,
    TrellisUpSwigluOperands,
    moe_2d_tile_grid,
)
from .kernels import (
    FUSED_DOWN_ROWS_PER_WARP,
    FUSED_DOWN_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    trellis_moe_dp4a_w8a8_down_fused_kernel,
    trellis_moe_dp4a_w8a8_gemv_kernel,
    trellis_moe_dp4a_w8a8_up_swiglu_kernel,
    trellis_moe_gluon_w8a8_kernel,
)

_STATIC_BPR_MAX = 2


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


def _resolve_static_bpr(block_size: int, blocks_per_row: int, is_splitk: bool) -> int:
    if block_size in (128, 256) and (not is_splitk) and 1 <= blocks_per_row <= _STATIC_BPR_MAX:
        return blocks_per_row
    return 0


def _slot_strides(
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
) -> tuple[int, int, int, bool]:
    has_slot_stride = (
        not block_scales.is_contiguous()
        or not row_scale.is_contiguous()
        or not row_offsets.is_contiguous()
    )
    return block_scales.stride(0), row_scale.stride(0), row_offsets.stride(0), has_slot_stride


def launch_trellis_proj(
    operands: TrellisProjLaunchOperands,
    *,
    spec: NvidiaTrellisGemvLaunch,
) -> None:
    """Launch the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel."""
    routing = operands.routing
    blocks_per_row = int(operands.block_scales.shape[2])
    static_bpr = _resolve_static_bpr(operands.block_size, blocks_per_row, operands.is_splitk)
    if operands.batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        assert routing.tile_pair_ids.shape[1] == spec.block_m
        grid_tiles = routing.tile_slots.shape[0]
    else:
        grid_tiles = routing.top_k

    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, has_slot_stride = _slot_strides(
        operands.block_scales, operands.row_scale, operands.row_offsets
    )
    grid = moe_2d_tile_grid(
        triton.cdiv(operands.out_features, spec.block_n),
        grid_tiles,
        num_warps=spec.num_warps,
        is_amd_hip=False,
        split_k=operands.split_k if operands.is_splitk else 1,
    )
    launch_opts = gluon_w8a8_launch_opts(
        spec.num_warps,
        spec.maxnreg,
        launch_pdl=operands.pdl_wait,
    )
    with device_context(operands.x_q.device):
        trellis_moe_dp4a_w8a8_gemv_kernel[grid](
            operands.x_q.view(-1).view(torch.uint32),
            operands.x_scale.view(-1),
            operands.qdata,
            operands.block_scales,
            operands.row_scale,
            operands.row_offsets,
            operands.slot_offsets,
            None if operands.batched else routing.topk_ids_flat,
            None if operands.batched else routing.expert_to_slot,
            routing.tile_slots,
            routing.tile_pair_ids,
            operands.output,
            operands.out_features,
            blocks_per_row,
            operands.qdata.numel(),
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            operands.num_slots,
            routing.num_pairs,
            routing.top_k,
            grid_tiles,
            operands.split_k,
            block_m=spec.block_m,
            block_k=spec.block_k,
            block_size=operands.block_size,
            rows_per_warp=spec.rows_per_warp,
            num_warps_cfg=spec.num_warps,
            batched=operands.batched,
            has_slot_map=False if operands.batched else routing.has_slot_map,
            per_expert_input=operands.per_expert_input,
            is_splitk=operands.is_splitk,
            write_raw_int32=operands.write_raw_int32,
            has_slot_stride=has_slot_stride,
            pdl_wait=operands.pdl_wait,
            pdl_launch_dependents=operands.pdl_launch_dependents,
            static_bpr=static_bpr,
            **launch_opts,
        )


def launch_trellis_up_swiglu(
    operands: TrellisUpSwigluOperands,
    *,
    spec: NvidiaTrellisUpSwigluLaunch,
) -> None:
    """Launch fused M=1 zero-SMEM Gluon ``dp4a`` W8A8 Trellis ``up_proj`` + SwiGLU."""
    routing = operands.routing
    min_bs = 8 if operands.block_size == 256 else 4
    if (
        operands.inter_size <= 0
        or routing.top_k <= 0
        or operands.num_slots <= 0
        or operands.qdata.numel() < min_bs
    ):
        return

    blocks_per_row = operands.block_scales.shape[2]
    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, has_slot_stride = _slot_strides(
        operands.block_scales, operands.row_scale, operands.row_offsets
    )
    n_tiles = triton.cdiv(operands.inter_size, FUSED_UP_SWIGLU_WARPS)
    grid_y = min(routing.top_k, MAX_GRID_Y)
    grid = (n_tiles, grid_y, triton.cdiv(routing.top_k, grid_y))
    launch_opts = gluon_w8a8_launch_opts(
        FUSED_UP_SWIGLU_WARPS,
        spec.maxnreg,
        launch_pdl=operands.pdl_wait,
    )
    act = operands.activation
    with device_context(operands.x_q.device):
        trellis_moe_dp4a_w8a8_up_swiglu_kernel[grid](
            operands.x_q.view(-1).view(torch.uint32),
            operands.x_scale.view(-1),
            operands.qdata,
            operands.block_scales,
            operands.row_scale,
            operands.row_offsets,
            operands.slot_offsets,
            routing.topk_ids_flat,
            routing.expert_to_slot,
            operands.output,
            operands.inter_size,
            blocks_per_row,
            operands.qdata.numel(),
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            operands.num_slots,
            routing.top_k,
            float(act.gate_bound_value),
            float(act.up_bound_value),
            float(act.gate_alpha_value),
            float(act.up_bias_value),
            block_size=operands.block_size,
            has_slot_map=routing.has_slot_map,
            has_slot_stride=has_slot_stride,
            up_first=act.up_first,
            is_clamped=act.is_clamped,
            has_affine=act.has_affine,
            logical_dtype_kind=LOGICAL_DTYPE_KINDS[operands.logical_dtype],
            pdl_wait=operands.pdl_wait,
            pdl_launch_dependents=operands.pdl_launch_dependents,
            **launch_opts,
        )


def launch_trellis_down_fused(
    operands: TrellisDownFusedOperands,
    *,
    spec: NvidiaTrellisDownFusedLaunch,
) -> None:
    """Launch fused M=1 parallel-expert Gluon ``dp4a`` W8A8 Trellis ``down_proj`` + reduce."""
    if operands.out_features <= 0 or operands.output.shape[0] <= 0:
        return
    min_bs = 8 if operands.block_size == 256 else 4
    if operands.num_slots <= 0 or operands.qdata.numel() < min_bs:
        if not operands.accumulate:
            operands.output.zero_()
        return

    routing = operands.routing
    bscale_slot_stride, rscale_slot_stride, roff_slot_stride, has_slot_stride = _slot_strides(
        operands.block_scales, operands.row_scale, operands.row_offsets
    )
    grid = (triton.cdiv(operands.out_features, FUSED_DOWN_ROWS_PER_WARP), operands.output.shape[0])
    launch_opts = gluon_w8a8_launch_opts(
        FUSED_DOWN_WARPS_K,
        spec.maxnreg,
        launch_pdl=operands.pdl_wait,
    )
    with device_context(operands.x_q.device):
        trellis_moe_dp4a_w8a8_down_fused_kernel[grid](
            operands.x_q.view(-1).view(torch.uint32),
            operands.x_scale.view(-1),
            operands.qdata,
            operands.block_scales,
            operands.row_scale,
            operands.row_offsets,
            operands.slot_offsets,
            routing.topk_ids_flat,
            operands.topk_weights_flat,
            routing.expert_to_slot,
            operands.output,
            operands.out_features,
            operands.output.stride(0),
            operands.block_scales.shape[2],
            operands.qdata.numel(),
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            routing.num_experts,
            operands.num_slots,
            routing.top_k,
            block_size=operands.block_size,
            has_slot_map=routing.has_slot_map,
            accumulate=operands.accumulate,
            has_slot_stride=has_slot_stride,
            has_full=spec.has_full,
            tail_mode=spec.tail_mode,
            pdl_wait=operands.pdl_wait,
            **launch_opts,
        )


def launch_trellis_gluon(
    operands: TrellisGluonOperands,
    *,
    spec: NvidiaTrellisGluonLaunch,
) -> None:
    """Launch SM80+ Gluon SMEM W8A8 grouped ``mma_v2`` MoE kernel for ``spec``."""
    _num_slots, out_features, blocks_per_row = operands.block_scales.shape
    roff_slot_stride = operands.row_offsets.stride(0)
    bscale_slot_stride = operands.block_scales.stride(0)
    rscale_slot_stride = operands.row_scale.stride(0)
    bitstreams_bytes = operands.qdata.numel()
    n_tiles = triton.cdiv(out_features, spec.block_n)
    buckets = operands.buckets
    grid = moe_2d_tile_grid(
        n_tiles,
        buckets.max_tiles,
        num_warps=spec.num_warps,
        is_amd_hip=False,
    )
    launch_opts = gluon_w8a8_launch_opts(spec.num_warps, spec.maxnreg)

    with device_context(operands.x_q.device):
        trellis_moe_gluon_w8a8_kernel[grid](
            operands.x_q,
            operands.x_scale,
            operands.qdata,
            operands.block_scales,
            operands.row_scale,
            operands.row_offsets,
            operands.slot_offsets,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            operands.output,
            buckets.compact_to_pair if operands.gather_free else None,
            buckets.max_tiles,
            out_features,
            blocks_per_row,
            bitstreams_bytes,
            bscale_slot_stride,
            rscale_slot_stride,
            roff_slot_stride,
            operands.top_k,
            block_m=spec.block_m,
            block_n=spec.block_n,
            block_k=spec.block_k,
            warps_m=spec.warps_m,
            warps_n=spec.warps_n,
            block_size=operands.block_size,
            gather_free=operands.gather_free,
            **launch_opts,
        )


def compile_trellis_gemv(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaTrellisGemvLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV kernel offline."""
    per_expert_input = spec.is_down
    batched = spec.batched
    is_splitk = inp.is_splitk
    write_raw_int32 = per_expert_input or is_splitk
    blocks_per_row = (inp.intermediate_size if per_expert_input else inp.hidden_size) // (
        inp.block_size
    )
    pdl_wait = spec.use_pdl and (per_expert_input or batched)
    pdl_launch_dependents = spec.use_pdl and (per_expert_input or (not is_splitk))
    static_bpr = _resolve_static_bpr(inp.block_size, blocks_per_row, is_splitk)
    compile_opts: dict[str, object] = {"maxnreg": spec.maxnreg} if spec.maxnreg is not None else {}
    if pdl_wait:
        compile_opts["launch_pdl"] = True
    return compile_gluon(
        trellis_moe_dp4a_w8a8_gemv_kernel,
        target,
        constexprs={
            "block_m": spec.block_m,
            "block_k": spec.block_k,
            "block_size": inp.block_size,
            "rows_per_warp": spec.rows_per_warp,
            "num_warps_cfg": spec.num_warps,
            "batched": batched,
            "has_slot_map": False if batched else inp.has_slot_map,
            "per_expert_input": per_expert_input,
            "is_splitk": is_splitk,
            "write_raw_int32": write_raw_int32,
            "has_slot_stride": False,
            "pdl_wait": pdl_wait,
            "pdl_launch_dependents": pdl_launch_dependents,
            "static_bpr": static_bpr,
        },
        overrides={
            "topk_ids_ptr": opt_ptr(not batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not batched and inp.has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(batched, "*i32"),
            "output_ptr": "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
        },
        options=compile_opts,
        num_warps=spec.num_warps,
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
    compile_opts: dict[str, object] = {"maxnreg": spec.maxnreg} if spec.maxnreg is not None else {}
    if spec.use_pdl:
        compile_opts["launch_pdl"] = True
    act = inp.activation
    return compile_gluon(
        trellis_moe_dp4a_w8a8_up_swiglu_kernel,
        target,
        constexprs={
            "block_size": inp.block_size,
            "has_slot_map": inp.has_slot_map,
            "has_slot_stride": False,
            "up_first": act.up_first,
            "is_clamped": act.is_clamped,
            "has_affine": act.has_affine,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[logical_dtype],
            "pdl_wait": spec.use_pdl,
            "pdl_launch_dependents": spec.use_pdl,
        },
        overrides={
            "topk_ids_ptr": "*i64",
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": "*fp32",
        },
        options=compile_opts,
        num_warps=FUSED_UP_SWIGLU_WARPS,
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
    compile_opts: dict[str, object] = {"maxnreg": spec.maxnreg} if spec.maxnreg is not None else {}
    if spec.use_pdl:
        compile_opts["launch_pdl"] = True
    return compile_gluon(
        trellis_moe_dp4a_w8a8_down_fused_kernel,
        target,
        constexprs={
            "block_size": inp.block_size,
            "has_slot_map": inp.has_slot_map,
            "accumulate": inp.accumulate,
            "has_slot_stride": False,
            "has_full": spec.has_full,
            "tail_mode": spec.tail_mode,
            "pdl_wait": spec.use_pdl,
        },
        overrides={
            "topk_ids_ptr": "*i64",
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": out_ty,
            "out_row_stride": "i64",
        },
        options=compile_opts,
        num_warps=FUSED_DOWN_WARPS_K,
        compile_fn=compile_fn,
    )


def compile_trellis_gluon(
    target: GPUTarget,
    out_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: NvidiaTrellisGluonLaunch,
    gather_free: bool = False,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon SMEM W8A8 MoE grouped ``mma_v2`` kernel offline."""
    compile_opts: dict[str, object] = {"maxnreg": spec.maxnreg} if spec.maxnreg is not None else {}
    return compile_gluon(
        trellis_moe_gluon_w8a8_kernel,
        target,
        constexprs={
            "block_m": spec.block_m,
            "block_n": spec.block_n,
            "block_k": spec.block_k,
            "warps_m": spec.warps_m,
            "warps_n": spec.warps_n,
            "block_size": spec.block_size,
            "gather_free": gather_free,
        },
        overrides={
            "out_ptr": TRITON_FLOAT_POINTER_TYPES[out_dtype],
            "compact_to_pair_ptr": opt_ptr(gather_free, "*i32"),
        },
        options=compile_opts,
        num_warps=spec.num_warps,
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

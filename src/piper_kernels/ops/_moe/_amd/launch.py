"""Thin mechanical AMD RDNA4 launchers and offline ISA compilers for MoE (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import LOGICAL_DTYPE_KINDS
from piper_kernels._triton._amd.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd.gluon_w8a8 import gluon_w8a8_compiler_options

from .._launch import compile_gluon, opt_ptr
from ..contracts import (
    MAX_GRID_Y,
    MoECompileInputs,
    TrellisDownFusedOperands,
    TrellisGluonOperands,
    TrellisProjLaunchOperands,
    TrellisUpSwigluOperands,
    cdiv,
    moe_2d_tile_grid,
)
from .kernels import (
    BATCHED_SHORT_ROWS_PER_WARP,
    BATCHED_SHORT_WARPS,
    FUSED_DOWN_COOP_ROWS_PER_CTA,
    FUSED_DOWN_COOP_WARPS_K,
    FUSED_UP_SWIGLU_WARPS,
    amd_trellis_moe_gluon_w8a8_kernel,
    trellis_moe_int8_batched_kernel,
    trellis_moe_int8_dot4_down_fused_coop_kernel,
    trellis_moe_int8_dot4_down_fused_kernel,
    trellis_moe_int8_dot4_gemv_kernel,
    trellis_moe_int8_dot4_up_swiglu_kernel,
)

_MODE_SHORT = 0
_MODE_LDS = 1
_MODE_GENERAL = 2


@dataclass(frozen=True, slots=True)
class AmdTrellisGemvLaunch:
    """Resolved AMD RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV launch spec."""

    block_m: int
    block_n: int
    num_warps: int
    unroll_k: int
    kind: str = "1w"
    coop_grid_pad_ctas: int = 4
    is_down: bool = False
    batched: bool = False


@dataclass(frozen=True, slots=True)
class AmdTrellisUpSwigluLaunch:
    """Resolved AMD RDNA4 fused 4-warp ``bs=256`` ``up_proj`` + SwiGLU launch spec."""

    coop_grid_pad_ctas: int = 4


@dataclass(frozen=True, slots=True)
class AmdTrellisDownFusedLaunch:
    """Resolved AMD RDNA4 fused M=1 ``down_proj`` + weighted reduce launch spec."""

    num_warps: int = 1
    unroll_k: int = 1
    use_coop: bool = False
    coop_grid_pad_ctas: int = 4


@dataclass(frozen=True, slots=True)
class AmdTrellisGluonLaunch:
    """Resolved AMD RDNA4 Gluon LDS W8A8 WMMA grouped prefill launch spec."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int = 64
    num_stages: int = 1
    block_size: int = 256
    accumulator_seed: int = 0


def resolve_trellis_batched_grid_n(
    out_features: int,
    block_n: int,
    grid_tiles: int,
    num_warps: int,
    *,
    pad_ctas: int = 4,
) -> int:
    """Resolve batched multi-warp ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    raw = cdiv(out_features, block_n)
    tile_waves = max(1, grid_tiles) * num_warps
    cand = dodge_rdna4_wave_cliff(raw, tile_waves, pad_ctas=max(1, cdiv(16, tile_waves)))
    return dodge_rdna4_wave_cliff(cand, num_warps, pad_ctas=pad_ctas)


def resolve_trellis_up_swiglu_grid_n(
    inter_size: int,
    num_pairs: int,
    *,
    pad_ctas: int = 4,
) -> int:
    """Resolve 4-warp fused ``up_proj`` ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    raw = cdiv(inter_size, FUSED_UP_SWIGLU_WARPS)
    pair_waves = max(1, num_pairs) * FUSED_UP_SWIGLU_WARPS
    cand = dodge_rdna4_wave_cliff(raw, pair_waves, pad_ctas=max(1, cdiv(16, pair_waves)))
    return dodge_rdna4_wave_cliff(cand, FUSED_UP_SWIGLU_WARPS, pad_ctas=pad_ctas)


def resolve_trellis_down_fused_coop_grid_n(
    out_features: int,
    *,
    pad_ctas: int = 4,
) -> int:
    """Resolve cooperative 4-warp x 4-row ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    raw = cdiv(out_features, FUSED_DOWN_COOP_ROWS_PER_CTA)
    return dodge_rdna4_wave_cliff(raw, FUSED_DOWN_COOP_WARPS_K, pad_ctas=pad_ctas)


def _resolve_mode_and_warps(
    spec: AmdTrellisGemvLaunch, blocks_per_row: int, is_splitk: bool
) -> tuple[int, int, int, int]:
    if spec.kind == "batched_short" and not is_splitk:
        return (
            _MODE_SHORT,
            blocks_per_row,
            BATCHED_SHORT_WARPS,
            BATCHED_SHORT_WARPS * BATCHED_SHORT_ROWS_PER_WARP,
        )
    if spec.kind == "batched_lds" and not is_splitk:
        return _MODE_LDS, blocks_per_row, spec.num_warps, spec.block_n
    return _MODE_GENERAL, 0, 4, 4


def _can_launch_batched_fast(
    spec: AmdTrellisGemvLaunch,
    qdata: torch.Tensor,
    block_size: int,
    grid_tiles: int,
) -> bool:
    if spec.kind == "1w" or grid_tiles > MAX_GRID_Y or qdata.numel() < 4:
        return False
    return not (block_size == 256 and (qdata.data_ptr() % 8 != 0 or qdata.numel() < 8))


def _launch_trellis_batched(
    operands: TrellisProjLaunchOperands,
    *,
    spec: AmdTrellisGemvLaunch,
) -> None:
    routing = operands.routing
    assert routing.tile_slots is not None
    assert routing.tile_pair_ids is not None
    blocks_per_row = operands.block_scales.shape[2]
    grid_tiles = routing.tile_slots.shape[0]
    if operands.out_features <= 0 or grid_tiles <= 0 or blocks_per_row <= 0:
        return

    is_splitk = operands.split_k > 1
    mode, bpr_c, nw, block_n = _resolve_mode_and_warps(spec, blocks_per_row, is_splitk)
    x_q = operands.x_q
    x_align = 8 if operands.block_size == 256 else 4
    if not x_q.is_contiguous() or x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    block_scales = operands.block_scales
    needs_bscale_contig = block_scales.stride(2) != 1 or block_scales.stride(1) != blocks_per_row
    if mode == _MODE_LDS:
        needs_bscale_contig = (
            needs_bscale_contig
            or block_scales.stride(0) % 4 != 0
            or block_scales.data_ptr() % 4 != 0
        )
    if needs_bscale_contig:
        block_scales = block_scales.contiguous()

    grid_n = resolve_trellis_batched_grid_n(
        operands.out_features, block_n, grid_tiles, nw, pad_ctas=spec.coop_grid_pad_ctas
    )
    grid = (grid_n, grid_tiles, operands.split_k) if is_splitk else (grid_n, grid_tiles)
    with device_context(x_q.device):
        trellis_moe_int8_batched_kernel[grid](
            x_q.view(torch.uint32),
            operands.x_scale.reshape(-1),
            operands.qdata,
            block_scales,
            operands.row_scale,
            operands.row_offsets,
            operands.slot_offsets,
            routing.tile_slots,
            routing.tile_pair_ids,
            operands.output,
            operands.out_features,
            operands.qdata.numel(),
            block_scales.stride(0),
            operands.row_scale.stride(0),
            operands.row_offsets.stride(0),
            routing.top_k,
            grid_tiles,
            blocks_per_row,
            routing.num_pairs,
            operands.split_k,
            mode=mode,
            block_size=operands.block_size,
            bpr=bpr_c,
            block_m=spec.block_m,
            nw=nw,
            per_expert_input=operands.per_expert_input,
            write_raw_int32=operands.write_raw_int32,
            is_splitk=is_splitk,
            num_warps=nw,
            **lds_only_fence_options(True),
        )


def launch_trellis_proj(
    operands: TrellisProjLaunchOperands,
    *,
    spec: AmdTrellisGemvLaunch,
) -> None:
    """Launch the RDNA4 Gluon wave32 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel."""
    routing = operands.routing
    blocks_per_row = operands.block_scales.shape[2]

    if operands.batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        assert routing.tile_pair_ids.shape[1] == spec.block_m
        if _can_launch_batched_fast(
            spec, operands.qdata, operands.block_size, int(routing.tile_slots.shape[0])
        ):
            _launch_trellis_batched(operands, spec=spec)
            return
        grid_tiles = routing.tile_slots.shape[0]
    else:
        grid_tiles = routing.num_pairs

    x_q = operands.x_q
    x_align = 8 if operands.block_size == 256 else 4
    if x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone()
    grid = moe_2d_tile_grid(
        operands.out_features,
        grid_tiles,
        num_warps=1,
        is_amd_hip=True,
        split_k=operands.split_k,
    )
    with device_context(x_q.device):
        trellis_moe_int8_dot4_gemv_kernel[grid](
            x_q.view(torch.uint32),
            operands.x_scale.reshape(-1),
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
            operands.block_scales.stride(0),
            operands.row_scale.stride(0),
            operands.row_offsets.stride(0),
            routing.num_experts,
            operands.num_slots,
            routing.num_pairs,
            routing.top_k,
            grid_tiles,
            operands.split_k,
            block_size=operands.block_size,
            block_m=spec.block_m,
            batched=operands.batched,
            has_slot_map=False if operands.batched else routing.has_slot_map,
            per_expert_input=operands.per_expert_input,
            is_splitk=operands.write_raw_int32,
            unroll_k=spec.unroll_k,
            num_warps=1,
        )


def launch_trellis_up_swiglu(
    operands: TrellisUpSwigluOperands,
    *,
    spec: AmdTrellisUpSwigluLaunch,
) -> None:
    """Launch fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU."""
    routing = operands.routing
    if operands.inter_size <= 0 or routing.num_pairs <= 0 or operands.num_slots <= 0:
        return
    blocks_per_row = operands.block_scales.shape[2]
    x_q = operands.x_q
    if not x_q.is_contiguous() or x_q.data_ptr() % 8 != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    block_scales = operands.block_scales
    if (
        block_scales.stride(2) != 1
        or block_scales.stride(1) != blocks_per_row
        or block_scales.stride(0) % 4 != 0
        or block_scales.data_ptr() % 4 != 0
    ):
        block_scales = block_scales.contiguous()
    grid_y = min(routing.num_pairs, MAX_GRID_Y)
    grid_z = triton.cdiv(routing.num_pairs, grid_y)
    grid_n = resolve_trellis_up_swiglu_grid_n(
        operands.inter_size, grid_y * grid_z, pad_ctas=spec.coop_grid_pad_ctas
    )
    act = operands.activation
    with device_context(x_q.device):
        trellis_moe_int8_dot4_up_swiglu_kernel[(grid_n, grid_y, grid_z)](
            x_q.view(torch.uint32),
            operands.x_scale.reshape(-1),
            operands.qdata,
            block_scales,
            operands.row_scale,
            operands.row_offsets,
            operands.slot_offsets,
            routing.topk_ids_flat,
            routing.expert_to_slot,
            operands.output,
            operands.inter_size,
            operands.qdata.numel(),
            block_scales.stride(0),
            operands.row_scale.stride(0),
            operands.row_offsets.stride(0),
            routing.num_experts,
            operands.num_slots,
            routing.num_pairs,
            routing.top_k,
            act.gate_bound_value,
            act.up_bound_value,
            act.gate_alpha_value,
            act.up_bias_value,
            bpr=blocks_per_row,
            has_slot_map=routing.has_slot_map,
            up_first=act.up_first,
            is_clamped=act.is_clamped,
            has_affine=act.has_affine,
            logical_dtype_kind=LOGICAL_DTYPE_KINDS[operands.logical_dtype],
            num_warps=FUSED_UP_SWIGLU_WARPS,
            **lds_only_fence_options(True),
        )


def launch_trellis_down_fused(
    operands: TrellisDownFusedOperands,
    *,
    spec: AmdTrellisDownFusedLaunch,
) -> None:
    """Launch fused sparse-decode RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    if operands.out_features <= 0 or operands.output.shape[0] <= 0:
        return
    routing = operands.routing
    blocks_per_row = operands.block_scales.shape[2]
    x_q = operands.x_q
    x_align = 8 if operands.block_size == 256 else 4
    if x_q.data_ptr() % x_align != 0:
        x_q = x_q.clone()
    if spec.use_coop and operands.qdata.data_ptr() % 8 == 0 and operands.qdata.numel() >= 8:
        grid_n = resolve_trellis_down_fused_coop_grid_n(
            operands.out_features, pad_ctas=spec.coop_grid_pad_ctas
        )
        grid = (grid_n, operands.output.shape[0])
        with device_context(x_q.device):
            trellis_moe_int8_dot4_down_fused_coop_kernel[grid](
                x_q.view(torch.uint32),
                operands.x_scale.reshape(-1),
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
                operands.qdata.numel(),
                operands.block_scales.stride(0),
                operands.row_scale.stride(0),
                operands.row_offsets.stride(0),
                routing.num_experts,
                operands.num_slots,
                routing.top_k,
                has_slot_map=routing.has_slot_map,
                accumulate=operands.accumulate,
                bpr=blocks_per_row,
                num_warps=FUSED_DOWN_COOP_WARPS_K,
                **lds_only_fence_options(True),
            )
        return
    # Dodge gfx1201's dispatch stall cliff at grid_x in 2033..2048 wave32 CTAs;
    # extra CTAs immediately return on `n0 >= out_features`.
    grid_n = (
        2064
        if (spec.num_warps == 1 and 2033 <= operands.out_features <= 2048)
        else operands.out_features
    )
    grid = (grid_n, operands.output.shape[0])
    with device_context(x_q.device):
        trellis_moe_int8_dot4_down_fused_kernel[grid](
            x_q.view(torch.uint32),
            operands.x_scale.reshape(-1),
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
            blocks_per_row,
            operands.qdata.numel(),
            operands.block_scales.stride(0),
            operands.row_scale.stride(0),
            operands.row_offsets.stride(0),
            routing.num_experts,
            operands.num_slots,
            routing.top_k,
            block_size=operands.block_size,
            has_slot_map=routing.has_slot_map,
            accumulate=operands.accumulate,
            unroll_k=spec.unroll_k,
            fast_bpr2=(blocks_per_row == 2),
            num_warps=spec.num_warps,
        )


def launch_trellis_gluon(
    operands: TrellisGluonOperands,
    *,
    spec: AmdTrellisGluonLaunch,
) -> None:
    """Launch RDNA4 Gluon LDS W8A8 grouped WMMA kernel for ``spec``."""
    _num_slots, out_features, blocks_per_row = operands.block_scales.shape
    buckets = operands.buckets
    n_tiles = triton.cdiv(out_features, spec.block_n)
    grid = moe_2d_tile_grid(
        n_tiles,
        buckets.max_tiles,
        num_warps=spec.num_warps,
        is_amd_hip=True,
    )
    with device_context(operands.x_q.device):
        amd_trellis_moe_gluon_w8a8_kernel[grid](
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
            buckets.compact_to_pair,
            buckets.max_tiles,
            out_features,
            blocks_per_row,
            operands.block_scales.stride(0),
            operands.row_scale.stride(0),
            operands.row_offsets.stride(0),
            operands.top_k,
            block_m=spec.block_m,
            block_n=spec.block_n,
            block_k=spec.block_k,
            warps_m=spec.warps_m,
            num_warps_cfg=spec.num_warps,
            block_size=operands.block_size,
            accumulator_seed=operands.accumulator_seed,
            gather_free=operands.gather_free,
            num_stages=spec.num_stages,
            **gluon_w8a8_compiler_options(),
            num_warps=spec.num_warps,
        )


def compile_trellis_gemv(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdTrellisGemvLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel offline."""
    per_expert_input = spec.is_down
    batched = spec.batched
    is_splitk = inp.is_splitk
    write_raw_int32 = per_expert_input or is_splitk
    blocks_per_row = (inp.intermediate_size if per_expert_input else inp.hidden_size) // (
        inp.block_size
    )
    if batched and spec.kind != "1w":
        mode, bpr_c, nw, _ = _resolve_mode_and_warps(spec, blocks_per_row, is_splitk)
        return compile_gluon(
            trellis_moe_int8_batched_kernel,
            target,
            constexprs={
                "mode": mode,
                "block_size": inp.block_size,
                "bpr": bpr_c,
                "block_m": spec.block_m,
                "nw": nw,
                "per_expert_input": per_expert_input,
                "write_raw_int32": write_raw_int32,
                "is_splitk": is_splitk,
            },
            overrides={
                "tile_slots_ptr": "*i32",
                "tile_pair_ids_ptr": "*i32",
                "output_ptr": (
                    "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
                ),
            },
            options=lds_only_fence_options(True),
            num_warps=nw,
            compile_fn=compile_fn,
        )
    return compile_gluon(
        trellis_moe_int8_dot4_gemv_kernel,
        target,
        constexprs={
            "block_size": inp.block_size,
            "block_m": spec.block_m,
            "batched": batched,
            "has_slot_map": False if batched else inp.has_slot_map,
            "per_expert_input": per_expert_input,
            "is_splitk": write_raw_int32,
            "unroll_k": spec.unroll_k,
        },
        overrides={
            "topk_ids_ptr": opt_ptr(not batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not batched and inp.has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(batched, "*i32"),
            "output_ptr": "*i32" if write_raw_int32 else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
        },
        num_warps=1,
        compile_fn=compile_fn,
    )


def compile_trellis_up_swiglu(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdTrellisUpSwigluLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU kernel offline."""
    del spec
    act = inp.activation
    return compile_gluon(
        trellis_moe_int8_dot4_up_swiglu_kernel,
        target,
        constexprs={
            "bpr": inp.hidden_size // inp.block_size,
            "has_slot_map": inp.has_slot_map,
            "up_first": act.up_first,
            "is_clamped": act.is_clamped,
            "has_affine": act.has_affine,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[logical_dtype],
        },
        overrides={
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": "*fp32",
        },
        options=lds_only_fence_options(True),
        num_warps=FUSED_UP_SWIGLU_WARPS,
        compile_fn=compile_fn,
    )


def compile_trellis_down_fused(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdTrellisDownFusedLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile fused M=1 RDNA4 Gluon ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    blocks_per_row = inp.intermediate_size // inp.block_size
    if spec.use_coop:
        return compile_gluon(
            trellis_moe_int8_dot4_down_fused_coop_kernel,
            target,
            constexprs={
                "has_slot_map": inp.has_slot_map,
                "accumulate": inp.accumulate,
                "bpr": blocks_per_row,
            },
            overrides={
                "topk_weights_ptr": out_ty,
                "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
                "output_ptr": out_ty,
            },
            options=lds_only_fence_options(True),
            num_warps=FUSED_DOWN_COOP_WARPS_K,
            compile_fn=compile_fn,
        )
    return compile_gluon(
        trellis_moe_int8_dot4_down_fused_kernel,
        target,
        constexprs={
            "block_size": inp.block_size,
            "has_slot_map": inp.has_slot_map,
            "accumulate": inp.accumulate,
            "unroll_k": spec.unroll_k,
            "fast_bpr2": (inp.intermediate_size == 2 * inp.block_size),
        },
        overrides={
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": out_ty,
        },
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


def compile_trellis_gluon(
    target: GPUTarget,
    out_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdTrellisGluonLaunch,
    gather_free: bool = False,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 MoE grouped WMMA kernel offline."""
    return compile_gluon(
        amd_trellis_moe_gluon_w8a8_kernel,
        target,
        constexprs={
            "block_m": spec.block_m,
            "block_n": spec.block_n,
            "block_k": spec.block_k,
            "warps_m": spec.warps_m,
            "num_warps_cfg": spec.num_warps,
            "block_size": spec.block_size,
            "accumulator_seed": spec.accumulator_seed,
            "gather_free": gather_free,
            "num_stages": spec.num_stages,
        },
        overrides={"out_ptr": TRITON_FLOAT_POINTER_TYPES[out_dtype]},
        options=gluon_w8a8_compiler_options(),
        num_warps=spec.num_warps,
        compile_fn=compile_fn,
    )


__all__ = [
    "AmdTrellisDownFusedLaunch",
    "AmdTrellisGemvLaunch",
    "AmdTrellisGluonLaunch",
    "AmdTrellisUpSwigluLaunch",
    "compile_trellis_down_fused",
    "compile_trellis_gemv",
    "compile_trellis_gluon",
    "compile_trellis_up_swiglu",
    "launch_trellis_down_fused",
    "launch_trellis_gluon",
    "launch_trellis_proj",
    "launch_trellis_up_swiglu",
    "resolve_trellis_batched_grid_n",
    "resolve_trellis_down_fused_coop_grid_n",
    "resolve_trellis_up_swiglu_grid_n",
]

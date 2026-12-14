"""Thin mechanical AMD RDNA4 launchers and offline ISA compilers for MoE (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import LOGICAL_DTYPE_KINDS, ActivationSpec
from piper_kernels._triton._amd.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd import gemm_w8a8_compiler_options

from .._launch import alloc_fused_splitk_scratch, compile_gluon, opt_ptr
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
    moe_trellis_int8_batched_amd_kernel,
    moe_trellis_int8_dot4_down_fused_amd_kernel,
    moe_trellis_int8_dot4_down_fused_coop_amd_kernel,
    moe_trellis_int8_dot4_gemv_amd_kernel,
    moe_trellis_int8_dot4_up_swiglu_amd_kernel,
    moe_trellis_w8a8_gemm_amd_kernel,
)

_MODE_SHORT, _MODE_LDS, _MODE_GENERAL = 0, 1, 2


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
    out_features: int, block_n: int, grid_tiles: int, num_warps: int, *, pad_ctas: int = 4
) -> int:
    """Resolve batched multi-warp ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    tile_waves = max(1, grid_tiles) * num_warps
    cand = dodge_rdna4_wave_cliff(
        cdiv(out_features, block_n), tile_waves, pad_ctas=max(1, cdiv(16, tile_waves))
    )
    return dodge_rdna4_wave_cliff(cand, num_warps, pad_ctas=pad_ctas)


def resolve_trellis_up_swiglu_grid_n(inter_size: int, num_pairs: int, *, pad_ctas: int = 4) -> int:
    """Resolve 4-warp fused ``up_proj`` ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    pair_waves = max(1, num_pairs) * FUSED_UP_SWIGLU_WARPS
    cand = dodge_rdna4_wave_cliff(
        cdiv(inter_size, FUSED_UP_SWIGLU_WARPS), pair_waves, pad_ctas=max(1, cdiv(16, pair_waves))
    )
    return dodge_rdna4_wave_cliff(cand, FUSED_UP_SWIGLU_WARPS, pad_ctas=pad_ctas)


def resolve_trellis_down_fused_coop_grid_n(out_features: int, *, pad_ctas: int = 4) -> int:
    """Resolve cooperative 4-warp x 4-row ``grid_x``, dodging gfx1201's 2048-wave stall cliffs."""
    return dodge_rdna4_wave_cliff(
        cdiv(out_features, FUSED_DOWN_COOP_ROWS_PER_CTA),
        FUSED_DOWN_COOP_WARPS_K,
        pad_ctas=pad_ctas,
    )


def _batched_opts(
    spec: AmdTrellisGemvLaunch, bs: int, bpr: int, is_splitk: bool
) -> tuple[dict[str, object], dict[str, object], int, int, int]:
    if spec.kind == "batched_short" and not is_splitk:
        mode, bpr_c, nw, bn = (
            _MODE_SHORT,
            bpr,
            BATCHED_SHORT_WARPS,
            BATCHED_SHORT_WARPS * BATCHED_SHORT_ROWS_PER_WARP,
        )
    elif spec.kind == "batched_lds" and not is_splitk:
        mode, bpr_c, nw, bn = _MODE_LDS, bpr, spec.num_warps, spec.block_n
    else:
        mode, bpr_c, nw, bn = _MODE_GENERAL, 0, 4, 4
    const: dict[str, object] = {
        "mode": mode,
        "block_size": bs,
        "bpr": bpr_c,
        "block_m": spec.block_m,
        "nw": nw,
        "per_expert_input": spec.is_down,
        "write_raw_int32": spec.is_down,
        "is_splitk": is_splitk,
    }
    return const, {"num_warps": nw, **lds_only_fence_options(True)}, mode, nw, bn


def _gemv_1w_const(
    spec: AmdTrellisGemvLaunch, bs: int, slot_map: bool, is_splitk: bool
) -> dict[str, object]:
    return {
        "block_size": bs,
        "block_m": spec.block_m,
        "batched": spec.batched,
        "has_slot_map": False if spec.batched else slot_map,
        "per_expert_input": spec.is_down,
        "is_splitk": is_splitk,
        "unroll_k": spec.unroll_k,
    }


def _up_swiglu_opts(
    bpr: int, slot_map: bool, act: ActivationSpec, dtype: torch.dtype
) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {
            "bpr": bpr,
            "has_slot_map": slot_map,
            "up_first": act.up_first,
            "is_clamped": act.is_clamped,
            "has_affine": act.has_affine,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[dtype],
        },
        {"num_warps": FUSED_UP_SWIGLU_WARPS, **lds_only_fence_options(True)},
    )


def _down_fused_opts(
    spec: AmdTrellisDownFusedLaunch,
    use_coop: bool,
    bs: int,
    bpr: int,
    slot_map: bool,
    acc: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    if use_coop:
        return (
            {"has_slot_map": slot_map, "accumulate": acc, "bpr": bpr},
            {"num_warps": FUSED_DOWN_COOP_WARPS_K, **lds_only_fence_options(True)},
        )
    return (
        {
            "block_size": bs,
            "has_slot_map": slot_map,
            "accumulate": acc,
            "unroll_k": spec.unroll_k,
            "fast_bpr2": bpr == 2,
        },
        {"num_warps": spec.num_warps},
    )


def _gluon_opts(
    spec: AmdTrellisGluonLaunch, seed: int, gather_free: bool
) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {
            "block_m": spec.block_m,
            "block_n": spec.block_n,
            "block_k": spec.block_k,
            "warps_m": spec.warps_m,
            "num_warps_cfg": spec.num_warps,
            "block_size": spec.block_size,
            "accumulator_seed": seed,
            "gather_free": gather_free,
            "num_stages": spec.num_stages,
        },
        {"num_warps": spec.num_warps, **gemm_w8a8_compiler_options()},
    )


def _can_launch_batched_fast(
    spec: AmdTrellisGemvLaunch, qdata: torch.Tensor, bs: int, grid_tiles: int
) -> bool:
    if spec.kind == "1w" or grid_tiles > MAX_GRID_Y or qdata.numel() < 4:
        return False
    return not (bs == 256 and (qdata.data_ptr() % 8 != 0 or qdata.numel() < 8))


def _launch_trellis_batched(
    operands: TrellisProjLaunchOperands, spec: AmdTrellisGemvLaunch
) -> None:
    r = operands.routing
    assert r.tile_slots is not None
    assert r.tile_pair_ids is not None
    bpr, grid_tiles = operands.block_scales.shape[2], r.tile_slots.shape[0]
    if operands.out_features <= 0 or grid_tiles <= 0 or bpr <= 0:
        return
    is_splitk = operands.split_k > 1
    const, opts, mode, nw, bn = _batched_opts(spec, operands.block_size, bpr, is_splitk)
    x_q = operands.x_q
    if not x_q.is_contiguous() or x_q.data_ptr() % (8 if operands.block_size == 256 else 4) != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    bscales = operands.block_scales
    need_c = bscales.stride(2) != 1 or bscales.stride(1) != bpr
    if mode == _MODE_LDS:
        need_c = need_c or bscales.stride(0) % 4 != 0 or bscales.data_ptr() % 4 != 0
    if need_c:
        bscales = bscales.contiguous()
    grid_n = resolve_trellis_batched_grid_n(
        operands.out_features, bn, grid_tiles, nw, pad_ctas=spec.coop_grid_pad_ctas
    )
    grid = (grid_n, grid_tiles, operands.split_k) if is_splitk else (grid_n, grid_tiles)
    dev = x_q.device
    with device_context(dev):
        partial, done_cnt = alloc_fused_splitk_scratch(
            dev,
            enabled=(not spec.is_down) and is_splitk,
            split_k=operands.split_k,
            num_pairs=r.num_pairs,
            out_features=operands.out_features,
            num_tiles=triton.cdiv(operands.out_features, bn) * grid_tiles,
        )
        moe_trellis_int8_batched_amd_kernel[grid](
            x_q.view(torch.uint32), operands.x_scale.reshape(-1), operands.qdata, bscales,
            operands.row_scale, operands.row_offsets, operands.slot_offsets, r.tile_slots,
            r.tile_pair_ids, operands.output, partial, done_cnt, operands.out_features,
            operands.qdata.numel(), bscales.stride(0), operands.row_scale.stride(0),
            operands.row_offsets.stride(0), r.top_k, grid_tiles, bpr, r.num_pairs,
            operands.split_k, **const, **opts,
        )  # fmt: skip


def launch_trellis_proj(operands: TrellisProjLaunchOperands, *, spec: AmdTrellisGemvLaunch) -> None:
    """Launch the RDNA4 Gluon wave32 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel."""
    r = operands.routing
    bpr = operands.block_scales.shape[2]
    if operands.batched:
        assert r.tile_slots is not None
        assert r.tile_pair_ids is not None
        assert r.tile_pair_ids.shape[1] == spec.block_m
        if _can_launch_batched_fast(
            spec, operands.qdata, operands.block_size, int(r.tile_slots.shape[0])
        ):
            _launch_trellis_batched(operands, spec)
            return
        grid_tiles = r.tile_slots.shape[0]
    else:
        grid_tiles = r.num_pairs
    x_q = operands.x_q
    if x_q.data_ptr() % (8 if operands.block_size == 256 else 4) != 0:
        x_q = x_q.clone()
    is_splitk = operands.split_k > 1
    grid = moe_2d_tile_grid(
        operands.out_features, grid_tiles, num_warps=1, is_amd_hip=True, split_k=operands.split_k
    )
    const = _gemv_1w_const(spec, operands.block_size, r.has_slot_map, is_splitk)
    dev = x_q.device
    with device_context(dev):
        partial, done_cnt = alloc_fused_splitk_scratch(
            dev,
            enabled=(not spec.is_down) and is_splitk,
            split_k=operands.split_k,
            num_pairs=r.num_pairs,
            out_features=operands.out_features,
            num_tiles=operands.out_features * grid_tiles,
        )
        moe_trellis_int8_dot4_gemv_amd_kernel[grid](
            x_q.view(torch.uint32), operands.x_scale.reshape(-1), operands.qdata,
            operands.block_scales, operands.row_scale, operands.row_offsets, operands.slot_offsets,
            None if operands.batched else r.topk_ids_flat,
            None if operands.batched else r.expert_to_slot, r.tile_slots, r.tile_pair_ids,
            operands.output, partial, done_cnt, operands.out_features, bpr,
            operands.qdata.numel(), operands.block_scales.stride(0), operands.row_scale.stride(0),
            operands.row_offsets.stride(0), r.num_experts, operands.num_slots, r.num_pairs,
            r.top_k, grid_tiles, operands.split_k, **const, num_warps=1,
        )  # fmt: skip


def launch_trellis_up_swiglu(
    operands: TrellisUpSwigluOperands, *, spec: AmdTrellisUpSwigluLaunch
) -> None:
    """Launch fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU."""
    r = operands.routing
    if min(operands.inter_size, r.num_pairs, operands.num_slots) <= 0:
        return
    bpr = operands.block_scales.shape[2]
    x_q = operands.x_q
    if not x_q.is_contiguous() or x_q.data_ptr() % 8 != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    bscales = operands.block_scales
    if (
        bscales.stride(2) != 1
        or bscales.stride(1) != bpr
        or bscales.stride(0) % 4 != 0
        or bscales.data_ptr() % 4 != 0
    ):
        bscales = bscales.contiguous()
    grid_y = min(r.num_pairs, MAX_GRID_Y)
    grid_z = triton.cdiv(r.num_pairs, grid_y)
    grid_n = resolve_trellis_up_swiglu_grid_n(
        operands.inter_size, grid_y * grid_z, pad_ctas=spec.coop_grid_pad_ctas
    )
    act = operands.activation
    const, opts = _up_swiglu_opts(bpr, r.has_slot_map, act, operands.logical_dtype)
    with device_context(x_q.device):
        moe_trellis_int8_dot4_up_swiglu_amd_kernel[(grid_n, grid_y, grid_z)](
            x_q.view(torch.uint32), operands.x_scale.reshape(-1), operands.qdata, bscales,
            operands.row_scale, operands.row_offsets, operands.slot_offsets, r.topk_ids_flat,
            r.expert_to_slot, operands.output, operands.inter_size, operands.qdata.numel(),
            bscales.stride(0), operands.row_scale.stride(0), operands.row_offsets.stride(0),
            r.num_experts, operands.num_slots, r.num_pairs, r.top_k, act.gate_bound_value,
            act.up_bound_value, act.gate_alpha_value, act.up_bias_value, **const, **opts,
        )  # fmt: skip


def launch_trellis_down_fused(
    operands: TrellisDownFusedOperands, *, spec: AmdTrellisDownFusedLaunch
) -> None:
    """Launch fused sparse-decode RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    if operands.out_features <= 0 or operands.output.shape[0] <= 0:
        return
    r = operands.routing
    bpr = operands.block_scales.shape[2]
    x_q = operands.x_q
    if x_q.data_ptr() % (8 if operands.block_size == 256 else 4) != 0:
        x_q = x_q.clone()
    use_coop = spec.use_coop and operands.qdata.data_ptr() % 8 == 0 and operands.qdata.numel() >= 8
    const, opts = _down_fused_opts(
        spec, use_coop, operands.block_size, bpr, r.has_slot_map, operands.accumulate
    )
    head = (
        x_q.view(torch.uint32), operands.x_scale.reshape(-1), operands.qdata,
        operands.block_scales, operands.row_scale, operands.row_offsets, operands.slot_offsets,
        r.topk_ids_flat, operands.topk_weights_flat, r.expert_to_slot, operands.output,
        operands.out_features, operands.output.stride(0),
    )  # fmt: skip
    tail = (
        operands.qdata.numel(), operands.block_scales.stride(0), operands.row_scale.stride(0),
        operands.row_offsets.stride(0), r.num_experts, operands.num_slots, r.top_k,
    )  # fmt: skip
    if use_coop:
        grid_n = resolve_trellis_down_fused_coop_grid_n(
            operands.out_features, pad_ctas=spec.coop_grid_pad_ctas
        )
        with device_context(x_q.device):
            moe_trellis_int8_dot4_down_fused_coop_amd_kernel[(grid_n, operands.output.shape[0])](
                *head, *tail, **const, **opts
            )
        return
    # Dodge gfx1201's dispatch stall cliff at grid_x in 2033..2048 wave32 CTAs;
    # extra CTAs immediately return on `n0 >= out_features`.
    grid_n = (
        2064
        if (spec.num_warps == 1 and 2033 <= operands.out_features <= 2048)
        else operands.out_features
    )
    with device_context(x_q.device):
        moe_trellis_int8_dot4_down_fused_amd_kernel[(grid_n, operands.output.shape[0])](
            *head, bpr, *tail, **const, **opts
        )


def launch_trellis_gluon(operands: TrellisGluonOperands, *, spec: AmdTrellisGluonLaunch) -> None:
    """Launch RDNA4 Gluon LDS W8A8 grouped WMMA kernel for ``spec``."""
    _slots, out_f, bpr = operands.block_scales.shape
    b = operands.buckets
    grid = moe_2d_tile_grid(
        triton.cdiv(out_f, spec.block_n), b.max_tiles, num_warps=spec.num_warps, is_amd_hip=True
    )
    const, opts = _gluon_opts(spec, operands.accumulator_seed, operands.gather_free)
    with device_context(operands.x_q.device):
        moe_trellis_w8a8_gemm_amd_kernel[grid](
            operands.x_q, operands.x_scale, operands.qdata, operands.block_scales,
            operands.row_scale, operands.row_offsets, operands.slot_offsets, b.tile_slots,
            b.tile_m_start, b.tile_m_len, operands.output, b.compact_to_pair, b.max_tiles, out_f,
            bpr, operands.block_scales.stride(0), operands.row_scale.stride(0),
            operands.row_offsets.stride(0), operands.top_k, **const, **opts,
        )  # fmt: skip


def compile_trellis_gemv(
    target: GPUTarget,
    logical_dtype: torch.dtype,
    compile_fn: TritonCompileFn = default_triton_compile,
    *,
    spec: AmdTrellisGemvLaunch,
    inp: MoECompileInputs,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon INT8 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel offline."""
    out_ty = "*i32" if spec.is_down else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    fuse_splitk = (not spec.is_down) and inp.is_splitk
    bpr = (inp.intermediate_size if spec.is_down else inp.hidden_size) // inp.block_size
    if spec.batched and spec.kind != "1w":
        const, opts, _, _, _ = _batched_opts(spec, inp.block_size, bpr, inp.is_splitk)
        return compile_gluon(
            moe_trellis_int8_batched_amd_kernel,
            target,
            constexprs=const,
            overrides={
                "tile_slots_ptr": "*i32",
                "tile_pair_ids_ptr": "*i32",
                "output_ptr": out_ty,
                "partial_ptr": opt_ptr(fuse_splitk, "*i32"),
                "done_cnt_ptr": opt_ptr(fuse_splitk, "*i32"),
            },
            options=opts,
            compile_fn=compile_fn,
        )
    return compile_gluon(
        moe_trellis_int8_dot4_gemv_amd_kernel,
        target,
        constexprs=_gemv_1w_const(spec, inp.block_size, inp.has_slot_map, inp.is_splitk),
        overrides={
            "topk_ids_ptr": opt_ptr(not spec.batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not spec.batched and inp.has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(spec.batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(spec.batched, "*i32"),
            "output_ptr": out_ty,
            "partial_ptr": opt_ptr(fuse_splitk, "*i32"),
            "done_cnt_ptr": opt_ptr(fuse_splitk, "*i32"),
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
    const, opts = _up_swiglu_opts(
        inp.hidden_size // inp.block_size, inp.has_slot_map, inp.activation, logical_dtype
    )
    return compile_gluon(
        moe_trellis_int8_dot4_up_swiglu_amd_kernel,
        target,
        constexprs=const,
        overrides={"expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"), "output_ptr": "*fp32"},
        options=opts,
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
    const, opts = _down_fused_opts(
        spec,
        spec.use_coop,
        inp.block_size,
        inp.intermediate_size // inp.block_size,
        inp.has_slot_map,
        inp.accumulate,
    )
    kernel = (
        moe_trellis_int8_dot4_down_fused_coop_amd_kernel
        if spec.use_coop
        else moe_trellis_int8_dot4_down_fused_amd_kernel
    )
    return compile_gluon(
        kernel,
        target,
        constexprs=const,
        overrides={
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": out_ty,
        },
        options=opts,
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
    const, opts = _gluon_opts(spec, spec.accumulator_seed, gather_free)
    return compile_gluon(
        moe_trellis_w8a8_gemm_amd_kernel,
        target,
        constexprs=const,
        overrides={"out_ptr": TRITON_FLOAT_POINTER_TYPES[out_dtype]},
        options=opts,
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

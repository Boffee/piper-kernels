"""Thin mechanical AMD RDNA4 launchers and offline ISA compilers for MoE (zero tuning)."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import LOGICAL_DTYPE_KINDS, Activation
from piper_kernels._triton._amd.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import (
    MAX_GRID_DIM_Y,
    AcceleratorTarget,
    hip_max_grid_x,
)
from piper_kernels.weights.trellis._amd.gemm_w8a8 import gemm_w8a8_compiler_options
from piper_kernels.weights.trellis._layout import (
    Trellis3DSlotMeta,
    resolve_trellis_3d_slot_meta,
    trellis_slot_align,
)

from .._launch import alloc_fused_splitk_scratch, compile_gluon, opt_ptr
from ..contracts import (
    MoECompileInputs,
    TrellisDownFusedOperands,
    TrellisGluonOperands,
    TrellisProjLaunchOperands,
    TrellisUpSwigluOperands,
    cdiv,
    moe_2d_tile_grid,
)
from .kernels import (
    BATCHED_GENERAL_WARPS,
    BATCHED_SHORT_ROWS_PER_WARP,
    BATCHED_SHORT_WARPS,
    FUSED_DOWN_COOP_ROWS_PER_CTA,
    FUSED_DOWN_COOP_WARPS_K,
    M1_UP_LDS_WARPS,
    moe_trellis_int8_batched_amd_kernel,
    moe_trellis_int8_dot4_down_fused_amd_kernel,
    moe_trellis_int8_dot4_down_fused_coop_amd_kernel,
    moe_trellis_int8_dot4_gemv_amd_kernel,
    moe_trellis_int8_dot4_up_lds_amd_kernel,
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
    grid_n: int = 0
    num_wgps: int = 0


@dataclass(frozen=True, slots=True)
class AmdTrellisUpSwigluLaunch:
    """Resolved AMD RDNA4 fused 4-warp ``bs=256`` ``up_proj`` + SwiGLU launch spec."""

    coop_grid_pad_ctas: int = 4
    grid_n: int = 0
    num_wgps: int = 0


@dataclass(frozen=True, slots=True)
class AmdTrellisDownFusedLaunch:
    """Resolved AMD RDNA4 fused M=1 ``down_proj`` + weighted reduce launch spec."""

    num_warps: int = 1
    unroll_k: int = 1
    use_coop: bool = False
    coop_grid_pad_ctas: int = 4
    num_wgps: int = 0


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
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int:
    """Resolve batched multi-warp ``grid_x``, dodging RDNA4 full-chip wave stall cliffs."""
    tile_waves = max(1, grid_tiles) * num_warps
    cand = dodge_rdna4_wave_cliff(
        cdiv(out_features, block_n),
        tile_waves,
        pad_ctas=max(1, cdiv(16, tile_waves)),
        target=target,
        num_wgps=num_wgps,
    )
    return dodge_rdna4_wave_cliff(
        cand, num_warps, pad_ctas=pad_ctas, target=target, num_wgps=num_wgps
    )


def resolve_trellis_up_swiglu_grid_n(
    inter_size: int,
    num_pairs: int,
    *,
    cta_n: int = M1_UP_LDS_WARPS,
    pad_ctas: int = 4,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int:
    """Resolve 4-warp LDS ``up_proj`` ``grid_x``, dodging RDNA4 full-chip wave stall cliffs."""
    pair_waves = max(1, num_pairs) * M1_UP_LDS_WARPS
    cand = dodge_rdna4_wave_cliff(
        cdiv(inter_size, cta_n),
        pair_waves,
        pad_ctas=max(1, cdiv(16, pair_waves)),
        target=target,
        num_wgps=num_wgps,
    )
    return dodge_rdna4_wave_cliff(
        cand, M1_UP_LDS_WARPS, pad_ctas=pad_ctas, target=target, num_wgps=num_wgps
    )


def resolve_trellis_down_fused_coop_grid_n(
    out_features: int,
    *,
    pad_ctas: int = 4,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int:
    """Resolve cooperative 4-warp x 4-row ``grid_x``, dodging RDNA4 wave stall cliffs."""
    return dodge_rdna4_wave_cliff(
        cdiv(out_features, FUSED_DOWN_COOP_ROWS_PER_CTA),
        FUSED_DOWN_COOP_WARPS_K,
        pad_ctas=pad_ctas,
        target=target,
        num_wgps=num_wgps,
    )


def batched_launch_dims(
    kind: str, num_warps: int, block_n: int, *, is_splitk: bool = False
) -> tuple[int, int, int]:
    """Return ``(mode, num_warps, block_n)`` for batched RDNA4 Trellis GEMV."""
    if kind == "batched_short" and not is_splitk:
        return _MODE_SHORT, BATCHED_SHORT_WARPS, BATCHED_SHORT_WARPS * BATCHED_SHORT_ROWS_PER_WARP
    if kind == "batched_lds" and not is_splitk:
        return _MODE_LDS, num_warps, block_n
    return _MODE_GENERAL, BATCHED_GENERAL_WARPS, BATCHED_GENERAL_WARPS


def _batched_opts(
    spec: AmdTrellisGemvLaunch,
    bs: int,
    bpr: int,
    is_splitk: bool,
    *,
    has_row_offsets: bool = True,
) -> tuple[dict[str, object], dict[str, object], int, int, int]:
    mode, nw, bn = batched_launch_dims(spec.kind, spec.num_warps, spec.block_n, is_splitk=is_splitk)
    bpr_c = 0 if mode == _MODE_GENERAL else bpr
    const: dict[str, object] = {
        "mode": mode,
        "block_size": bs,
        "bpr": bpr_c,
        "block_m": spec.block_m,
        "nw": nw,
        "per_expert_input": spec.is_down,
        "write_raw_int32": spec.is_down,
        "is_splitk": is_splitk,
        "has_row_offsets": has_row_offsets,
    }
    return const, {"num_warps": nw, **lds_only_fence_options(True)}, mode, nw, bn


def _gemv_1w_const(
    spec: AmdTrellisGemvLaunch,
    bs: int,
    slot_map: bool,
    is_splitk: bool,
    *,
    has_row_offsets: bool = True,
) -> dict[str, object]:
    return {
        "block_size": bs,
        "block_m": spec.block_m,
        "batched": spec.batched,
        "has_slot_map": False if spec.batched else slot_map,
        "per_expert_input": spec.is_down,
        "is_splitk": is_splitk,
        "unroll_k": spec.unroll_k,
        "has_row_offsets": has_row_offsets,
    }


def _up_lds_opts(
    bpr: int,
    rpw: int,
    slot_map: bool,
    *,
    act: Activation | None = None,
    dtype: torch.dtype | None = None,
    has_row_offsets: bool = True,
) -> tuple[dict[str, object], dict[str, object]]:
    fuse_swiglu = act is not None
    return (
        {
            "bpr": bpr,
            "rpw": 1 if fuse_swiglu else rpw,
            "fuse_swiglu": fuse_swiglu,
            "has_slot_map": slot_map,
            "up_first": act._up_first if act is not None else False,
            "is_clamped": act._is_clamped if act is not None else False,
            "has_affine": act._has_affine if act is not None else False,
            "logical_dtype_kind": LOGICAL_DTYPE_KINDS[dtype] if dtype is not None else "bf16",
            "has_row_offsets": has_row_offsets,
        },
        {"num_warps": M1_UP_LDS_WARPS, **lds_only_fence_options(True)},
    )


def _down_fused_opts(
    spec: AmdTrellisDownFusedLaunch,
    use_coop: bool,
    bs: int,
    bpr: int,
    slot_map: bool,
    acc: bool,
    *,
    has_row_offsets: bool = True,
) -> tuple[dict[str, object], dict[str, object]]:
    if use_coop:
        return (
            {
                "has_slot_map": slot_map,
                "accumulate": acc,
                "bpr": bpr,
                "has_row_offsets": has_row_offsets,
            },
            {"num_warps": FUSED_DOWN_COOP_WARPS_K, **lds_only_fence_options(True)},
        )
    return (
        {
            "block_size": bs,
            "has_slot_map": slot_map,
            "accumulate": acc,
            "unroll_k": spec.unroll_k,
            "fast_bpr2": bpr == 2,
            "has_row_offsets": has_row_offsets,
        },
        {"num_warps": spec.num_warps},
    )


def _gluon_opts(
    spec: AmdTrellisGluonLaunch,
    seed: int,
    gather_free: bool,
    *,
    has_row_offsets: bool = True,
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
            "has_row_offsets": has_row_offsets,
        },
        {"num_warps": spec.num_warps, **gemm_w8a8_compiler_options()},
    )


def _qdata_align8_ok(qdata: torch.Tensor, bs_bytes: int) -> bool:
    if bs_bytes < 8 or qdata.data_ptr() % 8 != 0:
        return False
    return not (qdata.ndim == 3 and qdata.shape[0] > 1 and qdata.stride(0) % 8 != 0)


def _can_launch_batched_fast(
    spec: AmdTrellisGemvLaunch,
    qdata: torch.Tensor,
    bs: int,
    grid_tiles: int,
    bs_bytes: int,
) -> bool:
    if spec.kind == "1w" or grid_tiles > MAX_GRID_DIM_Y or bs_bytes < 4:
        return False
    return not (bs == 256 and not _qdata_align8_ok(qdata, bs_bytes))


def _launch_trellis_batched(
    operands: TrellisProjLaunchOperands, spec: AmdTrellisGemvLaunch, meta: Trellis3DSlotMeta
) -> None:
    r, w = operands.routing, operands.weight
    assert r.tile_slots is not None
    assert r.tile_pair_ids is not None
    bpr, grid_tiles = w.block_scales.shape[2], r.tile_slots.shape[0]
    if operands.out_features <= 0 or grid_tiles <= 0 or bpr <= 0:
        return
    is_splitk = operands.split_k > 1
    const, opts, mode, nw, bn = _batched_opts(
        spec, w.block_size, bpr, is_splitk, has_row_offsets=meta.has_row_offsets
    )
    x_q = operands.x_q
    if not x_q.is_contiguous() or x_q.data_ptr() % trellis_slot_align(w.block_size) != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    bscales = w.block_scales
    need_c = bscales.stride(2) != 1 or bscales.stride(1) != bpr
    if mode == _MODE_LDS and bpr % 4 == 0:
        need_c = need_c or bscales.stride(0) % 4 != 0 or bscales.data_ptr() % 4 != 0
    if need_c:
        bscales = bscales.contiguous()
    dev = x_q.device
    grid_n = (
        spec.grid_n
        if (not is_splitk and spec.grid_n > 0)
        else resolve_trellis_batched_grid_n(
            operands.out_features,
            bn,
            grid_tiles,
            nw,
            pad_ctas=spec.coop_grid_pad_ctas,
            num_wgps=spec.num_wgps,
        )
    )
    grid = (grid_n, grid_tiles, operands.split_k) if is_splitk else (grid_n, grid_tiles)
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
            x_q.view(torch.uint32), operands.x_scale.reshape(-1), w.qdata, bscales,
            w.row_scale, w.row_offsets, w.slot_offsets, r.tile_slots,
            r.tile_pair_ids, operands.output, partial, done_cnt, operands.out_features,
            meta.bs_bytes, bscales.stride(0), w.row_scale.stride(0),
            meta.roff_slot_stride, meta.slot_byte_stride, meta.uniform_bpb, r.top_k, grid_tiles,
            bpr, r.num_pairs, operands.split_k, **const, **opts,
        )  # fmt: skip


def _prepare_m1_up_lds_inputs(
    x_q: torch.Tensor, bscales: torch.Tensor, bpr: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x_q.is_contiguous() or x_q.data_ptr() % 8 != 0:
        x_q = x_q.clone(memory_format=torch.contiguous_format)
    need_c = bscales.stride(2) != 1 or bscales.stride(1) != bpr
    if bpr % 4 == 0:
        need_c = need_c or bscales.stride(0) % 4 != 0 or bscales.data_ptr() % 4 != 0
    if need_c:
        bscales = bscales.contiguous()
    return x_q, bscales


def _launch_m1_up_lds(
    operands: TrellisProjLaunchOperands | TrellisUpSwigluOperands,
    meta: Trellis3DSlotMeta,
    *,
    out_features: int,
    rpw: int,
    pad_ctas: int,
    grid_n: int = 0,
    num_wgps: int = 0,
) -> None:
    r, w = operands.routing, operands.weight
    if min(out_features, r.num_pairs, operands.num_slots) <= 0:
        return
    bpr = w.block_scales.shape[2]
    x_q, bscales = _prepare_m1_up_lds_inputs(operands.x_q, w.block_scales, bpr)
    grid_y = min(r.num_pairs, MAX_GRID_DIM_Y)
    grid_z = triton.cdiv(r.num_pairs, grid_y)
    resolved_grid_n = (
        grid_n
        if grid_n > 0
        else resolve_trellis_up_swiglu_grid_n(
            out_features,
            grid_y * grid_z,
            cta_n=M1_UP_LDS_WARPS * rpw,
            pad_ctas=pad_ctas,
            num_wgps=num_wgps,
        )
    )
    if isinstance(operands, TrellisUpSwigluOperands):
        act = operands.activation
        const, opts = _up_lds_opts(
            bpr, 1, r.has_slot_map, act=act, dtype=operands.logical_dtype,
            has_row_offsets=meta.has_row_offsets,
        )  # fmt: skip
        act_args = (
            act._gate_bound_value,
            act._up_bound_value,
            act._gate_alpha_value,
            act._up_bias_value,
        )
    else:
        const, opts = _up_lds_opts(bpr, rpw, r.has_slot_map, has_row_offsets=meta.has_row_offsets)
        act_args = (0.0, 0.0, 1.0, 0.0)
    with device_context(x_q.device):
        moe_trellis_int8_dot4_up_lds_amd_kernel[(resolved_grid_n, grid_y, grid_z)](
            x_q.view(torch.uint32), operands.x_scale.reshape(-1), w.qdata, bscales,
            w.row_scale, w.row_offsets, w.slot_offsets, r.topk_ids_flat,
            r.expert_to_slot, operands.output, out_features, meta.bs_bytes,
            bscales.stride(0), w.row_scale.stride(0), meta.roff_slot_stride,
            meta.slot_byte_stride, meta.uniform_bpb, r.num_experts, operands.num_slots,
            r.num_pairs, r.top_k, *act_args, **const, **opts,
        )  # fmt: skip


def launch_trellis_proj(operands: TrellisProjLaunchOperands, *, spec: AmdTrellisGemvLaunch) -> None:
    """Launch the RDNA4 Gluon wave32 ``v_dot4_i32_i8`` W8A8 MoE GEMV kernel."""
    r, w = operands.routing, operands.weight
    bpr = w.block_scales.shape[2]
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    if operands.batched:
        assert r.tile_slots is not None
        assert r.tile_pair_ids is not None
        assert r.tile_pair_ids.shape[1] == spec.block_m
        if _can_launch_batched_fast(
            spec, w.qdata, w.block_size, int(r.tile_slots.shape[0]), meta.bs_bytes
        ):
            _launch_trellis_batched(operands, spec, meta)
            return
        grid_tiles = r.tile_slots.shape[0]
    else:
        if (
            spec.kind == "m1_up_lds"
            and operands.split_k == 1
            and _qdata_align8_ok(w.qdata, meta.bs_bytes)
        ):
            _launch_m1_up_lds(
                operands,
                meta,
                out_features=operands.out_features,
                rpw=spec.block_n // M1_UP_LDS_WARPS,
                pad_ctas=spec.coop_grid_pad_ctas,
                grid_n=spec.grid_n,
                num_wgps=spec.num_wgps,
            )
            return
        grid_tiles = r.num_pairs
    x_q = operands.x_q
    if x_q.data_ptr() % trellis_slot_align(w.block_size) != 0:
        x_q = x_q.clone()
    is_splitk = operands.split_k > 1
    grid = moe_2d_tile_grid(
        operands.out_features,
        grid_tiles,
        max_grid_x=hip_max_grid_x(1),
        split_k=operands.split_k,
    )
    const = _gemv_1w_const(
        spec, w.block_size, r.has_slot_map, is_splitk, has_row_offsets=meta.has_row_offsets
    )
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
            x_q.view(torch.uint32), operands.x_scale.reshape(-1), w.qdata,
            w.block_scales, w.row_scale, w.row_offsets, w.slot_offsets,
            None if operands.batched else r.topk_ids_flat,
            None if operands.batched else r.expert_to_slot, r.tile_slots, r.tile_pair_ids,
            operands.output, partial, done_cnt, operands.out_features, bpr,
            meta.bs_bytes, w.block_scales.stride(0), w.row_scale.stride(0),
            meta.roff_slot_stride, meta.slot_byte_stride, meta.uniform_bpb, r.num_experts,
            operands.num_slots, r.num_pairs, r.top_k, grid_tiles, operands.split_k,
            **const, num_warps=1,
        )  # fmt: skip


def launch_trellis_up_swiglu(
    operands: TrellisUpSwigluOperands, *, spec: AmdTrellisUpSwigluLaunch
) -> None:
    """Launch fused 4-warp RDNA4 ``bs=256`` Trellis ``up_proj`` + SwiGLU."""
    w = operands.weight
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    _launch_m1_up_lds(
        operands,
        meta,
        out_features=operands.inter_size,
        rpw=1,
        pad_ctas=spec.coop_grid_pad_ctas,
        grid_n=spec.grid_n,
        num_wgps=spec.num_wgps,
    )


def launch_trellis_down_fused(
    operands: TrellisDownFusedOperands, *, spec: AmdTrellisDownFusedLaunch
) -> None:
    """Launch fused sparse-decode RDNA4 wave32 ``v_dot4_i32_i8`` Trellis ``down_proj`` + reduce."""
    if operands.out_features <= 0 or operands.output.shape[0] <= 0:
        return
    r, w = operands.routing, operands.weight
    bpr = w.block_scales.shape[2]
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    x_q = operands.x_q
    if x_q.data_ptr() % trellis_slot_align(w.block_size) != 0:
        x_q = x_q.clone()
    use_coop = spec.use_coop and _qdata_align8_ok(w.qdata, meta.bs_bytes)
    const, opts = _down_fused_opts(
        spec,
        use_coop,
        w.block_size,
        bpr,
        r.has_slot_map,
        operands.accumulate,
        has_row_offsets=meta.has_row_offsets,
    )
    head = (
        x_q.view(torch.uint32), operands.x_scale.reshape(-1), w.qdata,
        w.block_scales, w.row_scale, w.row_offsets, w.slot_offsets,
        r.topk_ids_flat, operands.topk_weights_flat, r.expert_to_slot, operands.output,
        operands.out_features, operands.output.stride(0),
    )  # fmt: skip
    tail = (
        meta.bs_bytes, w.block_scales.stride(0), w.row_scale.stride(0),
        meta.roff_slot_stride, meta.slot_byte_stride, meta.uniform_bpb, r.num_experts,
        operands.num_slots, r.top_k,
    )  # fmt: skip
    if use_coop:
        grid_n = resolve_trellis_down_fused_coop_grid_n(
            operands.out_features, pad_ctas=spec.coop_grid_pad_ctas, num_wgps=spec.num_wgps
        )
        with device_context(x_q.device):
            moe_trellis_int8_dot4_down_fused_coop_amd_kernel[(grid_n, operands.output.shape[0])](
                *head, *tail, **const, **opts
            )
        return
    # Dodge RDNA4's dispatch stall cliff near full-chip wave multiples;
    # extra CTAs immediately return on `n0 >= out_features`.
    grid_n = dodge_rdna4_wave_cliff(
        operands.out_features, spec.num_warps, pad_ctas=16, num_wgps=spec.num_wgps
    )
    with device_context(x_q.device):
        moe_trellis_int8_dot4_down_fused_amd_kernel[(grid_n, operands.output.shape[0])](
            *head, bpr, *tail, **const, **opts
        )


def launch_trellis_gluon(operands: TrellisGluonOperands, *, spec: AmdTrellisGluonLaunch) -> None:
    """Launch RDNA4 Gluon LDS W8A8 grouped WMMA kernel for ``spec``."""
    w, b = operands.weight, operands.buckets
    _slots, out_f, bpr = w.block_scales.shape
    meta = resolve_trellis_3d_slot_meta(w.qdata, w.block_scales, w.row_offsets)
    grid = moe_2d_tile_grid(
        triton.cdiv(out_f, spec.block_n),
        b.max_tiles,
        max_grid_x=hip_max_grid_x(spec.num_warps),
    )
    const, opts = _gluon_opts(
        spec, operands.accumulator_seed, operands.gather_free, has_row_offsets=meta.has_row_offsets
    )
    with device_context(operands.x_q.device):
        moe_trellis_w8a8_gemm_amd_kernel[grid](
            operands.x_q, operands.x_scale, w.qdata, w.block_scales,
            w.row_scale, w.row_offsets, w.slot_offsets, b.tile_slots,
            b.tile_m_start, b.tile_m_len, operands.output, b.compact_to_pair, b.max_tiles, out_f,
            bpr, w.block_scales.stride(0), w.row_scale.stride(0),
            meta.roff_slot_stride, meta.slot_byte_stride, meta.uniform_bpb, operands.top_k,
            **const, **opts,
        )  # fmt: skip


def _compile_m1_up_lds(
    target: GPUTarget,
    inp: MoECompileInputs,
    compile_fn: TritonCompileFn,
    *,
    rpw: int,
    out_ty: str,
    act: Activation | None = None,
    dtype: torch.dtype | None = None,
) -> triton.compiler.CompiledKernel:
    const, opts = _up_lds_opts(
        inp.hidden_size // inp.block_size,
        rpw,
        inp.has_slot_map,
        act=act,
        dtype=dtype,
        has_row_offsets=inp.has_row_offsets,
    )
    return compile_gluon(
        moe_trellis_int8_dot4_up_lds_amd_kernel,
        target,
        constexprs=const,
        overrides={
            "expert_to_slot_ptr": opt_ptr(inp.has_slot_map, "*i64"),
            "output_ptr": out_ty,
        },
        options=opts,
        compile_fn=compile_fn,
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
    out_ty = "*i32" if spec.is_down else TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    fuse_splitk = (not spec.is_down) and inp.is_splitk
    bpr = (inp.intermediate_size if spec.is_down else inp.hidden_size) // inp.block_size
    if not spec.batched and spec.kind == "m1_up_lds" and not inp.is_splitk:
        return _compile_m1_up_lds(
            target, inp, compile_fn, rpw=spec.block_n // M1_UP_LDS_WARPS, out_ty=out_ty
        )
    if spec.batched and spec.kind != "1w":
        const, opts, _, _, _ = _batched_opts(
            spec, inp.block_size, bpr, inp.is_splitk, has_row_offsets=inp.has_row_offsets
        )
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
        constexprs=_gemv_1w_const(
            spec,
            inp.block_size,
            inp.has_slot_map,
            inp.is_splitk,
            has_row_offsets=inp.has_row_offsets,
        ),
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
    return _compile_m1_up_lds(
        target, inp, compile_fn, rpw=1, out_ty="*fp32", act=inp.activation, dtype=logical_dtype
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
        has_row_offsets=inp.has_row_offsets,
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
    has_row_offsets: bool = True,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 MoE grouped WMMA kernel offline."""
    const, opts = _gluon_opts(
        spec, spec.accumulator_seed, gather_free, has_row_offsets=has_row_offsets
    )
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
    "batched_launch_dims",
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

"""ConvRot INT8 W8A8 MoE Triton kernels and leaf kernel launchers."""

# Triton's JIT launcher, constexpr arguments, and wide kernel signatures are not
# fully represented by Python typing rules.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    swizzle_grouped_pid,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8.triton import _accumulate_int8_tile
from piper_kernels.weights._convrot import triton as convrot_backend
from piper_kernels.weights._convrot.int8.triton import _quantize_int8, int8_scale_from_max

from . import _schedule
from ._routing_triton import (
    PrefillBuckets,
    _load_activate_rotate_tile,
    _resolve_slot,
)


@triton.jit(
    do_not_specialize=[
        "num_pairs",
        "num_tiles",
        "gate_bound",
        "up_bound",
        "gate_alpha",
        "up_bias",
    ]
)
def int8_moe_activate_quant_kernel(
    mid_ptr,
    routing_ids_ptr,
    expert_to_slot_ptr,
    q_out_ptr,
    scale_out_ptr,
    rot_out_ptr,
    partial_amax_ptr,
    intermediate_size,
    num_experts,
    num_slots,
    num_pairs,
    num_tiles,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    single_tile: tl.constexpr,
    split_i: tl.constexpr,
    activation_fn: tl.constexpr,
    up_first: tl.constexpr,
    has_slot_map: tl.constexpr,
    use_compact_map: tl.constexpr,
    accelerator_backend: tl.constexpr,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
):
    """Apply MoE activation (with optional bounds), ConvRot Hadamard rotation, and INT8 quant."""
    pair = tl.program_id(0).to(tl.int64)
    if pair >= num_pairs:
        return
    tile = tl.program_id(1) if split_i else 0
    if split_i and tile >= num_tiles:
        return
    if use_compact_map:
        orig_pair = tl.load(routing_ids_ptr + pair)
        is_inactive = orig_pair < 0
    else:
        slot = _resolve_slot(
            routing_ids_ptr,
            expert_to_slot_ptr,
            pair,
            num_experts,
            num_slots,
            has_slot_map,
        )
        is_inactive = slot < 0
    if is_inactive:
        if (not split_i) or (tile == 0):
            tl.store(scale_out_ptr + pair, tl.full((), 1e-30, tl.float32))
            if split_i:
                tl.store(
                    partial_amax_ptr + pair * num_tiles.to(tl.int64),
                    tl.full((), -1.0, tl.float32),
                )
        return

    gdc_wait(pdl_wait)
    gdc_launch_dependents(pdl_launch_dependents)

    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    aligned_inter = (
        tl.cast((tl.cast(intermediate_size, tl.uint32) // group_size) * group_size, tl.int32)
        if group_size > 0
        else intermediate_size
    )
    inter_i64 = aligned_inter.to(tl.int64)
    if split_i:
        k_offs = tile * block_k + tl.arange(0, block_k)
        k_valid = k_offs < aligned_inter
        vals = _load_activate_rotate_tile(
            mid_ptr,
            pair,
            k_offs,
            k_valid,
            aligned_inter,
            gate_bound,
            up_bound,
            gate_alpha,
            up_bias,
            block_k=block_k,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            accelerator_backend=accelerator_backend,
            is_clamped=is_clamped,
            has_affine=has_affine,
            use_warp32=use_warp32,
        )
        tl.store(rot_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), vals, mask=k_valid)
        tl.store(
            partial_amax_ptr + pair * num_tiles.to(tl.int64) + tl.program_id(1).to(tl.int64),
            tl.max(tl.abs(vals), axis=0),
        )
    elif single_tile:
        k_offs = tl.arange(0, block_k)
        k_valid = k_offs < aligned_inter
        vals = _load_activate_rotate_tile(
            mid_ptr,
            pair,
            k_offs,
            k_valid,
            aligned_inter,
            gate_bound,
            up_bound,
            gate_alpha,
            up_bias,
            block_k=block_k,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            accelerator_backend=accelerator_backend,
            is_clamped=is_clamped,
            has_affine=has_affine,
            use_warp32=use_warp32,
        )
        row_amax = tl.max(tl.abs(vals), axis=0)
        row_scale = tl.maximum(
            int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
            1e-30,
        )
        tl.store(scale_out_ptr + pair, row_scale)
        quantized = _quantize_int8(vals, row_scale, accelerator_backend)
        tl.store(q_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), quantized, mask=k_valid)
    else:
        row_amax = tl.full((), 0.0, dtype=tl.float32)
        for k_base in range(0, aligned_inter, block_k):
            k_offs = k_base + tl.arange(0, block_k)
            k_valid = k_offs < aligned_inter
            vals = _load_activate_rotate_tile(
                mid_ptr,
                pair,
                k_offs,
                k_valid,
                aligned_inter,
                gate_bound,
                up_bound,
                gate_alpha,
                up_bias,
                block_k=block_k,
                group_size=group_size,
                activation_fn=activation_fn,
                up_first=up_first,
                accelerator_backend=accelerator_backend,
                is_clamped=is_clamped,
                has_affine=has_affine,
                use_warp32=use_warp32,
            )
            row_amax = tl.maximum(row_amax, tl.max(tl.abs(vals), axis=0))

        row_scale = tl.maximum(
            int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
            1e-30,
        )
        tl.store(scale_out_ptr + pair, row_scale)
        for k_base in range(0, aligned_inter, block_k):
            k_offs = k_base + tl.arange(0, block_k)
            k_valid = k_offs < aligned_inter
            vals = _load_activate_rotate_tile(
                mid_ptr,
                pair,
                k_offs,
                k_valid,
                aligned_inter,
                gate_bound,
                up_bound,
                gate_alpha,
                up_bias,
                block_k=block_k,
                group_size=group_size,
                activation_fn=activation_fn,
                up_first=up_first,
                accelerator_backend=accelerator_backend,
                is_clamped=is_clamped,
                has_affine=has_affine,
                use_warp32=use_warp32,
            )
            quantized = _quantize_int8(vals, row_scale, accelerator_backend)
            tl.store(q_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), quantized, mask=k_valid)


@triton.jit(do_not_specialize=["num_pairs", "num_tiles"])
def int8_moe_quantize_split_kernel(
    rot_ptr,
    partial_amax_ptr,
    q_out_ptr,
    scale_out_ptr,
    intermediate_size,
    num_pairs,
    num_tiles,
    block_k: tl.constexpr,
    reduce_block: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Finalize row scales from split-I partial amaxes and quantize rotated FP32 tiles."""
    pair = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if pair >= num_pairs or tile >= num_tiles:
        return
    amax_base = pair * num_tiles.to(tl.int64)
    if tl.load(partial_amax_ptr + amax_base) < 0.0:
        return
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    for t_base in range(0, num_tiles, reduce_block):
        t_offs = t_base + tl.arange(0, reduce_block)
        t_valid = t_offs < num_tiles
        v = tl.load(partial_amax_ptr + amax_base + t_offs.to(tl.int64), mask=t_valid, other=0.0)
        row_amax = tl.maximum(row_amax, tl.max(v, axis=0))
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    row_scale = tl.maximum(
        int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
        1e-30,
    )
    if tile == 0:
        tl.store(scale_out_ptr + pair, row_scale)
    inter_i64 = intermediate_size.to(tl.int64)
    k_offs = tile * block_k + tl.arange(0, block_k)
    k_valid = k_offs < intermediate_size
    vals = tl.load(rot_ptr + pair * inter_i64 + k_offs.to(tl.int64), mask=k_valid, other=0.0)
    quantized = _quantize_int8(vals, row_scale, accelerator_backend)
    tl.store(q_out_ptr + pair * inter_i64 + k_offs.to(tl.int64), quantized, mask=k_valid)


@dataclass(frozen=True, slots=True)
class Int8ActivateConfig:
    """Resolved launch/compile schedule for ``int8_moe_activate_quant_kernel``."""

    single_tile: bool
    block_k: int
    num_warps: int
    grid_x: int | torch.SymInt
    split_i: bool
    use_warp32: bool
    fence_opts: dict[str, object]


def resolve_int8_activate_config(
    target: AcceleratorTarget,
    *,
    intermediate_size: int,
    num_pairs: int,
    group_size: int,
    use_compact_map: bool,
) -> Int8ActivateConfig:
    """Return shared runtime/offline launch options for ``int8_moe_activate_quant_kernel``."""
    single_tile, block_k, num_warps = _schedule.select_int8_activate_schedule(
        intermediate_size,
        use_compact_map=use_compact_map,
        is_amd_hip=target.is_amd_hip,
    )
    split_i = _schedule.use_int8_activate_split(num_pairs, intermediate_size)
    use_warp32, num_warps, grid_x, warp32_opts = (
        convrot_backend.warp32_launch_config(
            target, num_pairs, block_k, group_size, default_num_warps=num_warps
        )
        if target.is_amd_hip and group_size > 0
        else (False, num_warps, num_pairs, {})
    )
    fence_opts = (
        warp32_opts
        if warp32_opts
        else amd_compiler_workarounds.lds_only_fence_options(
            target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        )
    )
    return Int8ActivateConfig(
        single_tile=single_tile,
        block_k=block_k,
        num_warps=num_warps,
        grid_x=grid_x,
        split_i=split_i,
        use_warp32=use_warp32,
        fence_opts=fence_opts,
    )


def launch_int8_activate_quant(
    mid: torch.Tensor,
    routing_ids: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    intermediate_size: int,
    group_size: int,
    num_experts: int,
    num_slots: int,
    activation: ActivationSpec,
    has_slot_map: bool,
    use_compact_map: bool,
    target: AcceleratorTarget,
    pdl_wait: bool = False,
    pdl_launch_dependents: bool = False,
) -> None:
    num_pairs = mid.shape[0]
    if num_pairs == 0:
        return
    cfg = resolve_int8_activate_config(
        target,
        intermediate_size=intermediate_size,
        num_pairs=num_pairs,
        group_size=group_size,
        use_compact_map=use_compact_map,
    )
    with device_context(mid.device):
        if cfg.split_i:
            num_tiles = triton.cdiv(intermediate_size, cfg.block_k)
            rot_buf = torch.empty(
                (num_pairs, intermediate_size), device=mid.device, dtype=torch.float32
            )
            partial_amax = torch.empty(
                (num_pairs, num_tiles), device=mid.device, dtype=torch.float32
            )
            int8_moe_activate_quant_kernel[(num_pairs, num_tiles)](
                mid,
                routing_ids,
                expert_to_slot,
                None,
                scale_out,
                rot_buf,
                partial_amax,
                intermediate_size,
                num_experts,
                num_slots,
                num_pairs,
                num_tiles,
                activation.gate_bound_value,
                activation.up_bound_value,
                activation.gate_alpha_value,
                activation.up_bias_value,
                block_k=cfg.block_k,
                group_size=group_size,
                single_tile=False,
                split_i=True,
                activation_fn=activation.activation_fn,
                up_first=activation.up_first,
                has_slot_map=has_slot_map,
                use_compact_map=use_compact_map,
                accelerator_backend=target.backend,
                is_clamped=activation.is_clamped,
                has_affine=activation.has_affine,
                use_warp32=cfg.use_warp32,
                num_warps=cfg.num_warps,
                **cfg.fence_opts,
            )
            int8_moe_quantize_split_kernel[(num_pairs, num_tiles)](
                rot_buf,
                partial_amax,
                q_out,
                scale_out,
                intermediate_size,
                num_pairs,
                num_tiles,
                block_k=cfg.block_k,
                reduce_block=_schedule.INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
                accelerator_backend=target.backend,
                num_warps=cfg.num_warps,
                **cfg.fence_opts,
            )
            return

        pdl_opts: dict[str, object] = {"launch_pdl": True} if pdl_wait else {}
        int8_moe_activate_quant_kernel[(cfg.grid_x,)](
            mid,
            routing_ids,
            expert_to_slot,
            q_out,
            scale_out,
            None,
            None,
            intermediate_size,
            num_experts,
            num_slots,
            num_pairs,
            1,
            activation.gate_bound_value,
            activation.up_bound_value,
            activation.gate_alpha_value,
            activation.up_bias_value,
            block_k=cfg.block_k,
            group_size=group_size,
            single_tile=cfg.single_tile,
            split_i=False,
            activation_fn=activation.activation_fn,
            up_first=activation.up_first,
            has_slot_map=has_slot_map,
            use_compact_map=use_compact_map,
            accelerator_backend=target.backend,
            is_clamped=activation.is_clamped,
            has_affine=activation.has_affine,
            use_warp32=cfg.use_warp32,
            pdl_wait=pdl_wait,
            pdl_launch_dependents=pdl_launch_dependents,
            num_warps=cfg.num_warps,
            **cfg.fence_opts,
            **pdl_opts,
        )


@triton.jit(
    do_not_specialize=[
        "max_tiles",
        "num_input_rows",
        "slot_start",
        "slot_end",
        "n_start",
        "n_rows",
    ]
)
def int8_moe_grouped_gemm_kernel(
    input_ptr,
    weight_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    compact_to_pair_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    output_ptr,
    max_tiles,
    out_features,
    in_features,
    weight_slot_stride,
    weight_scale_slot_stride,
    num_input_rows,
    top_k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
    slot_start=0,
    slot_end=0,
    n_start=0,
    n_rows=0,
    slot_window: tl.constexpr = False,
    gather_free: tl.constexpr = False,
):
    """Grouped ConvRot INT8 W8A8 GEMM over slot-compacted tiles (optionally gather-free)."""
    active_n_rows = n_rows if slot_window else out_features
    n_base = n_start if slot_window else 0
    num_pid_n = tl.cdiv(active_n_rows, block_n)
    tile_idx, pid_n = swizzle_grouped_pid(tl.program_id(0), max_tiles, num_pid_n, group_m)
    slot = tl.load(tile_slots_ptr + tile_idx).to(tl.int64)
    if slot < 0:
        return
    if slot_window:  # noqa: SIM102 - keep constexpr guard outer so LLVM strips bounds checks
        if slot < slot_start or slot >= slot_end:
            return
    m_start = tl.load(tile_m_start_ptr + tile_idx).to(tl.int64)
    tile_len = tl.load(tile_m_len_ptr + tile_idx)

    offs_n_local = pid_n * block_n + tl.arange(0, block_n)
    offs_n_global_i64 = (n_base + offs_n_local).to(tl.int64)
    n_valid = offs_n_local < active_n_rows
    k_stride = in_features.to(tl.int64)
    weight_slot = (slot - slot_start) if slot_window else slot
    slot_weight_ptr = weight_ptr + weight_slot * weight_slot_stride

    # Narrow M-tile height on partial aligned 128-row tiles to skip dead A loads and WMMAs.
    n_levels: tl.constexpr = 3 if (block_m >= 128 and aligned_nk) else 1  # pyright: ignore[reportAssignmentType]
    for lvl in tl.static_range(n_levels):  # pyright: ignore[reportGeneralTypeIssues]
        if (tile_len > (0 if lvl == 0 else (block_m >> (n_levels - lvl)))) & (
            (lvl == n_levels - 1) | (tile_len <= (block_m >> (n_levels - 1 - lvl)))
        ):
            offs_m = tl.arange(0, block_m >> (n_levels - 1 - lvl))
            offs_m_i64 = offs_m.to(tl.int64)
            m_valid = offs_m < tile_len
            # Hoist input-scale loads before the K-loop so 64-bit gather indices do not stay live.
            if gather_free:
                orig_pair = tl.load(
                    compact_to_pair_ptr + m_start + offs_m_i64,
                    mask=m_valid,
                    other=-1,
                )
                pair_valid = m_valid & (orig_pair >= 0)
                safe_pair = tl.where(pair_valid, orig_pair, 0)
                src_rows = tl.where(pair_valid, safe_pair // top_k, num_input_rows)
                slot_input_ptr = input_ptr
                a_offs_m = src_rows
                a_m_bound = num_input_rows
                in_scale = tl.load(
                    input_scale_ptr + src_rows.to(tl.int64), mask=pair_valid, other=0.0
                )
            else:
                slot_input_ptr = input_ptr + m_start * k_stride
                a_offs_m = offs_m
                a_m_bound = tile_len
                in_scale = tl.load(input_scale_ptr + m_start + offs_m_i64, mask=m_valid, other=0.0)

            acc = _accumulate_int8_tile(
                slot_input_ptr,
                slot_weight_ptr,
                a_offs_m,
                offs_n_local,
                a_m_bound,
                active_n_rows,
                in_features,
                0,
                tl.cdiv(in_features, block_k),
                block_m >> (n_levels - 1 - lvl),
                block_n,
                block_k,
                False,
                aligned_nk,
                accumulator_seed,
            )
            w_scale = tl.load(
                weight_scale_ptr + slot * weight_scale_slot_stride + offs_n_global_i64,
                mask=n_valid,
                other=0.0,
            )
            out_vals = (
                (acc - accumulator_seed).to(tl.float32) * in_scale[:, None] * w_scale[None, :]
            ).to(output_ptr.dtype.element_ty)

            tl.store(
                output_ptr
                + (m_start + offs_m_i64)[:, None] * out_features
                + offs_n_global_i64[None, :],
                out_vals,
                mask=m_valid[:, None] & n_valid[None, :],
            )


def int8_prefill_compiler_options(schedule: _schedule.Int8PrefillSchedule) -> dict[str, object]:
    """Return backend compiler attributes for ``int8_moe_grouped_gemm_kernel``."""
    fence_attrs = amd_compiler_workarounds.lds_only_fence_options(schedule.lds_only_fences).get(
        "llvm_fn_attrs", ()
    )
    assert isinstance(fence_attrs, tuple)
    attrs = (
        (("amdgpu-sched-strategy", "iterative-ilp"), *fence_attrs)
        if schedule.use_iterative_ilp
        else fence_attrs
    )
    return {"llvm_fn_attrs": attrs} if attrs else {}


def launch_int8_grouped_gemm(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    buckets: PrefillBuckets,
    in_scale: torch.Tensor,
    w_scale: torch.Tensor,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    schedule: _schedule.Int8PrefillSchedule,
    compiler_options: dict[str, object],
    aligned_nk: bool,
    accumulator_seed: int,
    slot_start: int = 0,
    slot_end: int = 0,
    n_start: int = 0,
    n_rows: int = 0,
    slot_window: bool = False,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    active_n_rows = n_rows if slot_window else out_features
    grid = (buckets.max_tiles * triton.cdiv(active_n_rows, schedule.block_n),)
    with device_context(x_q.device):
        int8_moe_grouped_gemm_kernel[grid](
            x_q,
            w_q,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            buckets.compact_to_pair if gather_free else None,
            in_scale,
            w_scale,
            output,
            buckets.max_tiles,
            out_features,
            in_features,
            w_q.stride(0),
            w_scale.stride(0),
            x_q.shape[0],
            top_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            group_m=_schedule.PREFILL_GROUP_M,
            aligned_nk=aligned_nk,
            accumulator_seed=accumulator_seed,
            slot_start=slot_start,
            slot_end=slot_end,
            n_start=n_start,
            n_rows=n_rows,
            slot_window=slot_window,
            gather_free=gather_free,
            **compiler_options,
            num_stages=schedule.num_stages,
            num_warps=schedule.num_warps,
        )

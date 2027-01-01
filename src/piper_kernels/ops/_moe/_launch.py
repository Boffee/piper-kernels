"""Shared host launchers and offline ASTSource compiler helpers for MoE kernels."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._input_activations import Activation, activation_kernel_kwargs
from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    JITKernel,
    TritonCompileFn,
    default_triton_compile,
    opt_ptr,
)
from piper_kernels._triton.compiler import build_kernel_source as _build_kernel_source
from piper_kernels._triton.grid import warp32_launch_config
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels._triton.targets import AcceleratorTarget

from .contracts import (
    ACTIVATE_BLOCK_SIZE,
    ACTIVATE_NUM_WARPS,
    BATCH_BLOCK_M,
    INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
    PREFILL_BUCKET_BLOCK_P,
    PREFILL_BUCKET_NUM_WARPS,
    PREFILL_BUCKET_SCAN_BLOCK_S,
    PREFILL_GROUP_M,
    WEIGHTED_REDUCE_BLOCK_N,
    ChunkRoutingOperands,
    Int8ActivatePlan,
    Int8GemvTilePlan,
    Int8PrefillPlan,
    PrefillBucketOperands,
    UnquantizedPrefillPlan,
    max_bucket_tiles,
    moe_2d_tile_grid,
    resolve_int8_vec_u32,
    select_bucket_num_warps,
    select_int8_activate_schedule,
    select_weighted_reduce_vec_k,
    use_int8_activate_split,
)
from .kernels import (
    moe_activate_kernel,
    moe_bucket_tokens_kernel,
    moe_int8_activate_quant_kernel,
    moe_int8_down_fused_kernel,
    moe_int8_gemv_kernel,
    moe_int8_grouped_gemm_kernel,
    moe_int8_quantize_split_kernel,
    moe_m1_weighted_reduce_kernel,
    moe_prefill_bucket_count_kernel,
    moe_prefill_bucket_scan_kernel,
    moe_prefill_bucket_scatter_kernel,
    moe_unquantized_grouped_gemm_kernel,
)

_TRELLIS_OFFSET_PTR_ARGS = ("row_offsets_ptr", "row_offsets", "slot_offsets_ptr")

_EXACT_ARG_TYPES: dict[str, str] = {
    "a_ptr": "*i8",
    "bitstreams_bytes": "i64",
    "gate_alpha": "fp32",
    "gate_bound": "fp32",
    "input_softcap": "fp32",
    "row_offsets": "*i32",
    "row_offsets_stride": "i64",
    "row_start": "i64",
    "slot_byte_stride": "i64",
    "slot_offsets_ptr": "*i64",
    "topk_ids_ptr": "*i64",
    "up_bias": "fp32",
    "up_bound": "fp32",
}
_SUFFIX_ARG_TYPES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("_slot_stride", "_slot_stride_vec"), "i64"),
    (("_u32_ptr",), "*u32"),
    (("_i8_ptr",), "*i8"),
    (
        (
            "_q_ptr",
            "bitstreams",
            "bitstreams_ptr",
            "bs_ptr",
            "block_scales",
            "block_scales_ptr",
            "b_scale_ptr",
        ),
        "*u8",
    ),
    (("_scale_ptr", "_rs_ptr", "_gs_ptr", "scale_out_ptr", "x_rot_ptr"), "*fp32"),
    (("_ptr",), "*i32"),
)


def _default_arg_type(name: str) -> str:
    if name in _EXACT_ARG_TYPES:
        return _EXACT_ARG_TYPES[name]
    for suffixes, ty in _SUFFIX_ARG_TYPES:
        if name.endswith(suffixes):
            return ty
    return "i32"


def build_kernel_source(
    kernel: JITKernel,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    div16_ints: Sequence[str] = (),
    align_ptrs: bool = False,
    is_gluon: bool = False,
) -> ASTSource:
    """Build a MoE Triton or Gluon AST source with canonical pointer and scalar defaults."""
    resolved_overrides = overrides
    if constexprs.get("has_row_offsets") is False:
        merged: dict[str, str | None] = dict(overrides) if overrides is not None else {}
        for name in _TRELLIS_OFFSET_PTR_ARGS:
            if name in kernel.arg_names and name not in merged:
                merged[name] = None
        resolved_overrides = merged
    return _build_kernel_source(
        kernel,
        constexprs=constexprs,
        overrides=resolved_overrides,
        default_arg_type=_default_arg_type,
        div16_ints=div16_ints,
        align_ptrs=align_ptrs,
        is_gluon=is_gluon,
    )


def compile_gluon(
    kernel: JITKernel,
    target: GPUTarget,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    options: Mapping[str, object] | None = None,
    num_warps: int | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile a MoE Gluon kernel offline with canonical pointer defaults and 16-byte alignment."""
    src = build_kernel_source(
        kernel,
        constexprs=constexprs,
        overrides=overrides,
        align_ptrs=True,
        is_gluon=True,
    )
    resolved_options: dict[str, object] = dict(options) if options is not None else {}
    resolved_options.setdefault("num_warps", 4 if num_warps is None else num_warps)
    return compile_fn(src, target, resolved_options)


def alloc_fused_splitk_scratch(
    device: torch.device,
    *,
    enabled: bool,
    split_k: int,
    num_pairs: int,
    out_features: int,
    num_tiles: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Allocate INT32 Split-K partials and last-CTA counters when fused Split-K is active."""
    if not enabled:
        return None, None
    return (
        torch.empty((split_k, num_pairs, out_features), device=device, dtype=torch.int32),
        acquire_last_cta_counters(device, num_tiles),
    )


def int8_prefill_compiler_options(
    schedule: Int8PrefillPlan, target: AcceleratorTarget
) -> dict[str, object]:
    """Return backend compiler attributes for ``moe_int8_grouped_gemm_kernel``."""
    extra = (("amdgpu-sched-strategy", "iterative-ilp"),) if schedule.use_iterative_ilp else ()
    return amd_compiler_workarounds.lds_only_fence_options(target, extra_attrs=extra)


def resolve_int8_activate_plan(
    target: AcceleratorTarget,
    *,
    intermediate_size: int,
    num_pairs: int,
    group_size: int,
    use_compact_map: bool,
    allow_pdl: bool,
    num_wgps: int = 0,
) -> Int8ActivatePlan:
    """Return shared runtime/offline launch options for ``moe_int8_activate_quant_kernel``."""
    single_tile, block_k, num_warps = select_int8_activate_schedule(intermediate_size)
    split_i = use_int8_activate_split(num_pairs, intermediate_size)
    use_warp32, num_warps, grid_x = warp32_launch_config(
        target,
        num_pairs,
        block_k,
        group_size,
        default_num_warps=num_warps,
        num_wgps=num_wgps,
    )
    use_pdl = allow_pdl and (not use_compact_map) and (not split_i)
    fence_opts = amd_compiler_workarounds.lds_only_fence_options(target)
    if use_pdl:
        fence_opts = {**fence_opts, "launch_pdl": True}
    return Int8ActivatePlan(
        single_tile, block_k, num_warps, grid_x, split_i, use_warp32, use_pdl, fence_opts
    )


def activate_constexprs(
    act: Activation, backend: str, block_size: int = ACTIVATE_BLOCK_SIZE
) -> dict[str, object]:
    """Build shared constexpr dict for ``moe_activate_kernel``."""
    return {
        "block_size": block_size,
        "activation_fn": act.name,
        "up_first": act._up_first,
        "accelerator_backend": backend,
        "is_clamped": act._is_clamped,
        "has_affine": act._has_affine,
        "has_softcap": act._has_softcap,
    }


def weighted_reduce_opts(
    top_k: int,
    split_k: int,
    is_int8: bool,
    has_slot_map: bool,
    accumulate: bool,
    num_warps: int,
    use_compact_map: bool,
    use_pdl: bool,
    *,
    target: AcceleratorTarget,
) -> tuple[dict[str, object], dict[str, object], int]:
    """Build shared constexprs and launch options for ``moe_m1_weighted_reduce_kernel``."""
    const: dict[str, object] = {
        "block_n": WEIGHTED_REDUCE_BLOCK_N,
        "is_int8": is_int8,
        "has_slot_map": has_slot_map,
        "accumulate": accumulate,
        "use_compact_map": use_compact_map,
        "vec_k_block": select_weighted_reduce_vec_k(top_k),
        "is_splitk": split_k > 1,
        "use_pdl": use_pdl,
    }
    opts: dict[str, object] = {
        "num_warps": num_warps,
        **amd_compiler_workarounds.lds_only_fence_options(target),
        **({"launch_pdl": True} if use_pdl else {}),
    }
    return const, opts, num_warps


def int8_activate_quant_constexprs(
    plan: Int8ActivatePlan,
    group_size: int,
    act: Activation | None,
    has_slot_map: bool,
    use_compact_map: bool,
    backend: str,
) -> dict[str, object]:
    """Build shared constexpr dict for ``moe_int8_activate_quant_kernel``."""
    return {
        "block_k": plan.block_k,
        "group_size": group_size,
        "single_tile": False if plan.split_i else plan.single_tile,
        "split_i": plan.split_i,
        "activation_fn": None if act is None else act.name,
        "up_first": False if act is None else act._up_first,
        "has_slot_map": has_slot_map,
        "use_compact_map": use_compact_map,
        "accelerator_backend": backend,
        "is_clamped": False if act is None else act._is_clamped,
        "has_affine": False if act is None else act._has_affine,
        "has_softcap": False if act is None else act._has_softcap,
        "use_warp32": plan.use_warp32,
        "use_pdl": plan.use_pdl,
    }


def unquantized_grouped_gemm_opts(
    sched: UnquantizedPrefillPlan,
    out_f: int,
    in_f: int,
    use_ieee: bool,
    gather_free: bool,
    *,
    target: AcceleratorTarget,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build shared constexprs and launch options for ``moe_unquantized_grouped_gemm_kernel``."""
    return (
        {
            "block_m": sched.block_m,
            "block_n": sched.block_n,
            "block_k": sched.block_k,
            "group_m": PREFILL_GROUP_M,
            "aligned_nk": out_f % sched.block_n == 0 and in_f % sched.block_k == 0,
            "use_ieee": use_ieee,
            "gather_free": gather_free,
        },
        {
            "num_stages": sched.num_stages,
            "num_warps": sched.num_warps,
            **amd_compiler_workarounds.lds_only_fence_options(target),
        },
    )


def int8_grouped_gemm_opts(
    sched: Int8PrefillPlan,
    aligned_nk: bool,
    seed: int,
    slot_window: bool,
    gather_free: bool,
    compiler_options: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Build shared constexprs and launch options for ``moe_int8_grouped_gemm_kernel``."""
    return (
        {
            "block_m": sched.block_m,
            "block_n": sched.block_n,
            "block_k": sched.block_k,
            "group_m": PREFILL_GROUP_M,
            "aligned_nk": aligned_nk,
            "accumulator_seed": seed,
            "slot_window": slot_window,
            "gather_free": gather_free,
        },
        {**compiler_options, "num_stages": sched.num_stages, "num_warps": sched.num_warps},
    )


def _int8_gemv_const(
    sched: Int8GemvTilePlan,
    vec_u32: int,
    batched: bool,
    slot_map: bool,
    per_expert: bool,
    is_splitk: bool,
    accelerator_backend: str,
    pdl_wait: bool = False,
    pdl_launch_dependents: bool = False,
) -> dict[str, object]:
    return {
        "block_m": sched.block_m,
        "warps_n": sched.warps_n,
        "vec_u32": vec_u32,
        "batched": batched,
        "has_slot_map": False if batched else slot_map,
        "per_expert_input": per_expert,
        "is_splitk": is_splitk,
        "accelerator_backend": accelerator_backend,
        "batch_x_loads": sched.batch_x_loads,
        "pdl_wait": pdl_wait,
        "pdl_launch_dependents": pdl_launch_dependents,
    }


def _int8_down_fused_const(
    sched: Int8GemvTilePlan,
    vec_u32: int,
    slot_map: bool,
    acc: bool,
    accelerator_backend: str,
    pdl_wait: bool = False,
) -> dict[str, object]:
    return {
        "warps_n": sched.warps_n,
        "rows_per_warp": sched.rows_per_warp,
        "vec_u32": vec_u32,
        "has_slot_map": slot_map,
        "accumulate": acc,
        "accelerator_backend": accelerator_backend,
        "pdl_wait": pdl_wait,
    }


def launch_moe_prefill_bucket(
    topk_ids_flat: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
    block_m: int,
) -> PrefillBucketOperands:
    """Group arbitrary prefill pairs into compacted slot order and ``block_m`` tile descriptors."""
    device = topk_ids_flat.device
    num_pairs = topk_ids_flat.shape[0]
    max_tiles = max_bucket_tiles(num_pairs, num_slots, block_m)
    has_slot_map = expert_to_slot is not None
    num_experts = expert_to_slot.shape[0] if expert_to_slot is not None else num_slots
    slot_counts = torch.zeros((num_slots,), device=device, dtype=torch.int32)
    pair_slots = torch.empty((num_pairs,), device=device, dtype=torch.int32)
    pair_pos = torch.empty((num_pairs,), device=device, dtype=torch.int32)
    slot_offsets = torch.empty((num_slots,), device=device, dtype=torch.int32)
    slot_tile_base = torch.empty((num_slots,), device=device, dtype=torch.int32)
    tile_slots = torch.empty((max_tiles,), device=device, dtype=torch.int32)
    tile_m_start = torch.empty((max_tiles,), device=device, dtype=torch.int32)
    tile_m_len = torch.empty((max_tiles,), device=device, dtype=torch.int32)
    compact_to_pair = torch.empty((num_pairs,), device=device, dtype=torch.int32)
    pair_to_compact = torch.empty((num_pairs,), device=device, dtype=torch.int32)
    grid = (triton.cdiv(num_pairs, PREFILL_BUCKET_BLOCK_P),)
    fence_opts = amd_compiler_workarounds.lds_only_fence_options(
        AcceleratorTarget.from_device(device)
    )
    with device_context(device):
        moe_prefill_bucket_count_kernel[grid](
            topk_ids_flat, expert_to_slot, slot_counts, pair_slots, pair_pos, num_experts,
            num_slots, num_pairs, block_p=PREFILL_BUCKET_BLOCK_P, has_slot_map=has_slot_map,
            num_warps=PREFILL_BUCKET_NUM_WARPS, **fence_opts,
        )  # fmt: skip
        moe_prefill_bucket_scan_kernel[(1,)](
            slot_counts, slot_offsets, slot_tile_base, tile_slots, compact_to_pair, num_slots,
            max_tiles, num_pairs, block_s=PREFILL_BUCKET_SCAN_BLOCK_S, block_m=block_m,
            num_warps=PREFILL_BUCKET_NUM_WARPS, **fence_opts,
        )  # fmt: skip
        moe_prefill_bucket_scatter_kernel[grid](
            pair_slots, pair_pos, slot_counts, slot_offsets, slot_tile_base, compact_to_pair,
            pair_to_compact, tile_slots, tile_m_start, tile_m_len, num_pairs,
            block_p=PREFILL_BUCKET_BLOCK_P, block_m=block_m, num_warps=PREFILL_BUCKET_NUM_WARPS,
            **fence_opts,
        )  # fmt: skip
    return PrefillBucketOperands(
        tile_slots, tile_m_start, tile_m_len, compact_to_pair, pair_to_compact, max_tiles,
        slot_counts,
    )  # fmt: skip


def launch_moe_bucket(
    topk_ids_flat: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    num_slots: int,
    *,
    block_m: int = BATCH_BLOCK_M,
    use_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Group ``topk_ids_flat`` hits into fixed ``block_m`` slot tiles on GPU."""
    device = topk_ids_flat.device
    num_pairs = topk_ids_flat.shape[0]
    max_tiles = max_bucket_tiles(num_pairs, num_slots, block_m)
    block_p = triton.next_power_of_2(max(16, num_pairs))
    num_experts = expert_to_slot.shape[0] if expert_to_slot is not None else num_slots
    tile_slots = torch.empty((max_tiles,), device=device, dtype=torch.int32)
    tile_pair_ids = torch.empty((max_tiles, block_m), device=device, dtype=torch.int32)
    fence_opts = amd_compiler_workarounds.lds_only_fence_options(
        AcceleratorTarget.from_device(device)
    )
    with device_context(device):
        moe_bucket_tokens_kernel[(1,)](
            topk_ids_flat, expert_to_slot, tile_slots, tile_pair_ids, num_experts, num_slots,
            num_pairs, max_tiles, block_p=block_p, block_m=block_m,
            has_slot_map=expert_to_slot is not None, use_pdl=use_pdl,
            num_warps=select_bucket_num_warps(block_p), **fence_opts,
        )  # fmt: skip
    return tile_slots, tile_pair_ids, max_tiles


def launch_activate(
    mid: torch.Tensor,
    act: torch.Tensor,
    compact_to_pair: torch.Tensor,
    *,
    intermediate_size: int,
    num_pairs: int,
    activation: Activation,
    target: AcceleratorTarget,
    max_grid_x: int,
    block_size: int = ACTIVATE_BLOCK_SIZE,
) -> None:
    """Launch unquantized MoE activation kernel over compacted prefill rows."""
    grid = moe_2d_tile_grid(
        triton.cdiv(intermediate_size, block_size),
        num_pairs,
        max_grid_x=max_grid_x,
    )
    const = activate_constexprs(activation, target.backend, block_size)
    with device_context(mid.device):
        moe_activate_kernel[grid](
            mid, act, compact_to_pair, intermediate_size, num_pairs, activation._gate_bound_value,
            activation._up_bound_value, activation._gate_alpha_value, activation._up_bias_value,
            activation._input_softcap_value, **const, num_warps=ACTIVATE_NUM_WARPS,
            **amd_compiler_workarounds.lds_only_fence_options(target),
        )  # fmt: skip


def launch_weighted_reduce(  # noqa: PLR0913 - launches weighted expert output reducer
    down_partial: torch.Tensor,
    input_scale: torch.Tensor | None,
    weight_scale: torch.Tensor | None,
    routing_ids: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    topk_weights_flat: torch.Tensor,
    out_chunk: torch.Tensor,
    *,
    hidden_size: int,
    num_experts: int,
    num_slots: int,
    num_pairs: int,
    top_k: int,
    split_k: int,
    is_int8: bool,
    has_slot_map: bool,
    accumulate: bool,
    max_grid_x: int,
    num_warps: int = 4,
    use_compact_map: bool = False,
    use_pdl: bool = False,
) -> None:
    """Launch deterministic router-weighted MoE ``down_proj`` reduction kernel."""
    const, opts, _nw = weighted_reduce_opts(
        top_k,
        split_k,
        is_int8,
        has_slot_map,
        accumulate,
        num_warps,
        use_compact_map,
        use_pdl,
        target=AcceleratorTarget.from_device(down_partial.device),
    )
    n_tiles = triton.cdiv(hidden_size, WEIGHTED_REDUCE_BLOCK_N)
    grid = (
        moe_2d_tile_grid(n_tiles, out_chunk.shape[0], max_grid_x=max_grid_x)
        if use_compact_map
        else (n_tiles, out_chunk.shape[0])
    )
    with device_context(down_partial.device):
        moe_m1_weighted_reduce_kernel[grid](
            down_partial, input_scale, weight_scale, routing_ids, topk_weights_flat,
            expert_to_slot, out_chunk, hidden_size, out_chunk.stride(0),
            0 if weight_scale is None else weight_scale.stride(0), num_experts, num_slots,
            num_pairs, top_k, split_k, **const, **opts,
        )  # fmt: skip


def launch_unquantized_grouped_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    buckets: PrefillBucketOperands,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    schedule: UnquantizedPrefillPlan,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    """Launch grouped unquantized FP16/BF16/FP32 MoE GEMM over slot-compacted tiles."""
    grid = (buckets.max_tiles * triton.cdiv(out_features, schedule.block_n),)
    const, opts = unquantized_grouped_gemm_opts(
        schedule,
        out_features,
        in_features,
        x.dtype is torch.float32,
        gather_free,
        target=AcceleratorTarget.from_device(x.device),
    )
    with device_context(x.device):
        moe_unquantized_grouped_gemm_kernel[grid](
            x, w, buckets.tile_slots, buckets.tile_m_start, buckets.tile_m_len,
            buckets.compact_to_pair if gather_free else None, output, buckets.max_tiles,
            out_features, in_features, w.stride(0), x.shape[0], top_k, **const, **opts,
        )  # fmt: skip


def launch_int8_activate_quant(  # noqa: PLR0913 - launches ConvRot INT8 activate+quant kernel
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
    activation: Activation | None,
    has_slot_map: bool,
    use_compact_map: bool,
    target: AcceleratorTarget,
    plan: Int8ActivatePlan,
) -> None:
    """Launch ConvRot INT8 MoE activation + rotation + quantization kernel(s)."""
    num_pairs = mid.shape[0]
    if num_pairs == 0:
        return
    const = int8_activate_quant_constexprs(
        plan, group_size, activation, has_slot_map, use_compact_map, target.backend
    )
    act_kw = activation_kernel_kwargs(activation)
    if plan.split_i:
        num_tiles = triton.cdiv(intermediate_size, plan.block_k)
        rot_buf: torch.Tensor | None = torch.empty(
            (num_pairs, intermediate_size), device=mid.device, dtype=torch.float32
        )
        partial_amax: torch.Tensor | None = torch.empty(
            (num_pairs, num_tiles), device=mid.device, dtype=torch.float32
        )
        grid: tuple[int | torch.SymInt, ...] = (num_pairs, num_tiles)
        q_arg: torch.Tensor | None = None
    else:
        num_tiles, rot_buf, partial_amax, grid, q_arg = 1, None, None, (plan.grid_x,), q_out
    with device_context(mid.device):
        moe_int8_activate_quant_kernel[grid](
            mid, routing_ids, expert_to_slot, q_arg, scale_out, rot_buf, partial_amax,
            intermediate_size, num_experts, num_slots, num_pairs, num_tiles,
            act_kw["gate_bound"], act_kw["up_bound"], act_kw["gate_alpha"],
            act_kw["up_bias"], act_kw["input_softcap"], **const,
            num_warps=plan.num_warps, **plan.fence_opts,
        )  # fmt: skip
        if plan.split_i:
            moe_int8_quantize_split_kernel[(num_pairs, num_tiles)](
                rot_buf, partial_amax, q_out, scale_out, intermediate_size, num_pairs, num_tiles,
                block_k=plan.block_k, reduce_block=INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
                accelerator_backend=target.backend, num_warps=plan.num_warps, **plan.fence_opts,
            )  # fmt: skip


def launch_int8_grouped_gemm(  # noqa: PLR0913 - launches grouped INT8 MoE GEMM
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    buckets: PrefillBucketOperands,
    in_scale: torch.Tensor,
    w_scale: torch.Tensor,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    schedule: Int8PrefillPlan,
    compiler_options: Mapping[str, object],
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
    """Launch grouped ConvRot INT8 W8A8 MoE GEMM over slot-compacted tiles."""
    grid = (
        buckets.max_tiles * triton.cdiv(n_rows if slot_window else out_features, schedule.block_n),
    )
    const, opts = int8_grouped_gemm_opts(
        schedule, aligned_nk, accumulator_seed, slot_window, gather_free, compiler_options
    )
    with device_context(x_q.device):
        moe_int8_grouped_gemm_kernel[grid](
            x_q, w_q, buckets.tile_slots, buckets.tile_m_start, buckets.tile_m_len,
            buckets.compact_to_pair if gather_free else None, in_scale, w_scale, output,
            buckets.max_tiles, out_features, in_features, w_q.stride(0), w_scale.stride(0),
            x_q.shape[0], top_k, slot_start=slot_start, slot_end=slot_end, n_start=n_start,
            n_rows=n_rows, **const, **opts,
        )  # fmt: skip


def _prepare_gemv_u32_args(
    x_q: torch.Tensor, w_q: torch.Tensor, in_features: int
) -> tuple[torch.Tensor, int, int, int]:
    w_slot_stride = w_q.stride(0)
    vec_u32 = resolve_int8_vec_u32(in_features, w_q.data_ptr(), w_slot_stride)
    if x_q.data_ptr() % (4 * vec_u32) != 0:
        x_q = x_q.clone()
    return (
        x_q.contiguous().view(torch.uint32),
        vec_u32,
        (in_features // 4) // vec_u32,
        (w_slot_stride // 4) // vec_u32,
    )


def launch_int8_gemv(  # noqa: PLR0913 - launches shared Gluon INT8 GEMV
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    routing: ChunkRoutingOperands,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    num_slots: int,
    split_k: int,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    target: AcceleratorTarget,
    max_grid_x: int,
    schedule: Int8GemvTilePlan,
    pdl_wait: bool = False,
    pdl_launch_dependents: bool = False,
) -> None:
    """Launch shared zero-SMEM Gluon ConvRot INT8 MoE GEMV."""
    if out_features <= 0 or in_features <= 0:
        return
    if batched:
        assert routing.tile_slots is not None
        assert routing.tile_pair_ids is not None
        grid_tiles = routing.tile_slots.shape[0]
    else:
        grid_tiles = routing.num_pairs
    if grid_tiles <= 0:
        return
    x_u32, vec_u32, k_vec, w_stride = _prepare_gemv_u32_args(x_q, w_q, in_features)
    n_tiles = triton.cdiv(out_features, schedule.warps_n)
    grid = moe_2d_tile_grid(
        n_tiles,
        grid_tiles,
        max_grid_x=max_grid_x,
        split_k=split_k,
    )
    const = _int8_gemv_const(
        schedule,
        vec_u32,
        batched,
        routing.has_slot_map,
        per_expert_input,
        is_splitk,
        target.backend,
        pdl_wait,
        pdl_launch_dependents,
    )
    launch_opts: dict[str, object] = {
        **amd_compiler_workarounds.lds_only_fence_options(target),
        **({"launch_pdl": True} if pdl_wait else {}),
    }
    dev = x_q.device
    with device_context(dev):
        partial, done_cnt = alloc_fused_splitk_scratch(
            dev,
            enabled=(not per_expert_input) and is_splitk,
            split_k=split_k,
            num_pairs=routing.num_pairs,
            out_features=out_features,
            num_tiles=n_tiles * grid_tiles,
        )
        moe_int8_gemv_kernel[grid](
            x_u32, x_scale.reshape(-1), w_q, w_scale,
            None if batched else routing.topk_ids_flat,
            None if batched else routing.expert_to_slot,
            routing.tile_slots, routing.tile_pair_ids, output, partial, done_cnt, out_features,
            k_vec, w_stride, w_scale.stride(0), routing.num_experts, num_slots, routing.num_pairs,
            routing.top_k, grid_tiles, split_k, **const, num_warps=schedule.warps_n, **launch_opts,
        )  # fmt: skip


def launch_int8_down_fused(  # noqa: PLR0913 - launches fused INT8 down_proj + reduce
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    routing: ChunkRoutingOperands,
    topk_weights_flat: torch.Tensor,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    num_slots: int,
    accumulate: bool,
    target: AcceleratorTarget,
    schedule: Int8GemvTilePlan,
    pdl_wait: bool = False,
) -> None:
    """Launch shared fused sparse-decode Gluon ConvRot INT8 ``down_proj`` + weighted reduce."""
    if out_features <= 0 or in_features <= 0 or output.shape[0] <= 0:
        return
    x_u32, vec_u32, k_vec, w_stride = _prepare_gemv_u32_args(x_q, w_q, in_features)
    grid = (triton.cdiv(out_features, schedule.warps_n * schedule.rows_per_warp), output.shape[0])
    const = _int8_down_fused_const(
        schedule, vec_u32, routing.has_slot_map, accumulate, target.backend, pdl_wait
    )
    launch_opts: dict[str, object] = {
        **amd_compiler_workarounds.lds_only_fence_options(target),
        **({"launch_pdl": True} if pdl_wait else {}),
    }
    with device_context(x_q.device):
        moe_int8_down_fused_kernel[grid](
            x_u32, x_scale.reshape(-1), w_q, w_scale, routing.topk_ids_flat, topk_weights_flat,
            routing.expert_to_slot, output, out_features, output.stride(0), k_vec, w_stride,
            w_scale.stride(0), routing.num_experts, num_slots, routing.top_k,
            **const, num_warps=schedule.warps_n, **launch_opts,
        )  # fmt: skip


def compile_int8_gemv(
    target: GPUTarget,
    *,
    schedule: Int8GemvTilePlan,
    in_features: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    use_pdl: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the shared Gluon ConvRot INT8 MoE GEMV kernel offline."""
    pdl_wait = use_pdl and (per_expert_input or batched)
    const = _int8_gemv_const(
        schedule,
        resolve_int8_vec_u32(in_features),
        batched,
        has_slot_map,
        per_expert_input,
        is_splitk,
        target.backend,
        pdl_wait=pdl_wait,
        pdl_launch_dependents=use_pdl,
    )
    fuse_splitk = (not per_expert_input) and is_splitk
    opts: dict[str, object] = {
        **amd_compiler_workarounds.lds_only_fence_options(
            AcceleratorTarget.from_compiler_target(target)
        ),
        **({"launch_pdl": True} if pdl_wait else {}),
    }
    return compile_gluon(
        moe_int8_gemv_kernel,
        target,
        constexprs=const,
        overrides={
            "topk_ids_ptr": opt_ptr(not batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not batched and has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(batched, "*i32"),
            "output_ptr": "*i32" if per_expert_input else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
            "partial_ptr": opt_ptr(fuse_splitk, "*i32"),
            "done_cnt_ptr": opt_ptr(fuse_splitk, "*i32"),
        },
        options=opts or None,
        num_warps=schedule.warps_n,
        compile_fn=compile_fn,
    )


def compile_int8_down_fused(
    target: GPUTarget,
    *,
    schedule: Int8GemvTilePlan,
    in_features: int,
    logical_dtype: torch.dtype,
    has_slot_map: bool,
    accumulate: bool,
    use_pdl: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile shared fused sparse-decode Gluon ConvRot INT8 ``down_proj`` + reduce offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    const = _int8_down_fused_const(
        schedule,
        resolve_int8_vec_u32(in_features),
        has_slot_map,
        accumulate,
        target.backend,
        pdl_wait=use_pdl,
    )
    opts: dict[str, object] = {
        **amd_compiler_workarounds.lds_only_fence_options(
            AcceleratorTarget.from_compiler_target(target)
        ),
        **({"launch_pdl": True} if use_pdl else {}),
    }
    return compile_gluon(
        moe_int8_down_fused_kernel,
        target,
        constexprs=const,
        overrides={
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": out_ty,
            "out_row_stride": "i64",
        },
        options=opts or None,
        num_warps=schedule.warps_n,
        compile_fn=compile_fn,
    )


__all__ = [
    "activate_constexprs",
    "alloc_fused_splitk_scratch",
    "build_kernel_source",
    "compile_gluon",
    "compile_int8_down_fused",
    "compile_int8_gemv",
    "int8_activate_quant_constexprs",
    "int8_grouped_gemm_opts",
    "int8_prefill_compiler_options",
    "launch_activate",
    "launch_int8_activate_quant",
    "launch_int8_down_fused",
    "launch_int8_gemv",
    "launch_int8_grouped_gemm",
    "launch_moe_bucket",
    "launch_moe_prefill_bucket",
    "launch_unquantized_grouped_gemm",
    "launch_weighted_reduce",
    "opt_ptr",
    "resolve_int8_activate_plan",
    "unquantized_grouped_gemm_opts",
    "weighted_reduce_opts",
]

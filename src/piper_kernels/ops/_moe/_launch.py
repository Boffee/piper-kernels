"""Shared host launchers and offline ASTSource compiler helpers for MoE kernels."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon import GluonASTSource

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot import triton as convrot_backend

from ._tuning import Int8PrefillConfig
from .contracts import (
    ACTIVATE_BLOCK_SIZE,
    BATCH_BLOCK_M,
    INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
    PREFILL_BUCKET_BLOCK_P,
    PREFILL_BUCKET_SCAN_BLOCK_S,
    PREFILL_GROUP_M,
    SPLITK_REDUCE_BLOCK_N,
    WEIGHTED_REDUCE_BLOCK_N,
    ChunkRoutingOperands,
    Int8ActivatePlan,
    Int8GemvTilePlan,
    PrefillBucketOperands,
    UnquantizedPrefillPlan,
    max_bucket_tiles,
    moe_2d_tile_grid,
    resolve_int8_vec_u32,
    select_bucket_num_warps,
    select_int8_activate_schedule,
    select_weighted_reduce_num_warps,
    select_weighted_reduce_vec_k,
    use_int8_activate_split,
)
from .kernels import (
    int8_moe_activate_quant_kernel,
    int8_moe_down_fused_kernel,
    int8_moe_gemv_kernel,
    int8_moe_grouped_gemm_kernel,
    int8_moe_quantize_split_kernel,
    moe_activate_kernel,
    moe_bucket_tokens_kernel,
    moe_m1_weighted_reduce_kernel,
    moe_prefill_bucket_count_kernel,
    moe_prefill_bucket_scan_kernel,
    moe_prefill_bucket_scatter_kernel,
    moe_splitk_reduce_kernel,
    unquantized_moe_grouped_gemm_kernel,
)


class _JitKernel(Protocol):
    arg_names: list[str]


_EXACT_ARG_TYPES: dict[str, str] = {
    "a_ptr": "*i8",
    "bitstreams_bytes": "i64",
    "gate_alpha": "fp32",
    "gate_bound": "fp32",
    "row_offsets_stride": "i64",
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


def opt_ptr(flag: bool, ty: str) -> str | None:
    """Return pointer type ``ty`` when ``flag`` is True, else ``None`` (constexpr null)."""
    return ty if flag else None


def build_kernel_source(
    kernel: _JitKernel,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    div16_ints: Sequence[str] = (),
    align_ptrs: bool = False,
    is_gluon: bool = False,
) -> ASTSource:
    """Build a Triton or Gluon AST source with canonical pointer and scalar defaults."""
    resolved_constexprs = dict(constexprs)
    ov = overrides or {}
    sig: dict[str, str] = {}
    for name in kernel.arg_names:
        if name in resolved_constexprs:
            continue
        if name in ov:
            ty = ov[name]
            if ty is None:
                resolved_constexprs[name] = None
            else:
                sig[name] = ty
        else:
            sig[name] = _default_arg_type(name)
    attrs: dict[tuple[int, ...], list[list[object]]] | None = None
    if align_ptrs or div16_ints:
        aligned = [name for name, ty in sig.items() if ty.startswith("*")] if align_ptrs else []
        aligned.extend(div16_ints)
        attrs = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned}
    source_cls = GluonASTSource if is_gluon else ASTSource
    return source_cls(kernel, sig, constexprs=resolved_constexprs, attrs=attrs)


def compile_gluon(
    kernel: _JitKernel,
    target: GPUTarget,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    options: Mapping[str, object] | None = None,
    num_warps: int = 4,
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
    merged_opts: dict[str, object] = {"num_warps": num_warps, **(options or {})}
    return compile_fn(src, target, merged_opts)


def int8_prefill_compiler_options(schedule: Int8PrefillConfig) -> dict[str, object]:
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


def resolve_int8_activate_plan(
    target: AcceleratorTarget,
    *,
    intermediate_size: int,
    num_pairs: int,
    group_size: int,
    use_compact_map: bool,
    prefill_narrow_warps: int,
    allow_pdl: bool,
    lds_only_fences: bool,
) -> Int8ActivatePlan:
    """Return shared runtime/offline launch options for ``int8_moe_activate_quant_kernel``."""
    single_tile, block_k, num_warps = select_int8_activate_schedule(
        intermediate_size,
        use_compact_map=use_compact_map,
        prefill_narrow_warps=prefill_narrow_warps,
    )
    split_i = use_int8_activate_split(num_pairs, intermediate_size)
    use_warp32, num_warps, grid_x, warp32_opts = (
        convrot_backend.warp32_launch_config(
            target, num_pairs, block_k, group_size, default_num_warps=num_warps
        )
        if group_size > 0
        else (False, num_warps, num_pairs, {})
    )
    use_pdl = allow_pdl and (not use_compact_map) and (not split_i)
    fence_opts = (
        warp32_opts
        if warp32_opts
        else amd_compiler_workarounds.lds_only_fence_options(lds_only_fences)
    )
    if use_pdl:
        fence_opts = {**fence_opts, "launch_pdl": True}
    return Int8ActivatePlan(
        single_tile=single_tile,
        block_k=block_k,
        num_warps=num_warps,
        grid_x=grid_x,
        split_i=split_i,
        use_warp32=use_warp32,
        use_pdl=use_pdl,
        fence_opts=fence_opts,
    )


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

    with device_context(device):
        moe_prefill_bucket_count_kernel[grid](
            topk_ids_flat,
            expert_to_slot,
            slot_counts,
            pair_slots,
            pair_pos,
            num_experts,
            num_slots,
            num_pairs,
            block_p=PREFILL_BUCKET_BLOCK_P,
            has_slot_map=has_slot_map,
            num_warps=4,
        )
        moe_prefill_bucket_scan_kernel[(1,)](
            slot_counts,
            slot_offsets,
            slot_tile_base,
            tile_slots,
            compact_to_pair,
            num_slots,
            max_tiles,
            num_pairs,
            block_s=PREFILL_BUCKET_SCAN_BLOCK_S,
            block_m=block_m,
            num_warps=4,
        )
        moe_prefill_bucket_scatter_kernel[grid](
            pair_slots,
            pair_pos,
            slot_counts,
            slot_offsets,
            slot_tile_base,
            compact_to_pair,
            pair_to_compact,
            tile_slots,
            tile_m_start,
            tile_m_len,
            num_pairs,
            block_p=PREFILL_BUCKET_BLOCK_P,
            block_m=block_m,
            num_warps=4,
        )
    return PrefillBucketOperands(
        tile_slots=tile_slots,
        tile_m_start=tile_m_start,
        tile_m_len=tile_m_len,
        compact_to_pair=compact_to_pair,
        pair_to_compact=pair_to_compact,
        max_tiles=max_tiles,
        slot_counts=slot_counts,
    )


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
    num_warps = select_bucket_num_warps(block_p)
    has_slot_map = expert_to_slot is not None
    num_experts = expert_to_slot.shape[0] if expert_to_slot is not None else num_slots
    tile_slots = torch.empty((max_tiles,), device=device, dtype=torch.int32)
    tile_pair_ids = torch.empty((max_tiles, block_m), device=device, dtype=torch.int32)
    with device_context(device):
        moe_bucket_tokens_kernel[(1,)](
            topk_ids_flat,
            expert_to_slot,
            tile_slots,
            tile_pair_ids,
            num_experts,
            num_slots,
            num_pairs,
            max_tiles,
            block_p=block_p,
            block_m=block_m,
            has_slot_map=has_slot_map,
            use_pdl=use_pdl,
            num_warps=num_warps,
        )
    return tile_slots, tile_pair_ids, max_tiles


def launch_activate(
    mid: torch.Tensor,
    act: torch.Tensor,
    compact_to_pair: torch.Tensor,
    *,
    intermediate_size: int,
    num_pairs: int,
    activation: ActivationSpec,
    target: AcceleratorTarget,
    block_size: int = ACTIVATE_BLOCK_SIZE,
) -> None:
    """Launch unquantized MoE activation kernel over compacted prefill rows."""
    activate_grid = moe_2d_tile_grid(
        triton.cdiv(intermediate_size, block_size),
        num_pairs,
        num_warps=4,
        is_amd_hip=target.is_amd_hip,
    )
    with device_context(mid.device):
        moe_activate_kernel[activate_grid](
            mid,
            act,
            compact_to_pair,
            intermediate_size,
            num_pairs,
            activation.gate_bound_value,
            activation.up_bound_value,
            activation.gate_alpha_value,
            activation.up_bias_value,
            block_size=block_size,
            activation_fn=activation.activation_fn,
            up_first=activation.up_first,
            accelerator_backend=target.backend,
            is_clamped=activation.is_clamped,
            has_affine=activation.has_affine,
            num_warps=4,
        )


def launch_splitk_reduce(
    partial: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor | None,
    routing: ChunkRoutingOperands,
    output: torch.Tensor,
    *,
    gate_up_out: int,
    num_slots: int,
    split_k: int,
    is_amd_hip: bool,
) -> None:
    """Launch deterministic Split-K INT32 up-projection reduction kernel."""
    block_n = SPLITK_REDUCE_BLOCK_N
    reduce_grid = moe_2d_tile_grid(
        triton.cdiv(gate_up_out, block_n),
        routing.num_pairs,
        num_warps=4,
        is_amd_hip=is_amd_hip,
    )
    with device_context(partial.device):
        moe_splitk_reduce_kernel[reduce_grid](
            partial,
            input_scale,
            weight_scale,
            routing.topk_ids_flat,
            routing.expert_to_slot,
            output,
            gate_up_out,
            0 if weight_scale is None else weight_scale.stride(0),
            routing.num_experts,
            num_slots,
            routing.num_pairs,
            routing.top_k,
            split_k,
            block_n=block_n,
            has_slot_map=routing.has_slot_map,
            num_warps=4,
        )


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
    is_amd_hip: bool,
    prefill_warps: int = 4,
    use_compact_map: bool = False,
    use_pdl: bool = False,
) -> None:
    """Launch deterministic router-weighted MoE ``down_proj`` reduction kernel."""
    vec_k_block = select_weighted_reduce_vec_k(top_k)
    num_warps = select_weighted_reduce_num_warps(
        use_compact_map=use_compact_map,
        prefill_warps=prefill_warps,
    )
    n_tiles = triton.cdiv(hidden_size, WEIGHTED_REDUCE_BLOCK_N)
    reduce_grid = (
        moe_2d_tile_grid(
            n_tiles,
            out_chunk.shape[0],
            num_warps=num_warps,
            is_amd_hip=is_amd_hip,
        )
        if use_compact_map
        else (n_tiles, out_chunk.shape[0])
    )
    launch_opts: dict[str, object] = {"num_warps": num_warps}
    if use_pdl:
        launch_opts["launch_pdl"] = True
    with device_context(down_partial.device):
        moe_m1_weighted_reduce_kernel[reduce_grid](
            down_partial,
            input_scale,
            weight_scale,
            routing_ids,
            topk_weights_flat,
            expert_to_slot,
            out_chunk,
            hidden_size,
            out_chunk.stride(0),
            0 if weight_scale is None else weight_scale.stride(0),
            num_experts,
            num_slots,
            num_pairs,
            top_k,
            split_k,
            block_n=WEIGHTED_REDUCE_BLOCK_N,
            is_int8=is_int8,
            has_slot_map=has_slot_map,
            accumulate=accumulate,
            use_compact_map=use_compact_map,
            vec_k_block=vec_k_block,
            is_splitk=split_k > 1,
            use_pdl=use_pdl,
            **launch_opts,
        )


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
    is_fp32 = x.dtype is torch.float32
    grid = (buckets.max_tiles * triton.cdiv(out_features, schedule.block_n),)
    with device_context(x.device):
        unquantized_moe_grouped_gemm_kernel[grid](
            x,
            w,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            buckets.compact_to_pair if gather_free else None,
            output,
            buckets.max_tiles,
            out_features,
            in_features,
            w.stride(0),
            x.shape[0],
            top_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            group_m=PREFILL_GROUP_M,
            aligned_nk=(
                out_features % schedule.block_n == 0 and in_features % schedule.block_k == 0
            ),
            use_ieee=is_fp32,
            gather_free=gather_free,
            num_stages=schedule.num_stages,
            num_warps=schedule.num_warps,
        )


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
    activation: ActivationSpec,
    has_slot_map: bool,
    use_compact_map: bool,
    target: AcceleratorTarget,
    plan: Int8ActivatePlan,
) -> None:
    """Launch ConvRot INT8 MoE activation + rotation + quantization kernel(s)."""
    num_pairs = mid.shape[0]
    if num_pairs == 0:
        return
    with device_context(mid.device):
        if plan.split_i:
            num_tiles = triton.cdiv(intermediate_size, plan.block_k)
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
                block_k=plan.block_k,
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
                use_warp32=plan.use_warp32,
                num_warps=plan.num_warps,
                **plan.fence_opts,
            )
            int8_moe_quantize_split_kernel[(num_pairs, num_tiles)](
                rot_buf,
                partial_amax,
                q_out,
                scale_out,
                intermediate_size,
                num_pairs,
                num_tiles,
                block_k=plan.block_k,
                reduce_block=INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
                accelerator_backend=target.backend,
                num_warps=plan.num_warps,
                **plan.fence_opts,
            )
            return

        int8_moe_activate_quant_kernel[(plan.grid_x,)](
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
            block_k=plan.block_k,
            group_size=group_size,
            single_tile=plan.single_tile,
            split_i=False,
            activation_fn=activation.activation_fn,
            up_first=activation.up_first,
            has_slot_map=has_slot_map,
            use_compact_map=use_compact_map,
            accelerator_backend=target.backend,
            is_clamped=activation.is_clamped,
            has_affine=activation.has_affine,
            use_warp32=plan.use_warp32,
            use_pdl=plan.use_pdl,
            num_warps=plan.num_warps,
            **plan.fence_opts,
        )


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
    schedule: Int8PrefillConfig,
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
            group_m=PREFILL_GROUP_M,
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
    is_amd_hip: bool,
    schedule: Int8GemvTilePlan,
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

    x_u32, vec_u32, k_vec, w_slot_stride_vec = _prepare_gemv_u32_args(x_q, w_q, in_features)
    grid = moe_2d_tile_grid(
        triton.cdiv(out_features, schedule.warps_n),
        grid_tiles,
        num_warps=schedule.warps_n,
        is_amd_hip=is_amd_hip,
        split_k=split_k,
    )
    with device_context(x_q.device):
        int8_moe_gemv_kernel[grid](
            x_u32, x_scale.reshape(-1), w_q, w_scale,
            None if batched else routing.topk_ids_flat,
            None if batched else routing.expert_to_slot,
            routing.tile_slots, routing.tile_pair_ids, output,
            out_features, k_vec, w_slot_stride_vec, w_scale.stride(0),
            routing.num_experts, num_slots, routing.num_pairs, routing.top_k, grid_tiles, split_k,
            block_m=schedule.block_m, warps_n=schedule.warps_n, vec_u32=vec_u32,
            batched=batched, has_slot_map=False if batched else routing.has_slot_map,
            per_expert_input=per_expert_input, is_splitk=is_splitk, is_amd_hip=is_amd_hip,
            num_warps=schedule.warps_n,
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
    is_amd_hip: bool,
    schedule: Int8GemvTilePlan,
) -> None:
    """Launch shared fused sparse-decode Gluon ConvRot INT8 ``down_proj`` + weighted reduce."""
    if out_features <= 0 or in_features <= 0 or output.shape[0] <= 0:
        return
    x_u32, vec_u32, k_vec, w_slot_stride_vec = _prepare_gemv_u32_args(x_q, w_q, in_features)
    grid = (triton.cdiv(out_features, schedule.warps_n * schedule.rows_per_warp), output.shape[0])
    with device_context(x_q.device):
        int8_moe_down_fused_kernel[grid](
            x_u32, x_scale.reshape(-1), w_q, w_scale,
            routing.topk_ids_flat, topk_weights_flat, routing.expert_to_slot, output,
            out_features, output.stride(0), k_vec, w_slot_stride_vec, w_scale.stride(0),
            routing.num_experts, num_slots, routing.top_k,
            warps_n=schedule.warps_n, rows_per_warp=schedule.rows_per_warp, vec_u32=vec_u32,
            has_slot_map=routing.has_slot_map, accumulate=accumulate, is_amd_hip=is_amd_hip,
            num_warps=schedule.warps_n,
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
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the shared Gluon ConvRot INT8 MoE GEMV kernel offline."""
    return compile_gluon(
        int8_moe_gemv_kernel,
        target,
        constexprs={
            "block_m": schedule.block_m,
            "warps_n": schedule.warps_n,
            "vec_u32": resolve_int8_vec_u32(in_features),
            "batched": batched,
            "has_slot_map": False if batched else has_slot_map,
            "per_expert_input": per_expert_input,
            "is_splitk": is_splitk,
            "is_amd_hip": target.backend == "hip",
        },
        overrides={
            "topk_ids_ptr": opt_ptr(not batched, "*i64"),
            "expert_to_slot_ptr": opt_ptr(not batched and has_slot_map, "*i64"),
            "tile_slots_ptr": opt_ptr(batched, "*i32"),
            "tile_pair_ids_ptr": opt_ptr(batched, "*i32"),
            "output_ptr": "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[logical_dtype],
        },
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
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile shared fused sparse-decode Gluon ConvRot INT8 ``down_proj`` + reduce offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[logical_dtype]
    return compile_gluon(
        int8_moe_down_fused_kernel,
        target,
        constexprs={
            "warps_n": schedule.warps_n,
            "rows_per_warp": schedule.rows_per_warp,
            "vec_u32": resolve_int8_vec_u32(in_features),
            "has_slot_map": has_slot_map,
            "accumulate": accumulate,
            "is_amd_hip": target.backend == "hip",
        },
        overrides={
            "topk_weights_ptr": out_ty,
            "expert_to_slot_ptr": opt_ptr(has_slot_map, "*i64"),
            "output_ptr": out_ty,
            "out_row_stride": "i64",
        },
        num_warps=schedule.warps_n,
        compile_fn=compile_fn,
    )


__all__ = [
    "build_kernel_source",
    "compile_gluon",
    "compile_int8_down_fused",
    "compile_int8_gemv",
    "int8_prefill_compiler_options",
    "launch_activate",
    "launch_int8_activate_quant",
    "launch_int8_down_fused",
    "launch_int8_gemv",
    "launch_int8_grouped_gemm",
    "launch_moe_bucket",
    "launch_moe_prefill_bucket",
    "launch_splitk_reduce",
    "launch_unquantized_grouped_gemm",
    "launch_weighted_reduce",
    "opt_ptr",
    "resolve_int8_activate_plan",
]

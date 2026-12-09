"""Offline Triton kernel compilation helpers for quantized MoE operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    rdna4_int8_accumulator_seed,
)
from piper_kernels.weights.trellis._layout import validate_block_size
from piper_kernels.weights.trellis._triton import _decode_stream_flags, decode_slots_int8_kernel

from . import (
    _int8_gemv_gluon,
    _int8_triton,
    _ops,
    _policy,
    _routing_triton,
    _schedule,
    _unquantized_triton,
)
from ._gluon_common import _JitKernel, build_kernel_source
from ._gluon_common import opt_ptr as _opt_ptr
from .reference import validate_moe_activation


@dataclass(frozen=True, slots=True)
class _CompileConfig:
    target: GPUTarget
    accel: AcceleratorTarget
    weight_format: str
    logical_dtype: torch.dtype
    out_ty: str
    rows: int
    top_k: int
    num_slots: int
    active_slots_hint: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    group_size: int
    activation: ActivationSpec
    has_slot_map: bool
    split_k: int
    accumulate: bool
    block_size: int
    compile_fn: TritonCompileFn

    @property
    def is_splitk(self) -> bool:
        return self.split_k > 1


def _compile_kernel(
    cfg: _CompileConfig,
    kernel: _JitKernel,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    options: Mapping[str, object] | None = None,
    div16_ints: Sequence[str] = (),
    align_ptrs: bool = False,
) -> triton.compiler.CompiledKernel:
    src = build_kernel_source(
        kernel,
        constexprs=constexprs,
        overrides=overrides,
        div16_ints=div16_ints,
        align_ptrs=align_ptrs,
    )
    return cfg.compile_fn(src, cfg.target, dict(options or {"num_warps": 4}))


def _activation_constexprs(
    cfg: _CompileConfig,
    *,
    active: bool = True,
    pre_activated: bool = False,
) -> dict[str, object]:
    act = ActivationSpec(activation_fn=None) if pre_activated else cfg.activation
    return {
        "group_size": cfg.group_size,
        "activation_fn": act.activation_fn if active else "gelu_tanh",
        "up_first": act.up_first if active else False,
        "accelerator_backend": cfg.accel.backend if active else "cuda",
        "is_clamped": act.is_clamped if active else False,
        "has_affine": act.has_affine if active else False,
    }


def _compile_reduce(
    cfg: _CompileConfig,
    *,
    weighted: bool,
    is_int8: bool,
    use_compact_map: bool = False,
    use_pdl: bool = False,
) -> triton.compiler.CompiledKernel:
    eff_int8 = False if use_compact_map else is_int8
    eff_slot_map = False if use_compact_map else cfg.has_slot_map
    if not weighted:
        return _compile_kernel(
            cfg,
            _routing_triton.moe_splitk_reduce_kernel,
            constexprs={
                "block_n": _schedule.SPLITK_REDUCE_BLOCK_N,
                "has_slot_map": cfg.has_slot_map,
            },
            overrides={
                "partial_ptr": "*i32",
                "input_scale_ptr": "*fp32",
                "weight_scale_ptr": "*fp32",
                "topk_ids_ptr": "*i64",
                "expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64"),
                "output_ptr": cfg.out_ty,
            },
        )
    eff_split_k = 1 if use_compact_map else cfg.split_k
    reduce_num_warps = _schedule.select_weighted_reduce_num_warps(
        use_compact_map=use_compact_map,
        is_amd_hip=cfg.accel.is_amd_hip,
    )
    opts: dict[str, object] = {"num_warps": reduce_num_warps}
    if use_pdl:
        opts["launch_pdl"] = True
    return _compile_kernel(
        cfg,
        _routing_triton.moe_m1_weighted_reduce_kernel,
        constexprs={
            "block_n": _schedule.WEIGHTED_REDUCE_BLOCK_N,
            "is_int8": eff_int8,
            "has_slot_map": eff_slot_map,
            "accumulate": cfg.accumulate,
            "use_compact_map": use_compact_map,
            "vec_k_block": _schedule.select_weighted_reduce_vec_k(cfg.top_k),
            "is_splitk": eff_split_k > 1,
            "use_pdl": use_pdl,
        },
        overrides={
            "partial_ptr": "*i32" if eff_int8 else "*fp32",
            "input_scale_ptr": _opt_ptr(eff_int8, "*fp32"),
            "weight_scale_ptr": _opt_ptr(eff_int8, "*fp32"),
            "topk_ids_ptr": "*i32" if use_compact_map else "*i64",
            "topk_weights_ptr": cfg.out_ty,
            "expert_to_slot_ptr": _opt_ptr(eff_slot_map, "*i64"),
            "output_ptr": cfg.out_ty,
        },
        options=opts,
    )


def _compile_activate(
    cfg: _CompileConfig,
    *,
    block_size: int = _schedule.ACTIVATE_BLOCK_SIZE,
) -> triton.compiler.CompiledKernel:
    act = cfg.activation
    return _compile_kernel(
        cfg,
        _routing_triton.moe_activate_kernel,
        constexprs={
            "block_size": block_size,
            "activation_fn": act.activation_fn,
            "up_first": act.up_first,
            "accelerator_backend": cfg.accel.backend,
            "is_clamped": act.is_clamped,
            "has_affine": act.has_affine,
        },
        overrides={
            "mid_ptr": "*fp32",
            "act_ptr": cfg.out_ty,
            "compact_to_pair_ptr": "*i32",
        },
    )


def _compile_int8_activate_quant(
    cfg: _CompileConfig,
    *,
    key: str,
    num_pairs: int,
    use_compact_map: bool,
    pre_activated: bool = False,
) -> dict[str, triton.compiler.CompiledKernel]:
    eff_slot_map = False if use_compact_map else cfg.has_slot_map
    act_cfg = _int8_triton.resolve_int8_activate_config(
        cfg.accel,
        intermediate_size=cfg.intermediate_size,
        num_pairs=num_pairs,
        group_size=cfg.group_size,
        use_compact_map=use_compact_map,
    )
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        key: _compile_kernel(
            cfg,
            _int8_triton.int8_moe_activate_quant_kernel,
            constexprs={
                "block_k": act_cfg.block_k,
                "single_tile": False if act_cfg.split_i else act_cfg.single_tile,
                "split_i": act_cfg.split_i,
                **_activation_constexprs(cfg, pre_activated=pre_activated),
                "has_slot_map": eff_slot_map,
                "use_compact_map": use_compact_map,
                "use_warp32": act_cfg.use_warp32,
                "use_pdl": act_cfg.use_pdl,
            },
            overrides={
                "mid_ptr": "*fp32" if pre_activated else cfg.out_ty,
                "routing_ids_ptr": "*i32" if use_compact_map else "*i64",
                "expert_to_slot_ptr": _opt_ptr(eff_slot_map, "*i64"),
                "q_out_ptr": _opt_ptr(not act_cfg.split_i, "*i8"),
                "rot_out_ptr": _opt_ptr(act_cfg.split_i, "*fp32"),
                "partial_amax_ptr": _opt_ptr(act_cfg.split_i, "*fp32"),
            },
            options={"num_warps": act_cfg.num_warps, **act_cfg.fence_opts},
            align_ptrs=True,
        )
    }
    if act_cfg.split_i:
        compiled[f"{key}_split"] = _compile_kernel(
            cfg,
            _int8_triton.int8_moe_quantize_split_kernel,
            constexprs={
                "block_k": act_cfg.block_k,
                "reduce_block": _schedule.INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
                "accelerator_backend": cfg.accel.backend,
            },
            overrides={
                "rot_ptr": "*fp32",
                "partial_amax_ptr": "*fp32",
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
            },
            options={"num_warps": act_cfg.num_warps, **act_cfg.fence_opts},
        )
    return compiled


def _compile_prefill_utilities(
    cfg: _CompileConfig,
    *,
    block_m: int,
) -> dict[str, triton.compiler.CompiledKernel]:
    return {
        "bucket_count": _compile_kernel(
            cfg,
            _routing_triton.moe_prefill_bucket_count_kernel,
            constexprs={
                "block_p": _schedule.PREFILL_BUCKET_BLOCK_P,
                "has_slot_map": cfg.has_slot_map,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
        ),
        "bucket_scan": _compile_kernel(
            cfg,
            _routing_triton.moe_prefill_bucket_scan_kernel,
            constexprs={
                "block_s": _schedule.PREFILL_BUCKET_SCAN_BLOCK_S,
                "block_m": block_m,
            },
        ),
        "bucket_scatter": _compile_kernel(
            cfg,
            _routing_triton.moe_prefill_bucket_scatter_kernel,
            constexprs={"block_p": _schedule.PREFILL_BUCKET_BLOCK_P, "block_m": block_m},
        ),
        "weighted_reduce": _compile_reduce(cfg, weighted=True, is_int8=False, use_compact_map=True),
    }


def _compile_int8_prefill(
    cfg: _CompileConfig,
    chunk_rows: int,
    *,
    slot_window: bool = False,
) -> dict[str, triton.compiler.CompiledKernel]:
    sched = _policy.select_int8_prefill_schedule(
        cfg.accel,
        chunk_rows=chunk_rows,
        top_k=cfg.top_k,
        num_slots=cfg.num_slots,
        active_slots_hint=cfg.active_slots_hint,
    )
    opts: dict[str, object] = {
        "num_stages": sched.num_stages,
        "num_warps": sched.num_warps,
        **_int8_triton.int8_prefill_compiler_options(sched),
    }
    expected_tiles = _schedule.expected_bucket_tiles(
        chunk_rows * cfg.top_k,
        cfg.num_slots,
        cfg.active_slots_hint,
        block_m=sched.block_m,
        batched=True,
    )
    base_const: dict[str, object] = {
        "block_m": sched.block_m,
        "block_n": sched.block_n,
        "block_k": sched.block_k,
        "group_m": _schedule.PREFILL_GROUP_M,
        "slot_window": slot_window,
    }
    compiled = _compile_prefill_utilities(cfg, block_m=sched.block_m)
    compiled.update(
        _compile_int8_activate_quant(
            cfg,
            key="int8_activate_quant",
            num_pairs=chunk_rows * cfg.top_k,
            use_compact_map=True,
        )
    )
    for key, out_ty, out_f, in_f, gather_free in (
        ("int8_grouped_up", cfg.out_ty, cfg.gate_up_out, cfg.hidden_size, True),
        ("int8_grouped_down", "*fp32", cfg.hidden_size, cfg.intermediate_size, False),
    ):
        seed = rdna4_int8_accumulator_seed(
            cfg.accel, in_f, expected_tiles * triton.cdiv(out_f, sched.block_n)
        )
        div16_ints = tuple(
            name
            for name, dim in (
                ("out_features", out_f),
                ("in_features", in_f),
                ("weight_slot_stride", out_f * in_f),
                ("weight_scale_slot_stride", out_f),
            )
            if dim % 16 == 0
        )
        compiled[key] = _compile_kernel(
            cfg,
            _int8_triton.int8_moe_grouped_gemm_kernel,
            constexprs={
                **base_const,
                "aligned_nk": out_f % sched.block_n == 0 and in_f % sched.block_k == 0,
                "accumulator_seed": seed,
                "gather_free": gather_free,
            },
            overrides={
                "input_ptr": "*i8",
                "weight_ptr": "*i8",
                "compact_to_pair_ptr": _opt_ptr(gather_free, "*i32"),
                "output_ptr": out_ty,
            },
            options=opts,
            div16_ints=div16_ints,
            align_ptrs=True,
        )
    return compiled


def _compile_int8_gemv(
    cfg: _CompileConfig,
    *,
    chunk_rows: int,
    gemv_plan: _schedule.Int8GemvPlan,
) -> dict[str, triton.compiler.CompiledKernel]:
    up_sched, dn_sched = gemv_plan.up_schedule, gemv_plan.down_schedule
    batched = gemv_plan.batched
    num_pairs = chunk_rows * cfg.top_k
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "int8_gemv_up": _int8_gemv_gluon.compile_int8_gemv(
            cfg.target,
            schedule=up_sched,
            in_features=cfg.hidden_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=False,
            is_splitk=cfg.is_splitk,
            compile_fn=cfg.compile_fn,
        ),
    }
    if gemv_plan.use_fused_down and (not cfg.is_splitk):
        compiled["int8_gemv_down_fused"] = _int8_gemv_gluon.compile_int8_down_fused(
            cfg.target,
            schedule=dn_sched,
            in_features=cfg.intermediate_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            accumulate=cfg.accumulate,
            compile_fn=cfg.compile_fn,
        )
    else:
        compiled["int8_gemv_down"] = _int8_gemv_gluon.compile_int8_gemv(
            cfg.target,
            schedule=dn_sched,
            in_features=cfg.intermediate_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=True,
            is_splitk=True,
            compile_fn=cfg.compile_fn,
        )
    compiled.update(
        _compile_int8_activate_quant(
            cfg,
            key="int8_activate_quant",
            num_pairs=num_pairs,
            use_compact_map=False,
        )
    )
    compiled["weighted_reduce"] = _compile_reduce(cfg, weighted=True, is_int8=True)
    if cfg.is_splitk:
        compiled["int8_reduce"] = _compile_reduce(cfg, weighted=False, is_int8=True)
    if batched:
        block_p = triton.next_power_of_2(max(16, num_pairs))
        compiled["bucket"] = _compile_kernel(
            cfg,
            _routing_triton.moe_bucket_tokens_kernel,
            constexprs={
                "block_p": block_p,
                "block_m": up_sched.block_m,
                "has_slot_map": cfg.has_slot_map,
                "use_pdl": False,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
            options={"num_warps": _schedule.select_bucket_num_warps(block_p)},
        )
    return compiled


def _compile_trellis_prefill(
    cfg: _CompileConfig, chunk_rows: int
) -> dict[str, triton.compiler.CompiledKernel]:
    compiled = _compile_int8_prefill(cfg, chunk_rows, slot_window=True)
    use_dp4a, use_rdna4_dot4, num_warps = _decode_stream_flags(cfg.accel)
    compiled["trellis_decode"] = _compile_kernel(
        cfg,
        decode_slots_int8_kernel,
        constexprs={
            "tile_steps": cfg.block_size,
            "tile_blocks": 4,
            "filter_active": True,
            "use_dp4a": use_dp4a,
            "use_rdna4_dot4": use_rdna4_dot4,
            "q_u32_aligned": True,
        },
        overrides={
            "qdata": "*i8",
            "row_offsets": "*i32",
            "slot_offsets_ptr": "*i64",
        },
        options={"num_warps": num_warps},
    )
    int8_sched = _policy.select_int8_prefill_schedule(
        cfg.accel,
        chunk_rows=chunk_rows,
        top_k=cfg.top_k,
        num_slots=cfg.num_slots,
        active_slots_hint=cfg.active_slots_hint,
    )
    gluon_plan = _policy.select_trellis_gluon_prefill_pair(
        cfg.accel,
        chunk_rows=chunk_rows,
        top_k=cfg.top_k,
        num_slots=cfg.num_slots,
        active_slots_hint=cfg.active_slots_hint,
        fallback_block_m=int8_sched.block_m,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        gate_up_out=cfg.gate_up_out,
        up_block_size=cfg.block_size,
        down_block_size=cfg.block_size,
    )
    if gluon_plan is None:
        return compiled
    if gluon_plan.bucket_block_m != int8_sched.block_m:
        compiled["bucket_scan"] = _compile_kernel(
            cfg,
            _routing_triton.moe_prefill_bucket_scan_kernel,
            constexprs={
                "block_s": _schedule.PREFILL_BUCKET_SCAN_BLOCK_S,
                "block_m": gluon_plan.bucket_block_m,
            },
        )
        compiled["bucket_scatter"] = _compile_kernel(
            cfg,
            _routing_triton.moe_prefill_bucket_scatter_kernel,
            constexprs={
                "block_p": _schedule.PREFILL_BUCKET_BLOCK_P,
                "block_m": gluon_plan.bucket_block_m,
            },
        )
    if cfg.accel.is_amd_hip:
        from ._amd import gluon as _amd_gluon  # noqa: PLC0415
        from ._amd import policy as _amd_policy  # noqa: PLC0415

        expected_tiles = _schedule.expected_bucket_tiles(
            chunk_rows * cfg.top_k,
            cfg.num_slots,
            cfg.active_slots_hint,
            block_m=gluon_plan.bucket_block_m,
            batched=True,
        )
        if gluon_plan.up_schedule is not None:
            assert isinstance(gluon_plan.up_schedule, _amd_policy.Rdna4MoeGluonW8A8Schedule)
            compiled["trellis_gluon_w8a8_up"] = _amd_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.up_schedule,
                out_features=cfg.gate_up_out,
                input_features=cfg.hidden_size,
                block_size=cfg.block_size,
                out_dtype=cfg.logical_dtype,
                expected_tiles=expected_tiles,
                gather_free=True,
                compile_fn=cfg.compile_fn,
            )
        if gluon_plan.down_schedule is not None:
            assert isinstance(gluon_plan.down_schedule, _amd_policy.Rdna4MoeGluonW8A8Schedule)
            compiled["trellis_gluon_w8a8_down"] = _amd_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.down_schedule,
                out_features=cfg.hidden_size,
                input_features=cfg.intermediate_size,
                block_size=cfg.block_size,
                out_dtype=torch.float32,
                expected_tiles=expected_tiles,
                gather_free=False,
                compile_fn=cfg.compile_fn,
            )
    else:
        from ._nvidia import gluon as _nvidia_gluon  # noqa: PLC0415
        from ._nvidia import policy as _nvidia_policy  # noqa: PLC0415

        if gluon_plan.up_schedule is not None:
            assert isinstance(gluon_plan.up_schedule, _nvidia_policy.NvidiaMoeGluonW8A8Schedule)
            compiled["trellis_gluon_w8a8_up"] = _nvidia_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.up_schedule,
                block_size=cfg.block_size,
                out_dtype=cfg.logical_dtype,
                gather_free=True,
                compile_fn=cfg.compile_fn,
            )
        if gluon_plan.down_schedule is not None:
            assert isinstance(gluon_plan.down_schedule, _nvidia_policy.NvidiaMoeGluonW8A8Schedule)
            compiled["trellis_gluon_w8a8_down"] = _nvidia_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.down_schedule,
                block_size=cfg.block_size,
                out_dtype=torch.float32,
                gather_free=False,
                compile_fn=cfg.compile_fn,
            )
    return compiled


def _compile_trellis_w8a8_decode_amd(
    cfg: _CompileConfig,
    decode_plan: _policy.TrellisW8A8DecodePlan,
) -> dict[str, triton.compiler.CompiledKernel]:
    from ._amd import gemv_int8 as _amd_gemv_int8  # noqa: PLC0415
    from ._amd import policy as _amd_policy  # noqa: PLC0415

    assert isinstance(decode_plan.up_schedule, _amd_policy.Rdna4MoeInt8GemvSchedule)
    assert isinstance(decode_plan.down_schedule, _amd_policy.Rdna4MoeInt8GemvSchedule)
    batched = decode_plan.batched
    amd_bucket_bm = decode_plan.bucket_block_m if batched else 1
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
    if decode_plan.use_fused_up_swiglu and (not cfg.is_splitk):
        compiled["trellis_int8_gemv_up_swiglu"] = _amd_gemv_int8.compile_moe_int8_up_swiglu(
            cfg.target,
            bpr=cfg.hidden_size // cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            activation=cfg.activation,
            compile_fn=cfg.compile_fn,
        )
    else:
        compiled["trellis_int8_gemv_up"] = _amd_gemv_int8.compile_moe_int8_gemv(
            cfg.target,
            schedule=decode_plan.up_schedule,
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=False,
            is_splitk=cfg.is_splitk,
            write_raw_int32=cfg.is_splitk,
            blocks_per_row=cfg.hidden_size // cfg.block_size,
            bucket_block_m=amd_bucket_bm,
            compile_fn=cfg.compile_fn,
        )
    if decode_plan.use_fused_down and (not cfg.is_splitk):
        blocks_per_row = cfg.intermediate_size // cfg.block_size
        if _amd_policy.use_trellis_down_fused_coop(
            top_k=cfg.top_k,
            block_size=cfg.block_size,
            blocks_per_row=blocks_per_row,
        ):
            compiled["trellis_int8_gemv_down_fused"] = (
                _amd_gemv_int8.compile_moe_int8_down_fused_coop(
                    cfg.target,
                    logical_dtype=cfg.logical_dtype,
                    has_slot_map=cfg.has_slot_map,
                    accumulate=cfg.accumulate,
                    bpr=blocks_per_row,
                    compile_fn=cfg.compile_fn,
                )
            )
        else:
            compiled["trellis_int8_gemv_down_fused"] = _amd_gemv_int8.compile_moe_int8_down_fused(
                cfg.target,
                schedule=decode_plan.down_schedule,
                block_size=cfg.block_size,
                logical_dtype=cfg.logical_dtype,
                has_slot_map=cfg.has_slot_map,
                accumulate=cfg.accumulate,
                fast_bpr2=(cfg.intermediate_size == 2 * cfg.block_size),
                compile_fn=cfg.compile_fn,
            )
    else:
        compiled["trellis_int8_gemv_down"] = _amd_gemv_int8.compile_moe_int8_gemv(
            cfg.target,
            schedule=decode_plan.down_schedule,
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=True,
            is_splitk=cfg.is_splitk,
            write_raw_int32=True,
            blocks_per_row=cfg.intermediate_size // cfg.block_size,
            bucket_block_m=amd_bucket_bm,
            compile_fn=cfg.compile_fn,
        )
    return compiled


def _compile_trellis_w8a8_decode_nvidia(
    cfg: _CompileConfig,
    decode_plan: _policy.TrellisW8A8DecodePlan,
) -> dict[str, triton.compiler.CompiledKernel]:
    from ._nvidia import gemv_w8a8 as _nvidia_gemv_w8a8  # noqa: PLC0415
    from ._nvidia import policy as _nvidia_policy  # noqa: PLC0415

    assert isinstance(decode_plan.up_schedule, _nvidia_policy.NvidiaMoeW8A8GemvSchedule)
    assert isinstance(decode_plan.down_schedule, _nvidia_policy.NvidiaMoeW8A8GemvSchedule)
    batched = decode_plan.batched
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
    if decode_plan.use_fused_up_swiglu and (not cfg.is_splitk):
        compiled["trellis_w8a8_gemv_up_swiglu"] = _nvidia_gemv_w8a8.compile_moe_w8a8_up_swiglu(
            cfg.target,
            schedule=decode_plan.up_schedule,
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            activation=cfg.activation,
            compile_fn=cfg.compile_fn,
        )
    else:
        compiled["trellis_w8a8_gemv_up"] = _nvidia_gemv_w8a8.compile_moe_w8a8_gemv(
            cfg.target,
            schedule=decode_plan.up_schedule,
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=False,
            is_splitk=cfg.is_splitk,
            write_raw_int32=cfg.is_splitk,
            blocks_per_row=cfg.hidden_size // cfg.block_size,
            compile_fn=cfg.compile_fn,
        )
    if decode_plan.use_fused_down and (not cfg.is_splitk):
        compiled["trellis_w8a8_gemv_down_fused"] = _nvidia_gemv_w8a8.compile_moe_w8a8_down_fused(
            cfg.target,
            schedule=decode_plan.down_schedule,
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            accumulate=cfg.accumulate,
            compile_fn=cfg.compile_fn,
        )
    else:
        compiled["trellis_w8a8_gemv_down"] = _nvidia_gemv_w8a8.compile_moe_w8a8_gemv(
            cfg.target,
            schedule=decode_plan.down_schedule,
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=True,
            is_splitk=cfg.is_splitk,
            write_raw_int32=True,
            blocks_per_row=cfg.intermediate_size // cfg.block_size,
            compile_fn=cfg.compile_fn,
        )
    return compiled


def _compile_trellis_w8a8_decode(
    cfg: _CompileConfig,
    *,
    rows: int,
    decode_plan: _policy.TrellisW8A8DecodePlan,
) -> dict[str, triton.compiler.CompiledKernel]:
    batched = decode_plan.batched
    num_pairs = rows * cfg.top_k
    is_nv_pdl = (not cfg.accel.is_amd_hip) and cfg.accel.supports_pdl
    compiled = (
        _compile_trellis_w8a8_decode_amd(cfg, decode_plan)
        if cfg.accel.is_amd_hip
        else _compile_trellis_w8a8_decode_nvidia(cfg, decode_plan)
    )
    compiled.update(
        _compile_int8_activate_quant(
            cfg,
            key="int8_activate_quant",
            num_pairs=num_pairs,
            use_compact_map=False,
            pre_activated=decode_plan.use_fused_up_swiglu and (not cfg.is_splitk),
        )
    )
    compiled["weighted_reduce"] = _compile_reduce(
        cfg, weighted=True, is_int8=True, use_pdl=is_nv_pdl
    )
    if cfg.is_splitk:
        compiled["int8_reduce"] = _compile_reduce(cfg, weighted=False, is_int8=True)
    if batched:
        block_p = triton.next_power_of_2(max(16, num_pairs))
        compiled["bucket"] = _compile_kernel(
            cfg,
            _routing_triton.moe_bucket_tokens_kernel,
            constexprs={
                "block_p": block_p,
                "block_m": decode_plan.bucket_block_m,
                "has_slot_map": cfg.has_slot_map,
                "use_pdl": is_nv_pdl,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
            options={"num_warps": _schedule.select_bucket_num_warps(block_p)},
        )
    return compiled


def _compile_unquantized(
    cfg: _CompileConfig, chunk_rows: int
) -> dict[str, triton.compiler.CompiledKernel]:
    sched = _schedule.select_unquantized_prefill_schedule(
        chunk_rows=chunk_rows,
        top_k=cfg.top_k,
        num_slots=cfg.num_slots,
        active_slots_hint=cfg.active_slots_hint,
        elem_bytes=cfg.logical_dtype.itemsize,
    )
    is_fp32 = cfg.logical_dtype is torch.float32
    opts: dict[str, object] = {"num_stages": sched.num_stages, "num_warps": sched.num_warps}
    compiled = _compile_prefill_utilities(cfg, block_m=sched.block_m)
    compiled["activate"] = _compile_activate(cfg)
    for key, out_f, in_f, gather_free in (
        ("unquantized_grouped_up", cfg.gate_up_out, cfg.hidden_size, True),
        ("unquantized_grouped_down", cfg.hidden_size, cfg.intermediate_size, False),
    ):
        div16_ints = tuple(
            name
            for name, dim in (
                ("out_features", out_f),
                ("in_features", in_f),
                ("weight_slot_stride", out_f * in_f),
            )
            if dim % 16 == 0
        )
        compiled[key] = _compile_kernel(
            cfg,
            _unquantized_triton.unquantized_moe_grouped_gemm_kernel,
            constexprs={
                "block_m": sched.block_m,
                "block_n": sched.block_n,
                "block_k": sched.block_k,
                "group_m": _schedule.PREFILL_GROUP_M,
                "aligned_nk": out_f % sched.block_n == 0 and in_f % sched.block_k == 0,
                "use_ieee": is_fp32,
                "gather_free": gather_free,
            },
            overrides={
                "input_ptr": cfg.out_ty,
                "weight_ptr": cfg.out_ty,
                "compact_to_pair_ptr": _opt_ptr(gather_free, "*i32"),
                "output_ptr": "*fp32",
            },
            options=opts,
            div16_ints=div16_ints,
            align_ptrs=True,
        )
    return compiled


def _dispatch_compile(cfg: _CompileConfig) -> dict[str, triton.compiler.CompiledKernel]:
    if cfg.weight_format == "unquantized":
        bytes_per_pair = _schedule.prefill_bytes_per_pair(
            is_int8=False,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            gate_up_out=cfg.gate_up_out,
            logical_elem_bytes=cfg.logical_dtype.itemsize,
        )
        chunk_rows = _schedule.select_prefill_chunk_rows(cfg.rows, cfg.top_k, bytes_per_pair)
        return _compile_unquantized(cfg, chunk_rows)

    if cfg.weight_format == "convrot_trellis":
        plan = _policy.plan_trellis_moe_execution(
            cfg.accel,
            rows=cfg.rows,
            top_k=cfg.top_k,
            num_slots=cfg.num_slots,
            active_slots_hint=cfg.active_slots_hint,
            logical_dtype=cfg.logical_dtype,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            gate_up_out=cfg.gate_up_out,
            up_block_size=cfg.block_size,
            down_block_size=cfg.block_size,
            activation_fn=cfg.activation.activation_fn or "swiglu",
        )
        if plan.kind == "w8a8_decode":
            assert plan.decode_plan is not None
            return _compile_trellis_w8a8_decode(
                cfg, rows=plan.chunk_rows, decode_plan=plan.decode_plan
            )
        return _compile_trellis_prefill(cfg, plan.chunk_rows)

    int8_plan = _policy.plan_int8_moe_execution(
        cfg.accel,
        rows=cfg.rows,
        top_k=cfg.top_k,
        num_slots=cfg.num_slots,
        active_slots_hint=cfg.active_slots_hint,
        logical_dtype=cfg.logical_dtype,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        gate_up_out=cfg.gate_up_out,
    )
    if int8_plan.kind == "gemv":
        assert int8_plan.gemv_plan is not None
        return _compile_int8_gemv(
            cfg,
            chunk_rows=int8_plan.chunk_rows,
            gemv_plan=int8_plan.gemv_plan,
        )
    return _compile_int8_prefill(cfg, int8_plan.chunk_rows)


_SUPPORTED_WEIGHT_FORMATS = ("unquantized", "convrot_int8", "convrot_trellis")


def _validate_compile_weight_format(
    weight_format: str,
    *,
    group_size: int,
    hidden_size: int,
    intermediate_size: int,
    accel: AcceleratorTarget,
    block_size: int,
) -> None:
    if weight_format not in _SUPPORTED_WEIGHT_FORMATS:
        raise ValueError(f"Unsupported MoE weight_format {weight_format!r}")
    if not accel.supports_trellis_moe:
        raise ValueError(
            f"MoE ({weight_format}) requires NVIDIA SM80+ or AMD RDNA4 GPU, got {accel}"
        )
    if weight_format == "unquantized":
        if group_size != 0:
            raise ValueError(f"Unquantized MoE requires group_size=0, got {group_size}")
        if hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError("MoE hidden_size and intermediate_size must be positive")
        return
    label = "ConvRot INT8 MoE" if weight_format == "convrot_int8" else "ConvRot Trellis MoE"
    _ops._validate_convrot_widths(label, group_size, hidden_size, intermediate_size)
    if weight_format == "convrot_trellis":
        validate_block_size(block_size)
        if hidden_size % block_size or intermediate_size % block_size:
            raise ValueError(
                f"ConvRot Trellis MoE dimensions must be divisible by block_size {block_size}"
            )


def compile_moe_kernels(  # noqa: PLR0913 - public offline compile contract
    target: GPUTarget,
    *,
    weight_format: str = "convrot_int8",
    logical_dtype: torch.dtype = torch.bfloat16,
    rows: int = 1,
    top_k: int = 1,
    num_slots: int = 64,
    active_slots_hint: int = 0,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    group_size: int | None = None,
    activation_fn: str = "swiglu",
    up_first: bool = False,
    has_slot_map: bool = True,
    split_k: int = 1,
    accumulate: bool = False,
    block_size: int = 256,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    compiler: TritonCompileFn | None = None,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile unquantized or quantized MoE Triton kernels matching runtime regime selection."""
    if logical_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported MoE logical dtype: {logical_dtype}")
    if (
        min(hidden_size, intermediate_size, split_k, rows, top_k, num_slots) <= 0
        or active_slots_hint < 0
    ):
        raise ValueError("MoE dimensions, rows, top_k, num_slots, and split_k must be positive")
    resolved_group_size = (
        (0 if weight_format == "unquantized" else 64) if group_size is None else group_size
    )
    activation = validate_moe_activation(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    accel = AcceleratorTarget.from_compiler_target(target)
    _validate_compile_weight_format(
        weight_format,
        group_size=resolved_group_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        accel=accel,
        block_size=block_size,
    )
    return _dispatch_compile(
        _CompileConfig(
            target=target,
            accel=accel,
            weight_format=weight_format,
            logical_dtype=logical_dtype,
            out_ty=TRITON_FLOAT_POINTER_TYPES[logical_dtype],
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_up_out=intermediate_size * (2 if activation.is_gated else 1),
            group_size=resolved_group_size,
            activation=activation,
            has_slot_map=has_slot_map,
            split_k=split_k,
            accumulate=accumulate,
            block_size=block_size,
            compile_fn=compiler or default_triton_compile,
        )
    )

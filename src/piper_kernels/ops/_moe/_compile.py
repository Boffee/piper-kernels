"""Offline multi-target Triton/Gluon kernel compilation helpers for MoE operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._layout import validate_block_size
from piper_kernels.weights.trellis._triton import _decode_stream_flags, decode_slots_int8_kernel

from . import _launch
from ._launch import _JitKernel, build_kernel_source
from ._launch import opt_ptr as _opt_ptr
from .contracts import (
    ACTIVATE_BLOCK_SIZE,
    INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
    PREFILL_BUCKET_BLOCK_P,
    PREFILL_BUCKET_SCAN_BLOCK_S,
    PREFILL_GROUP_M,
    SPLITK_REDUCE_BLOCK_N,
    WEIGHTED_REDUCE_BLOCK_N,
    Int8GemvPlan,
    Int8MoEPlanInputs,
    Int8PrefillInputs,
    MoEBackend,
    MoECompileInputs,
    TrellisDecodePlan,
    TrellisGluonPrefillInputs,
    TrellisMoEPlanInputs,
    expected_bucket_tiles,
    prefill_bytes_per_pair,
    select_bucket_num_warps,
    select_prefill_chunk_rows,
    select_unquantized_prefill_plan,
    select_weighted_reduce_num_warps,
    select_weighted_reduce_vec_k,
)
from .dispatch import select_backend
from .kernels import (
    int8_moe_activate_quant_kernel,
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
from .reference import validate_moe_activation
from .validation import validate_convrot_widths

_SUPPORTED_WEIGHT_FORMATS = ("unquantized", "convrot_int8", "convrot_trellis")


@dataclass(frozen=True, slots=True)
class _CompileConfig:
    target: GPUTarget
    accel: AcceleratorTarget
    backend: MoEBackend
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

    def to_compile_inputs(self) -> MoECompileInputs:
        return MoECompileInputs(
            target=self.accel,
            rows=self.rows,
            top_k=self.top_k,
            num_slots=self.num_slots,
            active_slots_hint=self.active_slots_hint,
            logical_elem_bytes=self.logical_dtype.itemsize,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            gate_up_out=self.gate_up_out,
            block_size=self.block_size,
            activation=self.activation,
            has_slot_map=self.has_slot_map,
            split_k=self.split_k,
            accumulate=self.accumulate,
        )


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
            moe_splitk_reduce_kernel,
            constexprs={
                "block_n": SPLITK_REDUCE_BLOCK_N,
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
    epilogue = cfg.backend.epilogue_config(cfg.accel)
    reduce_num_warps = select_weighted_reduce_num_warps(
        use_compact_map=use_compact_map,
        prefill_warps=epilogue.weighted_reduce_prefill_warps,
    )
    opts: dict[str, object] = {"num_warps": reduce_num_warps}
    if use_pdl:
        opts["launch_pdl"] = True
    return _compile_kernel(
        cfg,
        moe_m1_weighted_reduce_kernel,
        constexprs={
            "block_n": WEIGHTED_REDUCE_BLOCK_N,
            "is_int8": eff_int8,
            "has_slot_map": eff_slot_map,
            "accumulate": cfg.accumulate,
            "use_compact_map": use_compact_map,
            "vec_k_block": select_weighted_reduce_vec_k(cfg.top_k),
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
    block_size: int = ACTIVATE_BLOCK_SIZE,
) -> triton.compiler.CompiledKernel:
    act = cfg.activation
    return _compile_kernel(
        cfg,
        moe_activate_kernel,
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
    epilogue = cfg.backend.epilogue_config(cfg.accel)
    act_plan = _launch.resolve_int8_activate_plan(
        cfg.accel,
        intermediate_size=cfg.intermediate_size,
        num_pairs=num_pairs,
        group_size=cfg.group_size,
        use_compact_map=use_compact_map,
        prefill_narrow_warps=epilogue.activate_prefill_narrow_warps,
        allow_pdl=cfg.backend.use_pdl(cfg.accel),
        lds_only_fences=cfg.backend.lds_only_fences(cfg.accel),
    )
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        key: _compile_kernel(
            cfg,
            int8_moe_activate_quant_kernel,
            constexprs={
                "block_k": act_plan.block_k,
                "single_tile": False if act_plan.split_i else act_plan.single_tile,
                "split_i": act_plan.split_i,
                **_activation_constexprs(cfg, pre_activated=pre_activated),
                "has_slot_map": eff_slot_map,
                "use_compact_map": use_compact_map,
                "use_warp32": act_plan.use_warp32,
                "use_pdl": act_plan.use_pdl,
            },
            overrides={
                "mid_ptr": "*fp32" if pre_activated else cfg.out_ty,
                "routing_ids_ptr": "*i32" if use_compact_map else "*i64",
                "expert_to_slot_ptr": _opt_ptr(eff_slot_map, "*i64"),
                "q_out_ptr": _opt_ptr(not act_plan.split_i, "*i8"),
                "rot_out_ptr": _opt_ptr(act_plan.split_i, "*fp32"),
                "partial_amax_ptr": _opt_ptr(act_plan.split_i, "*fp32"),
            },
            options={"num_warps": act_plan.num_warps, **act_plan.fence_opts},
            align_ptrs=True,
        )
    }
    if act_plan.split_i:
        compiled[f"{key}_split"] = _compile_kernel(
            cfg,
            int8_moe_quantize_split_kernel,
            constexprs={
                "block_k": act_plan.block_k,
                "reduce_block": INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
                "accelerator_backend": cfg.accel.backend,
            },
            overrides={
                "rot_ptr": "*fp32",
                "partial_amax_ptr": "*fp32",
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
            },
            options={"num_warps": act_plan.num_warps, **act_plan.fence_opts},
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
            moe_prefill_bucket_count_kernel,
            constexprs={
                "block_p": PREFILL_BUCKET_BLOCK_P,
                "has_slot_map": cfg.has_slot_map,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
        ),
        "bucket_scan": _compile_kernel(
            cfg,
            moe_prefill_bucket_scan_kernel,
            constexprs={
                "block_s": PREFILL_BUCKET_SCAN_BLOCK_S,
                "block_m": block_m,
            },
        ),
        "bucket_scatter": _compile_kernel(
            cfg,
            moe_prefill_bucket_scatter_kernel,
            constexprs={"block_p": PREFILL_BUCKET_BLOCK_P, "block_m": block_m},
        ),
        "weighted_reduce": _compile_reduce(cfg, weighted=True, is_int8=False, use_compact_map=True),
    }


def _compile_int8_prefill(
    cfg: _CompileConfig,
    chunk_rows: int,
    *,
    slot_window: bool = False,
) -> dict[str, triton.compiler.CompiledKernel]:
    sched = cfg.backend.plan_int8_prefill(
        Int8PrefillInputs(
            target=cfg.accel,
            chunk_rows=chunk_rows,
            top_k=cfg.top_k,
            num_slots=cfg.num_slots,
            active_slots_hint=cfg.active_slots_hint,
        )
    )
    opts: dict[str, object] = {
        "num_stages": sched.num_stages,
        "num_warps": sched.num_warps,
        **_launch.int8_prefill_compiler_options(sched),
    }
    expected_tiles = expected_bucket_tiles(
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
        "group_m": PREFILL_GROUP_M,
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
        seed = cfg.backend.int8_accumulator_seed(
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
            int8_moe_grouped_gemm_kernel,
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
    gemv_plan: Int8GemvPlan,
) -> dict[str, triton.compiler.CompiledKernel]:
    up_sched, dn_sched = gemv_plan.up_schedule, gemv_plan.down_schedule
    batched = gemv_plan.batched
    num_pairs = chunk_rows * cfg.top_k
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "int8_gemv_up": _launch.compile_int8_gemv(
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
        compiled["int8_gemv_down_fused"] = _launch.compile_int8_down_fused(
            cfg.target,
            schedule=dn_sched,
            in_features=cfg.intermediate_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            accumulate=cfg.accumulate,
            compile_fn=cfg.compile_fn,
        )
    else:
        compiled["int8_gemv_down"] = _launch.compile_int8_gemv(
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
            moe_bucket_tokens_kernel,
            constexprs={
                "block_p": block_p,
                "block_m": up_sched.block_m,
                "has_slot_map": cfg.has_slot_map,
                "use_pdl": False,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
            options={"num_warps": select_bucket_num_warps(block_p)},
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
    int8_sched = cfg.backend.plan_int8_prefill(
        Int8PrefillInputs(
            target=cfg.accel,
            chunk_rows=chunk_rows,
            top_k=cfg.top_k,
            num_slots=cfg.num_slots,
            active_slots_hint=cfg.active_slots_hint,
        )
    )
    gluon_plan = cfg.backend.plan_trellis_gluon_prefill(
        TrellisGluonPrefillInputs(
            target=cfg.accel,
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
    )
    if gluon_plan is None:
        return compiled
    if gluon_plan.bucket_block_m != int8_sched.block_m:
        compiled["bucket_scan"] = _compile_kernel(
            cfg,
            moe_prefill_bucket_scan_kernel,
            constexprs={
                "block_s": PREFILL_BUCKET_SCAN_BLOCK_S,
                "block_m": gluon_plan.bucket_block_m,
            },
        )
        compiled["bucket_scatter"] = _compile_kernel(
            cfg,
            moe_prefill_bucket_scatter_kernel,
            constexprs={
                "block_p": PREFILL_BUCKET_BLOCK_P,
                "block_m": gluon_plan.bucket_block_m,
            },
        )
    compile_inp = cfg.to_compile_inputs()
    for cand in cfg.backend.plan_trellis_gluon_compile(
        compile_inp, gluon_plan, chunk_rows=chunk_rows
    ):
        out_dtype = torch.float32 if cand.name.endswith("_down") else cfg.logical_dtype
        compiled[cand.name] = cand.compile(cfg.target, out_dtype, cfg.compile_fn)
    return compiled


def _compile_trellis_w8a8_decode(
    cfg: _CompileConfig,
    *,
    rows: int,
    decode_plan: TrellisDecodePlan,
) -> dict[str, triton.compiler.CompiledKernel]:
    batched = decode_plan.batched
    num_pairs = rows * cfg.top_k
    use_pdl = decode_plan.use_pdl
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
    compile_inp = cfg.to_compile_inputs()
    for cand in cfg.backend.plan_trellis_decode_compile(compile_inp, decode_plan):
        compiled[cand.name] = cand.compile(cfg.target, cfg.logical_dtype, cfg.compile_fn)
    compiled.update(
        _compile_int8_activate_quant(
            cfg,
            key="int8_activate_quant",
            num_pairs=num_pairs,
            use_compact_map=False,
            pre_activated=decode_plan.use_fused_up_swiglu and (not cfg.is_splitk),
        )
    )
    compiled["weighted_reduce"] = _compile_reduce(cfg, weighted=True, is_int8=True, use_pdl=use_pdl)
    if cfg.is_splitk:
        compiled["int8_reduce"] = _compile_reduce(cfg, weighted=False, is_int8=True)
    if batched:
        block_p = triton.next_power_of_2(max(16, num_pairs))
        compiled["bucket"] = _compile_kernel(
            cfg,
            moe_bucket_tokens_kernel,
            constexprs={
                "block_p": block_p,
                "block_m": decode_plan.bucket_block_m,
                "has_slot_map": cfg.has_slot_map,
                "use_pdl": use_pdl,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
            options={"num_warps": select_bucket_num_warps(block_p)},
        )
    return compiled


def _compile_unquantized(
    cfg: _CompileConfig, chunk_rows: int
) -> dict[str, triton.compiler.CompiledKernel]:
    sched = select_unquantized_prefill_plan(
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
            unquantized_moe_grouped_gemm_kernel,
            constexprs={
                "block_m": sched.block_m,
                "block_n": sched.block_n,
                "block_k": sched.block_k,
                "group_m": PREFILL_GROUP_M,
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
        bytes_per_pair = prefill_bytes_per_pair(
            is_int8=False,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            gate_up_out=cfg.gate_up_out,
            logical_elem_bytes=cfg.logical_dtype.itemsize,
        )
        chunk_rows = select_prefill_chunk_rows(cfg.rows, cfg.top_k, bytes_per_pair)
        return _compile_unquantized(cfg, chunk_rows)

    if cfg.weight_format == "convrot_trellis":
        plan = cfg.backend.plan_trellis_moe(
            TrellisMoEPlanInputs(
                target=cfg.accel,
                rows=cfg.rows,
                top_k=cfg.top_k,
                num_slots=cfg.num_slots,
                active_slots_hint=cfg.active_slots_hint,
                logical_elem_bytes=cfg.logical_dtype.itemsize,
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.intermediate_size,
                gate_up_out=cfg.gate_up_out,
                up_block_size=cfg.block_size,
                down_block_size=cfg.block_size,
                activation_fn=cfg.activation.activation_fn or "swiglu",
            )
        )
        if plan.kind == "w8a8_decode":
            assert plan.decode_plan is not None
            return _compile_trellis_w8a8_decode(
                cfg, rows=plan.chunk_rows, decode_plan=plan.decode_plan
            )
        return _compile_trellis_prefill(cfg, plan.chunk_rows)

    int8_plan = cfg.backend.plan_int8_moe(
        Int8MoEPlanInputs(
            target=cfg.accel,
            rows=cfg.rows,
            top_k=cfg.top_k,
            num_slots=cfg.num_slots,
            active_slots_hint=cfg.active_slots_hint,
            logical_elem_bytes=cfg.logical_dtype.itemsize,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            gate_up_out=cfg.gate_up_out,
        )
    )
    if int8_plan.kind == "gemv":
        assert int8_plan.gemv_plan is not None
        return _compile_int8_gemv(
            cfg,
            chunk_rows=int8_plan.chunk_rows,
            gemv_plan=int8_plan.gemv_plan,
        )
    return _compile_int8_prefill(cfg, int8_plan.chunk_rows)


def _validate_compile_weight_format(
    weight_format: str,
    *,
    group_size: int,
    hidden_size: int,
    intermediate_size: int,
    accel: AcceleratorTarget,
    block_size: int,
) -> MoEBackend:
    if weight_format not in _SUPPORTED_WEIGHT_FORMATS:
        raise ValueError(f"Unsupported MoE weight_format {weight_format!r}")
    backend = select_backend(accel) if accel.is_supported else None
    if backend is None:
        raise ValueError(
            f"MoE ({weight_format}) requires a supported NVIDIA "
            f"(SM80/SM86/SM89/SM120/SM121) or AMD (gfx1200/gfx1201) GPU, got {accel}"
        )
    if weight_format == "unquantized":
        if group_size != 0:
            raise ValueError(f"Unquantized MoE requires group_size=0, got {group_size}")
        if hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError("MoE hidden_size and intermediate_size must be positive")
        return backend
    label = "ConvRot INT8 MoE" if weight_format == "convrot_int8" else "ConvRot Trellis MoE"
    validate_convrot_widths(label, group_size, hidden_size, intermediate_size)
    if weight_format == "convrot_trellis":
        validate_block_size(block_size)
        if hidden_size % block_size or intermediate_size % block_size:
            raise ValueError(
                f"ConvRot Trellis MoE dimensions must be divisible by block_size {block_size}"
            )
    return backend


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
    backend = _validate_compile_weight_format(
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
            backend=backend,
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


__all__ = ["compile_moe_kernels"]

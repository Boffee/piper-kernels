"""Offline Triton kernel compilation helpers for quantized MoE operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    rdna4_int8_accumulator_seed,
)
from piper_kernels.ops._linear.convrot.int8.triton import splitk_accumulator_seed
from piper_kernels.weights.trellis._triton import _decode_stream_flags, decode_slots_int8_kernel

from . import (
    _int8_triton,
    _ops,
    _policy,
    _routing_triton,
    _schedule,
    _unquantized_triton,
)
from .reference import _ActivationConfig, validate_moe_activation_bounds


class _JitKernel(Protocol):
    arg_names: list[str]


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
    activation: _ActivationConfig
    has_slot_map: bool
    split_k: int
    accumulate: bool
    block_size: int
    compile_fn: TritonCompileFn

    @property
    def is_splitk(self) -> bool:
        return self.split_k > 1


_EXACT_ARG_TYPES: dict[str, str] = {
    "gate_bound": "fp32",
    "up_bound": "fp32",
    "bitstreams_bytes": "i64",
    "row_offsets_stride": "i64",
    "topk_ids_ptr": "*i64",
}
_SUFFIX_ARG_TYPES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("_slot_stride",), "i64"),
    (("_q_ptr", "bitstreams", "bitstreams_ptr", "block_scales", "block_scales_ptr"), "*u8"),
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
    kernel: _JitKernel,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    div16_ints: Sequence[str] = (),
    align_ptrs: bool = False,
) -> ASTSource:
    """Build a Triton ``ASTSource`` with canonical pointer defaults and ``i32`` scalar defaults."""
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
    return ASTSource(kernel, sig, constexprs=resolved_constexprs, attrs=attrs)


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


def _opt_ptr(flag: bool, ty: str) -> str | None:
    return ty if flag else None


def _activation_constexprs(cfg: _CompileConfig, *, active: bool = True) -> dict[str, object]:
    act = cfg.activation
    return {
        "group_size": cfg.group_size,
        "is_gated": act.is_gated if active else False,
        "up_first": act.up_first if active else False,
        "has_gate_bound": active and act.gate_bound is not None,
        "has_up_bound": active and act.up_bound is not None,
        "accelerator_backend": cfg.accel.backend if active else "cuda",
    }


def _compile_reduce(
    cfg: _CompileConfig,
    *,
    weighted: bool,
    is_int8: bool,
    use_compact_map: bool = False,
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
            "is_gated": act.is_gated,
            "up_first": act.up_first,
            "has_gate_bound": act.gate_bound is not None,
            "has_up_bound": act.up_bound is not None,
            "accelerator_backend": cfg.accel.backend,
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
) -> dict[str, triton.compiler.CompiledKernel]:
    eff_slot_map = False if use_compact_map else cfg.has_slot_map
    single_tile, block_k, num_warps = _schedule.select_int8_activate_schedule(cfg.intermediate_size)
    split_i = _schedule.use_int8_activate_split(num_pairs, cfg.intermediate_size)
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        key: _compile_kernel(
            cfg,
            _int8_triton.int8_moe_activate_quant_kernel,
            constexprs={
                "block_k": block_k,
                "single_tile": False if split_i else single_tile,
                "split_i": split_i,
                **_activation_constexprs(cfg),
                "has_slot_map": eff_slot_map,
                "use_compact_map": use_compact_map,
            },
            overrides={
                "mid_ptr": cfg.out_ty,
                "routing_ids_ptr": "*i32" if use_compact_map else "*i64",
                "expert_to_slot_ptr": _opt_ptr(eff_slot_map, "*i64"),
                "q_out_ptr": _opt_ptr(not split_i, "*i8"),
                "rot_out_ptr": _opt_ptr(split_i, "*fp32"),
                "partial_amax_ptr": _opt_ptr(split_i, "*fp32"),
            },
            options={"num_warps": num_warps},
        )
    }
    if split_i:
        compiled[f"{key}_split"] = _compile_kernel(
            cfg,
            _int8_triton.int8_moe_quantize_split_kernel,
            constexprs={
                "block_k": block_k,
                "reduce_block": _schedule.INT8_ACTIVATE_SPLIT_REDUCE_BLOCK,
                "accelerator_backend": cfg.accel.backend,
            },
            overrides={
                "rot_ptr": "*fp32",
                "partial_amax_ptr": "*fp32",
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
            },
            options={"num_warps": num_warps},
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


def _compile_nvidia_int8_dp4a_gemv(
    cfg: _CompileConfig,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    include_utilities: bool,
) -> dict[str, triton.compiler.CompiledKernel]:
    from ._nvidia import int8_gemv as _nvidia_int8_gemv  # noqa: PLC0415
    from ._nvidia import policy as _nvidia_policy  # noqa: PLC0415

    expected_slots = (
        min(cfg.num_slots, cfg.active_slots_hint) if cfg.active_slots_hint > 0 else cfg.num_slots
    )
    up_dp4a = _nvidia_policy.select_nvidia_int8_gemv_schedule(
        cfg.accel,
        regime=regime,
        rows=rows,
        chunk_rows=chunk_rows,
        top_k=cfg.top_k,
        expected_slots=expected_slots,
        logical_dtype=cfg.logical_dtype,
        out_features=cfg.gate_up_out,
        in_features=cfg.hidden_size,
    )
    dn_dp4a = _nvidia_policy.select_nvidia_int8_gemv_schedule(
        cfg.accel,
        regime=regime,
        rows=rows,
        chunk_rows=chunk_rows,
        top_k=cfg.top_k,
        expected_slots=expected_slots,
        logical_dtype=cfg.logical_dtype,
        out_features=cfg.hidden_size,
        in_features=cfg.intermediate_size,
    )
    if up_dp4a is None or dn_dp4a is None:
        return {}
    batched = regime != "m1"
    num_pairs = chunk_rows * cfg.top_k
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "int8_dp4a_gemv_up": _nvidia_int8_gemv.compile_nvidia_int8_gemv(
            cfg.target,
            schedule=up_dp4a,
            in_features=cfg.hidden_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=False,
            is_splitk=cfg.is_splitk,
            split_k=cfg.split_k,
            compile_fn=cfg.compile_fn,
        ),
    }
    if (not batched) and (not cfg.is_splitk):
        compiled["int8_dp4a_gemv_down_fused"] = _nvidia_int8_gemv.compile_nvidia_int8_down_fused(
            cfg.target,
            schedule=dn_dp4a,
            in_features=cfg.intermediate_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            accumulate=cfg.accumulate,
            compile_fn=cfg.compile_fn,
        )
    else:
        compiled["int8_dp4a_gemv_down"] = _nvidia_int8_gemv.compile_nvidia_int8_gemv(
            cfg.target,
            schedule=dn_dp4a,
            in_features=cfg.intermediate_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=True,
            is_splitk=True,
            split_k=cfg.split_k,
            compile_fn=cfg.compile_fn,
        )
    if batched and (include_utilities or up_dp4a.block_m != _schedule.BATCH_BLOCK_M):
        compiled["int8_dp4a_bucket"] = _compile_kernel(
            cfg,
            _routing_triton.moe_bucket_tokens_kernel,
            constexprs={
                "block_p": triton.next_power_of_2(max(16, num_pairs)),
                "block_m": up_dp4a.block_m,
                "has_slot_map": cfg.has_slot_map,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
        )
    if include_utilities:
        compiled.update(
            _compile_int8_activate_quant(
                cfg,
                key="int8_dp4a_activate_quant",
                num_pairs=num_pairs,
                use_compact_map=False,
            )
        )
        compiled["int8_dp4a_weighted_reduce"] = _compile_reduce(cfg, weighted=True, is_int8=True)
        if cfg.is_splitk:
            compiled["int8_dp4a_reduce"] = _compile_reduce(cfg, weighted=False, is_int8=True)
    return compiled


def _compile_int8_decode(
    cfg: _CompileConfig, *, batched: bool, rows: int, num_pairs: int
) -> dict[str, triton.compiler.CompiledKernel]:
    sched = _policy.select_int8_launch_schedule(cfg.accel)
    block_k = sched.block_k
    opts: dict[str, object] = {
        "num_stages": sched.num_stages,
        "num_warps": 4,
        **amd_compiler_workarounds.lds_only_fence_options(sched.lds_only_fences),
    }
    expected_tiles = _schedule.expected_bucket_tiles(
        num_pairs, cfg.num_slots, cfg.active_slots_hint, batched=batched
    )
    seed_rows = expected_tiles * _schedule.INT8_GEMM_BLOCK_M
    kernel_fn: _JitKernel = (
        _int8_triton.int8_moe_batched_matmul_kernel
        if batched
        else _int8_triton.int8_moe_m1_matmul_kernel
    )
    base_ptrs: dict[str, str | None] = {
        "input_ptr": "*i8",
        "weight_ptr": "*i8",
        **({} if batched else {"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")}),
    }
    base_const: dict[str, object] = {
        "block_m": _schedule.BATCH_BLOCK_M if batched else _schedule.INT8_GEMM_BLOCK_M,
        "block_n": _schedule.INT8_GEMM_BLOCK_N,
        "block_k": block_k,
        **({} if batched else {"has_slot_map": cfg.has_slot_map}),
    }
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
    for key, per_expert, is_splitk, out_ty, out_f, in_f in (
        (
            "int8_matmul_up",
            False,
            cfg.is_splitk,
            "*i32" if cfg.is_splitk else cfg.out_ty,
            cfg.gate_up_out,
            cfg.hidden_size,
        ),
        ("int8_matmul_down", True, True, "*i32", cfg.hidden_size, cfg.intermediate_size),
    ):
        seed = splitk_accumulator_seed(
            cfg.accel,
            rows=seed_rows,
            out_features=out_f,
            in_features=in_f,
            block_m=_schedule.INT8_GEMM_BLOCK_M,
            block_n=_schedule.INT8_GEMM_BLOCK_N,
            block_k=block_k,
            paired=False,
            split_k=cfg.split_k,
        )
        compiled[key] = _compile_kernel(
            cfg,
            kernel_fn,
            constexprs={
                **base_const,
                "per_expert_input": per_expert,
                "is_splitk": is_splitk,
                "dequant_output": not is_splitk,
                "aligned_nk": out_f % _schedule.INT8_GEMM_BLOCK_N == 0 and in_f % block_k == 0,
                "accumulator_seed": seed,
            },
            overrides={**base_ptrs, "output_ptr": out_ty},
            options=opts,
        )
    compiled.update(
        _compile_int8_activate_quant(
            cfg,
            key="int8_activate_quant",
            num_pairs=num_pairs,
            use_compact_map=False,
        )
    )
    if cfg.is_splitk:
        compiled["int8_reduce"] = _compile_reduce(cfg, weighted=False, is_int8=True)
    compiled["weighted_reduce"] = _compile_reduce(cfg, weighted=True, is_int8=True)
    if cfg.accel.is_amd_hip:
        from ._amd import int8_gemv as _amd_int8_gemv  # noqa: PLC0415
        from ._amd import policy as _amd_policy  # noqa: PLC0415

        up_dot4 = _amd_policy.select_rdna4_int8_gemv_schedule(
            cfg.accel,
            batched=batched,
            chunk_rows=rows,
            logical_dtype=cfg.logical_dtype,
            out_features=cfg.gate_up_out,
            in_features=cfg.hidden_size,
            is_down=False,
        )
        dn_dot4 = _amd_policy.select_rdna4_int8_gemv_schedule(
            cfg.accel,
            batched=batched,
            chunk_rows=rows,
            logical_dtype=cfg.logical_dtype,
            out_features=cfg.hidden_size,
            in_features=cfg.intermediate_size,
            is_down=True,
        )
        if up_dot4 is not None and dn_dot4 is not None:
            compiled["int8_dot4_gemv_up"] = _amd_int8_gemv.compile_rdna4_int8_gemv(
                cfg.target,
                schedule=up_dot4,
                in_features=cfg.hidden_size,
                logical_dtype=cfg.logical_dtype,
                has_slot_map=cfg.has_slot_map,
                batched=batched,
                per_expert_input=False,
                is_splitk=cfg.is_splitk,
                split_k=cfg.split_k,
                compile_fn=cfg.compile_fn,
            )
            if (not batched) and (not cfg.is_splitk):
                compiled["int8_dot4_gemv_down_fused"] = (
                    _amd_int8_gemv.compile_rdna4_int8_down_fused(
                        cfg.target,
                        schedule=dn_dot4,
                        in_features=cfg.intermediate_size,
                        logical_dtype=cfg.logical_dtype,
                        has_slot_map=cfg.has_slot_map,
                        accumulate=cfg.accumulate,
                        compile_fn=cfg.compile_fn,
                    )
                )
            else:
                compiled["int8_dot4_gemv_down"] = _amd_int8_gemv.compile_rdna4_int8_gemv(
                    cfg.target,
                    schedule=dn_dot4,
                    in_features=cfg.intermediate_size,
                    logical_dtype=cfg.logical_dtype,
                    has_slot_map=cfg.has_slot_map,
                    batched=batched,
                    per_expert_input=True,
                    is_splitk=True,
                    split_k=cfg.split_k,
                    compile_fn=cfg.compile_fn,
                )
            if batched and up_dot4.block_m != _schedule.BATCH_BLOCK_M:
                compiled["int8_dot4_bucket"] = _compile_kernel(
                    cfg,
                    _routing_triton.moe_bucket_tokens_kernel,
                    constexprs={
                        "block_p": triton.next_power_of_2(max(16, num_pairs)),
                        "block_m": up_dot4.block_m,
                        "has_slot_map": cfg.has_slot_map,
                    },
                    overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
                )
    elif cfg.accel.is_nvidia_cuda:
        compiled.update(
            _compile_nvidia_int8_dp4a_gemv(
                cfg,
                regime="batched" if batched else "m1",
                rows=cfg.rows,
                chunk_rows=rows,
                include_utilities=False,
            )
        )
    return compiled


def _compile_trellis_prefill(
    cfg: _CompileConfig, chunk_rows: int
) -> dict[str, triton.compiler.CompiledKernel]:
    compiled = _compile_int8_prefill(cfg, chunk_rows, slot_window=True)
    use_dp4a, use_sad_u8, num_warps = _decode_stream_flags(cfg.accel)
    compiled["trellis_decode"] = _compile_kernel(
        cfg,
        decode_slots_int8_kernel,
        constexprs={
            "tile_steps": cfg.block_size,
            "tile_blocks": 4,
            "filter_active": True,
            "use_dp4a": use_dp4a,
            "use_sad_u8": use_sad_u8,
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

        expected_tiles = _schedule.expected_bucket_tiles(
            chunk_rows * cfg.top_k,
            cfg.num_slots,
            cfg.active_slots_hint,
            block_m=gluon_plan.bucket_block_m,
            batched=True,
        )
        if gluon_plan.up_schedule is not None:
            compiled["trellis_gluon_w8a8_up"] = _amd_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.up_schedule,  # type: ignore[arg-type]
                out_features=cfg.gate_up_out,
                input_features=cfg.hidden_size,
                block_size=cfg.block_size,
                out_dtype=cfg.logical_dtype,
                expected_tiles=expected_tiles,
                gather_free=True,
                compile_fn=cfg.compile_fn,
            )
        if gluon_plan.down_schedule is not None:
            compiled["trellis_gluon_w8a8_down"] = _amd_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.down_schedule,  # type: ignore[arg-type]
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

        if gluon_plan.up_schedule is not None:
            compiled["trellis_gluon_w8a8_up"] = _nvidia_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.up_schedule,  # type: ignore[arg-type]
                block_size=cfg.block_size,
                out_dtype=cfg.logical_dtype,
                gather_free=True,
                compile_fn=cfg.compile_fn,
            )
        if gluon_plan.down_schedule is not None:
            compiled["trellis_gluon_w8a8_down"] = _nvidia_gluon.compile_moe_gluon_w8a8(
                cfg.target,
                schedule=gluon_plan.down_schedule,  # type: ignore[arg-type]
                block_size=cfg.block_size,
                out_dtype=torch.float32,
                gather_free=False,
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
    bucket_block_m = decode_plan.bucket_block_m
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
    if cfg.accel.is_amd_hip:
        from ._amd import gemv_int8 as _amd_gemv_int8  # noqa: PLC0415

        amd_bucket_bm = bucket_block_m if batched else 1
        compiled["trellis_int8_gemv_up"] = _amd_gemv_int8.compile_moe_int8_gemv(
            cfg.target,
            schedule=decode_plan.up_schedule,  # type: ignore[arg-type]
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=False,
            is_splitk=cfg.is_splitk,
            bucket_block_m=amd_bucket_bm,
            compile_fn=cfg.compile_fn,
        )
        if (not batched) and (not cfg.is_splitk):
            compiled["trellis_int8_gemv_down_fused"] = _amd_gemv_int8.compile_moe_int8_down_fused(
                cfg.target,
                schedule=decode_plan.down_schedule,  # type: ignore[arg-type]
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
                schedule=decode_plan.down_schedule,  # type: ignore[arg-type]
                block_size=cfg.block_size,
                logical_dtype=cfg.logical_dtype,
                has_slot_map=cfg.has_slot_map,
                batched=batched,
                per_expert_input=True,
                is_splitk=True,
                bucket_block_m=amd_bucket_bm,
                compile_fn=cfg.compile_fn,
            )
    else:
        from ._nvidia import gemv_w8a8 as _nvidia_gemv_w8a8  # noqa: PLC0415

        compiled["trellis_w8a8_gemv_up"] = _nvidia_gemv_w8a8.compile_moe_w8a8_gemv(
            cfg.target,
            schedule=decode_plan.up_schedule,  # type: ignore[arg-type]
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=False,
            is_splitk=cfg.is_splitk,
            write_raw_int32=cfg.is_splitk,
            bucket_block_m=bucket_block_m,
            compile_fn=cfg.compile_fn,
        )
        compiled["trellis_w8a8_gemv_down"] = _nvidia_gemv_w8a8.compile_moe_w8a8_gemv(
            cfg.target,
            schedule=decode_plan.down_schedule,  # type: ignore[arg-type]
            block_size=cfg.block_size,
            logical_dtype=cfg.logical_dtype,
            has_slot_map=cfg.has_slot_map,
            batched=batched,
            per_expert_input=True,
            is_splitk=cfg.is_splitk,
            write_raw_int32=True,
            bucket_block_m=bucket_block_m,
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
        compiled["bucket"] = _compile_kernel(
            cfg,
            _routing_triton.moe_bucket_tokens_kernel,
            constexprs={
                "block_p": triton.next_power_of_2(max(16, num_pairs)),
                "block_m": bucket_block_m,
                "has_slot_map": cfg.has_slot_map,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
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
        )
        if plan.kind == "w8a8_decode":
            assert plan.decode_plan is not None
            return _compile_trellis_w8a8_decode(
                cfg, rows=plan.chunk_rows, decode_plan=plan.decode_plan
            )
        return _compile_trellis_prefill(cfg, plan.chunk_rows)

    bytes_per_pair = _schedule.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        gate_up_out=cfg.gate_up_out,
        logical_elem_bytes=cfg.logical_dtype.itemsize,
    )
    regime, chunk_rows = _schedule.select_moe_execution_regime(cfg.rows, cfg.top_k, bytes_per_pair)
    if regime == "prefill":
        compiled = _compile_int8_prefill(cfg, chunk_rows)
        if cfg.accel.is_nvidia_cuda:
            compiled.update(
                _compile_nvidia_int8_dp4a_gemv(
                    cfg,
                    regime="prefill",
                    rows=cfg.rows,
                    chunk_rows=chunk_rows,
                    include_utilities=True,
                )
            )
        return compiled
    batched = regime == "batched"
    num_pairs = chunk_rows * cfg.top_k
    compiled = _compile_int8_decode(cfg, batched=batched, rows=chunk_rows, num_pairs=num_pairs)
    if batched:
        compiled["bucket"] = _compile_kernel(
            cfg,
            _routing_triton.moe_bucket_tokens_kernel,
            constexprs={
                "block_p": triton.next_power_of_2(max(16, num_pairs)),
                "block_m": _schedule.BATCH_BLOCK_M,
                "has_slot_map": cfg.has_slot_map,
            },
            overrides={"expert_to_slot_ptr": _opt_ptr(cfg.has_slot_map, "*i64")},
        )
    return compiled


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
    resolved_gate_bound, resolved_up_bound = validate_moe_activation_bounds(
        activation_fn, gate_bound, up_bound
    )
    accel = AcceleratorTarget.from_compiler_target(target)
    _ops.validate_named_weight_format(
        weight_format,
        group_size=resolved_group_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        accel=accel,
        block_size=block_size,
    )
    activation = _ActivationConfig(
        activation_fn=activation_fn,
        up_first=up_first,
        gate_bound=resolved_gate_bound,
        up_bound=resolved_up_bound,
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

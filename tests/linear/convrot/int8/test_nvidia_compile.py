"""Offline compilation checks for kernels moved behind the NVIDIA implementation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any

import pytest
import torch
import triton
from _compile_matrix import arch_cases, arch_covering_params, select_covering_cases
from _compile_resources import compile_and_assert_zero_spills, cuda_target
from triton.compiler import ASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.ops._linear.convrot.int8 import _compile as int8_compile
from piper_kernels.ops._linear.convrot.int8 import kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import kernels as nv_kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nvidia_tuning
from piper_kernels.weights._convrot.int8 import kernels as kernels_weights

# Consumer SM86/SM89/SM120 cap one block's dynamic shared memory at 99 KiB.
_SHARED_MEMORY_LIMIT = 99 * 1024
_TMA_A = f"tensordesc<i8[128,64],{gl.NVMMASharedLayout.get_default_for([128, 64], gl.int8)!r}>"
_TMA_B = f"tensordesc<i8[256,64],{gl.NVMMASharedLayout.get_default_for([256, 64], gl.int8)!r}>"


def _fill[V](names: str, val: V) -> dict[str, V]:
    return dict.fromkeys(names.split(), val)


_SWIGLU_SCALARS = _fill("gate_bound up_bound gate_alpha up_bias", "fp32")
_PREP_SCALARS = {**_SWIGLU_SCALARS, "input_softcap": "fp32"}
_TMA_BASE_ALIGNED = ("output_ptr", "input_scale_ptr", "weight_scale_ptr", "bias_ptr")
_SECOND_ALIGNED = ("second_scale_ptr", "second_bias_ptr")
_RESIDUAL_ALIGNED = (
    *_TMA_BASE_ALIGNED,
    "residual_base_ptr",
    "residual_gate_ptr",
    "residual_indices_ptr",
    "residual_reusable_gate_ptr",
)
_PREP_BASE_CONSTEXPRS: dict[str, object] = {
    "group_size": 256,
    "accelerator_backend": "cuda",
    "up_first": False,
}


def _arch_spec_params[T](
    cases: Sequence[T],
    *,
    primary: int | None = None,
    split: Sequence[int] = (),
    canaries: Sequence[tuple[int, T]] = (),
    id_fn: Callable[[int, T], str] | None = None,
) -> list[object]:
    return [
        pytest.param(a, c, id=None if id_fn is None else id_fn(a, c))
        for a, c in arch_cases(cases, primary=primary, split=split, canaries=canaries)
    ]


def _div16_attrs(kernel: Any, names: Iterable[str]) -> dict[tuple[int], list[list[object]]]:
    return {(kernel.arg_names.index(n),): [["tt.divisibility", 16]] for n in names}


def _matmul_sig(out: str, b0: str, b1: str) -> dict[str, str]:
    return {
        **_fill("input_ptr weight_ptr second_weight_ptr", "*i8"),
        "output_ptr": out,
        **_fill("input_scale_ptr weight_scale_ptr second_scale_ptr", "*fp32"),
        "bias_ptr": b0,
        "second_bias_ptr": b1,
        **_fill("m n k output_row_stride", "i32"),
    }


def _residual_tail_sig(out: str) -> dict[str, str]:
    return {
        **_fill("residual_base_ptr residual_gate_ptr residual_reusable_gate_ptr", out),
        "residual_indices_ptr": "*i64",
        **_fill("residual_row_offset residual_gate_rows residual_reusable_gate_rows", "i32"),
    }


def _residual_constexprs(stride: int, reusable: bool, py_idx: bool) -> dict[str, object]:
    return {
        "residual_gate_row_stride": stride,
        "residual_reusable_gate_row_stride": stride if reusable else 0,
        "residual_has_reusable_update": reusable,
        "residual_python_indexing": py_idx,
    }


def _tma_source(
    kernel: Any,
    descs: dict[str, str],
    out: str,
    bias: str,
    extra_sig: dict[str, str],
    aligned: Iterable[str],
    constexprs: dict[str, object],
) -> GluonASTSource:
    sig = {
        **descs,
        "output_ptr": out,
        **_fill("input_scale_ptr weight_scale_ptr", "*fp32"),
        "bias_ptr": bias,
        **extra_sig,
    }
    return GluonASTSource(kernel, sig, attrs=_div16_attrs(kernel, aligned), constexprs=constexprs)


def _rotate_quantize_rows_source(
    arch: int,
    *,
    dtype: str,
    chunk_size: int,
    num_chunks: int,
    group_size: int,
    activation: str | None,
    static: bool = False,
    has_softcap: bool = False,
) -> ASTSource:
    sig = {
        "x_ptr": dtype,
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "row_width": "i32",
        **({"static_scale_ptr": "*fp32"} if static else {}),
        **_PREP_SCALARS,
    }
    ce: dict[str, object] = {
        **_PREP_BASE_CONSTEXPRS,
        "chunk_size": chunk_size,
        "num_chunks": num_chunks,
        "group_size": group_size,
        "activation_fn": activation,
        "is_clamped": False,
        "has_affine": False,
        "has_softcap": has_softcap,
        "rows": None,
        "pdl_launch_dependents": arch >= 100,
        **({} if static else {"static_scale_ptr": None}),
    }
    return ASTSource(
        kernels_weights.convrot_int8_rotate_quantize_rows_kernel,
        sig,
        constexprs=ce,
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )


def _assert_warp32_prep(
    compiled: triton.compiler.CompiledKernel,
    arch: int,
    *,
    static: bool = False,
) -> None:
    assert compiled.asm["cubin"]
    assert "shfl.sync.bfly.b32" in compiled.asm["ptx"]
    assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) is (arch >= 100)
    assert compiled.metadata.shared <= 64
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


def _assert_gemm_zero_spills(
    arch: int,
    source: ASTSource | GluonASTSource,
    options: dict[str, object],
    *,
    require_tma: bool = False,
    context: object = "",
) -> None:
    compiled = compile_and_assert_zero_spills(source, cuda_target(arch), options, context=context)
    assert compiled.asm["cubin"]
    assert "mma.sync" in compiled.asm["ptx"]
    if require_tma:
        assert "cp.async.bulk.tensor" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SHARED_MEMORY_LIMIT


def _assert_wide_k_prep(
    kind: str,
    arch: int,
    dtype: str,
    activation: str | None,
    *,
    static: bool = False,
    param: bool = False,
    has_softcap: bool = False,
) -> None:
    ce: dict[str, object] = {
        **_PREP_BASE_CONSTEXPRS,
        "activation_fn": activation,
        "is_clamped": param,
        "has_affine": param,
        "has_softcap": has_softcap,
        "use_warp32": True,
    }
    if kind == "split_k":
        out_sig = (
            {"q_out_ptr": "*i8", **_fill("scale_out_ptr static_scale_ptr", "*fp32")}
            if static
            else _fill("rot_out_ptr partial_amax_ptr", "*fp32")
        )
        nulls = _fill(
            "rot_out_ptr partial_amax_ptr"
            if static
            else "q_out_ptr scale_out_ptr static_scale_ptr",
            None,
        )
        k_fn = kernels_weights.convrot_int8_rotate_quantize_split_k_kernel
        sig = {
            "x_ptr": dtype,
            **out_sig,
            **_fill("rows row_width num_tiles", "i32"),
            **_PREP_SCALARS,
        }
        ce.update({**nulls, "block_k": 1024, "has_static_scale": static})
        warps = 4
    else:
        k_fn = kernels_weights.convrot_int8_rotate_quantize_streaming_rows_kernel
        sig = {
            "x_ptr": dtype,
            "q_out_ptr": "*i8",
            "scale_out_ptr": "*fp32",
            **_fill("rows row_width", "i32"),
            **_PREP_SCALARS,
        }
        ce["block_k"] = 2048
        warps = 8
    compiled = compile_and_assert_zero_spills(
        ASTSource(k_fn, sig, constexprs=ce), cuda_target(arch), {"num_warps": warps}
    )
    assert compiled.asm["cubin"]
    if kind == "split_k" and static:
        assert "tt.reduce" not in compiled.asm["ttir"]


_WIDE_K_SPLITK_CASES = (
    ("split_k", "*bf16", None, False, False),
    ("split_k", "*bf16", None, True, False),
    ("split_k", "*bf16", "swiglu", True, False),
    ("split_k", "*bf16", "swiglu", False, False),
    ("split_k", "*fp16", "gelu_tanh", False, False),
    ("split_k", "*fp16", "gelu_tanh", True, False),
)
_WIDE_K_STREAM_CASES = (
    ("streaming", "*bf16", None, False, False),
    ("streaming", "*bf16", "swiglu", False, False),
    ("streaming", "*fp16", "gelu_tanh", False, False),
)


@pytest.mark.parametrize(
    ("architecture", "spec"),
    [
        *_arch_spec_params(
            _WIDE_K_SPLITK_CASES,
            primary=120,
            canaries=[
                (80, _WIDE_K_SPLITK_CASES[2]),
                (89, _WIDE_K_SPLITK_CASES[4]),
                (121, _WIDE_K_SPLITK_CASES[3]),
            ],
        ),
        *_arch_spec_params(
            _WIDE_K_STREAM_CASES,
            primary=120,
            canaries=[(80, _WIDE_K_STREAM_CASES[1]), (121, _WIDE_K_STREAM_CASES[1])],
        ),
        pytest.param(120, ("split_k", "*bf16", "swiglu", False, True), id="param-splitk"),
        pytest.param(120, ("streaming", "*bf16", "swiglu", False, True), id="param-streaming"),
    ],
)
def test_nvidia_wide_k_preparation_compiles_without_spills(
    architecture: int, spec: tuple[str, str, str | None, bool, bool]
) -> None:
    kind, dtype, activation, static, param = spec
    _assert_wide_k_prep(kind, architecture, dtype, activation, static=static, param=param)


@pytest.mark.parametrize("architecture", [80, 89, 120])
def test_nvidia_split_k_quantize_rows_compiles_without_spills(architecture: int) -> None:
    src = ASTSource(
        kernels_weights.convrot_int8_quantize_split_k_rows_kernel,
        {
            **_fill("rot_ptr partial_amax_ptr scale_out_ptr", "*fp32"),
            "q_out_ptr": "*i8",
            **_fill("rows row_width num_tiles", "i32"),
        },
        constexprs={"block_k": 1024, "reduce_block": 256, "accelerator_backend": "cuda"},
    )
    assert compile_and_assert_zero_spills(src, cuda_target(architecture), {"num_warps": 4}).asm[
        "cubin"
    ]


@pytest.mark.parametrize(
    ("architecture", "activation", "has_softcap"),
    [
        pytest.param(120, "relu2", False, id="sm120-relu2"),
        pytest.param(120, "relu2", True, id="sm120-relu2-softcap"),
        pytest.param(120, "gelu", False, id="sm120-gelu"),
        pytest.param(120, "gelu", True, id="sm120-gelu-exact-softcap"),
        pytest.param(120, "gelu_tanh", True, id="sm120-gelu-softcap"),
        pytest.param(80, "relu2", True, id="sm80-relu2-softcap"),
        pytest.param(80, "gelu", False, id="sm80-gelu"),
        pytest.param(89, "gelu_tanh", True, id="sm89-gelu-softcap"),
    ],
)
def test_nvidia_preparation_relu2_and_softcap_compile_without_spills(
    architecture: int, activation: str, has_softcap: bool
) -> None:
    """Cover fused, split-K, and streaming preparation for relu2 and input_softcap."""
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"), in_features=5376
    )
    src = _rotate_quantize_rows_source(
        architecture,
        dtype="*bf16",
        chunk_size=2048,
        num_chunks=3,
        group_size=256,
        activation=activation,
        has_softcap=has_softcap,
    )
    compiled = compile_and_assert_zero_spills(
        src, cuda_target(architecture), {"num_warps": plan.fused_num_warps}
    )
    assert compiled.asm["cubin"]
    if has_softcap:
        assert "tanh.approx.f32" in compiled.asm["ptx"]
    if architecture == 120:
        for kind in ("split_k", "streaming"):
            _assert_wide_k_prep(kind, architecture, "*bf16", activation, has_softcap=has_softcap)


def _tma_matmul_source(
    *,
    output: str,
    bias: str,
    paired: bool,
    stages: int,
    tail_refills: int,
    group_m: int,
    div_stride: bool,
    second_bias: str = "*fp32",
) -> GluonASTSource:
    aligned = [
        *_TMA_BASE_ALIGNED,
        *_SECOND_ALIGNED,
        *(("output_row_stride",) if div_stride else ()),
    ]
    return _tma_source(
        nv_kernels.int8_tma_gemm_nvidia_kernel,
        {
            "input_descriptor": _TMA_A,
            "weight_descriptor": _TMA_B,
            "second_weight_descriptor": _TMA_B,
        },
        output,
        bias,
        {
            "second_scale_ptr": "*fp32",
            "second_bias_ptr": second_bias,
            **_fill("m n output_row_stride full_groups", "i32"),
        },
        aligned,
        {
            "stages": stages,
            "tail_refills": tail_refills,
            "group_m": group_m,
            "has_bias": True,
            "paired": paired,
            "second_has_bias": paired,
        },
    )


def _gemm_source_from_cfg(
    cfg: TileConfig,
    *,
    specialize_m: bool,
    explicit_bias_fma: bool,
    output: str,
    biases: tuple[str, str],
    paired: bool,
    aligned_m: bool,
    aligned_nk: bool,
    group_m_override: int | None = None,
    triton_ptr_attrs: bool = False,
) -> tuple[ASTSource | GluonASTSource, dict[str, object]]:
    variant = cfg.variant or "triton"
    gm = cfg.group_size_m if (variant != "triton" or group_m_override is None) else group_m_override
    if variant == "gluon_tma":
        return _tma_matmul_source(
            output=output,
            bias=biases[0],
            second_bias=biases[1],
            paired=paired,
            stages=cfg.num_stages,
            tail_refills=0,
            group_m=gm,
            div_stride=aligned_nk,
        ), {"num_warps": cfg.num_warps}
    sig = _matmul_sig(output, biases[0], biases[1])
    tile: dict[str, object] = {
        "block_m": cfg.block_m,
        "block_n": cfg.block_n,
        "block_k": cfg.block_k,
        "group_m": gm,
        "has_bias": True,
        "paired": paired,
        "second_has_bias": paired,
    }
    if variant == "gluon_async_copy":
        k = nv_kernels.int8_async_copy_gemm_nvidia_kernel
        return GluonASTSource(
            k,
            sig,
            attrs=_div16_attrs(k, ("input_ptr", "weight_ptr", "second_weight_ptr", "k")),
            constexprs={
                **tile,
                "stages": cfg.num_stages,
                "warps_m": cfg.block_m // 64,
                "warps_n": cfg.block_n // 64,
                "whole_k_tiles": aligned_nk,
            },
        ), {"num_warps": cfg.num_warps}
    attrs: dict[tuple[int], list[list[object]]] = (
        {(i,): [["tt.divisibility", 16]] for i in (*range(9), 11, *((10,) if aligned_nk else ()))}
        if triton_ptr_attrs
        else {}
    )
    return ASTSource(
        kernels.int8_gemm_kernel,
        sig,
        attrs=attrs,
        constexprs={
            **tile,
            "aligned_m": aligned_m,
            "aligned_nk": aligned_nk,
            "explicit_bias_fma": explicit_bias_fma,
            "per_tile_tail": bool(gm) or not specialize_m,
            "accumulator_seed": 0,
        },
    ), {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages}


def _compile_plan_matmul(
    plan: Any,
    arch: int,
    *,
    output: str,
    biases: tuple[str, str],
    paired: bool,
    aligned_nk: bool,
    group_m: int,
) -> triton.compiler.CompiledKernel:
    cfg = TileConfig(
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        num_warps=plan.gemm_num_warps,
        num_stages=plan.gemm_num_stages,
        group_size_m=plan.gemm_group_m,
        variant=plan.gemm_kernel,
    )
    source, options = _gemm_source_from_cfg(
        cfg,
        specialize_m=plan.gemm_specialize_m,
        explicit_bias_fma=plan.gemm_explicit_bias_fma,
        output=output,
        biases=biases,
        paired=paired,
        aligned_m=False,
        aligned_nk=aligned_nk,
        group_m_override=group_m,
    )
    compiled = triton.compile(source, target=cuda_target(arch), options=options)
    if plan.gemm_kernel == "gluon_tma":
        assert "cp.async.bulk.tensor" in compiled.asm["ptx"]
    return compiled


@pytest.mark.parametrize(
    ("architecture", "aligned_nk", "baseline"),
    [
        *arch_covering_params([(False, False), (True, False)], primary=120, split=(80, 89)),
        pytest.param(120, False, True, id="sm120-baseline-unaligned"),
        pytest.param(120, True, True, id="sm120-baseline-aligned"),
    ],
)
def test_nvidia_paired_projection_compiles_to_matrix_instructions(
    architecture: int, aligned_nk: bool, baseline: bool
) -> None:
    selected = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"), in_features=512
    )
    plan = (
        replace(
            selected,
            gemm_kernel="triton",
            gemm_block_m=128,
            gemm_block_n=256,
            gemm_block_k=128,
            gemm_num_warps=8,
            gemm_num_stages=3,
            gemm_group_m=16,
            triton_specialize_m=True,
            triton_explicit_bias_fma=False,
            allow_dp4a_gemv=False,
        )
        if baseline
        else selected
    )
    compiled = _compile_plan_matmul(
        plan,
        architecture,
        output="*fp16",
        biases=("*fp16", "*fp32"),
        paired=True,
        aligned_nk=aligned_nk,
        group_m=16,
    )
    assert "mma.sync" in compiled.asm["ptx"]


# Auto-cover every unique sm80/sm86 baseline GEMM tile (including (8192, 8192) wide Gluon).
_SM80_TUNING = nvidia_tuning.ARCH_TUNINGS["sm80"]
_SM8X_SHAPES = sorted(
    select_covering_cases(
        [
            (r, n)
            for n in (64, 256, 1024, 4096, 8192)
            for r in (16, 32, 64, 128, 256, 512, 1024, 8192)
        ],
        lambda s: nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget("cuda", "sm80"), in_features=5376, rows=s[0], out_features=s[1]
        ),
    ),
    key=lambda s: (
        nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget("cuda", "sm80"), in_features=5376, rows=s[0], out_features=s[1]
        ).gemm_kernel
        != "triton",
        s[0] * s[1],
    ),
)


def _sm8x_id(a: int, c: tuple[int, int, bool]) -> str:
    return f"sm{a}-{c[0]}x{c[1]}-{'aligned' if c[2] else 'unaligned'}"


_SM8X_SCHEDULE_COMPILE_CASES = [
    *arch_covering_params(
        [(*s, i % 3 == 1) for i, s in enumerate(_SM8X_SHAPES)],
        primary=89,
        canaries=[(89, (*_SM8X_SHAPES[-1], False))],
        id_fn=_sm8x_id,
    ),
    *arch_covering_params(
        [(*s, i % 3 != 1) for i, s in enumerate(_SM8X_SHAPES)],
        split=(80, 120),
        both=(-1,),
        canaries=[(86, (*_SM8X_SHAPES[-1], True))],
        id_fn=_sm8x_id,
    ),
]


def test_sm8x_schedule_compile_matrix_covers_all_sm80_tiles() -> None:
    """Guard that _SM8X_SCHEDULE_COMPILE_CASES hits every unique sm80/sm86 GEMM tile."""
    expected = {
        (e.config.variant, e.config.block_m, e.config.block_n) for e in _SM80_TUNING.gemm.tiles
    }
    covered = {
        (p.gemm_kernel, p.gemm_block_m, p.gemm_block_n)
        for r, n in _SM8X_SHAPES
        for p in (
            nvidia_backend.BACKEND.select_execution_plan(
                AcceleratorTarget("cuda", "sm80"), in_features=5376, rows=r, out_features=n
            ),
        )
    }
    assert expected <= covered
    last_plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm80"),
        in_features=5376,
        rows=_SM8X_SHAPES[-1][0],
        out_features=_SM8X_SHAPES[-1][1],
    )
    assert last_plan.gemm_kernel == "gluon_async_copy"


@pytest.mark.parametrize(
    ("architecture", "rows", "out_features", "aligned"), _SM8X_SCHEDULE_COMPILE_CASES
)
def test_sm8x_schedules_compile_within_consumer_shared_memory(
    architecture: int, rows: int, out_features: int, aligned: bool
) -> None:
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm80"), in_features=5376, rows=rows, out_features=out_features
    )
    compiled = _compile_plan_matmul(
        plan,
        architecture,
        output="*bf16",
        biases=("*bf16", "*bf16"),
        paired=False,
        aligned_nk=aligned,
        group_m=plan.gemm_group_m,
    )
    assert "mma.sync" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SHARED_MEMORY_LIMIT


_TMA_SCHEDULES = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2))


@pytest.mark.parametrize(
    "spec",
    [
        *(
            (("*bf16", "*fp16")[(int(p) + i) % 2], p, st, tr, True)
            for p in (False, True)
            for i, (st, tr) in enumerate(_TMA_SCHEDULES)
        ),
        ("*fp32", False, 1, 0, True),
        ("*fp32", False, 3, 1, True),
        ("*fp32", True, 2, 0, True),
        ("*fp32", True, 3, 2, True),
        ("*bf16", False, 3, 1, False),
        ("*fp16", True, 3, 1, False),
        ("*fp32", False, 3, 1, False),
        ("*fp32", True, 3, 1, False),
    ],
)
def test_sm120_tma_plain_and_paired_kernels_compile_without_spills(
    spec: tuple[str, bool, int, int, bool],
) -> None:
    out, paired, st, tr, div = spec
    src = _tma_matmul_source(
        output=out,
        bias="*fp32",
        paired=paired,
        stages=st,
        tail_refills=tr,
        group_m=16,
        div_stride=div,
    )
    _assert_gemm_zero_spills(120, src, {"num_warps": 8}, require_tma=True)


def _build_autotuned_nvidia_gemm_tile_cases() -> list[object]:
    """Cover every unique sm89/sm120 production GEMM tile at tail pressure + 1 aligned per kind."""
    params: list[object] = []
    for arch, key in ((89, "sm89"), (120, "sm120")):
        seen: set[str] = set()
        target = AcceleratorTarget("cuda", key)
        for cfg in dict.fromkeys(e.config for e in nvidia_tuning.ARCH_TUNINGS[key].gemm.tiles):
            variant = cfg.variant or "triton"
            modes = [False, True] if variant not in seen else [False]
            seen.add(variant)
            spec_m, fma = (
                nvidia_tuning.triton_tile_options(target, cfg.group_size_m)
                if variant == "triton"
                else (False, True)
            )
            tags = ("-specm" if spec_m else "") + ("-fma" if fma else "")
            for al in modes:
                suf = "aligned" if al else "tail"
                cid = (
                    f"{key}-{variant}-{cfg.block_m}x{cfg.block_n}x{cfg.block_k}"
                    f"-w{cfg.num_warps}-s{cfg.num_stages}-g{cfg.group_size_m}{tags}-{suf}"
                )
                params.append(pytest.param(arch, key, cfg, al, id=cid))
    return params


@pytest.mark.parametrize(
    ("architecture", "arch_key", "cfg", "aligned_nk"), _build_autotuned_nvidia_gemm_tile_cases()
)
def test_autotuned_nvidia_production_gemm_tiles_compile_without_spills(
    architecture: int, arch_key: str, cfg: TileConfig, aligned_nk: bool
) -> None:
    """Verify every autotuned sm89/sm120 production GEMM tile compiles with zero spill stores."""
    target = AcceleratorTarget("cuda", arch_key)
    variant = cfg.variant or "triton"
    spec_m, fma = (
        nvidia_tuning.triton_tile_options(target, cfg.group_size_m)
        if variant == "triton"
        else (False, True)
    )
    source, options = _gemm_source_from_cfg(
        cfg,
        specialize_m=spec_m,
        explicit_bias_fma=fma,
        output="*bf16",
        biases=("*bf16", "*bf16"),
        paired=False,
        aligned_m=spec_m and aligned_nk,
        aligned_nk=aligned_nk,
        triton_ptr_attrs=True,
    )
    _assert_gemm_zero_spills(architecture, source, options, context=(arch_key, cfg, aligned_nk))


@pytest.mark.parametrize(
    "spec",
    [
        *(
            (("*bf16", "*fp16")[(b + r + p) % 2], b, r, p, 3, 1)
            for b in (False, True)
            for r in (False, True)
            for p in (False, True)
        ),
        ("*bf16", True, True, True, 1, 0),
        ("*fp16", True, True, True, 2, 0),
        ("*bf16", True, True, True, 3, 0),
        ("*bf16", True, True, True, 3, 2),
    ],
)
def test_sm120_tma_residual_compiles_without_spills(
    spec: tuple[str, bool, bool, bool, int, int],
) -> None:
    out, has_bias, reusable, py_idx, st, tr = spec
    src = _tma_source(
        nv_kernels.int8_tma_residual_gemm_nvidia_kernel,
        {"input_descriptor": _TMA_A, "weight_descriptor": _TMA_B},
        out,
        "*fp32" if has_bias else out,
        {**_fill("m n full_groups", "i32"), **_residual_tail_sig(out)},
        _RESIDUAL_ALIGNED,
        {
            "stages": st,
            "tail_refills": tr,
            "group_m": 16,
            "has_bias": has_bias,
            **_residual_constexprs(5376, reusable, py_idx),
        },
    )
    _assert_gemm_zero_spills(120, src, {"num_warps": 8}, require_tma=True)


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(("*bf16", (False, False), 3, 1, True, False), id="bf16-no-bias"),
        pytest.param(("*fp16", (True, False), 3, 1, True, False), id="fp16-up-bias"),
        pytest.param(("*bf16", (False, True), 3, 1, True, False), id="bf16-gate-bias"),
        pytest.param(("*fp16", (True, True), 3, 1, True, False), id="fp16-both-biases"),
        pytest.param(("*bf16", (True, True), 1, 0, True, False), id="bf16-s1-t0"),
        pytest.param(("*fp16", (True, True), 2, 0, True, False), id="fp16-s2-t0"),
        pytest.param(("*bf16", (True, True), 3, 0, True, False), id="bf16-s3-t0"),
        pytest.param(("*bf16", (True, True), 3, 2, True, False), id="bf16-s3-t2"),
        pytest.param(("*bf16", (True, True), 3, 1, False, False), id="bf16-ragged-stride"),
        pytest.param(("*bf16", (True, True), 3, 1, True, True), id="param-bf16-aligned-stride"),
        pytest.param(("*fp16", (True, True), 3, 1, False, True), id="param-fp16-ragged-stride"),
    ],
)
def test_sm120_tma_swiglu_compiles_without_spills(
    spec: tuple[str, tuple[bool, bool], int, int, bool, bool],
) -> None:
    out, (hb, shb), st, tr, div, param = spec
    aligned = [*_TMA_BASE_ALIGNED, *_SECOND_ALIGNED, *(("output_row_stride",) if div else ())]
    src = _tma_source(
        nv_kernels.int8_tma_swiglu_gemm_nvidia_kernel,
        _fill("input_descriptor weight_descriptor second_weight_descriptor", _TMA_A),
        out,
        "*fp32" if hb else out,
        {
            "second_scale_ptr": "*fp32",
            "second_bias_ptr": "*fp16" if shb else out,
            **_fill("m n output_row_stride full_groups", "i32"),
            **_SWIGLU_SCALARS,
        },
        aligned,
        {
            "stages": st,
            "tail_refills": tr,
            "group_m": 16,
            "has_bias": hb,
            "second_has_bias": shb,
            "is_clamped": param,
            "has_affine": param,
        },
    )
    _assert_gemm_zero_spills(120, src, {"num_warps": 8}, require_tma=True)


_SWIGLU_TILE = (
    nv_kernels.ASYNC_COPY_SWIGLU_BLOCK_N,
    nv_kernels.ASYNC_COPY_SWIGLU_WARPS_M,
    nv_kernels.ASYNC_COPY_WARPS_N,
)
_SWIGLU_VARIANTS = (
    (128, 3, "*bf16", (False, False), True, True),
    (128, 3, "*fp16", (True, False), False, True),
    (128, 3, "*bf16", (False, True), True, False),
    (128, 3, "*fp16", (True, True), False, False),
    (256, 4, "*fp16", (False, False), False, False),
    (256, 4, "*bf16", (True, False), True, False),
    (256, 4, "*fp16", (False, True), False, True),
    (256, 4, "*bf16", (True, True), False, False),
)


def _swiglu_spec(
    bm: int,
    st: int,
    out: str,
    b: tuple[bool, bool] = (True, True),
    kt: bool = True,
    ds: bool = True,
    gm: int = 8,
    param: bool = False,
    tile: tuple[int, int, int] = _SWIGLU_TILE,
) -> tuple[Any, ...]:
    return (bm, st, out, b, kt, ds, gm, param, tile)


def _build_async_copy_swiglu_cases() -> list[object]:
    sched = tuple(
        _swiglu_spec(*r)
        for r in ((128, 3, "*bf16"), (128, 4, "*fp16"), (256, 3, "*bf16"), (256, 4, "*fp16"))
    )
    var = tuple(_swiglu_spec(*v) for v in _SWIGLU_VARIANTS)
    ung = tuple(
        _swiglu_spec(bm, st, "*fp16", kt=False, ds=False, gm=0) for bm, st in ((128, 3), (256, 4))
    )
    ao = ((80, "*fp16"), (89, "*bf16"), (120, "*fp16"), (86, "*bf16"))
    return [
        *_arch_spec_params(
            sched,
            primary=89,
            split=(80, 120),
            canaries=[(86, _swiglu_spec(256, 4, "*bf16"))],
            id_fn=lambda a, c: f"sched-sm{a}-{c[0]}x{c[1]}-{c[2][1:]}",
        ),
        *_arch_spec_params(
            var,
            primary=89,
            canaries=[(80, var[1]), (80, var[-1]), (120, var[2]), (120, var[-1]), (86, var[-1])],
            id_fn=lambda a, c: (
                f"var-sm{a}-{c[0]}x{c[1]}-{c[2][1:]}-b{int(c[3][0])}{int(c[3][1])}-k{int(c[4])}-s{int(c[5])}"
            ),
        ),
        *_arch_spec_params(
            ung, primary=89, split=(80, 120), id_fn=lambda a, c: f"ungrouped-sm{a}-{c[0]}x{c[1]}"
        ),
        *(
            pytest.param(a, _swiglu_spec(128, 3, o, param=True), id=f"param-sm{a}-{o[1:]}")
            for a, o in ao
        ),
        *(
            pytest.param(
                a, _swiglu_spec(128, 3, o, gm=16, tile=(128, 2, 4)), id=f"wide128-sm{a}-{o[1:]}"
            )
            for a, o in ao
        ),
    ]


@pytest.mark.parametrize(("architecture", "spec"), _build_async_copy_swiglu_cases())
def test_async_copy_swiglu_compiles_without_spills(
    architecture: int, spec: tuple[Any, ...]
) -> None:
    bm, st, out, (hb, shb), kt, ds, gm, param, (bn, wm, wn) = spec
    k = nv_kernels.int8_async_copy_swiglu_gemm_nvidia_kernel
    aligned = [
        "input_ptr",
        "weight_ptr",
        "second_weight_ptr",
        "k",
        *(("output_row_stride",) if ds else ()),
    ]
    src = GluonASTSource(
        k,
        {**_matmul_sig(out, "*fp32" if hb else out, "*fp16" if shb else out), **_SWIGLU_SCALARS},
        attrs=_div16_attrs(k, aligned),
        constexprs={
            "block_m": bm,
            "block_k": 64,
            "stages": st,
            "group_m": gm,
            "has_bias": hb,
            "second_has_bias": shb,
            "whole_k_tiles": kt,
            "is_clamped": param,
            "has_affine": param,
            "block_n": bn,
            "warps_m": wm,
            "warps_n": wn,
        },
    )
    _assert_gemm_zero_spills(
        architecture, src, {"num_warps": nv_kernels.ASYNC_COPY_SWIGLU_NUM_WARPS}
    )


def _compile_nvidia_splitk_kernel(
    arch: int,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    output_ty: str = "*bf16",
    bias_ty: str | None = None,
    paired: bool = False,
    second_bias_ty: str | None = None,
) -> triton.compiler.CompiledKernel:
    target = cuda_target(arch)
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget.from_compiler_target(target),
        in_features=in_features,
        rows=rows,
        out_features=out_features,
    )
    assert plan.gemm_kernel == "triton"
    shb = paired and second_bias_ty is not None
    div = [
        *range(11),
        *((12,) if out_features % 16 == 0 else ()),
        *((13,) if in_features % 16 == 0 else ()),
        *((15,) if (out_features * (2 if paired else 1)) % 16 == 0 else ()),
    ]
    src = ASTSource(
        kernels.int8_gemm_splitk_kernel,
        {
            **_matmul_sig(
                output_ty,
                output_ty if bias_ty is None else bias_ty,
                second_bias_ty if shb and second_bias_ty else output_ty,
            ),
            **_fill("partial_ptr done_cnt_ptr", "*i32"),
            "split_k": "i32",
        },
        attrs={(i,): [["tt.divisibility", 16]] for i in div},
        constexprs={
            "block_m": plan.gemm_block_m,
            "block_n": plan.gemm_block_n,
            "block_k": plan.gemm_block_k,
            "has_bias": bias_ty is not None,
            "paired": paired,
            "second_has_bias": shb,
            "aligned_nk": out_features % plan.gemm_block_n == 0
            and in_features % plan.gemm_block_k == 0,
            "explicit_bias_fma": plan.gemm_explicit_bias_fma,
            "accelerator_backend": "cuda",
            "accumulator_seed": 0,
        },
    )
    return compile_and_assert_zero_spills(
        src, target, {"num_warps": plan.gemm_num_warps, "num_stages": plan.gemm_num_stages}
    )


_SPLITK_CASES = (
    (False, 1, 512, 16384, None, None),
    (False, 1, 515, 16392, "*fp16", "*fp32"),
    (True, 1, 515, 16392, "*fp16", "*fp32"),
    (True, 1, 512, 16384, None, None),
)


@pytest.mark.parametrize(
    ("architecture", "spec"),
    [
        *_arch_spec_params(
            _SPLITK_CASES, primary=120, split=(89, 80), canaries=[(86, _SPLITK_CASES[2])]
        ),
        pytest.param(120, (False, 1, 5120, 5120, None, None), id="sm120-square-decode"),
    ],
)
def test_nvidia_splitk_kernels_compile_within_resources(
    architecture: int, spec: tuple[bool, int, int, int, str | None, str | None]
) -> None:
    paired, rows, out_f, in_f, bias_ty, sec_bias_ty = spec
    compiled = _compile_nvidia_splitk_kernel(
        architecture,
        rows=rows,
        out_features=out_f,
        in_features=in_f,
        bias_ty=bias_ty,
        paired=paired,
        second_bias_ty=sec_bias_ty if paired else None,
    )
    ptx = compiled.asm["ptx"]
    assert "mma.sync" in ptx
    if out_f % 16 == 0 and in_f % 16 == 0:
        assert "cp.async" in ptx
    assert compiled.metadata.shared <= _SHARED_MEMORY_LIMIT


@pytest.mark.parametrize("architecture", [87, 90, 100])
def test_nvidia_splitk_compile_rejects_unsupported_targets(architecture: int) -> None:
    with pytest.raises(ValueError, match="no optimized tuning"):
        _compile_nvidia_splitk_kernel(architecture, rows=1, out_features=512, in_features=16384)


_MULTI_PROJECTION_CONFIGS = (
    (1, 4, None, True),
    (2, 3, torch.float32, True),
    (4, 3, torch.float32, False),
    (4, 4, None, True),
)


def _multi_proj_id(a: int, c: tuple[int, int, torch.dtype | None, bool]) -> str:
    kind = "gemv" if c[0] <= 2 else "matmul"
    return f"sm{a}-{kind}-m{c[0]}-p{c[1]}{'-bias' if c[2] else ''}{'' if c[3] else '-tail'}"


@pytest.mark.parametrize(
    ("architecture", "spec"),
    _arch_spec_params(
        _MULTI_PROJECTION_CONFIGS,
        primary=120,
        split=(89, 80),
        canaries=[(86, _MULTI_PROJECTION_CONFIGS[1]), (121, _MULTI_PROJECTION_CONFIGS[2])],
        id_fn=_multi_proj_id,
    ),
)
def test_nvidia_multi_projection_compiles_without_spills(
    architecture: int, spec: tuple[int, int, torch.dtype | None, bool]
) -> None:
    rows, num_projs, bias_dtype, aligned_nk = spec
    compiled = int8_compile.compile_int8_multi_kernel(
        cuda_target(architecture),
        rows=rows,
        num_projs=num_projs,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        aligned_nk=aligned_nk,
        compile_fn=compile_and_assert_zero_spills,
    )
    if rows > 2:
        assert "mma.sync" in compiled.asm["ptx"]


_ASYNC_COPY_RESIDUAL_CASES = (
    (128, 128, 3, 8, False),
    (128, 128, 3, 8, True),
    (128, 256, 4, 16, False),
    (128, 256, 4, 16, True),
    (256, 128, 4, 8, False),
    (256, 128, 4, 8, True),
)


@pytest.mark.parametrize(
    ("architecture", "spec"),
    _arch_spec_params(
        _ASYNC_COPY_RESIDUAL_CASES,
        primary=89,
        canaries=[
            (80, _ASYNC_COPY_RESIDUAL_CASES[0]),
            (80, _ASYNC_COPY_RESIDUAL_CASES[3]),
            (80, _ASYNC_COPY_RESIDUAL_CASES[5]),
            (86, _ASYNC_COPY_RESIDUAL_CASES[3]),
        ],
        id_fn=lambda a, c: f"sm{a}-{c[0]}x{c[1]}-{'two-update' if c[4] else 'gated'}",
    ),
)
def test_async_copy_residual_compiles_without_spills(
    architecture: int, spec: tuple[int, int, int, int, bool]
) -> None:
    bm, bn, st, gm, reusable = spec
    k = nv_kernels.int8_async_copy_residual_gemm_nvidia_kernel
    wm, wn = bm // 64, bn // 64
    src = GluonASTSource(
        k,
        {
            **_fill("input_ptr weight_ptr", "*i8"),
            "output_ptr": "*bf16",
            **_fill("input_scale_ptr weight_scale_ptr bias_ptr", "*fp32"),
            **_fill("m n k", "i32"),
            **_residual_tail_sig("*bf16"),
        },
        attrs=_div16_attrs(k, ("input_ptr", "weight_ptr", "k")),
        constexprs={
            "block_m": bm,
            "block_n": bn,
            "block_k": 64,
            "stages": st,
            "group_m": gm,
            "warps_m": wm,
            "warps_n": wn,
            "has_bias": True,
            "whole_k_tiles": True,
            **_residual_constexprs(4096, reusable, True),
        },
    )
    _assert_gemm_zero_spills(architecture, src, {"num_warps": wm * wn})


@pytest.mark.parametrize(
    ("architecture", "paired", "k_masked"),
    arch_covering_params(
        [(p, km) for p in (False, True) for km in (False, True)],
        primary=120,
        split=(80, 89),
        canaries=[(86, (False, True)), (121, (False, False))],
    ),
)
def test_sm8x_dp4a_gemv_kernels_compile_without_spills(
    architecture: int, paired: bool, k_masked: bool
) -> None:
    target = cuda_target(architecture)

    def assert_dp4a(src: GluonASTSource) -> None:
        c = compile_and_assert_zero_spills(src, target, {"num_warps": nv_kernels.GEMV_WARPS_N})
        assert c.asm["cubin"]
        assert "dp4a.s32.s32" in c.asm["ptx"]
        assert c.metadata.shared == 0

    k = nv_kernels.int8_dp4a_gemv_nvidia_kernel
    assert_dp4a(
        GluonASTSource(
            k,
            {
                **_fill("x_u32_ptr w_u32_ptr second_w_u32_ptr", "*u32"),
                "output_ptr": "*bf16",
                **_fill("x_scale_ptr w_scale_ptr bias_ptr second_scale_ptr", "*fp32"),
                "second_bias_ptr": "*fp16" if paired else "*bf16",
                **_fill("m n k_vec output_row_stride", "i32"),
            },
            attrs=_div16_attrs(k, ("x_u32_ptr", "w_u32_ptr", "second_w_u32_ptr")),
            constexprs={
                "has_bias": True,
                "paired": paired,
                "second_has_bias": paired,
                "n_masked": k_masked,
                "k_masked": k_masked,
                "pdl_wait": architecture >= 120,
            },
        )
    )
    if not paired:
        mk = nv_kernels.int8_dp4a_multi_gemv_nvidia_kernel
        proj_tys = (("w", "*u32"), ("s", "*fp32"), ("b", "*fp32"), ("o", "*bf16"), ("n", "i32"))
        msig = {
            "x_u32_ptr": "*u32",
            "x_scale_ptr": "*fp32",
            **_fill("m k_vec", "i32"),
            **{f"{p}{i}{'' if p == 'n' else '_ptr'}": ty for i in range(4) for p, ty in proj_tys},
        }
        assert_dp4a(
            GluonASTSource(
                mk,
                msig,
                attrs=_div16_attrs(mk, ("x_u32_ptr", *(f"w{i}_ptr" for i in range(4)))),
                constexprs={
                    "num_projs": 4,
                    "bias_mask": 0b1011,
                    "k_masked": k_masked,
                    "pdl_wait": architecture >= 120,
                },
            )
        )


_WARP32_ROTATE_QUANTIZE_CONFIGS = (
    (256, 1, 16, "*bf16", None),
    (512, 1, 64, "*fp16", None),
    (2048, 1, 256, "*bf16", None),
    (2048, 1, 256, "*fp32", None),
    (4096, 1, 256, "*bf16", "swiglu"),
    (2048, 3, 256, "*bf16", "gelu_tanh"),
    (4096, 2, 256, "*bf16", None),
    (4096, 3, 256, "*bf16", "swiglu"),
    (4096, 4, 256, "*bf16", "swiglu"),
    (4096, 8, 256, "*bf16", "swiglu"),
)


@pytest.mark.parametrize(
    ("architecture", "spec"),
    [
        *(
            pytest.param(
                a, (2048, 3, 256, "*fp16", "gelu_tanh", st, True), id=f"prep-sm{a}-static{int(st)}"
            )
            for a, st in arch_cases((False, True), primary=120, split=(80, 89))
        ),
        *_arch_spec_params(
            [(*c, False, False) for c in _WARP32_ROTATE_QUANTIZE_CONFIGS],
            primary=120,
            canaries=[
                (a, (*_WARP32_ROTATE_QUANTIZE_CONFIGS[i], False, False))
                for a, i in ((80, 0), (80, -1), (89, 5), (89, -1), (86, -1), (121, -1))
            ],
            id_fn=lambda a, c: f"sm{a}-{c[4] or 'plain'}-{c[1]}x{c[0]}-gs{c[2]}-{c[3][1:]}",
        ),
    ],
)
def test_nvidia_warp32_rotate_quantize_compiles_without_spills_or_rotation_smem(
    architecture: int, spec: tuple[int, int, int, str, str | None, bool, bool]
) -> None:
    """Audit warp32 shfl.sync.bfly.b32 ConvRot inside convrot_int8_rotate_quantize_rows_kernel."""
    chunk_size, num_chunks, group_size, dtype, activation, static, check_plan = spec
    if check_plan:
        plan = nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget("cuda", f"sm{architecture}"), in_features=5376
        )
        assert plan.fused_num_warps == chunk_size // 256
    src = _rotate_quantize_rows_source(
        architecture,
        dtype=dtype,
        chunk_size=chunk_size,
        num_chunks=num_chunks,
        group_size=group_size,
        activation=activation,
        static=static,
    )
    compiled = compile_and_assert_zero_spills(
        src, cuda_target(architecture), {"num_warps": chunk_size // 256}
    )
    _assert_warp32_prep(compiled, architecture, static=static)


def _norm_case(
    g: int, k: int, dtype: str, true_flags: str, **ov: object
) -> tuple[int, int, int, str, dict[str, object]]:
    return (g, k, 256, dtype, {**_fill(true_flags, True), **ov})


_WARP32_FUSED_NORM_CASES = (
    _norm_case(1, 2048, "*bf16", "has_residual has_norm has_norm_weight has_norm_out"),
    _norm_case(1, 4096, "*fp16", "has_residual has_norm has_norm_weight"),
    _norm_case(
        1,
        4096,
        "*bf16",
        "has_residual has_norm is_layer_norm has_norm_weight has_norm_bias "
        "has_mod_scale has_mod_shift mod_is_indexed has_norm_out",
    ),
    _norm_case(
        1,
        4096,
        "*bf16",
        "has_residual has_norm is_layer_norm has_norm_weight has_norm_bias "
        "has_norm_gate has_norm_out",
        norm_before_gate=False,
    ),
    _norm_case(
        32,
        128,
        "*bf16",
        "has_norm has_norm_weight is_grouped_affine grouped_in_row has_norm_gate",
    ),
    _norm_case(
        1,
        4096,
        "*bf16",
        "has_norm_gate gate_is_sigmoid has_static_scale",
        has_norm=False,
        gate_broadcast_width=128,
    ),
    _norm_case(1, 2048, "*bf16", "has_residual has_norm has_norm_weight", single_pass=False),
)
_FUSED_NORM_DEFAULTS: dict[str, object] = {
    **_fill(
        "has_residual has_norm is_layer_norm has_norm_weight has_norm_bias is_grouped_affine "
        "grouped_in_row has_norm_gate gate_is_sigmoid has_mod_scale has_mod_shift "
        "mod_is_indexed mod_has_repeat mod_has_period has_norm_out has_static_scale "
        "reciprocal_scale has_input_norm input_norm_is_layer has_input_norm_weight "
        "has_input_norm_bias",
        False,
    ),
    "norm_before_gate": True,
    "mod_python_indexing": True,
    "single_pass": True,
    "accelerator_backend": "cuda",
    "all_row_contiguous": True,
    "gate_broadcast_width": 1,
    "use_warp32": True,
    "affine_unit_stride": True,
}


@pytest.mark.parametrize(
    ("architecture", "spec"),
    _arch_spec_params(
        _WARP32_FUSED_NORM_CASES,
        primary=120,
        canaries=[
            (80, _WARP32_FUSED_NORM_CASES[-1]),
            (80, _WARP32_FUSED_NORM_CASES[2]),
            (80, _WARP32_FUSED_NORM_CASES[3]),
            (89, _WARP32_FUSED_NORM_CASES[4]),
            (86, _WARP32_FUSED_NORM_CASES[4]),
            (121, _WARP32_FUSED_NORM_CASES[2]),
        ],
        id_fn=lambda a, c: (
            f"sm{a}-g{c[0]}-k{c[1]}-{c[3][1:]}"
            + (
                "-adaln"
                if c[4].get("mod_is_indexed")
                else (
                    "-pregate-ln"
                    if not c[4].get("norm_before_gate", True)
                    else ("" if c[4].get("single_pass", True) else "-2pass")
                )
            )
        ),
    ),
)
def test_nvidia_warp32_fused_norm_prepare_compiles_without_spills_or_rotation_smem(
    architecture: int, spec: tuple[int, int, int, str, dict[str, object]]
) -> None:
    """Audit warp32 shfl.sync.bfly.b32 in convrot_int8_norm_rotate_quantize_rows_kernel."""
    bg, bk, gs, dtype, flags = spec
    ce: dict[str, object] = {
        **_FUSED_NORM_DEFAULTS,
        "group_size": gs,
        "block_g": bg,
        "block_k": bk,
        "pdl_launch_dependents": architecture >= 100,
        **flags,
    }
    has_in = bool(ce["has_residual"]) and not bool(ce["is_grouped_affine"])
    ce.update({"has_input_norm": has_in, "has_input_norm_weight": has_in})
    if bool(ce["is_layer_norm"]) and has_in:
        ce.update({"input_norm_is_layer": True, "has_input_norm_bias": True})
    src = ASTSource(
        kernels_weights.convrot_int8_norm_rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "res_ptr": dtype if ce["has_residual"] else "*i8",
            **_fill("w_ptr b_ptr gate_ptr ms_ptr mt_ptr in_w_ptr in_b_ptr", dtype),
            "mod_idx_ptr": "*i32" if ce["mod_is_indexed"] else dtype,
            "norm_out_ptr": dtype if ce["has_norm_out"] else "*i8",
            "q_ptr": "*i8",
            **_fill("scale_ptr static_scale_ptr", "*fp32"),
            **_fill(
                "rows row_width num_groups group_dim num_cond sx_row sr_row sw_group sw sb_group "
                "sb sg_row ms_row_stride mt_row_stride mod_repeat mod_period sn_row in_sw in_sb "
                "mod_row_offset",
                "i32",
            ),
            **_fill("eps weight_offset mod_scale_offset in_eps in_weight_offset", "fp32"),
        },
        constexprs=ce,
        attrs={(i,): [["tt.divisibility", 16]] for i in (*range(12), 32, 34)},
    )
    compiled = compile_and_assert_zero_spills(
        src, cuda_target(architecture), {"num_warps": (bg * bk) // 256}
    )
    _assert_warp32_prep(compiled, architecture)


@pytest.mark.parametrize(
    ("dynamic_m", "aligned"),
    [(False, True), (True, False)],
    ids=["aligned-static-m", "unaligned-dynamic-m"],
)
@pytest.mark.parametrize("reusable", [False, True], ids=["single", "reusable"])
def test_sm120_triton_residual_fallback_compiles_without_spills(
    dynamic_m: bool, aligned: bool, reusable: bool
) -> None:
    """SM120 Triton residual (aligned <=64 accs/thr and unaligned <=32 accs/thr) is 0-spill."""
    arch_tuning = nvidia_tuning.ARCH_TUNINGS["sm120"]
    max_accs = (
        nvidia_tuning.TRITON_RESIDUAL_MAX_ACCS_PER_THREAD
        if aligned
        else nvidia_tuning.TRITON_UNALIGNED_MAX_ACCS_PER_THREAD
    )
    tiles = [
        e.config
        for e in arch_tuning.gemm.tiles
        if nvidia_tuning.triton_tile_within_acc_budget(e.config, max_accs)
    ]
    assert tiles
    # Audit the largest eligible tile (highest register pressure within budget).
    cfg = max(tiles, key=lambda c: c.block_m * c.block_n)
    kern = (
        nv_kernels.int8_dynamic_m_residual_gemm_nvidia_kernel
        if dynamic_m
        else kernels.int8_residual_gemm_kernel
    )
    sig = {
        **_fill("input_ptr weight_ptr", "*i8"),
        "output_ptr": "*bf16",
        **_fill("input_scale_ptr weight_scale_ptr bias_ptr", "*fp32"),
        **_fill("m n k", "i32"),
        **_fill("residual_base_ptr residual_gate_ptr residual_reusable_gate_ptr", "*bf16"),
        "residual_indices_ptr": "*i64",
        **_fill(
            "residual_row_offset residual_gate_row_stride residual_gate_rows "
            "residual_reusable_gate_row_stride residual_reusable_gate_rows",
            "i32",
        ),
    }
    div_names = [
        "input_ptr",
        "weight_ptr",
        "output_ptr",
        "residual_base_ptr",
        "residual_gate_ptr",
        "residual_reusable_gate_ptr",
    ]
    if aligned:
        div_names.extend(["m", "n", "k"])
    src = ASTSource(
        kern,
        sig,
        attrs=_div16_attrs(kern, tuple(div_names)),
        constexprs={
            "block_m": cfg.block_m,
            "block_n": cfg.block_n,
            "block_k": cfg.block_k,
            "has_bias": True,
            "aligned_m": aligned and not dynamic_m,
            "aligned_nk": aligned,
            "group_m": cfg.group_size_m,
            "explicit_bias_fma": dynamic_m or cfg.group_size_m > 0,
            "per_tile_tail": dynamic_m or bool(cfg.group_size_m),
            "residual_has_reusable_update": reusable,
            "residual_python_indexing": True,
        },
    )
    compile_and_assert_zero_spills(
        src,
        cuda_target(120),
        {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages},
    )

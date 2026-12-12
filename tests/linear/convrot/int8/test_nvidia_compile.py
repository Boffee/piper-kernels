"""Offline compilation checks for kernels moved behind the NVIDIA implementation."""

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8 import _multi_triton
from piper_kernels.ops._linear.convrot.int8 import triton as kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import kernels as nv_kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nvidia_tuning
from piper_kernels.weights._convrot.int8 import triton as kernels_weights

gemv = nv_kernels
gluon = nv_kernels
gluon_tma = nv_kernels


@pytest.mark.parametrize("architecture", [80, 89, 120])
@pytest.mark.parametrize("static", [False, True])
def test_nvidia_preparation_compiles_without_a_device(architecture, static):
    target = AcceleratorTarget("cuda", f"sm{architecture}")
    plan = nvidia_backend.BACKEND.select_execution_plan(target, in_features=5376)
    chunk_count, chunk_size = 3, 2048
    assert plan.fused_num_warps == chunk_size // 256
    source = ASTSource(
        kernels_weights.rotate_quantize_rows_kernel,
        {
            "x_ptr": "*fp16",
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "row_width": "i32",
            **({"static_scale_ptr": "*fp32"} if static else {}),
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha": "fp32",
            "up_bias": "fp32",
        },
        constexprs={
            "chunk_size": chunk_size,
            "num_chunks": chunk_count,
            "group_size": 256,
            "activation_fn": "gelu_tanh",
            "accelerator_backend": "cuda",
            "up_first": False,
            "is_clamped": False,
            "has_affine": False,
            "rows": None,
            "pdl_launch_dependents": architecture >= 100,
            **({} if static else {"static_scale_ptr": None}),
        },
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled, spills = compile_with_spill_stores(
        source,
        GPUTarget("cuda", architecture, 32),
        {"num_warps": plan.fused_num_warps},
    )
    assert compiled.asm["cubin"]
    assert "shfl.sync.bfly.b32" in compiled.asm["ptx"]
    assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) is (architecture >= 100)
    assert compiled.metadata.shared <= 64
    assert spills == 0

    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


def _assert_nvidia_split_k_compiles_without_spills(
    architecture: int,
    *,
    dtype: str,
    activation: str | None,
    static: bool,
    is_clamped: bool = False,
    has_affine: bool = False,
) -> None:
    signature = {
        "x_ptr": dtype,
        **(
            {"q_out_ptr": "*i8", "scale_out_ptr": "*fp32", "static_scale_ptr": "*fp32"}
            if static
            else {"rot_out_ptr": "*fp32", "partial_amax_ptr": "*fp32"}
        ),
        "rows": "i32",
        "row_width": "i32",
        "num_tiles": "i32",
        "gate_bound": "fp32",
        "up_bound": "fp32",
        "gate_alpha": "fp32",
        "up_bias": "fp32",
    }
    constexprs = {
        **(
            {"rot_out_ptr": None, "partial_amax_ptr": None}
            if static
            else {"q_out_ptr": None, "scale_out_ptr": None, "static_scale_ptr": None}
        ),
        "block_k": 1024,
        "group_size": 256,
        "activation_fn": activation,
        "accelerator_backend": "cuda",
        "up_first": False,
        "has_static_scale": static,
        "is_clamped": is_clamped,
        "has_affine": has_affine,
        "use_warp32": True,
    }
    compiled, spill_stores = compile_with_spill_stores(
        ASTSource(kernels_weights.rotate_quantize_split_k_kernel, signature, constexprs=constexprs),
        GPUTarget("cuda", architecture, 32),
        {"num_warps": 4},
    )
    assert compiled.asm["cubin"]
    assert spill_stores == 0
    if static:
        assert "tt.reduce" not in compiled.asm["ttir"]


@pytest.mark.parametrize(
    ("architecture", "dtype", "activation", "static"),
    [
        # Primary sm120 covers the full (dtype, activation, static) matrix; sm80/sm89
        # cover every variant and both static/dynamic paths orthogonally (sm121 smoke
        # lives in test_nvidia_wide_k_preparation_sm80_and_sm121_smoke_compile).
        (120, "*bf16", None, False),
        (120, "*bf16", None, True),
        (120, "*bf16", "swiglu", False),
        (120, "*bf16", "swiglu", True),
        (120, "*fp16", "gelu_tanh", False),
        (120, "*fp16", "gelu_tanh", True),
        (89, "*bf16", "swiglu", False),
        (89, "*fp16", "gelu_tanh", True),
        (80, "*bf16", None, False),
        (80, "*bf16", "swiglu", True),
    ],
)
def test_nvidia_split_k_preparation_compiles_without_spills(
    architecture, dtype, activation, static
):
    _assert_nvidia_split_k_compiles_without_spills(
        architecture, dtype=dtype, activation=activation, static=static
    )


@pytest.mark.parametrize("architecture", [80, 89, 120])
def test_nvidia_split_k_quantize_rows_compiles_without_spills(architecture):
    compiled, spill_stores = compile_with_spill_stores(
        ASTSource(
            kernels_weights.quantize_split_k_rows_kernel,
            {
                "rot_ptr": "*fp32",
                "partial_amax_ptr": "*fp32",
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
                "rows": "i32",
                "row_width": "i32",
                "num_tiles": "i32",
            },
            constexprs={
                "block_k": 1024,
                "reduce_block": 256,
                "accelerator_backend": "cuda",
            },
        ),
        GPUTarget("cuda", architecture, 32),
        {"num_warps": 4},
    )
    assert compiled.asm["cubin"]
    assert spill_stores == 0


def _assert_nvidia_streaming_rows_compiles_without_spills(
    architecture: int,
    *,
    dtype: str,
    activation: str | None,
    is_clamped: bool = False,
    has_affine: bool = False,
) -> None:
    compiled, spill_stores = compile_with_spill_stores(
        ASTSource(
            kernels_weights.rotate_quantize_streaming_rows_kernel,
            {
                "x_ptr": dtype,
                "q_out_ptr": "*i8",
                "scale_out_ptr": "*fp32",
                "rows": "i32",
                "row_width": "i32",
                "gate_bound": "fp32",
                "up_bound": "fp32",
                "gate_alpha": "fp32",
                "up_bias": "fp32",
            },
            constexprs={
                "block_k": 2048,
                "group_size": 256,
                "activation_fn": activation,
                "accelerator_backend": "cuda",
                "up_first": False,
                "is_clamped": is_clamped,
                "has_affine": has_affine,
                "use_warp32": True,
            },
        ),
        GPUTarget("cuda", architecture, 32),
        {"num_warps": 8},
    )
    assert compiled.asm["cubin"]
    assert spill_stores == 0


@pytest.mark.parametrize(
    ("architecture", "dtype", "activation"),
    [
        (120, "*bf16", None),
        (120, "*bf16", "swiglu"),
        (120, "*fp16", "gelu_tanh"),
        (89, "*bf16", "swiglu"),
        (89, "*fp16", "gelu_tanh"),
        (80, "*bf16", None),
    ],
)
def test_nvidia_streaming_rows_preparation_compiles_without_spills(architecture, dtype, activation):
    _assert_nvidia_streaming_rows_compiles_without_spills(
        architecture, dtype=dtype, activation=activation
    )


@pytest.mark.parametrize(
    ("kind", "architecture", "is_clamped", "has_affine"),
    [
        pytest.param("split_k", 80, False, False, id="sm80-splitk-swiglu"),
        pytest.param("streaming", 80, False, False, id="sm80-streaming-swiglu"),
        pytest.param("split_k", 121, False, False, id="sm121-splitk-swiglu"),
        pytest.param("streaming", 121, False, False, id="sm121-streaming-swiglu"),
        pytest.param("split_k", 120, True, True, id="sm120-splitk-param-swiglu"),
        pytest.param("streaming", 120, True, True, id="sm120-streaming-param-swiglu"),
    ],
)
def test_nvidia_wide_k_preparation_sm80_and_sm121_smoke_compile(
    kind: str, architecture: int, is_clamped: bool, has_affine: bool
):
    """Cover sm80, identical-ISA sm121, and parameterized SwiGLU without Cartesian matrices."""
    if kind == "split_k":
        _assert_nvidia_split_k_compiles_without_spills(
            architecture,
            dtype="*bf16",
            activation="swiglu",
            static=False,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )
    else:
        _assert_nvidia_streaming_rows_compiles_without_spills(
            architecture,
            dtype="*bf16",
            activation="swiglu",
            is_clamped=is_clamped,
            has_affine=has_affine,
        )


@pytest.mark.parametrize("architecture", [80, 89, 120])
@pytest.mark.parametrize("aligned_nk", [False, True])
def test_nvidia_paired_projection_compiles_to_matrix_instructions(architecture, aligned_nk):
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"), in_features=512
    )
    compiled = _compile_int8_matmul(
        plan,
        architecture,
        output="*fp16",
        biases=("*fp16", "*fp32"),
        paired=True,
        aligned_m=False,
        aligned_nk=aligned_nk,
        group_m=16,
    )
    assert "mma.sync" in compiled.asm["ptx"]


@pytest.mark.parametrize("aligned_nk", [False, True])
def test_sm120_baseline_triton_paired_projection_compiles_to_matrix_instructions(aligned_nk):
    plan = nvidia_backend.BACKEND.baseline_execution_plan(in_features=512)
    compiled = _compile_int8_matmul(
        plan,
        120,
        output="*fp16",
        biases=("*fp16", "*fp32"),
        paired=True,
        aligned_m=False,
        aligned_nk=aligned_nk,
        group_m=16,
    )
    assert "mma.sync" in compiled.asm["ptx"]


# SM86/SM89 cap one block's dynamic shared memory at 99 KiB; SM80/SM87 allow more.
_SM8X_SHARED_MEMORY_LIMIT = 99 * 1024


# Covering matrix across primary [80, 89, 120] plus an sm86 worst-case SMEM canary:
# selects from sm80's baseline SM8x schedule table (inherited by sm86), covering all 5
# distinct SM8x schedules (Triton 16x64, 64x64, grouped 128x64, Gluon 128x128x64 3-stage,
# and wide Gluon 128x256x64 4-stage) with both aligned and unaligned N/K. Autotuned sm89
# and sm120 production rules are verified separately with zero-spill checks below.
_SM8X_SCHEDULE_COMPILE_CASES = [
    pytest.param(89, 1, 4096, False, id="sm89-small-unaligned"),
    pytest.param(89, 256, 1024, True, id="sm89-medium-aligned"),
    pytest.param(89, 8192, 128, False, id="sm89-grouped-unaligned"),
    pytest.param(89, 2048, 1024, True, id="sm89-gluon128-aligned"),
    pytest.param(89, 8192, 8192, False, id="sm89-gluon256-unaligned"),
    pytest.param(89, 8192, 8192, True, id="sm89-gluon256-aligned"),
    pytest.param(80, 1, 4096, True, id="sm80-small-aligned"),
    pytest.param(80, 8192, 128, True, id="sm80-grouped-aligned"),
    pytest.param(80, 2048, 1024, False, id="sm80-gluon128-unaligned"),
    pytest.param(80, 8192, 8192, True, id="sm80-gluon256-aligned"),
    pytest.param(120, 256, 1024, False, id="sm120-medium-unaligned"),
    pytest.param(120, 2048, 1024, True, id="sm120-gluon128-aligned"),
    pytest.param(120, 8192, 8192, False, id="sm120-gluon256-unaligned"),
    pytest.param(86, 8192, 8192, True, id="sm86-canary-gluon256"),
]


def test_sm8x_schedule_compile_matrix_covers_all_sm80_rules() -> None:
    """Guard that _SM8X_SCHEDULE_COMPILE_CASES hits every unique sm80/sm86 GEMM rule."""
    sm80 = nvidia_tuning.ARCH_TUNINGS["sm80"]
    expected = {rule.cfg for rule in sm80.gemm.rules}
    covered = set()
    for param in _SM8X_SCHEDULE_COMPILE_CASES:
        _, rows, out_features, _ = param.values
        assert isinstance(rows, int)
        assert isinstance(out_features, int)
        covered.add(nvidia_tuning.match_gemm_config(sm80, rows=rows, out_features=out_features))
    assert expected <= covered


@pytest.mark.parametrize(
    ("architecture", "rows", "out_features", "aligned"),
    _SM8X_SCHEDULE_COMPILE_CASES,
)
def test_sm8x_schedules_compile_within_consumer_shared_memory(
    architecture, rows, out_features, aligned
):
    plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm80"),
        in_features=5376,
        rows=rows,
        out_features=out_features,
    )
    nvidia_backend.BACKEND.validate_execution_plan(plan)
    compiled = _compile_int8_matmul(
        plan,
        architecture,
        output="*bf16",
        biases=("*bf16", "*bf16"),
        paired=False,
        # SM8x launches branch on ragged M per tile instead of specializing on it.
        aligned_m=False,
        aligned_nk=aligned,
        group_m=plan.gemm_group_m,
    )
    assert "mma.sync" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SM8X_SHARED_MEMORY_LIMIT


_TMA_A_DESCRIPTOR = (
    f"tensordesc<i8[128,64],{gl.NVMMASharedLayout.get_default_for([128, 64], gl.int8)!r}>"
)
_TMA_B_DESCRIPTOR = (
    f"tensordesc<i8[256,64],{gl.NVMMASharedLayout.get_default_for([256, 64], gl.int8)!r}>"
)
_SM120_SHARED_MEMORY_LIMIT = 99 * 1024


def _tma_matmul_source(
    *,
    output: str,
    bias: str,
    paired: bool,
    stages: int,
    tail_refills: int,
    group_m: int,
    divisible_stride: bool,
):
    kernel = gluon_tma.int8_tma_gemm_kernel
    signature = {
        "input_descriptor": _TMA_A_DESCRIPTOR,
        "weight_descriptor": _TMA_B_DESCRIPTOR,
        "second_weight_descriptor": _TMA_B_DESCRIPTOR,
        "output_ptr": output,
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": bias,
        "second_scale_ptr": "*fp32",
        "second_bias_ptr": "*fp32",
        "m": "i32",
        "n": "i32",
        "output_row_stride": "i32",
        "full_groups": "i32",
    }
    aligned = ["output_ptr", "input_scale_ptr", "weight_scale_ptr", "bias_ptr"]
    aligned += ["second_scale_ptr", "second_bias_ptr"]
    if divisible_stride:
        aligned.append("output_row_stride")
    return GluonASTSource(
        kernel,
        signature,
        attrs={(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned},
        constexprs={
            "stages": stages,
            "tail_refills": tail_refills,
            "group_m": group_m,
            "has_bias": True,
            "paired": paired,
            "second_has_bias": paired,
        },
    )


def _assert_sm120_tma_zero_spills(source: GluonASTSource) -> None:
    compiled, spill_stores = compile_with_spill_stores(
        source,
        GPUTarget("cuda", 120, 32),
        {"num_warps": 8},
    )
    assert compiled.asm["cubin"]
    assert "cp.async.bulk.tensor" in compiled.asm["ptx"]
    assert "mma.sync" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SM120_SHARED_MEMORY_LIMIT
    assert spill_stores == 0


# Cover fp16/bf16 orthogonally across every (paired, stages, tail_refills) schedule
# (both share the 16-bit epilogue/SMEM layout) plus representative 32-bit fp32 cases.
@pytest.mark.parametrize(
    ("output", "paired", "stages", "tail_refills"),
    [
        ("*bf16", False, 1, 0),
        ("*fp16", False, 2, 0),
        ("*bf16", False, 3, 0),
        ("*fp16", False, 3, 1),
        ("*bf16", False, 3, 2),
        ("*fp16", True, 1, 0),
        ("*bf16", True, 2, 0),
        ("*fp16", True, 3, 0),
        ("*bf16", True, 3, 1),
        ("*fp16", True, 3, 2),
        ("*fp32", False, 1, 0),
        ("*fp32", False, 3, 1),
        ("*fp32", True, 2, 0),
        ("*fp32", True, 3, 2),
    ],
)
def test_sm120_tma_plain_and_paired_kernels_compile_without_spills(
    output, paired, stages, tail_refills
):
    _assert_sm120_tma_zero_spills(
        _tma_matmul_source(
            output=output,
            bias="*fp32",
            paired=paired,
            stages=stages,
            tail_refills=tail_refills,
            group_m=16,
            divisible_stride=True,
        )
    )


@pytest.mark.parametrize(
    ("output", "paired"),
    [("*bf16", False), ("*fp16", True), ("*fp32", False), ("*fp32", True)],
)
def test_sm120_tma_ragged_stride_compiles_without_spills(output, paired):
    _assert_sm120_tma_zero_spills(
        _tma_matmul_source(
            output=output,
            bias="*fp32",
            paired=paired,
            stages=3,
            tail_refills=1,
            group_m=16,
            divisible_stride=False,
        )
    )


_AUTOTUNED_NVIDIA_GEMM_RULE_CASES = [
    pytest.param(
        architecture,
        arch_key,
        cfg,
        aligned_nk,
        id=(
            f"{arch_key}-{cfg.kernel}-{cfg.block_m}x{cfg.block_n}x{cfg.block_k}"
            f"-w{cfg.num_warps}-s{cfg.num_stages}-g{cfg.group_m}"
            f"{'-specm' if cfg.specialize_m else ''}"
            f"{'-fma' if cfg.explicit_bias_fma else ''}"
            f"-{'aligned' if aligned_nk else 'tail'}"
        ),
    )
    for architecture, arch_key in ((89, "sm89"), (120, "sm120"))
    for cfg in dict.fromkeys(rule.cfg for rule in nvidia_tuning.ARCH_TUNINGS[arch_key].gemm.rules)
    for aligned_nk in (True, False)
]


@pytest.mark.parametrize(
    ("architecture", "arch_key", "cfg", "aligned_nk"),
    _AUTOTUNED_NVIDIA_GEMM_RULE_CASES,
)
def test_autotuned_nvidia_production_gemm_rules_compile_without_spills(
    architecture: int,
    arch_key: str,
    cfg: nvidia_tuning.NvidiaGemmConfig,
    aligned_nk: bool,
) -> None:
    """Verify every autotuned sm89/sm120 production GEMM rule compiles with zero spill stores."""
    target = GPUTarget("cuda", architecture, 32)
    signature = {
        "input_ptr": "*i8",
        "weight_ptr": "*i8",
        "output_ptr": "*bf16",
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": "*bf16",
        "second_weight_ptr": "*i8",
        "second_scale_ptr": "*fp32",
        "second_bias_ptr": "*bf16",
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "output_row_stride": "i32",
    }
    ptr_attrs = {(i,): [["tt.divisibility", 16]] for i in (*range(9), 11)}
    if aligned_nk:
        ptr_attrs[(10,)] = [["tt.divisibility", 16]]
    if cfg.kernel == "gluon_tma":
        source: ASTSource | GluonASTSource = _tma_matmul_source(
            output="*bf16",
            bias="*bf16",
            paired=False,
            stages=cfg.num_stages,
            tail_refills=0,
            group_m=cfg.group_m,
            divisible_stride=aligned_nk,
        )
        options = {"num_warps": cfg.num_warps}
    elif cfg.kernel == "gluon_async_copy":
        kernel = gluon.int8_async_copy_gemm_kernel
        aligned = ("input_ptr", "weight_ptr", "second_weight_ptr", "k")
        source = GluonASTSource(
            kernel,
            signature,
            attrs={(kernel.arg_names.index(n),): [["tt.divisibility", 16]] for n in aligned},
            constexprs={
                "block_m": cfg.block_m,
                "block_n": cfg.block_n,
                "block_k": cfg.block_k,
                "stages": cfg.num_stages,
                "group_m": cfg.group_m,
                "warps_m": cfg.block_m // 64,
                "warps_n": cfg.block_n // 64,
                "whole_k_tiles": aligned_nk,
                "has_bias": True,
                "paired": False,
                "second_has_bias": False,
            },
        )
        options = {"num_warps": cfg.num_warps}
    else:
        source = ASTSource(
            kernels.int8_gemm_kernel,
            signature,
            attrs=ptr_attrs,
            constexprs={
                "block_m": cfg.block_m,
                "block_n": cfg.block_n,
                "block_k": cfg.block_k,
                "has_bias": True,
                "paired": False,
                "second_has_bias": False,
                "aligned_m": cfg.specialize_m and aligned_nk,
                "aligned_nk": aligned_nk,
                "group_m": cfg.group_m,
                "explicit_bias_fma": cfg.explicit_bias_fma,
                "per_tile_tail": bool(cfg.group_m) or not cfg.specialize_m,
                "accumulator_seed": 0,
            },
        )
        options = {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages}
    compiled, spills = compile_with_spill_stores(source, target, options)
    assert compiled.asm["cubin"]
    assert "mma.sync" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SM8X_SHARED_MEMORY_LIMIT
    assert spills == 0, (arch_key, cfg, aligned_nk)


def _tma_residual_source(
    *,
    output: str,
    has_bias: bool,
    reusable: bool,
    python_indexing: bool,
    stages: int,
    tail_refills: int,
):
    kernel = gluon_tma.int8_tma_residual_gemm_kernel
    signature = {
        "input_descriptor": _TMA_A_DESCRIPTOR,
        "weight_descriptor": _TMA_B_DESCRIPTOR,
        "output_ptr": output,
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": "*fp32" if has_bias else output,
        "m": "i32",
        "n": "i32",
        "full_groups": "i32",
        "residual_base_ptr": output,
        "residual_gate_ptr": output,
        "residual_indices_ptr": "*i64",
        "residual_reusable_gate_ptr": output,
        "residual_row_offset": "i32",
        "residual_gate_rows": "i32",
        "residual_reusable_gate_rows": "i32",
    }
    aligned = (
        "output_ptr",
        "input_scale_ptr",
        "weight_scale_ptr",
        "bias_ptr",
        "residual_base_ptr",
        "residual_gate_ptr",
        "residual_indices_ptr",
        "residual_reusable_gate_ptr",
    )
    return GluonASTSource(
        kernel,
        signature,
        attrs={(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned},
        constexprs={
            "stages": stages,
            "tail_refills": tail_refills,
            "group_m": 16,
            "has_bias": has_bias,
            "residual_gate_row_stride": 5376,
            "residual_reusable_gate_row_stride": 5376 if reusable else 0,
            "residual_has_reusable_update": reusable,
            "residual_python_indexing": python_indexing,
        },
    )


# Cover all 8 (has_bias, reusable, python_indexing) flag combinations with orthogonal
# fp16/bf16 outputs (bf16 worst-case all-True is also compiled by the schedule test).
@pytest.mark.parametrize(
    ("output", "has_bias", "reusable", "python_indexing"),
    [
        ("*bf16", False, False, False),
        ("*fp16", False, False, True),
        ("*fp16", False, True, False),
        ("*bf16", False, True, True),
        ("*fp16", True, False, False),
        ("*bf16", True, False, True),
        ("*bf16", True, True, False),
        ("*fp16", True, True, True),
    ],
)
def test_sm120_tma_residual_kernel_compiles_without_spills(
    output, has_bias, reusable, python_indexing
):
    _assert_sm120_tma_zero_spills(
        _tma_residual_source(
            output=output,
            has_bias=has_bias,
            reusable=reusable,
            python_indexing=python_indexing,
            stages=3,
            tail_refills=1,
        )
    )


@pytest.mark.parametrize(
    ("output", "stages", "tail_refills"),
    [("*bf16", 1, 0), ("*fp16", 2, 0), ("*bf16", 3, 0), ("*bf16", 3, 2)],
)
def test_sm120_tma_residual_schedules_compile_without_spills(output, stages, tail_refills):
    _assert_sm120_tma_zero_spills(
        _tma_residual_source(
            output=output,
            has_bias=True,
            reusable=True,
            python_indexing=True,
            stages=stages,
            tail_refills=tail_refills,
        )
    )


def _tma_swiglu_source(
    *,
    output: str,
    has_bias: bool,
    second_has_bias: bool,
    stages: int,
    tail_refills: int,
    divisible_stride: bool,
    is_clamped: bool = False,
    has_affine: bool = False,
):
    kernel = gluon_tma.int8_tma_swiglu_gemm_kernel
    signature = {
        "input_descriptor": _TMA_A_DESCRIPTOR,
        "weight_descriptor": _TMA_A_DESCRIPTOR,
        "second_weight_descriptor": _TMA_A_DESCRIPTOR,
        "output_ptr": output,
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": "*fp32" if has_bias else output,
        "second_scale_ptr": "*fp32",
        "second_bias_ptr": "*fp16" if second_has_bias else output,
        "m": "i32",
        "n": "i32",
        "output_row_stride": "i32",
        "full_groups": "i32",
        "gate_bound": "fp32",
        "up_bound": "fp32",
        "gate_alpha": "fp32",
        "up_bias": "fp32",
    }
    aligned = [
        "output_ptr",
        "input_scale_ptr",
        "weight_scale_ptr",
        "bias_ptr",
        "second_scale_ptr",
        "second_bias_ptr",
    ]
    if divisible_stride:
        aligned.append("output_row_stride")
    return GluonASTSource(
        kernel,
        signature,
        attrs={(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned},
        constexprs={
            "stages": stages,
            "tail_refills": tail_refills,
            "group_m": 16,
            "has_bias": has_bias,
            "second_has_bias": second_has_bias,
            "is_clamped": is_clamped,
            "has_affine": has_affine,
        },
    )


@pytest.mark.parametrize(
    ("output", "biases"),
    [
        pytest.param("*bf16", (False, False), id="bf16-no-bias"),
        pytest.param("*fp16", (True, False), id="fp16-up-bias"),
        pytest.param("*bf16", (False, True), id="bf16-gate-bias"),
        pytest.param("*fp16", (True, True), id="fp16-both-biases"),
    ],
)
def test_sm120_tma_swiglu_kernel_compiles_without_spills(output, biases):
    has_bias, second_has_bias = biases
    _assert_sm120_tma_zero_spills(
        _tma_swiglu_source(
            output=output,
            has_bias=has_bias,
            second_has_bias=second_has_bias,
            stages=3,
            tail_refills=1,
            divisible_stride=True,
        )
    )


@pytest.mark.parametrize(
    ("output", "stages", "tail_refills"),
    [("*bf16", 1, 0), ("*fp16", 2, 0), ("*bf16", 3, 0), ("*bf16", 3, 2)],
)
def test_sm120_tma_swiglu_schedules_compile_without_spills(output, stages, tail_refills):
    _assert_sm120_tma_zero_spills(
        _tma_swiglu_source(
            output=output,
            has_bias=True,
            second_has_bias=True,
            stages=stages,
            tail_refills=tail_refills,
            divisible_stride=True,
        )
    )


def test_sm120_tma_swiglu_ragged_stride_compiles_without_spills():
    _assert_sm120_tma_zero_spills(
        _tma_swiglu_source(
            output="*bf16",
            has_bias=True,
            second_has_bias=True,
            stages=3,
            tail_refills=1,
            divisible_stride=False,
        )
    )


@pytest.mark.parametrize(
    ("output", "divisible_stride"),
    [
        pytest.param("*bf16", True, id="bf16-aligned-stride"),
        pytest.param("*fp16", False, id="fp16-ragged-stride"),
    ],
)
def test_sm120_tma_parameterized_swiglu_kernel_compiles_without_spills(output, divisible_stride):
    _assert_sm120_tma_zero_spills(
        _tma_swiglu_source(
            output=output,
            has_bias=True,
            second_has_bias=True,
            stages=3,
            tail_refills=1,
            divisible_stride=divisible_stride,
            is_clamped=True,
            has_affine=True,
        )
    )


def _async_copy_swiglu_source(  # noqa: PLR0913 - mirrors kernel constexpr test matrix
    *,
    block_m: int,
    stages: int,
    output: str,
    has_bias: bool,
    second_has_bias: bool,
    whole_k_tiles: bool,
    divisible_stride: bool,
    group_m: int = 8,
    is_clamped: bool = False,
    has_affine: bool = False,
    block_n: int = gluon.ASYNC_COPY_SWIGLU_BLOCK_N,
    warps_m: int = gluon.ASYNC_COPY_SWIGLU_WARPS_M,
    warps_n: int = gluon.ASYNC_COPY_WARPS_N,
):
    kernel = gluon.int8_async_copy_swiglu_gemm_kernel
    signature = {
        "input_ptr": "*i8",
        "weight_ptr": "*i8",
        "second_weight_ptr": "*i8",
        "output_ptr": output,
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": "*fp32" if has_bias else output,
        "second_scale_ptr": "*fp32",
        "second_bias_ptr": "*fp16" if second_has_bias else output,
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "output_row_stride": "i32",
        "gate_bound": "fp32",
        "up_bound": "fp32",
        "gate_alpha": "fp32",
        "up_bias": "fp32",
    }
    aligned = ["input_ptr", "weight_ptr", "second_weight_ptr", "k"]
    if divisible_stride:
        aligned.append("output_row_stride")
    return GluonASTSource(
        kernel,
        signature,
        attrs={(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned},
        constexprs={
            "block_m": block_m,
            "block_k": 64,
            "stages": stages,
            "group_m": group_m,
            "has_bias": has_bias,
            "second_has_bias": second_has_bias,
            "whole_k_tiles": whole_k_tiles,
            "is_clamped": is_clamped,
            "has_affine": has_affine,
            "block_n": block_n,
            "warps_m": warps_m,
            "warps_n": warps_n,
        },
    )


def _assert_async_copy_swiglu_zero_spills(architecture: int, source: GluonASTSource) -> None:
    compiled, spill_stores = compile_with_spill_stores(
        source,
        GPUTarget("cuda", architecture, 32),
        {"num_warps": gluon.ASYNC_COPY_SWIGLU_NUM_WARPS},
    )
    assert compiled.asm["cubin"]
    assert "mma.sync" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SM8X_SHARED_MEMORY_LIMIT
    assert spill_stores == 0


# Primary [80, 89, 120] cover every (block_m, stages) schedule with orthogonal fp16/bf16
# outputs, plus an explicit sm86 smoke canary on the worst-case (256, 4) schedule.
@pytest.mark.parametrize(
    ("architecture", "block_m", "stages", "output"),
    [
        (80, 128, 3, "*bf16"),
        (80, 128, 4, "*fp16"),
        (80, 256, 3, "*fp16"),
        (80, 256, 4, "*bf16"),
        (89, 128, 3, "*fp16"),
        (89, 128, 4, "*bf16"),
        (89, 256, 3, "*bf16"),
        (89, 256, 4, "*fp16"),
        (120, 128, 3, "*bf16"),
        (120, 128, 4, "*fp16"),
        (120, 256, 3, "*fp16"),
        (120, 256, 4, "*bf16"),
        pytest.param(86, 256, 4, "*bf16", id="sm86-canary-256x4"),
    ],
)
def test_async_copy_swiglu_schedules_compile_without_spills(architecture, block_m, stages, output):
    _assert_async_copy_swiglu_zero_spills(
        architecture,
        _async_copy_swiglu_source(
            block_m=block_m,
            stages=stages,
            output=output,
            has_bias=True,
            second_has_bias=True,
            whole_k_tiles=True,
            divisible_stride=True,
        ),
    )


# Covering matrix across primary [80, 89, 120] plus an sm86 worst-case smoke canary:
# every primary target covers all 4 bias combinations, both (128, 3) and (256, 4)
# schedules, both fp16/bf16 outputs, both whole_k_tiles modes, both divisible_stride
# modes, and worst-case register pressure (256x4, both-biases, tail-k, ragged-stride).
_ASYNC_COPY_SWIGLU_VARIANT_CASES = [
    pytest.param(89, 128, 3, "*bf16", (False, False), True, True, id="sm89-128-bf16-nobias"),
    pytest.param(89, 128, 3, "*fp16", (True, False), False, True, id="sm89-128-fp16-upbias-tailk"),
    pytest.param(89, 128, 3, "*bf16", (False, True), True, False, id="sm89-128-bf16-gatebias-rag"),
    pytest.param(89, 128, 3, "*fp16", (True, True), False, False, id="sm89-128-fp16-both-worst"),
    pytest.param(
        89, 256, 4, "*fp16", (False, False), False, False, id="sm89-256-fp16-nobias-worst"
    ),
    pytest.param(89, 256, 4, "*bf16", (True, False), True, False, id="sm89-256-bf16-upbias-rag"),
    pytest.param(
        89, 256, 4, "*fp16", (False, True), False, True, id="sm89-256-fp16-gatebias-tailk"
    ),
    pytest.param(89, 256, 4, "*bf16", (True, True), False, False, id="sm89-256-bf16-both-worst"),
    pytest.param(80, 128, 3, "*bf16", (False, False), False, True, id="sm80-128-bf16-nobias-tailk"),
    pytest.param(80, 128, 3, "*fp16", (True, False), True, False, id="sm80-128-fp16-upbias-rag"),
    pytest.param(80, 256, 4, "*bf16", (False, True), True, True, id="sm80-256-bf16-gatebias"),
    pytest.param(80, 256, 4, "*bf16", (True, True), False, False, id="sm80-256-bf16-both-worst"),
    pytest.param(120, 128, 3, "*fp16", (False, False), True, False, id="sm120-128-fp16-nobias-rag"),
    pytest.param(
        120, 128, 3, "*bf16", (True, False), False, True, id="sm120-128-bf16-upbias-tailk"
    ),
    pytest.param(120, 256, 4, "*fp16", (False, True), True, True, id="sm120-256-fp16-gatebias"),
    pytest.param(120, 256, 4, "*bf16", (True, True), False, False, id="sm120-256-bf16-both-worst"),
    pytest.param(86, 256, 4, "*bf16", (True, True), False, False, id="sm86-canary-256-both-worst"),
]


@pytest.mark.parametrize(
    (
        "architecture",
        "block_m",
        "stages",
        "output",
        "biases",
        "whole_k_tiles",
        "divisible_stride",
    ),
    _ASYNC_COPY_SWIGLU_VARIANT_CASES,
)
def test_async_copy_swiglu_variants_compile_without_spills(
    architecture, block_m, stages, output, biases, whole_k_tiles, divisible_stride
):
    has_bias, second_has_bias = biases
    _assert_async_copy_swiglu_zero_spills(
        architecture,
        _async_copy_swiglu_source(
            block_m=block_m,
            stages=stages,
            output=output,
            has_bias=has_bias,
            second_has_bias=second_has_bias,
            whole_k_tiles=whole_k_tiles,
            divisible_stride=divisible_stride,
        ),
    )


@pytest.mark.parametrize(
    ("architecture", "block_m", "stages"),
    [(80, 128, 3), (89, 128, 3), (89, 256, 4), (120, 256, 4)],
)
def test_async_copy_swiglu_fp16_tail_ragged_ungrouped_compiles_without_spills(
    architecture, block_m, stages
):
    _assert_async_copy_swiglu_zero_spills(
        architecture,
        _async_copy_swiglu_source(
            block_m=block_m,
            stages=stages,
            output="*fp16",
            has_bias=True,
            second_has_bias=True,
            whole_k_tiles=False,
            divisible_stride=False,
            group_m=0,
        ),
    )


@pytest.mark.parametrize(
    ("architecture", "output"),
    [
        (80, "*fp16"),
        (89, "*bf16"),
        (120, "*fp16"),
        pytest.param(86, "*bf16", id="sm86-canary"),
    ],
)
def test_async_copy_parameterized_swiglu_compiles_without_spills(architecture, output):
    _assert_async_copy_swiglu_zero_spills(
        architecture,
        _async_copy_swiglu_source(
            block_m=128,
            stages=3,
            output=output,
            has_bias=True,
            second_has_bias=True,
            whole_k_tiles=True,
            divisible_stride=True,
            is_clamped=True,
            has_affine=True,
        ),
    )


def _compile_int8_matmul(
    plan, architecture, *, output, biases, paired, aligned_m, aligned_nk, group_m
):
    """Compile the kernel an NVIDIA plan launches: Gluon for SM8x/SM120 Gluon plans, else Triton.

    ``aligned_m`` and ``group_m`` apply to Triton only; Gluon plans use their own grouping
    and branch on ragged M at run time.
    """
    signature = {
        "input_ptr": "*i8",
        "weight_ptr": "*i8",
        "output_ptr": output,
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": biases[0],
        "second_weight_ptr": "*i8",
        "second_scale_ptr": "*fp32",
        "second_bias_ptr": biases[1],
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "output_row_stride": "i32",
    }
    flags = {"has_bias": True, "paired": paired, "second_has_bias": paired}
    target = GPUTarget("cuda", architecture, 32)
    if plan.gemm_kernel == "gluon_tma":
        source = _tma_matmul_source(
            output=output,
            bias=biases[0],
            paired=paired,
            stages=plan.gemm_num_stages,
            tail_refills=0,
            group_m=plan.gemm_group_m,
            divisible_stride=aligned_nk,
        )
        # Keep biases[1] for mixed bias dtype coverage on second_bias_ptr.
        source.signature["second_bias_ptr"] = biases[1]
        compiled = triton.compile(source, target=target, options={"num_warps": plan.gemm_num_warps})
        assert "cp.async.bulk.tensor" in compiled.asm["ptx"]
        return compiled
    if plan.gemm_kernel == "gluon_async_copy":
        # Runtime specialization marks 16-byte-aligned INT8 operands and K, which the
        # launcher requires before selecting the Gluon GEMM.
        kernel = gluon.int8_async_copy_gemm_kernel
        aligned = ("input_ptr", "weight_ptr", "second_weight_ptr", "k")
        source = GluonASTSource(
            kernel,
            signature,
            attrs={(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned},
            constexprs={
                "block_m": plan.gemm_block_m,
                "block_n": plan.gemm_block_n,
                "block_k": plan.gemm_block_k,
                "stages": plan.gemm_num_stages,
                "group_m": plan.gemm_group_m,
                "warps_m": plan.gemm_block_m // 64,
                "warps_n": plan.gemm_block_n // 64,
                "whole_k_tiles": aligned_nk,
                **flags,
            },
        )
        return triton.compile(source, target=target, options={"num_warps": plan.gemm_num_warps})
    source = ASTSource(
        kernels.int8_gemm_kernel,
        signature,
        constexprs={
            "block_m": plan.gemm_block_m,
            "block_n": plan.gemm_block_n,
            "block_k": plan.gemm_block_k,
            "aligned_m": aligned_m,
            "aligned_nk": aligned_nk,
            "group_m": group_m,
            "explicit_bias_fma": plan.gemm_explicit_bias_fma,
            "per_tile_tail": bool(group_m) or not plan.gemm_specialize_m,
            "accumulator_seed": 0,
            **flags,
        },
    )
    return triton.compile(
        source,
        target=target,
        options={"num_warps": plan.gemm_num_warps, "num_stages": plan.gemm_num_stages},
    )


def _splitk_attrs(out_features: int, in_features: int, *, paired: bool) -> tuple[dict, dict]:
    matmul_divisible = [0, 1, 2, 3]
    if out_features % 16 == 0:
        matmul_divisible.append(5)
    if in_features % 16 == 0:
        matmul_divisible.append(6)
    reduce_divisible = [0, 1, 2, 3, 4, 5, 6]
    if out_features % 16 == 0:
        reduce_divisible.append(8)
    if (out_features * (2 if paired else 1)) % 16 == 0:
        reduce_divisible.append(10)
    return (
        {(index,): [["tt.divisibility", 16]] for index in matmul_divisible},
        {(index,): [["tt.divisibility", 16]] for index in reduce_divisible},
    )


def _compile_nvidia_splitk_kernels(
    architecture: int,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    output_ty: str = "*bf16",
    bias_ty: str | None = None,
    paired: bool = False,
    second_bias_ty: str | None = None,
    num_sms: int = 128,
) -> dict[str, tuple[triton.compiler.CompiledKernel, int]]:
    target = GPUTarget("cuda", architecture, 32)
    accel_target = AcceleratorTarget.from_compiler_target(target)
    plan = nvidia_backend.BACKEND.select_execution_plan(
        accel_target, in_features=in_features, rows=rows, out_features=out_features
    )
    if plan.gemm_kernel in ("gluon_async_copy", "gluon_tma"):
        plan = nvidia_backend.BACKEND.grouped_triton_plan(plan)
    split_k = kernels.select_int8_split_k(
        num_sms,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        paired=paired,
        group_m=plan.gemm_group_m,
    )
    if split_k <= 1:
        return {}
    matmul_attrs, reduce_attrs = _splitk_attrs(out_features, in_features, paired=paired)
    matmul_compiled = compile_with_spill_stores(
        ASTSource(
            kernels.int8_gemm_splitk_kernel,
            {
                "input_ptr": "*i8",
                "weight_ptr": "*i8",
                "second_weight_ptr": "*i8",
                "partial_ptr": "*i32",
                "m": "i32",
                "n": "i32",
                "k": "i32",
                "split_k": "i32",
            },
            attrs=matmul_attrs,
            constexprs={
                "block_m": plan.gemm_block_m,
                "block_n": plan.gemm_block_n,
                "block_k": plan.gemm_block_k,
                "paired": paired,
                "aligned_nk": (
                    out_features % plan.gemm_block_n == 0 and in_features % plan.gemm_block_k == 0
                ),
                "accumulator_seed": 0,
            },
        ),
        target,
        {"num_warps": plan.gemm_num_warps, "num_stages": plan.gemm_num_stages},
    )
    has_bias = bias_ty is not None
    second_has_bias = paired and second_bias_ty is not None
    second_bias_ptr = (
        second_bias_ty if second_has_bias and second_bias_ty is not None else output_ty
    )
    reduce_compiled = compile_with_spill_stores(
        ASTSource(
            kernels.int8_splitk_reduce_kernel,
            {
                "partial_ptr": "*i32",
                "input_scale_ptr": "*fp32",
                "weight_scale_ptr": "*fp32",
                "bias_ptr": output_ty if bias_ty is None else bias_ty,
                "second_scale_ptr": "*fp32",
                "second_bias_ptr": second_bias_ptr,
                "output_ptr": output_ty,
                "m": "i32",
                "n": "i32",
                "split_k": "i32",
                "output_row_stride": "i32",
            },
            attrs=reduce_attrs,
            constexprs={
                "block_n": kernels.INT8_SPLITK_REDUCE_BLOCK_N,
                "has_bias": has_bias,
                "paired": paired,
                "second_has_bias": second_has_bias,
                "explicit_bias_fma": plan.gemm_explicit_bias_fma,
            },
        ),
        target,
        {"num_warps": 4},
    )
    return {"splitk_matmul": matmul_compiled, "splitk_reduce": reduce_compiled}


@pytest.mark.parametrize(
    ("architecture", "paired", "rows", "out_features", "in_features", "bias_ty", "second_bias_ty"),
    [
        # Full matrix on primary sm120, covering split on primary sm80/sm89, plus sm86 canary.
        (120, False, 1, 512, 16384, None, None),
        (120, False, 1, 515, 16392, "*fp16", "*fp32"),
        (120, True, 1, 512, 16384, None, None),
        (120, True, 1, 515, 16392, "*fp16", "*fp32"),
        (89, False, 1, 512, 16384, None, None),
        (89, True, 1, 515, 16392, "*fp16", "*fp32"),
        (80, False, 1, 515, 16392, "*fp16", "*fp32"),
        (80, True, 1, 512, 16384, None, None),
        pytest.param(86, True, 1, 515, 16392, "*fp16", "*fp32", id="sm86-canary-paired-tail"),
    ],
)
def test_nvidia_splitk_kernels_compile_within_resources(
    architecture: int,
    paired: bool,
    rows: int,
    out_features: int,
    in_features: int,
    bias_ty: str | None,
    second_bias_ty: str | None,
) -> None:
    compiled = _compile_nvidia_splitk_kernels(
        architecture,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        bias_ty=bias_ty,
        paired=paired,
        second_bias_ty=second_bias_ty if paired else None,
        num_sms=128,
    )
    assert set(compiled) == {"splitk_matmul", "splitk_reduce"}
    matmul_kernel, matmul_spills = compiled["splitk_matmul"]
    _reduce_kernel, reduce_spills = compiled["splitk_reduce"]
    matmul_ptx = matmul_kernel.asm["ptx"]
    assert "mma.sync" in matmul_ptx
    if out_features % 16 == 0 and in_features % 16 == 0:
        assert "cp.async" in matmul_ptx
    assert matmul_kernel.metadata.shared <= 99 * 1024
    assert matmul_spills == 0
    assert reduce_spills == 0


def test_sm120_square_decode_compiles_splitk() -> None:
    compiled = _compile_nvidia_splitk_kernels(
        120,
        rows=1,
        out_features=5120,
        in_features=5120,
        num_sms=170,
    )
    assert set(compiled) == {"splitk_matmul", "splitk_reduce"}
    matmul_kernel, matmul_spills = compiled["splitk_matmul"]
    _reduce_kernel, reduce_spills = compiled["splitk_reduce"]
    matmul_ptx = matmul_kernel.asm["ptx"]
    assert "mma.sync" in matmul_ptx
    assert "cp.async" in matmul_ptx
    assert matmul_spills == 0
    assert reduce_spills == 0


@pytest.mark.parametrize(
    ("architecture", "rows", "out_features", "in_features", "num_sms"),
    [
        (90, 1, 512, 16384, 128),
        (120, 32, 512, 16384, 170),
        (120, 64, 512, 16384, 170),
        (120, 1, 512, 512, 170),
        (120, 1, 2, 4_194_304, 170),
    ],
)
def test_nvidia_non_splitk_workloads_skip_splitk_compilation(
    architecture: int,
    rows: int,
    out_features: int,
    in_features: int,
    num_sms: int,
) -> None:
    assert (
        _compile_nvidia_splitk_kernels(
            architecture,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            num_sms=num_sms,
        )
        == {}
    )


_MULTI_PROJECTION_CONFIGS = [
    ("gemv-m1-p4", 1, 4, None, True),
    ("gemv-m2-p3-bias", 2, 3, torch.float32, True),
    ("matmul-m4-p4-aligned", 4, 4, None, True),
    ("matmul-m4-p3-tail", 4, 3, torch.float32, False),
]


@pytest.mark.parametrize(
    ("architecture", "rows", "num_projs", "bias_dtype", "aligned_nk"),
    [
        *[
            pytest.param(arch, rows, num_projs, bias_dtype, aligned_nk, id=f"sm{arch}-{label}")
            for arch in (80, 89, 120)
            for label, rows, num_projs, bias_dtype, aligned_nk in _MULTI_PROJECTION_CONFIGS
        ],
        pytest.param(86, 2, 3, torch.float32, True, id="sm86-canary-gemv-m2-p3-bias"),
        pytest.param(86, 4, 3, torch.float32, False, id="sm86-canary-matmul-m4-p3-tail"),
        pytest.param(121, 2, 3, torch.float32, True, id="sm121-canary-gemv-m2-p3-bias"),
        pytest.param(121, 4, 3, torch.float32, False, id="sm121-canary-matmul-m4-p3-tail"),
    ],
)
def test_nvidia_multi_projection_compiles_without_spills(
    architecture: int,
    rows: int,
    num_projs: int,
    bias_dtype: torch.dtype | None,
    aligned_nk: bool,
) -> None:
    spills_holder: list[int] = []

    def _compile(src, tgt, opts):
        compiled, spills = compile_with_spill_stores(src, target=tgt, options=opts)
        spills_holder.append(spills)
        return compiled

    compiled = _multi_triton.compile_int8_multi_kernel(
        GPUTarget("cuda", architecture, 32),
        rows=rows,
        num_projs=num_projs,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        aligned_nk=aligned_nk,
        compile_fn=_compile,
    )
    assert spills_holder == [0]
    ptx = compiled.asm["ptx"]
    if rows > 2:
        assert "mma.sync" in ptx


@pytest.mark.parametrize(
    ("architecture", "output"),
    [
        (80, "*fp16"),
        (89, "*bf16"),
        (120, "*fp16"),
        pytest.param(86, "*bf16", id="sm86-canary"),
    ],
)
def test_async_copy_wide_128x128_swiglu_compiles_without_spills(architecture, output):
    _assert_async_copy_swiglu_zero_spills(
        architecture,
        _async_copy_swiglu_source(
            block_m=128,
            block_n=128,
            warps_m=2,
            warps_n=4,
            stages=3,
            group_m=16,
            output=output,
            has_bias=True,
            second_has_bias=True,
            whole_k_tiles=True,
            divisible_stride=True,
        ),
    )


@pytest.mark.parametrize(
    ("architecture", "block_m", "block_n", "stages", "group_m", "reusable"),
    [
        # Full schedule x reusable matrix on primary sm89, covering all 3 schedules and
        # both reusable modes on primary sm80, plus worst-case sm86 smoke canary.
        pytest.param(89, 128, 128, 3, 8, False, id="sm89-128x128-gated"),
        pytest.param(89, 128, 128, 3, 8, True, id="sm89-128x128-two-update"),
        pytest.param(89, 128, 256, 4, 16, False, id="sm89-128x256-gated"),
        pytest.param(89, 128, 256, 4, 16, True, id="sm89-128x256-two-update"),
        pytest.param(89, 256, 128, 4, 8, False, id="sm89-256x128-gated"),
        pytest.param(89, 256, 128, 4, 8, True, id="sm89-256x128-two-update"),
        pytest.param(80, 128, 128, 3, 8, False, id="sm80-128x128-gated"),
        pytest.param(80, 128, 256, 4, 16, True, id="sm80-128x256-two-update"),
        pytest.param(80, 256, 128, 4, 8, True, id="sm80-256x128-two-update"),
        pytest.param(86, 128, 256, 4, 16, True, id="sm86-canary-128x256-two-update"),
    ],
)
def test_async_copy_residual_compiles_without_spills(
    architecture, block_m, block_n, stages, group_m, reusable
):
    kernel = gluon.int8_async_copy_residual_gemm_kernel
    warps_m, warps_n = block_m // 64, block_n // 64
    signature = {
        "input_ptr": "*i8",
        "weight_ptr": "*i8",
        "output_ptr": "*bf16",
        "input_scale_ptr": "*fp32",
        "weight_scale_ptr": "*fp32",
        "bias_ptr": "*fp32",
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "residual_base_ptr": "*bf16",
        "residual_gate_ptr": "*bf16",
        "residual_indices_ptr": "*i64",
        "residual_reusable_gate_ptr": "*bf16",
        "residual_row_offset": "i32",
        "residual_gate_rows": "i32",
        "residual_reusable_gate_rows": "i32",
    }
    aligned = ("input_ptr", "weight_ptr", "k")
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            kernel,
            signature,
            attrs={(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned},
            constexprs={
                "block_m": block_m,
                "block_n": block_n,
                "block_k": 64,
                "stages": stages,
                "group_m": group_m,
                "warps_m": warps_m,
                "warps_n": warps_n,
                "has_bias": True,
                "whole_k_tiles": True,
                "residual_gate_row_stride": 4096,
                "residual_reusable_gate_row_stride": 4096 if reusable else 0,
                "residual_has_reusable_update": reusable,
                "residual_python_indexing": True,
            },
        ),
        GPUTarget("cuda", architecture, 32),
        {"num_warps": warps_m * warps_n},
    )
    assert compiled.asm["cubin"]
    assert "mma.sync" in compiled.asm["ptx"]
    assert compiled.metadata.shared <= _SM8X_SHARED_MEMORY_LIMIT
    assert spills == 0


@pytest.mark.parametrize(
    ("architecture", "paired", "k_masked"),
    [
        *[
            (arch, paired, km)
            for arch in (80, 89)
            for paired in (False, True)
            for km in (False, True)
        ],
        pytest.param(86, False, True, id="sm86-canary-single-and-multi-masked"),
    ],
)
def test_sm8x_dp4a_gemv_kernels_compile_without_spills(architecture, paired, k_masked):
    target = GPUTarget("cuda", architecture, 32)
    kernel = gemv.int8_dp4a_gemv_kernel
    sig = {
        "x_u32_ptr": "*u32",
        "w_u32_ptr": "*u32",
        "output_ptr": "*bf16",
        "x_scale_ptr": "*fp32",
        "w_scale_ptr": "*fp32",
        "bias_ptr": "*fp32",
        "second_w_u32_ptr": "*u32",
        "second_scale_ptr": "*fp32",
        "second_bias_ptr": "*fp16" if paired else "*bf16",
        "m": "i32",
        "n": "i32",
        "k_u32": "i32",
        "output_row_stride": "i32",
    }
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in ("x_u32_ptr", "w_u32_ptr", "second_w_u32_ptr")
    }
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            kernel,
            sig,
            attrs=attrs,
            constexprs={
                "has_bias": True,
                "paired": paired,
                "second_has_bias": paired,
                "n_masked": k_masked,
                "k_masked": k_masked,
            },
        ),
        target,
        {"num_warps": gemv.GEMV_WARPS_N},
    )
    assert compiled.asm["cubin"]
    assert "dp4a.s32.s32" in compiled.asm["ptx"]
    assert compiled.metadata.shared == 0
    assert spills == 0

    if not paired:
        m_kern = gemv.int8_dp4a_multi_gemv_kernel
        m_sig = {
            "x_u32_ptr": "*u32",
            "x_scale_ptr": "*fp32",
            "w0_ptr": "*u32",
            "s0_ptr": "*fp32",
            "b0_ptr": "*fp32",
            "o0_ptr": "*bf16",
            "n0": "i32",
            "w1_ptr": "*u32",
            "s1_ptr": "*fp32",
            "b1_ptr": "*fp32",
            "o1_ptr": "*bf16",
            "n1": "i32",
            "w2_ptr": "*u32",
            "s2_ptr": "*fp32",
            "b2_ptr": "*fp32",
            "o2_ptr": "*bf16",
            "n2": "i32",
            "w3_ptr": "*u32",
            "s3_ptr": "*fp32",
            "b3_ptr": "*fp32",
            "o3_ptr": "*bf16",
            "n3": "i32",
            "m": "i32",
            "k_u32": "i32",
        }
        m_attrs = {
            (m_kern.arg_names.index(name),): [["tt.divisibility", 16]]
            for name in ("x_u32_ptr", "w0_ptr", "w1_ptr", "w2_ptr", "w3_ptr")
        }
        m_compiled, m_spills = compile_with_spill_stores(
            GluonASTSource(
                m_kern,
                m_sig,
                attrs=m_attrs,
                constexprs={"num_projs": 4, "bias_mask": 0b1011, "k_masked": k_masked},
            ),
            target,
            {"num_warps": gemv.GEMV_WARPS_N},
        )
        assert m_compiled.asm["cubin"]
        assert "dp4a.s32.s32" in m_compiled.asm["ptx"]
        assert m_compiled.metadata.shared == 0
        assert m_spills == 0


_WARP32_ROTATE_QUANTIZE_CONFIGS = [
    ("plain-k256-gs16-bf16", 256, 1, 16, "*bf16", None),
    ("plain-k512-gs64-fp16", 512, 1, 64, "*fp16", None),
    ("plain-k2048-gs256-bf16", 2048, 1, 256, "*bf16", None),
    ("plain-k2048-gs256-fp32", 2048, 1, 256, "*fp32", None),
    ("swiglu-k4096-bf16", 4096, 1, 256, "*bf16", "swiglu"),
    ("gelu-3x2048-bf16", 2048, 3, 256, "*bf16", "gelu_tanh"),
    ("plain-2x4096-bf16", 4096, 2, 256, "*bf16", None),
    ("swiglu-3x4096-bf16", 4096, 3, 256, "*bf16", "swiglu"),
    ("swiglu-4x4096-bf16", 4096, 4, 256, "*bf16", "swiglu"),
    ("swiglu-8x4096-bf16", 4096, 8, 256, "*bf16", "swiglu"),
]


@pytest.mark.parametrize(
    ("architecture", "chunk_size", "num_chunks", "group_size", "dtype", "activation"),
    [
        # Full 10-config matrix on sm120 (pdl=True), complementary covering split across
        # primary sm89/sm80 (pdl=False, worst-case 8x4096 on both), plus sm86/sm121 canaries.
        *[
            pytest.param(120, cs, nc, gs, dt, act, id=f"sm120-{label}")
            for label, cs, nc, gs, dt, act in _WARP32_ROTATE_QUANTIZE_CONFIGS
        ],
        *[
            pytest.param(89, cs, nc, gs, dt, act, id=f"sm89-{label}")
            for idx, (label, cs, nc, gs, dt, act) in enumerate(_WARP32_ROTATE_QUANTIZE_CONFIGS)
            if idx in (0, 1, 3, 5, 6, 9)
        ],
        *[
            pytest.param(80, cs, nc, gs, dt, act, id=f"sm80-{label}")
            for idx, (label, cs, nc, gs, dt, act) in enumerate(_WARP32_ROTATE_QUANTIZE_CONFIGS)
            if idx in (2, 4, 7, 8, 9)
        ],
        pytest.param(86, 4096, 8, 256, "*bf16", "swiglu", id="sm86-canary-swiglu-8x4096-bf16"),
        pytest.param(121, 4096, 8, 256, "*bf16", "swiglu", id="sm121-canary-swiglu-8x4096-bf16"),
    ],
)
def test_nvidia_warp32_rotate_quantize_compiles_without_spills_or_rotation_smem(
    architecture: int,
    chunk_size: int,
    num_chunks: int,
    group_size: int,
    dtype: str,
    activation: str | None,
) -> None:
    """Audit warp32 shfl.sync.bfly.b32 ConvRot inside rotate_quantize_rows_kernel."""
    source = ASTSource(
        kernels_weights.rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "row_width": "i32",
            "gate_bound": "fp32",
            "up_bound": "fp32",
            "gate_alpha": "fp32",
            "up_bias": "fp32",
        },
        constexprs={
            "chunk_size": chunk_size,
            "num_chunks": num_chunks,
            "group_size": group_size,
            "activation_fn": activation,
            "accelerator_backend": "cuda",
            "static_scale_ptr": None,
            "up_first": False,
            "is_clamped": False,
            "has_affine": False,
            "rows": None,
            "pdl_launch_dependents": architecture >= 100,
        },
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled, spills = compile_with_spill_stores(
        source,
        GPUTarget("cuda", architecture, 32),
        {"num_warps": chunk_size // 256},
    )
    assert compiled.asm["cubin"]
    assert "shfl.sync.bfly.b32" in compiled.asm["ptx"]
    assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) is (architecture >= 100)
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64
    assert spills == 0


_WARP32_FUSED_NORM_CONFIGS = [
    (
        "res-norm-nout-k2048-bf16",
        1,
        2048,
        256,
        "*bf16",
        {
            "has_residual": True,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "has_norm_out": True,
        },
    ),
    (
        "res-norm-offset-k4096-fp16",
        1,
        4096,
        256,
        "*fp16",
        {
            "has_residual": True,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "has_norm_weight_offset": True,
        },
    ),
    (
        "grp32x128-silu-k4096-bf16",
        32,
        128,
        256,
        "*bf16",
        {
            "has_rms_norm": True,
            "has_norm_weight": True,
            "is_grouped_weight": True,
            "grouped_in_row": True,
            "has_norm_gate": True,
        },
    ),
    (
        "input-gate-bcast128-static-k4096",
        1,
        4096,
        256,
        "*bf16",
        {
            "has_rms_norm": False,
            "has_norm_gate": True,
            "gate_is_sigmoid": True,
            "gate_broadcast_width": 128,
            "has_static_scale": True,
        },
    ),
    (
        "two-pass-wide-k-bf16",
        1,
        2048,
        256,
        "*bf16",
        {
            "has_residual": True,
            "has_rms_norm": True,
            "has_norm_weight": True,
            "single_pass": False,
        },
    ),
]


@pytest.mark.parametrize(
    ("architecture", "block_g", "block_k", "group_size", "dtype", "flags"),
    [
        # Full 5-config matrix on sm120 (pdl=True), complementary covering split across
        # primary sm89/sm80 (pdl=False, two-pass wide-K on both), plus sm86/sm121 canaries.
        *[
            pytest.param(120, bg, bk, gs, dt, fl, id=f"sm120-{label}")
            for label, bg, bk, gs, dt, fl in _WARP32_FUSED_NORM_CONFIGS
        ],
        *[
            pytest.param(89, bg, bk, gs, dt, fl, id=f"sm89-{label}")
            for idx, (label, bg, bk, gs, dt, fl) in enumerate(_WARP32_FUSED_NORM_CONFIGS)
            if idx in (0, 2, 4)
        ],
        *[
            pytest.param(80, bg, bk, gs, dt, fl, id=f"sm80-{label}")
            for idx, (label, bg, bk, gs, dt, fl) in enumerate(_WARP32_FUSED_NORM_CONFIGS)
            if idx in (1, 3, 4)
        ],
        pytest.param(
            86,
            *_WARP32_FUSED_NORM_CONFIGS[2][1:],
            id="sm86-canary-grp32x128-silu-k4096-bf16",
        ),
        pytest.param(
            121,
            *_WARP32_FUSED_NORM_CONFIGS[2][1:],
            id="sm121-canary-grp32x128-silu-k4096-bf16",
        ),
    ],
)
def test_nvidia_warp32_fused_norm_prepare_compiles_without_spills_or_rotation_smem(
    architecture: int,
    block_g: int,
    block_k: int,
    group_size: int,
    dtype: str,
    flags: dict[str, object],
) -> None:
    """Audit warp32 shfl.sync.bfly.b32 ConvRot inside rms_norm_rotate_quantize_rows_kernel."""
    constexprs: dict[str, object] = {
        "group_size": group_size,
        "has_residual": False,
        "has_rms_norm": False,
        "has_norm_weight": False,
        "is_grouped_weight": False,
        "grouped_in_row": False,
        "has_norm_weight_offset": False,
        "has_norm_gate": False,
        "gate_is_sigmoid": False,
        "has_norm_out": False,
        "has_static_scale": False,
        "single_pass": True,
        "block_g": block_g,
        "block_k": block_k,
        "accelerator_backend": "cuda",
        "reciprocal_scale": False,
        "all_row_contiguous": True,
        "gate_broadcast_width": 1,
        "use_warp32": True,
        "pdl_launch_dependents": architecture >= 100,
        **flags,
    }
    source = ASTSource(
        kernels_weights.rms_norm_rotate_quantize_rows_kernel,
        {
            "x_ptr": dtype,
            "res_ptr": dtype if constexprs["has_residual"] else "*i8",
            "w_ptr": dtype,
            "gate_ptr": dtype,
            "norm_out_ptr": dtype if constexprs["has_norm_out"] else "*i8",
            "q_ptr": "*i8",
            "scale_ptr": "*fp32",
            "static_scale_ptr": "*fp32",
            "rows": "i32",
            "row_width": "i32",
            "num_groups": "i32",
            "group_dim": "i32",
            "sx_row": "i32",
            "sr_row": "i32",
            "sw_group": "i32",
            "sw": "i32",
            "sg_row": "i32",
            "sn_row": "i32",
            "eps": "fp32",
            "weight_offset": "fp32",
        },
        constexprs=constexprs,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(8)},
    )
    tile_elems = block_g * block_k
    compiled, spills = compile_with_spill_stores(
        source,
        GPUTarget("cuda", architecture, 32),
        {"num_warps": tile_elems // 256},
    )
    assert compiled.asm["cubin"]
    assert "shfl.sync.bfly.b32" in compiled.asm["ptx"]
    assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) is (architecture >= 100)
    assert "sizePerThread = [1], threadsPerWarp = [32]" in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 64
    assert spills == 0

"""Tests for the offline ConvRot INT8 linear execution-plan tuner."""

import pytest
import torch
from lib.convrot import ConvRotConfig, ConvRotShape
from lib.tuning import TuningPhase
from tune_convrot_int8_linear import (
    _candidate_plans,
    _make_candidate,
    _parse_args,
    _plan_name,
    _validate_args,
    make_convrot_int8_workload,
)

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8._nvidia.policy import select_execution_plan


def _production_plan():
    return select_execution_plan(
        AcceleratorTarget("cuda", "sm120"),
        in_features=4096,
    )


def _workload(
    *,
    rows: int = 2,
    out_features: int = 96,
    in_features: int = 512,
    target: AcceleratorTarget | None = None,
):
    return make_convrot_int8_workload(
        ConvRotShape("custom", rows, out_features, in_features),
        ConvRotConfig(torch.bfloat16, 256, 0),
        device=torch.device("cpu"),
        target=target if target is not None else AcceleratorTarget("cuda", "sm120"),
    )


def test_tuner_defaults_to_complete_production_device_path() -> None:
    arguments = _parse_args([])

    assert arguments.rows == 8192
    assert arguments.out_features == 4096
    assert arguments.in_features == 6144
    assert arguments.group_size == 256
    assert arguments.dtype == "bfloat16"
    assert arguments.input_activation is None
    assert not arguments.bias
    assert arguments.phase is TuningPhase.PREPARED_EXECUTION
    assert arguments.fuse_rotation_quantization is None
    assert arguments.fused_num_warps is None
    assert arguments.rotation_num_warps is None
    assert arguments.quantization_num_warps is None
    assert arguments.matmul_block_m is None
    assert arguments.matmul_block_n is None
    assert arguments.matmul_block_k is None
    assert arguments.matmul_num_warps is None
    assert arguments.matmul_num_stages is None
    assert arguments.minimum_sqnr_db == 20.0


def test_tuner_input_activation_is_enabled_only_explicitly() -> None:
    assert _parse_args([]).input_activation is None
    assert _parse_args(["--input-activation", "gelu_tanh"]).input_activation == "gelu_tanh"
    assert _parse_args(["--input-activation", "swiglu"]).input_activation == "swiglu"
    with pytest.raises(SystemExit):
        _parse_args(["--input-activation", "none"])


def test_tuner_bias_is_enabled_only_explicitly() -> None:
    assert not _parse_args([]).bias
    assert _parse_args(["--bias"]).bias
    assert not _parse_args(["--no-bias"]).bias


def test_omitted_axes_measure_only_the_production_plan() -> None:
    production_plan = _production_plan()

    assert _candidate_plans(_parse_args([]), production_plan) == (production_plan,)


def test_amd_tuning_accepts_its_preparation_warp_count_and_preserves_backend_constraints():
    workload = make_convrot_int8_workload(
        ConvRotShape("test", 2, 3, 16384),
        ConvRotConfig(torch.bfloat16),
        device=torch.device("cpu"),
        target=AcceleratorTarget("hip", "gfx1201"),
    )
    assert _candidate_plans(_parse_args([]), workload.production_plan) == (
        workload.production_plan,
    )
    arguments = _parse_args(["--fused-num-warps", "32", "--matmul-block-k", "256"])
    (plan,) = _candidate_plans(arguments, workload.production_plan)
    assert plan.fused_num_warps == 32
    assert plan.matmul_block_k == 256
    with pytest.raises(SystemExit, match="no supported execution plans"):
        _candidate_plans(arguments, _production_plan())
    with pytest.raises(SystemExit, match="no supported execution plans"):
        _candidate_plans(_parse_args(["--matmul-num-warps", "2"]), workload.production_plan)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--matmul-kernel", "triton"],
        ["--matmul-kernel", "gluon_async_copy"],
        ["--matmul-kernel", "gluon_tma"],
        ["--matmul-group-m", "16"],
    ],
)
def test_amd_tuning_rejects_nvidia_only_axes(arguments):
    workload = _workload(target=AcceleratorTarget("hip", "gfx1201"))
    with pytest.raises(SystemExit, match="require an NVIDIA execution plan"):
        _candidate_plans(_parse_args(arguments), workload.production_plan)


def _sm8x_plan():
    return select_execution_plan(AcceleratorTarget("cuda", "sm89"), in_features=6144)


def test_tuner_accepts_large_async_copy_tile() -> None:
    production = _sm8x_plan()
    assert _candidate_plans(
        _parse_args(["--matmul-block-m", "128", "--matmul-block-n", "256"]),
        production,
    ) == (production,)
    (tall,) = _candidate_plans(
        _parse_args(["--matmul-block-m", "256", "--matmul-block-n", "128"]),
        production,
    )
    assert (tall.matmul_block_m, tall.matmul_block_n) == (256, 128)


def test_tuner_skips_unsupported_stage_combinations(capsys) -> None:
    plans = _candidate_plans(_parse_args(["--matmul-num-stages", "2", "3", "4"]), _sm8x_plan())
    assert {plan.matmul_num_stages for plan in plans} == {3, 4}
    assert "Skipped 1 unsupported candidate" in capsys.readouterr().err


def test_tuner_compares_explicit_kernels_and_grouping_on_sm120() -> None:
    args = _parse_args(
        [
            "--matmul-kernel",
            "triton",
            "gluon_async_copy",
            "--matmul-block-m",
            "128",
            "256",
            "--matmul-block-n",
            "128",
            "--matmul-block-k",
            "64",
            "--matmul-num-warps",
            "4",
            "8",
            "--matmul-group-m",
            "0",
            "8",
        ]
    )
    plans = _candidate_plans(args, _production_plan())
    assert len(plans) == 8
    assert {plan.matmul_kernel for plan in plans} == {"triton", "gluon_async_copy"}
    assert {plan.matmul_group_m for plan in plans} == {0, 8}
    assert len({_plan_name(plan) for plan in plans}) == len(plans)


def test_tuner_compares_tma_and_triton_kernels_on_sm120(capsys) -> None:
    args = _parse_args(
        [
            "--matmul-kernel",
            "triton",
            "gluon_tma",
            "--matmul-block-m",
            "128",
            "--matmul-block-n",
            "128",
            "256",
            "--matmul-block-k",
            "64",
            "--matmul-num-warps",
            "4",
            "8",
            "--matmul-group-m",
            "8",
            "16",
        ]
    )
    plans = _candidate_plans(args, _production_plan())
    assert len(plans) == 10
    assert {plan.matmul_kernel for plan in plans} == {"triton", "gluon_tma"}
    assert (
        "Skipped 6 unsupported candidate(s): ConvRot TMA GEMM requires" in capsys.readouterr().err
    )


def test_tuner_rejects_search_with_no_supported_configurations() -> None:
    with pytest.raises(SystemExit, match="no supported execution plans"):
        _candidate_plans(_parse_args(["--matmul-num-stages", "1", "2"]), _sm8x_plan())


def test_explicit_axes_form_a_deduplicated_cartesian_search() -> None:
    arguments = _parse_args(
        [
            "--fuse-rotation-quantization",
            "--fused-num-warps",
            "4",
            "8",
            "--matmul-kernel",
            "triton",
            "--matmul-block-m",
            "32",
            "64",
            "64",
            "--matmul-block-n",
            "64",
            "128",
            "--matmul-num-stages",
            "2",
            "3",
        ]
    )

    plans = _candidate_plans(arguments, _production_plan())

    assert len(plans) == 16
    assert len({tuple(plan.as_dict().items()) for plan in plans}) == 16


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("--fuse-rotation-quantization", True),
        ("--no-fuse-rotation-quantization", False),
    ],
)
def test_fusion_boolean_override(option: str, expected: bool) -> None:
    plan = _candidate_plans(_parse_args([option]), _production_plan())[0]

    assert plan.fuse_rotation_quantization is expected


def test_fused_warp_search_requires_fused_candidate() -> None:
    arguments = _parse_args(
        [
            "--no-fuse-rotation-quantization",
            "--fused-num-warps",
            "4",
            "8",
        ]
    )

    with pytest.raises(SystemExit, match="requires --fuse-rotation-quantization"):
        _candidate_plans(arguments, _production_plan())


def test_split_warp_axes_require_split_candidate() -> None:
    arguments = _parse_args(
        [
            "--fuse-rotation-quantization",
            "--rotation-num-warps",
            "2",
            "4",
        ]
    )

    with pytest.raises(SystemExit, match="require --no-fuse-rotation-quantization"):
        _candidate_plans(arguments, _production_plan())


def test_split_warp_axes_form_candidate_search() -> None:
    arguments = _parse_args(
        [
            "--no-fuse-rotation-quantization",
            "--rotation-num-warps",
            "2",
            "4",
            "--quantization-num-warps",
            "4",
            "8",
        ]
    )

    plans = _candidate_plans(arguments, _production_plan())

    assert len(plans) == 4
    assert {(plan.rotation_num_warps, plan.quantization_num_warps) for plan in plans} == {
        (2, 4),
        (2, 8),
        (4, 4),
        (4, 8),
    }


def test_candidate_limit_prevents_accidental_compile_explosion() -> None:
    arguments = _parse_args(
        [
            "--matmul-block-m",
            "32",
            "64",
            "--matmul-block-n",
            "64",
            "128",
            "--max-candidates",
            "3",
        ]
    )

    with pytest.raises(SystemExit, match="search expands to 4 candidates"):
        _candidate_plans(arguments, _production_plan())


def test_candidate_configuration_contains_flat_execution_plan_fields() -> None:
    plan = _production_plan()
    candidate = _make_candidate(plan, _workload())

    assert plan.as_dict().items() <= candidate.configuration.items()
    assert "preparation" not in candidate.configuration
    assert candidate.configuration["dtype"] == "bfloat16"


@pytest.mark.parametrize(
    "target", [AcceleratorTarget("cuda", "sm120"), AcceleratorTarget("hip", "gfx1201")]
)
def test_candidate_provider_injects_plan_into_complete_operator(
    monkeypatch: pytest.MonkeyPatch, target: AcceleratorTarget
) -> None:
    workload = _workload(target=target)
    plan = workload.production_plan
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.empty((2, 96), device="meta")

    monkeypatch.setattr(workload.backend, "run_linear", fake_run)
    operation = _make_candidate(plan, workload).build()

    output = operation.run()

    assert output.shape == (2, 96)
    assert calls[0][1]["execution_plan"] is plan
    assert calls[0][1]["activation_fn"] is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--rows", "0"], "must all be positive"),
        (["--in-features", "65", "--group-size", "64"], "must be divisible"),
        (["--minimum-sqnr-db=nan"], "minimum SQNR must be finite"),
        (["--max-candidates", "0"], "maximum candidate count must be positive"),
    ],
)
def test_tuner_rejects_invalid_arguments(arguments: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        _validate_args(_parse_args(arguments))

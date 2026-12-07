import pytest
import torch
from lib.attention import AttentionConfig
from lib.tuning import TuningPhase
from tune_piper_attention import (
    _AttentionBackend,
    _candidate_plans,
    _make_candidate,
    _parse_args,
    _validate_args,
)

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia.policy import select_execution_plan

_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")
_SM89 = AcceleratorTarget(backend="cuda", architecture="sm89")


def _production_plan(*, head_dim: int = 128, is_causal: bool = False):
    return select_execution_plan(_SM120, head_dim=head_dim, is_causal=is_causal)


def _sm89_production_plan(head_dim: int = 128):
    return select_execution_plan(_SM89, head_dim=head_dim, is_causal=False)


def test_tuner_defaults_to_production_plan() -> None:
    arguments = _parse_args([])

    assert arguments.heads == 16
    assert arguments.phase is TuningPhase.PREPARED_EXECUTION
    assert arguments.minimum_sqnr_db == 20.0
    assert arguments.block_m is None
    assert arguments.max_registers is None
    assert arguments.fuse_query_quantization is None


def test_omitted_axes_measure_only_the_production_plan() -> None:
    production_plan = _production_plan()
    plans = _candidate_plans(_parse_args([]), production_plan)

    assert plans == (production_plan,)


def test_sm89_tuner_defaults_to_production_preparation() -> None:
    production_plan = _sm89_production_plan()

    assert _candidate_plans(_parse_args([]), production_plan) == (production_plan,)


def test_capped_and_uncapped_gluon_candidate_names() -> None:
    tensor = torch.empty((1, 1, 8, 128), device="meta")
    capped = _make_candidate(
        _sm89_production_plan(128),
        (tensor, tensor, tensor),
        config=AttentionConfig(dtype=torch.float16, scale=128**-0.5, seed=7),
    )
    assert capped.name == "gluon-regs232-m64-prep-q"

    uncapped = _make_candidate(
        _sm89_production_plan(64),
        (tensor, tensor, tensor),
        config=AttentionConfig(dtype=torch.float16, scale=64**-0.5, seed=7),
    )
    assert uncapped.name == "gluon-m128-fused-q"


def test_explicit_axes_form_a_deduplicated_cartesian_search() -> None:
    arguments = _parse_args(
        [
            "--block-m",
            "64",
            "128",
            "128",
            "--max-registers",
            "0",
            "232",
            "232",
            "--fuse-query-quantization",
        ]
    )

    plans = _candidate_plans(arguments, _production_plan())

    assert len(plans) == 4
    assert len({tuple(plan.as_dict().items()) for plan in plans}) == 4
    assert {plan.max_registers for plan in plans} == {None, 232}
    assert all(plan.fuse_query_quantization for plan in plans)


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("--no-fuse-query-quantization", False),
        ("--fuse-query-quantization", True),
    ],
)
def test_fuse_query_quantization_boolean_override(option: str, expected: bool) -> None:
    plans = _candidate_plans(_parse_args([option]), _production_plan())

    assert [plan.fuse_query_quantization for plan in plans] == [expected]


def test_candidate_configuration_uses_raw_execution_plan_fields() -> None:
    plan = _production_plan()
    tensor = torch.empty((1, 1, 8, 128), device="meta")

    candidate = _make_candidate(
        plan,
        (tensor, tensor, tensor),
        config=AttentionConfig(dtype=torch.float16, scale=128**-0.5, seed=7),
    )

    assert plan.as_dict().items() <= candidate.configuration.items()
    assert candidate.configuration["seed"] == 7


def test_candidate_limit_prevents_accidental_compile_explosion() -> None:
    arguments = _parse_args(
        [
            "--block-m",
            "64",
            "128",
            "--max-registers",
            "0",
            "232",
            "--max-candidates",
            "3",
        ]
    )

    with pytest.raises(SystemExit, match="search expands to 4 candidates"):
        _candidate_plans(arguments, _production_plan())


def test_tuner_rejects_causal_cross_attention() -> None:
    arguments = _parse_args(["--causal", "--sequence", "128", "--kv-sequence", "256"])

    with pytest.raises(SystemExit, match="equal query and key/value lengths"):
        _validate_args(arguments)


@pytest.mark.parametrize("value", ["32", "256"])
def test_tuner_rejects_out_of_range_max_registers(value: str) -> None:
    arguments = _parse_args(["--max-registers", value])

    with pytest.raises(SystemExit, match=r"64\.\.255"):
        _validate_args(arguments)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_tuner_rejects_nonfinite_minimum_sqnr(value: str) -> None:
    arguments = _parse_args([f"--minimum-sqnr-db={value}"])

    with pytest.raises(SystemExit, match="minimum SQNR must be finite"):
        _validate_args(arguments)


@pytest.mark.parametrize(
    ("phase", "expected_prepares"),
    [
        (TuningPhase.PREPARED_EXECUTION, 1),
        (TuningPhase.OPERATOR_END_TO_END, 2),
    ],
)
def test_candidate_phase_controls_preparation_frequency(
    phase: TuningPhase,
    expected_prepares: int,
) -> None:
    prepare_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    launch_calls: list[int] = []
    plan = _production_plan()
    tensor = torch.empty((1, 1, 8, 128), device="meta")
    expected_output = torch.empty_like(tensor)

    def fake_prepare(*args, **kwargs) -> int:
        prepare_calls.append((args, kwargs))
        return len(prepare_calls)

    def fake_launch(prepared: int) -> torch.Tensor:
        launch_calls.append(prepared)
        return expected_output

    operation = _make_candidate(
        plan,
        (tensor, tensor, tensor),
        config=AttentionConfig(dtype=torch.float16, scale=128**-0.5, seed=7),
        phase=phase,
        backend=_AttentionBackend(prepare=fake_prepare, launch=fake_launch),
    ).build()
    first = operation.run()
    second = operation.run()

    assert first is expected_output
    assert second is expected_output
    assert len(prepare_calls) == expected_prepares
    assert launch_calls == ([1, 1] if phase is TuningPhase.PREPARED_EXECUTION else [1, 2])
    assert prepare_calls[0][0][3:] == (128**-0.5, False)
    assert prepare_calls[0][1] == {"execution_plan": plan}

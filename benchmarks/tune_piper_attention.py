"""Tune a small Piper Attention schedule search offline."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import torch
from lib.attention import (
    AttentionConfig,
    AttentionInputs,
    AttentionShape,
    attention_dtype,
    make_attention_inputs,
    run_sdpa,
)
from lib.attention_tuning import (
    add_attention_tuning_arguments,
    validate_attention_tuning_arguments,
)
from lib.case_cli import apply_case
from lib.environment import capture_environment
from lib.providers import Implementation, Operation
from lib.quality import measure_quality
from lib.reporting import output_target
from lib.tuning import (
    TuningPhase,
    boolean_tuning_axis,
    meets_minimum_sqnr,
    parse_optional_integer,
    phase_operation,
    report_tuning_run,
    tune_candidates,
    tuning_axis,
    validate_tuning_candidate_count,
)

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import gluon_async_copy as piper_attention_backend
from piper_kernels.attention._piper._nvidia.policy import PiperAttentionExecutionPlan


def _validate_args(arguments: argparse.Namespace) -> None:
    """Validate shared attention controls and Gluon register limits."""
    validate_attention_tuning_arguments(arguments)
    if arguments.max_registers is not None:
        for limit in arguments.max_registers:
            if limit is not None and not 64 <= limit <= 255:
                raise SystemExit("--max-registers entries must be 0 (uncapped) or in 64..255")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_attention_tuning_arguments(parser)
    parser.add_argument(
        "--max-registers",
        type=parse_optional_integer,
        metavar="N",
        nargs="+",
        help="register cap per thread (64..255); 0 leaves registers uncapped",
    )
    parser.add_argument(
        "--fuse-query-quantization",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="quantize floating-point Q in the kernel prologue; omitted retains production",
    )
    return apply_case(parser.parse_args(argv), argv, attention=True)


def _candidate_plans(
    args: argparse.Namespace,
    production_plan: PiperAttentionExecutionPlan,
) -> tuple[PiperAttentionExecutionPlan, ...]:
    """Build an explicit bounded search around production policy."""
    axes = (
        tuning_axis(args.block_m, production_plan.block_m),
        tuning_axis(args.max_registers, production_plan.max_registers),
        boolean_tuning_axis(
            args.fuse_query_quantization,
            production_plan.fuse_query_quantization,
        ),
    )
    validate_tuning_candidate_count(axes, args.max_candidates)
    return tuple(
        replace(
            production_plan,
            block_m=block_m,
            max_registers=max_registers,
            fuse_query_quantization=fuse_query_quantization,
        )
        for (block_m, max_registers, fuse_query_quantization) in product(*axes)
    )


def _plan_name(plan: PiperAttentionExecutionPlan) -> str:
    registers = "" if plan.max_registers is None else f"regs{plan.max_registers}-"
    query_mode = "fused-q" if plan.fuse_query_quantization else "prep-q"
    return f"gluon-{registers}m{plan.block_m}-{query_mode}"


@dataclass(frozen=True, slots=True)
class _AttentionBackend[PreparedT]:
    """Explicit prepare/launch pair bound by the Piper Attention tuner."""

    prepare: Callable[..., PreparedT]
    launch: Callable[[PreparedT], torch.Tensor]


_DEFAULT_BACKEND = _AttentionBackend(
    prepare=piper_attention_backend.prepare_attention,
    launch=piper_attention_backend.launch_attention,
)


def _make_candidate[PreparedT](
    plan: PiperAttentionExecutionPlan,
    inputs: AttentionInputs,
    *,
    config: AttentionConfig,
    phase: TuningPhase = TuningPhase.PREPARED_EXECUTION,
    backend: _AttentionBackend[PreparedT] | None = None,
) -> Implementation[Operation[torch.Tensor]]:
    name = _plan_name(plan)
    query, key, value = inputs
    scale = config.scale if config.scale is not None else query.shape[-1] ** -0.5

    def build_operation() -> Operation[torch.Tensor]:
        def bind[T](selected: _AttentionBackend[T]) -> Operation[torch.Tensor]:
            prepare_kwargs: dict[str, object] = {"execution_plan": plan}
            if config.window_left is not None:
                prepare_kwargs["window_left"] = config.window_left
            if config.window_right is not None:
                prepare_kwargs["window_right"] = config.window_right
            return phase_operation(
                lambda: selected.prepare(
                    query,
                    key,
                    value,
                    scale,
                    config.is_causal,
                    **prepare_kwargs,
                ),
                selected.launch,
                phase=phase,
                synchronize=torch.cuda.synchronize,
            )

        return bind(_DEFAULT_BACKEND) if backend is None else bind(backend)

    return Implementation(
        name=name,
        configuration={
            **config.as_dict(),
            "algorithm": "piper_attention",
            **plan.as_dict(),
        },
        build=build_operation,
    )


@torch.inference_mode()
def _main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    _validate_args(args)
    if not torch.cuda.is_available():
        raise SystemExit("Piper Attention tuning requires an available NVIDIA GPU")
    device = torch.device("cuda")
    target = AcceleratorTarget.from_device(device)
    if not target.supports_uint8_int8_mma:
        raise SystemExit("Piper Attention tuning requires NVIDIA SM8x or SM12x")

    key_value_length = args.kv_sequence or args.sequence
    shape = AttentionShape(
        args.batch_size,
        args.heads,
        args.sequence,
        key_value_length,
        args.head_dim,
        args.kv_heads,
    )
    scale = args.head_dim**-0.5
    window_left = getattr(args, "window_left", None)
    window_right = getattr(args, "window_right", None)
    config = AttentionConfig(
        dtype=attention_dtype(args.dtype),
        is_causal=args.causal,
        scale=scale,
        seed=args.seed,
        window_left=window_left,
        window_right=window_right,
    )
    inputs = make_attention_inputs(shape, config=config, device=device)
    query, _, _ = inputs
    window_mode = (
        "windowed"
        if (window_left is not None or (not args.causal and window_right not in (None, 0)))
        else ("causal" if (args.causal or window_right == 0) else "none")
    )
    production_plan = piper_attention_backend.default_execution_plan(
        query,
        args.causal,
        target=target,
        window_mode=window_mode,
    )
    candidates = tuple(
        _make_candidate(
            plan,
            inputs,
            config=config,
            phase=args.phase,
        )
        for plan in _candidate_plans(args, production_plan)
    )
    expected = run_sdpa(inputs, config)
    run = tune_candidates(
        candidates,
        case_id=args.case,
        tuning="piper_attention_execution_plan",
        shape=shape.as_dict(),
        environment=capture_environment(Path(__file__).resolve().parents[1]),
        phase=args.phase,
        warmup_ms=args.warmup_ms,
        measurement_time_ms=args.measurement_time_ms,
        measure_candidate_quality=lambda output: measure_quality(output, expected),
        quality_gate=lambda quality: meets_minimum_sqnr(quality, args.minimum_sqnr_db),
    )
    report_tuning_run(run, output_target(args))


def main() -> None:
    """Run the Piper Attention schedule search."""
    _main()


if __name__ == "__main__":
    main()

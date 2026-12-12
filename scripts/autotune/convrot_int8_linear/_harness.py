"""Shared synthetic W8A8 GPU workload builders for ConvRot INT8 linear autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import device_sm_count, select_int8_split_k
from piper_kernels.ops._linear.convrot.int8 import kernels as shared_kernels
from piper_kernels.ops._linear.convrot.int8.contracts import (
    GemmOperands,
    Int8LinearBackend,
    LinearExecutionPlan,
)

from ..engine import StageHarness, triton_spills


@dataclass(frozen=True, slots=True)
class PreparedLinearFixture:
    """Deterministic synthetic prepared W8A8 ConvRot INT8 tensors on a target GPU."""

    operands: GemmOperands
    bias_operands: GemmOperands
    dtype: torch.dtype


def make_prepared_fixture(
    dev: torch.device,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 101,
) -> PreparedLinearFixture:
    """Allocate deterministic prepared INT8 activations, weights, scales, and bias on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    input_qdata = torch.randint(
        -127, 128, (rows, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    input_scale = torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.01
    weight_qdata = torch.randint(
        -127, 128, (out_features, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    weight_scale = (
        torch.rand((out_features, 1), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.005
    ) / max(1.0, (in_features / 256.0) ** 0.5)
    bias = torch.randn((out_features,), generator=gen, device=dev, dtype=dtype) * 0.1
    output = torch.empty((rows, out_features), device=dev, dtype=dtype)
    operands = GemmOperands(
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=None,
        output=output,
        second_weight=weight_qdata,
        second_scale=weight_scale,
        second_bias=None,
        paired=False,
    )
    bias_operands = GemmOperands(
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=bias,
        output=output,
        second_weight=weight_qdata,
        second_scale=weight_scale,
        second_bias=None,
        paired=False,
    )
    return PreparedLinearFixture(operands=operands, bias_operands=bias_operands, dtype=dtype)


class GemmConfigLike(Protocol):
    """Structural contract for vendor ConvRot INT8 linear GEMM configs."""

    @property
    def block_m(self) -> int: ...

    @property
    def block_n(self) -> int: ...

    @property
    def block_k(self) -> int: ...

    @property
    def group_m(self) -> int: ...


type KernelProbeGroup = tuple[object, Sequence[tuple[int, int, int]]]


def build_gemm_harness[ShapeT, CfgT: GemmConfigLike](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_backend_for_cfg: Callable[[CfgT], Int8LinearBackend],
    spill_probe_groups: Callable[[CfgT], tuple[Sequence[KernelProbeGroup], bool]],
    workloads_for_shape: Callable[[ShapeT], Sequence[tuple[int, int, int]]],
    runner_seed_base: int = 100,
    spill_seed_base: int = 700,
) -> StageHarness[ShapeT, CfgT]:
    """Build a shared GPU GEMM harness parameterized by vendor backend, probes, and workloads."""
    num_sms = device_sm_count(dev)
    include_amd_sgpr = target.is_amd_hip

    @cache
    def resolve_plan(cfg: CfgT, in_features: int) -> LinearExecutionPlan:
        return make_backend_for_cfg(cfg).select_execution_plan(target, in_features=in_features)

    @cache
    def _spill_fixture(m: int, n: int, k: int) -> PreparedLinearFixture:
        return make_prepared_fixture(
            dev, rows=m, out_features=n, in_features=k, seed=spill_seed_base + m + n + k
        )

    def _launch_probes(
        be: Int8LinearBackend,
        cfg: CfgT,
        mnks: Sequence[tuple[int, int, int]],
    ) -> list[Callable[[], object]]:
        probes: list[Callable[[], object]] = []
        for m, n, k in mnks:
            fix = _spill_fixture(m, n, k)
            plan = resolve_plan(cfg, k)
            for ops in (fix.operands, fix.bias_operands):
                probes.append(
                    lambda f=fix, o=ops, p=plan: be.launch_prepared_linear(
                        o, logical_dtype=f.dtype, execution_plan=p, target=target
                    )
                )
        return probes

    def spills(_shape: ShapeT, cfg: CfgT) -> int:
        be = make_backend_for_cfg(cfg)
        groups, check_splitk = spill_probe_groups(cfg)
        worst = max(
            triton_spills(
                kernel,
                _launch_probes(be, cfg, mnks),
                include_amd_sgpr=include_amd_sgpr,
            )
            for kernel, mnks in groups
        )
        if (
            check_splitk
            and cfg.block_m <= 16
            and cfg.group_m == 0
            and select_int8_split_k(
                num_sms,
                rows=1,
                out_features=512,
                in_features=16384,
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                group_m=0,
            )
            > 1
        ):
            worst = max(
                worst,
                triton_spills(
                    shared_kernels.int8_gemm_splitk_kernel,
                    _launch_probes(be, cfg, ((1, 512, 16384),)),
                    include_amd_sgpr=include_amd_sgpr,
                ),
            )
        return worst

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for m, n, k in workloads_for_shape(shape):
            fix = make_prepared_fixture(
                dev,
                rows=m,
                out_features=n,
                in_features=k,
                seed=runner_seed_base + m + n + k,
            )

            def _make_runner(
                f: PreparedLinearFixture = fix, width: int = k
            ) -> Callable[[CfgT], torch.Tensor]:
                def _run(cfg: CfgT) -> torch.Tensor:
                    make_backend_for_cfg(cfg).launch_prepared_linear(
                        f.operands,
                        logical_dtype=f.dtype,
                        execution_plan=resolve_plan(cfg, width),
                        target=target,
                    )
                    return f.operands.output

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


__all__ = [
    "GemmConfigLike",
    "KernelProbeGroup",
    "PreparedLinearFixture",
    "build_gemm_harness",
    "make_prepared_fixture",
]

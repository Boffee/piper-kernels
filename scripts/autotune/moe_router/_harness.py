"""Shared GPU workload harnesses and spill probes for ``moe_router`` autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe_router._tuning import TopKConfig
from piper_kernels.ops._moe_router.contracts import MoERouterBackend
from piper_kernels.ops._moe_router.dispatch import moe_router_dispatch
from piper_kernels.ops._moe_router.kernels import moe_router_reduce_topk_kernel

from ..engine import CandidateFamily, StageHarness, triton_spills


@dataclass(frozen=True, slots=True)
class RouterWorkloadSpec:
    """Declarative shape/feature spec for one ``moe_router`` benchmark workload."""

    rows: int
    num_experts: int
    hidden_size: int
    top_k: int = 8
    num_shared_gates: int = 0
    fp32_weight: bool = False
    has_bias: bool = False
    has_corr: bool = False
    convrot_group_size: int = 0


@dataclass(frozen=True, slots=True)
class RouterFixture:
    """Deterministic synthetic tensors for ``moe_router_dispatch`` benchmarking."""

    x: torch.Tensor
    weight: torch.Tensor
    top_k: int
    bias: torch.Tensor | None
    correction_bias: torch.Tensor | None
    num_shared_experts: int
    shared_gate_weight: torch.Tensor | None
    convrot_group_size: int


TOPK_SPACE: tuple[CandidateFamily[TopKConfig], ...] = (
    CandidateFamily(
        TopKConfig,
        axes={
            "small_e_warps": (4, 8),
            "large_e_warps": (4, 8),
        },
    ),
)

TOPK_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(
        rows=1,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=16,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=128,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=1,
        num_experts=2048,
        hidden_size=2048,
        top_k=64,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=128,
        num_experts=2048,
        hidden_size=2048,
        top_k=64,
        num_shared_gates=1,
        has_bias=True,
        convrot_group_size=256,
    ),
)

TOPK_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(
        rows=128,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=128,
        num_experts=2048,
        hidden_size=2048,
        top_k=64,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
        convrot_group_size=256,
    ),
)


def make_router_fixture(
    dev: torch.device,
    spec: RouterWorkloadSpec,
    *,
    seed: int,
) -> RouterFixture:
    """Allocate a deterministic synthetic ``moe_router`` fixture on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale = spec.hidden_size**-0.5
    x = torch.randn((spec.rows, spec.hidden_size), generator=gen, dtype=torch.bfloat16).to(dev)
    w_dtype = torch.float32 if spec.fp32_weight else torch.bfloat16
    weight = (torch.randn((spec.num_experts, spec.hidden_size), generator=gen) * scale).to(
        device=dev, dtype=w_dtype
    )
    bias = (
        torch.randn((spec.num_experts,), generator=gen, dtype=torch.float32).to(dev) * 0.05
        if spec.has_bias
        else None
    )
    corr = (
        torch.randn((spec.num_experts,), generator=gen, dtype=torch.float32).to(dev) * 0.02
        if spec.has_corr
        else None
    )
    sw = (
        (torch.randn((spec.num_shared_gates, spec.hidden_size), generator=gen) * scale).to(
            device=dev, dtype=torch.bfloat16
        )
        if spec.num_shared_gates > 0
        else None
    )
    return RouterFixture(
        x=x,
        weight=weight,
        top_k=spec.top_k,
        bias=bias,
        correction_bias=corr,
        num_shared_experts=spec.num_shared_gates,
        shared_gate_weight=sw,
        convrot_group_size=spec.convrot_group_size,
    )


def run_router_fixture(fix: RouterFixture, backend: MoERouterBackend) -> torch.Tensor:
    """Execute ``moe_router_dispatch`` with ``backend`` and return FP32 ``topk_weights``."""
    _, topk_weights, _, _ = moe_router_dispatch(
        fix.x,
        fix.weight,
        top_k=fix.top_k,
        bias=fix.bias,
        scoring="softmax",
        renormalize=True,
        correction_bias=fix.correction_bias,
        scaling_factor=1.0,
        num_shared_experts=fix.num_shared_experts,
        shared_gate_weight=fix.shared_gate_weight,
        convrot_group_size=fix.convrot_group_size,
        convrot_input_scale=None,
        backend=backend,
    )
    return topk_weights


def build_router_stage_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Sequence[RouterWorkloadSpec],
    spill_pairs: Sequence[tuple[object, Sequence[RouterWorkloadSpec]]],
    make_be: Callable[[CfgT], MoERouterBackend],
    seed_base: int = 100,
) -> StageHarness[str, CfgT]:
    """Build a Model C harness running ``workloads`` and probing ``spill_pairs``."""
    is_amd = target.is_amd_hip

    @cache
    def _spill_fixture(spec: RouterWorkloadSpec) -> RouterFixture:
        return make_router_fixture(
            dev,
            spec,
            seed=seed_base + 500 + spec.rows + spec.num_experts + spec.hidden_size,
        )

    def spills(_shape: str, cfg: CfgT) -> int:
        be = make_be(cfg)
        worst = 0
        for kernel, specs in spill_pairs:
            probes: list[Callable[[], object]] = []
            for spec in specs:
                fix = _spill_fixture(spec)
                probes.append(lambda _fix=fix, _be=be: run_router_fixture(_fix, _be))
            worst = max(worst, triton_spills(kernel, probes, include_amd_sgpr=is_amd))
        return worst

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for idx, spec in enumerate(workloads):
            fix = make_router_fixture(dev, spec, seed=seed_base + idx)

            def _make_runner(f: RouterFixture = fix) -> Callable[[CfgT], torch.Tensor]:
                return lambda cfg, _f=f: run_router_fixture(_f, make_be(cfg))

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


def build_topk_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[TopKConfig], MoERouterBackend],
) -> StageHarness[str, TopKConfig]:
    """Build a Model C harness for Stage-2 ``moe_router.topk`` across ``E=256`` and ``E=2048``."""
    return build_router_stage_harness(
        dev,
        target,
        workloads=TOPK_WORKLOADS,
        spill_pairs=((moe_router_reduce_topk_kernel, TOPK_SPILL_SPECS),),
        make_be=make_be,
        seed_base=300,
    )


__all__ = [
    "TOPK_SPACE",
    "TOPK_SPILL_SPECS",
    "TOPK_WORKLOADS",
    "RouterFixture",
    "RouterWorkloadSpec",
    "build_router_stage_harness",
    "build_topk_harness",
    "make_router_fixture",
    "run_router_fixture",
]

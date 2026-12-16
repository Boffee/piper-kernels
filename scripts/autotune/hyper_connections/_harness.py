"""Shared GPU workload harnesses, fixtures, and rule builders for Hyper-Connections autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections._tuning import (
    MhcProjConfig,
    MhcProjRule,
    match_mhc_proj_config,
)
from piper_kernels.ops._hyper_connections.contracts import HyperConnectionsBackend
from piper_kernels.ops._hyper_connections.dispatch import (
    hc_gate_mix_triton,
    hc_prepare_int8_triton,
    hc_prepare_triton,
    mhc_prepare_triton,
)
from piper_kernels.ops._hyper_connections.kernels import mhc_rms_proj_kernel
from piper_kernels.ops._hyper_connections.validation import HcPrologue
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    build_workload_stage_harness,
    compress_rules,
    max_kernel_spills,
    register_stage,
    unaligned_spills,
)

MHC_PROJ_SHAPES: tuple[tuple[bool, bool, int], ...] = (
    (False, False, 32),
    (False, False, 64),
    (False, True, 32),
    (False, True, 64),
    (True, False, 32),
    (True, False, 64),
)

MHC_PROJ_SPACE: tuple[CandidateFamily[MhcProjConfig], ...] = (
    CandidateFamily(
        MhcProjConfig,
        axes={
            "block_m": (16, 32, 64),
            "block_k": (32, 64),
            "num_warps": (2, 4, 8),
            "num_stages": Refine(
                (1, 2),
                coarse=lambda t, s, _v: 1 if (t.is_amd_hip or s[0]) else 2,
            ),
        },
    ),
)


def _up_group_size(rank: int) -> int:
    for size in (256, 64, 16):
        if rank % size == 0:
            return size
    raise ValueError(f"Unsupported ConvRot INT8 rank {rank}")


@dataclass(frozen=True, slots=True)
class HcPrepareWorkloadSpec:
    """Declarative shape spec for one unquantized or ConvRot INT8 ``hc_prepare`` workload."""

    rows: int
    num_streams: int
    hidden_dim: int
    rank: int
    has_inject: bool = False
    with_norm_prologue: bool = False


@dataclass(frozen=True, slots=True)
class HcPrepareFixture:
    """Deterministic synthetic tensors for ``hc_prepare_triton`` benchmarking."""

    x: torch.Tensor
    down_weight: torch.Tensor
    up_weight: torch.Tensor
    down_bias: torch.Tensor
    up_bias: torch.Tensor
    inject_weight: torch.Tensor | None
    inject_bias: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class HcPrepareInt8Fixture:
    """Deterministic synthetic tensors for ConvRot INT8 ``hc_prepare_int8_triton`` benchmarking."""

    x: torch.Tensor
    down_weight: ConvRotInt8Tensor
    up_weight: ConvRotInt8Tensor
    down_bias: torch.Tensor
    up_bias: torch.Tensor
    inject_weight: torch.Tensor | None
    inject_bias: torch.Tensor | None
    prologue: HcPrologue | None


@dataclass(frozen=True, slots=True)
class MhcPrepareFixture:
    """Deterministic synthetic tensors for ``mhc_prepare_triton`` benchmarking."""

    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor


def make_hc_prepare_fixture(
    dev: torch.device,
    spec: HcPrepareWorkloadSpec,
    *,
    seed: int,
) -> HcPrepareFixture:
    """Allocate a deterministic synthetic ``hc_prepare`` workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flat_dim = spec.num_streams * spec.hidden_dim
    dtype = torch.bfloat16
    x = torch.randn((spec.rows, spec.num_streams, spec.hidden_dim), generator=gen, dtype=dtype).to(
        dev
    )
    down_w = (torch.randn((spec.rank, flat_dim), generator=gen) * (flat_dim**-0.5)).to(
        device=dev, dtype=dtype
    )
    up_w = (torch.randn((flat_dim, spec.rank), generator=gen) * (spec.rank**-0.5)).to(
        device=dev, dtype=dtype
    )
    down_b = (torch.randn((spec.rank,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
    up_b = (torch.randn((flat_dim,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
    inj_w = (
        (torch.randn((spec.num_streams, flat_dim), generator=gen) * (flat_dim**-0.5)).to(
            device=dev, dtype=dtype
        )
        if spec.has_inject
        else None
    )
    inj_b = (
        (torch.randn((spec.num_streams,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
        if spec.has_inject
        else None
    )
    return HcPrepareFixture(
        x=x,
        down_weight=down_w,
        up_weight=up_w,
        down_bias=down_b,
        up_bias=up_b,
        inject_weight=inj_w,
        inject_bias=inj_b,
    )


def make_hc_prepare_int8_fixture(
    dev: torch.device,
    spec: HcPrepareWorkloadSpec,
    *,
    seed: int,
) -> HcPrepareInt8Fixture:
    """Allocate a deterministic synthetic ConvRot INT8 ``hc_prepare`` workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flat_dim = spec.num_streams * spec.hidden_dim
    dtype = torch.bfloat16
    x = torch.randn((spec.rows, spec.num_streams, spec.hidden_dim), generator=gen, dtype=dtype).to(
        dev
    )
    down_q = torch.randint(-64, 65, (spec.rank, flat_dim), generator=gen, dtype=torch.int8).to(dev)
    down_s = torch.full((spec.rank,), 0.01 / (flat_dim**0.5), dtype=torch.float32, device=dev)
    up_q = torch.randint(-64, 65, (flat_dim, spec.rank), generator=gen, dtype=torch.int8).to(dev)
    up_s = torch.full((flat_dim,), 0.01 / (spec.rank**0.5), dtype=torch.float32, device=dev)
    down_w = ConvRotInt8Tensor.from_quantized(down_q, down_s, group_size=256, logical_dtype=dtype)
    up_w = ConvRotInt8Tensor.from_quantized(
        up_q, up_s, group_size=_up_group_size(spec.rank), logical_dtype=dtype
    )
    down_b = (torch.randn((spec.rank,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
    up_b = (torch.randn((flat_dim,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
    inj_w = (
        (torch.randn((spec.num_streams, flat_dim), generator=gen) * (flat_dim**-0.5)).to(
            device=dev, dtype=dtype
        )
        if spec.has_inject
        else None
    )
    inj_b = (
        (torch.randn((spec.num_streams,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
        if spec.has_inject
        else None
    )
    prologue = (
        HcPrologue(
            residual=None,
            residual_scale=None,
            residual_scale_mode="identity",
            residual_aux=None,
            residual_aux_gate=None,
            norm_weight=torch.ones((spec.hidden_dim,), dtype=dtype, device=dev),
            has_norm=True,
            norm_eps=1e-6,
            norm_weight_offset=0.0,
        )
        if spec.with_norm_prologue
        else None
    )
    return HcPrepareInt8Fixture(
        x=x,
        down_weight=down_w,
        up_weight=up_w,
        down_bias=down_b,
        up_bias=up_b,
        inject_weight=inj_w,
        inject_bias=inj_b,
        prologue=prologue,
    )


def make_mhc_prepare_fixture(
    dev: torch.device,
    *,
    use_ieee_dot: bool,
    split_fp32_w: bool,
    block_n: int,
    rows: int = 128,
    hidden_dim: int = 2048,
    seed: int,
) -> MhcPrepareFixture:
    """Allocate a deterministic synthetic ``mhc_prepare`` workload matching ``mhc_proj`` shape."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_streams = 4 if block_n <= 32 else 6
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    x_dtype = torch.float32 if use_ieee_dot else torch.bfloat16
    w_dtype = torch.float32 if (use_ieee_dot or split_fp32_w) else torch.bfloat16
    x = torch.randn((rows, num_streams, hidden_dim), generator=gen, dtype=x_dtype).to(dev)
    w = (torch.randn((out_dim, flat_dim), generator=gen) * (flat_dim**-0.5)).to(
        device=dev, dtype=w_dtype
    )
    b = (torch.randn((out_dim,), generator=gen) * 0.05).to(device=dev, dtype=w_dtype)
    return MhcPrepareFixture(x=x, weight=w, bias=b)


def run_hc_prepare_fixture(fix: HcPrepareFixture, backend: HyperConnectionsBackend) -> torch.Tensor:
    """Execute ``hc_prepare_triton`` with ``backend`` and return ``branch_in``."""
    out = hc_prepare_triton(
        fix.x,
        fix.down_weight,
        fix.up_weight,
        down_bias=fix.down_bias,
        up_bias=fix.up_bias,
        inject_weight=fix.inject_weight,
        inject_bias=fix.inject_bias,
        use_silu=True,
        gate_mix_fn=hc_gate_mix_triton,
        backend=backend,
    )
    return out[0] if isinstance(out, tuple) else out


def run_hc_prepare_int8_fixture(
    fix: HcPrepareInt8Fixture, backend: HyperConnectionsBackend
) -> torch.Tensor:
    """Execute ConvRot INT8 ``hc_prepare_int8_triton`` with ``backend`` and return ``branch_in``."""
    out = hc_prepare_int8_triton(
        fix.x,
        fix.down_weight,
        fix.up_weight,
        down_bias=fix.down_bias,
        up_bias=fix.up_bias,
        inject_weight=fix.inject_weight,
        inject_bias=fix.inject_bias,
        use_silu=True,
        gate_mix_fn=hc_gate_mix_triton,
        prologue=fix.prologue,
        backend=backend,
    )
    return out[0] if isinstance(out, tuple) else out


def run_mhc_prepare_fixture(
    fix: MhcPrepareFixture, backend: HyperConnectionsBackend
) -> torch.Tensor:
    """Execute ``mhc_prepare_triton`` with ``backend`` and return ``branch_in``."""
    branch_in, _, _ = mhc_prepare_triton(
        fix.x,
        fix.weight,
        bias=fix.bias,
        norm_eps=1e-6,
        sinkhorn_iters=20,
        sinkhorn_eps=1e-6,
        post_scale=2.0,
        backend=backend,
    )
    return branch_in


def _active_hc_spill_pairs(
    spill_pairs: Sequence[tuple[object, Sequence[HcPrepareWorkloadSpec]]],
    cfg: object,
) -> list[tuple[object, list[HcPrepareWorkloadSpec]]]:
    max_rows: int | None = getattr(cfg, "max_fused_rows", None)
    return [
        (kernel, active)
        for kernel, specs in spill_pairs
        if (active := [s for s in specs if max_rows is None or s.rows <= max_rows])
    ]


def build_hc_stage_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Sequence[HcPrepareWorkloadSpec],
    spill_pairs: Sequence[tuple[object, Sequence[HcPrepareWorkloadSpec]]],
    make_be: Callable[[CfgT], HyperConnectionsBackend],
    seed_base: int = 100,
) -> StageHarness[str, CfgT]:
    """Build a Model C harness for unquantized ``hc_prepare`` stages."""
    return build_workload_stage_harness(
        target,
        workloads=workloads,
        spill_pairs=partial(_active_hc_spill_pairs, spill_pairs),
        make_be=make_be,
        make_fixture=lambda spec, seed: make_hc_prepare_fixture(dev, spec, seed=seed),
        run_fixture=run_hc_prepare_fixture,
        seed_base=seed_base,
        spill_seed=lambda spec: seed_base + 500 + spec.rows + spec.hidden_dim + spec.rank,
    )


def build_int8_stage_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Sequence[HcPrepareWorkloadSpec],
    spill_pairs: Sequence[tuple[object, Sequence[HcPrepareWorkloadSpec]]],
    make_be: Callable[[CfgT], HyperConnectionsBackend],
    seed_base: int = 200,
) -> StageHarness[str, CfgT]:
    """Build a Model C harness for ConvRot INT8 ``hc_prepare`` stages."""
    return build_workload_stage_harness(
        target,
        workloads=workloads,
        spill_pairs=partial(_active_hc_spill_pairs, spill_pairs),
        make_be=make_be,
        make_fixture=lambda spec, seed: make_hc_prepare_int8_fixture(dev, spec, seed=seed),
        run_fixture=run_hc_prepare_int8_fixture,
        seed_base=seed_base,
        spill_seed=lambda spec: seed_base + 500 + spec.rows + spec.hidden_dim + spec.rank,
    )


def build_mhc_proj_rules(
    report: StageReport[tuple[bool, bool, int], MhcProjConfig],
) -> tuple[MhcProjRule, ...]:
    """Losslessly compress ``(use_ieee_dot, split_fp32_w, block_n)`` winners into rules."""
    if not report.results:
        raise ValueError("build_mhc_proj_rules received empty results")
    compressed = compress_rules(
        report.results,
        exact_key=lambda shape: (shape[0], shape[1]),
        range_key=lambda shape: shape[2],
    )
    return tuple(
        MhcProjRule(
            use_ieee_dot=key[0],
            split_fp32_w=key[1],
            max_block_n=bound,
            cfg=cfg,
        )
        for key, bound, cfg in compressed
    )


def build_mhc_proj_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[tuple[bool, bool, int], MhcProjConfig], HyperConnectionsBackend],
    seed_base: int = 500,
) -> StageHarness[tuple[bool, bool, int], MhcProjConfig]:
    """Build a Model C harness for ``hyper_connections.mhc_proj`` rules."""

    @cache
    def _fixture(shape: tuple[bool, bool, int], rows: int) -> MhcPrepareFixture:
        use_ieee, split_fp32, block_n = shape
        return make_mhc_prepare_fixture(
            dev,
            use_ieee_dot=use_ieee,
            split_fp32_w=split_fp32,
            block_n=block_n,
            rows=rows,
            seed=seed_base + rows + block_n + (2 if use_ieee else 0) + (1 if split_fp32 else 0),
        )

    def spills(shape: tuple[bool, bool, int], cfg: MhcProjConfig) -> int:
        probe = partial(run_mhc_prepare_fixture, _fixture(shape, 128), make_be(shape, cfg))
        return max(
            max_kernel_spills(target, [(mhc_rms_proj_kernel, probe)]),
            unaligned_spills(target, probe, kernels=(mhc_rms_proj_kernel,)),
        )

    def _run(
        fix: MhcPrepareFixture, shape: tuple[bool, bool, int], cfg: MhcProjConfig
    ) -> torch.Tensor:
        return run_mhc_prepare_fixture(fix, make_be(shape, cfg))

    def runners(
        shape: tuple[bool, bool, int],
    ) -> list[Callable[[MhcProjConfig], torch.Tensor]]:
        return [partial(_run, _fixture(shape, rows), shape) for rows in (64, 256)]

    return StageHarness(runners=runners, spills=spills)


def _mhc_proj_rule(shape: tuple[bool, bool, int], cfg: MhcProjConfig) -> MhcProjRule:
    return MhcProjRule(
        use_ieee_dot=shape[0],
        split_fp32_w=shape[1],
        max_block_n=shape[2],
        cfg=cfg,
    )


def register_mhc_proj_stage[ArchT, BackendT: HyperConnectionsBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    seed_base: int,
) -> StageDefinition[tuple[bool, bool, int], MhcProjConfig]:
    """Register the shared ``hyper_connections.mhc_proj`` stage for one vendor backend."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[bool, bool, int], MhcProjConfig]:
        make_be = vendor.rules_backend(target, "mhc_proj", _mhc_proj_rule, prepend=True)
        return build_mhc_proj_harness(dev, target, make_be=make_be, seed_base=seed_base)

    return register_stage(
        StageDefinition[tuple[bool, bool, int], MhcProjConfig](
            stage_id="hyper_connections.mhc_proj",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="mhc_proj",
            shapes=MHC_PROJ_SHAPES,
            space=MHC_PROJ_SPACE,
            spill_key=lambda s, c: (s, c),
            prod_cfg=lambda arch, s: match_mhc_proj_config(
                arch.mhc_proj, use_ieee_dot=s[0], split_fp32_w=s[1], block_n=s[2]
            ),
            build_rules=build_mhc_proj_rules,
            candidate_rule=_mhc_proj_rule,
            prepare=_prepare,
            coarse_anchor_only=False,
        )
    )


__all__ = [
    "MHC_PROJ_SHAPES",
    "MHC_PROJ_SPACE",
    "HcPrepareFixture",
    "HcPrepareInt8Fixture",
    "HcPrepareWorkloadSpec",
    "MhcPrepareFixture",
    "build_hc_stage_harness",
    "build_int8_stage_harness",
    "build_mhc_proj_harness",
    "build_mhc_proj_rules",
    "make_hc_prepare_fixture",
    "make_hc_prepare_int8_fixture",
    "make_mhc_prepare_fixture",
    "register_mhc_proj_stage",
    "run_hc_prepare_fixture",
    "run_hc_prepare_int8_fixture",
    "run_mhc_prepare_fixture",
]

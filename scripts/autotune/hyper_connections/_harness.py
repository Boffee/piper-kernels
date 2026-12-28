"""Shared V2 GPU harnesses, spill probes, and stage registration for Hyper-Connections."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_multiprocessor_count,
    resolve_compute_unit_count,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    TraitValue,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops import Norm
from piper_kernels.ops._hyper_connections.contracts import (
    MHC_PROJ_DTYPES,
    HyperConnectionsBackend,
)
from piper_kernels.ops._hyper_connections.dispatch import (
    hc_gate_mix_triton,
    hc_prepare_int8_triton,
    hc_prepare_triton,
    mhc_prepare_triton,
)
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
    mhc_rms_proj_kernel,
)
from piper_kernels.ops._hyper_connections.validation import HcPrologue
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from .._v2 import (
    WaveTileShape,
    make_wave_calibrator,
    prepare_fixed_field,
    prepare_trait_field,
    register_fixed_stage,
    register_threshold_stage,
    register_trait_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    ColdWeightRing,
    StageDefinition,
    StageHarness,
    all_launched_spills,
    resolve_prod_tuning,
    run_cold_weight_ring,
    unaligned_spills,
)
from ._calib import (
    CALIB_FLAT_DIM,
    CALIB_NUM_STREAMS,
    CALIB_UP_TARGET_WAVES,
    down_calib_dims_for_ctas,
    make_int8_tc_down_calib_tensors,
    make_int8_tc_up_calib_tensors,
    make_tc_down_calib_tensors,
    make_tc_up_calib_tensors,
    run_int8_tc_down_calib,
    run_int8_tc_up_calib,
    run_tc_down_calib,
    run_tc_up_calib,
    up_group_size,
    zero_tail_grid,
)


@dataclass(frozen=True, slots=True)
class HcPrepareWorkloadSpec:
    """Declarative shape spec for one unquantized or ConvRot INT8 ``hc_prepare`` workload."""

    rows: int
    num_streams: int
    hidden_dim: int
    rank: int
    has_inject: bool = False
    quant_inject: bool = False
    with_norm_prologue: bool = False
    dtype: torch.dtype = torch.bfloat16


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
    inject_weight: torch.Tensor | ConvRotInt8Tensor | None
    inject_bias: torch.Tensor | None
    prologue: HcPrologue | None


@dataclass(frozen=True, slots=True)
class MhcPrepareFixture:
    """Deterministic synthetic tensors for ``mhc_prepare_triton`` benchmarking."""

    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor


M1_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=512, has_inject=True),
)

M1_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=512, has_inject=True),
)

TC_DOWN_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(
        rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True, dtype=torch.float16
    ),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=256, has_inject=False),
)

TC_UP_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=64, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=128, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(
        rows=64, num_streams=4, hidden_dim=2048, rank=64, has_inject=False, dtype=torch.float16
    ),
    HcPrepareWorkloadSpec(
        rows=64, num_streams=4, hidden_dim=2048, rank=128, has_inject=False, dtype=torch.float16
    ),
    HcPrepareWorkloadSpec(
        rows=64, num_streams=4, hidden_dim=2048, rank=256, has_inject=True, dtype=torch.float16
    ),
    HcPrepareWorkloadSpec(
        rows=64, num_streams=4, hidden_dim=2048, rank=512, has_inject=False, dtype=torch.float16
    ),
)

INT8_M1_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=5120, rank=256, has_inject=True),
)

INT8_M1_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(
        rows=1, num_streams=4, hidden_dim=2560, rank=256, has_inject=True, quant_inject=True
    ),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
)

INT8_TC_DOWN_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(
        rows=32, num_streams=4, hidden_dim=2560, rank=256, has_inject=True, quant_inject=True
    ),
    HcPrepareWorkloadSpec(
        rows=128, num_streams=4, hidden_dim=2048, rank=256, has_inject=True, quant_inject=True
    ),
)

# Covers r_fits=True across every block_k in (64, 128, 256) (rank=64/128/256) and r_fits=False
# (rank=512) across G in (2, 4, 8); rows=128 exercises up to block_m=128 tiles.
INT8_TC_UP_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=128, num_streams=2, hidden_dim=2048, rank=64, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=4, hidden_dim=2048, rank=64, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=8, hidden_dim=2048, rank=64, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=2, hidden_dim=2048, rank=128, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=4, hidden_dim=2048, rank=128, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=8, hidden_dim=2048, rank=128, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=2, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=128, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=128, num_streams=8, hidden_dim=2048, rank=512, has_inject=False),
)


def _probe_kernel_spills(
    target: AcceleratorTarget,
    probes: Sequence[Callable[[], object]],
    *,
    kernels: Sequence[object],
    keep_ptr_div16: bool = False,
    widen_i64: Sequence[str] | None = None,
) -> int:
    """Return max live + unaligned spills across ``probes`` matching CI's zero-scratch contract."""
    live = all_launched_spills(target, probes, kernels=kernels, include_amd_sgpr=False)
    if widen_i64 is None:
        unaligned = (
            unaligned_spills(
                target,
                probe,
                kernels=kernels,
                keep_ptr_div16=keep_ptr_div16,
                include_amd_sgpr=False,
            )
            for probe in probes
        )
    else:
        unaligned = (
            unaligned_spills(
                target,
                probe,
                kernels=kernels,
                keep_ptr_div16=keep_ptr_div16,
                widen_i64=widen_i64,
                include_amd_sgpr=False,
            )
            for probe in probes
        )
    return max(live, *unaligned)


def _make_hc_common_tensors(
    dev: torch.device, spec: HcPrepareWorkloadSpec, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    flat_dim = spec.num_streams * spec.hidden_dim
    dtype = spec.dtype
    x = torch.randn((spec.rows, spec.num_streams, spec.hidden_dim), generator=gen, dtype=dtype).to(
        dev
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
    return x, down_b, up_b, inj_w, inj_b


def make_hc_prepare_fixture(
    dev: torch.device, spec: HcPrepareWorkloadSpec, *, seed: int
) -> HcPrepareFixture:
    """Allocate a deterministic synthetic ``hc_prepare`` workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flat_dim = spec.num_streams * spec.hidden_dim
    x, down_b, up_b, inj_w, inj_b = _make_hc_common_tensors(dev, spec, gen)
    down_w = (torch.randn((spec.rank, flat_dim), generator=gen) * (flat_dim**-0.5)).to(
        device=dev, dtype=spec.dtype
    )
    up_w = (torch.randn((flat_dim, spec.rank), generator=gen) * (spec.rank**-0.5)).to(
        device=dev, dtype=spec.dtype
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
    dev: torch.device, spec: HcPrepareWorkloadSpec, *, seed: int
) -> HcPrepareInt8Fixture:
    """Allocate a deterministic synthetic ConvRot INT8 ``hc_prepare`` workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flat_dim = spec.num_streams * spec.hidden_dim
    x, down_b, up_b, inj_w, inj_b = _make_hc_common_tensors(dev, spec, gen)
    down_q = torch.randint(-64, 65, (spec.rank, flat_dim), generator=gen, dtype=torch.int8).to(dev)
    down_s = torch.full((spec.rank,), 0.01 / (flat_dim**0.5), dtype=torch.float32, device=dev)
    up_q = torch.randint(-64, 65, (flat_dim, spec.rank), generator=gen, dtype=torch.int8).to(dev)
    up_s = torch.full((flat_dim,), 0.01 / (spec.rank**0.5), dtype=torch.float32, device=dev)
    down_w = ConvRotInt8Tensor.from_quantized(
        down_q, down_s, group_size=256, logical_dtype=spec.dtype
    )
    up_w = ConvRotInt8Tensor.from_quantized(
        up_q, up_s, group_size=up_group_size(spec.rank), logical_dtype=spec.dtype
    )
    inject_w: torch.Tensor | ConvRotInt8Tensor | None = inj_w
    if spec.has_inject and spec.quant_inject:
        inj_q = torch.randint(
            -64, 65, (spec.num_streams, flat_dim), generator=gen, dtype=torch.int8
        ).to(dev)
        inj_s = torch.full(
            (spec.num_streams,), 0.01 / (flat_dim**0.5), dtype=torch.float32, device=dev
        )
        inject_w = ConvRotInt8Tensor.from_quantized(
            inj_q, inj_s, group_size=256, logical_dtype=spec.dtype
        )
    prologue = (
        HcPrologue(
            residual=None,
            residual_scale=None,
            residual_scale_mode="identity",
            norm=Norm.rms(torch.ones((spec.hidden_dim,), dtype=spec.dtype, device=dev)),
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
        inject_weight=inject_w,
        inject_bias=inj_b,
        prologue=prologue,
    )


def make_mhc_prepare_fixture(
    dev: torch.device,
    *,
    dtype_key: str,
    block_size: int,
    rows: int = 128,
    hidden_dim: int = 2048,
    x_dtype_override: torch.dtype | None = None,
    seed: int,
) -> MhcPrepareFixture:
    """Allocate a deterministic synthetic ``mhc_prepare`` workload for a ``TraitTable`` key."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_streams = 4 if block_size <= 32 else 6
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    x_dtype = (
        x_dtype_override
        if x_dtype_override is not None
        else (torch.float32 if dtype_key == "float32" else torch.bfloat16)
    )
    w_dtype = torch.float32 if dtype_key in ("float32", "bfloat16_fp32w") else torch.bfloat16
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


def _build_m1_workload_harness[CfgT: (TileConfig, BlockConfig), FixtureT](
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[CfgT], HyperConnectionsBackend],
    *,
    workloads: Sequence[HcPrepareWorkloadSpec],
    spill_specs: Sequence[HcPrepareWorkloadSpec],
    make_fixture: Callable[[torch.device, HcPrepareWorkloadSpec, int], FixtureT],
    run_fixture: Callable[[FixtureT, HyperConnectionsBackend], torch.Tensor],
    spill_kernels: Sequence[object],
    seed_base: int,
) -> StageHarness[str, CfgT]:
    @cache
    def _bench_fixtures() -> tuple[FixtureT, ...]:
        return tuple(make_fixture(dev, spec, seed_base + idx) for idx, spec in enumerate(workloads))

    @cache
    def _spill_fixtures() -> tuple[FixtureT, ...]:
        return tuple(
            make_fixture(dev, spec, seed_base + 500 + spec.hidden_dim + spec.rank)
            for spec in spill_specs
        )

    def spills(_shape: str, cfg: CfgT) -> int:
        be = make_be(cfg)
        return _probe_kernel_spills(
            target,
            [partial(run_fixture, fix, be) for fix in _spill_fixtures()],
            kernels=spill_kernels,
        )

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        return [lambda cfg, fix=fix: run_fixture(fix, make_be(cfg)) for fix in _bench_fixtures()]

    return StageHarness(runners=runners, spills=spills)


def _build_wave_harness[FixtureT](  # noqa: PLR0913
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], HyperConnectionsBackend],
    stage_field: str,
    max_rows_field: str,
    min_fused_rows: int,
    is_int8: bool,
    is_up: bool,
    make_calib: Callable[[torch.device, int, int, int, int, int], tuple[Any, ...]],
    run_calib: Callable[[tuple[Any, ...], AcceleratorTarget, TileConfig, int, bool], torch.Tensor],
    spill_specs: Sequence[HcPrepareWorkloadSpec],
    make_spill_fixture: Callable[[torch.device, HcPrepareWorkloadSpec, int], FixtureT],
    run_spill_fixture: Callable[[FixtureT, HyperConnectionsBackend], torch.Tensor],
    spill_kernel: object,
    seed_base: int,
) -> StageHarness[WaveTileShape, TileConfig]:
    """Unified 2-term hardware calibration + unaligned spill harness for all 4 TC stages."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
    tile_spec = tuning.SCHEMA.stages[stage_field].tile
    live_mps = device_multiprocessor_count(dev) if dev.type == "cuda" else 0
    eff_mps = resolve_multiprocessor_count(target, live_mps)
    eff_cus = resolve_compute_unit_count(target, live_mps)
    max_bm = max(tile_spec.block_m_values)
    max_bn = max(tile_spec.block_n_values)
    if is_up:
        m_tiles, d1_tiles = zero_tail_grid(eff_cus * CALIB_UP_TARGET_WAVES, max_dim1_tiles=256)
        calib_dim0, calib_dim1 = m_tiles * max_bm, d1_tiles * (max_bn // CALIB_NUM_STREAMS)
        sat_split_k = 1
    else:
        # Screen down tiles in the realistic low-wave regime (split_k=1 for BF16/FP16,
        # split_k=CALIB_NUM_STREAMS=4 for INT8 per-stream scale alignment) so 16-wave occupancy
        # bias never selects low-stage tiles that stall at M <= 512.
        sat_split_k = CALIB_NUM_STREAMS if is_int8 else 1
        m_tiles, d1_tiles = zero_tail_grid(eff_cus, max_dim1_tiles=16)
        calib_dim0, calib_dim1 = m_tiles * max_bm, d1_tiles * max_bn

    @cache
    def _calib_tensors() -> tuple[Any, ...]:
        return make_calib(dev, calib_dim0, calib_dim1, seed_base + 1, CALIB_FLAT_DIM, sat_split_k)

    @cache
    def _make_be(cfg: TileConfig, *, force_max_splitk: bool = False) -> HyperConnectionsBackend:
        cur_limit = getattr(prod, max_rows_field).limit
        sched = (
            WaveSchedule(
                tiles=(
                    WaveTile(
                        config=cfg,
                        wave_cost=1.0,
                        cta_cost=1000.0,
                        split_slope=0.0,
                    ),
                ),
                k_ref=CALIB_FLAT_DIM,
                split_fixed=0.0,
            )
            if force_max_splitk
            else WaveSchedule(tiles=(WaveTile(config=cfg),))
        )
        return make_backend(
            replace(
                prod,
                **{
                    stage_field: sched,
                    max_rows_field: DispatchThreshold(limit=max(cur_limit, min_fused_rows)),
                },
            )
        )

    @cache
    def _spill_fixtures() -> tuple[FixtureT, ...]:
        return tuple(
            make_spill_fixture(dev, spec, seed_base + 500 + idx)
            for idx, spec in enumerate(spill_specs)
        )

    def spills(_shape: WaveTileShape, cfg: TileConfig) -> int:
        backends = (
            (_make_be(cfg),) if is_up else (_make_be(cfg), _make_be(cfg, force_max_splitk=True))
        )
        probes = [
            partial(run_spill_fixture, fix, be) for be in backends for fix in _spill_fixtures()
        ]
        return _probe_kernel_spills(
            target, probes, kernels=(spill_kernel,), keep_ptr_div16=target.is_nvidia_cuda
        )

    ring = (
        ColdWeightRing(dev, dtype=torch.int8 if is_int8 else torch.bfloat16)
        if dev.type == "cuda"
        else None
    )
    weight_idx = 2 if is_int8 else 1

    def _run_with_views(
        tensors: tuple[Any, ...],
        views: tuple[torch.Tensor, ...] | None,
        cfg: TileConfig,
        *,
        split_k: int,
        run_reduce: bool,
    ) -> torch.Tensor:
        if views is None:
            return run_calib(tensors, target, cfg, split_k, run_reduce)
        return run_cold_weight_ring(
            views,
            lambda w: run_calib(
                (*tensors[:weight_idx], w, *tensors[weight_idx + 1 :]),
                target,
                cfg,
                split_k,
                run_reduce,
            ),
        )

    @cache
    def _sat_bundle() -> tuple[tuple[Any, ...], tuple[torch.Tensor, ...] | None]:
        tensors = _calib_tensors()
        views = None if ring is None else ring.views(tensors[weight_idx], max_slots=256)
        return tensors, views

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        if is_up:
            # Scale waves along N (hidden_dim) with fixed cm=block_m so w=1..32 share the exact
            # 1x cold-DRAM up_weight regime (zero fake M-tile L2 reuse distorting 32x32 vs 16x64).
            up_bh = max(1, cfg.block_n // CALIB_NUM_STREAMS)
            tensors = make_calib(
                dev,
                cfg.block_m,
                base_ctas * up_bh,
                seed_base + 700 + base_ctas + cfg.block_m + cfg.block_n,
                CALIB_FLAT_DIM,
                1,
            )
            eff_sk, run_reduce = 1, False
        else:
            eff_k = CALIB_FLAT_DIM if k is None else k
            calib_m, calib_rank = down_calib_dims_for_ctas(
                base_ctas, cfg.block_m, cfg.block_n, eff_mps=eff_mps
            )
            tensors = make_calib(
                dev,
                calib_m,
                calib_rank,
                seed_base + 700 + calib_m + calib_rank + eff_k + split_k,
                eff_k,
                split_k,
            )
            eff_sk, run_reduce = split_k, k is not None
        views = None if ring is None else ring.views(tensors[weight_idx], max_slots=2048)
        return (
            lambda _ts=tensors, _v=views, _c=cfg, _sk=eff_sk, _rr=run_reduce: _run_with_views(
                _ts, _v, _c, split_k=_sk, run_reduce=_rr
            )
        ), (1 if views is None else len(views))

    return StageHarness(
        runners=lambda _shape: (
            lambda cfg: _run_with_views(*_sat_bundle(), cfg, split_k=sat_split_k, run_reduce=False)
        ),
        spills=spills,
        calibrate=make_wave_calibrator(
            num_mps=eff_mps,
            make_probe=_cal_probe,
            k_ref=None if is_up else CALIB_FLAT_DIM,
        ),
    )


def _build_threshold_harness[FixtureT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], HyperConnectionsBackend],
    stage_field: str,
    make_specs: Callable[[int], Sequence[HcPrepareWorkloadSpec]],
    make_fixture: Callable[[torch.device, HcPrepareWorkloadSpec, int], FixtureT],
    run_fixture: Callable[[FixtureT, HyperConnectionsBackend], torch.Tensor],
    seed_base: int,
) -> StageHarness[int, bool]:
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)

    @cache
    def _make_be(rows: int, enabled: bool) -> HyperConnectionsBackend:
        limit = rows if enabled else 0
        return make_backend(replace(prod, **{stage_field: DispatchThreshold(limit=limit)}))

    @cache
    def _fixtures(rows: int) -> tuple[FixtureT, ...]:
        return tuple(
            make_fixture(dev, spec, seed_base + rows * 31 + idx)
            for idx, spec in enumerate(make_specs(rows))
        )

    def spills(rows: int, enabled: bool) -> int:
        be = _make_be(rows, enabled)
        return all_launched_spills(
            target,
            [partial(run_fixture, fix, be) for fix in _fixtures(rows)],
            include_amd_sgpr=False,
        )

    def runners(rows: int) -> list[Callable[[bool], torch.Tensor]]:
        return [
            lambda enabled, fix=fix, m=rows: run_fixture(fix, _make_be(m, enabled))
            for fix in _fixtures(rows)
        ]

    return StageHarness(runners=runners, spills=spills)


def _tc_max_rows_specs(rows: int) -> tuple[HcPrepareWorkloadSpec, ...]:
    return (
        HcPrepareWorkloadSpec(rows=rows, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
        HcPrepareWorkloadSpec(
            rows=rows, num_streams=4, hidden_dim=2048, rank=512, has_inject=False
        ),
    )


def _int8_tc_max_rows_specs(rows: int) -> tuple[HcPrepareWorkloadSpec, ...]:
    return (
        HcPrepareWorkloadSpec(rows=rows, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
        HcPrepareWorkloadSpec(
            rows=rows,
            num_streams=4,
            hidden_dim=2048,
            rank=256,
            has_inject=True,
            with_norm_prologue=True,
        ),
    )


def build_mhc_proj_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[tuple[TraitValue, ...], TileConfig], HyperConnectionsBackend],
    *,
    seed_base: int = 500,
) -> StageHarness[tuple[TraitValue, ...], TileConfig]:
    """Build a V2 ``TraitTable`` harness for ``hyper_connections.mhc_proj``."""

    @cache
    def _fixture(
        key: tuple[TraitValue, ...], rows: int, x_dtype_override: torch.dtype | None = None
    ) -> MhcPrepareFixture:
        dtype_key, block_size = str(key[0]), int(key[1])
        seed = (
            seed_base
            + rows
            + block_size
            + MHC_PROJ_DTYPES.index(dtype_key) * 97
            + (17 if x_dtype_override is not None else 0)
        )
        return make_mhc_prepare_fixture(
            dev,
            dtype_key=dtype_key,
            block_size=block_size,
            rows=rows,
            x_dtype_override=x_dtype_override,
            seed=seed,
        )

    def spills(key: tuple[TraitValue, ...], cfg: TileConfig) -> int:
        be = make_be(key, cfg)
        probes = [partial(run_mhc_prepare_fixture, _fixture(key, 128), be)]
        # Also probe float16 + FP32-weight dynamic-rescale branch tested by test_compile.py.
        if str(key[0]) == "bfloat16_fp32w":
            probes.append(partial(run_mhc_prepare_fixture, _fixture(key, 128, torch.float16), be))
        return _probe_kernel_spills(
            target,
            probes,
            kernels=(mhc_rms_proj_kernel,),
            widen_i64=("total_rows", "sx_row", "sw_out"),
        )

    def _run(fix: MhcPrepareFixture, key: tuple[TraitValue, ...], cfg: TileConfig) -> torch.Tensor:
        return run_mhc_prepare_fixture(fix, make_be(key, cfg))

    def runners(key: tuple[TraitValue, ...]) -> list[Callable[[TileConfig], torch.Tensor]]:
        return [partial(_run, _fixture(key, rows), key) for rows in (64, 256)]

    return StageHarness(runners=runners, spills=spills)


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], HyperConnectionsBackend],
    vendor_label: str,
    int8_m1_down_kernel: object,
    int8_m1_up_kernel: object,
) -> tuple[
    StageDefinition[str, TileConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[int, bool],
    StageDefinition[str, TileConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[int, bool],
    StageDefinition[tuple[TraitValue, ...], TileConfig],
]:
    """Register all 11 cross-vendor V2 Hyper-Connections stages for one accelerator backend."""
    common: dict[str, Any] = {
        "backends": backends,
        "tuning": tuning,
        "use_cuda_graph": True,
        "cold_l2": True,
    }

    def _mk_hc(d: torch.device, s: HcPrepareWorkloadSpec, seed: int) -> HcPrepareFixture:
        return make_hc_prepare_fixture(d, s, seed=seed)

    def _mk_int8(d: torch.device, s: HcPrepareWorkloadSpec, seed: int) -> HcPrepareInt8Fixture:
        return make_hc_prepare_int8_fixture(d, s, seed=seed)

    def _hc_io(
        is_int8: bool,
    ) -> tuple[
        Callable[[torch.device, HcPrepareWorkloadSpec, int], Any],
        Callable[[Any, HyperConnectionsBackend], torch.Tensor],
    ]:
        if is_int8:
            return _mk_int8, run_hc_prepare_int8_fixture
        return _mk_hc, run_hc_prepare_fixture

    def _reg_fixed(
        field: str, desc: str, *, is_int8: bool, kernel: object, seed_base: int
    ) -> StageDefinition[str, Any]:
        mk, run = _hc_io(is_int8)
        return register_fixed_stage(
            stage_id=f"hyper_connections.{field}",
            description=desc,
            stage_field=field,
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field=field,
                build_harness=lambda dev, tgt, be: _build_m1_workload_harness(
                    dev,
                    tgt,
                    be,
                    workloads=INT8_M1_WORKLOADS if is_int8 else M1_WORKLOADS,
                    spill_specs=INT8_M1_SPILL_SPECS if is_int8 else M1_SPILL_SPECS,
                    make_fixture=mk,
                    run_fixture=run,
                    spill_kernels=(kernel,),
                    seed_base=seed_base,
                ),
            ),
            **common,
        )

    def _reg_wave(
        field: str,
        desc: str,
        *,
        is_int8: bool,
        is_up: bool,
        make_calib: Callable[[torch.device, int, int, int, int, int], tuple[Any, ...]],
        run_calib: Callable[[tuple[Any, ...], AcceleratorTarget, TileConfig, int, bool], Any],
        spill_specs: Sequence[HcPrepareWorkloadSpec],
        kernel: object,
        seed_base: int,
    ) -> StageDefinition[WaveTileShape, TileConfig]:
        mk, run = _hc_io(is_int8)
        return register_wave_schedule_stage(
            stage_id=f"hyper_connections.{field}",
            description=desc,
            stage_field=field,
            prepare=lambda dev, tgt: _build_wave_harness(
                dev,
                tgt,
                tuning=tuning,
                make_backend=make_backend,
                stage_field=field,
                max_rows_field="int8_tc_max_rows" if is_int8 else "tc_max_rows",
                min_fused_rows=128 if is_int8 else 64,
                is_int8=is_int8,
                is_up=is_up,
                make_calib=make_calib,
                run_calib=run_calib,
                spill_specs=spill_specs,
                make_spill_fixture=mk,
                run_spill_fixture=run,
                spill_kernel=kernel,
                seed_base=seed_base,
            ),
            backends=backends,
            tuning=tuning,
            use_cuda_graph=True,
            cold_l2=False,
        )

    def _reg_threshold(
        field: str,
        desc: str,
        *,
        is_int8: bool,
        seed_base: int,
        enable_reason: str,
        disable_reason: str,
    ) -> StageDefinition[int, bool]:
        mk, run = _hc_io(is_int8)
        return register_threshold_stage(
            stage_id=f"hyper_connections.{field}",
            description=desc,
            stage_field=field,
            prepare=lambda dev, tgt: _build_threshold_harness(
                dev,
                tgt,
                tuning=tuning,
                make_backend=make_backend,
                stage_field=field,
                make_specs=_int8_tc_max_rows_specs if is_int8 else _tc_max_rows_specs,
                make_fixture=mk,
                run_fixture=run,
                seed_base=seed_base,
            ),
            enable_reason=enable_reason,
            disable_reason=disable_reason,
            **common,
        )

    return (
        _reg_fixed(
            "m1_down",
            f"Tune {vendor_label} M=1 hc_down_m1_kernel TileConfig with L0 analytical Split-K.",
            is_int8=False,
            kernel=hc_down_m1_kernel,
            seed_base=100,
        ),
        _reg_fixed(
            "m1_up",
            f"Tune {vendor_label} M=1 hc_up_mix_m1_kernel BlockConfig (up_block_h, warps, stages).",
            is_int8=False,
            kernel=hc_up_mix_m1_kernel,
            seed_base=120,
        ),
        _reg_wave(
            "tc_down",
            f"Tune {vendor_label} small-batch TC/WMMA hc_down_tc_kernel WaveSchedule "
            "with 2-term hardware roofline and Split-K calibration.",
            is_int8=False,
            is_up=False,
            make_calib=lambda d, m, r, seed, fk, sk: make_tc_down_calib_tensors(
                d, m, r, seed=seed, flat_dim=fk, split_k=sk
            ),
            run_calib=lambda ts, t, cfg, sk, _rr: run_tc_down_calib(ts, t, cfg, split_k=sk),
            spill_specs=TC_DOWN_SPILL_SPECS,
            kernel=hc_down_tc_kernel,
            seed_base=200,
        ),
        _reg_wave(
            "tc_up",
            f"Tune {vendor_label} small-batch TC/WMMA hc_up_mix_packed_tc_kernel WaveSchedule "
            "with 2-term hardware roofline calibration.",
            is_int8=False,
            is_up=True,
            make_calib=lambda d, m, h, seed, _fk, _sk: make_tc_up_calib_tensors(d, m, h, seed=seed),
            run_calib=lambda ts, _t, cfg, _sk, _rr: run_tc_up_calib(ts, cfg),
            spill_specs=TC_UP_SPILL_SPECS,
            kernel=hc_up_mix_packed_tc_kernel,
            seed_base=250,
        ),
        _reg_threshold(
            "tc_max_rows",
            f"Tune {vendor_label} fused TC hc_prepare vs BLAS + hc_gate_mix row crossover.",
            is_int8=False,
            seed_base=280,
            enable_reason="fused 2-kernel TC/WMMA hc_prepare",
            disable_reason="BLAS GEMM + hc_gate_mix prefill",
        ),
        _reg_fixed(
            "int8_m1_down",
            f"Tune {vendor_label} M=1 ConvRot INT8 down_proj TileConfig.",
            is_int8=True,
            kernel=int8_m1_down_kernel,
            seed_base=300,
        ),
        _reg_fixed(
            "int8_m1_up",
            f"Tune {vendor_label} M=1 ConvRot INT8 up_mix BlockConfig.",
            is_int8=True,
            kernel=int8_m1_up_kernel,
            seed_base=320,
        ),
        _reg_wave(
            "int8_tc_down",
            f"Tune {vendor_label} small-batch ConvRot INT8 hc_down_int8_tc_kernel WaveSchedule "
            "with 2-term hardware roofline and Split-K calibration.",
            is_int8=True,
            is_up=False,
            make_calib=lambda d, m, r, seed, fk, sk: make_int8_tc_down_calib_tensors(
                d, m, r, seed=seed, flat_dim=fk, split_k=sk
            ),
            run_calib=lambda ts, t, cfg, sk, rr: run_int8_tc_down_calib(
                ts, t, cfg, split_k=sk, run_reduce=rr
            ),
            spill_specs=INT8_TC_DOWN_SPILL_SPECS,
            kernel=hc_down_int8_tc_kernel,
            seed_base=400,
        ),
        _reg_wave(
            "int8_tc_up",
            f"Tune {vendor_label} small-batch ConvRot INT8 hc_up_mix_int8_tc_kernel WaveSchedule "
            "with 2-term hardware roofline calibration.",
            is_int8=True,
            is_up=True,
            make_calib=lambda d, m, h, seed, _fk, _sk: make_int8_tc_up_calib_tensors(
                d, m, h, seed=seed
            ),
            run_calib=lambda ts, t, cfg, _sk, _rr: run_int8_tc_up_calib(ts, t, cfg),
            spill_specs=INT8_TC_UP_SPILL_SPECS,
            kernel=hc_up_mix_int8_tc_kernel,
            seed_base=450,
        ),
        _reg_threshold(
            "int8_tc_max_rows",
            f"Tune {vendor_label} fused ConvRot INT8 TC hc_prepare vs ConvRot INT8 F.linear.",
            is_int8=True,
            seed_base=480,
            enable_reason="fused 4-kernel ConvRot INT8 TC/WMMA hc_prepare",
            disable_reason="ConvRot INT8 F.linear + hc_gate_mix prefill",
        ),
        register_trait_stage(
            stage_id="hyper_connections.mhc_proj",
            description=(
                f"Tune {vendor_label} mhc_rms_proj_kernel TraitTable[TileConfig] across "
                "(dtype, block_size)."
            ),
            stage_field="mhc_proj",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="mhc_proj",
                build_harness=build_mhc_proj_harness,
            ),
            **common,
        ),
    )


__all__ = [
    "INT8_M1_SPILL_SPECS",
    "INT8_M1_WORKLOADS",
    "INT8_TC_DOWN_SPILL_SPECS",
    "INT8_TC_UP_SPILL_SPECS",
    "M1_SPILL_SPECS",
    "M1_WORKLOADS",
    "TC_DOWN_SPILL_SPECS",
    "TC_UP_SPILL_SPECS",
    "HcPrepareFixture",
    "HcPrepareInt8Fixture",
    "HcPrepareWorkloadSpec",
    "MhcPrepareFixture",
    "build_mhc_proj_harness",
    "make_hc_prepare_fixture",
    "make_hc_prepare_int8_fixture",
    "make_int8_tc_down_calib_tensors",
    "make_int8_tc_up_calib_tensors",
    "make_mhc_prepare_fixture",
    "make_tc_down_calib_tensors",
    "make_tc_up_calib_tensors",
    "register_shared_stages",
    "run_hc_prepare_fixture",
    "run_hc_prepare_int8_fixture",
    "run_int8_tc_down_calib",
    "run_int8_tc_up_calib",
    "run_mhc_prepare_fixture",
    "run_tc_down_calib",
    "run_tc_up_calib",
]

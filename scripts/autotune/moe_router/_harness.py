"""Shared V2 GPU harnesses, calibration, and spill probes for ``moe_router`` autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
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
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops._moe_router.contracts import (
    TRITON_MAX_EXPERTS,
    MoERouterBackend,
    MoERouterInputs,
    MoERouterPlan,
    router_target_warps_per_cu,
)
from piper_kernels.ops._moe_router.dispatch import (
    _launch_router_stage1_tc,
    _prep_launch_args,
    moe_router_dispatch,
)

from .._v2 import (
    WaveTileShape,
    make_wave_calibrator,
    register_fixed_stage,
    register_threshold_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    ColdWeightRing,
    StageDefinition,
    StageHarness,
    all_launched_spills,
    build_workload_stage_harness,
    resolve_prod_tuning,
    run_cold_weight_ring,
)

_TC_CALIB_HIDDEN = 4096
_TC_CALIB_MAX_EXPERTS = 256


def _tc_calib_dims(eff_cus: int, max_bm: int, max_bn: int, target_waves: int) -> tuple[int, int]:
    """Return exact zero-tail ``(calib_m, calib_experts)`` spanning ``target_waves * eff_cus``."""
    base_ctas = max(1, eff_cus) * max(1, target_waves)
    max_n_tiles = max(1, TRITON_MAX_EXPERTS // max_bn)
    n_tiles = max(
        (d for d in range(min(max_n_tiles, base_ctas), 0, -1) if base_ctas % d == 0),
        default=1,
    )
    return max(1, base_ctas // n_tiles) * max_bm, n_tiles * max_bn


def _tc_calib_dims_for_ctas(eff_mps: int, base_ctas: int, bm: int, bn: int) -> tuple[int, int]:
    """Factor ``base_ctas`` at constant router expert count ``<= _TC_CALIB_MAX_EXPERTS``.

    Fixing ``n_tiles`` as a divisor of ``eff_mps`` keeps the weight matrix identical across
    ``w=1, 4, 8, 16`` and Split-K probes (matching real L2-resident ``E=64..512`` routers
    where M-tiles and Split-K slices share one small weight matrix) with zero tail waves.
    """
    max_n_tiles = max(1, _TC_CALIB_MAX_EXPERTS // bn)
    n_tiles = max(
        (d for d in range(min(max_n_tiles, eff_mps), 0, -1) if eff_mps % d == 0),
        default=1,
    )
    m_tiles = max(1, (base_ctas + n_tiles - 1) // n_tiles)
    return m_tiles * bm, n_tiles * bn


class _PinnedSplitKBackend:
    """Delegate ``MoERouterBackend`` overriding ``split_k``, ``num_stages``, and ``use_pdl``."""

    def __init__(self, base: MoERouterBackend, split_k: int, *, num_stages: int) -> None:
        self._base = base
        self._split_k = split_k
        self._num_stages = num_stages

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: MoERouterInputs,
        *,
        num_multiprocessors: int = 0,
    ) -> MoERouterPlan:
        resolved = self._base.plan(target, inputs, num_multiprocessors=num_multiprocessors)
        assert resolved.splitk is not None
        total_k_tiles = max(
            1, (inputs.hidden_size + resolved.splitk.block_k - 1) // resolved.splitk.block_k
        )
        k_tiles_per_cta = max(1, (total_k_tiles + self._split_k - 1) // self._split_k)
        # Disable Blackwell PDL during calibration so K_ref (Stage-1) and K-depth / Split-K
        # (Stage-1+Stage-2) probes keep identical K-loop staging and cancel Stage-2 cleanly.
        return replace(
            resolved,
            use_pdl=False,
            splitk=replace(
                resolved.splitk,
                split_k=self._split_k,
                num_stages=min(self._num_stages, k_tiles_per_cta),
            ),
        )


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


TC_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=16, num_experts=256, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=32, num_experts=256, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=16, num_experts=512, hidden_size=4096, top_k=8, convrot_group_size=256),
    # M=256 drops split_k to 8 on sm120 (and <=8 past M=64 on gfx1201) so PDL peeling probes
    # num_stages=2 on block_k=128 tiles alongside piggybacked ConvRot prep.
    RouterWorkloadSpec(
        rows=256,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        convrot_group_size=256,
    ),
    # Non-128-multiple hidden size with ConvRot prep exercises k_aligned=False + prep_chunks > 0.
    RouterWorkloadSpec(rows=64, num_experts=256, hidden_size=3008, top_k=8, convrot_group_size=64),
)

SIMT_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=1, num_experts=64, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(
        rows=1,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=8,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
    RouterWorkloadSpec(
        rows=16,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
    RouterWorkloadSpec(
        rows=32,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
)

SIMT_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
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
        rows=1,
        num_experts=1024,
        hidden_size=2048,
        top_k=32,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
    ),
    RouterWorkloadSpec(
        rows=16,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
        convrot_group_size=256,
    ),
    # Non-block_k-multiple hidden size exercises k_aligned=False masked SIMT K-loop.
    RouterWorkloadSpec(
        rows=8,
        num_experts=256,
        hidden_size=2000,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
)

TOPK_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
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
    # High-row prefill (M=256/512, E=256) exposes per-CU wave saturation on Stage-2 topk.
    RouterWorkloadSpec(
        rows=256,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
    ),
    RouterWorkloadSpec(
        rows=512,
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

# rows=257 (with tc_max_rows pinned to 0 in _prepare_topk) exercises Stage-2 topk with
# piggybacked ConvRot prep (prep_chunks > 0) without launching RDNA4 Stage-1 TC under strict
# SGPR spill checks; rows=1, E=2048 covers the 2-stage SIMT (split_k > 1) -> Stage-2 topk path.
TOPK_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(
        rows=257,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=257,
        num_experts=2048,
        hidden_size=2048,
        top_k=64,
        num_shared_gates=1,
        has_bias=True,
        has_corr=True,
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


def run_router_stage1_tc(
    fix: RouterFixture,
    target: AcceleratorTarget,
    backend: MoERouterBackend,
    *,
    num_multiprocessors: int,
) -> torch.Tensor:
    """Run pure Stage-1 ``moe_router_splitk_tc_kernel`` for exact 1-wave ``WaveSchedule`` timing."""
    rows, hidden_size = fix.x.shape
    num_experts = fix.weight.shape[0]
    plan = backend.plan(
        target,
        MoERouterInputs(
            rows=rows,
            num_experts=num_experts,
            hidden_size=hidden_size,
            top_k=fix.top_k,
            is_same_16bit=True,
        ),
        num_multiprocessors=num_multiprocessors,
    )
    assert plan.splitk is not None
    assert plan.splitk.mode == "tc"
    partials = torch.empty(
        (rows, plan.splitk.split_k, num_experts), dtype=torch.float32, device=fix.x.device
    )
    prep_chunks, q_arg, sc_arg, st_arg, prep_kwargs = _prep_launch_args(
        partials,
        prep_qdata=None,
        prep_scale=None,
        convrot_group_size=0,
        convrot_input_scale=None,
        hidden_size=hidden_size,
        num_warps=plan.splitk.num_warps,
        target=target,
    )
    _launch_router_stage1_tc(
        fix.x,
        fix.weight,
        partials,
        plan=replace(plan, use_pdl=False),
        q_arg=q_arg,
        sc_arg=sc_arg,
        st_arg=st_arg,
        prep_chunks=prep_chunks,
        prep_kwargs=prep_kwargs,
        fence_opts=lds_only_fence_options(plan.lds_only_fences),
    )
    return partials


def build_tc_wave_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], MoERouterBackend],
    seed_base: int = 100,
) -> StageHarness[WaveTileShape, TileConfig]:
    """Build a saturated ``split_k=1`` ColdWeightRing harness for tuning ``moe_router.tc``."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
    tc_tile_spec = tuning.SCHEMA.stages["tc"].tile
    live_mps = device_multiprocessor_count(dev) if dev.type == "cuda" else 0
    eff_mps = resolve_multiprocessor_count(target, live_mps)
    eff_cus = resolve_compute_unit_count(target, live_mps)
    max_target_waves = max(
        1, router_target_warps_per_cu(target) // min(tc_tile_spec.num_warps_values)
    )
    calib_m, calib_experts = _tc_calib_dims(
        eff_cus,
        max(tc_tile_spec.block_m_values),
        max(tc_tile_spec.block_n_values),
        max_target_waves,
    )

    @cache
    def _calib_fixture() -> RouterFixture:
        return make_router_fixture(
            dev,
            RouterWorkloadSpec(
                rows=calib_m,
                num_experts=calib_experts,
                hidden_size=_TC_CALIB_HIDDEN,
                top_k=8,
            ),
            seed=seed_base + 1,
        )

    @cache
    def _make_be(cfg: TileConfig) -> MoERouterBackend:
        return make_backend(
            replace(
                prod,
                tc=WaveSchedule(tiles=(WaveTile(config=cfg),)),
                tc_max_rows=DispatchThreshold(limit=None),
                fused_simt_max_rows=DispatchThreshold(limit=1),
            )
        )

    @cache
    def _spill_fixtures() -> tuple[RouterFixture, ...]:
        return tuple(
            make_router_fixture(
                dev,
                spec,
                seed=seed_base + 500 + spec.rows + spec.num_experts + spec.hidden_size,
            )
            for spec in TC_SPILL_SPECS
        )

    def spills(_shape: WaveTileShape, cfg: TileConfig) -> int:
        be = _make_be(cfg)
        # CI offline compile contract allows zero-scratch SGPR-to-VGPR spills on RDNA4 TC.
        return all_launched_spills(
            target,
            [partial(run_router_fixture, fix, be) for fix in _spill_fixtures()],
            include_amd_sgpr=False,
        )

    ring = ColdWeightRing(dev, dtype=torch.bfloat16)

    def _run_sat(cfg: TileConfig) -> torch.Tensor:
        fix = _calib_fixture()
        be = _make_be(cfg)
        views = ring.views(fix.weight, max_slots=128)
        return run_cold_weight_ring(
            views,
            lambda w: run_router_stage1_tc(
                replace(fix, weight=w),
                target,
                be,
                num_multiprocessors=eff_mps,
            ),
        )

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = _TC_CALIB_HIDDEN if k is None else k
        rows, experts = _tc_calib_dims_for_ctas(eff_mps, base_ctas, cfg.block_m, cfg.block_n)
        fix = make_router_fixture(
            dev,
            RouterWorkloadSpec(
                rows=rows,
                num_experts=experts,
                hidden_size=eff_k,
                top_k=min(8, experts),
            ),
            seed=seed_base + 700 + rows + experts + eff_k + split_k,
        )
        pinned = _PinnedSplitKBackend(_make_be(cfg), split_k, num_stages=cfg.num_stages)
        views = ring.views(fix.weight, max_slots=2048)
        if k is None:
            return (
                lambda _fix=fix, _be=pinned, _v=views: run_cold_weight_ring(
                    _v,
                    lambda w: run_router_stage1_tc(
                        replace(_fix, weight=w), target, _be, num_multiprocessors=eff_mps
                    ),
                ),
                len(views),
            )
        # K-depth / Split-K probe (s=1 at k_ref/k_red and saturated splits at k_ref): end-to-end
        # Stage-1 + Stage-2 captures partial writes/reads while fixed Stage-2 s=1 latency cancels.
        return (
            lambda _fix=fix, _be=pinned, _v=views: run_cold_weight_ring(
                _v,
                lambda w: run_router_fixture(replace(_fix, weight=w), _be),
            ),
            len(views),
        )

    return StageHarness(
        runners=lambda _shape: _run_sat,
        spills=spills,
        calibrate=make_wave_calibrator(
            num_mps=eff_mps,
            make_probe=_cal_probe,
            k_ref=_TC_CALIB_HIDDEN,
        ),
    )


def build_simt_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], MoERouterBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness covering fused M=1 and multi-row FP32 Split-K SIMT routing."""
    return build_workload_stage_harness(
        target,
        workloads=SIMT_WORKLOADS,
        spill_workloads=SIMT_SPILL_SPECS,
        make_be=make_be,
        make_fixture=lambda spec, seed: make_router_fixture(dev, spec, seed=seed),
        run_fixture=run_router_fixture,
        seed_base=200,
        spill_seed=lambda spec: 700 + spec.rows + spec.num_experts + spec.hidden_size,
    )


def build_topk_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], MoERouterBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness for Stage-2 ``moe_router.topk`` across ``E=256`` and ``E=2048``."""
    return build_workload_stage_harness(
        target,
        workloads=TOPK_WORKLOADS,
        spill_workloads=TOPK_SPILL_SPECS,
        make_be=make_be,
        make_fixture=lambda spec, seed: make_router_fixture(dev, spec, seed=seed),
        run_fixture=run_router_fixture,
        seed_base=300,
        spill_seed=lambda spec: 800 + spec.rows + spec.num_experts + spec.hidden_size,
    )


def build_threshold_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], MoERouterBackend],
    stage_field: str,
    disabled_limit: int,
    make_specs: Callable[[int], Sequence[RouterWorkloadSpec]],
    seed_base: int,
) -> StageHarness[int, bool]:
    """Build a V2 monotonic crossover harness for a ``moe_router`` ``DispatchThreshold``."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)

    @cache
    def _make_be(rows: int, enabled: bool) -> MoERouterBackend:
        limit = rows if enabled else disabled_limit
        overrides: dict[str, object] = {stage_field: DispatchThreshold(limit=limit)}
        if stage_field == "fused_simt_max_rows":
            overrides["tc_max_rows"] = DispatchThreshold(limit=None)
        else:
            # Prevent high/unbounded fused_simt_max_rows from hijacking TC or multi-row SIMT probes.
            overrides["fused_simt_max_rows"] = DispatchThreshold(limit=1)
        return make_backend(replace(prod, **overrides))

    @cache
    def _fixtures(rows: int) -> tuple[RouterFixture, ...]:
        return tuple(
            make_router_fixture(dev, spec, seed=seed_base + rows * 31 + idx)
            for idx, spec in enumerate(make_specs(rows))
        )

    def spills(rows: int, enabled: bool) -> int:
        be = _make_be(rows, enabled)
        # Threshold probes may launch TC on RDNA4 where zero-scratch SGPR spills are permitted.
        include_sgpr = False if stage_field != "simt_max_rows" else None
        return all_launched_spills(
            target,
            [partial(run_router_fixture, fix, be) for fix in _fixtures(rows)],
            include_amd_sgpr=include_sgpr,
        )

    def runners(rows: int) -> list[Callable[[bool], torch.Tensor]]:
        return [
            lambda enabled, fix=fix, m=rows: run_router_fixture(fix, _make_be(m, enabled))
            for fix in _fixtures(rows)
        ]

    return StageHarness(runners=runners, spills=spills)


def _tc_max_rows_specs(rows: int) -> tuple[RouterWorkloadSpec, ...]:
    return (
        RouterWorkloadSpec(
            rows=rows,
            num_experts=256,
            hidden_size=4096,
            top_k=8,
            num_shared_gates=1,
            convrot_group_size=256,
        ),
        RouterWorkloadSpec(rows=rows, num_experts=512, hidden_size=4096, top_k=8),
    )


def _simt_max_rows_specs(rows: int) -> tuple[RouterWorkloadSpec, ...]:
    return (
        RouterWorkloadSpec(
            rows=rows,
            num_experts=256,
            hidden_size=2048,
            top_k=8,
            num_shared_gates=1,
            fp32_weight=True,
            convrot_group_size=256,
        ),
        RouterWorkloadSpec(
            rows=rows,
            num_experts=256,
            hidden_size=4096,
            top_k=8,
            num_shared_gates=1,
            fp32_weight=True,
        ),
    )


def _fused_simt_max_rows_specs(rows: int) -> tuple[RouterWorkloadSpec, ...]:
    return (
        RouterWorkloadSpec(
            rows=rows,
            num_experts=256,
            hidden_size=2048,
            top_k=8,
            num_shared_gates=1,
            convrot_group_size=256,
        ),
        RouterWorkloadSpec(
            rows=rows,
            num_experts=256,
            hidden_size=4096,
            top_k=8,
            num_shared_gates=1,
            convrot_group_size=256,
        ),
    )


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], MoERouterBackend],
    vendor_label: str,
) -> tuple[
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[int, bool],
    StageDefinition[int, bool],
    StageDefinition[int, bool],
]:
    """Register all 6 cross-vendor V2 ``moe_router`` stages for one accelerator backend."""

    def _prepare_simt(dev: torch.device, tgt: AcceleratorTarget) -> StageHarness[str, BlockConfig]:
        prod = resolve_prod_tuning(tuning.resolve_arch_tuning, tgt)
        pinned = replace(
            prod,
            simt_max_rows=DispatchThreshold(limit=None),
            fused_simt_max_rows=DispatchThreshold(limit=1),
        )
        return build_simt_harness(dev, tgt, lambda cfg: make_backend(replace(pinned, simt=cfg)))

    def _prepare_topk(dev: torch.device, tgt: AcceleratorTarget) -> StageHarness[str, BlockConfig]:
        prod = resolve_prod_tuning(tuning.resolve_arch_tuning, tgt)
        pinned = replace(
            prod,
            tc_max_rows=DispatchThreshold(limit=0),
            fused_simt_max_rows=DispatchThreshold(limit=1),
        )
        return build_topk_harness(dev, tgt, lambda cfg: make_backend(replace(pinned, topk=cfg)))

    return (
        register_wave_schedule_stage(
            stage_id="moe_router.tc",
            backends=backends,
            description=(
                f"Tune {vendor_label} Stage-1 Split-K TC/WMMA router WaveSchedule tiles "
                "with 2-term hardware occupancy and Split-K calibration."
            ),
            tuning=tuning,
            stage_field="tc",
            prepare=lambda dev, tgt: build_tc_wave_harness(
                dev, tgt, tuning=tuning, make_backend=make_backend
            ),
            use_cuda_graph=True,
            cold_l2=False,
        ),
        # End-to-end router stages execute in 3-15 us, where single-replay cold L2 timing
        # quantizes in ~2 us hardware timer ticks (25-50% noise); unrolled CUDA Graphs
        # (cold_l2=False) recover sub-0.05 us resolution across both config and threshold stages.
        register_fixed_stage(
            stage_id="moe_router.simt",
            backends=backends,
            description=(
                f"Tune {vendor_label} Stage-1 Split-K SIMT router BlockConfig across "
                "M=1 decode and multi-row FP32 workloads."
            ),
            tuning=tuning,
            stage_field="simt",
            prepare=_prepare_simt,
            use_cuda_graph=True,
            cold_l2=False,
        ),
        register_fixed_stage(
            stage_id="moe_router.topk",
            backends=backends,
            description=(
                f"Tune {vendor_label} Stage-2 register-resident reduce + tl.topk BlockConfig "
                "across E=256 and E=2048."
            ),
            tuning=tuning,
            stage_field="topk",
            prepare=_prepare_topk,
            use_cuda_graph=True,
            cold_l2=False,
        ),
        register_threshold_stage(
            stage_id="moe_router.tc_max_rows",
            backends=backends,
            description=(
                f"Tune {vendor_label} Split-K TC vs BLAS + Stage-2 topk row crossover threshold."
            ),
            tuning=tuning,
            stage_field="tc_max_rows",
            min_probe=16,
            max_probe=4096,
            prepare=lambda dev, tgt: build_threshold_harness(
                dev,
                tgt,
                tuning=tuning,
                make_backend=make_backend,
                stage_field="tc_max_rows",
                disabled_limit=0,
                make_specs=_tc_max_rows_specs,
                seed_base=400,
            ),
            enable_reason="Split-K TC projection + Stage-2 topk",
            disable_reason="cuBLAS/rocBLAS GEMM + Stage-2 topk",
            use_cuda_graph=True,
            cold_l2=False,
        ),
        register_threshold_stage(
            stage_id="moe_router.simt_max_rows",
            backends=backends,
            description=(
                f"Tune {vendor_label} Split-K FP32 SIMT vs BLAS + Stage-2 topk crossover threshold."
            ),
            tuning=tuning,
            stage_field="simt_max_rows",
            min_probe=8,
            max_probe=4096,
            prepare=lambda dev, tgt: build_threshold_harness(
                dev,
                tgt,
                tuning=tuning,
                make_backend=make_backend,
                stage_field="simt_max_rows",
                disabled_limit=0,
                make_specs=_simt_max_rows_specs,
                seed_base=500,
            ),
            enable_reason="Split-K FP32 SIMT projection + Stage-2 topk",
            disable_reason="cuBLAS/rocBLAS FP32 GEMM + Stage-2 topk",
            use_cuda_graph=True,
            cold_l2=False,
        ),
        register_threshold_stage(
            stage_id="moe_router.fused_simt_max_rows",
            backends=backends,
            description=(
                f"Tune {vendor_label} 1-launch fused SIMT vs 2-stage Split-K TC row crossover."
            ),
            tuning=tuning,
            stage_field="fused_simt_max_rows",
            max_probe=64,
            prepare=lambda dev, tgt: build_threshold_harness(
                dev,
                tgt,
                tuning=tuning,
                make_backend=make_backend,
                stage_field="fused_simt_max_rows",
                disabled_limit=1,
                make_specs=_fused_simt_max_rows_specs,
                seed_base=600,
            ),
            enable_reason="1-launch fused SIMT (block_m=1)",
            disable_reason="2-stage Split-K TC + Stage-2 topk",
            use_cuda_graph=True,
            cold_l2=False,
        ),
    )


__all__ = [
    "SIMT_SPILL_SPECS",
    "SIMT_WORKLOADS",
    "TC_SPILL_SPECS",
    "TOPK_SPILL_SPECS",
    "TOPK_WORKLOADS",
    "RouterFixture",
    "RouterWorkloadSpec",
    "build_simt_harness",
    "build_tc_wave_harness",
    "build_threshold_harness",
    "build_topk_harness",
    "make_router_fixture",
    "register_shared_stages",
    "run_router_fixture",
    "run_router_stage1_tc",
]

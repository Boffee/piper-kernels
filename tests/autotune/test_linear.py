"""CPU unit tests for ConvRot INT8 and Trellis linear Model C autotune plugins."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import GFX1201_INT8_ACCUMULATOR_SEED, AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    TraitTable,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from scripts.autotune import engine
from scripts.autotune.convrot_int8_linear import amd as amd_int8_stages
from scripts.autotune.convrot_int8_linear import nvidia as nv_int8_stages
from scripts.autotune.trellis_linear import _harness as trellis_harness
from scripts.autotune.trellis_linear import amd as amd_linear_stages
from scripts.autotune.trellis_linear import nvidia as nv_linear_stages

from ._helpers import make_fake_triton_spills


@dataclass(frozen=True, slots=True)
class _SampleCfg:
    bm: int
    warps: int


def test_harness_prod_cfg_override_and_nv_gemv_sm_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify StageHarness.prod_cfg overrides StageDefinition.prod_cfg and honors live GPU SMs."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    sm120 = AcceleratorTarget("cuda", "sm120")

    c_cpu_default = _SampleCfg(bm=16, warps=2)
    c_live_prod = _SampleCfg(bm=32, warps=4)
    c_other = _SampleCfg(bm=64, warps=4)
    seen_order: list[_SampleCfg] = []

    def _runner(cfg: _SampleCfg) -> torch.Tensor:
        seen_order.append(cfg)
        return torch.ones(4, dtype=torch.float32)

    latencies = {c_cpu_default: 10.0, c_live_prod: 5.05, c_other: 5.0}

    def _fake_bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        before = len(seen_order)
        fn()
        return latencies[seen_order[before]]

    defn = engine.StageDefinition(
        stage_id="synthetic.live_prod",
        backends=("cuda",),
        description="Live prod_cfg override test",
        shapes=((128, 16),),
        space=(
            engine.CandidateFamily(
                _SampleCfg,
                axes={("bm", "warps"): ((16, 2), (32, 4), (64, 4))},
            ),
        ),
        prod_cfg=lambda _arch, _s: c_cpu_default,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: _runner),
        tuning=nv_linear_stages.nv_tuning,
        patch_field="gemm",
        build_patch=lambda rep: rep.results[0].winner,
        validate_candidate=lambda _t, _s, _c: None,
    )
    harness = engine.StageHarness(
        runners=lambda _s: _runner,
        prod_cfg=lambda _s: c_live_prod,
    )
    report = engine.tune_stage(
        defn,
        harness,
        sm120,
        engine.TournamentConfig(stability_pct=0.02),
        bench_fn=_fake_bench,
    )
    # Within 2% stability band of c_live_prod (5.05 vs 5.0), winner stays c_live_prod.
    assert report.results[0].prod_cfg == c_live_prod
    assert report.results[0].winner == c_live_prod

    # Analytical NVIDIA GEMV occupancy scales cleanly with live SM count.
    inp_170 = nv_linear_stages.nv_backend.LinearPlanInputs(
        target=sm120, rows=1, out_features=1024, in_features=4096, block_size=256, num_sms=170
    )
    inp_32 = nv_linear_stages.nv_backend.LinearPlanInputs(
        target=sm120, rows=1, out_features=1024, in_features=4096, block_size=256, num_sms=32
    )
    plan_170 = nv_linear_stages.nv_backend.BACKEND.plan_prepared(inp_170)
    plan_32 = nv_linear_stages.nv_backend.BACKEND.plan_prepared(inp_32)
    assert plan_170 is not None
    assert plan_32 is not None
    cfg_170: Any = plan_170.config
    cfg_32: Any = plan_32.config
    assert cfg_170.warps_k > 1
    assert cfg_32.warps_k == 1


def test_amd_gemm_exact_wave_runner_and_spill_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD GEMM runs exact-wave unsplit N and probes all spill specializations."""
    seen_fixtures: list[tuple[int, int]] = []

    def _fake_fixture(
        dev: torch.device,
        *,
        rows: int,
        out_features: int,
        in_features: int,
        block_size: int,
        **_kwargs: object,
    ) -> SimpleNamespace:
        seen_fixtures.append((rows, out_features))
        bpr = in_features // block_size
        return SimpleNamespace(
            input_qdata=torch.zeros((rows, in_features), dtype=torch.int8, device=dev),
            input_scale=torch.ones(rows, dtype=torch.float32, device=dev),
            bitstreams=torch.zeros(out_features * bpr * 64, dtype=torch.uint8, device=dev),
            block_scales=torch.zeros((out_features, bpr), dtype=torch.uint8, device=dev),
            scale=torch.ones(out_features, dtype=torch.float32, device=dev),
            row_offsets=torch.zeros(out_features + 1, dtype=torch.int32, device=dev),
            output=torch.zeros((rows, out_features), dtype=torch.bfloat16, device=dev),
            block_size=block_size,
        )

    launched: list[tuple[int, int, int, bool, bool]] = []

    def _fake_launch_gemm(
        _q: object,
        _qs: object,
        _bs: object,
        _bsc: object,
        _sc: object,
        row_offsets: object,
        bias: object,
        _out: object,
        *,
        spec: object,
    ) -> None:
        launched.append(
            (
                spec.block_k,  # type: ignore[attr-defined]
                spec.split_k,  # type: ignore[attr-defined]
                spec.accumulator_seed,  # type: ignore[attr-defined]
                row_offsets is not None,
                bias is not None,
            )
        )

    probed: list[tuple[str, bool, int]] = []
    seen_specs: list[Any] = []

    def _fake_runner(make_be: Any, _fix: Any, inp: Any, **_kwargs: object) -> Any:
        tile = WarpTileConfig(64, 64, 128, warps_m=4, warps_n=2, num_stages=2)
        plan = make_be(tile).plan_prepared(inp)
        assert plan is not None
        seen_specs.append(plan.config)
        return lambda _cfg: torch.zeros(1)

    monkeypatch.setattr(amd_linear_stages, "device_multiprocessor_count", lambda _dev: 32)
    monkeypatch.setattr(amd_linear_stages, "make_prepared_fixture", _fake_fixture)
    monkeypatch.setattr(amd_linear_stages.amd_launch, "launch_gemm", _fake_launch_gemm)
    monkeypatch.setattr(
        amd_linear_stages,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda *_a, **_kw: ()),
    )
    monkeypatch.setattr(amd_linear_stages, "make_cached_plan_runner", _fake_runner)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=True, log=probed),
    )

    cpu = torch.device("cpu")
    h_1201 = amd_linear_stages.GEMM.prepare(cpu, AcceleratorTarget("hip", "gfx1201"))
    seen_fixtures.clear()
    h_1201.runners((64, 64))
    assert seen_fixtures == [(64, 4 * 128 * 32)]
    assert len(seen_specs) == 1
    assert (seen_specs[0].block_m, seen_specs[0].block_n, seen_specs[0].split_k) == (64, 64, 1)

    assert h_1201.spills is not None
    small_tile = WarpTileConfig(32, 32, 128, warps_m=2, warps_n=2, num_stages=2)
    h_1201.spills((32, 32), small_tile)
    assert len(launched) == 48  # 3 block_sizes x 2 split_ks x 2 seeds x 2 row_offsets x 2 bias
    assert (
        {bk for bk, _, _, _, _ in launched},
        {sk for _, sk, _, _, _ in launched},
        {seed for _, _, seed, _, _ in launched},
        {(has_roff, has_bias) for _, _, _, has_roff, has_bias in launched},
    ) == (
        {64, 128},
        {1, 2},
        {0, GFX1201_INT8_ACCUMULATOR_SEED},
        {(False, False), (False, True), (True, False), (True, True)},
    )

    launched.clear()
    h_1201.spills((512, 128), WarpTileConfig(512, 128, 64, warps_m=8, warps_n=4))
    assert (
        len(launched),
        {bk for bk, _, _, _, _ in launched},
        {sk for _, sk, _, _, _ in launched},
    ) == (48, {64}, {1, 2})

    launched.clear()
    h_1200 = amd_linear_stages.GEMM.prepare(cpu, AcceleratorTarget("hip", "gfx1200"))
    assert h_1200.spills is not None
    h_1200.spills((64, 64), WarpTileConfig(64, 64, 128, warps_m=2, warps_n=2))
    assert (
        len(launched),
        {sk for _, sk, _, _, _ in launched},
        {seed for _, _, seed, _, _ in launched},
        [sgpr for _, sgpr, _ in probed],
    ) == (24, {1, 2}, {0}, [True, True, True])


def test_amd_trellis_v2_stages_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD Trellis GEMV TraitTable, GEMV_LDS fixed tile, and GEMM WaveSchedule roundtrip."""
    amd_t = amd_linear_stages.amd_tuning
    for arch_name in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget("hip", arch_name)
        base = amd_t.ARCH_TUNINGS[arch_name]

        # 1. GEMV TraitTable[WarpTileConfig] (1-warp wave fallback per block_size)
        gv_shapes = amd_linear_stages.GEMV.resolve_shapes(target)
        gv_results = tuple(
            engine.ShapeResult(sh, base.gemv.entries[sh], 1.0, 0, base.gemv.entries[sh], 1.0, 1)
            for sh in gv_shapes
        )
        gv_patch = amd_linear_stages.GEMV.build_patch(
            engine.StageReport(amd_linear_stages.GEMV.stage_id, gv_results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(amd_linear_stages.GEMV, target, gv_patch)
        assert isinstance(gv_patch, TraitTable)
        assert gv_patch == base.gemv

        # 2. GEMV_LDS fixed WarpTileConfig (bs=256 multi-warp LDS peak tile)
        lds_shapes = amd_linear_stages.GEMV_LDS.resolve_shapes(target)
        lds_results = tuple(
            engine.ShapeResult(sh, base.gemv_lds, 1.0, 0, base.gemv_lds, 1.0, 1)
            for sh in lds_shapes
        )
        lds_patch = amd_linear_stages.GEMV_LDS.build_patch(
            engine.StageReport(amd_linear_stages.GEMV_LDS.stage_id, lds_results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(amd_linear_stages.GEMV_LDS, target, lds_patch)
        assert lds_patch == base.gemv_lds

        # 3. GEMM WaveSchedule[WarpTileConfig]
        gm_shapes = amd_linear_stages.GEMM.resolve_shapes(target)
        gm_results = tuple(
            engine.ShapeResult(sh, e.config, 1.0, 0, e.config, 1.0, 1)
            for sh, e in zip(gm_shapes, base.gemm.tiles, strict=True)
        )
        gm_patch = amd_linear_stages.GEMM.build_patch(
            engine.StageReport(amd_linear_stages.GEMM.stage_id, gm_results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(amd_linear_stages.GEMM, target, gm_patch)
        assert isinstance(gm_patch, WaveSchedule)
        assert len(gm_patch.tiles) == len(base.gemm.tiles)
        assert min(t.wave_cost for t in gm_patch.tiles if t.wave_cost is not None) == 1.0

    # Exercise AMD GEMV (wave) and GEMV_LDS runners.
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    base_amd = amd_t.ARCH_TUNINGS["gfx1201"]
    monkeypatch.setattr(amd_linear_stages, "device_multiprocessor_count", lambda _dev: 32)
    monkeypatch.setattr(
        amd_linear_stages,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda *_a, **_kw: ()),
    )
    monkeypatch.setattr(
        amd_linear_stages,
        "make_prepared_fixture",
        lambda dev, *, rows, out_features, in_features, block_size, **_kw: SimpleNamespace(
            input_qdata=torch.zeros((rows, in_features), dtype=torch.int8, device=dev),
            input_scale=torch.ones(rows, dtype=torch.float32, device=dev),
            bitstreams=torch.zeros(
                out_features * (in_features // block_size) * 64, dtype=torch.uint8, device=dev
            ),
            block_scales=torch.zeros(
                (out_features, in_features // block_size), dtype=torch.uint8, device=dev
            ),
            scale=torch.ones(out_features, dtype=torch.float32, device=dev),
            row_offsets=torch.zeros(out_features + 1, dtype=torch.int32, device=dev),
            output=torch.zeros((rows, out_features), dtype=torch.bfloat16, device=dev),
            block_size=block_size,
        ),
    )
    planned_variants: list[str] = []

    def _check_runner(make_be: Any, _fix: Any, inp: Any, **_kw: object) -> Any:
        def _call(cfg: WarpTileConfig) -> torch.Tensor:
            plan = make_be(cfg).plan_prepared(inp)
            assert plan is not None
            planned_variants.append(plan.name)
            return torch.zeros(1)

        return _call

    monkeypatch.setattr(amd_linear_stages, "make_cached_plan_runner", _check_runner)
    gemv_h = amd_linear_stages.GEMV.prepare(torch.device("cpu"), gfx1201)
    for key, cfg in base_amd.gemv.entries.items():
        for runner in gemv_h.runners(key):
            runner(cfg)
    lds_h = amd_linear_stages.GEMV_LDS.prepare(torch.device("cpu"), gfx1201)
    for runner in lds_h.runners("gemv_lds"):
        runner(base_amd.gemv_lds)
    assert "gemv_multiwarp" in planned_variants
    assert "gemv" in planned_variants


def test_amd_trellis_gemv_and_lds_spill_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AMD GEMV & GEMV_LDS spill probes cover single/4-proj, split_k, whole/tiled, rpw."""
    amd_t = amd_linear_stages.amd_tuning
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    base_amd = amd_t.ARCH_TUNINGS["gfx1201"]
    monkeypatch.setattr(amd_linear_stages, "device_multiprocessor_count", lambda _dev: 32)
    monkeypatch.setattr(
        amd_linear_stages,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda *_a, **_kw: ()),
    )
    monkeypatch.setattr(
        amd_linear_stages,
        "make_prepared_fixture",
        lambda dev, *, rows, out_features, in_features, block_size, **_kw: SimpleNamespace(
            input_qdata=torch.zeros((rows, in_features), dtype=torch.int8, device=dev),
            input_scale=torch.ones(rows, dtype=torch.float32, device=dev),
            bitstreams=torch.zeros(
                out_features * (in_features // block_size) * 64, dtype=torch.uint8, device=dev
            ),
            block_scales=torch.zeros(
                (out_features, in_features // block_size), dtype=torch.uint8, device=dev
            ),
            scale=torch.ones(out_features, dtype=torch.float32, device=dev),
            row_offsets=torch.zeros(out_features + 1, dtype=torch.int32, device=dev),
            output=torch.zeros((rows, out_features), dtype=torch.bfloat16, device=dev),
            block_size=block_size,
        ),
    )
    seen_wave_specs: list[Any] = []
    seen_lds_specs: list[Any] = []
    seen_multi_specs: list[tuple[Any, int, int, int]] = []
    monkeypatch.setattr(
        amd_linear_stages.amd_launch,
        "launch_gemv",
        lambda *_a, spec, **_kw: seen_wave_specs.append(spec),
    )
    monkeypatch.setattr(
        amd_linear_stages.amd_launch,
        "launch_gemv_multiwarp_lds",
        lambda *_a, spec, **_kw: seen_lds_specs.append(spec),
    )
    monkeypatch.setattr(
        amd_linear_stages,
        "all_launched_spills",
        lambda _t, probes: ([p() for p in probes], 0)[1],
    )
    monkeypatch.setattr(
        amd_linear_stages.amd_launch,
        "compile_spec",
        lambda *_a, spec, block_size, in_features, num_projs, **_kw: (
            seen_multi_specs.append((spec, block_size, in_features, num_projs)),
            object(),
        )[1],
    )
    monkeypatch.setattr(amd_linear_stages, "compiled_spills", lambda *_a, **_kw: 0)
    gemv_sp_h = amd_linear_stages.GEMV.prepare(torch.device("cpu"), gfx1201)
    assert gemv_sp_h.spills((256,), base_amd.gemv.entries[(256,)]) == 0
    lds_sp_h = amd_linear_stages.GEMV_LDS.prepare(torch.device("cpu"), gfx1201)
    assert lds_sp_h.spills("gemv_lds", base_amd.gemv_lds) == 0
    assert {s.split_k for s in seen_wave_specs} == {1, 2}
    assert {s.tile_b for s in seen_lds_specs} == {0, 16, 32}
    assert {s.rows_per_warp for s in seen_lds_specs} == {
        1,
        base_amd.gemv_lds.block_n // base_amd.gemv_lds.warps_n,
    }
    assert {np_ for _, _, _, np_ in seen_multi_specs} == {4}
    assert {s.tile_b for s, _, _, _ in seen_multi_specs if hasattr(s, "tile_b")} == {0, 16, 32}


def test_amd_convrot_int8_gemm_wave_schedule_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD ConvRot INT8 GEMM V2 WaveSchedule roundtrip, CU exact-wave, and Split-K probe."""
    amd_t = amd_int8_stages.amd_tuning
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    desc = engine.describe_stage_space(amd_int8_stages.GEMM, gfx1201)
    assert "convrot_int8_linear.gemm" in desc
    base = amd_t.ARCH_TUNINGS["gfx1201"]
    results = tuple(
        engine.ShapeResult((e.config.block_m, e.config.block_n), e.config, 1.0, 0, e.config, 1.0, 1)
        for e in base.gemm.tiles
    )
    patch = amd_int8_stages.GEMM.build_patch(
        engine.StageReport(amd_int8_stages.GEMM.stage_id, results, 0.0, 0.0, 0.0),
    )
    engine.validate_stage_patch(amd_int8_stages.GEMM, gfx1201, patch)
    assert isinstance(patch, WaveSchedule)
    assert len(patch.tiles) == len(base.gemm.tiles)

    # Exact-wave runner scales N by physical WGP count (32 WGPs), and Split-K probes all
    # unswizzled tiles (including 32x32) using WGP count matching runtime _try_launch_splitk.
    launched: list[tuple[tuple[int, int], tuple[int, int]]] = []
    monkeypatch.setattr(
        engine, "triton_spills", make_fake_triton_spills(expected_include_amd_sgpr=True)
    )
    monkeypatch.setattr(amd_int8_stages, "device_multiprocessor_count", lambda _dev: 32)
    monkeypatch.setattr(
        amd_int8_stages.amd_backend.AmdBackend,
        "launch_prepared_linear",
        lambda _self, ops, **_kw: launched.append(
            (tuple(ops.input_qdata.shape), tuple(ops.weight_qdata.shape))
        ),
    )
    harness = amd_int8_stages.GEMM.prepare(torch.device("cpu"), gfx1201)
    assert harness.spills is not None
    tile_32x32 = next(
        e.config for e in base.gemm.tiles if (e.config.block_m, e.config.block_n) == (32, 32)
    )
    harness.runners((32, 32))[0](tile_32x32)
    assert launched
    assert all(x == (512, 2048) and w == (256 * 32, 2048) for x, w in launched)
    launched.clear()
    assert harness.spills((32, 32), tile_32x32) == 0
    assert any(x == (1, 16384) and w == (512, 16384) for x, w in launched)


def test_default_int8_parity() -> None:
    """INT8 preparation parity permits rare <=1-LSB FP32 tie-crossings and rejects real drift."""
    ref_q = torch.zeros(4096, dtype=torch.int8)
    assert engine.default_int8_parity(ref_q, ref_q.clone())
    one_lsb = ref_q.clone()
    one_lsb[0] = 1
    assert engine.default_int8_parity(ref_q, one_lsb)
    two_lsb = ref_q.clone()
    two_lsb[0] = 2
    assert not engine.default_int8_parity(ref_q, two_lsb)
    many_lsb = torch.zeros(1000, dtype=torch.int8)
    many_lsb_out = many_lsb.clone()
    many_lsb_out[:10] = 1
    assert not engine.default_int8_parity(many_lsb, many_lsb_out)


def test_nvidia_convrot_int8_gemm_tile_palette_roundtrip() -> None:
    """Verify NVIDIA ConvRot INT8 GEMM V2 WaveSchedule + wave_cost normalization."""
    nv_t = nv_int8_stages.nv_tuning
    prod_cfg = nv_int8_stages.GEMM.prod_cfg
    assert prod_cfg is not None
    # Area ratios relative to (16, 32): 1, 2, 4, 8, 16, 32, 64.
    sample_ms = (1.0, 0.835, 0.5375, 0.3725, 0.29375, 0.2409375, 0.213125)
    expected_costs = (1.0, 1.67, 2.15, 2.98, 4.7, 7.71, 13.64)
    for arch_name in ("sm80", "sm89", "sm120"):
        target = AcceleratorTarget("cuda", arch_name)
        desc = engine.describe_stage_space(nv_int8_stages.GEMM, target)
        assert "Production coverage: 7/7" in desc
        base = nv_t.ARCH_TUNINGS[arch_name]
        shapes = nv_int8_stages.GEMM.resolve_shapes(target)
        assert shapes[-1] == ("gluon_tma" if target.supports_tma else "gluon_async_copy", 128, 256)
        results = tuple(
            engine.ShapeResult(sh, prod_cfg(base, sh), ms, 0, prod_cfg(base, sh), ms, 1)
            for sh, ms in zip(shapes, sample_ms, strict=True)
        )
        patch = nv_int8_stages.GEMM.build_patch(
            engine.StageReport(nv_int8_stages.GEMM.stage_id, results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_int8_stages.GEMM, target, patch)
        assert patch == WaveSchedule(
            tiles=tuple(
                WaveTile(config=e.config, wave_cost=cost)
                for e, cost in zip(base.gemm.tiles, expected_costs, strict=True)
            )
        )


def test_nvidia_convrot_int8_gemm_exact_wave_runner_and_spill_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _prepare_nv_gemm runs exact-wave saturated weights and probes all kernel paths."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    cpu = torch.device("cpu")

    launched: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=False),
    )

    def _fake_launch(_self, operands, *, logical_dtype, execution_plan, target=None):
        del logical_dtype, target
        launched.append(
            (
                execution_plan.gemm_kernel,
                tuple(operands.input_qdata.shape),
                tuple(operands.weight_qdata.shape),
            )
        )

    monkeypatch.setattr(
        nv_int8_stages.nv_backend.NvidiaBackend, "launch_prepared_linear", _fake_launch
    )
    monkeypatch.setattr(nv_int8_stages, "device_multiprocessor_count", lambda _dev: 32)

    h120 = nv_int8_stages.GEMM.prepare(cpu, sm120)
    assert h120.spills is not None
    # Runner executes the exact-wave (512 x 256*num_sms x 2048) matrix.
    tr_cfg = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm120"].gemm.tiles[0].config
    tma_cfg = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm120"].gemm.tiles[-1].config
    launched.clear()
    h120.runners(("triton", 16, 32))[0](tr_cfg)
    assert launched
    assert all(k == "triton" and x == (512, 2048) and w == (8192, 2048) for k, x, w in launched)

    # Spill probes cover Triton aligned/tail + Split-K (for block_m<=16, group_size_m=0) and TMA.
    launched.clear()
    assert h120.spills(("triton", 16, 32), tr_cfg) == 0
    assert any(x == (1, 16384) for _, x, _ in launched)
    launched.clear()
    assert h120.spills(("gluon_tma", 128, 256), tma_cfg) == 0
    assert launched
    assert all(k == "gluon_tma" for k, _, _ in launched)

    # SM89 wide tile probes gluon_async_copy.
    h89 = nv_int8_stages.GEMM.prepare(cpu, sm89)
    assert h89.spills is not None
    async_cfg = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm89"].gemm.tiles[-1].config
    launched.clear()
    assert h89.spills(("gluon_async_copy", 128, 256), async_cfg) == 0
    assert launched
    assert all(k == "gluon_async_copy" for k, _, _ in launched)


def test_nvidia_int8_gemv_spill_probe_and_multi_gemm_gemv_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dp4a threshold spill probes launch dp4a and multi_gemm disables GEMV interception."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    cpu = torch.device("cpu")

    # 1. Threshold spill probes launch int8_dp4a_gemv_nvidia_kernel only when enabled.
    gemv_launches: list[object] = []
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=False),
    )
    monkeypatch.setattr(
        nv_int8_stages.nv_launch,
        "launch_dp4a_gemv",
        lambda ops, **_kw: gemv_launches.append(ops),
    )

    gemv_harness = nv_int8_stages.DP4A_GEMV_MAX_ROWS.prepare(cpu, sm80)
    assert gemv_harness.spills is not None
    assert gemv_harness.spills(1, False) == 0
    assert gemv_launches == []

    assert gemv_harness.spills(1, True) == 0
    assert len(gemv_launches) == 2

    # 2. multi_gemm benchmark runners must disable dp4a multi-GEMV interception on non-TMA GPUs.
    multi_launches: list[int] = []

    def _forbid_dp4a_multi(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("dp4a multi-GEMV must not intercept multi_gemm benchmark runners")

    def _record_multi(operands: Any, _plan: Any) -> bool:
        multi_launches.append(int(operands.input_qdata.shape[0]))
        return True

    monkeypatch.setattr(nv_int8_stages.nv_launch, "dp4a_operands_aligned", lambda *_args: True)
    monkeypatch.setattr(nv_int8_stages.nv_launch, "launch_dp4a_multi_gemv", _forbid_dp4a_multi)
    monkeypatch.setattr(nv_int8_stages.nv_backend, "try_launch_int8_multi", _record_multi)

    multi_harness = nv_int8_stages.MULTI_GEMM.prepare(cpu, sm80)
    prod = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm80"]
    runners = multi_harness.runners("multi_gemm")
    assert not callable(runners)
    for runner in runners:
        runner(prod.multi_gemm)
    assert multi_launches == [4, 8, 16, 4, 16]

    # 3. Threshold patch roundtrip validates against DispatchThreshold.
    patch = nv_int8_stages.DP4A_GEMV_MAX_ROWS.build_patch(
        engine.StageReport(
            nv_int8_stages.DP4A_GEMV_MAX_ROWS.stage_id,
            (
                engine.ShapeResult(1, True, 1.0, 0, True, 1.0, 2),
                engine.ShapeResult(2, True, 1.0, 0, True, 1.0, 2),
                engine.ShapeResult(3, False, 1.0, 0, False, 1.0, 2),
                engine.ShapeResult(4, False, 1.0, 0, False, 1.0, 2),
            ),
            0.0,
            0.0,
            0.0,
        ),
    )
    engine.validate_stage_patch(nv_int8_stages.DP4A_GEMV_MAX_ROWS, sm80, patch)
    assert patch == DispatchThreshold(limit=2)


def test_nvidia_trellis_v2_stages_roundtrip() -> None:
    """Verify NVIDIA Trellis GEMV TraitTable, GEMM WaveSchedule, and threshold stages round-trip."""
    nv_t = nv_linear_stages.nv_tuning
    for arch_name in ("sm80", "sm89", "sm120"):
        target = AcceleratorTarget("cuda", arch_name)
        base = nv_t.ARCH_TUNINGS[arch_name]

        # 1. GEMV TraitTable[WarpTileConfig]
        gv_shapes = nv_linear_stages.GEMV.resolve_shapes(target)
        gv_results = tuple(
            engine.ShapeResult(sh, base.gemv.entries[sh], 1.0, 0, base.gemv.entries[sh], 1.0, 1)
            for sh in gv_shapes
        )
        gv_patch = nv_linear_stages.GEMV.build_patch(
            engine.StageReport(nv_linear_stages.GEMV.stage_id, gv_results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_linear_stages.GEMV, target, gv_patch)
        assert isinstance(gv_patch, TraitTable)
        assert gv_patch == base.gemv

        # 2. GEMM WaveSchedule[WarpTileConfig]
        gm_shapes = nv_linear_stages.GEMM.resolve_shapes(target)
        gm_results = tuple(
            engine.ShapeResult(sh, e.config, 1.0, 0, e.config, 1.0, 1)
            for sh, e in zip(gm_shapes, base.gemm.tiles, strict=True)
        )
        gm_patch = nv_linear_stages.GEMM.build_patch(
            engine.StageReport(nv_linear_stages.GEMM.stage_id, gm_results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_linear_stages.GEMM, target, gm_patch)
        assert isinstance(gm_patch, WaveSchedule)
        assert len(gm_patch.tiles) == len(base.gemm.tiles)
        assert min(t.wave_cost for t in gm_patch.tiles if t.wave_cost is not None) == 1.0

        # 3. GEMV/GEMM DispatchThreshold crossovers
        gv_thr_res = tuple(
            engine.ShapeResult(pt, pt <= 6, 1.0, 0, pt <= 6, 1.0, 2)
            for pt in nv_linear_stages.GEMV_MAX_ROWS.resolve_shapes(target)
        )
        gv_thr = nv_linear_stages.GEMV_MAX_ROWS.build_patch(
            engine.StageReport(nv_linear_stages.GEMV_MAX_ROWS.stage_id, gv_thr_res, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_linear_stages.GEMV_MAX_ROWS, target, gv_thr)
        assert gv_thr == DispatchThreshold(limit=6)

        gm_thr_res = tuple(
            engine.ShapeResult(pt, pt <= 512, 1.0, 0, pt <= 512, 1.0, 2)
            for pt in nv_linear_stages.GEMM_MAX_ROWS.resolve_shapes(target)
        )
        gm_thr = nv_linear_stages.GEMM_MAX_ROWS.build_patch(
            engine.StageReport(nv_linear_stages.GEMM_MAX_ROWS.stage_id, gm_thr_res, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_linear_stages.GEMM_MAX_ROWS, target, gm_thr)
        assert gm_thr == DispatchThreshold(limit=512)


def test_nvidia_gemm_exact_wave_runner_and_spill_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GEMM runs exact-wave unsplit N and probes all spill specializations."""
    seen_out_features: list[int] = []

    def _fake_fixture(
        dev: torch.device,
        *,
        rows: int,
        out_features: int,
        in_features: int,
        block_size: int,
        **_kwargs: object,
    ) -> SimpleNamespace:
        seen_out_features.append(out_features)
        bpr = in_features // block_size
        return SimpleNamespace(
            input_qdata=torch.zeros((rows, in_features), dtype=torch.int8, device=dev),
            input_scale=torch.ones(rows, dtype=torch.float32, device=dev),
            bitstreams=torch.zeros(out_features * bpr * 64, dtype=torch.uint8, device=dev),
            block_scales=torch.zeros((out_features, bpr), dtype=torch.uint8, device=dev),
            scale=torch.ones(out_features, dtype=torch.float32, device=dev),
            row_offsets=torch.zeros(out_features + 1, dtype=torch.int32, device=dev),
            output=torch.zeros((rows, out_features), dtype=torch.bfloat16, device=dev),
            block_size=block_size,
        )

    launched: list[tuple[int, int, int | None, bool, bool]] = []

    def _fake_launch_gemm(
        _q: object,
        _qs: object,
        _bs: object,
        _bsc: object,
        _sc: object,
        row_offsets: object,
        bias: object,
        _out: object,
        *,
        spec: object,
    ) -> None:
        launched.append(
            (
                spec.block_k,  # type: ignore[attr-defined]
                spec.split_k,  # type: ignore[attr-defined]
                spec.maxnreg,  # type: ignore[attr-defined]
                row_offsets is not None,
                bias is not None,
            )
        )

    probed: list[tuple[str, bool, int]] = []
    seen_specs: list[Any] = []
    multi_maxnregs: list[int | None] = []

    def _fake_runner(make_be: Any, _fix: Any, inp: Any, **_kwargs: object) -> Any:
        tile = WarpTileConfig(32, 64, 128, warps_m=2, warps_n=4)
        plan = make_be(tile).plan_prepared(inp)
        assert plan is not None
        seen_specs.append(plan.config)
        return lambda _cfg: torch.zeros(1)

    monkeypatch.setattr(nv_linear_stages, "device_multiprocessor_count", lambda _dev: 170)
    monkeypatch.setattr(nv_linear_stages, "make_prepared_fixture", _fake_fixture)
    monkeypatch.setattr(nv_linear_stages.nv_launch, "launch_gemm", _fake_launch_gemm)
    monkeypatch.setattr(nv_linear_stages, "make_cached_plan_runner", _fake_runner)
    monkeypatch.setattr(
        nv_linear_stages.nv_launch,
        "compile_spec",
        lambda *_a, spec, **_kw: (multi_maxnregs.append(spec.maxnreg), object())[1],
    )
    monkeypatch.setattr(nv_linear_stages, "compiled_spills", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=False, log=probed),
    )

    sm120 = AcceleratorTarget("cuda", "sm120")
    harness = nv_linear_stages.GEMM.prepare(torch.device("cpu"), sm120)
    seen_out_features.clear()
    harness.runners((32, 64))
    assert seen_out_features == [12 * 64 * 170]
    assert len(seen_specs) == 1
    assert (seen_specs[0].block_m, seen_specs[0].block_n, seen_specs[0].split_k) == (32, 64, 1)

    assert harness.spills is not None
    unsplit_cfg = WarpTileConfig(256, 64, 128, warps_m=4, warps_n=4, maxnreg=128)
    harness.spills((256, 64), unsplit_cfg)
    assert len(launched) == 12  # 3 block_sizes x 1 split_k x 2 row_offsets x 2 bias
    assert {(bk, sk, mr) for bk, sk, mr, _, _ in launched} == {
        (128, 1, 128),
        (128, 1, None),
        (64, 1, None),
    }
    assert multi_maxnregs == [None] * 6  # 3 block_sizes x 2 row_offsets_modes
    assert {(has_roff, has_bias) for _, _, _, has_roff, has_bias in launched} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }

    launched.clear()
    splitk_cfg = WarpTileConfig(32, 32, 128, warps_m=2, warps_n=4)
    harness.spills((32, 32), splitk_cfg)
    assert len(launched) == 24  # 3 block_sizes x 2 split_ks x 2 row_offsets x 2 bias
    assert {sk for _, sk, _, _, _ in launched} == {1, 2}
    assert [sgpr for _, sgpr, _ in probed] == [False, False]


def test_trellis_harnesses_force_stage_dispatch_and_verify_expected_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GEMV/GEMM harnesses override saved thresholds and guard against wrong-stage plans."""
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    def _tiny_fixture(
        dev: torch.device,
        *,
        rows: int,
        out_features: int,
        in_features: int,
        block_size: int,
        **_kw: object,
    ) -> SimpleNamespace:
        bpr = in_features // block_size
        return SimpleNamespace(
            input_qdata=torch.zeros((rows, in_features), dtype=torch.int8, device=dev),
            input_scale=torch.ones(rows, dtype=torch.float32, device=dev),
            bitstreams=torch.zeros(out_features * bpr * 64, dtype=torch.uint8, device=dev),
            block_scales=torch.zeros((out_features, bpr), dtype=torch.uint8, device=dev),
            scale=torch.ones(out_features, dtype=torch.float32, device=dev),
            row_offsets=torch.zeros(out_features + 1, dtype=torch.int32, device=dev),
            output=torch.zeros((rows, out_features), dtype=torch.bfloat16, device=dev),
            block_size=block_size,
        )

    # 1. make_cached_plan_runner rejects wrong-stage plans loudly when expected_plan is set.
    wrong_be = SimpleNamespace(
        plan_prepared=lambda _inp: SimpleNamespace(name="gemm", launch=lambda *_a: None)
    )
    dummy_fix = _tiny_fixture(cpu, rows=4, out_features=64, in_features=256, block_size=256)
    dummy_inp = nv_linear_stages.nv_backend.LinearPlanInputs(
        target=sm120, rows=4, out_features=64, in_features=256, block_size=256, num_sms=170
    )
    runner = trellis_harness.make_cached_plan_runner(
        lambda _cfg: wrong_be,
        dummy_fix,  # type: ignore[arg-type]
        dummy_inp,
        label="test",
        expected_plan="gemv",
    )
    with pytest.raises(RuntimeError, match="expected plan 'gemv', got 'gemm'"):
        runner(None)

    # 2. Low saved thresholds (gemv_max_rows=1, gemm_max_rows=128) must not hijack GEMV/GEMM tuning.
    low_nv = replace(
        nv_linear_stages.nv_tuning.ARCH_TUNINGS["sm120"],
        gemv_max_rows=DispatchThreshold(limit=1),
        gemm_max_rows=DispatchThreshold(limit=128),
    )
    low_amd = replace(
        amd_linear_stages.amd_tuning.ARCH_TUNINGS["gfx1201"],
        gemv_max_rows=DispatchThreshold(limit=1),
        gemm_max_rows=DispatchThreshold(limit=128),
    )
    seen: list[tuple[str, str | None, str]] = []

    def _inspect_runner(
        make_be: Any,
        _fix: Any,
        inp: Any,
        *,
        label: str,
        expected_plan: str | None = None,
        **_kw: object,
    ) -> Any:
        def _call(cfg: WarpTileConfig) -> torch.Tensor:
            plan = make_be(cfg).plan_prepared(inp)
            assert plan is not None, (label, cfg, inp)
            assert expected_plan is not None, label
            assert plan.name == expected_plan, (label, expected_plan, plan.name, inp.rows)
            seen.append((label, expected_plan, plan.name))
            return torch.zeros(1)

        return _call

    for mod, low_arch, sms in ((nv_linear_stages, low_nv, 170), (amd_linear_stages, low_amd, 32)):
        monkeypatch.setattr(mod, "resolve_prod_tuning", lambda _r, _t, a=low_arch: a)
        monkeypatch.setattr(mod, "device_multiprocessor_count", lambda _dev, n=sms: n)
        monkeypatch.setattr(mod, "make_prepared_fixture", _tiny_fixture)
        monkeypatch.setattr(
            mod, "ColdWeightRing", lambda *_a, **_kw: SimpleNamespace(views=lambda *_a, **_kw: ())
        )
        monkeypatch.setattr(mod, "make_cached_plan_runner", _inspect_runner)

    nv_gemv_cfg = low_nv.gemv.entries[(256,)]
    for run in nv_linear_stages.GEMV.prepare(cpu, sm120).runners((256,)):
        run(nv_gemv_cfg)
    nv_gemm_cfg = low_nv.gemm.tiles[-1].config  # block_m=256 > saved gemm_max_rows=128
    for run in nv_linear_stages.GEMM.prepare(cpu, sm120).runners((256, 64)):
        run(nv_gemm_cfg)

    amd_gemv_h = amd_linear_stages.GEMV.prepare(cpu, gfx1201)
    for key, cfg in low_amd.gemv.entries.items():
        for run in amd_gemv_h.runners(key):
            run(cfg)
    amd_lds_h = amd_linear_stages.GEMV_LDS.prepare(cpu, gfx1201)
    for run in amd_lds_h.runners("gemv_lds"):
        run(low_amd.gemv_lds)
    amd_gemm_cfg = low_amd.gemm.tiles[-1].config  # block_m=512 > saved gemm_max_rows=128
    for run in amd_linear_stages.GEMM.prepare(cpu, gfx1201).runners((512, 128)):
        run(amd_gemm_cfg)

    assert {lbl for lbl, _, _ in seen} == {
        "NVIDIA GEMV",
        "NVIDIA GEMM",
        "AMD GEMV",
        "AMD GEMV LDS",
        "AMD GEMM",
    }

"""CPU unit tests for ConvRot INT8 and Trellis linear Model C autotune plugins."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import GFX1201_INT8_ACCUMULATOR_SEED, AcceleratorTarget
from scripts.autotune import engine
from scripts.autotune.convrot_int8_linear import amd as amd_int8_stages
from scripts.autotune.convrot_int8_linear import nvidia as nv_int8_stages
from scripts.autotune.trellis_linear import amd as amd_linear_stages
from scripts.autotune.trellis_linear import nvidia as nv_linear_stages

from ._helpers import assert_stage_roundtrip, make_fake_triton_spills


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

    # Declarative NVIDIA GEMV rules scale cleanly with live SM count via max_n_per_sm.
    sm120_arch = nv_linear_stages.nv_tuning.ARCH_TUNINGS["sm120"]
    cfg_170 = nv_linear_stages.nv_tuning.match_gemv_config(
        sm120_arch, block_size=256, rows=1, out_features=1024, num_sms=170
    )
    cfg_32 = nv_linear_stages.nv_tuning.match_gemv_config(
        sm120_arch, block_size=256, rows=1, out_features=1024, num_sms=32
    )
    assert cfg_170 != cfg_32
    assert cfg_170.warps_k > 1
    assert cfg_32.warps_k == 1


def test_amd_gemm_exact_wave_runner_and_spill_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD GEMM runs exact-wave 4.5-bpw unsplit N and probes all spill specializations."""
    seen_fixtures: list[tuple[int, int, float]] = []

    def _fake_fixture(
        dev: torch.device,
        *,
        rows: int,
        out_features: int,
        in_features: int,
        block_size: int,
        code_bits: float = 4.0,
        **_kwargs: object,
    ) -> SimpleNamespace:
        seen_fixtures.append((rows, out_features, code_bits))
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
        tile = amd_linear_stages.amd_tuning.AmdGemmTileConfig(64, 64, 4, 8, num_stages=2)
        plan = make_be(tile).plan_prepared(inp)
        assert plan.kernel is not None
        seen_specs.append(plan.kernel.config)
        return lambda _cfg: torch.zeros(1)

    monkeypatch.setattr(amd_linear_stages, "device_sm_count", lambda _dev: 32)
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
    assert seen_fixtures == [(64, 4 * 128 * 32, 4.5)]
    assert len(seen_specs) == 1
    assert (seen_specs[0].block_m, seen_specs[0].block_n, seen_specs[0].split_k) == (64, 64, 1)

    assert h_1201.spills is not None
    small_tile = amd_linear_stages.amd_tuning.AmdGemmTileConfig(32, 32, 2, 4, num_stages=2)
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
    h_1201.spills((512, 128), amd_linear_stages.amd_tuning.AmdGemmTileConfig(512, 128, 8, 32))
    assert (
        len(launched),
        {bk for bk, _, _, _, _ in launched},
        {sk for _, sk, _, _, _ in launched},
    ) == (24, {64}, {1})

    launched.clear()
    h_1200 = amd_linear_stages.GEMM.prepare(cpu, AcceleratorTarget("hip", "gfx1200"))
    assert h_1200.spills is not None
    h_1200.spills((64, 64), amd_linear_stages.amd_tuning.AmdGemmTileConfig(64, 64, 2, 4))
    assert (
        len(launched),
        {sk for _, sk, _, _, _ in launched},
        {seed for _, _, seed, _, _ in launched},
        [sgpr for _, sgpr, _ in probed],
    ) == (12, {1}, {0}, [True, True, True])


def test_amd_trellis_gemm_tile_palette_roundtrip() -> None:
    """Verify AMD Trellis GEMM single-stage tile palette + cta_cost normalization."""
    amd_t = amd_linear_stages.amd_tuning
    prod_cfg = amd_linear_stages.GEMM.prod_cfg
    assert prod_cfg is not None
    assert amd_linear_stages.GEMM.build_patch is not None
    sample_ms = (1.0, 1.02, 1.26, 1.20, 1.70, 1.57, 2.42, 4.515)
    expected_costs = (1.0, 0.51, 0.63, 1.20, 0.85, 1.57, 2.42, 9.03)
    for arch_name in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget("hip", arch_name)
        base = amd_t.ARCH_TUNINGS[arch_name]
        results = tuple(
            engine.ShapeResult(sh, prod_cfg(base, sh), ms, 0, prod_cfg(base, sh), ms, 1)
            for sh, ms in zip(amd_linear_stages.GEMM.resolve_shapes(target), sample_ms, strict=True)
        )
        patch = engine.build_stage_patch(
            amd_linear_stages.GEMM,
            engine.StageReport(amd_linear_stages.GEMM.stage_id, results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(amd_linear_stages.GEMM, target, patch)
        assert patch == {
            "tiles": tuple(
                engine.replace(t, cta_cost=cost)
                for t, cost in zip(base.gemm.tiles, expected_costs, strict=True)
            )
        }


def test_convrot_int8_linear_rule_compression() -> None:
    """Verify ConvRot INT8 autotune AMD rule compression."""
    amd_s = amd_int8_stages.amd_tuning.AmdGemmConfig(16, 64, 256, 4, 2, 0)
    amd_wide = amd_int8_stages.amd_tuning.AmdGemmConfig(128, 128, 128, 8, 2, 8)
    amd_base = amd_int8_stages.amd_tuning.AmdGemmConfig(128, 256, 64, 8, 2, 8)
    amd_report = engine.StageReport(
        name="convrot_int8_linear.gemm",
        results=(
            engine.ShapeResult((16, False), amd_s, 1.0, 0, amd_s, 1.0, 1),
            engine.ShapeResult((128, False), amd_base, 1.0, 0, amd_base, 1.0, 1),
            engine.ShapeResult((1024, False), amd_base, 1.0, 0, amd_base, 1.0, 1),
            engine.ShapeResult((1024, True), amd_wide, 1.0, 0, amd_wide, 1.0, 1),
        ),
        prep_s=0.0,
        coarse_s=0.0,
        fine_s=0.0,
    )
    amd_rules = amd_int8_stages.build_amd_gemm_rules(amd_report)
    assert amd_rules == (
        amd_int8_stages.amd_tuning.AmdGemmRule(max_rows=16, cfg=amd_s),
        amd_int8_stages.amd_tuning.AmdGemmRule(wide_k_8192=True, cfg=amd_wide),
        amd_int8_stages.amd_tuning.AmdGemmRule(cfg=amd_base),
    )


def test_amd_gemv_rule_builder_preserves_all_winners_without_shadowing() -> None:
    """Verify build_amd_gemv_rules round-trips every tier cleanly without shadowing."""
    amd_tuning = amd_linear_stages.amd_tuning
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    # 1. Prepared GEMV: distinct winners across (bs, rows, n_per_sm, max_k) must not shadow each
    #    other, deep-K M=1..4 LDS rules cover multi-proj K>4096 (allow_splitk=False), and
    #    matching wave tiers collapse to catch-all.
    def _pick_gemv(
        _base: object, shape: tuple[int, int, int | None, int | None]
    ) -> amd_tuning.AmdGemvConfig:
        bs, rows, n_tier, max_k = shape
        if bs == 256 and rows <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS:
            if max_k == 4096:
                return {
                    1: amd_tuning.AmdGemvLdsConfig(num_warps=16, rows_per_warp=1),
                    2: amd_tuning.AmdGemvLdsConfig(num_warps=16, rows_per_warp=2),
                    4: amd_tuning.AmdGemvLdsConfig(num_warps=4, rows_per_warp=1),
                    6: amd_tuning.AmdGemvLdsConfig(num_warps=8, rows_per_warp=1),
                    8: amd_tuning.AmdGemvLdsConfig(num_warps=8, rows_per_warp=2),
                }[rows]
            fixed_cfgs: dict[tuple[int, int | None, int | None], amd_tuning.AmdGemvConfig] = {
                (1, None, 2048): amd_tuning.AmdGemvLdsConfig(num_warps=8, rows_per_warp=2),
                (6, None, None): amd_tuning.AmdGemvWaveConfig(unroll_k=4, max_split_k=1),
                (8, None, None): amd_tuning.AmdGemvWaveConfig(unroll_k=1, max_split_k=1),
                (4, None, None): amd_tuning.AmdGemvLdsConfig(num_warps=16, rows_per_warp=2),
            }
            if (rows, n_tier, max_k) in fixed_cfgs:
                return fixed_cfgs[(rows, n_tier, max_k)]
            warps_k = (
                {8: 16, 192: 8}.get(n_tier, 4)
                if (rows == 1 and max_k is None)
                else (16 if rows == 8 else 8)
            )
            return amd_tuning.AmdGemvSplitkConfig(warps_k=warps_k)
        return amd_tuning.AmdGemvWaveConfig(
            unroll_k=4 if bs == 128 else 2, max_split_k=8 if n_tier == 4 else 1
        )

    rebuilt_arch, built_gemv = assert_stage_roundtrip(amd_linear_stages.GEMV, gfx1201, _pick_gemv)
    assert len(built_gemv) == 19
    # Ultra-deep tiny-N bs=256 (K=65536) hits generalized Split-K; bs=64 hits wave Split-K.
    tiny_deep_mw = amd_tuning.match_gemv_config(
        rebuilt_arch,
        block_size=256,
        rows=4,
        out_features=65,
        in_features=65536,
        num_sms=32,
    )
    assert tiny_deep_mw == amd_tuning.AmdGemvSplitkConfig(warps_k=8)
    tiny_deep_wave = amd_tuning.match_gemv_config(
        rebuilt_arch,
        block_size=64,
        rows=1,
        out_features=65,
        in_features=32768,
        num_sms=32,
    )
    assert tiny_deep_wave == amd_tuning.AmdGemvWaveConfig(unroll_k=2, max_split_k=8)
    # Multi-projection M=1 deep-K (allow_splitk=False, bpr=32) resolves to LDS without a hack rule.
    multi_deep = amd_tuning.match_gemv_config(
        rebuilt_arch,
        block_size=256,
        rows=1,
        out_features=4096,
        in_features=8192,
        num_sms=32,
        allow_splitk=False,
    )
    assert isinstance(multi_deep, amd_tuning.AmdGemvLdsConfig)

    # 1b. Uniform bs=128 wave winners must not be shadowed by a narrower bs=None (bs=64) rule.
    def _pick_uniform_bs128(
        _base: object, shape: tuple[int, int, int | None, int | None]
    ) -> amd_tuning.AmdGemvConfig:
        bs, rows, n_tier, _ = shape
        if bs == 256 and rows <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS:
            return amd_tuning.AmdGemvSplitkConfig(warps_k=8)
        if bs == 128:
            return amd_tuning.AmdGemvWaveConfig(unroll_k=4, max_split_k=1)
        return amd_tuning.AmdGemvWaveConfig(unroll_k=2, max_split_k=8 if n_tier == 4 else 1)

    assert_stage_roundtrip(amd_linear_stages.GEMV, gfx1201, _pick_uniform_bs128)

    # 1c. Committed gfx1201 gemv.rules is already minimal (fixed-point under build_amd_gemv_rules).
    gemv_prod_cfg = amd_linear_stages.GEMV.prod_cfg
    assert gemv_prod_cfg is not None
    _, built_prod = assert_stage_roundtrip(amd_linear_stages.GEMV, gfx1201, gemv_prod_cfg)
    assert built_prod == amd_tuning.ARCH_TUNINGS["gfx1201"].gemv.rules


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
    """Verify NVIDIA ConvRot INT8 GEMM single-stage tile palette + cta_cost normalization."""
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
        patch = engine.build_stage_patch(
            nv_int8_stages.GEMM,
            engine.StageReport(nv_int8_stages.GEMM.stage_id, results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_int8_stages.GEMM, target, patch)
        assert patch == {
            "tiles": tuple(
                engine.replace(t, cta_cost=cost)
                for t, cost in zip(base.gemm.tiles, expected_costs, strict=True)
            )
        }


def test_nvidia_convrot_int8_gemm_exact_wave_runner_and_spill_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _prepare_nv_gemm runs exact-wave saturated weights and probes all kernel paths."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    cpu = torch.device("cpu")

    launched: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
    swiglu_launched: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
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

    def _fake_swiglu_launch(_self, operands, *, execution_plan, target):
        del target
        swiglu_launched.append(
            (
                execution_plan.gemm_kernel,
                tuple(operands.input_qdata.shape),
                tuple(operands.weight_qdata.shape),
            )
        )
        return True

    monkeypatch.setattr(
        nv_int8_stages.nv_backend.NvidiaBackend, "launch_prepared_linear", _fake_launch
    )
    monkeypatch.setattr(
        nv_int8_stages.nv_backend.NvidiaBackend,
        "try_launch_prepared_swiglu",
        _fake_swiglu_launch,
    )
    monkeypatch.setattr(nv_int8_stages, "device_sm_count", lambda _dev: 32)

    h120 = nv_int8_stages.GEMM.prepare(cpu, sm120)
    assert h120.spills is not None
    # Runner executes the exact-wave (512 x 256*num_sms x 2048) matrix.
    tr_cfg = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm120"].gemm.tiles[0]
    tma_cfg = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm120"].gemm.tiles[-1]
    launched.clear()
    h120.runners(("triton", 16, 32))[0](tr_cfg)
    assert launched
    assert all(k == "triton" and x == (512, 2048) and w == (8192, 2048) for k, x, w in launched)

    # Spill probes cover Triton aligned/tail + Split-K + fused SwiGLU and TMA.
    launched.clear()
    swiglu_launched.clear()
    assert h120.spills(("triton", 16, 32), tr_cfg) == 0
    assert any(x == (1, 16384) for _, x, _ in launched)
    assert swiglu_launched
    assert all(k == "triton" for k, _, _ in swiglu_launched)
    launched.clear()
    swiglu_launched.clear()
    assert h120.spills(("gluon_tma", 128, 256), tma_cfg) == 0
    assert launched
    assert all(k == "gluon_tma" for k, _, _ in launched)
    assert swiglu_launched
    assert all(k == "gluon_tma" for k, _, _ in swiglu_launched)

    # SM89 wide tile probes gluon_async_copy.
    h89 = nv_int8_stages.GEMM.prepare(cpu, sm89)
    assert h89.spills is not None
    async_cfg = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm89"].gemm.tiles[-1]
    launched.clear()
    swiglu_launched.clear()
    assert h89.spills(("gluon_async_copy", 128, 256), async_cfg) == 0
    assert launched
    assert all(k == "gluon_async_copy" for k, _, _ in launched)
    assert swiglu_launched
    assert all(k == "gluon_async_copy" for k, _, _ in swiglu_launched)


def test_nvidia_int8_gemv_spill_probe_and_multi_gemm_gemv_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GEMV spill probes launch dp4a directly and multi_gemm disables GEMV interception."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    cpu = torch.device("cpu")

    # 1. GEMV spill probes must launch int8_dp4a_gemv_nvidia_kernel even for max_rows=1 candidates.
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

    gemv_harness = nv_int8_stages.GEMV.prepare(cpu, sm80)
    assert gemv_harness.spills is not None
    disabled_cfg = nv_int8_stages.nv_tuning.NvidiaGemvTuning(
        max_rows=0, min_out_features=2048, min_weight_bytes=8 * 1024 * 1024
    )
    assert gemv_harness.spills("gemv", disabled_cfg) == 0
    assert gemv_launches == []

    strict_cfg = nv_int8_stages.nv_tuning.NvidiaGemvTuning(
        max_rows=1, min_out_features=4096, min_weight_bytes=16 * 1024 * 1024
    )
    assert gemv_harness.spills("gemv", strict_cfg) == 0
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


def test_nvidia_trellis_gemv_rules_lossless_roundtrip_and_pruning() -> None:
    """Verify NVIDIA Trellis GEMV builder round-trips losslessly and collapses default bs."""
    nv_t = nv_linear_stages.nv_tuning
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm80 = AcceleratorTarget("cuda", "sm80")

    # 1. Arbitrary distinct winners across (bs, rows, n_per_sm) round-trip with zero shadowing.
    def _pick_distinct(_base: object, shape: tuple[int, int, int | None]) -> Any:
        bs, rows, n_tier = shape
        if n_tier is not None:
            wk = 2 if bs == 256 else (4 if bs == 128 else 8)
            rpw = 2 if rows > 1 else 1
            return nv_t.NvidiaGemvConfig(warps_n=1, rows_per_warp=rpw, warps_k=wk)
        wn = 2 if bs == 256 else (4 if bs == 128 else 1)
        rpw = 1 if rows == 1 else (2 if rows == 2 else 4)
        return nv_t.NvidiaGemvConfig(warps_n=wn, rows_per_warp=rpw, warps_k=1)

    assert_stage_roundtrip(nv_linear_stages.GEMV, sm120, _pick_distinct)

    # 2. Uniform bs=128 must not be shadowed when default bs=64 splits on rows.
    def _pick_uniform_bs128(_base: object, shape: tuple[int, int, int | None]) -> Any:
        bs, rows, n_tier = shape
        if n_tier is not None:
            return nv_t.NvidiaGemvConfig(warps_n=1, rows_per_warp=1, warps_k=4)
        if bs == 128:
            return nv_t.NvidiaGemvConfig(warps_n=4, rows_per_warp=2, warps_k=1)
        return nv_t.NvidiaGemvConfig(warps_n=2, rows_per_warp=1 if rows == 1 else 4, warps_k=1)

    assert_stage_roundtrip(nv_linear_stages.GEMV, sm120, _pick_uniform_bs128)

    # 3. Uniform winners across all shapes collapse to a single unconditional catch-all rule.
    c_uni = nv_t.NvidiaGemvConfig(warps_n=2, rows_per_warp=2, warps_k=1)
    _, uni_rules = assert_stage_roundtrip(nv_linear_stages.GEMV, sm120, lambda _b, _s: c_uni)
    assert uni_rules == (nv_t.NvidiaGemvRule(cfg=c_uni),)

    # 4. Production sm80 and sm120 tables round-trip identically across all (bs, rows, N, SMs).
    prod_cfg = nv_linear_stages.GEMV.prod_cfg
    assert prod_cfg is not None
    for target, expected_max_len in ((sm80, 8), (sm120, 42)):
        base = nv_t.ARCH_TUNINGS[target.architecture]
        rebuilt, built_rules = assert_stage_roundtrip(nv_linear_stages.GEMV, target, prod_cfg)
        assert len(built_rules) <= expected_max_len
        assert built_rules[-1].block_size is None
        for bs in (64, 128, 256):
            for rows in (1, 2, 3, 4, 8):
                for out_f in (256, 1024, 2048, 4096, 8192):
                    for num_sms in (32, 80, 108, 170):
                        assert nv_t.match_gemv_config(
                            rebuilt, block_size=bs, rows=rows, out_features=out_f, num_sms=num_sms
                        ) == nv_t.match_gemv_config(
                            base, block_size=bs, rows=rows, out_features=out_f, num_sms=num_sms
                        )


def test_nvidia_trellis_gemm_tile_palette_roundtrip() -> None:
    """Verify NVIDIA Trellis GEMM single-stage tile palette + cta_cost normalization."""
    nv_t = nv_linear_stages.nv_tuning
    prod_cfg = nv_linear_stages.GEMM.prod_cfg
    assert prod_cfg is not None
    assert nv_linear_stages.GEMM.build_patch is not None
    sample_ms = (1.0, 1.22, 1.12, 1.505, 2.125, 3.555)
    expected_costs = (1.0, 1.22, 2.24, 3.01, 4.25, 7.11)
    for arch_name in ("sm80", "sm89", "sm120"):
        target = AcceleratorTarget("cuda", arch_name)
        base = nv_t.ARCH_TUNINGS[arch_name]
        results = tuple(
            engine.ShapeResult(sh, prod_cfg(base, sh), ms, 0, prod_cfg(base, sh), ms, 1)
            for sh, ms in zip(nv_linear_stages.GEMM.resolve_shapes(target), sample_ms, strict=True)
        )
        patch = engine.build_stage_patch(
            nv_linear_stages.GEMM,
            engine.StageReport(nv_linear_stages.GEMM.stage_id, results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_linear_stages.GEMM, target, patch)
        assert patch == {
            "tiles": tuple(
                engine.replace(t, cta_cost=cost)
                for t, cost in zip(base.gemm.tiles, expected_costs, strict=True)
            )
        }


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

    def _fake_runner(make_be: Any, _fix: Any, inp: Any, **_kwargs: object) -> Any:
        tile = nv_linear_stages.nv_tuning.NvidiaGemmTileConfig(32, 64, 2, 4)
        plan = make_be(tile).plan_prepared(inp)
        assert plan.kernel is not None
        seen_specs.append(plan.kernel.config)
        return lambda _cfg: torch.zeros(1)

    monkeypatch.setattr(nv_linear_stages, "device_sm_count", lambda _dev: 170)
    monkeypatch.setattr(nv_linear_stages, "make_prepared_fixture", _fake_fixture)
    monkeypatch.setattr(nv_linear_stages.nv_launch, "launch_gemm", _fake_launch_gemm)
    monkeypatch.setattr(
        nv_linear_stages,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda *_a, **_kw: ()),
    )
    monkeypatch.setattr(nv_linear_stages, "make_cached_plan_runner", _fake_runner)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=False, log=probed),
    )

    sm120 = AcceleratorTarget("cuda", "sm120")
    harness = nv_linear_stages.GEMM.prepare(torch.device("cpu"), sm120)
    seen_out_features.clear()
    harness.runners((32, 64))
    assert seen_out_features == [4 * 64 * 170]
    assert len(seen_specs) == 1
    assert (seen_specs[0].block_m, seen_specs[0].block_n, seen_specs[0].split_k) == (32, 64, 1)

    assert harness.spills is not None
    unsplit_cfg = nv_linear_stages.nv_tuning.NvidiaGemmTileConfig(256, 64, 4, 4)
    harness.spills((256, 64), unsplit_cfg)
    assert len(launched) == 12  # 3 block_sizes x 1 split_k x 2 row_offsets x 2 bias
    assert {(bk, sk, mr) for bk, sk, mr, _, _ in launched} == {
        (128, 1, 128),
        (128, 1, None),
        (64, 1, None),
    }
    assert {(has_roff, has_bias) for _, _, _, has_roff, has_bias in launched} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }

    launched.clear()
    splitk_cfg = nv_linear_stages.nv_tuning.NvidiaGemmTileConfig(32, 32, 2, 4)
    harness.spills((32, 32), splitk_cfg)
    assert len(launched) == 24  # 3 block_sizes x 2 split_ks x 2 row_offsets x 2 bias
    assert {sk for _, sk, _, _, _ in launched} == {1, 2}
    assert [sgpr for _, sgpr, _ in probed] == [False, False]

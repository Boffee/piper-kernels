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


def test_amd_gemm_spill_probes_cover_specializations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD GEMM spill callback probes block_size, split_k, and gfx1201 accumulator_seed."""

    def _fake_fixture(_dev: torch.device, *, block_size: int, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            input_qdata=None,
            input_scale=None,
            bitstreams=None,
            block_scales=None,
            scale=None,
            row_offsets=None,
            output=None,
            block_size=block_size,
        )

    launched_specs: list[tuple[int, int, int]] = []

    def _fake_launch_gemm(*_args: object, spec: object, **_kwargs: object) -> None:
        launched_specs.append((spec.block_k, spec.split_k, spec.accumulator_seed))  # type: ignore[attr-defined]

    probed: list[tuple[str, bool, int]] = []
    monkeypatch.setattr(amd_linear_stages, "device_sm_count", lambda _dev: 32)
    monkeypatch.setattr(amd_linear_stages, "make_prepared_fixture", _fake_fixture)
    monkeypatch.setattr(amd_linear_stages.amd_launch, "launch_gemm", _fake_launch_gemm)
    monkeypatch.setattr(
        engine,
        "triton_spills",
        make_fake_triton_spills(expected_include_amd_sgpr=True, log=probed),
    )

    sample_tile = amd_linear_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].gemm.rules[0].cfg
    cpu = torch.device("cpu")
    h_1201 = amd_linear_stages.GEMM.prepare(cpu, AcceleratorTarget("hip", "gfx1201"))
    assert h_1201.spills is not None
    h_1201.spills((16, "div128"), sample_tile)
    assert {sk for _, sk, _ in launched_specs} == {1, 2}
    assert {seed for _, _, seed in launched_specs} == {0, GFX1201_INT8_ACCUMULATOR_SEED}
    assert len(launched_specs) == 8  # 2 block_sizes (256, 128) x 2 split_ks x 2 seeds

    launched_specs.clear()
    h_1200 = amd_linear_stages.GEMM.prepare(cpu, AcceleratorTarget("hip", "gfx1200"))
    assert h_1200.spills is not None
    h_1200.spills((64, "catchall"), sample_tile)
    assert {sk for _, sk, _ in launched_specs} == {1}
    assert {seed for _, _, seed in launched_specs} == {0}
    assert len(launched_specs) == 2  # 2 block_sizes (256, 64) x 1 split_k x 1 seed
    assert [sgpr for _, sgpr, _ in probed] == [True, True]


def test_convrot_int8_linear_rule_compression() -> None:
    """Verify ConvRot INT8 autotune 2-D NVIDIA smoothing and AMD rule compression."""
    nv_small = nv_int8_stages.nv_tuning.NvidiaGemmConfig(
        "triton", 32, 64, 128, 8, 4, 0, True, False
    )
    nv_med = nv_int8_stages.nv_tuning.NvidiaGemmConfig("triton", 64, 64, 128, 4, 3, 0, True, False)
    nv_tma = nv_int8_stages.nv_tuning.NvidiaGemmConfig(
        "gluon_tma", 128, 256, 64, 8, 3, 16, False, True
    )
    nv_report = engine.StageReport(
        name="convrot_int8_linear.gemm",
        results=(
            engine.ShapeResult((16, 64), nv_small, 1.0, 0, nv_small, 1.0, 1),
            engine.ShapeResult((1024, 64), nv_med, 1.0, 0, nv_med, 1.0, 1),
            # Tier 4096 matches catch-all None identically -> deduplicated automatically.
            engine.ShapeResult((16, 4096), nv_small, 1.0, 0, nv_small, 1.0, 1),
            engine.ShapeResult((1024, 4096), nv_tma, 1.0, 0, nv_tma, 1.0, 1),
            engine.ShapeResult((16, None), nv_small, 1.0, 0, nv_small, 1.0, 1),
            engine.ShapeResult((1024, None), nv_tma, 1.0, 0, nv_tma, 1.0, 1),
        ),
        prep_s=0.0,
        coarse_s=0.0,
        fine_s=0.0,
    )
    nv_rules = nv_int8_stages.build_nvidia_gemm_rules(nv_report)
    assert nv_rules == (
        nv_int8_stages.nv_tuning.NvidiaGemmRule(max_rows=16, max_out_features=64, cfg=nv_small),
        nv_int8_stages.nv_tuning.NvidiaGemmRule(max_rows=None, max_out_features=64, cfg=nv_med),
        nv_int8_stages.nv_tuning.NvidiaGemmRule(max_rows=16, max_out_features=None, cfg=nv_small),
        nv_int8_stages.nv_tuning.NvidiaGemmRule(cfg=nv_tma),
    )

    # Smoothing repairs isolated non-monotonic block_m dips, Gluon wave cliffs, and A->B->A ties.
    nv_triton_128 = nv_int8_stages.nv_tuning.NvidiaGemmConfig(
        "triton", 128, 128, 64, 4, 3, 0, True, False
    )
    nv_tma_g0 = nv_int8_stages.nv_tuning.NvidiaGemmConfig(
        "gluon_tma", 128, 256, 64, 8, 3, 0, False, True
    )
    noisy_report = engine.StageReport(
        name="convrot_int8_linear.gemm",
        results=(
            engine.ShapeResult((64, 4096), nv_small, 1.0, 0, nv_small, 1.0, 1),
            engine.ShapeResult((128, 4096), nv_med, 1.0, 0, nv_med, 1.0, 1),
            engine.ShapeResult((256, 4096), nv_small, 1.0, 0, nv_small, 1.0, 1),
            engine.ShapeResult((512, 4096), nv_med, 1.0, 0, nv_med, 1.0, 1),
            engine.ShapeResult((1024, 4096), nv_tma, 1.0, 0, nv_tma, 1.0, 1),
            engine.ShapeResult((2048, 4096), nv_tma_g0, 1.0, 0, nv_tma_g0, 1.0, 1),
            engine.ShapeResult((4096, 4096), nv_triton_128, 1.0, 0, nv_triton_128, 1.0, 1),
            engine.ShapeResult((8192, 4096), nv_tma, 1.0, 0, nv_tma, 1.0, 1),
        ),
        prep_s=0.0,
        coarse_s=0.0,
        fine_s=0.0,
    )
    smoothed = nv_int8_stages.build_nvidia_gemm_rules(noisy_report)
    assert smoothed == (
        nv_int8_stages.nv_tuning.NvidiaGemmRule(max_rows=64, max_out_features=4096, cfg=nv_small),
        nv_int8_stages.nv_tuning.NvidiaGemmRule(max_rows=512, max_out_features=4096, cfg=nv_med),
        nv_int8_stages.nv_tuning.NvidiaGemmRule(cfg=nv_tma),
    )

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


def test_convrot_int8_sm8x_tier_smoothing_caps_distinct_configs() -> None:
    """Verify SM8x dynamic-M smoothing caps configs, preserves steady, and tunes N<=128."""
    sm89 = AcceleratorTarget("cuda", "sm89")
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89_desc = engine.describe_stage_space(nv_int8_stages.GEMM, sm89)
    assert "Production coverage: 44/44" in sm89_desc
    assert "NvidiaGemmConfig[gluon_tma] (active on 0/44 shapes)" in sm89_desc
    assert {n for _, n in nv_int8_stages.GEMM.resolve_shapes(sm89)} == {128, 1024, 4096, None}
    assert {n for _, n in nv_int8_stages.GEMM.resolve_shapes(sm120)} == {64, 1024, 4096, None}

    cfg_cls = nv_int8_stages.nv_tuning.NvidiaGemmConfig
    c_16_a = cfg_cls("triton", 16, 64, 128, 4, 4, 0, False, True)
    c_16_b = cfg_cls("triton", 16, 32, 128, 4, 4, 0, False, True)
    c_32 = cfg_cls("triton", 32, 32, 128, 2, 3, 0, False, True)
    c_64_a = cfg_cls("triton", 64, 64, 128, 4, 4, 0, False, True)
    c_64_b = cfg_cls("triton", 64, 128, 128, 4, 3, 0, False, True)
    c_128_triton = cfg_cls("triton", 128, 64, 128, 4, 3, 16, False, True)
    c_gluon_256 = cfg_cls("gluon_async_copy", 256, 128, 64, 8, 3, 16, False, True)
    c_gluon_128 = cfg_cls("gluon_async_copy", 128, 256, 64, 8, 3, 16, False, True)

    sm89_report = engine.StageReport(
        name="convrot_int8_linear.gemm (cuda:sm89)",
        results=(
            # Narrow tier is directly 128 on non-TMA targets (no remap hack).
            engine.ShapeResult((16, 128), c_16_a, 1.0, 0, c_16_a, 1.0, 1),
            engine.ShapeResult((8192, 128), c_128_triton, 1.0, 0, c_128_triton, 1.0, 1),
            # Tier 4096: steady cfgs[-1] (bm=128, group_m=16) is preserved over M=2048 bm=256,
            # and row-weighted capping drops low-work bm=32 rather than demoting M=512..1024.
            engine.ShapeResult((16, 4096), c_16_b, 1.0, 0, c_16_a, 1.0, 1),
            engine.ShapeResult((32, 4096), c_16_b, 1.0, 0, c_16_a, 1.0, 1),
            engine.ShapeResult((64, 4096), c_32, 1.0, 0, c_64_a, 1.0, 1),
            engine.ShapeResult((128, 4096), c_32, 1.0, 0, c_64_a, 1.0, 1),
            engine.ShapeResult((256, 4096), c_64_a, 1.0, 0, c_64_a, 1.0, 1),
            engine.ShapeResult((512, 4096), c_128_triton, 1.0, 0, c_gluon_128, 1.0, 1),
            engine.ShapeResult((1024, 4096), c_128_triton, 1.0, 0, c_gluon_128, 1.0, 1),
            engine.ShapeResult((2048, 4096), c_gluon_256, 1.0, 0, c_gluon_128, 1.0, 1),
            engine.ShapeResult((8192, 4096), c_gluon_128, 1.0, 0, c_gluon_128, 1.0, 1),
            # Catch-all tier caps same-block_m sub-variants deterministically.
            engine.ShapeResult((16, None), c_16_a, 1.0, 0, c_16_a, 1.0, 1),
            engine.ShapeResult((32, None), c_16_b, 1.0, 0, c_16_a, 1.0, 1),
            engine.ShapeResult((64, None), c_64_a, 1.0, 0, c_64_a, 1.0, 1),
            engine.ShapeResult((128, None), c_64_b, 1.0, 0, c_64_a, 1.0, 1),
            engine.ShapeResult((256, None), c_64_a, 1.0, 0, c_64_a, 1.0, 1),
            engine.ShapeResult((1024, None), c_gluon_128, 1.0, 0, c_gluon_128, 1.0, 1),
            engine.ShapeResult((8192, None), c_gluon_128, 1.0, 0, c_gluon_128, 1.0, 1),
        ),
        prep_s=0.0,
        coarse_s=0.0,
        fine_s=0.0,
    )
    rules = nv_int8_stages.build_nvidia_gemm_rules(sm89_report)
    narrow_rules = [r for r in rules if r.max_out_features == 128]
    assert len(narrow_rules) == 2
    assert narrow_rules[-1].cfg == c_128_triton

    tier_4096 = [r for r in rules if r.max_out_features == 4096]
    assert len(tier_4096) <= 3
    assert [r.cfg.block_m for r in tier_4096] == sorted(r.cfg.block_m for r in tier_4096)
    assert tier_4096[-1].cfg == c_gluon_128
    assert all(r.cfg != c_32 for r in tier_4096)

    catch_all = [r for r in rules if r.max_out_features is None]
    assert len({r.cfg for r in catch_all}) <= 3
    assert [r.cfg.block_m for r in catch_all] == sorted(r.cfg.block_m for r in catch_all)
    assert catch_all[0].cfg == c_16_a
    assert catch_all[-1].cfg == c_gluon_128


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

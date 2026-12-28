"""Pure-CPU unit tests for the L0 closed-vocabulary tuning package ``piper_kernels._tuning``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels._tuning import (
    WAVE_COST_SCALE,
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TuningSchema,
    WarpTileConfig,
    WarpTileSpec,
    WaveSchedule,
    WaveScheduleSpec,
    WaveTile,
    analytical_wave_cost,
    clamp_pow2_block_size,
    format_trait_key,
    parse_trait_key,
    plan_split_k,
    read_raw_tuning_tables,
    row_reduction_num_warps,
    select_paired_tiles,
    select_splitk_tile,
    select_tile,
    serialize_tuning_value,
    splitk_tile_cost,
)


@dataclass(frozen=True, slots=True)
class _DemoArchTuning:
    prep: BlockConfig
    gemm: WaveSchedule[TileConfig]
    gluon: TraitTable[WarpTileConfig]
    pdl_max_tokens: DispatchThreshold


def _demo_schema() -> TuningSchema[_DemoArchTuning]:
    return TuningSchema(
        arch_type=_DemoArchTuning,
        supported_archs=("sm80", "sm120"),
        stages={
            "prep": BlockSpec(
                block_size_values=(16, 32),
                num_warps_values=(2, 4),
                maxnreg_values=(None, 168),
            ),
            "gemm": WaveScheduleSpec(
                tile=TileSpec(
                    block_m_values=(32, 64, 128),
                    block_n_values=(32, 64, 128),
                    block_k_values=(64,),
                    num_warps_values=(4, 8),
                    num_stages_values=(2, 3),
                )
            ),
            "gluon": TraitTableSpec(
                traits=("head_dim",),
                keys=((64,), (128,)),
                leaf=WarpTileSpec(
                    block_m_values=(64,),
                    block_n_values=(64, 128),
                    block_k_values=(64,),
                    warps_m_values=(4,),
                    warps_n_values=(1,),
                    maxnreg_values=(None, 168),
                ),
            ),
            "pdl_max_tokens": ThresholdSpec(min_limit=0),
        },
    )


def test_trait_table_enforces_closed_compile_time_traits_and_roundtrips() -> None:
    """Reject runtime shape names in TraitTable and verify key formatting/parsing."""
    with pytest.raises(ValueError, match="not allowed compile-time traits"):
        TraitTable(traits=("rows",), entries={(64,): BlockConfig(32, 4)})
    with pytest.raises(ValueError, match="not allowed compile-time traits"):
        TraitTable(traits=("max_m",), entries={(64,): BlockConfig(32, 4)})

    key = format_trait_key(("bits_per_weight", "is_causal", "dtype"), (4, True, "bf16"))
    assert key == "bits_per_weight=4,is_causal=true,dtype=bf16"
    assert parse_trait_key(("bits_per_weight", "is_causal", "dtype"), key) == (4, True, "bf16")
    # Non-ASCII unicode digits (e.g. superscript "²") remain strings rather than crashing int().
    assert parse_trait_key(("epilogue",), "epilogue=²") == ("²",)

    tbl = TraitTable(
        traits=("head_dim",),
        entries={
            (64,): WarpTileConfig(64, 64, 64, 4, 1),
            (128,): WarpTileConfig(64, 128, 64, 4, 1),
        },
    )
    assert tbl.select(head_dim=64).num_warps == 4
    assert tbl.select(head_dim=128).block_n == 128
    with pytest.raises(KeyError, match="head_dim=256"):
        tbl.select(head_dim=256)


def test_wave_schedule_select_tile_measured_and_analytical_priors() -> None:
    """Verify measured wave_cost selection, batched grids, and deterministic roofline priors."""
    small = TileConfig(32, 32, 64, 4, 2)
    large = TileConfig(128, 128, 64, 8, 3)

    assert math.isclose(analytical_wave_cost(small, 32 * 32), 1.0)
    assert math.isclose(analytical_wave_cost(large, 32 * 32), 4.0)

    analytical = WaveSchedule(tiles=(WaveTile(small), WaveTile(large)))
    assert select_tile(analytical, rows=32, cols=32, num_multiprocessors=32) == small
    assert select_tile(analytical, rows=4096, cols=4096, num_multiprocessors=32) == large

    measured = WaveSchedule(tiles=(WaveTile(small, wave_cost=1.0), WaveTile(large, wave_cost=1.5)))
    # Batched grid scales CTA count by batch.
    assert select_tile(measured, rows=64, cols=64, batch=1, num_multiprocessors=32) == small
    assert select_tile(measured, rows=64, cols=64, batch=64, num_multiprocessors=32) == large


def test_select_paired_tiles_k_weighting_shared_and_single_eligible() -> None:
    """Verify L0 select_paired_tiles K-weighting, shared vs asymmetric tiles, and fallback."""
    t16_32 = WarpTileConfig(16, 32, 128, 1, 4)
    t16_64 = WarpTileConfig(16, 64, 128, 1, 4)
    t64_64 = WarpTileConfig(64, 64, 128, 4, 4)
    sched = WaveSchedule(
        tiles=(
            WaveTile(t16_32, wave_cost=1.0, cta_cost=1.0),
            WaveTile(t16_64, wave_cost=1.9, cta_cost=1.9),
            WaveTile(t64_64, wave_cost=3.0, cta_cost=3.0),
        )
    )
    # 1. K-weighting: up_proj prefers bm=16 (1.9 vs 3.0), down_proj prefers bm=64 (12 vs 30.4).
    m_fn = lambda bm: 1024 // bm  # noqa: E731
    bm_up_heavy, u1, d1 = select_paired_tiles(
        sched,
        m_tiles_for_bm=m_fn,
        up_shape=(64, 32768),
        down_shape=(1024, 64),
        num_multiprocessors=64,
        shared_tile=True,
    )
    assert (bm_up_heavy, u1, d1) == (16, t16_64, t16_64)

    bm_dn_heavy, u2, d2 = select_paired_tiles(
        sched,
        m_tiles_for_bm=m_fn,
        up_shape=(64, 64),
        down_shape=(1024, 32768),
        num_multiprocessors=64,
        shared_tile=True,
    )
    assert (bm_dn_heavy, u2, d2) == (64, t64_64, t64_64)

    # 2. shared_tile=False allows distinct block_n per projection while sharing block_m.
    bm_asym, u3, d3 = select_paired_tiles(
        sched,
        m_tiles_for_bm=lambda _bm: 1,
        up_shape=(32, 2048),
        down_shape=(8192, 2048),
        num_multiprocessors=64,
        shared_tile=False,
    )
    assert bm_asym == 16
    assert (u3, d3) == (t16_32, t16_64)

    # 3. Single-eligible pins to fallback_block_m; empty schedule degrades cleanly.
    assert select_paired_tiles(
        sched,
        m_tiles_for_bm=lambda _bm: 1,
        up_shape=(32, 2048),
        down_shape=(8192, 2048),
        num_multiprocessors=64,
        down_eligible=False,
        fallback_block_m=16,
    ) == (16, t16_32, None)
    assert select_paired_tiles(
        WaveSchedule(tiles=()),
        m_tiles_for_bm=lambda _bm: 1,
        up_shape=(64, 64),
        down_shape=(64, 64),
        num_multiprocessors=64,
        fallback_block_m=32,
    ) == (32, None, None)


def test_clamp_pow2_block_size_preserves_occupancy() -> None:
    """Verify 1-D power-of-two block clamping scales smoothly with grid occupancy."""
    assert (
        clamp_pow2_block_size(
            8, items=64, parallel_groups=48, num_multiprocessors=170, target_ctas_per_mp=14
        )
        == 1
    )
    assert (
        clamp_pow2_block_size(
            8, items=400, parallel_groups=48, num_multiprocessors=170, target_ctas_per_mp=14
        )
        == 8
    )


def test_schema_json_inherits_serialization_and_provenance_wave_cost_wall(tmp_path: Path) -> None:
    """Verify TuningSchema inherits deep-merge and rejects hand-guessed wave_cost on manual arch."""
    schema = _demo_schema()
    manual_json = {
        "sm80": {
            "provenance": {"source": "manual"},
            "prep": serialize_tuning_value(BlockConfig(32, 4, maxnreg=168)),
            "gemm": serialize_tuning_value(
                WaveSchedule(tiles=(WaveTile(TileConfig(32, 32, 64, 4, 2)),))
            ),
            "gluon": serialize_tuning_value(
                TraitTable(
                    traits=("head_dim",),
                    entries={
                        (64,): WarpTileConfig(64, 64, 64, 4, 1, maxnreg=168),
                        (128,): WarpTileConfig(64, 128, 64, 4, 1, maxnreg=168),
                    },
                )
            ),
            "pdl_max_tokens": serialize_tuning_value(DispatchThreshold(limit=0)),
        },
        "sm120": {
            "inherits": "sm80",
            "provenance": {
                "source": "manual",
                "gemm": {"source": "autotuned"},
            },
            # Overriding a leaf with default maxnreg=None must replace parent leaf wholesale.
            "prep": serialize_tuning_value(BlockConfig(16, 4, maxnreg=None)),
            "gemm": serialize_tuning_value(
                WaveSchedule(
                    tiles=(
                        WaveTile(TileConfig(32, 32, 64, 4, 2), wave_cost=1.0),
                        WaveTile(TileConfig(128, 128, 64, 8, 3), wave_cost=1.4),
                    )
                )
            ),
            "gluon": {
                "entries": {
                    "head_dim=64": serialize_tuning_value(
                        WarpTileConfig(64, 128, 64, 4, 1, maxnreg=None)
                    ),
                }
            },
            "pdl_max_tokens": {"limit": 16},
        },
    }
    path = tmp_path / "tuning.json"
    path.write_text(json.dumps(manual_json), encoding="utf-8")

    loaded = schema.load(path)
    raw = read_raw_tuning_tables(path)
    with pytest.raises(FileNotFoundError, match="Tuning data file not found"):
        read_raw_tuning_tables(tmp_path)

    # Leaf replacement clears inherited maxnreg=168 while preserving unoverridden entries.
    assert loaded["sm80"].prep.maxnreg == 168
    assert loaded["sm120"].prep == BlockConfig(16, 4, maxnreg=None)
    assert loaded["sm80"].gluon.select(head_dim=64).maxnreg == 168
    assert loaded["sm120"].gluon.select(head_dim=64) == WarpTileConfig(
        64, 128, 64, 4, 1, maxnreg=None
    )
    assert loaded["sm120"].gluon.select(head_dim=128).maxnreg == 168

    # Hand-guessed wave_cost on unmeasured/manual arch must be rejected both directly and in load().
    bad_raw = {
        **raw["sm80"],
        "gemm": {
            "tiles": [
                {
                    "config": {
                        "block_m": 32,
                        "block_n": 32,
                        "block_k": 64,
                        "num_warps": 4,
                        "num_stages": 2,
                    },
                    "wave_cost": 1.0,
                }
            ]
        },
    }
    with pytest.raises(ValueError, match="hand-guessed costs are forbidden"):
        schema.validate_raw_provenance(bad_raw, arch="sm80")

    bad_path = tmp_path / "bad_tuning.json"
    bad_path.write_text(json.dumps({**manual_json, "sm80": bad_raw}), encoding="utf-8")
    with pytest.raises(ValueError, match="hand-guessed costs are forbidden"):
        schema.load(bad_path)

    # Inherited (unoverridden) WaveSchedule cannot claim source == "autotuned" provenance.
    inherited_autotuned = {
        "inherits": "sm80",
        "provenance": {"source": "manual", "gemm": {"source": "autotuned"}},
    }
    with pytest.raises(ValueError, match="inherited WaveSchedule"):
        schema.validate_raw_provenance(inherited_autotuned, arch="sm120")


def test_plan_split_k_wave_completion_and_bounds() -> None:
    """Verify analytical Split-K fills idle waves, avoids tail waves, and respects bounds."""
    # Already saturated GPU (170 CTAs on 170 SMs, target_waves=1) must not split.
    assert (
        plan_split_k(
            TileConfig(1, 16, 128),
            rows=170,
            cols=16,
            k=4096,
            num_multiprocessors=170,
            max_splits=16,
        )
        == 1
    )
    # Multi-wave saturated problem (3584 base CTAs > 108 * 4 wave slots) must stay at split_k=1.
    assert (
        plan_split_k(
            TileConfig(16, 16, 64),
            rows=896,
            cols=1024,
            k=4096,
            num_multiprocessors=108,
            target_waves=4,
            max_splits=16,
            pow2=True,
        )
        == 1
    )
    # Half-full GPU (80 CTAs on 170 SMs) splits by 2 to fill the first wave without spilling to 2.
    assert (
        plan_split_k(
            (1, 16, 128),
            rows=80,
            cols=16,
            k=4096,
            num_multiprocessors=170,
            max_splits=16,
        )
        == 2
    )
    # Pow2 mode on small-M router TC (16 base CTAs, 170 SMs, target_waves=4) fills up to 16.
    assert (
        plan_split_k(
            TileConfig(16, 16, 128),
            rows=16,
            cols=256,
            k=4096,
            num_multiprocessors=170,
            target_waves=4,
            max_splits=16,
            pow2=True,
        )
        == 16
    )
    # Wave-capped pow2 sizing: 256 base CTAs on 170 SMs with target_waves=4 (680 CTA budget)
    # caps at split_k=2 (512 <= 680) instead of spilling past target_waves (block_k-invariant).
    sk_bk64 = plan_split_k(
        (16, 1, 64),
        rows=16,
        cols=256,
        k=4096,
        num_multiprocessors=170,
        target_waves=4,
        max_splits=8,
        pow2=True,
    )
    sk_bk128 = plan_split_k(
        (16, 1, 128),
        rows=16,
        cols=256,
        k=4096,
        num_multiprocessors=170,
        target_waves=4,
        max_splits=8,
        pow2=True,
    )
    assert sk_bk64 == sk_bk128 == 2
    # Partially full wave budgets (> 50% of target_waves * num_mps) never spill past target_waves.
    assert (
        plan_split_k((1, 1, 1), rows=1, cols=768, k=64, num_multiprocessors=32, target_waves=32)
        == 1
    )
    assert (
        plan_split_k((1, 1, 1), rows=1, cols=512, k=112, num_multiprocessors=170, target_waves=4)
        == 1
    )
    assert (
        plan_split_k(
            (16, 32, 128), rows=8, cols=4096, k=4096, num_multiprocessors=170, target_waves=1
        )
        == 1
    )
    # Uneven K partition minimizes K-tiles/CTA with the smallest split_k inside the wave budget.
    assert (
        plan_split_k(
            (32, 64, 128),
            rows=1,
            cols=704,
            k=12416,
            num_multiprocessors=170,
            target_waves=1,
            max_splits=16,
        )
        == 14
    )
    assert (
        plan_split_k(
            (1, 1, 1), rows=1, cols=1, k=4, num_multiprocessors=3, target_waves=1, max_splits=8
        )
        == 2
    )
    assert (
        plan_split_k(
            (1, 1, 1),
            rows=1,
            cols=1,
            k=5,
            num_multiprocessors=4,
            target_waves=1,
            max_splits=8,
            pow2=True,
        )
        == 4
    )
    assert (
        plan_split_k(
            (1, 1, 1),
            rows=1,
            cols=1,
            k=10,
            num_multiprocessors=7,
            target_waves=1,
            max_splits=8,
            pow2=True,
        )
        == 4
    )
    # min_k_per_split and total_k_tiles cap split_k cleanly.
    assert (
        plan_split_k(
            (1, 16, 128),
            rows=1,
            cols=16,
            k=512,
            num_multiprocessors=170,
            min_k_per_split=256,
            max_splits=16,
            pow2=True,
        )
        == 2
    )
    # Degenerate zero-work inputs return 1 without raising; invalid geometry raises ValueError.
    assert plan_split_k((16, 16, 128), rows=0, cols=256, k=4096, num_multiprocessors=170) == 1
    with pytest.raises(ValueError, match="positive"):
        plan_split_k((0, 16, 128), rows=16, cols=256, k=4096, num_multiprocessors=170)
    with pytest.raises(ValueError, match="positive"):
        plan_split_k(
            (16, 16, 128),
            rows=16,
            cols=256,
            k=4096,
            num_multiprocessors=170,
            target_waves=0,
        )


def test_select_splitk_tile_joint_wave_and_splitk_selection() -> None:
    """Verify select_splitk_tile picks fine tiles at small M and wider tiles once Split-K fills."""
    sched = WaveSchedule(
        tiles=(
            WaveTile(TileConfig(16, 16, 128, num_warps=4, num_stages=1), wave_cost=1.0),
            WaveTile(TileConfig(32, 32, 64, num_warps=4, num_stages=2), wave_cost=2.04),
            WaveTile(TileConfig(64, 32, 128, num_warps=8, num_stages=2), wave_cost=3.18),
        )
    )
    # Small M=16, E=256: both hit max_splits=16 -> lower wave_cost (16, 16) wins.
    t_small, sk_small = select_splitk_tile(
        sched,
        rows=16,
        cols=256,
        k=4096,
        num_multiprocessors=170,
        target_warps_per_mp=16,
        max_splits=16,
        pow2=True,
    )
    assert (t_small.block_m, t_small.block_n, sk_small) == (16, 16, 16)
    # Medium M=128, E=256: 8-warp (64, 32) has lower per-element wave_cost (3.18 / 2048 vs
    # 2.04 / 1024) and splits to fill its 2 CTAs/SM residency target without a 2x warp distortion.
    t_med, sk_med = select_splitk_tile(
        sched,
        rows=128,
        cols=256,
        k=4096,
        num_multiprocessors=170,
        target_warps_per_mp=16,
        max_splits=16,
        pow2=True,
    )
    assert (t_med.block_m, t_med.block_n, sk_med) == (64, 32, 16)
    # Saturated M=512, E=2048: 1-SM-wave wave_cost selects the highest-throughput (64, 32) tile
    # even though its 8-warp residency target (2 CTAs/SM) is half of 4-warp (32, 32)'s (4 CTAs/SM).
    t_sat, sk_sat = select_splitk_tile(
        sched,
        rows=512,
        cols=2048,
        k=4096,
        num_multiprocessors=170,
        target_warps_per_mp=16,
        max_splits=1,
    )
    assert (t_sat.block_m, t_sat.block_n, sk_sat) == (64, 32, 1)
    # Per-tile max_splits keeps oversized tiles eligible at split_k=1 instead of discarding them.
    t_no_sk, sk_no_sk = select_splitk_tile(
        sched,
        rows=512,
        cols=2048,
        k=4096,
        num_multiprocessors=170,
        target_warps_per_mp=16,
        max_splits=lambda cfg: 8 if cfg.block_m <= 32 else 1,
        pow2=True,
    )
    assert (t_no_sk.block_m, t_no_sk.block_n, sk_no_sk) == (64, 32, 1)
    # Predicate filtering + warp-scaled occupancy: forcing the 8-warp (64, 32) tile targets
    # 16 // 8 = 2 CTAs/SM (340 wave slots) rather than 4 CTAs/SM, so M=128 E=512 splits by 8.
    t_w8, sk_w8 = select_splitk_tile(
        sched,
        rows=128,
        cols=512,
        k=4096,
        num_multiprocessors=170,
        target_warps_per_mp=16,
        max_splits=16,
        pow2=True,
        predicate=lambda cfg: cfg.num_warps == 8,
    )
    assert (t_w8.block_m, t_w8.block_n, sk_w8) == (64, 32, 8)

    # Analytical wave_cost=None fallback + exact equivalence with select_tile when max_splits=1.
    unmeasured = WaveSchedule(
        tiles=(
            WaveTile(TileConfig(16, 16, 128)),
            WaveTile(TileConfig(32, 32, 64)),
            WaveTile(TileConfig(64, 32, 64)),
        )
    )
    for rows, cols in ((32, 256), (128, 512), (512, 1024)):
        t_sk, sk = select_splitk_tile(
            unmeasured, rows=rows, cols=cols, k=4096, num_multiprocessors=170, max_splits=1
        )
        assert sk == 1
        assert t_sk == select_tile(unmeasured, rows=rows, cols=cols, num_multiprocessors=170)

    # Upfront validation for invalid target_warps_per_mp, max_splits, and empty schedules.
    with pytest.raises(ValueError, match="non-negative"):
        select_splitk_tile(
            sched, rows=16, cols=256, k=4096, num_multiprocessors=170, target_warps_per_mp=-1
        )
    with pytest.raises(ValueError, match="positive"):
        select_splitk_tile(sched, rows=16, cols=256, k=4096, num_multiprocessors=170, max_splits=0)
    with pytest.raises(ValueError, match="No eligible tile"):
        select_splitk_tile(
            WaveSchedule(tiles=()), rows=16, cols=256, k=4096, num_multiprocessors=170
        )

    # Negative/invalid tile dims must not crash WaveSchedule.__post_init__ before schema validate.
    bad_sched = WaveSchedule(tiles=(WaveTile(TileConfig(-16, 16, 64, 4, 2)),))
    spec = WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=(16,),
            block_n_values=(16,),
            block_k_values=(64,),
            num_warps_values=(4,),
            num_stages_values=(2,),
        )
    )
    with pytest.raises(ValueError, match="block_m"):
        spec.validate(bad_sched, label="bad")


def test_schedule_planners_compile_single_frame_under_dynamic_inductor() -> None:
    """Verify 1-term and 2-term select_tile/plan_split_k/select_splitk_tile avoid SymFloat."""
    sched_1t = WaveSchedule(
        tiles=(
            WaveTile(TileConfig(16, 16, 128, 4, 2), wave_cost=1.0),
            WaveTile(TileConfig(32, 32, 128, 4, 2), wave_cost=1.8),
        )
    )
    sched_2t = WaveSchedule(
        tiles=(
            WaveTile(
                TileConfig(16, 16, 128, 4, 2),
                wave_cost=1.0,
                cta_cost=2.9,
                split_slope=0.08,
            ),
            WaveTile(
                TileConfig(32, 32, 128, 4, 2),
                wave_cost=1.8,
                cta_cost=3.6,
                split_slope=0.14,
            ),
        ),
        k_ref=4096,
        split_fixed=0.3,
    )

    def _fn(x: torch.Tensor) -> torch.Tensor:
        cols = int(x.shape[1])
        k = int(x.shape[2])
        t1 = select_tile(sched_1t, rows=16, cols=cols, num_multiprocessors=170)
        t2, sk1 = select_splitk_tile(
            sched_1t,
            rows=16,
            cols=cols,
            k=k,
            num_multiprocessors=170,
            target_warps_per_mp=24,
            max_splits=16,
        )
        sk2 = plan_split_k(
            t1,
            rows=1,
            cols=cols,
            k=k,
            num_multiprocessors=170,
            target_waves=4,
            max_splits=16,
            pow2=True,
        )
        sk2_exact = plan_split_k(
            t1,
            rows=1,
            cols=cols,
            k=k,
            num_multiprocessors=170,
            target_waves=1,
            max_splits=16,
            pow2=False,
        )
        t3 = select_tile(sched_2t, rows=16, cols=cols, num_multiprocessors=32)
        t4, sk3 = select_splitk_tile(
            sched_2t,
            rows=16,
            cols=cols,
            k=k,
            num_multiprocessors=32,
            max_splits=8,
            pow2=True,
        )
        return x + (t1.block_m + t2.block_n + sk1 + sk2 + sk2_exact + t3.block_m + t4.block_n + sk3)

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    out = compiled(torch.zeros((3, 64, 1024)))
    assert out.shape == (3, 64, 1024)
    assert counter.frame_count == 1


def test_two_term_wave_schedule_schema_roundtrip_and_validation() -> None:
    """Verify 2-term WaveSchedule JSON roundtrip, invariants, and manual provenance rejection."""
    schema = _demo_schema()
    sched = WaveSchedule(
        tiles=(
            WaveTile(
                TileConfig(32, 32, 64, 4, 2),
                wave_cost=1.0,
                cta_cost=2.65,
                split_slope=0.1,
            ),
            WaveTile(
                TileConfig(64, 64, 64, 8, 2),
                wave_cost=2.3,
                cta_cost=3.5,
                split_slope=0.15,
            ),
            WaveTile(TileConfig(128, 128, 64, 8, 3), wave_cost=5.0, cta_cost=5.0),
        ),
        k_ref=4096,
        split_fixed=0.3,
    )
    raw_sched = serialize_tuning_value(sched)
    assert isinstance(raw_sched, dict)
    assert raw_sched["k_ref"] == 4096
    assert raw_sched["split_fixed"] == 0.3
    assert "split_slope" not in raw_sched["tiles"][2]
    roundtripped = schema.stages["gemm"].deserialize(raw_sched, path="test.gemm")
    assert roundtripped == sched
    schema.stages["gemm"].validate(roundtripped, arch="sm120", label="test.gemm")

    t32 = TileConfig(32, 32, 64, 4, 2)
    t64 = TileConfig(64, 64, 64, 8, 2)
    for bad_sched, match in (
        (WaveSchedule(tiles=(WaveTile(t32, wave_cost=1.0, cta_cost=0.995),)), "cta_cost"),
        (
            WaveSchedule(tiles=(WaveTile(t32, wave_cost=1.0, split_slope=0.1),), k_ref=4096),
            "k_ref and split_fixed",
        ),
        (
            WaveSchedule(tiles=(WaveTile(t32, wave_cost=1.0, split_slope=0.1),), split_fixed=0.2),
            "k_ref and split_fixed",
        ),
        (
            WaveSchedule(tiles=(WaveTile(t32, wave_cost=1.0, split_slope=0.1),)),
            "requires k_ref",
        ),
        (WaveSchedule(tiles=(WaveTile(t32, wave_cost=float("nan")),)), "must be finite"),
        (
            WaveSchedule(
                tiles=(WaveTile(t32, wave_cost=1.0, split_slope=0.1),),
                k_ref=4096,
                split_fixed=-0.1,
            ),
            "must be finite and non-negative",
        ),
        (
            WaveSchedule(
                tiles=(WaveTile(t32, wave_cost=1.0, split_slope=-0.1),),
                k_ref=4096,
                split_fixed=0.1,
            ),
            "must be finite and non-negative",
        ),
        (
            WaveSchedule(tiles=(WaveTile(t32, wave_cost=1.0, cta_cost=2.0), WaveTile(t64, 2.0))),
            "cannot mix measured cta_cost",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            schema.stages["gemm"].validate(bad_sched)

    for bad_manual_stage in (
        {
            "tiles": [
                {
                    "config": {
                        "block_m": 32,
                        "block_n": 32,
                        "block_k": 64,
                        "num_warps": 4,
                        "num_stages": 2,
                    },
                    "cta_cost": 2.0,
                }
            ]
        },
        {
            "tiles": [
                {
                    "config": {
                        "block_m": 32,
                        "block_n": 32,
                        "block_k": 64,
                        "num_warps": 4,
                        "num_stages": 2,
                    }
                }
            ],
            "split_fixed": 0.2,
        },
    ):
        with pytest.raises(ValueError, match="hand-guessed costs are forbidden"):
            schema.validate_raw_provenance(
                {"provenance": {"source": "manual"}, "gemm": bad_manual_stage}, arch="sm80"
            )


def test_two_term_select_tile_and_select_splitk_tile_physics() -> None:
    """Verify Little's-Law roofline selection, K-scaling, and cta_cost honor without k_ref."""
    t_small = TileConfig(32, 32, 128, num_warps=4, num_stages=2)
    t_mid = TileConfig(64, 64, 128, num_warps=8, num_stages=2)
    t_big = TileConfig(128, 128, 128, num_warps=8, num_stages=2)

    tile_sched = WaveSchedule(
        tiles=(
            WaveTile(t_small, wave_cost=1.0, cta_cost=2.65),
            WaveTile(t_mid, wave_cost=2.3, cta_cost=3.6),
            WaveTile(t_big, wave_cost=5.4, cta_cost=6.2),
        )
    )
    assert select_tile(tile_sched, rows=32, cols=1024, num_multiprocessors=32) == t_small
    assert select_tile(tile_sched, rows=64, cols=2048, num_multiprocessors=32) == t_mid
    assert select_tile(tile_sched, rows=512, cols=4096, num_multiprocessors=32) == t_big
    # Even without k_ref, select_splitk_tile honors measured cta_cost and matches select_tile.
    for r, c in ((32, 1024), (64, 2048), (512, 4096)):
        expected_tile = select_tile(tile_sched, rows=r, cols=c, num_multiprocessors=32)
        assert select_splitk_tile(
            tile_sched, rows=r, cols=c, k=4096, num_multiprocessors=32, max_splits=1
        ) == (expected_tile, 1)

    # Little's-Law roofline stops splitting once sm_waves clears cta_cost / wave_cost.
    roof_sched = WaveSchedule(
        tiles=(WaveTile(t_mid, wave_cost=1.0, cta_cost=3.5, split_slope=0.005),),
        k_ref=4096,
        split_fixed=0.05,
    )
    _, sk_fill = select_splitk_tile(
        roof_sched, rows=64, cols=1024, k=4096, num_multiprocessors=32, max_splits=16, pow2=True
    )
    assert sk_fill == 8

    sk_sched = WaveSchedule(
        tiles=(
            WaveTile(t_small, wave_cost=1.0, cta_cost=2.65, split_slope=0.12),
            WaveTile(t_mid, wave_cost=2.37, cta_cost=3.62, split_slope=0.14),
            WaveTile(t_big, wave_cost=5.4, cta_cost=5.4),
        ),
        k_ref=4096,
        split_fixed=0.32,
    )
    _, sk_shallow = select_splitk_tile(
        sk_sched, rows=32, cols=512, k=512, num_multiprocessors=32, max_splits=8, pow2=True
    )
    assert sk_shallow == 1
    _, sk_2k = select_splitk_tile(
        sk_sched, rows=32, cols=512, k=2048, num_multiprocessors=32, max_splits=8, pow2=True
    )
    _, sk_8k = select_splitk_tile(
        sk_sched, rows=32, cols=512, k=8192, num_multiprocessors=32, max_splits=8, pow2=True
    )
    assert 1 < sk_2k <= sk_8k == 8
    tile_64, sk_64 = select_splitk_tile(
        sk_sched,
        rows=64,
        cols=1024,
        k=8192,
        num_multiprocessors=32,
        max_splits=8,
        pow2=True,
        predicate=lambda c: c == t_mid,
    )
    assert (tile_64, sk_64) == (t_mid, 4)
    assert select_splitk_tile(
        sk_sched, rows=512, cols=4096, k=4096, num_multiprocessors=32, max_splits=8, pow2=True
    ) == (t_big, 1)


def test_splitk_tile_cost_matches_select_splitk_tile_and_compiles() -> None:
    """Verify splitk_tile_cost matches select_splitk_tile (1- & 2-term) and compiles 1-frame."""
    t_small = TileConfig(16, 128, 32, num_warps=2, num_stages=2)
    t_big = TileConfig(64, 128, 64, num_warps=4, num_stages=2)
    sched_2t = WaveSchedule(
        tiles=(
            WaveTile(t_small, wave_cost=1.0, cta_cost=2.5, split_slope=0.10),
            WaveTile(t_big, wave_cost=1.9, cta_cost=3.2, split_slope=0.14),
        ),
        k_ref=8192,
        split_fixed=0.30,
    )
    sched_1t = WaveSchedule(
        tiles=(WaveTile(t_small, wave_cost=1.0), WaveTile(t_big, wave_cost=2.1))
    )

    # At a fixed shape, the (tile, split_k) minimizing splitk_tile_cost matches select_splitk_tile.
    for sched in (sched_2t, sched_1t):
        for rows, k, batch in ((16, 2048, 8), (64, 8192, 4), (128, 4096, 16)):
            picked_tile, picked_sk = select_splitk_tile(
                sched,
                rows=rows,
                cols=128,
                k=k,
                batch=batch,
                num_multiprocessors=32,
                target_warps_per_mp=16,
                max_splits=8,
                pow2=True,
            )
            picked_cost = splitk_tile_cost(
                sched,
                picked_tile,
                rows=rows,
                cols=128,
                k=k,
                split_k=picked_sk,
                batch=batch,
                num_multiprocessors=32,
                target_warps_per_mp=16,
            )
            for entry in sched.tiles:
                for sk in (1, 2, 4, 8):
                    cand_cost = splitk_tile_cost(
                        sched,
                        entry.config,
                        rows=rows,
                        cols=128,
                        k=k,
                        split_k=sk,
                        batch=batch,
                        num_multiprocessors=32,
                        target_warps_per_mp=16,
                    )
                    assert picked_cost[0] * cand_cost[1] <= cand_cost[0] * picked_cost[1]

    # Exact calibrated cost at K=k_ref, split_k=1, 1 wave -> cta_cost * WAVE_COST_SCALE.
    num, den = splitk_tile_cost(
        sched_2t, t_small, rows=16, cols=128, k=8192, split_k=1, num_multiprocessors=32
    )
    assert num * 2 == 5 * WAVE_COST_SCALE * den

    # Uncalibrated fixed reference depth scales linearly with k.
    c_2k = splitk_tile_cost(
        sched_1t,
        t_small,
        rows=16,
        cols=128,
        k=2048,
        split_k=1,
        num_multiprocessors=32,
        target_warps_per_mp=16,
        uncalibrated_k_ref=8192,
    )
    c_4k = splitk_tile_cost(
        sched_1t,
        t_small,
        rows=16,
        cols=128,
        k=4096,
        split_k=1,
        num_multiprocessors=32,
        target_warps_per_mp=16,
        uncalibrated_k_ref=8192,
    )
    assert c_4k[0] * c_2k[1] == 2 * c_2k[0] * c_4k[1]

    # Uncalibrated schedule with measured cta_cost honors cta_cost and matches select_splitk_tile.
    sched_cta = WaveSchedule(
        tiles=(
            WaveTile(t_small, wave_cost=1.0, cta_cost=2.5),
            WaveTile(t_big, wave_cost=1.9, cta_cost=3.2),
        )
    )
    cta_tile, cta_sk = select_splitk_tile(
        sched_cta,
        rows=16,
        cols=128,
        k=4096,
        batch=4,
        num_multiprocessors=32,
        target_warps_per_mp=16,
        max_splits=8,
        pow2=True,
    )
    cta_cost = splitk_tile_cost(
        sched_cta,
        cta_tile,
        rows=16,
        cols=128,
        k=4096,
        split_k=cta_sk,
        batch=4,
        num_multiprocessors=32,
        target_warps_per_mp=16,
    )
    for entry in sched_cta.tiles:
        for sk in (1, 2, 4, 8):
            other = splitk_tile_cost(
                sched_cta,
                entry.config,
                rows=16,
                cols=128,
                k=4096,
                split_k=sk,
                batch=4,
                num_multiprocessors=32,
                target_warps_per_mp=16,
            )
            assert cta_cost[0] * other[1] <= other[0] * cta_cost[1]

    # block_k=0 tile scales linearly with k when uncalibrated_k_ref is set, and rejects split_k>1.
    t_no_k = TileConfig(16, 128, 0, num_warps=4, num_stages=2)
    sched_no_k = WaveSchedule(tiles=(WaveTile(t_no_k, wave_cost=1.0),))
    nk_2k = splitk_tile_cost(
        sched_no_k,
        t_no_k,
        rows=16,
        cols=128,
        k=2048,
        split_k=1,
        num_multiprocessors=32,
        uncalibrated_k_ref=8192,
    )
    nk_4k = splitk_tile_cost(
        sched_no_k,
        t_no_k,
        rows=16,
        cols=128,
        k=4096,
        split_k=1,
        num_multiprocessors=32,
        uncalibrated_k_ref=8192,
    )
    assert nk_4k[0] * nk_2k[1] == 2 * nk_2k[0] * nk_4k[1]
    assert splitk_tile_cost(
        sched_no_k, t_no_k, rows=16, cols=128, k=4096, split_k=1, num_multiprocessors=32
    ) == (WAVE_COST_SCALE, 1)
    with pytest.raises(ValueError, match="non-splittable"):
        splitk_tile_cost(
            sched_no_k, t_no_k, rows=16, cols=128, k=4096, split_k=2, num_multiprocessors=32
        )

    # Calibrated tile omitting split_slope supports split_k=1 and rejects split_k>1.
    sched_no_slope = WaveSchedule(
        tiles=(WaveTile(t_small, wave_cost=1.0, cta_cost=2.5),),
        k_ref=8192,
        split_fixed=0.30,
    )
    assert splitk_tile_cost(
        sched_no_slope, t_small, rows=16, cols=128, k=8192, split_k=1, num_multiprocessors=32
    ) == (2_500_000 * 256, 256)
    with pytest.raises(ValueError, match="non-splittable"):
        splitk_tile_cost(
            sched_no_slope, t_small, rows=16, cols=128, k=8192, split_k=2, num_multiprocessors=32
        )

    # Invalid arguments and missing tiles fail loudly.
    with pytest.raises(ValueError, match="not found in WaveSchedule"):
        splitk_tile_cost(
            sched_2t,
            TileConfig(32, 128, 32, 4, 2),
            rows=16,
            cols=128,
            k=2048,
            split_k=1,
            num_multiprocessors=32,
        )
    for bad_kw in ({"split_k": 0}, {"target_warps_per_mp": -1}, {"uncalibrated_k_ref": 0}):
        with pytest.raises(ValueError, match="positive"):
            splitk_tile_cost(
                sched_2t,
                t_small,
                rows=16,
                cols=128,
                k=2048,
                num_multiprocessors=32,
                **({"split_k": 1} | bad_kw),  # type: ignore[arg-type]
            )

    def _fn(x: torch.Tensor) -> torch.Tensor:
        k = int(x.shape[1])
        n1, d1 = splitk_tile_cost(
            sched_2t, t_small, rows=16, cols=128, k=k, split_k=2, num_multiprocessors=32
        )
        n2, d2 = splitk_tile_cost(
            sched_1t,
            t_big,
            rows=64,
            cols=128,
            k=k,
            split_k=1,
            num_multiprocessors=32,
            target_warps_per_mp=16,
            uncalibrated_k_ref=8192,
        )
        return x + (1 if n1 * d2 < n2 * d1 else 2)

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    out = compiled(torch.zeros((2, 4096)))
    assert out.shape == (2, 4096)
    assert counter.frame_count == 1


def test_large_split_k_quotient_jump_matches_bruteforce_and_scales_to_512() -> None:
    """Verify large-limit Split-K matches brute-force 1..512, scales to 128K, and compiles."""
    cfg = TileConfig(16, 128, 32, 2, 1)
    tile = WaveTile(cfg, wave_cost=1.0, cta_cost=6.0, split_slope=0.04)
    sched_2t = WaveSchedule(tiles=(tile,), k_ref=8192, split_fixed=0.25)

    def _bf_2t(base_ctas: int, total_k: int, num_mps: int, limit: int) -> int:
        ref_t = 8192 // 32

        def _cost(s: int) -> float:
            w = (base_ctas * s + num_mps - 1) // num_mps
            k_num = (total_k + s - 1) // s
            body = max(6.0, float(w))
            if s == 1:
                return body * k_num / ref_t
            return body * k_num / ref_t + 0.25 + 0.04 * s * (base_ctas / num_mps)

        return min(range(1, min(limit, total_k) + 1), key=lambda s: (_cost(s), s))

    for k, batch, num_mps, limit in (
        (2048, 2, 32, 64),
        (4096, 2, 32, 128),
        (16384, 4, 170, 512),
        (131072, 2, 32, 512),
        (32000, 3, 170, 256),
    ):
        _, got_2t = select_splitk_tile(
            sched_2t,
            rows=16,
            cols=128,
            k=k,
            batch=batch,
            num_multiprocessors=num_mps,
            max_splits=limit,
        )
        assert got_2t == _bf_2t(batch, (k + 31) // 32, num_mps, limit)

    # Uncalibrated 128K Split-KV fills resident wave slots cleanly (e.g. 373 on 32-WGP RDNA4).
    assert (
        plan_split_k(
            TileConfig(16, 128, 32, 1, 1),
            rows=16,
            cols=128,
            k=131_072,
            batch=2,
            num_multiprocessors=32,
            target_waves=24,
            max_splits=512,
        )
        == 373
    )

    # Single-frame torch.compile(dynamic=True) with large max_splits=512.
    def _compile_large_sk(x: torch.Tensor) -> torch.Tensor:
        k = int(x.shape[1])
        _, sk = select_splitk_tile(
            sched_2t, rows=16, cols=128, k=k, batch=4, num_multiprocessors=170, max_splits=512
        )
        return x + sk

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_compile_large_sk, backend=counter, fullgraph=True, dynamic=True)
    out = compiled(torch.zeros((2, 8192)))
    assert out.shape == (2, 8192)
    assert counter.frame_count == 1


def test_tuning_schema_table_check_runs_on_validate_and_load(tmp_path: Path) -> None:
    """Verify TuningSchema.table_check enforces cross-stage invariants during validate and load."""

    def _require_pdl_limit_le_block(table: _DemoArchTuning, arch: str | None) -> None:
        if table.pdl_max_tokens.limit is None or table.pdl_max_tokens.limit > table.prep.block_size:
            raise ValueError(f"{arch or 'demo'}: pdl_max_tokens exceeds prep.block_size")

    base = _demo_schema()
    schema = TuningSchema(
        arch_type=base.arch_type,
        supported_archs=base.supported_archs,
        stages=base.stages,
        table_check=_require_pdl_limit_le_block,
    )
    ok_json = {
        "sm80": {
            "prep": {"block_size": 32, "num_warps": 2},
            "gemm": {"tiles": [{"config": {"block_m": 32, "block_n": 32, "block_k": 64}}]},
            "gluon": {
                "traits": ["head_dim"],
                "entries": {
                    "head_dim=64": {
                        "block_m": 64,
                        "block_n": 64,
                        "block_k": 64,
                        "warps_m": 4,
                        "warps_n": 1,
                    },
                    "head_dim=128": {
                        "block_m": 64,
                        "block_n": 128,
                        "block_k": 64,
                        "warps_m": 4,
                        "warps_n": 1,
                    },
                },
            },
            "pdl_max_tokens": {"limit": 16},
        }
    }
    good_path = tmp_path / "good.json"
    good_path.write_text(json.dumps(ok_json), encoding="utf-8")
    loaded = schema.load(good_path)
    schema.validate(loaded["sm80"], arch="sm80")

    bad_json = json.loads(json.dumps(ok_json))
    bad_json["sm80"]["pdl_max_tokens"]["limit"] = 64
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_json), encoding="utf-8")
    with pytest.raises(ValueError, match=r"pdl_max_tokens exceeds prep\.block_size"):
        schema.load(bad_path)
    with pytest.raises(ValueError, match=r"demo: pdl_max_tokens exceeds prep\.block_size"):
        schema.validate(replace(loaded["sm80"], pdl_max_tokens=DispatchThreshold(64)), arch=None)

    # Removed dead traits and dead leaf config fields fail closed.
    for removed_trait in ("gqa_group_size", "group_size", "is_causal"):
        with pytest.raises(ValueError, match="not allowed compile-time traits"):
            TraitTable(traits=(removed_trait,), entries={(1,): BlockConfig(32, 4)})
    bad_field_json = json.loads(json.dumps(ok_json))
    bad_field_json["sm80"]["prep"]["waves_per_eu"] = 2
    bad_field_path = tmp_path / "bad_field.json"
    bad_field_path.write_text(json.dumps(bad_field_json), encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown field.*waves_per_eu"):
        schema.load(bad_field_path)
    bad_wk_json = json.loads(json.dumps(ok_json))
    bad_wk_json["sm80"]["gluon"]["entries"]["head_dim=64"]["warps_k"] = 1
    bad_wk_path = tmp_path / "bad_wk.json"
    bad_wk_path.write_text(json.dumps(bad_wk_json), encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown field.*warps_k"):
        schema.load(bad_wk_path)


def test_dispatch_threshold_unbounded_helpers_validation_and_dynamo(tmp_path: Path) -> None:
    """Verify DispatchThreshold(limit=None) helpers, JSON null round-trip, bounds, and Dynamo."""
    off = DispatchThreshold(0)
    bounded = DispatchThreshold(64)
    unbounded = DispatchThreshold(None)

    assert (off.enabled, bounded.enabled, unbounded.enabled) == (False, True, True)
    assert (off.allows(0, min_value=0), off.allows(1), off.allows(64)) == (False, False, False)
    assert (
        bounded.allows(0),
        bounded.allows(0, min_value=0),
        bounded.allows(1),
        bounded.allows(64),
        bounded.allows(65),
    ) == (False, True, True, True, False)
    assert (
        unbounded.allows(0),
        unbounded.allows(0, min_value=0),
        unbounded.allows(1),
        unbounded.allows(1_000_000),
    ) == (False, True, True, True)

    # Pure crossover spec (max_limit=None) accepts None; physically capped spec rejects None.
    pure_spec = ThresholdSpec(min_limit=0)
    capped_spec = ThresholdSpec(min_limit=0, max_limit=8)
    pure_spec.validate(unbounded, label="pure")
    pure_spec.validate(off, label="pure")
    with pytest.raises(ValueError, match="limit must be int >= 0"):
        pure_spec.validate(DispatchThreshold(-1), label="pure")
    with pytest.raises(ValueError, match="unbounded limit=None is forbidden"):
        capped_spec.validate(unbounded, label="capped")
    with pytest.raises(ValueError, match="limit must be <= 8"):
        capped_spec.validate(DispatchThreshold(9), label="capped")
    with pytest.raises(ValueError, match="max_limit must be int > min_limit"):
        ThresholdSpec(min_limit=4, max_limit=4)

    # JSON serialization & schema.load round-trip {"limit": null}.
    assert serialize_tuning_value(unbounded) == {"limit": None}
    schema = _demo_schema()
    json_data = {
        "sm80": {
            "prep": {"block_size": 32, "num_warps": 2},
            "gemm": {"tiles": [{"config": {"block_m": 32, "block_n": 32, "block_k": 64}}]},
            "gluon": {
                "traits": ["head_dim"],
                "entries": {
                    "head_dim=64": {
                        "block_m": 64,
                        "block_n": 64,
                        "block_k": 64,
                        "warps_m": 4,
                        "warps_n": 1,
                    },
                    "head_dim=128": {
                        "block_m": 64,
                        "block_n": 128,
                        "block_k": 64,
                        "warps_m": 4,
                        "warps_n": 1,
                    },
                },
            },
            "pdl_max_tokens": {"limit": None},
        }
    }
    path = tmp_path / "unbounded.json"
    path.write_text(json.dumps(json_data), encoding="utf-8")
    loaded = schema.load(path)
    assert loaded["sm80"].pdl_max_tokens == DispatchThreshold(None)

    # Dynamo fullgraph=True, dynamic=True folds DispatchThreshold(None) cleanly with 0 breaks.
    cnt = CompileCounterWithBackend("eager")

    @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
    def _gated(x: torch.Tensor) -> torch.Tensor:
        return x + 1 if unbounded.allows(x.shape[0]) else x

    torch._dynamo.reset()
    out1 = _gated(torch.zeros((8,), dtype=torch.float32))
    out2 = _gated(torch.zeros((32,), dtype=torch.float32))
    assert (cnt.frame_count, int(out1[0]), int(out2[0])) == (1, 1, 1)


def test_row_reduction_num_warps() -> None:
    """Verify concrete warp ladder for single-read and dual-read row reductions."""
    for elems, expected in (
        (16, 2),
        (128, 2),
        (256, 2),
        (257, 4),
        (512, 4),
        (1024, 4),
        (1025, 8),
        (2048, 8),
        (4096, 8),
        (4097, 16),
        (8192, 16),
    ):
        assert row_reduction_num_warps(elems) == expected

    for elems, expected in (
        (16, 2),
        (256, 2),
        (512, 4),
        (1024, 4),
        (2048, 8),
        (2049, 16),
        (4096, 16),
        (8192, 16),
    ):
        assert row_reduction_num_warps(elems, dual_read=True) == expected

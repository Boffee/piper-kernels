"""Pure-CPU unit tests for the L0 closed-vocabulary tuning package ``piper_kernels._tuning``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from piper_kernels._tuning import (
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
    read_raw_tuning_tables,
    select_tile,
    serialize_tuning_value,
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
            "pdl_max_tokens": ThresholdSpec(min_limit=0, candidate_limits=(1, 16)),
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

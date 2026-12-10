"""Shared offline GPU autotuning engine, stage registry, and universal CLI."""

from __future__ import annotations

from .engine import (
    GridTuneReport,
    RegisteredStage,
    StageSpec,
    TournamentConfig,
    compress_rules,
    discover_plugins,
    format_dm_rules,
    format_report,
    register_stage,
    select_stages,
    triton_spills,
    tune_stage_grid,
    update_python_tuple,
)

__all__ = [
    "GridTuneReport",
    "RegisteredStage",
    "StageSpec",
    "TournamentConfig",
    "compress_rules",
    "discover_plugins",
    "format_dm_rules",
    "format_report",
    "register_stage",
    "select_stages",
    "triton_spills",
    "tune_stage_grid",
    "update_python_tuple",
]

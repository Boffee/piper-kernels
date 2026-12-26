"""CPU unit tests for Model C offline autotuner engine, JSON loader, and plugin search spaces."""

from __future__ import annotations

import importlib
import json
import os
import random
import shutil
import sys
import weakref
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
    WaveTile,
)
from scripts.autotune import __main__ as cli_main
from scripts.autotune import _precompile, _registry, _v2, engine
from scripts.autotune.convrot_int8_linear import nvidia as nv_int8_linear_stages
from scripts.autotune.moe import amd as amd_moe_stages
from scripts.autotune.moe import nvidia as nv_moe_stages
from scripts.autotune.piper_attention import nvidia as nv_piper_stages
from scripts.autotune.qkv_prepare import nvidia as nv_qkv_stages
from scripts.autotune.trellis_kv import nvidia as nv_stages
from scripts.autotune.trellis_linear import nvidia as nv_linear_stages

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NVIDIA_TUNING_JSON = (
    _REPO_ROOT / "src" / "piper_kernels" / "attention" / "_trellis_kv" / "_nvidia" / "tuning.json"
)
_SM80 = AcceleratorTarget("cuda", "sm80")
_SM120 = AcceleratorTarget("cuda", "sm120")
_SM121 = AcceleratorTarget("cuda", "sm121")
_GFX1201 = AcceleratorTarget("hip", "gfx1201")


@dataclass(frozen=True, slots=True)
class _SampleCfg:
    bm: int
    warps: int
    pdl: bool = False


@dataclass(frozen=True, slots=True)
class _AltCfg:
    bm: int
    stages: int = 2


@dataclass(frozen=True, slots=True)
class _ValCfg:
    val: int


type _UnionCfg = _SampleCfg | _AltCfg


@dataclass(frozen=True, slots=True)
class _MiniRule[T]:
    d: int
    cfg: T
    max_m: int | None = None


@dataclass(frozen=True, slots=True)
class _MiniStage:
    budget: int
    rules: tuple[_MiniRule[_UnionCfg], ...]


@dataclass(frozen=True, slots=True)
class _MiniArch:
    pdl: bool
    stage: _MiniStage


class _FakeJit(JITFunction):
    def __init__(self, compiled: object, name: str = "fake_jit") -> None:
        self._compiled = compiled
        self.__name__ = name


def _expect_error(
    match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError
) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _make_compiled_amd(*, vgpr: int = 0, sgpr: int = 0, priv: int | None = None) -> SimpleNamespace:
    asm = f"vgpr_spill_count: {vgpr}\nsgpr_spill_count: {sgpr}\n"
    if priv is not None:
        asm += f"amdhsa_private_segment_fixed_size {priv}\n"
    return SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0), n_spills=0, asm={"amdgcn": asm}
    )


def _patch_jit_warmup(monkeypatch: pytest.MonkeyPatch) -> tuple[list[bool], Callable[..., object]]:
    seen_warmups: list[bool] = []

    def _stub_jit_run(jit_self: object, *_args: object, **kwargs: object) -> object:
        seen_warmups.append(bool(kwargs.get("warmup", False)))
        return jit_self._compiled  # type: ignore[attr-defined]

    def _fail_sync() -> None:
        raise AssertionError("JITFunction spill probe must not synchronize GPU")

    monkeypatch.setattr(JITFunction, "run", _stub_jit_run)
    monkeypatch.setattr(torch.cuda, "synchronize", _fail_sync)
    return seen_warmups, _stub_jit_run


def _default_prepare(
    _dev: torch.device, _target: AcceleratorTarget
) -> engine.StageHarness[Any, Any]:
    return engine.StageHarness(runners=lambda _s: lambda _c: torch.zeros(1))


def _make_stage(
    stage_id: str,
    *,
    backends: tuple[str, ...] = ("cuda",),
    shapes: Any = (1,),
    space: Sequence[Any] = (engine.FixedCandidate(1, reason="test"),),
    prepare: Any = _default_prepare,
    **kw: Any,
) -> engine.StageDefinition[Any, Any]:
    return engine.StageDefinition(
        stage_id=stage_id,
        backends=backends,
        description=stage_id,
        shapes=shapes,
        space=tuple(space),
        prepare=prepare,
        **kw,
    )


def _sample_space(pairs: tuple[tuple[int, int], ...]) -> tuple[engine.CandidateFamily[_SampleCfg]]:
    return (engine.CandidateFamily(_SampleCfg, axes={("bm", "warps"): pairs}),)


def _const_bench(fn: object, _warmup: int, _rep: int) -> float:
    assert callable(fn)
    fn()
    return 1.0


def _make_results[S, C](pairs: Sequence[tuple[S, C]]) -> tuple[engine.ShapeResult[S, C], ...]:
    return tuple(engine.ShapeResult(sh, cfg, 1.0, 0, cfg, 1.0, 4) for sh, cfg in pairs)


def _make_multi_runner_bench(
    num_runners: int,
    latencies: Callable[[int, _SampleCfg], float],
    *,
    bad_output: tuple[int, _SampleCfg] | None = None,
) -> tuple[list[tuple[int, _SampleCfg]], list[Callable[[_SampleCfg], torch.Tensor]], Any]:
    calls: list[tuple[int, _SampleCfg]] = []

    def _make_runner(idx: int) -> Callable[[_SampleCfg], torch.Tensor]:
        def _run(cfg: _SampleCfg) -> torch.Tensor:
            calls.append((idx, cfg))
            return torch.full((4,), 9.0 if bad_output == (idx, cfg) else 1.0, dtype=torch.float32)

        return _run

    def _bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        before = len(calls)
        fn()
        idx, cfg = calls[before]
        return latencies(idx, cfg)

    return calls, [_make_runner(i) for i in range(num_runners)], _bench


# ---------------------------------------------------------------------------
# Rule / series compression & formatting primitives
# ---------------------------------------------------------------------------


def test_format_dataclass_literal_rule_compression_and_series_primitives() -> None:
    """Verify literal formatting, rule compression, crossover threshold, and 1-D series helpers."""
    c16, c16b = _SampleCfg(16, 2), _SampleCfg(16, 4)
    c32, c64, c128 = _SampleCfg(32, 2), _SampleCfg(64, 4), _SampleCfg(128, 8)
    assert engine.format_dataclass_literal(c16) == "_SampleCfg(bm=16, warps=2)"
    assert (
        engine.format_dataclass_literal(_SampleCfg(16, 2, pdl=True))
        == "_SampleCfg(bm=16, warps=2, pdl=True)"
    )

    p128 = (
        ((128, 1), c16),
        ((128, 8), c16),
        ((128, 32), c64),
        ((128, 64), c64),
        ((128, 128), c128),
    )
    p256 = (((256, 8), c16), ((256, 64), c128))
    report = engine.StageReport("sample", _make_results((*p128, *p256)), 0.1, 0.2, 0.3)
    got_rules = engine.compress_rules(
        report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1]
    )
    exp_rules = [(128, 8, c16), (128, 64, c64), (128, None, c128), (256, 8, c16), (256, None, c128)]
    assert got_rules == exp_rules

    # 1-D series smoothing, RLE, tier pruning, and monotonic tier smoother.
    assert sorted([None, 512, 64, 128], key=engine.bound_sort_key) == [64, 128, 512, None]
    assert engine.collapse_interior_ties(list("abacdc")) == list("aaaccc")
    assert engine.enforce_monotonic_key([16, 64, 32, 128], key=int) == [16, 64, 64, 128]
    mon_last = engine.enforce_monotonic_key([16, 256, 64, 128], key=int, preserve_last=True)
    assert mon_last == [16, 128, 128, 128]
    assert engine.cap_tier_keys(
        [16, 32, 64, 256, 1024],
        [16, 32, 64, 128, 128],
        key=int,
        limit=3,
        can_promote=lambda w, _cur, nxt: w >= nxt,
    ) == [16, 16, 64, 128, 128]
    runs_min = engine.collapse_runs([(96, "a"), (64, "a"), (1280, "b")], min_bound=127)
    assert runs_min == [(127, "a"), (None, "b")]
    assert engine.collapse_runs([(None, "z"), (256, "z"), (64, "a")]) == [(64, "a"), (None, "z")]
    tiers = {None: [(None, "b")], 64: [(None, "a")], 256: [(None, "b")], 512: [(None, "b")]}
    assert engine.prune_identical_tiers(tiers) == [64, None]

    def _bm_key(c: _SampleCfg) -> int:
        return c.bm

    assert engine.smooth_monotonic_tier([], [], key=_bm_key) == []
    assert engine.smooth_monotonic_tier([16], [c16], key=_bm_key) == [c16]
    ws = [16, 32, 64, 128, 256, 512, 1024, 2048]
    cfgs = [c16, c16b, c32, c32, c64, c128, c64, c128]
    smoothed = engine.smooth_monotonic_tier(ws, cfgs, key=_bm_key, limit=3, preserve_last=True)
    assert (len(smoothed), smoothed[-1]) == (8, c128)
    assert [c.bm for c in smoothed] == sorted(c.bm for c in smoothed)
    assert len({c.bm for c in smoothed}) <= 3
    uncapped = engine.smooth_monotonic_tier(
        [16, 32, 64, 128, 256], [c16, c32, c16, c64, c128], key=_bm_key, limit=4
    )
    assert [c.bm for c in uncapped] == [16, 32, 32, 64, 128]

    for pairs, expected in (
        ((), 0),
        (((1, True), (4, True), (16, False), (64, False)), 4),
        (((1, True), (4, False), (16, True), (64, False)), 16),
        (((1, False), (4, True), (16, True)), 0),
        (((1, True), (4, True), (16, True)), 16),
    ):
        assert engine.compress_crossover_threshold(_make_results(pairs), key=int) == expected


def test_compress_interval_rules_and_prune_subsumed_rules() -> None:
    """Verify interval denoising/merging/legality and wildcard/conflict-guarded rule pruning."""
    raw_rows = [(1, 1, "A"), (2, 2, "B"), (3, 3, "A"), (4, 4, "A"), (6, 6, "A"), (None, None, "A")]
    raw = _make_results([(("k", lo, hi, None), cfg) for lo, hi, cfg in raw_rows])
    keys = {
        "exact_key": lambda s: s[0],
        "interval_key": lambda s: (s[1], s[2]),
        "tier_key": lambda s: s[3],
    }
    assert engine.compress_interval_rules(raw, **keys) == [
        ("k", 1, 4, None, "A"),
        ("k", 6, 6, None, "A"),
        ("k", None, None, None, "A"),
    ]
    unmerged_rows = ((1, 1, "A"), (2, 2, "B"), (3, 4, "A"), (6, 6, "A"), (None, None, "A"))
    unmerged = [("k", lo, hi, None, cfg) for lo, hi, cfg in unmerged_rows]
    assert engine.compress_interval_rules(raw, **keys, denoise=False) == unmerged
    got_legal = engine.compress_interval_rules(
        raw, **keys, is_legal=lambda s, cfg: not (s[1] == 2 and cfg == "A")
    )
    assert got_legal == unmerged

    t3 = ((3, 2047, "A"), (3, 4095, "B"), (3, None, "A"), (4, 2047, "A"), (4, 4095, "A"))
    t4 = ((4, None, "A"), (5, 2047, "A"), (5, 4095, "C"), (5, None, "C"))
    tiered = _make_results([(("m", n, n, t), cfg) for n, t, cfg in (*t3, *t4)])
    exp_tiered = [("m", 3, 4, None, "A"), ("m", 5, 5, 2047, "A"), ("m", 5, 5, None, "C")]
    assert engine.compress_interval_rules(tiered, **keys) == exp_tiered

    def _prune(rules: list[tuple[int | None, int | None, int | None, str]]) -> list[Any]:
        return engine.prune_subsumed_rules(
            rules, exact=lambda r: r[0], bounds=lambda r: (r[1], r[2]), cfg=lambda r: r[3]
        )

    sub_a = ((128, None, 4, "W_NARROW"), (None, None, 4, "W_NARROW"), (256, 4, None, "W_FAST"))
    sub_b = ((256, 8, None, "W_DEF"), (128, None, None, "W_FAST"), (None, None, None, "W_DEF"))
    assert _prune([*sub_a, *sub_b]) == [sub_a[1], sub_a[2], sub_b[1], sub_b[2]]
    # Intervening overlapping rule with a different cfg blocks pruning (no shadowing).
    blk_a = ((128, None, 4, "B"), (None, None, 4, "C"))
    blk_b = ((128, None, None, "B"), (None, None, None, "D"))
    assert _prune([*blk_a, *blk_b]) == [*blk_a, *blk_b]

    tuple_rules = [((True, 128), 4, "A"), ((False, 128), 4, "B"), ((None, None), None, "A")]
    got_tuple = engine.prune_subsumed_rules(
        tuple_rules, exact=lambda r: r[0], bounds=lambda r: (r[1],), cfg=lambda r: r[2]
    )
    assert got_tuple == [((False, 128), 4, "B"), ((None, None), None, "A")]


# ---------------------------------------------------------------------------
# JSON loader, inherits, provenance, and writable rule/patch contracts
# ---------------------------------------------------------------------------


def test_tuning_json_inherits_provenance_strict_validation_and_dir_layout(tmp_path: Path) -> None:
    """Verify JSON loader inherits, provenance isolation, strict checks, and dir layouts."""
    tags: dict[str, type] = {"sample": _SampleCfg, "alt": _AltCfg}
    r0 = {"d": 128, "max_m": 16, "cfg": {"kind": "sample", "bm": 16, "warps": 2}}
    r1 = {"d": 128, "cfg": {"kind": "alt", "bm": 64}}
    root_data = {
        "base": {
            "provenance": {"source": "autotuned", "gpu": "GPU-A"},
            "pdl": False,
            "stage": {"budget": 64, "rules": [r0, r1]},
        },
        "child": {"inherits": "base", "pdl": True, "stage": {"budget": 128}},
    }
    single_file = tmp_path / "tuning.json"
    single_file.write_text(json.dumps(root_data), encoding="utf-8")

    loaded = engine.load_arch_tunings(single_file, _MiniArch, tag_types=tags)
    exp_rules = (_MiniRule(128, _SampleCfg(16, 2), max_m=16), _MiniRule(128, _AltCfg(64)))
    assert loaded["base"] == _MiniArch(False, _MiniStage(64, exp_rules))
    assert loaded["child"] == _MiniArch(True, _MiniStage(128, exp_rules))

    split_dir = tmp_path / "tuning_dir"
    split_dir.mkdir()
    for arch_name, entry in root_data.items():
        (split_dir / f"{arch_name}.json").write_text(json.dumps(entry), encoding="utf-8")
    assert dict(engine.load_arch_tunings(split_dir, _MiniArch, tag_types=tags)) == dict(loaded)
    assert "provenance" not in json.loads((split_dir / "child.json").read_text(encoding="utf-8"))

    new_rules = (_MiniRule(128, _SampleCfg(32, 4, pdl=True)),)
    ws_kw = {"tag_types": tags, "provenance": {"source": "autotuned", "gpu": "GPU-B"}}
    assert engine.write_tuning_stage(split_dir, "child", "stage", new_rules, **ws_kw)
    assert not engine.write_tuning_stage(split_dir, "child", "stage", new_rules, **ws_kw)
    reloaded = engine.load_arch_tunings(split_dir, _MiniArch, tag_types=tags)
    assert (reloaded["child"].stage.rules, reloaded["child"].stage.budget) == (new_rules, 128)
    assert reloaded["base"].stage.rules == exp_rules

    base_entry: dict[str, Any] = {"pdl": False, "stage": {"budget": 1, "rules": []}}
    bad_kind = {"pdl": False, "stage": {"budget": 1, "rules": [{"d": 128, "cfg": {"kind": "x"}}]}}
    bad_payloads = (
        ("provenance", {"a": {**base_entry, "provenance": "not-an-object"}}),
        ("Cyclic", {"a": {"inherits": "b"}, "b": {"inherits": "a"}}),
        ("unknown field", {"a": {**base_entry, "typo": 1}}),
        ("expected int", {"a": {"pdl": False, "stage": {"budget": True, "rules": []}}}),
        ("unknown config kind", {"a": bad_kind}),
    )
    for idx, (match, payload) in enumerate(bad_payloads):
        bad_file = tmp_path / f"bad_{idx}.json"
        bad_file.write_text(json.dumps(payload), encoding="utf-8")
        _expect_error(
            match, lambda p=bad_file: engine.load_arch_tunings(p, _MiniArch, tag_types=tags)
        )


def test_write_stage_rules_and_patch_contracts_with_inherits(tmp_path: Path) -> None:
    """Verify rule/patch writes, inherits default-override shadowing, and dataclass rejection."""

    def _load_json(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8"))

    # 1. write_stage_rules rejects invalid tables without mutation and writes provenance cleanly.
    nv_frozen, nv_t = engine.select_stages(["trellis_kv"], target=_SM120)[0], nv_stages.nv_tuning
    dest = tmp_path / "tuning.json"
    shutil.copy(_NVIDIA_TUNING_JSON, dest)
    before = dest.read_text(encoding="utf-8")
    bad_cfg = nv_t.NvidiaDecodeM0Config(16, 2, 64, 6, 168, pdl=True)
    bad_rules = (nv_t.Rule(d=128, cfg=bad_cfg),)
    _expect_error(
        "d=256", lambda: engine.write_stage_rules(nv_frozen, _SM120, bad_rules, dest_override=dest)
    )
    assert dest.read_text(encoding="utf-8") == before

    sm120_rules = nv_t.ARCH_TUNINGS["sm120"].frozen.rules
    kw_r = {"provenance": {"source": "autotuned", "gpu": "DGX Spark"}, "dest_override": dest}
    assert engine.write_stage_rules(nv_frozen, _SM121, sm120_rules, **kw_r) == (dest, True)
    written = _load_json(dest)
    assert (written["sm121"]["inherits"], written["sm121"]["provenance"]["frozen"]["gpu"]) == (
        "sm120",
        "DGX Spark",
    )
    assert written["sm120"].get("provenance") == json.loads(before)["sm120"].get("provenance")
    assert not engine.write_stage_rules(nv_frozen, _SM121, sm120_rules, **kw_r)[1]

    # 2. V2 closed-type patch (PDL_MAX_TOKENS) preserves sibling stages and shadows parent default.
    qkv_t, pdl_stage = nv_qkv_stages.nv_tuning, nv_qkv_stages.PDL_MAX_TOKENS
    assert "-> pdl_max_tokens" in engine.describe_stage_space(pdl_stage, _SM120)
    qkv_dest = tmp_path / "qkv_tuning.json"
    shutil.copy(qkv_t.TUNING_DATA_PATH, qkv_dest)
    before_qkv_prep = qkv_t.ARCH_TUNINGS["sm120"].prepare
    prov_5090 = {"source": "autotuned", "gpu": "RTX 5090"}
    kw_p = {"provenance": prov_5090, "dest_override": qkv_dest}
    thr_128 = nv_qkv_stages.nv_tuning.DispatchThreshold(limit=128)
    thr_0 = nv_qkv_stages.nv_tuning.DispatchThreshold(limit=0)
    assert engine.write_stage_patch(pdl_stage, _SM120, thr_128, **kw_p)[1]
    assert not engine.write_stage_patch(pdl_stage, _SM120, thr_128, **kw_p)[1]
    assert _load_json(qkv_dest)["sm120"]["provenance"]["pdl_max_tokens"]["gpu"] == "RTX 5090"
    assert engine.write_stage_patch(pdl_stage, _SM121, thr_0, dest_override=qkv_dest)[1]
    rel_qkv = qkv_t.SCHEMA.load(qkv_dest)
    assert (rel_qkv["sm120"].pdl_max_tokens, rel_qkv["sm121"].pdl_max_tokens) == (thr_128, thr_0)
    assert (rel_qkv["sm120"].prepare, rel_qkv["sm121"].prepare) == (
        before_qkv_prep,
        before_qkv_prep,
    )

    # 3. Top-level scalar patch (PDL_EPILOGUE): child sm121 False shadows parent sm120 True.
    assert engine.write_stage_patch(
        nv_stages.PDL_EPILOGUE, _SM121, False, provenance=prov_5090, dest_override=dest
    )[1]
    rel_nv = engine.load_arch_tunings(dest, nv_t.NvidiaArchTuning, tag_types=nv_t.TAG_TYPES)
    assert (rel_nv["sm120"].pdl_epilogue, rel_nv["sm121"].pdl_epilogue) == (True, False)
    assert _load_json(dest)["sm121"]["provenance"]["pdl_epilogue"]["gpu"] == "RTX 5090"

    # 4. Whole legacy sub-dataclass patches are rejected (prevents inherits leak).
    whole_legacy, sm121_kv = (
        nv_t.ARCH_TUNINGS["sm120"].frozen,
        nv_t.ARCH_TUNINGS["sm121"],
    )
    bad_patches = (
        (
            "field mapping patch",
            lambda: engine.apply_stage_patch(sm121_kv, "frozen", whole_legacy),
        ),
        (
            "JSON scalar or sequence",
            lambda: engine.apply_stage_patch(sm121_kv, "frozen", {"rules": whole_legacy}),
        ),
        (
            "JSON scalar or sequence",
            lambda: engine.write_tuning_patch(dest, "sm121", "frozen", whole_legacy),
        ),
        (
            "field mapping patch",
            lambda: engine.write_stage_patch(
                nv_stages.FROZEN, _SM121, whole_legacy, dest_override=dest
            ),
        ),
    )
    for match, fn in bad_patches:
        _expect_error(match, fn, TypeError)


def test_v2_write_stage_patch_leaf_override_and_atomic_validation(tmp_path: Path) -> None:
    """Verify V2 child leaf default-override round-trips and failed provenance never mutates."""
    piper_t = nv_piper_stages.nv_tuning
    piper_dest = tmp_path / "piper_tuning.json"
    shutil.copy(piper_t.TUNING_DATA_PATH, piper_dest)
    sm89_t = AcceleratorTarget("cuda", "sm89")
    sm89_attn = piper_t.ARCH_TUNINGS["sm89"].attention
    assert sm89_attn.select(head_dim=64).maxnreg == 168
    cleared_entries = {
        **sm89_attn.entries,
        (64,): piper_t.WarpTileConfig(64, 64, 64, 4, 1, maxnreg=None),
    }
    cleared_table = piper_t.TraitTable(traits=("head_dim",), entries=cleared_entries)
    assert engine.write_stage_patch(
        nv_piper_stages.ATTENTION,
        sm89_t,
        cleared_table,
        provenance={"source": "autotuned", "gpu": "RTX 5090"},
        dest_override=piper_dest,
    )[1]
    rel_piper = piper_t.SCHEMA.load(piper_dest)
    assert rel_piper["sm89"].attention.select(head_dim=64).maxnreg is None
    assert rel_piper["sm80"].attention.select(head_dim=64).maxnreg == 168

    before_bad = piper_dest.read_text(encoding="utf-8")
    bad_wave = WaveSchedule(tiles=(WaveTile(TileConfig(32, 32, 16, 4, 1), wave_cost=1.0),))
    _expect_error(
        "hand-guessed costs are forbidden",
        lambda: engine.write_stage_patch(
            nv_piper_stages.MINMAX_SCORE,
            sm89_t,
            bad_wave,
            provenance={"source": "manual"},
            dest_override=piper_dest,
        ),
    )
    assert piper_dest.read_text(encoding="utf-8") == before_bad


# ---------------------------------------------------------------------------
# Spill probes, CUDA ptxas sidecars, precompile capture, and unaligned spills
# ---------------------------------------------------------------------------


def test_triton_spills_and_all_launched_spills_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify triton_spills and all_launched_spills warmup capture, SGPR flags, and guards."""
    clean, sgpr_lane = _make_compiled_amd(), _make_compiled_amd(sgpr=4, priv=0)
    priv_spill, spilling = _make_compiled_amd(sgpr=4, priv=16), _make_compiled_amd(vgpr=4)

    # All JITFunction probes force warmup=True (zero GPU launches, zero sync).
    seen_warmups, stub_run = _patch_jit_warmup(monkeypatch)
    jit_clean, jit_sgpr, jit_priv, jit_spill = (
        _FakeJit(clean, "jit_clean"),
        _FakeJit(sgpr_lane, "jit_sgpr"),
        _FakeJit(priv_spill, "jit_priv"),
        _FakeJit(spilling, "jit_spill"),
    )

    def _run_jits(*jits: _FakeJit) -> Callable[[], tuple[object, ...]]:
        return lambda: tuple(j.run(warmup=False) for j in jits)

    run_clean, run_sgpr = _run_jits(jit_clean), _run_jits(jit_sgpr)
    run_sgpr_spill, run_clean_spill = (
        _run_jits(jit_sgpr, jit_spill),
        _run_jits(jit_clean, jit_spill),
    )
    assert (
        engine.compiled_spills(sgpr_lane, include_amd_sgpr=True),
        engine.triton_spills(jit_spill, _run_jits(jit_spill)),
        engine.triton_spills(jit_sgpr, run_sgpr),
        engine.triton_spills(jit_priv, _run_jits(jit_priv)),
        engine.triton_spills(None, [run_clean, _run_jits(jit_spill)]),
    ) == (4, 4, 0, 16, 4)
    seen_warmups.clear()
    assert engine.triton_spills(jit_sgpr, run_sgpr_spill, include_amd_sgpr=True) == 4
    assert (seen_warmups, JITFunction.run is stub_run) == ([True], True)

    _expect_error(
        "did not launch", lambda: engine.triton_spills(jit_clean, lambda: None), RuntimeError
    )
    _expect_error("at least one probe", lambda: engine.triton_spills(jit_clean, []))
    _expect_error("non-empty", lambda: engine.triton_spills((), run_clean))
    _expect_error("JITFunction", lambda: engine.triton_spills(object(), run_clean), TypeError)
    _expect_error("JITFunction", lambda: engine.triton_spills((object(),), run_clean), TypeError)

    seen_warmups.clear()
    assert engine.all_launched_spills(_SM120, run_clean_spill) == 4
    assert (seen_warmups, JITFunction.run is stub_run) == ([True, True], True)

    # Filtering to a subset of kernels skips compiling/checking bystander kernels.
    seen_warmups.clear()
    assert (
        engine.all_launched_spills(
            _GFX1201,
            _run_jits(jit_clean, jit_sgpr, jit_spill),
            kernels=(jit_clean,),
            require_kernels=(jit_clean,),
        )
        == 0
    )
    assert seen_warmups == [True]
    assert (
        engine.all_launched_spills(
            _GFX1201,
            _run_jits(jit_clean, jit_sgpr, jit_spill),
            kernels=(jit_clean, jit_sgpr),
            require_kernels=(jit_clean, jit_sgpr),
        )
        == 4
    )
    _expect_error(
        "did not launch",
        lambda: engine.all_launched_spills(_GFX1201, run_sgpr, kernels=(jit_clean,)),
        RuntimeError,
    )
    assert (
        engine.all_launched_spills(_GFX1201, run_sgpr, kernels=(jit_clean,), allow_empty=True) == 0
    )

    # AMD auto-includes SGPR spills (unless overridden); CUDA does not.
    assert engine.all_launched_spills(_SM120, run_sgpr) == 0
    assert engine.all_launched_spills(_GFX1201, run_sgpr) == 4
    assert engine.all_launched_spills(_GFX1201, run_sgpr, include_amd_sgpr=False) == 0

    # require_kernels, zero-kernel guard, allow_empty, and empty-probe validation.
    req = (jit_clean, jit_spill)
    assert engine.all_launched_spills(_SM120, run_clean_spill, require_kernels=req) == 4
    _expect_error(
        "jit_sgpr",
        lambda: engine.all_launched_spills(
            _SM120, run_clean, require_kernels=(jit_clean, jit_sgpr)
        ),
        RuntimeError,
    )
    _expect_error(
        "did not launch any Triton/Gluon kernel",
        lambda: engine.all_launched_spills(_SM120, [run_clean, lambda: None]),
        RuntimeError,
    )
    assert engine.all_launched_spills(_SM120, [run_clean, lambda: None], allow_empty=True) == 0
    _expect_error("at least one probe", lambda: engine.all_launched_spills(_SM120, []))

    # During PrecompilePool capture, kernel filtering must still skip bystander kernels.
    seen_warmups.clear()
    captured_jits: list[str] = []

    def _capture_run(jit_self: _FakeJit, *_args: object, **_kwargs: object) -> None:
        captured_jits.append(jit_self.__name__)

    monkeypatch.setattr(JITFunction, "run", _capture_run)
    tok = _precompile._CAPTURING.set(True)
    try:
        assert (
            engine.all_launched_spills(
                _GFX1201,
                _run_jits(jit_clean, jit_sgpr, jit_spill),
                kernels=(jit_clean,),
            )
            == 0
        )
        _expect_error("JITFunction", lambda: engine.triton_spills(object(), run_clean), TypeError)
    finally:
        _precompile._CAPTURING.reset(tok)
    assert captured_jits == ["jit_clean"]


def test_cuda_ptxas_spill_sidecar_parsing_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CUDA spill detection parses ptxas logs, validates sidecars, and overrides n_spills."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    clean_line = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    spill_line = "128 bytes stack frame, 104 bytes spill stores, 96 bytes spill loads\n"
    assert _precompile._parse_ptxas_spill_stores("") is None
    assert _precompile._parse_ptxas_spill_stores(clean_line) == 0
    assert _precompile._parse_ptxas_spill_stores(clean_line + spill_line) == 104

    with knobs.cache.scope():
        knobs.cache.dir = str(tmp_path)
        assert _precompile.read_cuda_spill_stores("missing_hash") is None
        _precompile._write_cuda_spill_stores("clean_hash", 0)
        _precompile._write_cuda_spill_stores("spill_hash", 104)
        assert (
            _precompile.read_cuda_spill_stores("clean_hash"),
            _precompile.read_cuda_spill_stores("spill_hash"),
        ) == (0, 104)

        v = triton.__version__
        for bad_hash, content in (
            ("corrupt_hash", "{not valid json"),
            ("stale_ver", json.dumps({"triton_version": "0.0.0-old", "spill_store_bytes": 0})),
            ("bool_val", json.dumps({"triton_version": v, "spill_store_bytes": True})),
            ("neg_val", json.dumps({"triton_version": v, "spill_store_bytes": -4})),
        ):
            sidecar = tmp_path / bad_hash / _precompile._PTXAS_SPILL_SIDECAR
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(content, encoding="utf-8")
            assert _precompile.read_cuda_spill_stores(bad_hash) is None

        cuda_meta = SimpleNamespace(target=SimpleNamespace(backend="cuda"), global_scratch_size=0)

        def _make_cuda_compiled(cache_hash: str, n_spills: int) -> SimpleNamespace:
            return SimpleNamespace(
                hash=cache_hash, metadata=cuda_meta, n_spills=n_spills, src=None, asm={}
            )

        clean_cuda = _make_cuda_compiled("clean_hash", 2)
        spill_cuda = _make_cuda_compiled("spill_hash", 0)
        _patch_jit_warmup(monkeypatch)
        jit_clean_cuda = _FakeJit(clean_cuda, "clean_cuda")
        jit_spill_cuda = _FakeJit(spill_cuda, "spill_cuda")
        assert engine.triton_spills(jit_clean_cuda, lambda: jit_clean_cuda.run(warmup=False)) == 0
        assert engine.triton_spills(jit_spill_cuda, lambda: jit_spill_cuda.run(warmup=False)) == 104

        # Warp-specialized Gluon kernels expand num_warps (8 -> 12); recover pre-WS num_warps.
        seen_opts: list[dict[str, object]] = []

        def _fake_compile(_src: object, *, target: object, options: dict[str, object]) -> object:
            del target
            seen_opts.append(dict(options))
            sys.stdout.write(clean_line)
            return SimpleNamespace(hash="ws_hash", name="ws_kernel")

        ws_meta = SimpleNamespace(
            target=GPUTarget("cuda", 120, 32),
            num_warps=12,
            _asdict=lambda: {"num_warps": 12, "num_stages": 3},
        )
        ws_asm = {"glir": 'module attributes {"ttg.num-warps" = 8 : i32} {}'}
        ws_compiled = SimpleNamespace(
            hash="ws_hash", metadata=ws_meta, n_spills=0, src=object(), asm=ws_asm
        )
        monkeypatch.setattr(triton, "compile", _fake_compile)
        assert _precompile.cuda_spill_stores(ws_compiled) == 0
        assert len(seen_opts) == 1
        assert seen_opts[0]["num_warps"] == 8


@triton.jit
def _noop_ast_probe_kernel(x_ptr, block: tl.constexpr):
    offs = tl.arange(0, block)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs))


def test_precompile_capture_intercepts_triton_compile_ast_source(tmp_path: Path) -> None:
    """Verify PrecompilePool._capture intercepts triton.compile(ASTSource) and reuses sidecars."""
    sig, consts = {"x_ptr": "*fp32"}, {"block": 32}

    def _compile_probe() -> object:
        return triton.compile(
            ASTSource(_noop_ast_probe_kernel, sig, consts, {(0,): [["tt.divisibility", 16]]}),
            target=GPUTarget("cuda", 89, 32),
            options={"num_warps": 1, "num_stages": 1},
        )

    with knobs.cache.scope():
        knobs.cache.dir = str(tmp_path)
        pool = _precompile.PrecompilePool(max_workers=2)
        results: list[object] = []
        jobs = pool._capture(
            [lambda: results.append(_compile_probe()), lambda: results.append(_compile_probe())],
            skip_errors=(),
        )
        assert (results, len(jobs)) == ([None, None], 1)
        assert (jobs[0].qualname, jobs[0].signature) == ("_noop_ast_probe_kernel", sig)

        if sys.platform == "linux":
            assert _precompile._compile_one(jobs[0]) is True
            assert _precompile.read_cuda_spill_stores(jobs[0].cache_hash) == 0
            assert pool._capture([_compile_probe], skip_errors=()) == []
            compiled = _compile_probe()
            assert compiled is not None
            assert getattr(compiled, "hash", None) == jobs[0].cache_hash
            assert engine.compiled_spills(compiled) == 0


def test_unaligned_spills_widens_strides_strips_attrs_and_applies_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unaligned_spills widens i32/==1 strides, strips attrs, and handles variants."""
    recorded: list[tuple[dict[str, Any], dict[Any, Any], dict[Any, Any], dict[str, Any]]] = []

    class _FakeKernel:
        params = tuple(
            SimpleNamespace(name=n, is_constexpr=(n == "block_k"))
            for n in ("x_ptr", "opt_ptr", "stride_x", "stride_unit", "n", "block_k")
        )
        ASTSource = staticmethod(lambda _fn, s, c, a: (dict(s), dict(c), dict(a)))

    sig_in = {
        "x_ptr": "*bf16",
        "opt_ptr": "constexpr",
        "stride_x": "i32",
        "stride_unit": "constexpr",
        "n": "i32",
        "block_k": "constexpr",
    }
    div16 = [["tt.divisibility", 16]]
    fake_cap = _precompile.CapturedKernelAST(
        _FakeKernel,
        sig_in,
        {(1,): None, (3,): 1, (5,): 32},
        {(0,): div16, (2,): div16},
        GPUTarget("cuda", 120, 32),
        {"num_warps": 4},
    )

    def _fake_compile(
        src: tuple[Any, Any, Any], *, target: object, options: dict[str, Any]
    ) -> dict[str, Any]:
        del target
        recorded.append((src[0], src[1], src[2], dict(options)))
        return {"spills": 16 if src[1].get((5,)) == 64 else 0}

    monkeypatch.setattr(engine, "capture_kernel_asts", lambda _fn, kernels=None: [fake_cap])
    monkeypatch.setattr(engine.triton, "compile", _fake_compile)
    monkeypatch.setattr(
        engine, "compiled_spills", lambda c, include_amd_sgpr=False: int(c["spills"])
    )

    variants = (({}, {}), ({"opt_ptr": "*i32"}, {"block_k": 64}))
    sp = engine.unaligned_spills(_SM120, lambda: None, keep_ptr_div16=True, variants=variants)
    assert (sp, len(recorded)) == (16, 2)

    sig0, const0, attrs0, opts0 = recorded[0]
    assert (sig0["stride_x"], sig0["stride_unit"], sig0["n"]) == ("i64", "i64", "i32")
    assert ((3,) in const0, const0[(1,)], const0[(5,)]) == (False, None, 32)
    assert (attrs0, opts0) == ({(0,): div16}, {"num_warps": 4})

    sig1, const1, attrs1, _ = recorded[1]
    assert (sig1["opt_ptr"], (1,) in const1, const1[(5,)], attrs1) == (
        "*i32",
        False,
        64,
        {(0,): div16},
    )

    recorded.clear()
    engine.unaligned_spills(_SM120, lambda: None, keep_ptr_div16=False)
    assert recorded[0][2] == {}

    monkeypatch.setattr(engine, "capture_kernel_asts", lambda _fn, kernels=None: [])
    _expect_error(
        "without invoking target kernels",
        lambda: engine.unaligned_spills(_SM120, lambda: None),
        RuntimeError,
    )


# ---------------------------------------------------------------------------
# Tournament engine: rejections, anchor/refine screening, budgets, and precompile
# ---------------------------------------------------------------------------


def test_tune_stage_tracks_rejections_clones_refs_and_memoizes_spills(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify screening catches expected skips, checks all runners, clones refs, and memoizes."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    buf = torch.zeros(4, dtype=torch.float32)
    c_prod, c_spilling = _SampleCfg(16, 2), _SampleCfg(128, 8)

    def _inplace(cfg: _SampleCfg) -> torch.Tensor:
        if cfg.bm == 99:
            raise engine.UnsupportedCandidateError("unsupported tile")
        buf.fill_(5.0 if cfg.bm == 32 else 1.0)
        return buf

    def _second(cfg: _SampleCfg) -> torch.Tensor:
        return torch.full((4,), 9.0 if cfg.bm == 64 else 1.0, dtype=torch.float32)

    defn = _make_stage(
        "synthetic.stage",
        shapes=((128, 16),),
        prod_cfg=lambda _a, _s: c_prod,
        space=_sample_space(((16, 2), (32, 2), (64, 4), (128, 8), (99, 2))),
    )
    harness = engine.StageHarness(
        runners=lambda _s: [_inplace, _second], spills=lambda _s, c: 8 if c == c_spilling else 0
    )
    opts = engine.TournamentConfig(require_zero_spill=True, coarse_anchor_only=False)
    report = engine.tune_stage(defn, harness, _SM120, opts, bench_fn=_const_bench)
    assert report.results[0].winner == c_prod
    assert dict(report.results[0].rejected) == {"parity": 2, "spill": 1, "unsupported": 1}
    assert "rej=parity:2,spill:1,unsupported:1" in engine.format_report(report)

    json_path = tmp_path / "run.json"
    stages_out = [engine.report_to_dict(report, stage_id="synthetic.stage", rules=[c_prod])]
    engine.write_json_run(
        json_path, target=_SM120, gpu_name="Fake GPU", opts=opts, stages=stages_out
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["environment"]["architecture"] == "sm120"
    assert payload["stages"][0]["results"][0]["rejected"]["parity"] == 2
    assert payload["stages"][0]["rules"] == [{"bm": 16, "warps": 2}]

    one_probe = (engine.FixedCandidate(c_prod, reason="probe"),)
    broken_defn = _make_stage("synthetic.broken", shapes=((128, 16),), space=one_probe)
    broken_harness = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.zeros(1),
        spills=lambda _s, _c: (_ for _ in ()).throw(RuntimeError("Spill probe did not launch")),
    )
    _expect_error(
        "did not launch",
        lambda: engine.tune_stage(broken_defn, broken_harness, _SM120, bench_fn=_const_bench),
        RuntimeError,
    )

    spill_calls: list[tuple[int, _SampleCfg]] = []
    memo_shapes = ((128, 8), (128, 16), (128, 64), (256, 8), (256, 64))
    memo_defn = _make_stage(
        "synthetic.memo", shapes=memo_shapes, space=one_probe, spill_key=lambda s, c: (s[0], c)
    )
    memo_h = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.zeros(1),
        spills=lambda s, c: (spill_calls.append((s[0], c)), 0)[1],
    )
    engine.tune_stage(memo_defn, memo_h, _SM120, bench_fn=_const_bench)
    assert spill_calls == [(128, c_prod), (256, c_prod)]


def test_max_spill_bytes_benchmarking_context_and_provenance_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-stage spill budget, is_benchmarking() contextvar, and provenance status."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    c_clean, c_budget, c_over = _SampleCfg(16, 2), _SampleCfg(32, 4), _SampleCfg(64, 8)
    spills_map, lat_map = (
        {c_clean: 0, c_budget: 24, c_over: 32},
        {c_clean: 5.0, c_budget: 2.0, c_over: 1.0},
    )
    seen_bench, last_cfg = [], []

    def _runner(cfg: _SampleCfg) -> torch.Tensor:
        seen_bench.append(engine.is_benchmarking())
        last_cfg.append(cfg)
        return torch.ones(4, dtype=torch.float32)

    def _ctx_bench(fn: object, _w: int, _r: int) -> float:
        assert callable(fn)
        assert engine.is_benchmarking() is True
        fn()
        return lat_map[last_cfg[-1]]

    defn = _make_stage(
        "synthetic.spill_budget",
        space=_sample_space(((16, 2), (32, 4), (64, 8))),
        max_spill_bytes=24,
    )
    assert engine.is_benchmarking() is False
    h = engine.StageHarness(runners=lambda _s: _runner, spills=lambda _s, c: spills_map[c])
    rep = engine.tune_stage(
        defn, h, _SM120, engine.TournamentConfig(require_zero_spill=True), bench_fn=_ctx_bench
    )
    assert engine.is_benchmarking() is False
    assert (rep.results[0].winner, dict(rep.results[0].rejected)) == (c_budget, {"spill": 1})
    assert set(seen_bench) == {False, True}

    src_hash = engine.compute_source_hash(nv_stages.nv_tuning)
    assert src_hash is not None
    assert (len(src_hash), engine.compute_source_hash(nv_stages.nv_tuning)) == (12, src_hash)
    prov = engine.make_provenance(
        gpu_name="Fake GPU",
        target=_SM120,
        source_hash=src_hash,
        require_zero_spill=True,
        cuda_graph=True,
    )
    assert (prov["src_hash"], prov["zero_spill"], prov["cuda_graph"]) == (src_hash, True, True)
    statuses = engine.stage_provenance_status("sm120", selectors=["trellis_kv.frozen"])
    assert (len(statuses), statuses[0]["stage_id"]) == (1, "trellis_kv.frozen")
    assert statuses[0]["status"] in ("FRESH", "STALE", "MANUAL", "INHERITED")


def test_anchor_coarse_no_anchor_and_refine_all_runners_screening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify anchor coarse parity in fine, coarse_anchor_only=False, Refine all-runners, cache."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def _run_screen(
        stage_id: str,
        target: AcceleratorTarget,
        num_runners: int,
        latencies: Callable[[int, _SampleCfg], float],
        *,
        top_k: int = 1,
        bad_output: tuple[int, _SampleCfg] | None = None,
        **stage_kw: Any,
    ) -> tuple[engine.ShapeResult[Any, _SampleCfg], list[tuple[int, _SampleCfg]]]:
        calls, runners, bench = _make_multi_runner_bench(
            num_runners, latencies, bad_output=bad_output
        )
        defn = _make_stage(stage_id, backends=(target.backend,), **stage_kw)
        opts = engine.TournamentConfig(coarse_anchor_only=True, top_k=top_k)
        rep = engine.tune_stage(
            defn, engine.StageHarness(runners=lambda _s: runners), target, opts, bench_fn=bench
        )
        return rep.results[0], calls

    # 1. Anchor-first coarse cuts runner calls yet enforces full multi-runner parity in fine.
    c_prod, c_bad = _SampleCfg(16, 2), _SampleCfg(32, 2)
    c_fast, c_slow = _SampleCfg(64, 4), _SampleCfg(128, 8)
    lat1 = {c_prod: 10.0, c_bad: 2.0, c_fast: 5.0, c_slow: 20.0}
    s1_kw = {"shapes": ((128, 16),), "prod_cfg": lambda _a, _s: c_prod}
    res1, calls1 = _run_screen(
        "synthetic.anchor",
        _SM120,
        3,
        lambda _i, c: lat1[c],
        top_k=2,
        bad_output=(0, c_bad),
        space=_sample_space(((16, 2), (32, 2), (64, 4), (128, 8))),
        **s1_kw,
    )
    assert (res1.winner, dict(res1.rejected)) == (c_fast, {"parity": 1})
    assert [idx for idx, cfg in calls1 if cfg == c_slow] == [1, 1]

    # 2. StageDefinition(coarse_anchor_only=False) prevents anchor-tie drops across regimes.
    cfg_a, cfg_b = _SampleCfg(16, 2), _SampleCfg(32, 4)
    times2 = {(0, cfg_a): 1.0, (0, cfg_b): 4.0, (1, cfg_a): 2.0, (1, cfg_b): 1.9}
    s2_kw = {"shapes": (0,), "space": _sample_space(((16, 2), (32, 4)))}
    res2, calls2 = _run_screen(
        "synthetic.no_anchor",
        _GFX1201,
        2,
        lambda i, c: times2[(i, c)],
        coarse_anchor_only=False,
        **s2_kw,
    )
    assert res2.winner == cfg_a
    assert {0, 1}.issubset({idx for idx, _ in calls2})

    # 3. Anchor-only coarse still screens Refine seeds + neighbors across ALL runners.
    c_king, c_global, c_slow3 = _SampleCfg(32, 2), _SampleCfg(32, 4), _SampleCfg(64, 2)
    base_lat = {_SampleCfg(16, 2): 20.0, _SampleCfg(16, 4): 18.0, c_king: 10.0, c_slow3: 50.0}
    refine_fam = engine.CandidateFamily(
        _SampleCfg, axes={"bm": (16, 32, 64), "warps": engine.Refine((2, 4), coarse=2)}
    )
    res3, calls3 = _run_screen(
        "synthetic.refine_all_runners",
        _SM120,
        3,
        lambda i, c: (12.0 if i == 1 else 2.0) if c == c_global else base_lat[c],
        space=(refine_fam,),
        coarse_anchor_only=True,
        **s1_kw,
    )
    assert res3.winner == c_global
    assert {idx for idx, cfg in calls3 if cfg == c_slow3} == {1}
    assert {idx for idx, cfg in calls3 if cfg == c_global} == {0, 1, 2}

    # 4. PrecompilePool(max_workers=1) no-op & ephemeral_triton_cache env/knob isolation.
    with engine.PrecompilePool(max_workers=1) as pool:
        assert pool.precompile([lambda: None]) == 0

    def _env_state() -> tuple[object, ...]:
        return (
            os.environ.get("TRITON_CACHE_DIR"),
            knobs.cache.dir,
            os.environ.get("TRITON_STORE_BINARY_ONLY"),
            knobs.compilation.store_binary_only,
        )

    orig = _env_state()
    with engine.ephemeral_triton_cache(store_binary_only=True) as tmp_cache:
        assert tmp_cache.is_dir()
        assert (os.environ["TRITON_CACHE_DIR"], str(knobs.cache.dir)) == (
            str(tmp_cache),
            str(tmp_cache),
        )
        if orig[2] is None:
            assert (
                os.environ["TRITON_STORE_BINARY_ONLY"],
                knobs.compilation.store_binary_only,
            ) == ("1", True)
    assert not tmp_cache.exists()
    assert _env_state() == orig


def test_tune_stage_materializes_runners_before_precompile_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fixture prep runs outside capture, releases per shape, and batches compile."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner_capturing, probe_capturing, compiled_batches = [], [], []
    seen_hash_sets: list[set[str] | None] = []
    live, peak = 0, 0

    class _FakePool:
        def capture(
            self, probes: Any, *, skip_errors: Any = (), seen_hashes: set[str] | None = None
        ) -> list[str]:
            _ = skip_errors
            seen_hash_sets.append(seen_hashes)
            tok = _precompile._CAPTURING.set(True)
            try:
                for probe in probes:
                    probe()
            finally:
                _precompile._CAPTURING.reset(tok)
            return ["job"]

        def compile(self, jobs: Any) -> int:
            compiled_batches.append(len(jobs))
            return len(jobs)

    class _FixtureToken:
        pass

    def _on_release() -> None:
        nonlocal live
        live -= 1

    def _runners(shape: int) -> Any:
        nonlocal live, peak
        runner_capturing.append(_precompile.is_capturing())
        token = _FixtureToken()
        live += 1
        peak = max(peak, live)
        weakref.finalize(token, _on_release)

        def _run(cfg: _ValCfg, _tok: _FixtureToken = token) -> torch.Tensor:
            _ = _tok
            probe_capturing.append(_precompile.is_capturing())
            return torch.tensor([float(shape + cfg.val)])

        return _run

    monkeypatch.setattr(triton.testing, "do_bench", lambda fn, **_kw: (fn(), 1.0)[1])
    defn = _make_stage(
        "test.precompile_order",
        backends=("hip",),
        shapes=(64, 128),
        space=(engine.CandidateFamily(_ValCfg, axes={"val": (1, 2)}),),
        spill_key=lambda s, c: (s, c),
        prepare=lambda _d, _t: engine.StageHarness(runners=_runners),
    )
    report = engine.tune_stage(
        defn,
        engine.StageHarness(runners=_runners),
        _GFX1201,
        engine.TournamentConfig(compile_workers=2),
        compile_pool=_FakePool(),  # type: ignore[arg-type]
    )
    assert len(report.results) == 2
    assert all(not s for s in runner_capturing)
    assert (peak, compiled_batches, len(seen_hash_sets)) == (1, [2], 2)
    assert seen_hash_sets[0] is not None
    assert seen_hash_sets[0] is seen_hash_sets[1]
    assert set(probe_capturing) == {False, True}


def test_prod_rejection_records_reason_warns_in_report_and_blocks_write_on_parity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify prod rejections are surfaced loudly and parity failures refuse ``--write``."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    c_prod, c_alt = _SampleCfg(16, 2), _SampleCfg(32, 4)
    space = _sample_space(((16, 2), (32, 4)))

    # 1. Spill rejection on prod is recorded in ShapeResult, format_report, and report_to_dict.
    base_kw: dict[str, Any] = {
        "shapes": ((64, 16),),
        "space": space,
        "prod_cfg": lambda _a, _s: c_prod,
    }
    spill_defn = _make_stage("synthetic.prod_spill", **base_kw)
    spill_h = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.ones(2), spills=lambda _s, c: 16 if c == c_prod else 0
    )
    zero_opts = engine.TournamentConfig(require_zero_spill=True)
    spill_rep = engine.tune_stage(spill_defn, spill_h, _SM120, zero_opts, bench_fn=_const_bench)
    r0 = spill_rep.results[0]
    assert (r0.winner, r0.prod_ms, r0.prod_rejected) == (c_alt, None, "spill(16B>0B)")
    formatted = engine.format_report(spill_rep)
    assert "REJECTED:spill(16B>0B)" in formatted
    assert "[WARN] prod rejected on (64, 16) (spill(16B>0B))" in formatted
    ser = engine.report_to_dict(spill_rep, stage_id=spill_defn.stage_id)
    assert ser["results"][0]["prod_rejected"] == "spill(16B>0B)"

    # 2. Parity rejection on prod refuses --write and exits non-zero without touching files.
    write_called = [False]
    monkeypatch.setattr(
        cli_main,
        "write_stage_rules",
        lambda *_a, **_k: (write_called.__setitem__(0, True), ("", True))[1],
    )
    parity_defn = _make_stage(
        "synthetic.prod_parity",
        tuning=nv_stages.nv_tuning,
        rules_field="tail",
        build_rules=lambda rep: tuple(r.winner for r in rep.results),
        validate_candidate=lambda _t, _s, _c: None,
        **base_kw,
    )
    parity_h = engine.StageHarness(
        runners=lambda _s: lambda c: torch.zeros(2) if c == c_prod else torch.ones(2),
        check=lambda _ref, out: bool((out == 1.0).all()),
    )
    no_spill_opts = engine.TournamentConfig(require_zero_spill=False)
    parity_rep = engine.tune_stage(
        parity_defn, parity_h, _SM120, no_spill_opts, bench_fn=_const_bench
    )
    assert parity_rep.results[0].prod_rejected == "parity"
    with pytest.raises(SystemExit) as exc_info:
        cli_main._emit_stage_result(
            parity_defn, parity_rep, _SM120, write=True, provenance={"source": "autotuned"}
        )
    assert (exc_info.value.code, write_called[0]) == (1, False)
    out = capsys.readouterr().out
    assert "[REFUSED WRITE]" in out
    assert "prod failed parity" in out


# ---------------------------------------------------------------------------
# Declarative search spaces, StageDefinition guards, plugins, and coverage
# ---------------------------------------------------------------------------


def test_declarative_search_space_schema_refine_legality_and_stage_guards() -> None:
    """Verify schema checks, Refine legality, StageDefinition guards, and lossy roundtrip."""

    # 1. Fail-fast schema validation on CandidateFamily, Refine, Guard, FixedCandidate.
    def _bad_fam(match: str, axes: dict[Any, Any], **kw: Any) -> None:
        _expect_error(match, lambda: engine.CandidateFamily(_SampleCfg, axes=axes, **kw))

    _bad_fam("unknown field", {"bm": 16, "warps": 2, "typo": 1})
    _bad_fam("missing required", {"bm": (16, 32)})
    _bad_fam("duplicate field", {"bm": 16, ("bm", "warps"): ((16, 2),)})
    _bad_fam("both axes and derive", {"bm": 16, "warps": 2}, derive={"warps": lambda _t, _s, _f: 2})
    _bad_fam("immutability", {"bm": [16, 32], "warps": 2})
    _bad_fam("2-tuples", {("bm", "warps"): ((16, 2, 3),)})
    _expect_error("not in values", lambda: engine.Refine((4, 6, 8), coarse=10))
    _expect_error("non-empty", lambda: engine.Guard("   ", lambda _t, _s: True))
    _expect_error("non-empty", lambda: engine.FixedCandidate(None, reason=""))

    # 2. Coupled axes + Refine + ValueError-only legality filter + non-ValueError bug crash.
    guard = engine.Guard("not (bm=32 and pdl=True)", lambda _t, _s, c: not (c.bm == 32 and c.pdl))
    axes = {"bm": (16, 32), "warps": engine.Refine((1, 2, 4, 8), coarse=4), "pdl": (False, True)}
    space = (engine.CandidateFamily(_SampleCfg, axes=axes, where=(guard,)),)

    def _legality(_t: AcceleratorTarget, _s: int, cfg: _SampleCfg) -> None:
        if cfg.bm == 16 and cfg.warps > 4:
            raise ValueError("bm=16 does not support >4 warps")

    core, exps = engine.expand_coarse_space(space, _SM120, 128, validator=_legality)
    assert core == [_SampleCfg(16, 4, False), _SampleCfg(16, 4, True), _SampleCfg(32, 4, False)]
    assert (exps[0].raw_count, exps[0].legal_count, len(exps[0].candidates)) == (4, 4, 3)

    refined = engine.expand_refine_space(
        space, _SM120, 128, [_SampleCfg(16, 2, False)], validator=_legality
    )
    assert refined == [_SampleCfg(16, 1, False), _SampleCfg(16, 2, False), _SampleCfg(16, 4, False)]

    def _buggy(_t: AcceleratorTarget, _s: int, _c: _SampleCfg) -> None:
        raise TypeError("unexpected internal bug")

    _expect_error(
        "unexpected internal bug",
        lambda: engine.expand_coarse_space(space, _SM120, 128, validator=_buggy),
        TypeError,
    )

    # 3. Dead active family, production coverage drift, and lossy round-trip fail validation.
    nv_t = nv_stages.nv_tuning
    dead_fam = engine.CandidateFamily(
        nv_t.TailConfig,
        axes={"bm": 16, "bn": 32, "warps": 4, "stages": 2},
        where=(engine.Guard("impossible", lambda _t, _s, _c: False),),
    )
    dead_stage = _make_stage(
        "synthetic.dead_family",
        tuning=nv_t,
        rules_field=None,
        shapes=((128, 16),),
        space=(engine.FixedCandidate(nv_t.TailConfig(16, 32, 4, 2), reason="base"), dead_fam),
    )
    drift_fam = engine.CandidateFamily(
        nv_t.ReduceConfig, axes={"block_s": (4, 8, 16, 32), "warps": (1, 2)}
    )
    drift_stage = _make_stage(
        "synthetic.prod_drift",
        tuning=nv_t,
        rules_field="reduce",
        shapes=(4, 8, 16, 32),
        space=(drift_fam,),
        prod_cfg=lambda arch, sk: nv_t.match_split_k_rule(
            arch.reduce.rules, has_frozen=True, split_k=sk
        ),
        build_rules=nv_stages.build_reduce_rules,
        candidate_rule=lambda sk, c: nv_t.ReduceRule(max_split_k=sk, cfg=c),
    )
    lossy_reduce = engine.replace(
        nv_stages.REDUCE,
        build_rules=lambda rep: (nv_t.ReduceRule(cfg=rep.results[-1].winner),),
    )
    for match, stg in (
        ("produced 0 legal kept candidates", dead_stage),
        ("outside the declared search space", drift_stage),
        ("round-trip mismatch", lossy_reduce),
    ):
        _expect_error(match, lambda s=stg: engine.validate_stage_space(s))

    # 4. StageDefinition constructor guards for rules_field / patch_field / candidate_* / smooths.
    ident, noop_val, empty_r = (lambda _s, c: c), (lambda _t, _s, _c: None), (lambda _r: ())
    prep_kw = {"tuning": nv_t, "rules_field": "reduce"}
    both_kw = {"tuning": nv_t, "rules_field": "reduce", "patch_field": "pdl_epilogue"}

    def _bad_stage(match: str, **kw: Any) -> None:
        _expect_error(match, lambda: _make_stage("test.guard", **kw))

    _bad_stage("at most one", **prep_kw, candidate_rule=ident, validate_candidate=noop_val)
    _bad_stage("writable tuning", tuning=nv_t, rules_field=None, candidate_rule=ident)
    _bad_stage("build_rules", **prep_kw, candidate_rule=ident)
    _bad_stage("candidate_rule or validate_candidate", **prep_kw, build_rules=empty_r)
    _bad_stage("smooths_rules requires rules_field", smooths_rules=True)
    _bad_stage(
        "at most one of rules_field and patch_field",
        **both_kw,
        build_rules=empty_r,
        candidate_rule=ident,
    )
    _bad_stage("build_patch", tuning=nv_t, patch_field="pdl_epilogue", candidate_patch=ident)
    _bad_stage(
        "writable tuning and patch_field", tuning=nv_t, patch_field=None, candidate_patch=ident
    )


_REGISTERED_AUTOTUNE_OPS: tuple[str, ...] = tuple(
    sorted({defn.stage_id.split(".", 1)[0] for defn in engine.discover_plugins()})
)


@pytest.mark.parametrize("op_name", _REGISTERED_AUTOTUNE_OPS)
def test_registered_autotune_search_spaces_are_valid_on_cpu(op_name: str) -> None:
    """Exhaustively validate every registered stage's search space for ``op_name`` on CPU."""
    op_stages = [d for d in engine.discover_plugins() if d.stage_id.split(".", 1)[0] == op_name]
    assert op_stages

    by_backend: dict[str, list[str]] = {}
    for defn in op_stages:
        assert defn.is_writable, f"Registered autotune stage {defn.stage_id!r} must be writable"
        engine.validate_stage_space(defn)
        for backend in defn.backends:
            by_backend.setdefault(backend, []).append(defn.stage_id)
        if defn.tuning is not None:
            feature_pkg = defn.tuning.__name__.rsplit(".", 2)[0]
            contracts_mod = importlib.import_module(f"{feature_pkg}.contracts")
            allowed = contracts_mod.SHARED_STAGES | getattr(
                defn.tuning, "VENDOR_STAGES", frozenset()
            )
            stage_key = defn.target_field or defn.stage_name
            assert stage_key in allowed, (
                f"{defn.stage_id!r} ({stage_key!r}) not in {sorted(allowed)}"
            )
            archs = tuple(defn.tuning.ARCH_TUNINGS)
            for arch in (archs[0],) if len(archs) == 1 else (archs[0], archs[-1]):
                tgt = AcceleratorTarget(defn.backends[0], arch)
                desc = engine.describe_stage_space(defn, tgt)
                assert f"=== {defn.stage_id} " in desc
                assert "outside: shape=" not in desc
                assert "Production coverage: " in desc
                cov_line = next(
                    line.strip() for line in desc.splitlines() if "Production coverage:" in line
                )
                frac = cov_line.split("Production coverage:", 1)[1].strip().split(" ", 1)[0]
                lhs, rhs = frac.split("/")
                assert int(lhs) == int(rhs), cov_line
                assert int(rhs) >= 1, cov_line

    for backend, expected_ids in sorted(by_backend.items()):
        probe = _SM120 if backend == "cuda" else _GFX1201
        assert [s.stage_id for s in engine.select_stages([op_name], target=probe)] == expected_ids


def test_registered_autotune_coverage_cli_pdl_and_registry_guards() -> None:
    """Verify global & leaf coverage, CLI zero-spill defaults, PDL invariants, registry guards."""
    partial_frozen = engine.replace(nv_stages.FROZEN, shapes=((128, 16),))
    assert "28 coarse / 132 total candidates" in engine.describe_stage_space(partial_frozen, _SM120)

    coverage = engine.stage_coverage_summary()
    assert coverage
    assert all(status == "writable" for _, _, status in coverage), coverage

    leaf_rows = engine.leaf_coverage_summary()
    assert leaf_rows
    by_leaf = {(label, sec, fld): status for label, sec, fld, status in leaf_rows}
    assert set(by_leaf.values()) == {"writable", "invariant", "untuned"}
    present_leaves = {fld for _, _, fld, _ in leaf_rows}
    stale_invariants = _registry._INVARIANT_LEAF_FIELDS - present_leaves
    assert not stale_invariants, f"Prune stale _INVARIANT_LEAF_FIELDS: {sorted(stale_invariants)}"
    for key, expected in (
        (("attention/_trellis_kv/_nvidia", "frozen", "rules"), "writable"),
        (("attention/_qkv_prepare/_nvidia", "pdl_max_tokens", "limit"), "writable"),
        (("ops/_conv3d/convrot/int8/_nvidia", "preparation", "block_size"), "writable"),
        (("ops/_conv3d/convrot/int8/_amd", "convolution", "tiles"), "writable"),
        (("ops/_linear/convrot/trellis/_nvidia", "gemm_max_rows", "limit"), "writable"),
        (("ops/_moe/_nvidia", "int8_gemv", "warps_n"), "writable"),
        (("ops/_moe/_nvidia", "trellis_gemm", "tiles"), "writable"),
        (("ops/_linear/convrot/trellis/_nvidia", "gemv_max_rows", "limit"), "writable"),
        (("attention/_trellis_kv/_nvidia", "encoder", "l2_budget_mb"), "untuned"),
    ):
        assert by_leaf[key] == expected

    parser = cli_main._build_parser()
    for argv, exp_zero in (
        (["moe"], True),
        (["moe", "--write"], True),
        (["moe", "--require-zero-spill"], True),
        (["moe", "--write", "--allow-spills"], False),
    ):
        assert parser.parse_args(argv).require_zero_spill is exp_zero

    pdl_stages = [s for s in engine.discover_plugins() if "pdl" in s.stage_id]
    assert {"qkv_prepare.pdl_max_tokens", "trellis_kv.pdl_epilogue"} <= {
        s.stage_id for s in pdl_stages
    }
    for stage in pdl_stages:
        assert stage.use_cuda_graph is True, stage.stage_id
        assert stage.cold_l2 is True, stage.stage_id

    _expect_error("Duplicate", lambda: engine.register_stage(nv_stages.FROZEN))
    _expect_error(
        "no attribute",
        lambda: engine.register_stage(
            _make_stage(
                "synthetic.bad_attr",
                tuning=nv_stages.nv_tuning,
                rules_field="does_not_exist",
                shapes=lambda _t: [(128, 16)],
            )
        ),
    )
    _expect_error(
        "Unknown selector", lambda: engine.select_stages(["nonexistent_op"], target=_GFX1201)
    )


def test_autotune_plugin_layout_matches_stage_divergence() -> None:
    """Enforce deterministic 1-file vs. vendor subpackage layout across all autotune ops."""
    autotune_root = _REPO_ROOT / "scripts" / "autotune"
    by_op: dict[str, list[engine.StageDefinition[object, object]]] = {}
    for defn in engine.discover_plugins():
        by_op.setdefault(defn.op, []).append(defn)

    def _mod_stages(mod_name: str) -> list[engine.StageDefinition[object, object]]:
        return [
            v
            for v in vars(importlib.import_module(mod_name)).values()
            if isinstance(v, engine.StageDefinition)
        ]

    offenders: dict[str, list[str]] = {}
    for op, stages in sorted(by_op.items()):
        cfg_cls = {
            e.cfg_cls for s in stages for e in s.space if isinstance(e, engine.CandidateFamily)
        }
        needs_pkg = len({s.stage_id for s in stages}) > 1 or any(
            c.__name__.startswith(("Nvidia", "Amd")) for c in cfg_cls
        )
        flat_path, pkg_dir, issues = autotune_root / f"{op}.py", autotune_root / op, []
        if not needs_pkg:
            if not flat_path.is_file() or pkg_dir.is_dir():
                issues.append(f"single-stage op must live in scripts/autotune/{op}.py")
            elif missing := [
                s.stage_id
                for s in stages
                if id(s) not in {id(x) for x in _mod_stages(f"scripts.autotune.{op}")}
            ]:
                issues.append(f"stages not bound on scripts.autotune.{op}: {missing}")
        elif not pkg_dir.is_dir() or flat_path.is_file():
            issues.append(f"multi-stage/vendor-divergent op must live in scripts/autotune/{op}/")
        else:
            v_ids: dict[str, set[int]] = {}
            for vendor, backend in (("amd", "hip"), ("nvidia", "cuda")):
                if (pkg_dir / f"{vendor}.py").is_file():
                    vs = _mod_stages(f"scripts.autotune.{op}.{vendor}")
                    v_ids[backend] = {id(st) for st in vs}
                    issues.extend(
                        f"{vendor}.py registered {st.stage_id} with backends={st.backends!r}"
                        for st in vs
                        if st.backends != (backend,) or st.op != op
                    )
            issues.extend(
                f"{s.stage_id} ({s.backends}) not in scripts/autotune/{op}/{{amd,nvidia}}.py"
                for s in stages
                if len(s.backends) != 1 or id(s) not in v_ids.get(s.backends[0], set())
            )
        if issues:
            offenders[op] = issues
    assert not offenders, offenders


def _pick_synthetic_winner(core: list[Any], idx: int, mode: str, rng: random.Random) -> Any:
    pick = {
        "first": 0,
        "last": -1,
        "alt": idx % min(2, len(core)),
        "ramp": idx % len(core),
        "mod3": (idx * 7 + 3) % len(core),
    }
    return core[pick[mode]] if mode in pick else rng.choice(core)


def test_lossless_rule_stages_roundtrip_varied_nonconstant_winners() -> None:
    """Verify rules_field stages validate (and lossless stages round-trip) synthetic winners."""
    lossless_checked, smoothed_checked = 0, 0
    for defn in engine.discover_plugins():
        if not defn.is_writable or defn.rules_field is None or defn.prod_cfg is None:
            continue
        assert defn.tuning is not None
        assert defn.target_field is not None
        mod: Any = defn.tuning
        for arch_name, base_table in mod.ARCH_TUNINGS.items():
            target = AcceleratorTarget(defn.backends[0], arch_name)
            validator = engine.make_candidate_validator(defn, target)
            cands = [
                (s, engine.expand_coarse_space(defn.space, target, s, validator=validator)[0])
                for s in defn.resolve_shapes(target)
            ]
            for mode in ("first", "last", "alt", "ramp", "mod3", "rand"):
                rng = random.Random(42)
                results = tuple(
                    engine.ShapeResult(
                        s, _pick_synthetic_winner(core, i, mode, rng), 1.0, 0, None, None, len(core)
                    )
                    for i, (s, core) in enumerate(cands)
                )
                patch = engine.build_stage_patch(
                    defn, engine.StageReport(defn.stage_id, results, 0.0, 0.0, 0.0)
                )
                patched = engine.apply_stage_patch(base_table, defn.target_field, patch)
                mod.validate_tuning(patched, arch=arch_name)
                if not defn.smooths_rules:
                    for res in results:
                        assert defn.prod_cfg(patched, res.shape) == res.winner, (
                            defn.stage_id,
                            arch_name,
                            mode,
                            res.shape,
                        )
        lossless_checked += not defn.smooths_rules
        smoothed_checked += defn.smooths_rules
    assert lossless_checked > 0
    assert smoothed_checked == 0


# ---------------------------------------------------------------------------
# Plugin helpers, harnesses, source hash, ColdWeightRing, and bench routing
# ---------------------------------------------------------------------------


def test_vendor_plugin_and_pdl_helpers() -> None:
    """Verify VendorPlugin backend/rule builders, prepare_field, and PDL space helpers."""

    @dataclass(frozen=True)
    class _Rule:
        key: int | None = None
        cfg: _ValCfg = _ValCfg(0)

    @dataclass(frozen=True)
    class _RuleStage:
        rules: tuple[_Rule, ...]
        cap: int = 10

    @dataclass(frozen=True)
    class _Arch:
        scalar: bool
        field_cfg: _ValCfg
        ruled: _RuleStage

    base = _Arch(False, _ValCfg(1), _RuleStage((_Rule(cfg=_ValCfg(1)),)))

    def _resolve(t: AcceleratorTarget) -> _Arch | None:
        return base if t == _SM120 else None

    built: list[_Arch] = []
    vendor = engine.VendorPlugin(
        ("cuda",), nv_linear_stages.nv_tuning, _resolve, lambda arch: (built.append(arch), arch)[1]
    )
    assert engine.resolve_prod_tuning(_resolve, _SM120) is base
    assert vendor.resolve_prod(_SM120) is base
    _expect_error("Unsupported CUDA target", lambda: vendor.resolve_prod(_SM80))

    make_field_be = vendor.field_backend(_SM120, "field_cfg")
    be_a = make_field_be(_ValCfg(7))
    assert make_field_be(_ValCfg(7)) is be_a
    assert (be_a.field_cfg, len(built)) == (_ValCfg(7), 1)

    make_single_be = vendor.rules_backend(
        _SM120, "ruled", lambda c: _Rule(cfg=c), stage_overrides={"cap": 0}
    )
    rep_a = make_single_be(_ValCfg(9))
    assert make_single_be(_ValCfg(9)) is rep_a
    assert (rep_a.ruled.rules, rep_a.ruled.cap) == ((_Rule(cfg=_ValCfg(9)),), 0)

    make_prepend_be = vendor.rules_backend(
        _SM120, "ruled", lambda k, c: (_Rule(k, c), _Rule(k + 1, c)), prepend=True
    )
    assert make_prepend_be(64, _ValCfg(5)).ruled.rules == (
        _Rule(64, _ValCfg(5)),
        _Rule(65, _ValCfg(5)),
        _Rule(None, _ValCfg(1)),
    )

    seen_prepared: list[int] = []
    prep_cb = vendor.prepare_field(
        "field_cfg",
        lambda _d, _t, make_be: engine.StageHarness(
            runners=lambda _s: lambda c: (seen_prepared.append(make_be(c).field_cfg.val), None)[1]
        ),
    )
    runner = prep_cb(torch.device("cpu"), _SM120).runners("field_cfg")
    assert callable(runner)
    runner(_ValCfg(42))
    assert seen_prepared == [42]

    pdl_space = engine.pdl_toggle_space("custom overlap")
    assert engine.expand_coarse_space(pdl_space, _SM80, "use_pdl")[0] == [False]
    assert engine.expand_coarse_space(pdl_space, _SM120, "use_pdl")[0] == [False, True]
    assert pdl_space[1].when is engine.PDL_SUPPORT_GUARD


def test_workload_and_shaped_stage_harnesses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify build_workload_stage_harness and build_shaped_workload_harness caching & spills."""
    spill_calls: list[tuple[object, int, bool]] = []

    def _fake_spills(kernel: object, run_once: object, *, include_amd_sgpr: bool = False) -> int:
        probes = (run_once,) if callable(run_once) else tuple(run_once)  # type: ignore[arg-type]
        for p in probes:
            p()
        spill_calls.append((kernel, len(probes), include_amd_sgpr))
        return len(probes)

    monkeypatch.setattr(engine, "triton_spills", _fake_spills)
    made_seeds, ran = [], []

    def _make_fix(spec: str, seed: int) -> str:
        made_seeds.append((spec, seed))
        return f"{spec}:{seed}"

    def _run_fix(fix: str, be: int) -> torch.Tensor:
        ran.append((fix, be))
        return torch.tensor([be])

    common: dict[str, Any] = {"make_fixture": _make_fix, "run_fixture": _run_fix}

    harness = engine.build_workload_stage_harness(
        _GFX1201,
        workloads=("w0", "w1"),
        spill_workloads=lambda c: ("w0", "w1") if c.val > 0 else (),
        make_be=lambda c: c.val,
        seed_base=10,
        **common,
    )
    assert harness.spills is not None
    assert (harness.spills("s", _ValCfg(3)), harness.spills("s", _ValCfg(0))) == (2, 0)
    assert (spill_calls, made_seeds) == ([(None, 2, True)], [("w0", 510), ("w1", 511)])
    r_list = harness.runners("s")
    assert not callable(r_list)
    assert ([int(r(_ValCfg(5)).item()) for r in r_list], ran[-2:]) == (
        [5, 5],
        [("w0:10", 5), ("w1:11", 5)],
    )

    spill_calls.clear()
    made_seeds.clear()
    ran.clear()
    shaped = engine.build_shaped_workload_harness(
        _SM120,
        workloads=lambda sh: (f"{sh}_a", f"{sh}_b"),
        spill_workloads=lambda sh, c: (f"{sh}_a",) if c.val > 0 else (),
        make_be=lambda sh, c: sh * 10 + c.val,
        runner_seed=lambda sh, _sp, idx: sh * 100 + idx,
        spill_seed=lambda sp: 900 + len(sp),
        **common,
    )
    assert shaped.spills is not None
    assert (
        shaped.spills(2, _ValCfg(1)),
        shaped.spills(2, _ValCfg(2)),
        shaped.spills(2, _ValCfg(0)),
    ) == (
        1,
        1,
        0,
    )
    assert (spill_calls, made_seeds) == ([(None, 1, False), (None, 1, False)], [("2_a", 903)])
    s_runners = shaped.runners(3)
    assert not callable(s_runners)
    assert ([int(r(_ValCfg(4)).item()) for r in s_runners], ran[-2:]) == (
        [34, 34],
        [("3_a:300", 34), ("3_b:301", 34)],
    )

    no_spill = engine.build_shaped_workload_harness(
        _SM120,
        workloads=lambda sh: (f"{sh}_a",),
        spill_workloads=None,
        make_be=lambda sh, c: sh + c.val,
        **common,
    )
    assert no_spill.spills is None


def test_compute_source_hash_scopes_vendor_and_excludes_host_files(tmp_path: Path) -> None:
    """Opposite-vendor and pure-Python host edits must not churn autotune source hashes."""
    feat = tmp_path / "_demo"
    host_files = ("__init__.py", "ops.py", "reference.py", "validation.py")
    kernel_files = (
        "dispatch.py",
        "kernels/shared.py",
        "_nvidia/tuning.py",
        "_nvidia/kernels/attn.py",
        "_amd/tuning/__init__.py",
        "_amd/kernels/attn.py",
    )
    for rel in (*host_files, *kernel_files):
        p = feat / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x = 1\n", encoding="utf-8")

    nv_mod, amd_mod = ModuleType("demo._nvidia.tuning"), ModuleType("demo._amd.tuning")
    nv_mod.__file__ = str(feat / "_nvidia" / "tuning.py")
    amd_mod.__file__ = str(feat / "_amd" / "tuning" / "__init__.py")

    nv0, amd0 = engine.compute_source_hash(nv_mod), engine.compute_source_hash(amd_mod)
    assert nv0 is not None
    assert amd0 is not None
    assert nv0 != amd0

    for host_file in host_files:
        (feat / host_file).write_text("x = 2\n", encoding="utf-8")
    assert (engine.compute_source_hash(nv_mod), engine.compute_source_hash(amd_mod)) == (nv0, amd0)

    (feat / "_amd" / "kernels" / "attn.py").write_text("x = 2\n", encoding="utf-8")
    amd1 = engine.compute_source_hash(amd_mod)
    assert (engine.compute_source_hash(nv_mod), amd1 != amd0) == (nv0, True)

    (feat / "_nvidia" / "kernels" / "attn.py").write_text("x = 2\n", encoding="utf-8")
    nv1 = engine.compute_source_hash(nv_mod)
    assert (nv1 != nv0, engine.compute_source_hash(amd_mod)) == (True, amd1)

    (feat / "kernels" / "shared.py").write_text("x = 2\n", encoding="utf-8")
    assert engine.compute_source_hash(nv_mod) != nv1
    assert engine.compute_source_hash(amd_mod) != amd1


def test_cold_weight_ring_views_rotation_and_amd_hip_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 16B-aligned disjoint views, benchmarking rotation, and AMD HIP 256 MiB floor."""
    cpu = torch.device("cpu")
    ring_i8 = engine.ColdWeightRing(cpu, dtype=torch.int8, seed=7, min_bytes=4096, max_bytes=4096)
    primary = torch.zeros((13, 17), dtype=torch.int8)  # 221 B -> 224 B aligned stride
    views = ring_i8.views(primary, max_slots=8, align_bytes=16)
    assert (len(views), views[0] is primary) == (8, True)
    assert [v.storage_offset() for v in views[1:]] == [i * 224 for i in range(7)]
    assert all(v.shape == primary.shape and v.dtype is torch.int8 for v in views)

    ring_u8 = engine.ColdWeightRing(cpu, dtype=torch.uint8, seed=9, min_bytes=1024, max_bytes=1024)
    bs_primary = torch.zeros(300, dtype=torch.uint8)  # 300 B -> 304 B -> floor(1024/304)=3
    bs_views = ring_u8.views(bs_primary, max_slots=16, align_bytes=16)
    assert (len(bs_views), bs_views[0] is bs_primary) == (3, True)

    seen_parity: list[torch.Tensor] = []
    out_p = engine.run_cold_weight_ring(views, lambda w: (seen_parity.append(w), int(w.numel()))[1])
    assert (out_p, len(seen_parity), seen_parity[0] is primary) == (primary.numel(), 1, True)

    seen_bench: list[torch.Tensor] = []
    tok = engine._BENCHMARKING.set(True)
    try:
        out_bench = engine.run_cold_weight_ring(views, lambda w: (seen_bench.append(w), id(w))[1])
    finally:
        engine._BENCHMARKING.reset(tok)
    assert (len(seen_bench), out_bench) == (len(views), id(views[-1]))
    assert all(a is b for a, b in zip(seen_bench, views, strict=True))

    # AMD HIP enforces 256 MiB floor despite small reported L2_cache_size; max_bytes still caps.
    allocated, mib = [], 1024 * 1024
    monkeypatch.setattr(torch.version, "hip", "10.2.0")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(L2_cache_size=8 * mib)
    )

    def _fake_gen(*, device: object) -> Any:
        del device
        gen = SimpleNamespace()
        gen.manual_seed = lambda _s: gen
        return gen

    monkeypatch.setattr(torch, "Generator", _fake_gen)
    monkeypatch.setattr(
        torch,
        "randint",
        lambda _lo, _hi, sh, *, dtype, **_kw: (
            allocated.append((tuple(sh), dtype)),
            torch.zeros(16, dtype=dtype),
        )[1],
    )
    cuda = torch.device("cuda")
    assert engine.ColdWeightRing(cuda, dtype=torch.uint8).ring_bytes == 256 * mib
    assert allocated[-1] == ((256 * mib,), torch.uint8)
    assert (
        engine.ColdWeightRing(cuda, dtype=torch.uint8, max_bytes=128 * mib).ring_bytes == 128 * mib
    )


def test_bench_ms_routes_cold_l2_and_unrolled_cuda_graph_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _bench_ms routes cold_l2 vs unrolled CUDA Graph, falls back, and HIP graph routing."""
    events: list[str] = []

    def _rec(tag: str, val: float) -> float:
        events.append(tag)
        return val

    patch = monkeypatch.setattr
    patch(torch.cuda, "is_available", lambda: True)
    patch(torch.cuda, "synchronize", lambda: events.append("sync"))
    patch(
        engine,
        "bench_cudagraph_cold_ms",
        lambda _f, *, warmup_ms, rep_ms: _rec(f"cold:{warmup_ms}:{rep_ms}", 1.25),
    )
    patch(
        engine.triton.testing,
        "do_bench_cudagraph",
        lambda _f, *, rep, return_mode: _rec(f"hot:{rep}:{return_mode}", 0.75),
    )
    patch(
        engine.triton.testing,
        "do_bench",
        lambda _f, *, warmup, rep, return_mode: _rec(f"eager:{warmup}:{rep}:{return_mode}", 2.0),
    )
    patch(engine, "GraphWorkspace", lambda _dev: nullcontext())

    def _noop() -> None:
        pass

    assert engine._bench_ms(_noop, warmup_ms=2, rep_ms=5, use_cuda_graph=True) == 1.25
    assert (
        engine._bench_ms(_noop, warmup_ms=2, rep_ms=5, use_cuda_graph=True, cold_l2=False) == 0.75
    )
    assert engine._bench_ms(_noop, warmup_ms=2, rep_ms=5, use_cuda_graph=False) == 2.0
    assert events == ["cold:2:5", "sync", "hot:5:median", "eager:2:5:median"]

    patch(
        engine,
        "bench_cudagraph_cold_ms",
        lambda _f, **_kw: (_ for _ in ()).throw(RuntimeError("graph capture failed")),
    )
    assert engine._bench_ms(_noop, warmup_ms=3, rep_ms=7, use_cuda_graph=True) == 2.0
    assert events[-1] == "eager:3:7:median"

    for stage, exp_cold in (
        (nv_linear_stages.GEMM, False),
        (nv_linear_stages.GEMV, False),
        (nv_int8_linear_stages.GEMM, False),
        (nv_int8_linear_stages.DP4A_GEMV_MAX_ROWS, False),
        (nv_moe_stages.INT8_GEMM, False),
        (nv_moe_stages.TRELLIS_GEMM, False),
        (nv_moe_stages.TRELLIS_GEMV, True),
        (nv_moe_stages.INT8_GEMV, True),
        (amd_moe_stages.INT8_GEMM, False),
        (amd_moe_stages.TRELLIS_GEMV, True),
        (amd_moe_stages.INT8_GEMV, True),
        (amd_moe_stages.TRELLIS_UP_LDS, True),
    ):
        assert stage.use_cuda_graph is True
        if exp_cold is not None:
            assert stage.cold_l2 is exp_cold

    by_key = {(d.backends[0], d.stage_id): d for d in engine.discover_plugins()}
    for backend_name, stage_id, exp_pair in (
        ("cuda", "trellis_linear.gemm", (True, False)),
        ("hip", "trellis_linear.gemm", (True, False)),
        ("hip", "trellis_linear.gemv", (True, False)),
        ("hip", "trellis_linear.gemv_lds", (True, False)),
        ("hip", "convrot_int8_linear.gemm", (True, False)),
        ("hip", "piper_attention.minmax_score", (True, False)),
        ("cuda", "moe_router.tc", (True, False)),
        ("hip", "moe_router.tc", (True, False)),
        ("cuda", "moe_router.simt", (True, False)),
        ("hip", "moe_router.simt", (True, False)),
    ):
        st = by_key[(backend_name, stage_id)]
        assert (st.use_cuda_graph, st.cold_l2) == exp_pair, (backend_name, stage_id)
    hip_a = (
        "trellis_kv.frozen",
        "trellis_kv.reduce",
        "hyper_connections.m1_down",
    )
    hip_b = (
        "hyper_connections.int8_m1_down",
        "recurrent.gdn_recurrent",
    )
    for hip_id in (*hip_a, *hip_b):
        st = by_key[("hip", hip_id)]
        assert (st.use_cuda_graph, st.cold_l2) == (True, True), hip_id

    hip_events: list[str] = []
    patch(torch.cuda, "synchronize", lambda: None)
    patch(
        engine,
        "bench_cudagraph_cold_ms",
        lambda _f, *, warmup_ms, rep_ms: (hip_events.append(f"hip:{warmup_ms}:{rep_ms}"), 1.0)[1],
    )
    hip_defn = _make_stage("test.hip_graph", backends=("hip",), shapes=("s",), use_cuda_graph=True)
    engine.tune_stage(
        hip_defn,
        hip_defn.prepare(torch.device("cpu"), _GFX1201),
        _GFX1201,
        engine.TournamentConfig(compile_workers=1),
    )
    assert hip_events
    assert all(e.startswith("hip:") for e in hip_events)


def test_normalize_tile_cta_costs_normalizes_floors_and_rejects_invalid() -> None:
    """Verify normalize_tile_cta_costs scales relative to tile 0, clamps tiny costs, and rejects."""

    @dataclass(frozen=True, slots=True)
    class _Tile:
        bn: int
        cta_cost: float = 1.0

    results = (
        engine.ShapeResult((16, 32), _Tile(32), 1.0, 0, _Tile(32), 1.0, 1),
        engine.ShapeResult((32, 64), _Tile(64), 1.25, 0, _Tile(64), 1.25, 1),
        engine.ShapeResult((64, 32), _Tile(32), 0.001, 0, _Tile(32), 0.001, 1),
    )
    patch = engine.normalize_tile_cta_costs(
        engine.StageReport("test.tiles", results, 0.0, 0.0, 0.0),
        work_scale=lambda t: t.bn,
    )
    assert patch == {"tiles": (_Tile(32, 1.0), _Tile(64, 2.5), _Tile(32, 0.01))}

    with pytest.raises(ValueError, match="empty results"):
        engine.normalize_tile_cta_costs(
            engine.StageReport("test.tiles", (), 0.0, 0.0, 0.0), work_scale=lambda t: t.bn
        )
    bad_base = (engine.ShapeResult((16, 32), _Tile(32), 0.0, 0, _Tile(32), 0.0, 1),)
    with pytest.raises(ValueError, match="invalid base cost"):
        engine.normalize_tile_cta_costs(
            engine.StageReport("test.tiles", bad_base, 0.0, 0.0, 0.0), work_scale=lambda t: t.bn
        )


def test_v2_builders_frontier_truncation_variants_and_nonzero_min_limit() -> None:
    """Verify V2 wave-schedule frontier truncation, default work_scale, variants, and min_limit."""
    # 1. Default work_scale preserves distinct-area tiles under synthetic winner_ms=1.0,
    #    and frontier truncation retains BOTH min-cost anchor and max-throughput (area/cost) anchor.
    tiles_and_ms = (
        (TileConfig(16, 16, 64), 4.0),  # area=256, cost=1024, tput=0.25 (min-cost anchor)
        (TileConfig(32, 16, 64), 2.5),  # area=512, cost=1280, tput=0.40
        (TileConfig(32, 32, 64), 1.6),  # area=1024, cost=1638.4, tput=0.625
        (TileConfig(64, 32, 64), 1.1),  # area=2048, cost=2252.8, tput=0.909
        (TileConfig(64, 64, 64), 0.75),  # area=4096, cost=3072.0, tput=1.333
        (TileConfig(128, 64, 64), 0.50),  # area=8192, cost=4096.0, tput=2.0
        (TileConfig(128, 128, 64), 0.35),  # area=16384, cost=5734.4, tput=2.857 (max-tput anchor)
    )
    rep = engine.StageReport(
        "test.frontier",
        tuple(
            engine.ShapeResult((t.block_m, t.block_n), t, ms, 0, t, ms, 1) for t, ms in tiles_and_ms
        ),
        0.0,
        0.0,
        0.0,
    )
    sched = _v2.build_wave_schedule(rep, max_tiles=4)
    kept_cfgs = [entry.config for entry in sched.tiles]
    assert len(kept_cfgs) == 4
    assert kept_cfgs[0] == tiles_and_ms[0][0]
    assert tiles_and_ms[-1][0] in kept_cfgs
    assert sched.tiles[0].wave_cost == 1.0

    synth_rep = engine.StageReport(
        "test.synth",
        tuple(
            engine.ShapeResult((t.block_m, t.block_n), t, 1.0, 0, t, 1.0, 1)
            for t, _ in tiles_and_ms[:4]
        ),
        0.0,
        0.0,
        0.0,
    )
    assert len(_v2.build_wave_schedule(synth_rep).tiles) == 4

    # Strictly slower oversized tile divisible by a finer tile is reverse-dominance pruned.
    slow_big_rep = engine.StageReport(
        "test.revdom",
        (
            engine.ShapeResult(
                (64, 32), TileConfig(64, 32, 16), 1.0, 0, TileConfig(64, 32, 16), 1.0, 1
            ),
            engine.ShapeResult(
                (128, 32), TileConfig(128, 32, 16), 0.9, 0, TileConfig(128, 32, 16), 0.9, 1
            ),
            engine.ShapeResult(
                (128, 64), TileConfig(128, 64, 16), 1.1, 0, TileConfig(128, 64, 16), 1.1, 1
            ),
        ),
        0.0,
        0.0,
        0.0,
    )
    rev_cfgs = [entry.config for entry in _v2.build_wave_schedule(slow_big_rep).tiles]
    assert rev_cfgs == [TileConfig(64, 32, 16), TileConfig(128, 32, 16)]

    # 2. Multi-variant WaveSchedule shapes include variant, and ThresholdSpec honors min_limit > 0.
    @dataclass(frozen=True, slots=True)
    class _VarArch:
        sched: WaveSchedule[TileConfig]
        thr: DispatchThreshold

    var_spec = WaveScheduleSpec(
        tile=TileSpec(
            block_m_values=(32, 64),
            block_n_values=(32,),
            block_k_values=(64,),
            variant_values=("a", "b"),
        )
    )
    thr_spec = ThresholdSpec(min_limit=4, candidate_limits=(8, 16, 32))
    schema = TuningSchema(
        arch_type=_VarArch,
        supported_archs=("sm120",),
        stages={"sched": var_spec, "thr": thr_spec},
    )
    base_arch = _VarArch(
        sched=WaveSchedule(
            tiles=(
                WaveTile(TileConfig(32, 32, 64, variant="a")),
                WaveTile(TileConfig(64, 32, 64, variant="b")),
            )
        ),
        thr=DispatchThreshold(limit=4),
    )
    fake_mod = ModuleType("fake_v2_mod")
    fake_mod.SCHEMA = schema  # type: ignore[attr-defined]
    fake_mod.ARCH_TUNINGS = {"sm120": base_arch}  # type: ignore[attr-defined]
    fake_mod.validate_tuning = lambda tbl, *, arch=None: schema.validate(tbl, arch=arch)  # type: ignore[attr-defined]

    shapes = _v2._default_wave_tile_shapes(var_spec.tile, multi_variant=True)(_SM120)
    assert shapes == (("a", 32, 32), ("b", 32, 32), ("a", 64, 32), ("b", 64, 32))
    assert (
        engine.compress_crossover_threshold(
            _make_results(((8, False), (16, False), (32, False))), key=int, disabled=4
        )
        == 4
    )
    # ThresholdSpec with candidate <= min_limit must fail fast at registration time.
    bad_thr_mod = ModuleType("bad_thr_mod")
    bad_thr_mod.SCHEMA = TuningSchema(  # type: ignore[attr-defined]
        arch_type=_VarArch,
        supported_archs=("sm120",),
        stages={"sched": var_spec, "thr": ThresholdSpec(min_limit=8, candidate_limits=(4, 16))},
    )
    _expect_error(
        "exceed min_limit=8",
        lambda: _v2.register_threshold_stage(
            stage_id="test_bad.thr",
            backends=("cuda",),
            description="bad",
            tuning=bad_thr_mod,
            stage_field="thr",
            prepare=_default_prepare,
        ),
    )


def test_absent_wave_schedule_tile_still_enforces_parity_without_prod_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiles absent from a shipped WaveSchedule still verify parity against a shipped baseline."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    stage = nv_piper_stages.MINMAX_SCORE
    assert stage.tuning is not None
    assert stage.prod_cfg is not None
    sm120_arch = stage.tuning.ARCH_TUNINGS["sm120"]
    shipped_shapes = {(t.config.block_m, t.config.block_n) for t in sm120_arch.minmax_score.tiles}
    absent_shape = (128, 64)
    assert absent_shape not in shipped_shapes
    assert absent_shape in stage.resolve_shapes(_SM120)
    raw_prod = stage.prod_cfg(sm120_arch, absent_shape)
    assert isinstance(raw_prod, engine.ParityBaseline)
    assert raw_prod.cfg in {t.config for t in sm120_arch.minmax_score.tiles}

    cands = engine.expand_coarse_space(
        stage.space,
        _SM120,
        absent_shape,
        validator=engine.make_candidate_validator(stage, _SM120),
    )[0]
    assert len(cands) >= 2
    c_bad, c_good = cands[0], cands[1]
    last_cfg: list[TileConfig] = []

    def _runner(cfg: TileConfig) -> torch.Tensor:
        last_cfg.append(cfg)
        return torch.full((4,), 999.0 if cfg == c_bad else 1.0, dtype=torch.float32)

    def _bench(fn: Callable[[], object], _w: int, _r: int) -> float:
        fn()
        cfg = last_cfg[-1]
        if cfg == c_bad:
            return 0.1
        if cfg == c_good:
            return 1.0
        return 5.0

    harness = engine.StageHarness(
        runners=lambda _s: _runner,
        spills=lambda _s, _c: 0,
    )
    report = engine.tune_stage(stage, harness, _SM120, bench_fn=_bench)
    by_shape = {r.shape: r for r in report.results}
    res = by_shape[absent_shape]
    assert res.winner == c_good
    assert res.prod_cfg is None
    assert res.prod_ms is None
    assert res.prod_rejected is None
    assert res.rejected.get("parity", 0) == 1


def test_two_term_wave_calibrator_and_schedule_builder() -> None:
    """Verify self-calibrating slope, NNLS Split-K fit, launch cancellation, and Pareto pruning."""
    t32 = TileConfig(32, 32, 128, num_warps=4, num_stages=2)
    t64 = TileConfig(64, 64, 128, num_warps=8, num_stages=2)
    # t32 has a deep latency knee (cta/wave=6 -> T(4) < 2*T(1)), exercising (8, 16) step-up;
    # t64 is already saturated at w=4 (cta/wave=1.5), exercising the (4, 8) fast path.
    truth = {
        t32: {"wave": 0.005, "cta": 0.030, "sf": 0.0015, "ss": 0.0006},
        t64: {"wave": 0.012, "cta": 0.018, "sf": 0.0015, "ss": 0.0007},
    }
    last_probe: list[tuple[TileConfig, int, int, int | None, int]] = []

    def _make_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        n_launches = 4 if base_ctas <= 32 else 2

        def _run() -> None:
            last_probe.append((cfg, base_ctas, split_k, k, n_launches))

        return _run, n_launches

    def _sim_measure(fn: Callable[[], object]) -> float:
        fn()
        cfg, base_ctas, sk, raw_k, n_launches = last_probe[-1]
        k_val = 4096 if raw_k is None else raw_k
        p = truth[cfg]
        sm_waves = (base_ctas * sk + 31) // 32
        k_tiles = (k_val + cfg.block_k - 1) // cfg.block_k
        k_per_cta = (k_tiles + sk - 1) // sk
        body = max(p["cta"], sm_waves * p["wave"]) * (k_per_cta / (4096 // cfg.block_k))
        red = 0.0 if sk == 1 else (p["sf"] + p["ss"] * sk * (base_ctas / 32.0))
        # Constant launch/epilogue latency is present on EVERY probe (both full-K and Split-K).
        launch_const = 0.005
        return (body + red + launch_const) * n_launches

    cal_fn = _v2.make_wave_calibrator(num_mps=32, make_probe=_make_probe, k_ref=4096)
    cal32 = cal_fn((32, 32), t32, _sim_measure)
    cal64 = cal_fn((64, 64), t64, _sim_measure)
    assert any(p[3] is None for p in last_probe)
    assert any(p[3] == 4096 for p in last_probe)
    assert cal32.k_ref == 4096
    assert cal64.k_ref == 4096
    assert cal32.wave_ms == pytest.approx(0.005, rel=1e-6)
    assert cal32.cta_ms == pytest.approx(0.030, rel=1e-6)
    assert cal32.split_fixed_ms == pytest.approx(0.0015, rel=1e-6)
    assert cal32.split_slope_ms == pytest.approx(0.0006, rel=1e-6)
    assert cal64.wave_ms == pytest.approx(0.012, rel=1e-6)
    assert cal64.cta_ms == pytest.approx(0.018, rel=1e-6)
    assert cal64.split_fixed_ms == pytest.approx(0.0015, rel=1e-6)
    assert cal64.split_slope_ms == pytest.approx(0.0007, rel=1e-6)

    rep = engine.StageReport(
        "cal_test",
        (
            engine.ShapeResult((32, 32), t32, 1.0, 0, t32, 1.0, 2, calibration=cal32),
            engine.ShapeResult((64, 64), t64, 1.0, 0, t64, 1.0, 2, calibration=cal64),
        ),
        0.0,
        0.0,
        0.0,
    )
    sched = _v2.build_wave_schedule(rep, prune_dominated=False, label="cal_test")
    assert sched.k_ref == 4096
    assert sched.split_fixed == pytest.approx(0.3)
    bad_rep = engine.StageReport(
        "bad_kref",
        (
            engine.ShapeResult((32, 32), t32, 1.0, 0, t32, 1.0, 2, calibration=cal32),
            engine.ShapeResult(
                (64, 64),
                t64,
                1.0,
                0,
                t64,
                1.0,
                2,
                calibration=engine.WaveTileCalibration(
                    wave_ms=cal64.wave_ms,
                    cta_ms=cal64.cta_ms,
                    split_fixed_ms=cal64.split_fixed_ms,
                    split_slope_ms=cal64.split_slope_ms,
                    k_ref=2048,
                ),
            ),
        ),
        0.0,
        0.0,
        0.0,
    )
    _expect_error(
        "inconsistent calibration k_ref",
        lambda: _v2.build_wave_schedule(bad_rep, prune_dominated=False, label="bad_kref"),
    )
    assert sched.tiles[0] == WaveTile(t32, wave_cost=1.0, cta_cost=6.0, split_slope=0.12)
    assert sched.tiles[1] == WaveTile(t64, wave_cost=2.4, cta_cost=3.6, split_slope=0.14)
    formatted = engine.format_report(rep)
    assert "cta=" in formatted
    assert "sk=" in formatted
    as_dict = engine.report_to_dict(rep, stage_id="cal_test", patch=sched)
    assert as_dict["results"][0]["calibration"]["cta_ms"] == pytest.approx(0.030, rel=1e-6)


def test_two_term_calibrator_edge_cases_and_pareto_dominance() -> None:
    """Verify flat-slope fallback, N-point NNLS Split-K, residency ladder, and Pareto dominance."""
    t32 = TileConfig(32, 32, 128, num_warps=4, num_stages=2)
    t64_32 = TileConfig(64, 32, 128, num_warps=4, num_stages=2)
    t64 = TileConfig(64, 64, 128, num_warps=8, num_stages=2)
    last_probe: list[tuple[int, int, int | None]] = []

    def _probe(
        _cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        def _run() -> None:
            last_probe.append((base_ctas, split_k, k))

        return _run, 1

    cal_edge = _v2.make_wave_calibrator(
        num_mps=32,
        make_probe=_probe,
        k_ref=4096,
        supports_split_k=lambda c: c.block_m <= 32,
    )

    def _measure_nnls(fn: Callable[[], object]) -> float:
        fn()
        _base_ctas, sk, raw_k = last_probe[-1]
        if raw_k is None:
            return 32.0  # flat T -> steps to (16, 32) -> wave_ms = 32/32 = 1.0
        b = max(32.0, sk * 1.0) * (((raw_k // 128 + sk - 1) // sk) / 32.0)
        # probe_s=(4, 8) -> s_hi * 1.0 < s_lo * 4.0 -> active a=0, b=(4*1+8*4)/(16+64)=0.45.
        return b + {1: 0.0, 4: 1.0, 8: 4.0}[sk]

    res_nnls = cal_edge((32, 32), t32, _measure_nnls)
    assert (res_nnls.wave_ms, res_nnls.cta_ms) == pytest.approx((1.0, 32.0))
    assert (res_nnls.split_fixed_ms, res_nnls.split_slope_ms) == pytest.approx((0.0, 0.45))
    res_unsplit = cal_edge((64, 64), t64, _measure_nnls)
    assert res_unsplit.split_fixed_ms is None
    assert res_unsplit.split_slope_ms is None

    # Non-linear knee at w=4 (t_4 >= 1.8*t_1 yet t_8 < 1.75*t_4) steps to (12, 24) and strips
    # the linear launch y-intercept from t_1 to recover pure cta_ms.
    knee_curve = {32: 14.2, 128: 33.8, 256: 39.9, 384: 57.35, 768: 109.7}
    cal_knee = _v2.make_wave_calibrator(num_mps=32, make_probe=_probe)

    def _measure_knee(fn: Callable[[], object]) -> float:
        fn()
        return knee_curve[last_probe[-1][0]]

    res_knee = cal_knee((32, 32), t32, _measure_knee)
    exp_slope = (109.7 - 57.35) / 12.0
    assert res_knee.wave_ms == pytest.approx(exp_slope)
    assert res_knee.cta_ms == pytest.approx(14.2 - (57.35 - 12.0 * exp_slope))

    # All exact residencies {3, 6, 8, 12, 16} CTAs/SM — including occ=12 where T(12)==T(1) and
    # fast occ=3 where (12, 24) fails the 60 us span floor — must recover exact wave_ms & cta_ms.
    for occ, cta_ms in ((3, 80.0), (3, 0.012), (6, 80.0), (8, 80.0), (12, 80.0), (16, 80.0)):
        launch = 0.004 if cta_ms < 1.0 else 5.0
        occ_curve = {
            32 * w: launch + ((w + occ - 1) // occ) * cta_ms for w in (1, 4, 8, 12, 16, 24, 32)
        }

        def _measure_occ(fn: Callable[[], object], _curve: dict[int, float] = occ_curve) -> float:
            fn()
            return _curve[last_probe[-1][0]]

        res_occ = cal_knee((32, 32), t32, _measure_occ)
        assert res_occ.wave_ms == pytest.approx(cta_ms / occ)
        assert res_occ.cta_ms == pytest.approx(cta_ms)

    def _measure_decline(fn: Callable[[], object]) -> float:
        fn()
        base_ctas, sk, raw_k = last_probe[-1]
        if raw_k is None:
            return max(3.0, (base_ctas / 32.0) * 1.0)
        b = max(3.0, sk * 1.0) * (((raw_k // 128 + sk - 1) // sk) / 32.0)
        return b + {1: 0.0, 4: 0.6, 8: 0.2}[sk]

    res_dec = cal_edge((32, 32), t32, _measure_decline)
    assert (res_dec.split_fixed_ms, res_dec.split_slope_ms) == pytest.approx((0.4, 0.0))

    cal_sk_cheap = engine.WaveTileCalibration(
        wave_ms=1.0, cta_ms=2.0, split_fixed_ms=0.1, split_slope_ms=0.05
    )
    cal_sk_pricey = engine.WaveTileCalibration(
        wave_ms=1.0, cta_ms=2.0, split_fixed_ms=0.1, split_slope_ms=0.2
    )
    assert not _v2._tile_dominated(t32, 1.0, cal_sk_cheap, t64_32, 1.0, cal_sk_pricey)
    assert _v2._tile_dominated(t32, 1.0, cal_sk_pricey, t64_32, 1.0, cal_sk_cheap)
    assert not _v2._tile_dominated(
        t64,
        4.1,
        engine.WaveTileCalibration(wave_ms=4.1, cta_ms=4.5),
        t32,
        1.0,
        engine.WaveTileCalibration(wave_ms=1.0, cta_ms=5.0),
    )


def test_two_term_calibrator_avoids_short_span_quantization_and_splitk_knee() -> None:
    """Short spans step until effective timer span >= 60 us; Split-K uses N-point saturated NNLS."""
    t_fast = TileConfig(32, 32, 128, num_warps=4, num_stages=1)
    t_sk = TileConfig(32, 16, 128, num_warps=4, num_stages=1)
    probes: list[tuple[int, int, int | None]] = []

    def _probe(
        _cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        def _run() -> None:
            probes.append((base_ctas, split_k, k))

        return _run, 1

    # 1) Fast 2 us/wave single-launch kernel quantized to 2.048 us ticks must step past (4, 8)
    #    where (t_hi - t_lo) * min(n_lo, n_hi) < 60 us.
    tick_ms = 0.002048
    cal_fast = _v2.make_wave_calibrator(num_mps=32, make_probe=_probe)

    def _measure_quantized(fn: Callable[[], object]) -> float:
        fn()
        waves = probes[-1][0] // 32
        raw = 0.004 + waves * 0.002
        return round(raw / tick_ms) * tick_ms

    res_fast = cal_fast((32, 32), t_fast, _measure_quantized)
    assert max(p[0] // 32 for p in probes) >= 32
    assert res_fast.wave_ms == pytest.approx(0.002, rel=0.08)

    # 1b) Multi-launch cold-weight ring probe (n_launches=64) already spans >60 us at (4, 8)
    #     even for a 2 us/wave kernel, so it accepts (4, 8) without stepping to (12, 24).
    probes.clear()
    cal_ring = _v2.make_wave_calibrator(
        num_mps=32,
        make_probe=lambda cfg, ctas, sk, k: (_probe(cfg, ctas, sk, k)[0], 64),
    )

    def _measure_ring(fn: Callable[[], object]) -> float:
        fn()
        waves = probes[-1][0] // 32
        return (0.001 + waves * 0.002) * 64

    res_ring = cal_ring((32, 32), t_fast, _measure_ring)
    assert max(p[0] // 32 for p in probes) == 8
    assert res_ring.wave_ms == pytest.approx(0.002, rel=1e-6)

    # 1c) Unsaturated (4, 8) (t_lo == t_1, ratio 2.0) must NEVER override an accepted saturated
    #     (12, 24) pair even when sublinear cache/L2 effects make T(24)/T(12) slightly below 1.90.
    probes.clear()
    sat_override = {32: 0.035, 128: 0.035, 256: 0.070, 384: 0.100, 768: 0.185}
    res_sat = cal_fast((32, 32), t_fast, lambda fn: (fn(), sat_override[probes[-1][0]])[1])
    assert res_sat.wave_ms == pytest.approx((0.185 - 0.100) / 12.0)

    # 2) Tile with cta/wave = 2.27 (e.g. tc_down 32x32) and a sub-saturation knee at s=2 (+0.008 ms)
    #    must skip s=2 and fit N-point NNLS across all saturated splits [4, 8, 16] at k_ref=8192.
    probes.clear()
    cal_sk = _v2.make_wave_calibrator(num_mps=32, make_probe=_probe, k_ref=8192)

    def _measure_sk_knee(fn: Callable[[], object]) -> float:
        fn()
        base_ctas, sk, raw_k = probes[-1]
        k_val = 8192 if raw_k is None else raw_k
        waves = (base_ctas * sk + 31) // 32
        k_tiles = (k_val + 127) // 128
        k_per_cta = (k_tiles + sk - 1) // sk
        body = max(0.0681, waves * 0.030) * (k_per_cta / 64.0)
        knee_bump = 0.008 if (raw_k is not None and sk == 2) else 0.0
        red = 0.0 if sk == 1 else (0.002 + 0.0004 * sk)
        return 0.004 + body + knee_bump + red

    res_sk = cal_sk((32, 16), t_sk, _measure_sk_knee)
    sk_probes = [(sk, raw_k) for _, sk, raw_k in probes if raw_k is not None]
    assert [sk for sk, _ in sk_probes if sk > 1] == [4, 8, 16]
    assert all(raw_k == 8192 for sk, raw_k in sk_probes if sk > 1)
    assert res_sk.split_fixed_ms == pytest.approx(0.002, rel=1e-6)
    assert res_sk.split_slope_ms == pytest.approx(0.0004, rel=1e-6)


def test_two_term_calibrator_k_depth_cta_and_schedule_split_fixed() -> None:
    """Verify K-depth cta_ms isolation, 3-point NNLS, and schedule-level split_fixed."""
    t_fast = TileConfig(32, 32, 128, num_warps=4, num_stages=1)
    probes: list[tuple[int, int, int | None]] = []

    def _probe(
        _cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        def _run() -> None:
            probes.append((base_ctas, split_k, k))

        return _run, 1

    # Noisy/sublinear wave curve (2*t_12 - t_24 = 0.015 ms while true launch is 0.004 ms) must
    # still recover exact cta_ms and (split_fixed_ms, split_slope_ms) via w=1 K-depth diff.
    cal_drift = _v2.make_wave_calibrator(num_mps=32, make_probe=_probe, k_ref=4096)

    def _measure_drift(fn: Callable[[], object]) -> float:
        fn()
        base_ctas, sk, raw_k = probes[-1]
        if raw_k is None:
            w = base_ctas // 32
            return {1: 0.021, 4: 0.048, 8: 0.095, 12: 0.135, 24: 0.255}[w]
        k_tiles = (raw_k + 127) // 128
        k_per_cta = (k_tiles + sk - 1) // sk
        body = max(0.017, sk * 0.010) * (k_per_cta / 32.0)
        red = 0.0 if sk == 1 else (0.003 + 0.0005 * sk)
        return 0.004 + body + red

    res_drift = cal_drift((32, 32), t_fast, _measure_drift)
    assert [sk for _, sk, raw_k in probes if raw_k is not None and sk > 1] == [2, 4, 8]
    assert res_drift.cta_ms == pytest.approx(0.017, rel=1e-6)
    assert res_drift.split_fixed_ms == pytest.approx(0.003, rel=1e-6)
    assert res_drift.split_slope_ms == pytest.approx(0.0005, rel=1e-6)

    # build_wave_schedule lifts split_fixed onto WaveSchedule (median) while preserving R(s_hi).
    t16 = TileConfig(16, 32, 128)
    t64 = TileConfig(64, 64, 128)
    t128 = TileConfig(128, 64, 128)
    cal_a = engine.WaveTileCalibration(
        wave_ms=0.010, cta_ms=0.020, split_fixed_ms=0.008, split_slope_ms=0.0, k_ref=4096
    )
    cal_b = engine.WaveTileCalibration(
        wave_ms=0.025, cta_ms=0.030, split_fixed_ms=0.0, split_slope_ms=0.0002, k_ref=4096
    )
    cal_unsplit = engine.WaveTileCalibration(wave_ms=0.040, cta_ms=0.040)
    sched = _v2.build_wave_schedule(
        engine.StageReport(
            "sf_test",
            (
                engine.ShapeResult((16, 32), t16, 1.0, 0, t16, 1.0, 1, calibration=cal_a),
                engine.ShapeResult((64, 64), t64, 1.0, 0, t64, 1.0, 1, calibration=cal_b),
                engine.ShapeResult((128, 64), t128, 1.0, 0, t128, 1.0, 1, calibration=cal_unsplit),
            ),
            0.0,
            0.0,
            0.0,
        ),
        prune_dominated=False,
        label="sf_test",
    )
    assert sched.k_ref == 4096
    assert sched.split_fixed == pytest.approx(0.4)
    # Monotonic R(s_hi=8) preservation across tiles sharing block_k: 0.004 / 8 / 0.010 = 0.05.
    assert sched.tiles[0].split_slope == pytest.approx(0.05)
    assert sched.tiles[1].split_slope == pytest.approx(0.0)
    assert sched.tiles[2].split_slope is None


def test_two_term_calibrator_preserves_pipeline_fill_cta_lower_bound() -> None:
    """Verify w=1 K-depth diff does not overwrite a larger Stage-1 pipeline-fill cta_ms bound."""
    tile = TileConfig(32, 64, 128)
    probes: list[tuple[int, int, int | None]] = []
    cal_fn = _v2.make_wave_calibrator(
        num_mps=32,
        make_probe=lambda _c, bc, sk, k: ((lambda: probes.append((bc, sk, k))), 1),
        k_ref=4096,
    )

    def _measure(fn: Callable[[], object]) -> float:
        fn()
        bc, sk, raw_k = probes[-1]
        if raw_k is None:
            # launch=0.001, wave=0.018, Stage-1 cta=0.021 (c_pipe=0.004 + c_K=0.017).
            return {1: 0.022, 4: 0.073, 8: 0.145}[bc // 32]
        # At w=1 K-depth probes, K-scaling slope c_K=0.017 < wave_ms=0.018 < Stage-1 cta=0.021.
        k_frac = ((raw_k + 127) // 128 // sk) / 32.0
        body = max(0.021, sk * 0.018) * k_frac
        red = 0.0 if sk == 1 else 0.001 * sk
        return 0.001 + (0.004 if sk == 1 else 0.0) + (0.017 * k_frac if sk == 1 else body) + red

    res = cal_fn((32, 64), tile, _measure)
    assert res.wave_ms == pytest.approx(0.018, rel=1e-6)
    assert res.cta_ms == pytest.approx(0.021, rel=1e-6)
    assert res.split_fixed_ms == pytest.approx(0.0, abs=1e-9)
    assert res.split_slope_ms == pytest.approx(0.001, rel=1e-6)

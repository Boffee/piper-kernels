"""CPU unit tests for the offline autotuner engine, JSON loader, and plugin search spaces."""

from __future__ import annotations

import concurrent.futures
import importlib
import json
import os
import shutil
import sys
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, replace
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
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TuningSchema,
    WaveSchedule,
    WaveScheduleSpec,
    WaveTile,
)
from piper_kernels.attention._piper._amd import tuning as amd_piper_tuning
from piper_kernels.attention._piper._nvidia import tuning as nv_piper_tuning
from piper_kernels.attention._ring_kv._amd import tuning as amd_ring_kv_tuning
from piper_kernels.attention._ring_kv._nvidia import tuning as nv_ring_kv_tuning
from piper_kernels.attention._trellis_kv._amd import tuning as amd_trellis_kv_tuning
from piper_kernels.attention._trellis_kv._nvidia import tuning as nv_trellis_kv_tuning
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_int8_linear_tuning
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nv_int8_linear_tuning
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_trellis_linear_tuning
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nv_trellis_linear_tuning
from piper_kernels.ops._moe._amd import tuning as amd_moe_tuning
from piper_kernels.ops._moe._nvidia import tuning as nv_moe_tuning
from scripts.autotune import __main__ as cli_main
from scripts.autotune import _precompile, _v2, engine
from scripts.autotune.convrot_int8_linear import nvidia as nv_int8_linear_stages
from scripts.autotune.moe import amd as amd_moe_stages
from scripts.autotune.moe import nvidia as nv_moe_stages
from scripts.autotune.piper_attention import nvidia as nv_piper_stages
from scripts.autotune.qkv_prepare import nvidia as nv_qkv_stages
from scripts.autotune.trellis_kv import nvidia as nv_stages
from scripts.autotune.trellis_linear import nvidia as nv_linear_stages

_REPO_ROOT = Path(__file__).resolve().parents[1]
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
class _ValCfg:
    val: int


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


@dataclass(frozen=True, slots=True)
class _DummyArchTuning:
    stage: BlockConfig


_DUMMY_ARCH = _DummyArchTuning(BlockConfig(16, 2))
_DUMMY_ARCHS = {"sm120": _DUMMY_ARCH, "gfx1201": _DUMMY_ARCH}
_DUMMY_TUNING: Any = ModuleType("_dummy_tuning")
_DUMMY_TUNING.SCHEMA = TuningSchema(
    arch_type=_DummyArchTuning,
    supported_archs=("sm120", "gfx1201"),
    stages={"stage": BlockSpec(block_size_values=(16,), num_warps_values=(2,))},
)
_DUMMY_TUNING.ARCH_TUNINGS = _DUMMY_ARCHS
_DUMMY_TUNING.resolve_arch_tuning = lambda target: _DUMMY_ARCHS.get(target.architecture)


def _noop_validate(_t: AcceleratorTarget, _s: Any, _c: Any) -> None:
    return None


def _first_winner(rep: engine.StageReport[Any, Any]) -> Any:
    return rep.results[0].winner


def _make_stage(
    stage_id: str,
    *,
    backends: tuple[str, ...] = ("cuda",),
    shapes: Any = (1,),
    candidates: Any = lambda _t, _s: (1,),
    prepare: Any = _default_prepare,
    tuning: ModuleType = _DUMMY_TUNING,
    patch_field: str = "stage",
    build_patch: Any = _first_winner,
    validate_candidate: Any = _noop_validate,
    **kw: Any,
) -> engine.StageDefinition[Any, Any]:
    return engine.StageDefinition(
        stage_id=stage_id,
        backends=backends,
        description=stage_id,
        shapes=shapes,
        candidates=candidates,
        prepare=prepare,
        tuning=tuning,
        patch_field=patch_field,
        build_patch=build_patch,
        validate_candidate=validate_candidate,
        **kw,
    )


def _sample_cands(pairs: tuple[tuple[int, int], ...]) -> Callable[[Any, Any], list[_SampleCfg]]:
    cfgs = [_SampleCfg(bm, warps) for bm, warps in pairs]
    return lambda _t, _s: cfgs


def _const_bench(fn: object, _warmup: int, _rep: int) -> float:
    assert callable(fn)
    fn()
    return 1.0


def _make_results[S, C](pairs: Sequence[tuple[S, C]]) -> tuple[engine.ShapeResult[S, C], ...]:
    return tuple(engine.ShapeResult(sh, cfg, 1.0, 0, cfg, 1.0, 4) for sh, cfg in pairs)


def _make_multi_runner_bench(
    num_runners: int,
    latencies: Callable[[int, _SampleCfg], float],
) -> tuple[list[tuple[int, _SampleCfg]], list[Callable[[_SampleCfg], torch.Tensor]], Any]:
    calls: list[tuple[int, _SampleCfg]] = []

    def _make_runner(idx: int) -> Callable[[_SampleCfg], torch.Tensor]:
        def _run(cfg: _SampleCfg) -> torch.Tensor:
            calls.append((idx, cfg))
            return torch.ones(4, dtype=torch.float32)

        return _run

    def _bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        before = len(calls)
        fn()
        idx, cfg = calls[before]
        return latencies(idx, cfg)

    return calls, [_make_runner(i) for i in range(num_runners)], _bench


# ---------------------------------------------------------------------------
# Threshold / series compression & formatting primitives
# ---------------------------------------------------------------------------


def test_format_dataclass_literal_and_crossover_threshold_primitives() -> None:
    """Verify literal formatting and crossover threshold compression."""
    c16 = _SampleCfg(16, 2)
    assert engine.format_dataclass_literal(c16) == "_SampleCfg(bm=16, warps=2)"
    assert (
        engine.format_dataclass_literal(_SampleCfg(16, 2, pdl=True))
        == "_SampleCfg(bm=16, warps=2, pdl=True)"
    )

    for pairs, expected in (
        ((), 0),
        (((1, True), (4, True), (16, False), (64, False)), 4),
        (((1, True), (4, False), (16, True), (64, False)), 16),
        (((1, False), (4, True), (16, True)), 0),
        (((1, True), (4, True), (16, True)), 16),
    ):
        assert engine.compress_crossover_threshold(_make_results(pairs), key=int) == expected


# ---------------------------------------------------------------------------
# V2 write_stage_patch contracts, inherits shadowing, and atomic validation
# ---------------------------------------------------------------------------


def test_write_stage_patch_contracts_with_inherits(tmp_path: Path) -> None:
    """Verify V2 closed-type patch writes, inherits shadowing, and non-L0 type rejection."""

    def _load_json(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8"))

    # 1. V2 closed-type patch (PDL_MAX_TOKENS) preserves sibling stages and shadows parent default.
    qkv_t, pdl_stage = nv_qkv_stages.nv_tuning, nv_qkv_stages.PDL_MAX_TOKENS
    assert "-> pdl_max_tokens" in engine.describe_stage_space(pdl_stage, _SM120)
    qkv_dest = tmp_path / "qkv_tuning.json"
    shutil.copy(qkv_t.TUNING_DATA_PATH, qkv_dest)
    before_qkv_prep = qkv_t.ARCH_TUNINGS["sm120"].prepare
    prov_5090 = {"source": "autotuned", "gpu": "RTX 5090"}
    kw_p = {"provenance": prov_5090, "dest_override": qkv_dest}
    thr_128 = DispatchThreshold(limit=128)
    thr_0 = DispatchThreshold(limit=0)
    assert engine.write_stage_patch(pdl_stage, _SM120, thr_128, **kw_p)[1]
    assert not engine.write_stage_patch(pdl_stage, _SM120, thr_128, **kw_p)[1]
    sm120_raw = _load_json(qkv_dest)["sm120"]
    assert sm120_raw["provenance"]["pdl_max_tokens"]["gpu"] == "RTX 5090"
    assert sm120_raw["provenance"]["source"] == "autotuned"
    assert "inherits" not in sm120_raw
    # Partial write on sm121 keeps inherits + manual arch provenance until all stages are tuned.
    assert engine.write_stage_patch(pdl_stage, _SM121, thr_0, **kw_p)[1]
    sm121_raw = _load_json(qkv_dest)["sm121"]
    assert sm121_raw["inherits"] == "sm120"
    assert sm121_raw["provenance"]["source"] == "manual"
    # Writing the remaining stage promotes sm121 provenance.source and drops dead inherits.
    assert engine.write_stage_patch(nv_qkv_stages.PREPARE, _SM121, before_qkv_prep, **kw_p)[1]
    sm121_full = _load_json(qkv_dest)["sm121"]
    assert sm121_full["provenance"]["source"] == "autotuned"
    assert "inherits" not in sm121_full
    # Writing all stages without provenance still prunes dead inherits while staying manual.
    qkv_dest2 = tmp_path / "qkv_tuning_no_prov.json"
    shutil.copy(qkv_t.TUNING_DATA_PATH, qkv_dest2)
    assert engine.write_stage_patch(pdl_stage, _SM121, thr_0, dest_override=qkv_dest2)[1]
    assert "inherits" in _load_json(qkv_dest2)["sm121"]
    assert engine.write_stage_patch(
        nv_qkv_stages.PREPARE, _SM121, before_qkv_prep, dest_override=qkv_dest2
    )[1]
    sm121_no_prov = _load_json(qkv_dest2)["sm121"]
    assert "inherits" not in sm121_no_prov
    assert sm121_no_prov["provenance"]["source"] == "manual"
    rel_qkv = qkv_t.SCHEMA.load(qkv_dest)
    assert (rel_qkv["sm120"].pdl_max_tokens, rel_qkv["sm121"].pdl_max_tokens) == (thr_128, thr_0)
    assert (rel_qkv["sm120"].prepare, rel_qkv["sm121"].prepare) == (
        before_qkv_prep,
        before_qkv_prep,
    )

    # 2. Invalid V2 patches reject before mutating disk, and non-L0 patches raise TypeError.
    nv_t = nv_stages.nv_tuning
    dest = tmp_path / "trellis_tuning.json"
    shutil.copy(nv_t.TUNING_DATA_PATH, dest)
    before = dest.read_text(encoding="utf-8")
    _expect_error(
        "non-empty",
        lambda: engine.write_stage_patch(
            nv_stages.FROZEN_D128, _SM120, WaveSchedule(tiles=()), dest_override=dest
        ),
    )
    assert dest.read_text(encoding="utf-8") == before

    sm121_kv = nv_t.ARCH_TUNINGS["sm121"]
    for fn in (
        lambda: engine.apply_stage_patch(sm121_kv, "reduce", {"block_size": 32}),
        lambda: engine.apply_stage_patch(sm121_kv, "reduce", _SampleCfg(16, 2)),
        lambda: engine.write_stage_patch(
            nv_stages.REDUCE, _SM121, _SampleCfg(16, 2), dest_override=dest
        ),
    ):
        _expect_error("closed L0 tuning type", fn, TypeError)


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
# Tournament engine: rejections, multi-runner screening, budgets, and precompile
# ---------------------------------------------------------------------------


def test_tune_stage_tracks_rejections_clones_refs_and_memoizes_spills(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify screening catches expected skips, checks all runners, clones refs, and memoizes."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    buf = torch.zeros(4, dtype=torch.float32)
    c_prod, c_spilling = _SampleCfg(16, 2), _SampleCfg(128, 8)

    def _inplace(cfg: _SampleCfg) -> torch.Tensor:
        buf.fill_(5.0 if cfg.bm == 32 else 1.0)
        return buf

    def _second(cfg: _SampleCfg) -> torch.Tensor:
        return torch.full((4,), 9.0 if cfg.bm == 64 else 1.0, dtype=torch.float32)

    defn = _make_stage(
        "synthetic.stage",
        shapes=((128, 16),),
        prod_cfg=lambda _a, _s: c_prod,
        candidates=_sample_cands(((16, 2), (32, 2), (64, 4), (128, 8))),
    )
    harness = engine.StageHarness(
        runners=lambda _s: [_inplace, _second], spills=lambda _s, c: 8 if c == c_spilling else 0
    )
    opts = engine.TournamentConfig(require_zero_spill=True)
    report = engine.tune_stage(defn, harness, _SM120, opts, bench_fn=_const_bench)
    assert report.results[0].winner == c_prod
    assert dict(report.results[0].rejected) == {"parity": 2, "spill": 1}
    assert "rej=parity:2,spill:1" in engine.format_report(report)

    json_path = tmp_path / "run.json"
    stages_out = [engine.report_to_dict(report, stage_id="synthetic.stage", patch=c_prod)]
    engine.write_json_run(
        json_path, target=_SM120, gpu_name="Fake GPU", opts=opts, stages=stages_out
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["environment"]["architecture"] == "sm120"
    assert payload["stages"][0]["results"][0]["rejected"]["parity"] == 2
    assert payload["stages"][0]["patch"] == {"bm": 16, "warps": 2}

    def _one_probe(_t: object, _s: object) -> tuple[_SampleCfg, ...]:
        return (c_prod,)

    broken_defn = _make_stage("synthetic.broken", shapes=((128, 16),), candidates=_one_probe)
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
        "synthetic.memo",
        shapes=memo_shapes,
        candidates=_one_probe,
        spill_key=lambda s, c: (s[0], c),
    )
    memo_h = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.zeros(1),
        spills=lambda s, c: (spill_calls.append((s[0], c)), 0)[1],
    )
    engine.tune_stage(memo_defn, memo_h, _SM120, bench_fn=_const_bench)
    assert spill_calls == [(128, c_prod), (256, c_prod)]


def test_zero_spill_benchmarking_context_and_provenance_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-spill enforcement, is_benchmarking() contextvar, and provenance status."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    c_clean, c_clean2, c_spill, c_slow = (
        _SampleCfg(16, 2),
        _SampleCfg(24, 2),
        _SampleCfg(32, 4),
        _SampleCfg(64, 8),
    )
    spills_map = {c_clean: 0, c_clean2: 0, c_spill: 8, c_slow: 0}
    # c_spill is fastest but spills; coarse_margin anchors to c_clean (5.0), admitting c_clean2
    # (5.5 <= 5.0 * 1.15) while skipping spill checks on c_slow (100.0).
    lat_map = {c_clean: 5.0, c_clean2: 5.5, c_spill: 1.0, c_slow: 100.0}
    seen_bench, last_cfg, spill_checked = [], [], []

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
        "synthetic.zero_spill", candidates=_sample_cands(((16, 2), (24, 2), (32, 4), (64, 8)))
    )
    assert engine.is_benchmarking() is False
    h = engine.StageHarness(
        runners=lambda _s: _runner,
        spills=lambda _s, c: (spill_checked.append(c), spills_map[c])[1],
    )
    rep = engine.tune_stage(
        defn, h, _SM120, engine.TournamentConfig(require_zero_spill=True), bench_fn=_ctx_bench
    )
    assert engine.is_benchmarking() is False
    assert (rep.results[0].winner, dict(rep.results[0].rejected)) == (c_clean, {"spill": 1})
    assert spill_checked == [c_spill, c_clean, c_clean2]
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
    sm121_inherited = {
        s["stage_id"]
        for s in engine.stage_provenance_status("sm121")
        if s["status"] == "INHERITED" and s["detail"] == "from sm120"
    }
    fresh_stage = next(
        s["stage_id"]
        for s in engine.stage_provenance_status("sm120")
        if s["status"] == "FRESH" and s["stage_id"] in sm121_inherited
    )
    statuses = engine.stage_provenance_status("sm120", selectors=[fresh_stage])
    assert (len(statuses), statuses[0]["stage_id"]) == (1, fresh_stage)
    assert statuses[0]["status"] == "FRESH"
    # Cross-host torch tags (+rocm vs +cu) with the same base version must not cause false STALE.
    base_torch = torch.__version__.partition("+")[0]
    cross_host = engine.stage_provenance_status(
        "sm120", selectors=[fresh_stage], torch_version=f"{base_torch}+rocm10.2.0"
    )
    assert cross_host[0]["status"] == "FRESH"
    # Base version mismatch must mark both parent and inheriting child STALE.
    stale_parent = engine.stage_provenance_status(
        "sm120", selectors=[fresh_stage], torch_version="9.99.0+cu132"
    )
    stale_child = engine.stage_provenance_status(
        "sm121", selectors=[fresh_stage], torch_version="9.99.0+cu132"
    )
    assert stale_parent[0]["status"] == "STALE"
    assert stale_child[0]["status"] == "STALE"
    assert "inherited from sm120:" in stale_child[0]["detail"]
    # Multi-hop inheritance (sm89 -> sm86 -> sm80 manual) preserves "(manual)" origin detail.
    sm89_rec = engine.stage_provenance_status("sm89", selectors=["recurrent.conv1d_step"])
    assert sm89_rec[0]["status"] == "INHERITED"
    assert "(manual)" in sm89_rec[0]["detail"]


def test_multi_runner_coarse_screening_and_ephemeral_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-runner geomean screening, precompile pool no-op, and ephemeral cache."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    # 1. Coarse screening scores all runners via geomean (preventing single-runner tie drops).
    cfg_a, cfg_b = _SampleCfg(16, 2), _SampleCfg(32, 4)
    times = {(0, cfg_a): 1.0, (0, cfg_b): 4.0, (1, cfg_a): 2.0, (1, cfg_b): 1.9}
    calls, runners, bench = _make_multi_runner_bench(2, lambda i, c: times[(i, c)])
    defn = _make_stage(
        "synthetic.multi_runner",
        backends=("hip",),
        shapes=(0,),
        candidates=_sample_cands(((16, 2), (32, 4))),
    )
    rep = engine.tune_stage(
        defn,
        engine.StageHarness(runners=lambda _s: runners),
        _GFX1201,
        engine.TournamentConfig(top_k=1),
        bench_fn=bench,
    )
    assert rep.results[0].winner == cfg_a
    assert {0, 1}.issubset({idx for idx, _ in calls})

    # 2. PrecompilePool(max_workers=1) no-op & ephemeral_triton_cache env/knob isolation.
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
    """Verify fixture prep runs outside capture, releases per shape, and overlaps per-shape wait."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner_capturing, probe_capturing, events = [], [], []
    seen_hash_sets: list[set[str] | None] = []
    live, peak = 0, 0

    class _FakeBatch:
        def __init__(self, idx: int, size: int) -> None:
            self.idx = idx
            self.pending = size > 0

        def __bool__(self) -> bool:
            return self.pending

        def wait(self) -> int:
            events.append(f"wait:{self.idx}")
            self.pending = False
            return 1

        def cancel(self) -> None:
            if self.pending:
                events.append(f"cancel:{self.idx}")
                self.pending = False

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
            events.append(f"capture:{len(seen_hash_sets) - 1}")
            return ["job"]

        def submit_batches(self, batches: Any) -> list[_FakeBatch]:
            events.append(f"submit:{[len(b) for b in batches]}")
            return [_FakeBatch(i, len(b)) for i, b in enumerate(batches)]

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
            capturing = _precompile.is_capturing()
            probe_capturing.append(capturing)
            if not capturing and cfg == _ValCfg(1) and f"tune:{shape}" not in events:
                events.append(f"tune:{shape}")
            return torch.tensor([float(shape + cfg.val)])

        return _run

    monkeypatch.setattr(triton.testing, "do_bench", lambda fn, **_kw: (fn(), 1.0)[1])
    defn = _make_stage(
        "test.precompile_order",
        backends=("hip",),
        shapes=(64, 128),
        candidates=lambda _t, _s: (_ValCfg(1), _ValCfg(2)),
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
    assert (peak, len(seen_hash_sets)) == (1, 2)
    assert seen_hash_sets[0] is not None
    assert seen_hash_sets[0] is seen_hash_sets[1]
    assert set(probe_capturing) == {False, True}
    # Shape 0 waits and tunes before shape 1's compile batch is awaited.
    assert events == [
        "capture:0",
        "capture:1",
        "submit:[1, 1]",
        "wait:0",
        "tune:64",
        "wait:1",
        "tune:128",
    ]


def test_lazy_spill_edges_and_pool_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify slow-prod rejection, spill OOM fallback, and shared-hash pool precompile."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    c_oom, c_clean, c_prod_slow = _SampleCfg(8, 1), _SampleCfg(16, 2), _SampleCfg(128, 8)
    # c_clean (2.0 ms) sits outside coarse_margin of c_oom (0.5 ms) so spill-OOM rejection must
    # refill finalists under both require_zero_spill=True and False (with or without prod).
    lat = {c_oom: 0.5, c_clean: 2.0, c_prod_slow: 50.0}
    last: list[_SampleCfg] = []

    def _run(cfg: _SampleCfg) -> torch.Tensor:
        last.append(cfg)
        return torch.ones(2, dtype=torch.float32)

    def _spills(_s: object, c: _SampleCfg) -> int:
        if c == c_oom:
            raise engine.OutOfResources(65536, 49152, "shared memory")
        return 12 if c == c_prod_slow else 0

    defn = _make_stage(
        "synthetic.lazy_spill_edges",
        prod_cfg=lambda _a, _s: c_prod_slow,
        candidates=_sample_cands(((8, 1), (16, 2), (128, 8))),
    )
    h = engine.StageHarness(runners=lambda _s: _run, spills=_spills)
    for req_zs, exp_rej, exp_prod_rej in (
        (True, {"oom": 1, "spill": 1}, "spill(12B>0B)"),
        (False, {"oom": 1}, None),
    ):
        res = engine.tune_stage(
            defn,
            h,
            _SM120,
            engine.TournamentConfig(require_zero_spill=req_zs),
            bench_fn=lambda fn, _w, _r: (fn(), lat[last[-1]])[1],
        ).results[0]
        assert (res.winner, res.winner_spills, dict(res.rejected), res.prod_rejected) == (
            c_clean,
            0,
            exp_rej,
            exp_prod_rej,
        )

    no_prod_defn = _make_stage(
        "synthetic.lazy_spill_refill_no_prod",
        candidates=_sample_cands(((8, 1), (16, 2))),
    )
    no_prod_res = engine.tune_stage(
        no_prod_defn,
        h,
        _SM120,
        engine.TournamentConfig(require_zero_spill=False),
        bench_fn=lambda fn, _w, _r: (fn(), lat[last[-1]])[1],
    ).results[0]
    assert (no_prod_res.winner, no_prod_res.winner_spills, dict(no_prod_res.rejected)) == (
        c_clean,
        0,
        {"oom": 1},
    )

    # Non-None PrecompilePool defers spill capture until finalist selection and shares seen_hashes.
    cap_hashes: list[set[str] | None] = []
    spill_events: list[tuple[int, bool]] = []

    class _Batch:
        def wait(self) -> int:
            return 1

        def cancel(self) -> None:
            pass

    class _Pool:
        def capture(
            self, probes: Any, *, skip_errors: Any = (), seen_hashes: set[str] | None = None
        ) -> list[str]:
            _ = skip_errors
            cap_hashes.append(seen_hashes)
            tok = _precompile._CAPTURING.set(True)
            try:
                for probe in probes:
                    probe()
            finally:
                _precompile._CAPTURING.reset(tok)
            return ["job"]

        def submit_batches(self, batches: Any) -> list[_Batch]:
            return [_Batch() for _ in batches]

    pool_last: list[_ValCfg] = []
    monkeypatch.setattr(
        triton.testing, "do_bench", lambda fn, **_kw: (fn(), float(pool_last[-1].val))[1]
    )
    pool_defn = _make_stage(
        "synthetic.pool_lazy_spills",
        backends=("hip",),
        shapes=(64,),
        candidates=lambda _t, _s: (_ValCfg(1), _ValCfg(20)),
    )
    pool_h = engine.StageHarness(
        runners=lambda _s: lambda c: (pool_last.append(c), torch.ones(1))[1],
        spills=lambda _s, c: (spill_events.append((c.val, _precompile.is_capturing())), 0)[1],
    )
    rep = engine.tune_stage(
        pool_defn,
        pool_h,
        _GFX1201,
        engine.TournamentConfig(require_zero_spill=True, compile_workers=2),
        compile_pool=_Pool(),  # type: ignore[arg-type]
    )
    assert rep.results[0].winner == _ValCfg(1)
    assert spill_events == [(1, True), (1, False)]
    assert len(cap_hashes) == 2
    assert cap_hashes[0] is not None
    assert cap_hashes[0] is cap_hashes[1]


def test_precompile_submit_batches_heaviest_first_and_cancel_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify heaviest-first ordering, 2x1-job spawn threshold, and reverse cancel cleanup."""
    submitted: list[str] = []
    shutdown_calls: list[tuple[bool, bool]] = []
    spawned = [0]

    class _FakeExecutor:
        def __init__(self, **_kw: Any) -> None:
            spawned[0] += 1

        def submit(self, _fn: Any, job: _precompile.CompileJob) -> Future[bool]:
            submitted.append(job.cache_hash)
            fut: Future[bool] = Future()
            if job.cache_hash in {"pair_a", "pair_b", "in_flight"} or job.cache_hash.startswith(
                "s0_"
            ):
                fut.set_result(True)
            elif job.cache_hash == "broken":
                fut.set_exception(RuntimeError("worker crashed"))
            return fut

        def shutdown(self, *, wait: bool = True, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    def _job(name: str, *, warps: int = 4, bm: int = 32, stages: int = 1) -> _precompile.CompileJob:
        return _precompile.CompileJob(
            cache_hash=name,
            module="m",
            qualname="q",
            is_gluon=False,
            signature={},
            constexprs={(0,): bm},
            attrs={},
            target=None,
            options={"num_warps": warps, "num_stages": stages},
        )

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _FakeExecutor)
    pool = _precompile.PrecompilePool(max_workers=4)
    # 1. Single job on unstarted pool stays inline; 2x1-job batches DO spawn workers.
    assert not pool.submit_batches([[_job("only_one")]])[0]
    assert spawned[0] == 0
    pair_batches = pool.submit_batches([[_job("pair_a")], [_job("pair_b")]])
    assert spawned[0] == 1
    assert [b.wait() for b in pair_batches] == [1, 1]
    assert pool._attempted == {"pair_a", "pair_b"}
    submitted.clear()
    pool._attempted.clear()

    # 2. Within each batch, heaviest (warps, constexpr sum, stages) runs first.
    batches = pool.submit_batches(
        [
            [_job("s0_light", warps=2, bm=16), _job("s0_heavy", warps=8, bm=64)],
            [
                _job("s1_med", warps=4, bm=32, stages=1),
                _job("s1_med_s2", warps=4, bm=32, stages=2),
                _job("s1_wide", warps=4, bm=128, stages=1),
                _job("broken", warps=8, bm=64, stages=1),
                _job("in_flight", warps=8, bm=128, stages=1),
            ],
        ]
    )
    assert submitted == [
        "s0_heavy",
        "s0_light",
        "in_flight",
        "broken",
        "s1_wide",
        "s1_med_s2",
        "s1_med",
    ]

    # Waiting batch 0 records batch 0; cancelling batch 1 skips queued & broken futures while
    # recording the completed in-flight job; close() requests cancel_futures=True.
    assert batches[0].wait() == 2
    assert not batches[0]
    assert pool._attempted == {"s0_heavy", "s0_light"}
    batches[1].cancel()
    assert not batches[1]
    assert pool._attempted == {"s0_heavy", "s0_light", "in_flight"}
    pool.close()
    assert shutdown_calls == [(True, True)]

    # Verify tune_stage cancels remaining batches in reverse order when tuning fails mid-stage.
    cancel_order: list[int] = []

    class _CancelBatch:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.pending = True

        def __bool__(self) -> bool:
            return self.pending

        def wait(self) -> int:
            self.pending = False
            return 1

        def cancel(self) -> None:
            if self.pending:
                cancel_order.append(self.idx)
                self.pending = False

    class _CancelPool:
        def capture(self, *_a: Any, **_kw: Any) -> list[str]:
            return ["j"]

        def submit_batches(self, b: Any) -> list[_CancelBatch]:
            return [_CancelBatch(i) for i in range(len(b))]

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def _boom_runners(shape: int) -> Any:
        def _run(_cfg: _ValCfg) -> torch.Tensor:
            if shape == 64:
                raise RuntimeError("boom on shape 0")
            return torch.ones(1)

        return _run

    defn = _make_stage(
        "test.cancel_order",
        backends=("hip",),
        shapes=(64, 128, 256),
        candidates=lambda _t, _s: (_ValCfg(1),),
    )
    with pytest.raises(RuntimeError, match="boom on shape 0"):
        engine.tune_stage(
            defn,
            engine.StageHarness(runners=_boom_runners),
            _GFX1201,
            engine.TournamentConfig(compile_workers=2),
            compile_pool=_CancelPool(),  # type: ignore[arg-type]
        )
    assert cancel_order == [2, 1]


def test_prod_rejection_records_reason_warns_in_report_and_blocks_write_on_parity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify prod rejections are surfaced loudly and parity failures refuse ``--write``."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    c_prod, c_alt = _SampleCfg(16, 2), _SampleCfg(32, 4)
    cands = _sample_cands(((16, 2), (32, 4)))

    # 1. Spill rejection on prod is recorded in ShapeResult, format_report, and report_to_dict.
    base_kw: dict[str, Any] = {
        "shapes": ((64, 16),),
        "candidates": cands,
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
        "write_stage_patch",
        lambda *_a, **_k: (write_called.__setitem__(0, True), ("", True))[1],
    )
    parity_defn = _make_stage(
        "synthetic.prod_parity",
        tuning=nv_stages.nv_tuning,
        patch_field="reduce",
        build_patch=lambda rep: rep.results[0].winner,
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


def test_candidate_expansion_legality_and_stage_guards() -> None:
    """Verify candidate dedup, ValueError-only legality, StageDefinition guards, and roundtrip."""
    # 1. Deduplication + ValueError-only legality filter + non-ValueError bug propagation.
    raw_cands = (
        _SampleCfg(16, 4, False),
        _SampleCfg(16, 4, False),
        _SampleCfg(16, 8, False),
        _SampleCfg(32, 4, True),
    )

    def _legality(_t: AcceleratorTarget, _s: int, cfg: _SampleCfg) -> None:
        if cfg.bm == 16 and cfg.warps > 4:
            raise ValueError("bm=16 does not support >4 warps")

    legal_stage = _make_stage(
        "synthetic.legal",
        shapes=(128,),
        candidates=lambda _t, _s: raw_cands,
        validate_candidate=_legality,
    )
    cands, raw_count = engine.expand_candidates(legal_stage, _SM120, 128)
    assert raw_count == 4
    assert cands == [_SampleCfg(16, 4, False), _SampleCfg(32, 4, True)]

    def _buggy(_t: AcceleratorTarget, _s: int, _c: _SampleCfg) -> None:
        raise TypeError("unexpected internal bug")

    _expect_error(
        "unexpected internal bug",
        lambda: engine.expand_candidates(legal_stage, _SM120, 128, validator=_buggy),
        TypeError,
    )

    # 2. Empty candidate space, production coverage drift, and lossy round-trip fail validation.
    nv_t = nv_stages.nv_tuning
    empty_stage = _make_stage(
        "synthetic.empty_space",
        tuning=nv_t,
        patch_field="reduce",
        shapes=("reduce",),
        candidates=lambda _t, _s: (),
        build_patch=_first_winner,
        validate_candidate=_noop_validate,
    )
    drift_stage = _make_stage(
        "synthetic.prod_drift",
        tuning=nv_t,
        patch_field="reduce",
        shapes=("reduce",),
        candidates=lambda _t, _s: (BlockConfig(block_size=16, num_warps=2),),
        prod_cfg=lambda arch, _s: arch.reduce,
        build_patch=_first_winner,
        validate_candidate=_noop_validate,
    )
    lossy_reduce = replace(
        nv_stages.REDUCE,
        build_patch=lambda _rep: BlockConfig(block_size=16, num_warps=2),
    )
    for match, stg in (
        ("search space empty", empty_stage),
        ("outside the declared search space", drift_stage),
        ("round-trip mismatch", lossy_reduce),
    ):
        _expect_error(match, lambda s=stg: engine.validate_stage_space(s))

    # 3. StageDefinition constructor guards for tuning / patch_field / candidates / build_patch.
    def _bad_stage(match: str, exc: type[BaseException] = ValueError, **kw: Any) -> None:
        _expect_error(match, lambda: _make_stage("test.guard", **kw), exc)

    _bad_stage("must export SCHEMA", TypeError, tuning=ModuleType("_no_schema"))
    _bad_stage("candidates must be callable", tuning=nv_t, patch_field="reduce", candidates=None)
    _bad_stage("build_patch must be callable", tuning=nv_t, patch_field="reduce", build_patch=None)
    _bad_stage(
        "validate_candidate must be callable",
        tuning=nv_t,
        patch_field="reduce",
        validate_candidate=None,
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
        engine.validate_stage_space(defn)
        for backend in defn.backends:
            by_backend.setdefault(backend, []).append(defn.stage_id)
        feature_pkg = defn.tuning.__name__.rsplit(".", 2)[0]
        contracts_mod = importlib.import_module(f"{feature_pkg}.contracts")
        allowed = contracts_mod.SHARED_STAGES | getattr(defn.tuning, "VENDOR_STAGES", frozenset())
        assert defn.patch_field in allowed, (
            f"{defn.stage_id!r} ({defn.patch_field!r}) not in {sorted(allowed)}"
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
    """Verify 100% stage coverage, CLI zero-spill defaults, PDL invariants, registry guards."""
    assert "-> frozen_d128" in engine.describe_stage_space(nv_stages.FROZEN_D128, _SM120)

    coverage = engine.stage_coverage_summary()
    assert coverage
    assert all(status == "writable" for _, _, status in coverage), coverage

    parser = cli_main._build_parser()
    for argv, exp_zero in (
        (["moe"], True),
        (["moe", "--write"], True),
        (["moe", "--require-zero-spill"], True),
        (["moe", "--write", "--allow-spills"], False),
    ):
        assert parser.parse_args(argv).require_zero_spill is exp_zero

    pdl_stages = [s for s in engine.discover_plugins() if "pdl" in s.stage_id]
    assert {s.stage_id for s in pdl_stages} == {"qkv_prepare.pdl_max_tokens"}
    for stage in pdl_stages:
        assert stage.use_cuda_graph is True, stage.stage_id
        assert stage.cold_l2 is True, stage.stage_id

    _expect_error("Duplicate", lambda: engine.register_stage(nv_stages.FROZEN_D128))
    _expect_error(
        "no attribute",
        lambda: engine.register_stage(
            _make_stage(
                "synthetic.bad_attr",
                tuning=nv_stages.nv_tuning,
                patch_field="does_not_exist",
                shapes=("bad",),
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
        needs_pkg = len({s.stage_id for s in stages}) > 1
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


# ---------------------------------------------------------------------------
# Plugin helpers, harnesses, source hash, ColdWeightRing, and bench routing
# ---------------------------------------------------------------------------


def test_resolve_prod_tuning_helper() -> None:
    """Verify resolve_prod_tuning returns the table or raises ValueError on unsupported targets."""
    base = _ValCfg(1)

    def resolve(t: AcceleratorTarget) -> _ValCfg | None:
        return base if t == _SM120 else None

    assert engine.resolve_prod_tuning(resolve, _SM120) is base
    _expect_error("Unsupported CUDA target", lambda: engine.resolve_prod_tuning(resolve, _SM80))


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


def test_compute_source_hash_scopes_vendor_and_tracks_kernel_closure(tmp_path: Path) -> None:
    """Host/opposite-vendor edits must not churn hashes, while imported GPU kernels must."""
    feat = tmp_path / "_demo"
    ext = tmp_path / "_shared_ext"
    host_files = ("__init__.py", "dispatch.py", "ops.py", "reference.py", "validation.py")
    for rel in (
        *host_files,
        "kernels/shared.py",
        "_nvidia/tuning.py",
        "_amd/tuning.py",
        "_amd/kernels/attn.py",
    ):
        p = feat / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x = 1\n", encoding="utf-8")
    ext.mkdir(parents=True, exist_ok=True)
    (ext / "sub").mkdir(parents=True, exist_ok=True)
    (ext / "__init__.py").write_text("from .sub import jit_kernel\n", encoding="utf-8")
    (ext / "sub" / "__init__.py").write_text(
        "from .jit_mod import jit_kernel\nfrom .unrelated import extra_kernel\n",
        encoding="utf-8",
    )
    (ext / "sub" / "jit_mod.py").write_text(
        "import triton\n@triton.jit\ndef jit_kernel(): pass\n", encoding="utf-8"
    )
    (ext / "sub" / "unrelated.py").write_text(
        "import triton.language as tl\nx = 1\n", encoding="utf-8"
    )
    (ext / "gpu_kernel.py").write_text("import triton.language as tl\nx = 1\n", encoding="utf-8")
    (ext / "host_helper.py").write_text("x = 1\n", encoding="utf-8")
    (feat / "_nvidia" / "kernels").mkdir(parents=True, exist_ok=True)
    (feat / "_nvidia" / "kernels" / "attn.py").write_text(
        "from ...._shared_ext import gpu_kernel, host_helper, jit_kernel\nx = 1\n",
        encoding="utf-8",
    )

    nv_mod, amd_mod = ModuleType("demo._nvidia.tuning"), ModuleType("demo._amd.tuning")
    nv_mod.__file__ = str(feat / "_nvidia" / "tuning.py")
    amd_mod.__file__ = str(feat / "_amd" / "tuning.py")

    nv0, amd0 = engine.compute_source_hash(nv_mod), engine.compute_source_hash(amd_mod)
    assert nv0 is not None
    assert amd0 is not None
    assert nv0 != amd0

    # Pure-Python host files (including dispatch.py), non-kernel helpers, and unrelated barrel
    # siblings behind multi-hop __init__.py re-exports are ignored.
    for host_file in host_files:
        (feat / host_file).write_text("x = 2\n", encoding="utf-8")
    (ext / "host_helper.py").write_text("x = 2\n", encoding="utf-8")
    (ext / "sub" / "unrelated.py").write_text(
        "import triton.language as tl\nx = 2\n", encoding="utf-8"
    )
    assert (engine.compute_source_hash(nv_mod), engine.compute_source_hash(amd_mod)) == (nv0, amd0)

    # Opposite-vendor edits stay isolated.
    (feat / "_amd" / "kernels" / "attn.py").write_text("x = 2\n", encoding="utf-8")
    amd1 = engine.compute_source_hash(amd_mod)
    assert (engine.compute_source_hash(nv_mod), amd1 != amd0) == (nv0, True)

    # Out-of-tree imported Triton/Gluon kernels (both tl and @triton.jit via multi-hop __init__)
    # invalidate the importing vendor only.
    (ext / "gpu_kernel.py").write_text("import triton.language as tl\nx = 2\n", encoding="utf-8")
    nv1 = engine.compute_source_hash(nv_mod)
    assert (nv1 != nv0, engine.compute_source_hash(amd_mod)) == (True, amd1)
    (ext / "sub" / "jit_mod.py").write_text(
        "import triton\n@triton.jit\ndef jit_kernel(): return 1\n", encoding="utf-8"
    )
    nv2 = engine.compute_source_hash(nv_mod)
    assert (nv2 != nv1, engine.compute_source_hash(amd_mod)) == (True, amd1)

    # Shared feature kernels invalidate both vendors.
    (feat / "kernels" / "shared.py").write_text("x = 2\n", encoding="utf-8")
    assert engine.compute_source_hash(nv_mod) != nv2
    assert engine.compute_source_hash(amd_mod) != amd1


def test_compute_source_hash_tracks_init_helpers_triton_launch_and_device_constants(
    tmp_path: Path,
) -> None:
    """Track local __init__ helpers, _triton launch helpers, star re-exports, and 2-hop consts."""
    root = tmp_path / "piper_kernels"
    files = {
        "__init__.py": "",
        "_validation.py": "V = 1\n",
        "_triton/__init__.py": "",
        "_triton/targets.py": "T = 1\n",
        "_triton/runtime.py": "R = 1\n",
        "_triton/amd_compiler_workarounds.py": "WA = 1\n",
        "_triton/grid.py": "from ._amd.grid import amd_grid\nG = 1\n",
        "_triton/_nvidia/__init__.py": "",
        "_triton/_nvidia/tma.py": "TMA = 1\n",
        "_triton/_amd/__init__.py": "",
        "_triton/_amd/grid.py": "def amd_grid(): return 1\n",
        "shared/__init__.py": "from .star_hub import *\nfrom .star_other import *\n",
        "shared/star_hub.py": (
            "from .used import used_kernel\nfrom .unrelated import unrelated_kernel\n"
        ),
        "shared/star_other.py": "import triton\n@triton.jit\ndef other_kernel(): pass\n",
        "shared/tc_only.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import triton.language as tl\n"
            "X = 1\n"
        ),
        "shared/ce_mod.py": (
            "import triton\n@triton.constexpr_function\ndef ce_helper(): return 1\n"
        ),
        "shared/_const_b.py": "B = 1\n",
        "shared/_const_a.py": "from ._const_b import B\nC = B\n",
        "shared/used.py": (
            "from typing import TYPE_CHECKING\n"
            "import triton\n"
            "from ._const_a import C\n"
            "if TYPE_CHECKING:\n"
            "    from piper_kernels.shared.unrelated import unrelated_kernel\n"
            "@triton.jit\n"
            "def used_kernel(): pass\n"
        ),
        "shared/unrelated.py": "import triton\n@triton.jit\ndef unrelated_kernel(): pass\n",
        "shared/_amd/__init__.py": (
            "from piper_kernels._triton.amd_compiler_workarounds import WA\n"
            "from piper_kernels.shared.star_other import *\n"
            "from piper_kernels.shared.unrelated import unrelated_kernel\n"
            "def amd_opts(): return WA\n"
        ),
        "ops/_demo/__init__.py": "",
        "ops/_demo/_launch.py": (
            "from piper_kernels._validation import V\n"
            "from piper_kernels._triton.targets import T\n"
            "from piper_kernels._triton.runtime import R\n"
            "from piper_kernels._triton.grid import G\n"
            "from piper_kernels.shared.tc_only import X\n"
            "from piper_kernels.shared.ce_mod import ce_helper\n"
        ),
        "ops/_demo/_nvidia/tuning.py": "X = 1\n",
        "ops/_demo/_nvidia/launch.py": (
            "import piper_kernels._triton._nvidia.tma as nv_tma\n"
            "from piper_kernels.shared import used_kernel\n"
        ),
        "ops/_demo/_amd/tuning.py": "X = 1\n",
        "ops/_demo/_amd/launch.py": (
            "from piper_kernels.shared import used_kernel\n"
            "from piper_kernels.shared._amd import amd_opts\n"
        ),
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    nv_mod = ModuleType("piper_kernels.ops._demo._nvidia.tuning")
    nv_mod.__file__ = str(root / "ops" / "_demo" / "_nvidia" / "tuning.py")
    amd_mod = ModuleType("piper_kernels.ops._demo._amd.tuning")
    amd_mod.__file__ = str(root / "ops" / "_demo" / "_amd" / "tuning.py")

    nv_h, amd_h = engine.compute_source_hash(nv_mod), engine.compute_source_hash(amd_mod)
    assert nv_h is not None
    assert amd_h is not None
    assert nv_h != amd_h

    def _mutate(rel: str, expect_nv: bool, expect_amd: bool) -> None:
        nonlocal nv_h, amd_h
        path = root / rel
        path.write_text(path.read_text(encoding="utf-8") + "# mut\n", encoding="utf-8")
        new_nv, new_amd = engine.compute_source_hash(nv_mod), engine.compute_source_hash(amd_mod)
        assert (new_nv != nv_h, new_amd != amd_h) == (expect_nv, expect_amd), rel
        nv_h, amd_h = new_nv, new_amd

    for rel in (
        "_validation.py",
        "_triton/targets.py",
        "_triton/runtime.py",
        "shared/unrelated.py",
        "shared/star_other.py",
        "shared/tc_only.py",
    ):
        _mutate(rel, False, False)
    for rel in (
        "_triton/amd_compiler_workarounds.py",
        "_triton/_amd/grid.py",
        "shared/_amd/__init__.py",
    ):
        _mutate(rel, False, True)
    _mutate("_triton/_nvidia/tma.py", True, False)
    for rel in ("_triton/grid.py", "shared/ce_mod.py", "shared/used.py", "shared/_const_b.py"):
        _mutate(rel, True, True)


def test_source_hash_files_tracks_real_shared_kernel_deps() -> None:
    """Verify real tuning modules track shared __init__ options, _triton launch, and constants."""
    src_root = Path(nv_trellis_linear_tuning.__file__).resolve().parents[5]

    def _tracked(mod: ModuleType) -> set[str]:
        return {p.relative_to(src_root).as_posix() for p in engine.source_hash_files(mod)}

    nv_trellis = _tracked(nv_trellis_linear_tuning)
    assert {
        "weights/trellis/_nvidia/gemm_w8a8.py",
        "weights/trellis/_nvidia/gemv_w8a8.py",
        "weights/trellis/_nvidia/isa.py",
        "weights/trellis/_constants.py",
        "_triton/compiler.py",
    } <= nv_trellis
    assert "weights/trellis/_layout.py" not in nv_trellis
    assert not any("_encoder" in rel for rel in nv_trellis)
    assert not any("_amd" in rel for rel in nv_trellis)

    amd_trellis = _tracked(amd_trellis_linear_tuning)
    assert {
        "weights/trellis/_amd/gemm_w8a8.py",
        "weights/trellis/_constants.py",
        "_triton/compiler.py",
        "_triton/amd_compiler_workarounds.py",
    } <= amd_trellis
    assert "weights/trellis/_layout.py" not in amd_trellis
    assert not any("_nvidia" in rel for rel in amd_trellis)

    assert {
        "attention/_kernels/piper/__init__.py",
        "attention/_kernels/piper/storage.py",
        "attention/_piper/kernels/__init__.py",
        "_triton/grid.py",
    } <= _tracked(nv_piper_tuning)
    assert "_triton/_amd/grid.py" not in _tracked(nv_piper_tuning)
    assert {
        "_triton/grid.py",
        "_triton/_amd/grid.py",
        "attention/_piper/kernels/__init__.py",
    } <= _tracked(amd_piper_tuning)
    nv_moe = _tracked(nv_moe_tuning)
    assert {
        "_triton/grid.py",
        "weights/trellis/_nvidia/gemm_w8a8.py",
        "weights/trellis/_constants.py",
    } <= nv_moe
    assert "weights/trellis/_layout.py" not in nv_moe
    amd_moe = _tracked(amd_moe_tuning)
    assert {
        "_triton/grid.py",
        "_triton/_amd/grid.py",
        "weights/trellis/_amd/gemm_w8a8.py",
        "weights/trellis/_constants.py",
    } <= amd_moe
    assert "weights/trellis/_layout.py" not in amd_moe

    # Decoupled shared modules must stay isolated from unrelated autotuned stages.
    isolated_helpers = {
        "_input_activations/kernels.py",
        "weights/_convrot/int8/kernels/quantize.py",
        "weights/_convrot/kernels/rotate.py",
    }
    for kv_mod in (
        amd_ring_kv_tuning,
        nv_ring_kv_tuning,
        amd_trellis_kv_tuning,
        nv_trellis_kv_tuning,
    ):
        tracked = _tracked(kv_mod)
        assert "weights/_convrot/int8/kernels/head_epilogue.py" in tracked
        assert tracked.isdisjoint(isolated_helpers)
    for linear_mod in (amd_int8_linear_tuning, nv_int8_linear_tuning):
        tracked = _tracked(linear_mod)
        assert tracked.isdisjoint(isolated_helpers)
        assert "weights/_convrot/int8/kernels/head_epilogue.py" not in tracked


def test_cold_weight_ring_views_rotation_and_llc_target_sizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 16B-aligned disjoint views, benchmarking rotation, and target LLC sizing."""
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

    # Eviction size derives from AcceleratorTarget LLC (gfx1201 64 MiB -> 2.7x, sm120 -> 256 cap).
    allocated, mib = [], 1024 * 1024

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
    exp_gfx1201 = ((int(64 * mib * engine._LLC_EVICTION_MULTIPLIER) + 15) // 16) * 16
    assert engine.ColdWeightRing(cuda, dtype=torch.uint8, target=_GFX1201).ring_bytes == exp_gfx1201
    assert allocated[-1] == ((exp_gfx1201,), torch.uint8)
    assert (
        engine.ColdWeightRing(
            cuda, dtype=torch.uint8, max_bytes=128 * mib, target=_GFX1201
        ).ring_bytes
        == 128 * mib
    )
    assert engine.ColdWeightRing(cuda, dtype=torch.uint8, target=_SM120).ring_bytes == 256 * mib

    # Explicit matching target on a live CUDA device still honors live L2 size (e.g. RTX 4090 72M).
    sm89 = engine.AcceleratorTarget("cuda", "sm89")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(engine.AcceleratorTarget, "from_device", classmethod(lambda _c, _d: sm89))
    monkeypatch.setattr(engine, "device_last_level_cache_bytes", lambda _d: 72 * mib)
    exp_sm89_72m = ((int(72 * mib * engine._LLC_EVICTION_MULTIPLIER) + 15) // 16) * 16
    assert (
        engine.llc_eviction_bytes(cuda, min_bytes=64 * mib, max_bytes=256 * mib, target=sm89)
        == exp_sm89_72m
    )


def test_bench_ms_routes_cold_l2_and_unrolled_cuda_graph_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _bench_ms routes cold_l2 vs warm CUDA/HIP Graph, falls back, and HIP graph routing."""
    events: list[str] = []

    def _rec(tag: str, val: float) -> float:
        events.append(tag)
        return val

    patch = monkeypatch.setattr
    patch(torch.cuda, "is_available", lambda: True)
    patch(torch.cuda, "synchronize", lambda: None)
    patch(
        engine,
        "bench_cudagraph_ms",
        lambda _f, *, warmup_ms, rep_ms, cold_l2=True: _rec(
            f"{'cold' if cold_l2 else 'warm'}:{warmup_ms}:{rep_ms}",
            1.25 if cold_l2 else 0.75,
        ),
    )
    patch(
        engine.triton.testing,
        "do_bench",
        lambda _f, *, warmup, rep, return_mode: _rec(f"eager:{warmup}:{rep}:{return_mode}", 2.0),
    )

    def _noop() -> None:
        pass

    assert engine._bench_ms(_noop, warmup_ms=2, rep_ms=5, use_cuda_graph=True) == 1.25
    assert (
        engine._bench_ms(_noop, warmup_ms=2, rep_ms=5, use_cuda_graph=True, cold_l2=False) == 0.75
    )
    assert engine._bench_ms(_noop, warmup_ms=2, rep_ms=5, use_cuda_graph=False) == 2.0
    assert events == ["cold:2:5", "warm:2:5", "eager:2:5:median"]

    patch(
        engine,
        "bench_cudagraph_ms",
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
        ("cuda", "trellis_kv.frozen_d128", (True, False)),
        ("hip", "trellis_kv.frozen_d128", (True, False)),
        ("cuda", "trellis_kv.tail_d128", (True, False)),
        ("hip", "trellis_kv.tail_d128", (True, False)),
    ):
        st = by_key[(backend_name, stage_id)]
        assert (st.use_cuda_graph, st.cold_l2) == exp_pair, (backend_name, stage_id)
    hip_a = (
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
    patch(
        engine,
        "bench_cudagraph_ms",
        lambda _f, *, warmup_ms, rep_ms, cold_l2=True: (
            hip_events.append(f"hip:{warmup_ms}:{rep_ms}:{cold_l2}"),
            1.0,
        )[1],
    )
    hip_defn = _make_stage("test.hip_graph", backends=("hip",), shapes=("s",), use_cuda_graph=True)
    engine.tune_stage(
        hip_defn,
        hip_defn.prepare(torch.device("cpu"), _GFX1201),
        _GFX1201,
        engine.TournamentConfig(compile_workers=1),
    )
    assert hip_events
    assert all(e.startswith("hip:") and e.endswith(":True") for e in hip_events)


def test_bench_cudagraph_ms_cold_l2_and_bounded_warm_unroll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bench_cudagraph_ms cold-L2 eviction and bounded warm unrolling (no 10x burn)."""
    state: dict[str, Any] = {
        "clock_ms": 0.0,
        "launch_ms": 0.8,
        "capturing": False,
        "flush_inits": 0,
        "flushes": 0,
    }
    captured: list[Any] = []
    orig_sum = torch.sum

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.ts = 0.0

        def record(self) -> None:
            self.ts = state["clock_ms"]

        def elapsed_time(self, end: _FakeEvent) -> float:
            return end.ts - self.ts

    class _FakeGraph:
        def __init__(self) -> None:
            self.captured_inner = 0
            self.replays = 0
            captured.append(self)

        def replay(self) -> None:
            self.replays += 1
            state["clock_ms"] += self.captured_inner * state["launch_ms"]

    class _FakeGraphCtx:
        def __init__(self, _graph: _FakeGraph, *, stream: object = None) -> None:
            assert stream is fake_stream

        def __enter__(self) -> None:
            state["capturing"] = True

        def __exit__(self, *_exc: object) -> None:
            state["capturing"] = False

    def _fake_flush_buf(_dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        state["flush_inits"] += 1
        return torch.zeros(4, dtype=torch.int32), torch.empty((), dtype=torch.int64)

    def _fake_sum(t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        state["flushes"] += 1
        state["clock_ms"] += 0.2
        return orig_sum(t, *args, **kwargs)  # type: ignore[call-overload]

    fake_stream = SimpleNamespace(wait_stream=lambda _other: None)
    for obj, attr, val in (
        (torch.cuda, "current_device", lambda: 0),
        (torch.cuda, "current_stream", lambda _dev=None: fake_stream),
        (torch.cuda, "Stream", lambda device=None: fake_stream),
        (torch.cuda, "stream", lambda _s: nullcontext()),
        (torch.cuda, "Event", _FakeEvent),
        (torch.cuda, "CUDAGraph", _FakeGraph),
        (torch.cuda, "graph", _FakeGraphCtx),
        (torch.cuda, "synchronize", lambda: None),
        (engine, "GraphWorkspace", lambda _dev: nullcontext()),
        (engine, "_readonly_l2_flush_buffer", _fake_flush_buf),
        (torch, "sum", _fake_sum),
    ):
        monkeypatch.setattr(obj, attr, val)

    def _fn() -> None:
        if state["capturing"]:
            captured[-1].captured_inner += 1
        else:
            # Simulate eager Python+HIP launch overhead (~0.1 ms) when not inside a graph.
            state["clock_ms"] += state["launch_ms"] + state["eager_overhead_ms"]

    # Checks cold_l2, launch_ms, eager_ovh, warmup_ms, n_graphs, n_inner, replays, flush stats.
    cases = (
        # single-launch cold-L2 + read-only flush: 1 graph, 5 est + 20 warmup (capped) + 100 timed
        (True, 0.8, 0.0, 25, 1, 1, 5 + 20 + 100, 1, 5 + 100),
        # ring/medium warm (2.5 ms) with short warmup=5: 40 ms floor -> 1 cal + 16 warmup + 40 timed
        (False, 2.5, 0.0, 5, 1, 1, 1 + 16 + 40, 0, 0),
        # ultra-heavy warm (25.0 ms): naturally stays at min 2 warmup replays (1 cal + 2 + 10 timed)
        (False, 25.0, 0.0, 5, 1, 1, 1 + 2 + 10, 0, 0),
        # huge eager overhead (0.5 ms GPU, 2.0 ms eager): n_cal=1 sees 0.5 ms GPU -> recaptures n=4
        (False, 0.5, 2.0, 25, 2, 4, 20 + 50, 0, 0),
        # light warm (0.04 ms) with short warmup=5: 2 graphs, floor raises warmup to 40 ms (20+50)
        (False, 0.04, 0.12, 5, 2, 50, 20 + 50, 0, 0),
        # exact calibration match (0.4 ms -> n_inner=5, 40 ms warmup floor): 1 graph (1 cal+20+50)
        (False, 0.4, 0.0, 25, 1, 5, 1 + 20 + 50, 0, 0),
        # tiny warm (0.001 ms): 2 graphs, n_inner capped at 500, n_warmup=30, n_repeat=50
        (False, 0.001, 0.1, 25, 2, 500, 30 + 50, 0, 0),
    )
    for (
        cold_l2,
        launch_ms,
        eager_ovh,
        warmup_ms,
        exp_graphs,
        exp_inner,
        exp_replays,
        exp_inits,
        exp_flushes,
    ) in cases:
        captured.clear()
        state.update(
            clock_ms=0.0, launch_ms=launch_ms, eager_overhead_ms=eager_ovh, flush_inits=0, flushes=0
        )
        got = engine.bench_cudagraph_ms(_fn, warmup_ms=warmup_ms, rep_ms=100, cold_l2=cold_l2)
        assert got == pytest.approx(launch_ms)
        assert len(captured) == exp_graphs
        assert (captured[-1].captured_inner, captured[-1].replays) == (exp_inner, exp_replays)
        assert (state["flush_inits"], state["flushes"]) == (exp_inits, exp_flushes)


def test_v2_builders_frontier_truncation_variants_and_nonzero_min_limit() -> None:
    """Verify V2 wave-schedule frontier truncation, area-scaled fallback, variants, and limits."""
    # 1. Default area scaling preserves distinct-area tiles under synthetic winner_ms=1.0,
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
    thr_spec = ThresholdSpec(min_limit=4)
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
    # Adaptive threshold registration with min_probe <= min_limit must fail fast.
    bad_thr_mod = ModuleType("bad_thr_mod")
    bad_thr_mod.SCHEMA = TuningSchema(  # type: ignore[attr-defined]
        arch_type=_VarArch,
        supported_archs=("sm120",),
        stages={"sched": var_spec, "thr": ThresholdSpec(min_limit=8)},
    )
    _expect_error(
        "must exceed min_limit",
        lambda: _v2.register_threshold_stage(
            stage_id="test_bad.thr",
            backends=("cuda",),
            description="bad",
            tuning=bad_thr_mod,
            stage_field="thr",
            min_probe=4,
            prepare=_default_prepare,
            register=False,
        ),
    )


@dataclass(frozen=True, slots=True)
class _ThrTestArch:
    thr: DispatchThreshold


def _run_adaptive_threshold_case(
    *,
    spec: ThresholdSpec,
    prod_limit: int | None,
    min_probe: int | None = None,
    max_probe: int = 4096,
    bisect_steps: int = 2,
    win_fn: Callable[[int], bool],
    spill_fn: Callable[[int, bool], int] | None = None,
) -> tuple[DispatchThreshold, list[int]]:
    schema = TuningSchema(
        arch_type=_ThrTestArch,
        supported_archs=("sm120",),
        stages={"thr": spec},
    )
    mod = ModuleType("fake_thr")
    mod.SCHEMA = schema  # type: ignore[attr-defined]
    mod.ARCH_TUNINGS = {"sm120": _ThrTestArch(DispatchThreshold(prod_limit))}  # type: ignore[attr-defined]
    mod.resolve_arch_tuning = lambda tgt: mod.ARCH_TUNINGS.get(tgt.architecture)  # type: ignore[attr-defined]
    mod.validate_tuning = lambda tbl, *, arch=None: schema.validate(tbl, arch=arch)  # type: ignore[attr-defined]

    stage = _v2.register_threshold_stage(
        stage_id="synthetic_thr.thr",
        backends=("cuda",),
        description="adaptive threshold test",
        tuning=mod,
        stage_field="thr",
        min_probe=min_probe,
        max_probe=max_probe,
        bisect_steps=bisect_steps,
        prepare=_default_prepare,
        register=False,
    )
    engine.validate_stage_space(stage)

    last: list[tuple[int, bool]] = []

    def _runners(pt: int) -> Callable[[bool], torch.Tensor]:
        def _run(enabled: bool) -> torch.Tensor:
            last.append((pt, enabled))
            return torch.ones(4, dtype=torch.float32)

        return _run

    def _bench(fn: object, _w: int, _r: int) -> float:
        assert callable(fn)
        fn()
        pt, enabled = last[-1]
        return (0.5 if win_fn(pt) else 2.0) if enabled else 1.0

    harness = engine.StageHarness(runners=_runners, spills=spill_fn)
    rep = engine.tune_stage(
        stage,
        harness,
        _SM120,
        engine.TournamentConfig(require_zero_spill=spill_fn is not None),
        bench_fn=_bench,
    )
    patch = stage.build_patch(rep)
    assert isinstance(patch, DispatchThreshold)
    engine.validate_stage_patch(stage, _SM120, patch)
    return patch, [r.shape for r in rep.results]


def test_adaptive_threshold_search_doubling_bisection_unbounded_and_spills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify adaptive doubling, bisection, unbounded None, physical cap, jitter, and spills."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    before = engine.discover_plugins()

    # 1. Immediate loss at min_probe stops in 1 probe and returns min_limit (disabled).
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0),
        prod_limit=0,
        min_probe=16,
        win_fn=lambda _pt: False,
    ) == (DispatchThreshold(0), [16])

    # 2. Interior crossover (~768) brackets 16..2048 and bisects (512, 1024) -> 768, 896.
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0),
        prod_limit=512,
        min_probe=16,
        max_probe=4096,
        win_fn=lambda pt: pt <= 800,
    ) == (DispatchThreshold(768), [16, 32, 64, 128, 256, 512, 768, 896, 1024, 2048])

    # 3. Always-winning pure crossover returns unbounded DispatchThreshold(None).
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0),
        prod_limit=512,
        min_probe=16,
        max_probe=4096,
        win_fn=lambda _pt: True,
    ) == (DispatchThreshold(None), [16, 32, 64, 128, 256, 512, 1024, 2048, 4096])

    # 4. Physical cap (max_limit=8): always-winning caps at 8; crossover at 6 bisects cleanly.
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0, max_limit=8),
        prod_limit=4,
        win_fn=lambda _pt: True,
    ) == (DispatchThreshold(8), [1, 2, 4, 8])
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0, max_limit=8),
        prod_limit=4,
        win_fn=lambda pt: pt <= 6,
    ) == (DispatchThreshold(6), [1, 2, 4, 6, 7, 8])

    # 5. Single noisy interior dip (1->0->1 at pt=64) does not terminate bracketing early.
    patch_jit, _ = _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0),
        prod_limit=0,
        min_probe=16,
        max_probe=2048,
        win_fn=lambda pt: pt <= 256 and pt != 64,
    )
    assert patch_jit == DispatchThreshold(256)

    # 6. Spill rejection at large pt automatically caps threshold below the spilling regime.
    patch_sp, _ = _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0),
        prod_limit=0,
        min_probe=16,
        max_probe=1024,
        win_fn=lambda _pt: True,
        spill_fn=lambda pt, enabled: 16 if (enabled and pt >= 256) else 0,
    )
    assert patch_sp == DispatchThreshold(224)
    assert engine.discover_plugins() == before


def test_adaptive_threshold_edge_bounds_arch_checks_and_reachability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify extra_check disables arch, min_limit>0, bisect=0, subrange cap, and reachability."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    before = engine.discover_plugins()

    def _reject_enabled(cfg: DispatchThreshold, _arch: str | None) -> None:
        if cfg.enabled:
            raise ValueError("disabled on arch")

    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0, extra_check=_reject_enabled),
        prod_limit=0,
        win_fn=lambda _pt: True,
    ) == (DispatchThreshold(0), [1])

    # Nonzero min_limit=1 supports disabled (1) and unbounded (None), plus bisect_steps=0.
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=1),
        prod_limit=1,
        max_probe=16,
        win_fn=lambda _pt: False,
    ) == (DispatchThreshold(1), [2])
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=1),
        prod_limit=None,
        max_probe=16,
        win_fn=lambda _pt: True,
    ) == (DispatchThreshold(None), [2, 4, 8, 16])
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0),
        prod_limit=0,
        min_probe=16,
        max_probe=128,
        bisect_steps=0,
        win_fn=lambda pt: pt <= 48,
    ) == (DispatchThreshold(32), [16, 32, 64, 128])

    # min_probe == upper_probe and max_probe < max_limit never extrapolate to unprobed max_limit.
    assert _run_adaptive_threshold_case(
        spec=ThresholdSpec(min_limit=0, max_limit=8),
        prod_limit=4,
        min_probe=4,
        max_probe=4,
        win_fn=lambda _pt: True,
    ) == (DispatchThreshold(4), [4])

    # validate_stage_space rejects unreachable shipped prod_thr limits.
    for bad_prod in (8, 64, 128):
        bad_schema = TuningSchema(
            arch_type=_ThrTestArch,
            supported_archs=("sm120",),
            stages={"thr": ThresholdSpec(min_limit=0)},
        )
        bad_mod = ModuleType("fake_thr_unreach")
        bad_mod.SCHEMA = bad_schema  # type: ignore[attr-defined]
        bad_mod.ARCH_TUNINGS = {"sm120": _ThrTestArch(DispatchThreshold(bad_prod))}  # type: ignore[attr-defined]
        bad_mod.resolve_arch_tuning = lambda tgt, m=bad_mod: m.ARCH_TUNINGS.get(tgt.architecture)  # type: ignore[attr-defined]
        bad_mod.validate_tuning = lambda tbl, *, arch=None, s=bad_schema: s.validate(tbl, arch=arch)  # type: ignore[attr-defined]
        bad_stage = _v2.register_threshold_stage(
            stage_id="synthetic_thr_unreach.thr",
            backends=("cuda",),
            description="unreachable prod test",
            tuning=bad_mod,
            stage_field="thr",
            min_probe=16,
            max_probe=64,
            prepare=_default_prepare,
            register=False,
        )
        _expect_error("unreachable", lambda s=bad_stage: engine.validate_stage_space(s))
    assert engine.discover_plugins() == before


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

    # Equal-area unmeasured (wave_cost=None) tiles must not raise TypeError in _prod_tile.
    eq_area_arch = replace(
        sm120_arch,
        minmax_score=WaveSchedule(
            tiles=(
                WaveTile(TileConfig(32, 64, 16, num_warps=4, num_stages=2)),
                WaveTile(TileConfig(64, 32, 16, num_warps=4, num_stages=2)),
            )
        ),
    )
    eq_prod = stage.prod_cfg(eq_area_arch, absent_shape)
    assert isinstance(eq_prod, engine.ParityBaseline)

    cands = engine.expand_candidates(
        stage,
        _SM120,
        absent_shape,
        validator=engine.make_candidate_validator(stage),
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
            return 64.0  # flat T -> steps to (32, 64) -> wave_ms = 64/64 = 1.0
        b = max(64.0, sk * 1.0) * (((raw_k // 128 + sk - 1) // sk) / 32.0)
        # probe_s=(4, 8) -> s_hi * 1.0 < s_lo * 4.0 -> active a=0, b=(4*1+8*4)/(16+64)=0.45.
        return b + {1: 0.0, 4: 1.0, 8: 4.0}[sk]

    res_nnls = cal_edge((32, 32), t32, _measure_nnls)
    assert (res_nnls.wave_ms, res_nnls.cta_ms) == pytest.approx((1.0, 64.0))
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

    # All exact residencies {3, 6, 8, 12, 16, 24, 32} CTAs/SM — including occ=16/24/32 where w=16
    # is still single-wave and fast occ=3/12 below the 60 us span floor — must recover exact costs.
    for occ, cta_ms in (
        (3, 80.0),
        (3, 0.012),
        (3, 0.001),
        (6, 80.0),
        (8, 80.0),
        (12, 80.0),
        (12, 0.012),
        (16, 80.0),
        (24, 80.0),
        (32, 80.0),
    ):
        launch = cta_ms / 3.0 if cta_ms < 1.0 else 5.0
        occ_curve = {
            32 * w: launch + ((w + occ - 1) // occ) * cta_ms
            for w in (1, 4, 8, 12, 16, 24, 32, 48, 64)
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

    # 3) High-knee 1-warp tile (cta/wave = 13.0, block_k = 32, k_ref = 8192 -> 256 K-tiles)
    #    extends Split-K probing to (16, 32) instead of falling back to sub-knee s=8.
    assert _v2._splitk_probe_splits(8192, 32, cta_ms=700.0, wave_ms=54.0) == (16, 32)
    assert _v2._splitk_probe_splits(8192, 64, cta_ms=300.0, wave_ms=250.0) == (2, 4, 8, 16)


def test_two_term_calibrator_aligns_splitk_to_multiple_of_three_occupancy() -> None:
    """Empirical occupancy verification aligns 3/6/12-CTA/SM Split-K without breaking 4-CTA/SM."""
    assert _v2._splitk_probe_splits(6144, 64, cta_ms=260.0, wave_ms=89.0, align_three=True) == (
        6,
        12,
        24,
    )
    assert _v2._splitk_probe_splits(6144, 32, cta_ms=1100.0, wave_ms=85.0, align_three=True) == (
        24,
        48,
    )
    assert _v2._splitk_probe_splits(4096, 128, cta_ms=20.0, wave_ms=10.0, align_three=True) == (
        2,
        4,
        8,
    )
    # ref_k_tiles < 48 (e.g. 24 K-tiles) falls back to pow2 so s keeps >=4 K-tiles/CTA.
    assert _v2._splitk_probe_splits(1536, 64, cta_ms=20.0, wave_ms=10.0, align_three=True) == (2, 4)

    t_occ6 = TileConfig(16, 128, 64, num_warps=2, num_stages=1)

    def _run_cal(
        num_mps: int,
        cost_fn: Callable[[int, int, int | None], float],
    ) -> tuple[list[tuple[int, int, int | None]], engine.WaveTileCalibration]:
        seen: list[tuple[int, int, int | None]] = []

        def _probe(
            _cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
        ) -> tuple[Callable[[], object], int]:
            return (lambda: seen.append((base_ctas, split_k, k))), 1

        def _measure(fn: Callable[[], object]) -> float:
            fn()
            base_ctas, sk, raw_k = seen[-1]
            return cost_fn((base_ctas * sk) // num_mps, sk, raw_k)

        cal = _v2.make_wave_calibrator(num_mps=num_mps, make_probe=_probe, k_ref=6144)
        return seen, cal((16, 128), t_occ6, _measure)

    # 1) 6-CTA/SM decode: w=1..4 share 1 batch (calibrator lands on rung 12), w=6 is exact while
    #    w=8 spikes at 2 batches -> empirical w=6 vs w=8 confirms 3-aligned (6, 12, 24).
    probes_6, res_occ6 = _run_cal(
        170,
        lambda w, sk, rk: (
            0.004
            + (0.260 if w == 1 else (0.310 if w <= 4 else ((w + 5) // 6) * 0.450))
            * ((1.0 if rk is None else rk / 6144.0) / sk)
            + (0.0 if (rk is None or sk == 1) else (0.002 + 0.0005 * sk))
        ),
    )
    assert [sk for _, sk, rk in probes_6 if rk is not None and sk > 1] == [6, 12, 24]
    assert res_occ6.split_max_s == 24
    assert res_occ6.split_fixed_ms == pytest.approx(0.002, rel=1e-6)
    assert res_occ6.split_slope_ms == pytest.approx(0.0005, rel=1e-6)

    # 2) 4-CTA/SM kernel whose w=4 sits near t_1 fails sat at (4, 8) and lands on rung (12, 24);
    #    w=6 vs w=8 verification sees w=6 quantized (0.75x ratio) and keeps pow2 (4, 8, 16).
    probes_4_unsat, res_occ4_unsat = _run_cal(
        170,
        lambda w, sk, rk: (
            (((w + 3) // 4) * 0.100) * ((1.0 if rk is None else rk / 6144.0) / sk)
            + (0.0 if (rk is None or sk == 1) else (0.002 + 0.0005 * sk))
        ),
    )
    assert [sk for _, sk, rk in probes_4_unsat if rk is not None and sk > 1] == [4, 8, 16]
    assert res_occ4_unsat.split_max_s == 16
    assert res_occ4_unsat.split_fixed_ms == pytest.approx(0.002, rel=1e-6)
    assert res_occ4_unsat.split_slope_ms == pytest.approx(0.0005, rel=1e-6)

    # 3) 12-CTA/SM kernel lands on rung (24, 48); cached w=12 vs w=16 detects 3-alignment with
    #    zero extra wave probes and selects (12, 24) (skipping sub-knee s=6).
    probes_12, res_occ12 = _run_cal(
        170,
        lambda w, sk, rk: (
            (((w + 11) // 12) * 0.300) * ((1.0 if rk is None else rk / 6144.0) / sk)
            + (0.0 if (rk is None or sk == 1) else (0.002 + 0.0005 * sk))
        ),
    )
    assert [sk for _, sk, rk in probes_12 if rk is not None and sk > 1] == [12, 24]
    assert all(ctas // 170 != 6 for ctas, _sk, rk in probes_12 if rk is None)
    assert res_occ12.split_max_s == 24
    assert res_occ12.split_fixed_ms == pytest.approx(0.002, rel=1e-6)
    assert res_occ12.split_slope_ms == pytest.approx(0.0005, rel=1e-6)

    # 4) Fast 4-CTA/SM kernel widening (4, 8) -> (12, 24) for timer span keeps occ_step=4 so
    #    Split-K stays on pow2 (4, 8, 16) without issuing an extra w=6 probe.
    probes_4, res_occ4 = _run_cal(
        32,
        lambda w, sk, rk: (
            0.001
            + max(0.012, w * 0.005) * ((1.0 if rk is None else rk / 6144.0) / sk)
            + (0.0 if (rk is None or sk == 1) else (0.001 + 0.0002 * sk))
        ),
    )
    assert max(ctas // 32 for ctas, sk, rk in probes_4 if rk is None and sk == 1) >= 24
    assert [sk for _, sk, rk in probes_4 if rk is not None and sk > 1] == [4, 8, 16]
    assert res_occ4.split_max_s == 16

    # build_wave_schedule projects split_slope with cal.split_max_s (24) rather than fallback 16.
    t_b = TileConfig(64, 128, 64, num_warps=4, num_stages=1)
    cal_a = engine.WaveTileCalibration(
        wave_ms=0.100,
        cta_ms=0.250,
        split_fixed_ms=0.048,
        split_slope_ms=0.001,
        k_ref=6144,
        split_max_s=24,
    )
    cal_b = engine.WaveTileCalibration(
        wave_ms=0.100,
        cta_ms=0.250,
        split_fixed_ms=0.0,
        split_slope_ms=0.003,
        k_ref=6144,
        split_max_s=24,
    )
    sched = _v2.build_wave_schedule(
        engine.StageReport(
            "split_max_s_test",
            (
                engine.ShapeResult((16, 128), t_occ6, 1.0, 0, t_occ6, 1.0, 1, calibration=cal_a),
                engine.ShapeResult((64, 128), t_b, 1.0, 0, t_b, 1.0, 1, calibration=cal_b),
            ),
            0.0,
            0.0,
            0.0,
        ),
        prune_dominated=False,
        label="split_max_s_test",
    )
    # shared_sf_ms = 0.048; t_b projects: 0.003 + (0.0 - 0.048) / 24 = 0.001 -> 0.010 wave units
    # (fallback s_hi=16 would clamp to 0.000).
    assert sched.tiles[1].split_slope == pytest.approx(0.01)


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

    # build_wave_schedule lifts split_fixed onto WaveSchedule from interior positive fits
    # (ignoring NNLS 0.0 boundary clamps on mega-tiles) while preserving R(s_hi).
    t16 = TileConfig(16, 32, 128)
    t32 = TileConfig(32, 32, 128)
    t64 = TileConfig(64, 64, 128)
    t128 = TileConfig(128, 64, 128)
    cal_a = engine.WaveTileCalibration(
        wave_ms=0.010, cta_ms=0.020, split_fixed_ms=0.008, split_slope_ms=0.0, k_ref=4096
    )
    cal_c = engine.WaveTileCalibration(
        wave_ms=0.015, cta_ms=0.020, split_fixed_ms=0.004, split_slope_ms=0.001, k_ref=4096
    )
    cal_b = engine.WaveTileCalibration(
        wave_ms=0.025, cta_ms=0.030, split_fixed_ms=0.0, split_slope_ms=0.002, k_ref=4096
    )
    cal_unsplit = engine.WaveTileCalibration(wave_ms=0.040, cta_ms=0.040)
    sched = _v2.build_wave_schedule(
        engine.StageReport(
            "sf_test",
            (
                engine.ShapeResult((16, 32), t16, 1.0, 0, t16, 1.0, 1, calibration=cal_a),
                engine.ShapeResult((32, 32), t32, 1.0, 0, t32, 1.0, 1, calibration=cal_c),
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
    # Median of interior positive fits [0.008, 0.004] is 0.006 -> 0.6 wave units (not dragged by 0).
    assert sched.split_fixed == pytest.approx(0.6)
    # Monotonic R(s_hi=8) preservation across tiles sharing block_k.
    assert sched.tiles[0].split_slope == pytest.approx(0.025)
    assert sched.tiles[1].split_slope == pytest.approx(0.075)
    assert sched.tiles[2].split_slope == pytest.approx(0.125)
    assert sched.tiles[3].split_slope is None

    # All-zero split_fixed fits still produce split_fixed == 0.0 cleanly.
    sched_zero = _v2.build_wave_schedule(
        engine.StageReport(
            "sf_zero",
            (engine.ShapeResult((64, 64), t64, 1.0, 0, t64, 1.0, 1, calibration=cal_b),),
            0.0,
            0.0,
            0.0,
        ),
        prune_dominated=False,
        label="sf_zero",
    )
    assert sched_zero.split_fixed == pytest.approx(0.0)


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


def test_split_fixed_base_ctas_decouples_launch_overhead_from_output_write() -> None:
    """Verify low-CTA capping isolates constant launch cost and transfers 1-wave write to slope."""
    tile = TileConfig(32, 64, 128)
    probes: list[tuple[int, int, int | None]] = []
    cal_fn = _v2.make_wave_calibrator(
        num_mps=32,
        make_probe=lambda _c, bc, sk, k: ((lambda: probes.append((bc, sk, k))), 1),
        k_ref=4096,
        split_fixed_base_ctas=1,
    )

    def _measure(fn: Callable[[], object]) -> float:
        fn()
        bc, sk, raw_k = probes[-1]
        if raw_k is None:
            w = bc // 32
            return 0.002 + max(0.020, w * 0.015)
        k_tiles = (raw_k + 127) // 128
        k_per_cta = (k_tiles + sk - 1) // sk
        sm_waves = (bc * sk + 31) // 32
        body = max(0.020, sm_waves * 0.015) * (k_per_cta / 32.0)
        # Constant 0.002 ms launch + base_ctas-scaled 0.010 ms output-write + 0.001 ms/split read.
        red = 0.0 if sk == 1 else (0.002 + (bc / 32.0) * (0.010 + 0.001 * sk))
        return 0.002 + body + red

    res = cal_fn((32, 64), tile, _measure)
    assert (1, 8, 4096) in probes
    assert (1, 1, 512) in probes
    # Single-CTA diff sees ~0.002 ms + (1/32)*(0.010 + 0.008) = 0.0025625 ms (not 0.012 ms!).
    assert res.split_fixed_ms == pytest.approx(0.0025625, rel=1e-5)
    # Constrained NNLS refits slope over s in {2, 4, 8} preserving 1-wave reduce cost.
    expected_slope = sum(s * ((0.012 + 0.001 * s) - 0.0025625) for s in (2, 4, 8)) / sum(
        s * s for s in (2, 4, 8)
    )
    assert res.split_slope_ms == pytest.approx(expected_slope, rel=1e-5)

    # Small-MP targets fall back to the largest legal s <= eff_mps // split_fixed_base_ctas,
    # and non-positive split_fixed_base_ctas fails fast.
    small_probes: list[tuple[int, int, int | None]] = []
    cal_small = _v2.make_wave_calibrator(
        num_mps=16,
        make_probe=lambda _c, bc, sk, k: ((lambda: small_probes.append((bc, sk, k))), 1),
        k_ref=4096,
        split_fixed_base_ctas=4,
    )

    def _measure_small(fn: Callable[[], object]) -> float:
        fn()
        bc, sk, raw_k = small_probes[-1]
        if raw_k is None:
            return 0.002 + max(0.020, (bc // 16) * 0.015)
        k_per_cta = ((raw_k + 127) // 128 + sk - 1) // sk
        body = max(0.020, ((bc * sk + 15) // 16) * 0.015) * (k_per_cta / 32.0)
        red = 0.0 if sk == 1 else (0.002 + (bc / 16.0) * (0.010 + 0.001 * sk))
        return 0.002 + body + red

    res_small = cal_small((32, 64), tile, _measure_small)
    assert (4, 4, 4096) in small_probes
    assert (4, 1, 1024) in small_probes
    assert res_small.split_fixed_ms == pytest.approx(0.002 + 0.25 * 0.014, rel=1e-5)

    with pytest.raises(ValueError, match="split_fixed_base_ctas"):
        _v2.make_wave_calibrator(
            num_mps=16,
            make_probe=lambda _c, _bc, _sk, _k: ((lambda: None), 1),
            k_ref=4096,
            split_fixed_base_ctas=0,
        )

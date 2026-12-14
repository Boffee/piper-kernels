"""CPU unit tests for Model C offline autotuner engine, JSON loader, and plugin search spaces."""

from __future__ import annotations

import importlib
import json
import os
import random
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import rdna4_available
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction

from piper_kernels._triton.targets import GFX1201_INT8_ACCUMULATOR_SEED, AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_sparse_piper.contracts import (
    SparseProjectionInputs,
)
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs
from piper_kernels.ops._moe_router.contracts import MoERouterInputs
from piper_kernels.ops._sampling.contracts import SamplingInputs
from scripts.autotune import _precompile, engine
from scripts.autotune.convrot_int8_conv3d import amd as amd_conv3d_stages
from scripts.autotune.convrot_int8_conv3d import nvidia as nv_conv3d_stages
from scripts.autotune.convrot_int8_linear import amd as amd_int8_stages
from scripts.autotune.convrot_int8_linear import nvidia as nv_int8_stages
from scripts.autotune.convrot_int8_piper import amd as amd_dense_stages
from scripts.autotune.convrot_int8_piper import nvidia as nv_dense_stages
from scripts.autotune.convrot_int8_sparse_piper import _harness as sparse_proj_harness
from scripts.autotune.convrot_int8_sparse_piper import amd as amd_sparse_proj_stages
from scripts.autotune.convrot_int8_sparse_piper import nvidia as nv_sparse_proj_stages
from scripts.autotune.moe_router import _harness as router_harness
from scripts.autotune.moe_router import amd as amd_router_stages
from scripts.autotune.moe_router import nvidia as nv_router_stages
from scripts.autotune.qkv_prepare import _harness as qkv_harness
from scripts.autotune.qkv_prepare import amd as amd_qkv_stages
from scripts.autotune.qkv_prepare import nvidia as nv_qkv_stages
from scripts.autotune.sampling import _harness as sampling_harness
from scripts.autotune.sampling import amd as amd_sampling_stages
from scripts.autotune.sampling import nvidia as nv_sampling_stages
from scripts.autotune.trellis_kv import amd as amd_stages
from scripts.autotune.trellis_kv import nvidia as nv_stages
from scripts.autotune.trellis_linear import amd as amd_linear_stages
from scripts.autotune.trellis_linear import nvidia as nv_linear_stages

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NVIDIA_TUNING_JSON = (
    _REPO_ROOT / "src" / "piper_kernels" / "attention" / "_trellis_kv" / "_nvidia" / "tuning.json"
)


@dataclass(frozen=True, slots=True)
class _SampleCfg:
    bm: int
    warps: int
    pdl: bool = False


@dataclass(frozen=True, slots=True)
class _AltCfg:
    bm: int
    stages: int = 2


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


def test_format_dataclass_literal_and_rule_compression() -> None:
    """Verify default omission and contiguous bucket compression for (d, m) rules."""
    assert engine.format_dataclass_literal(_SampleCfg(bm=16, warps=2)) == (
        "_SampleCfg(bm=16, warps=2)"
    )
    assert engine.format_dataclass_literal(_SampleCfg(bm=16, warps=2, pdl=True)) == (
        "_SampleCfg(bm=16, warps=2, pdl=True)"
    )

    c16 = _SampleCfg(bm=16, warps=2)
    c64 = _SampleCfg(bm=64, warps=4)
    c128 = _SampleCfg(bm=128, warps=8)
    report = engine.StageReport(
        name="sample",
        results=(
            engine.ShapeResult((128, 1), c16, 1.0, 0, c16, 1.0, 4),
            engine.ShapeResult((128, 8), c16, 1.0, 0, c16, 1.0, 4),
            engine.ShapeResult((128, 32), c64, 1.0, 0, c64, 1.0, 4),
            engine.ShapeResult((128, 64), c64, 1.0, 0, c64, 1.0, 4),
            engine.ShapeResult((128, 128), c128, 1.0, 0, c128, 1.0, 4),
            engine.ShapeResult((256, 8), c16, 1.0, 0, c16, 1.0, 4),
            engine.ShapeResult((256, 64), c128, 1.0, 0, c128, 1.0, 4),
        ),
        prep_s=0.1,
        coarse_s=0.2,
        fine_s=0.3,
    )
    rows = engine.compress_rules(report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1])
    assert rows == [
        (128, 8, c16),
        (128, 64, c64),
        (128, None, c128),
        (256, 8, c16),
        (256, None, c128),
    ]


def test_tuning_json_inherits_provenance_strict_validation_and_dir_layout(tmp_path: Path) -> None:
    """Verify JSON loader inherits, provenance isolation, strict checks, and dir layouts."""
    tags: dict[str, type] = {"sample": _SampleCfg, "alt": _AltCfg}
    single_file = tmp_path / "tuning.json"
    single_file.write_text(
        json.dumps(
            {
                "base": {
                    "provenance": {"source": "autotuned", "gpu": "GPU-A"},
                    "pdl": False,
                    "stage": {
                        "budget": 64,
                        "rules": [
                            {
                                "d": 128,
                                "max_m": 16,
                                "cfg": {"kind": "sample", "bm": 16, "warps": 2},
                            },
                            {"d": 128, "cfg": {"kind": "alt", "bm": 64}},
                        ],
                    },
                },
                "child": {
                    "inherits": "base",
                    "pdl": True,
                    "stage": {"budget": 128},
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = engine.load_arch_tunings(single_file, _MiniArch, tag_types=tags)
    assert loaded["base"] == _MiniArch(
        pdl=False,
        stage=_MiniStage(
            budget=64,
            rules=(
                _MiniRule(d=128, max_m=16, cfg=_SampleCfg(bm=16, warps=2)),
                _MiniRule(d=128, cfg=_AltCfg(bm=64)),
            ),
        ),
    )
    assert loaded["child"] == _MiniArch(
        pdl=True,
        stage=_MiniStage(budget=128, rules=loaded["base"].stage.rules),
    )
    bad_prov = tmp_path / "bad_prov.json"
    bad_prov.write_text(
        json.dumps(
            {
                "a": {
                    "provenance": "not-an-object",
                    "pdl": False,
                    "stage": {"budget": 1, "rules": []},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="provenance"):
        engine.load_arch_tunings(bad_prov, _MiniArch, tag_types=tags)

    split_dir = tmp_path / "tuning_dir"
    split_dir.mkdir()
    root_data = json.loads(single_file.read_text(encoding="utf-8"))
    for arch_name, entry in root_data.items():
        (split_dir / f"{arch_name}.json").write_text(json.dumps(entry), encoding="utf-8")
    loaded_dir = engine.load_arch_tunings(split_dir, _MiniArch, tag_types=tags)
    assert dict(loaded_dir) == dict(loaded)
    assert "provenance" not in json.loads((split_dir / "child.json").read_text(encoding="utf-8"))

    new_rules = (_MiniRule(d=128, cfg=_SampleCfg(bm=32, warps=4, pdl=True)),)
    assert engine.write_tuning_stage(
        split_dir,
        "child",
        "stage",
        new_rules,
        tag_types=tags,
        provenance={"source": "autotuned", "gpu": "GPU-B"},
    )
    assert not engine.write_tuning_stage(
        split_dir,
        "child",
        "stage",
        new_rules,
        tag_types=tags,
        provenance={"source": "autotuned", "gpu": "GPU-B"},
    )
    reloaded_dir = engine.load_arch_tunings(split_dir, _MiniArch, tag_types=tags)
    assert reloaded_dir["child"].stage.rules == new_rules
    assert reloaded_dir["child"].stage.budget == 128
    assert reloaded_dir["base"].stage.rules == loaded["base"].stage.rules

    cycle_file = tmp_path / "cycle.json"
    cycle_file.write_text(
        json.dumps({"a": {"inherits": "b"}, "b": {"inherits": "a"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cyclic"):
        engine.load_arch_tunings(cycle_file, _MiniArch, tag_types=tags)

    bad_field = tmp_path / "bad_field.json"
    bad_field.write_text(
        json.dumps({"a": {"pdl": False, "typo": 1, "stage": {"budget": 1, "rules": []}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown field"):
        engine.load_arch_tunings(bad_field, _MiniArch, tag_types=tags)

    bad_bool = tmp_path / "bad_bool.json"
    bad_bool.write_text(
        json.dumps({"a": {"pdl": False, "stage": {"budget": True, "rules": []}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected int"):
        engine.load_arch_tunings(bad_bool, _MiniArch, tag_types=tags)

    bad_kind = tmp_path / "bad_kind.json"
    bad_kind.write_text(
        json.dumps(
            {
                "a": {
                    "pdl": False,
                    "stage": {"budget": 1, "rules": [{"d": 128, "cfg": {"kind": "nope"}}]},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown config kind"):
        engine.load_arch_tunings(bad_kind, _MiniArch, tag_types=tags)


def test_write_stage_rules_validates_and_updates_json_in_place(tmp_path: Path) -> None:
    """Verify write_stage_rules updates tuning.json with provenance and rejects invalid tables."""
    cuda_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("cuda", "sm120"))
    nv_frozen = cuda_stages[0]
    nv_t = nv_stages.nv_tuning
    dest = tmp_path / "tuning.json"
    shutil.copy(_NVIDIA_TUNING_JSON, dest)

    before = dest.read_text(encoding="utf-8")
    bad_rules = (
        nv_t.Rule(
            d=128,
            cfg=nv_t.NvidiaDecodeM0Config(bm=16, warps=2, tile=64, ctas=6, maxnreg=168, pdl=True),
        ),
    )
    with pytest.raises(ValueError, match="d=256"):
        engine.write_stage_rules(
            nv_frozen, AcceleratorTarget("cuda", "sm120"), bad_rules, dest_override=dest
        )
    assert dest.read_text(encoding="utf-8") == before

    sm120_rules = nv_t.ARCH_TUNINGS["sm120"].frozen.rules
    out_path, changed = engine.write_stage_rules(
        nv_frozen,
        AcceleratorTarget("cuda", "sm121"),
        sm120_rules,
        provenance={"source": "autotuned", "gpu": "DGX Spark"},
        dest_override=dest,
    )
    assert out_path == dest
    assert changed
    written = json.loads(dest.read_text(encoding="utf-8"))
    assert written["sm121"]["inherits"] == "sm120"
    assert written["sm121"]["provenance"]["frozen"]["gpu"] == "DGX Spark"
    assert "frozen" not in written["sm120"].get("provenance", {})

    _, changed_again = engine.write_stage_rules(
        nv_frozen,
        AcceleratorTarget("cuda", "sm121"),
        sm120_rules,
        provenance={"source": "autotuned", "gpu": "DGX Spark"},
        dest_override=dest,
    )
    assert not changed_again


def test_triton_spills_reports_cached_hits_and_rejects_unlaunched_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify triton_spills intercepts kernel.run across cache hits and fails on missed launches."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class _FakeKernel:
        __name__ = "fake_kernel"

        def __init__(self, compiled_by_mode: dict[str, object]) -> None:
            self._compiled = compiled_by_mode

        def run(self, mode: str) -> object:
            return self._compiled[mode]

    compiled_clean = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={"amdgcn": "vgpr_spill_count: 0\nsgpr_spill_count: 0\n"},
    )
    # Register-only SGPR->VGPR-lane spills leave private_segment at 0 and are not scratch spills.
    compiled_sgpr_lane = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={
            "amdgcn": (
                "vgpr_spill_count: 0\nsgpr_spill_count: 4\namdhsa_private_segment_fixed_size 0\n"
            )
        },
    )
    compiled_priv_spill = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={
            "amdgcn": (
                "vgpr_spill_count: 0\nsgpr_spill_count: 4\namdhsa_private_segment_fixed_size 16\n"
            )
        },
    )
    compiled_spilling = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={"amdgcn": "vgpr_spill_count: 4\nsgpr_spill_count: 0\n"},
    )
    fake = _FakeKernel(
        {
            "clean": compiled_clean,
            "sgpr_lane": compiled_sgpr_lane,
            "priv_spill": compiled_priv_spill,
            "spilling": compiled_spilling,
        }
    )

    s1 = engine.triton_spills(fake, lambda: fake.run("spilling"))
    s2 = engine.triton_spills(fake, lambda: fake.run("spilling"))
    assert s1 == s2 == 4
    assert engine.triton_spills(fake, lambda: fake.run("sgpr_lane")) == 0
    assert engine.triton_spills(fake, lambda: fake.run("sgpr_lane"), include_amd_sgpr=True) == 4
    assert engine.compiled_spills(compiled_sgpr_lane, include_amd_sgpr=True) == 4
    assert engine.triton_spills(fake, lambda: fake.run("priv_spill")) == 16

    worst = engine.triton_spills(
        fake,
        [lambda: fake.run("clean"), lambda: fake.run("spilling")],
    )
    assert worst == 4
    # Restoring must not leave an instance-bound 'run' shadowing class-level patching.
    assert "run" not in fake.__dict__

    with pytest.raises(RuntimeError, match="did not launch"):
        engine.triton_spills(fake, lambda: None)

    with pytest.raises(ValueError, match="at least one probe"):
        engine.triton_spills(fake, [])

    # Real Triton JITFunction probes must force warmup=True (zero GPU launches, zero sync).
    class _FakeJit(JITFunction):
        def __init__(self, compiled: object) -> None:
            self._compiled = compiled
            self.__name__ = "fake_jit"

    seen_warmups: list[bool] = []
    orig_jit_run = JITFunction.run

    def _stub_jit_run(jit_self: object, *_args: object, **kwargs: object) -> object:
        seen_warmups.append(bool(kwargs.get("warmup", False)))
        return jit_self._compiled  # type: ignore[attr-defined]

    def _fail_sync() -> None:
        raise AssertionError("JITFunction spill probe must not synchronize GPU")

    monkeypatch.setattr(JITFunction, "run", _stub_jit_run)
    monkeypatch.setattr(torch.cuda, "synchronize", _fail_sync)
    jit_target = _FakeJit(compiled_sgpr_lane)
    jit_helper = _FakeJit(compiled_spilling)
    assert (
        engine.triton_spills(
            jit_target,
            lambda: (jit_target.run(warmup=False), jit_helper.run(warmup=False)),
            include_amd_sgpr=True,
        )
        == 4
    )
    assert seen_warmups == [True, True]
    assert JITFunction.run is _stub_jit_run
    monkeypatch.setattr(JITFunction, "run", orig_jit_run)


def test_cuda_ptxas_spill_sidecar_parsing_and_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CUDA spill detection parses ptxas logs, validates sidecars, and overrides n_spills."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    assert _precompile._parse_ptxas_spill_stores("") is None
    assert (
        _precompile._parse_ptxas_spill_stores(
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        )
        == 0
    )
    assert (
        _precompile._parse_ptxas_spill_stores(
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "128 bytes stack frame, 104 bytes spill stores, 96 bytes spill loads\n"
        )
        == 104
    )

    with knobs.cache.scope():
        knobs.cache.dir = str(tmp_path)
        assert _precompile.read_cuda_spill_stores("missing_hash") is None

        # Valid sidecar (zero spills overrides false-positive n_spills=2).
        _precompile._write_cuda_spill_stores("clean_hash", 0)
        assert _precompile.read_cuda_spill_stores("clean_hash") == 0
        # Valid sidecar (104B spills overrides false-negative n_spills=0).
        _precompile._write_cuda_spill_stores("spill_hash", 104)
        assert _precompile.read_cuda_spill_stores("spill_hash") == 104

        # Corrupt / stale / invalid sidecars are ignored safely.
        for bad_hash, content in (
            ("corrupt_hash", "{not valid json"),
            ("stale_ver", json.dumps({"triton_version": "0.0.0-old", "spill_store_bytes": 0})),
            (
                "bool_val",
                json.dumps({"triton_version": triton.__version__, "spill_store_bytes": True}),
            ),
            (
                "neg_val",
                json.dumps({"triton_version": triton.__version__, "spill_store_bytes": -4}),
            ),
        ):
            sidecar = tmp_path / bad_hash / _precompile._PTXAS_SPILL_SIDECAR
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(content, encoding="utf-8")
            assert _precompile.read_cuda_spill_stores(bad_hash) is None

        cuda_target = SimpleNamespace(backend="cuda")
        clean_cuda = SimpleNamespace(
            hash="clean_hash",
            metadata=SimpleNamespace(target=cuda_target, global_scratch_size=0),
            n_spills=2,
            src=None,
            asm={},
        )
        spilling_cuda = SimpleNamespace(
            hash="spill_hash",
            metadata=SimpleNamespace(target=cuda_target, global_scratch_size=0),
            n_spills=0,
            src=None,
            asm={},
        )

        class _FakeCudaKernel:
            __name__ = "fake_cuda"

            def run(self, obj: object) -> object:
                return obj

        fake = _FakeCudaKernel()
        assert engine.triton_spills(fake, lambda: fake.run(clean_cuda)) == 0
        assert engine.triton_spills(fake, lambda: fake.run(spilling_cuda)) == 104


def test_tune_stage_tracks_rejections_clones_refs_and_memoizes_spills(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify screening catches expected skips, checks all runners, clones refs, and memoizes."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = AcceleratorTarget("cuda", "sm120")

    def _fake_bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        return 1.0 if fn() is not None else 2.0

    buf = torch.zeros(4, dtype=torch.float32)

    def _inplace_runner(cfg: _SampleCfg) -> torch.Tensor:
        if cfg.bm == 99:
            raise engine.UnsupportedCandidateError("unsupported tile")
        buf.fill_(1.0 if cfg.bm != 32 else 5.0)
        return buf

    def _second_runner(cfg: _SampleCfg) -> torch.Tensor:
        return torch.full((4,), 9.0 if cfg.bm == 64 else 1.0, dtype=torch.float32)

    c_prod = _SampleCfg(bm=16, warps=2)
    c_spilling = _SampleCfg(bm=128, warps=8)

    defn = engine.StageDefinition(
        stage_id="synthetic.stage",
        backends=("cuda",),
        description="Synthetic stage",
        shapes=((128, 16),),
        space=(
            engine.CandidateFamily(
                _SampleCfg,
                axes={("bm", "warps"): ((16, 2), (32, 2), (64, 4), (128, 8), (99, 2))},
            ),
        ),
        prod_cfg=lambda _arch, _s: c_prod,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: []),
    )
    harness = engine.StageHarness(
        runners=lambda _s: [_inplace_runner, _second_runner],
        spills=lambda _s, c: 8 if c == c_spilling else 0,
    )
    report = engine.tune_stage(
        defn,
        harness,
        target,
        engine.TournamentConfig(require_zero_spill=True, coarse_anchor_only=False),
        bench_fn=_fake_bench,
    )
    res = report.results[0]
    assert res.winner == c_prod
    assert dict(res.rejected) == {"parity": 2, "spill": 1, "unsupported": 1}
    assert "rej=parity:2,spill:1,unsupported:1" in engine.format_report(report)

    json_path = tmp_path / "run.json"
    engine.write_json_run(
        json_path,
        target=target,
        gpu_name="Fake GPU",
        opts=engine.TournamentConfig(require_zero_spill=True),
        stages=[engine.report_to_dict(report, stage_id="synthetic.stage", rules=[c_prod])],
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["environment"]["architecture"] == "sm120"
    assert payload["stages"][0]["results"][0]["rejected"]["parity"] == 2
    assert payload["stages"][0]["rules"] == [{"bm": 16, "warps": 2}]

    broken_defn = engine.StageDefinition(
        stage_id="synthetic.broken",
        backends=("cuda",),
        description="Broken probe",
        shapes=lambda _t: [(128, 16)],
        space=(engine.FixedCandidate(c_prod, reason="single probe candidate"),),
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: torch.zeros(1)),
    )
    broken_harness = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.zeros(1),
        spills=lambda _s, _c: (_ for _ in ()).throw(RuntimeError("Spill probe did not launch")),
    )
    with pytest.raises(RuntimeError, match="did not launch"):
        engine.tune_stage(broken_defn, broken_harness, target, bench_fn=_fake_bench)

    spill_calls: list[tuple[int, _SampleCfg]] = []

    def _counting_spills(shape: tuple[int, int], cfg: _SampleCfg) -> int:
        spill_calls.append((shape[0], cfg))
        return 0

    memo_defn = engine.StageDefinition(
        stage_id="synthetic.memo",
        backends=("cuda",),
        description="Memo spill",
        shapes=lambda _t: [(128, 8), (128, 16), (128, 64), (256, 8), (256, 64)],
        space=(engine.FixedCandidate(c_prod, reason="single memo candidate"),),
        spill_key=lambda s, c: (s[0], c),
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: torch.zeros(1)),
    )
    memo_harness = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.zeros(1),
        spills=_counting_spills,
    )
    engine.tune_stage(memo_defn, memo_harness, target, bench_fn=_fake_bench)
    assert spill_calls == [(128, c_prod), (256, c_prod)]


def test_anchor_coarse_screening_verifies_full_parity_in_fine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify anchor-first coarse cuts runner calls and still enforces full multi-runner parity."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = AcceleratorTarget("cuda", "sm120")

    c_prod = _SampleCfg(bm=16, warps=2)
    c_bad_non_anchor = _SampleCfg(bm=32, warps=2)
    c_fast_valid = _SampleCfg(bm=64, warps=4)
    c_slow = _SampleCfg(bm=128, warps=8)
    latencies = {c_prod: 10.0, c_bad_non_anchor: 2.0, c_fast_valid: 5.0, c_slow: 20.0}

    calls: list[tuple[int, _SampleCfg]] = []

    def _r0(cfg: _SampleCfg) -> torch.Tensor:
        calls.append((0, cfg))
        return torch.full((4,), 9.0 if cfg == c_bad_non_anchor else 1.0, dtype=torch.float32)

    def _r1(cfg: _SampleCfg) -> torch.Tensor:
        calls.append((1, cfg))
        return torch.ones(4, dtype=torch.float32)

    def _r2(cfg: _SampleCfg) -> torch.Tensor:
        calls.append((2, cfg))
        return torch.ones(4, dtype=torch.float32)

    def _fake_bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        before = len(calls)
        fn()
        cfg = calls[before][1]
        return latencies[cfg]

    defn = engine.StageDefinition(
        stage_id="synthetic.anchor",
        backends=("cuda",),
        description="Anchor-first screening test",
        shapes=((128, 16),),
        space=(
            engine.CandidateFamily(
                _SampleCfg,
                axes={("bm", "warps"): ((16, 2), (32, 2), (64, 4), (128, 8))},
            ),
        ),
        prod_cfg=lambda _arch, _s: c_prod,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: []),
    )
    harness = engine.StageHarness(runners=lambda _s: [_r0, _r1, _r2])
    report = engine.tune_stage(
        defn,
        harness,
        target,
        engine.TournamentConfig(coarse_anchor_only=True, top_k=2),
        bench_fn=_fake_bench,
    )
    res = report.results[0]
    # c_bad_non_anchor passed anchor (_r1) fastest, but failed _r0 parity in fine -> c_fast_valid
    assert res.winner == c_fast_valid
    assert dict(res.rejected) == {"parity": 1}
    # c_slow was only ever screened on the anchor runner (_r1), never on _r0 or _r2.
    assert [idx for idx, cfg in calls if cfg == c_slow] == [1, 1]

    # PrecompilePool(max_workers=1) is a clean no-op on CPU.
    with engine.PrecompilePool(max_workers=1) as pool:
        assert pool.precompile([lambda: None]) == 0

    # ephemeral_triton_cache isolates TRITON_CACHE_DIR / binary-only knobs and cleans up on exit.
    orig_cache_env = os.environ.get("TRITON_CACHE_DIR")
    orig_cache_knob = knobs.cache.dir
    orig_bin_env = os.environ.get("TRITON_STORE_BINARY_ONLY")
    orig_bin_knob = knobs.compilation.store_binary_only
    with engine.ephemeral_triton_cache(store_binary_only=True) as tmp_cache:
        assert tmp_cache.is_dir()
        assert os.environ["TRITON_CACHE_DIR"] == str(tmp_cache)
        assert str(knobs.cache.dir) == str(tmp_cache)
        if orig_bin_env is None:
            assert os.environ["TRITON_STORE_BINARY_ONLY"] == "1"
            assert knobs.compilation.store_binary_only is True
    assert not tmp_cache.exists()
    assert os.environ.get("TRITON_CACHE_DIR") == orig_cache_env
    assert knobs.cache.dir == orig_cache_knob
    assert os.environ.get("TRITON_STORE_BINARY_ONLY") == orig_bin_env
    assert knobs.compilation.store_binary_only == orig_bin_knob


def test_declarative_search_space_schema_refine_legality_and_describe() -> None:
    """Verify schema checks, coupled/refine axes, ValueError-only filtering, and describe."""
    target = AcceleratorTarget("cuda", "sm120")

    # Fail-fast import-time schema validation on CandidateFamily, Refine, Guard, FixedCandidate.
    with pytest.raises(ValueError, match="unknown field"):
        engine.CandidateFamily(_SampleCfg, axes={"bm": 16, "warps": 2, "typo": 1})
    with pytest.raises(ValueError, match="missing required"):
        engine.CandidateFamily(_SampleCfg, axes={"bm": (16, 32)})
    with pytest.raises(ValueError, match="duplicate field"):
        engine.CandidateFamily(_SampleCfg, axes={"bm": 16, ("bm", "warps"): ((16, 2),)})
    with pytest.raises(ValueError, match="both axes and derive"):
        engine.CandidateFamily(
            _SampleCfg,
            axes={"bm": 16, "warps": 2},
            derive={"warps": lambda _t, _s, _f: 2},
        )
    with pytest.raises(ValueError, match="immutability"):
        engine.CandidateFamily(_SampleCfg, axes={"bm": [16, 32], "warps": 2})
    with pytest.raises(ValueError, match="2-tuples"):
        engine.CandidateFamily(_SampleCfg, axes={("bm", "warps"): ((16, 2, 3),)})
    with pytest.raises(ValueError, match="not in values"):
        engine.Refine((4, 6, 8), coarse=10)
    with pytest.raises(ValueError, match="non-empty"):
        engine.Guard("   ", lambda _t, _s: True)
    with pytest.raises(ValueError, match="non-empty"):
        engine.FixedCandidate(None, reason="")

    # Coupled axes + Refine + ValueError-only legality filter + non-ValueError bug propagation.
    space = (
        engine.CandidateFamily(
            _SampleCfg,
            axes={
                "bm": (16, 32),
                "warps": engine.Refine((1, 2, 4, 8), coarse=4),
                "pdl": (False, True),
            },
            where=(
                engine.Guard(
                    "not (bm=32 and pdl=True)", lambda _t, _s, c: not (c.bm == 32 and c.pdl)
                ),
            ),
        ),
    )

    def _legality_filter(_t: AcceleratorTarget, _s: int, cfg: _SampleCfg) -> None:
        if cfg.bm == 16 and cfg.warps > 4:
            raise ValueError("bm=16 does not support >4 warps")

    core, exps = engine.expand_coarse_space(space, target, 128, validator=_legality_filter)
    assert core == [
        _SampleCfg(bm=16, warps=4, pdl=False),
        _SampleCfg(bm=16, warps=4, pdl=True),
        _SampleCfg(bm=32, warps=4, pdl=False),
    ]
    assert exps[0].raw_count == 4
    assert exps[0].legal_count == 4
    assert len(exps[0].candidates) == 3

    # Refine respects legality filter AND handles prod finalists with non-seed refined axis values.
    refined = engine.expand_refine_space(
        space,
        target,
        128,
        [_SampleCfg(bm=16, warps=2, pdl=False)],
        validator=_legality_filter,
    )
    assert refined == [
        _SampleCfg(bm=16, warps=1, pdl=False),
        _SampleCfg(bm=16, warps=2, pdl=False),
        _SampleCfg(bm=16, warps=4, pdl=False),
    ]

    # Non-ValueError errors in validator (code bugs) must crash loudly rather than filter silently.
    def _buggy_validator(_t: AcceleratorTarget, _s: int, _cfg: _SampleCfg) -> None:
        raise TypeError("unexpected internal bug")

    with pytest.raises(TypeError, match="unexpected internal bug"):
        engine.expand_coarse_space(space, target, 128, validator=_buggy_validator)

    # Dead active family and writable production-coverage drift both fail CPU validation.
    dead_stage = engine.StageDefinition(
        stage_id="synthetic.dead_family",
        backends=("cuda",),
        description="Dead family",
        tuning=nv_stages.nv_tuning,
        rules_field=None,
        shapes=lambda _t: [(128, 16)],
        space=(
            engine.FixedCandidate(
                nv_stages.nv_tuning.TailConfig(16, 32, 4, 2), reason="valid baseline"
            ),
            engine.CandidateFamily(
                nv_stages.nv_tuning.TailConfig,
                axes={"bm": 16, "bn": 32, "warps": 4, "stages": 2},
                where=(engine.Guard("impossible guard", lambda _t, _s, _c: False),),
            ),
        ),
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: None),
    )
    with pytest.raises(ValueError, match="produced 0 legal kept candidates"):
        engine.validate_stage_space(dead_stage)

    drift_stage = engine.StageDefinition(
        stage_id="synthetic.prod_drift",
        backends=("cuda",),
        description="Prod drift",
        tuning=nv_stages.nv_tuning,
        rules_field="reduce",
        shapes=(4, 8, 16, 32),
        space=(
            engine.CandidateFamily(
                nv_stages.nv_tuning.NvidiaReduceConfig,
                axes={"block_s": (4, 8, 16, 32), "warps": (1, 2)},
            ),
        ),
        prod_cfg=lambda arch, sk: nv_stages.nv_tuning.match_split_k_rule(
            arch.reduce.rules, has_frozen=True, split_k=sk
        ),
        build_rules=nv_stages.build_reduce_rules,
        candidate_rule=lambda sk, c: nv_stages.nv_tuning.ReduceRule(max_split_k=sk, cfg=c),
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: None),
    )
    with pytest.raises(ValueError, match="outside the declared search space"):
        engine.validate_stage_space(drift_stage)


def test_all_registered_autotune_search_spaces_are_valid_on_cpu() -> None:
    """Exhaustively validate every registered stage's search space on every GPU arch (CPU-only)."""
    all_stages = engine.discover_plugins()
    hip_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("hip", "gfx1201"))
    cuda_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("cuda", "sm120"))

    assert [s.stage_id for s in hip_stages] == [
        "trellis_kv.frozen",
        "trellis_kv.tail",
        "trellis_kv.reduce",
        "trellis_kv.sparse_union",
        "trellis_kv.encoder",
        "trellis_kv.quant",
    ]
    assert [s.stage_id for s in cuda_stages] == [
        "trellis_kv.frozen",
        "trellis_kv.tail",
        "trellis_kv.reduce",
        "trellis_kv.sparse_union",
        "trellis_kv.encoder",
        "trellis_kv.pdl_epilogue",
        "trellis_kv.pdl_max_prep_grid_x",
        "trellis_kv.pdl_max_epilogue_tokens",
    ]

    # Every candidate across every arch in ARCH_TUNINGS must satisfy validate_tuning(),
    # every active family must produce >=1 candidate, and every registered stage must be writable
    # with 100% production coverage and lossless round-tripping.
    for defn in all_stages:
        assert defn.is_writable, f"Registered autotune stage {defn.stage_id!r} must be writable"
        engine.validate_stage_space(defn)
        if defn.tuning is not None:
            feature_pkg = defn.tuning.__name__.rsplit(".", 2)[0]
            contracts_mod = importlib.import_module(f"{feature_pkg}.contracts")
            allowed_stages = contracts_mod.SHARED_STAGES | getattr(
                defn.tuning, "VENDOR_STAGES", frozenset()
            )
            stage_key = defn.target_field or defn.stage_name
            assert stage_key in allowed_stages, (
                f"Autotune stage {defn.stage_id!r} ({stage_key!r}) not in declared stages "
                f"{sorted(allowed_stages)} for {defn.tuning.__name__}"
            )

    hip_linear = engine.select_stages(
        ["trellis_linear"], target=AcceleratorTarget("hip", "gfx1201")
    )
    cuda_linear = engine.select_stages(
        ["trellis_linear"], target=AcceleratorTarget("cuda", "sm120")
    )
    assert [s.stage_id for s in hip_linear] == [
        "trellis_linear.gemm",
        "trellis_linear.gemv",
        "trellis_linear.gemv_fused",
        "trellis_linear.scratch",
    ]
    assert [s.stage_id for s in cuda_linear] == [
        "trellis_linear.gemm",
        "trellis_linear.gemv",
        "trellis_linear.use_pdl",
        "trellis_linear.gemm_l2_crossover",
        "trellis_linear.scratch",
    ]

    # --describe formatting succeeds on CPU for both trellis_kv and trellis_linear stages,
    # including partial-shape subsets (must not drop candidates on missing catch-all dims).
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    for stage_defn, tgt, token, cov in (
        (cuda_stages[0], sm120, "NvidiaPrefillM1WSConfig", "16/16"),
        (hip_stages[1], gfx1201, "TailConfig", "14/14"),
        (cuda_linear[0], sm120, "NvidiaGemmRegimeConfig", "5/5"),
        (cuda_linear[1], sm120, "NvidiaGemvConfig", "48/48"),
        (cuda_linear[2], sm120, "PDL", "1/1"),
        (cuda_linear[3], sm120, "fused SMEM W8A8 GEMM", "5/5"),
        (cuda_linear[4], sm120, "NvidiaScratchTuning", "1/1"),
        (hip_linear[0], gfx1201, "AmdGemmTileConfig", "14/14"),
        (hip_linear[1], gfx1201, "AmdGemvSplitkConfig", "13/13"),
        (hip_linear[2], gfx1201, "AmdGemvFusedConfig", "20/20"),
        (hip_linear[3], gfx1201, "AmdScratchTuning", "1/1"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert f"Production coverage: {cov}" in desc
    partial_frozen = engine.replace(cuda_stages[0], shapes=((128, 16),))
    assert "28 coarse / 84 total candidates" in engine.describe_stage_space(partial_frozen, sm120)

    # Every .rules table across all modern tuning.json files is writable (0 manual/report-only).
    coverage = engine.stage_coverage_summary()
    assert coverage
    assert all(status == "writable" for _, _, status in coverage), (
        f"Non-writable tuning.json stages: {coverage}"
    )
    linear_cov = [row for row in coverage if "convrot/trellis" in row[0]]
    assert linear_cov == [
        ("ops/_linear/convrot/trellis/_amd", "gemv", "writable"),
        ("ops/_linear/convrot/trellis/_amd", "gemv_fused", "writable"),
        ("ops/_linear/convrot/trellis/_amd", "gemm", "writable"),
        ("ops/_linear/convrot/trellis/_amd", "scratch", "writable"),
        ("ops/_linear/convrot/trellis/_nvidia", "use_pdl", "writable"),
        ("ops/_linear/convrot/trellis/_nvidia", "gemm", "writable"),
        ("ops/_linear/convrot/trellis/_nvidia", "gemv", "writable"),
        ("ops/_linear/convrot/trellis/_nvidia", "scratch", "writable"),
    ]

    # Duplicate registrations and invalid stage attributes fail loudly.
    with pytest.raises(ValueError, match="Duplicate"):
        engine.register_stage(cuda_stages[0])
    with pytest.raises(ValueError, match="no attribute"):
        engine.register_stage(
            engine.StageDefinition(
                stage_id="synthetic.bad_attr",
                backends=("cuda",),
                description="Invalid stage attr",
                tuning=nv_stages.nv_tuning,
                rules_field="does_not_exist",
                shapes=lambda _t: [(128, 16)],
                space=(engine.FixedCandidate(1, reason="dummy"),),
                prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: None),
            )
        )
    with pytest.raises(ValueError, match="Unknown selector"):
        engine.select_stages(["nonexistent_op"], target=AcceleratorTarget("hip", "gfx1201"))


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

    seen_sgpr_flags: list[bool] = []

    def _fake_triton_spills(
        _kernel: object, probes: object, *, include_amd_sgpr: bool = False
    ) -> int:
        seen_sgpr_flags.append(include_amd_sgpr)
        assert isinstance(probes, list)
        for p in probes:
            p()
        return 0

    monkeypatch.setattr(amd_linear_stages, "device_sm_count", lambda _dev: 32)
    monkeypatch.setattr(amd_linear_stages, "make_prepared_fixture", _fake_fixture)
    monkeypatch.setattr(amd_linear_stages.amd_launch, "launch_gemm", _fake_launch_gemm)
    monkeypatch.setattr(amd_linear_stages, "triton_spills", _fake_triton_spills)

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
    assert seen_sgpr_flags == [True, True]


def test_stage_coarse_anchor_only_false_screens_all_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify StageDefinition(coarse_anchor_only=False) prevents anchor-tie drops."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    seen_runners: list[int] = []
    # Two candidates tie on runner[1] (anchor), but cfg_a wins cleanly on runner[0].
    cfg_a = _SampleCfg(bm=16, warps=2)
    cfg_b = _SampleCfg(bm=32, warps=4)
    times = {
        (0, cfg_a): 1.0,
        (0, cfg_b): 4.0,
        (1, cfg_a): 2.0,
        (1, cfg_b): 1.9,
    }
    last_call: list[tuple[int, _SampleCfg]] = []

    def _make_runner(idx: int):
        def _run(cfg: _SampleCfg) -> torch.Tensor:
            seen_runners.append(idx)
            last_call.append((idx, cfg))
            return torch.ones(4, dtype=torch.float32)

        return _run

    def _fake_bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        fn()
        return times[last_call[-1]]

    defn = engine.StageDefinition(
        stage_id="synthetic.no_anchor",
        backends=("hip",),
        description="Multi-regime crossover stage",
        shapes=(0,),
        space=(engine.CandidateFamily(_SampleCfg, axes={("bm", "warps"): ((16, 2), (32, 4))}),),
        prepare=lambda _d, _t: engine.StageHarness(
            runners=lambda _s: [_make_runner(0), _make_runner(1)]
        ),
        coarse_anchor_only=False,
    )
    harness = defn.prepare(torch.device("cpu"), AcceleratorTarget("hip", "gfx1201"))
    report = engine.tune_stage(
        defn,
        harness,
        AcceleratorTarget("hip", "gfx1201"),
        engine.TournamentConfig(top_k=1, coarse_anchor_only=True),
        bench_fn=_fake_bench,
    )
    assert report.results[0].winner == cfg_a
    assert {0, 1}.issubset(set(seen_runners))


@triton.jit
def _noop_ast_probe_kernel(x_ptr, block: tl.constexpr):
    offs = tl.arange(0, block)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs))


def test_precompile_capture_intercepts_triton_compile_ast_source(tmp_path: Path) -> None:
    """Verify PrecompilePool._capture intercepts triton.compile(ASTSource) and reuses sidecars."""
    gpu_target = GPUTarget("cuda", 89, 32)
    sig = {"x_ptr": "*fp32"}
    consts = {"block": 32}
    attrs = {(0,): [["tt.divisibility", 16]]}
    opts = {"num_warps": 1, "num_stages": 1}

    def _compile_probe() -> object:
        return triton.compile(
            ASTSource(_noop_ast_probe_kernel, sig, consts, attrs),
            target=gpu_target,
            options=opts,
        )

    with knobs.cache.scope():
        knobs.cache.dir = str(tmp_path)
        pool = _precompile.PrecompilePool(max_workers=2)
        results: list[object] = []
        jobs = pool._capture(
            [lambda: results.append(_compile_probe()), lambda: results.append(_compile_probe())],
            skip_errors=(),
        )
        assert results == [None, None]
        assert len(jobs) == 1
        assert jobs[0].qualname == "_noop_ast_probe_kernel"
        assert jobs[0].signature == sig

        if sys.platform == "linux":
            # Compiling through _compile_one writes both the Triton cache entry and CUDA sidecar
            # with the exact same cache hash so subsequent captures skip it.
            assert _precompile._compile_one(jobs[0]) is True
            assert _precompile.read_cuda_spill_stores(jobs[0].cache_hash) == 0
            assert pool._capture([_compile_probe], skip_errors=()) == []
            compiled = _compile_probe()
            assert compiled is not None
            assert getattr(compiled, "hash", None) == jobs[0].cache_hash
            assert engine.compiled_spills(compiled) == 0


def test_convrot_int8_linear_rule_compression() -> None:
    """Verify ConvRot INT8 autotune describe, coverage, and 2-D/AMD rule compression."""
    nv_int8_desc = engine.describe_stage_space(
        nv_int8_stages.GEMM, AcceleratorTarget("cuda", "sm120")
    )
    assert "NvidiaGemmConfig[gluon_tma]" in nv_int8_desc
    assert "Production coverage: 40/40" in nv_int8_desc
    for nv_arch in ("sm80", "sm89", "sm120"):
        nv_target = AcceleratorTarget("cuda", nv_arch)
        nv_validator = engine.make_candidate_validator(nv_int8_stages.GEMM, nv_target)
        for shape in nv_int8_stages.GEMM.shapes:
            core, _ = engine.expand_coarse_space(
                nv_int8_stages.GEMM.space, nv_target, shape, validator=nv_validator
            )
            assert core, (nv_arch, shape)
    amd_int8_desc = engine.describe_stage_space(
        amd_int8_stages.GEMM, AcceleratorTarget("hip", "gfx1201")
    )
    assert "AmdGemmConfig" in amd_int8_desc
    assert "Production coverage: 8/8" in amd_int8_desc
    for amd_arch in ("gfx1201", "gfx1200"):
        amd_target = AcceleratorTarget("hip", amd_arch)
        validator = engine.make_candidate_validator(amd_int8_stages.GEMM, amd_target)
        for shape in amd_int8_stages.GEMM.shapes:
            core, _ = engine.expand_coarse_space(
                amd_int8_stages.GEMM.space, amd_target, shape, validator=validator
            )
            assert core, (amd_arch, shape)
    for stage_defn, tgt, token in (
        (nv_int8_stages.GEMV, AcceleratorTarget("cuda", "sm89"), "NvidiaGemvTuning"),
        (nv_int8_stages.GEMV, AcceleratorTarget("cuda", "sm120"), "dp4a GEMV disabled"),
        (nv_int8_stages.MULTI_GEMM, AcceleratorTarget("cuda", "sm120"), "NvidiaMultiGemmTuning"),
        (amd_int8_stages.MULTI_GEMM, AcceleratorTarget("hip", "gfx1201"), "AmdMultiGemmTuning"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert "Production coverage: 1/1" in desc
    int8_cov = [row for row in engine.stage_coverage_summary() if "convrot/int8/" in row[0]]
    assert int8_cov == [
        ("ops/_conv3d/convrot/int8/_amd", "preparation", "writable"),
        ("ops/_conv3d/convrot/int8/_amd", "convolution", "writable"),
        ("ops/_conv3d/convrot/int8/_nvidia", "preparation", "writable"),
        ("ops/_conv3d/convrot/int8/_nvidia", "convolution", "writable"),
        ("ops/_linear/convrot/int8/_amd", "gemm", "writable"),
        ("ops/_linear/convrot/int8/_amd", "multi_gemm", "writable"),
        ("ops/_linear/convrot/int8/_nvidia", "gemm", "writable"),
        ("ops/_linear/convrot/int8/_nvidia", "gemv", "writable"),
        ("ops/_linear/convrot/int8/_nvidia", "multi_gemm", "writable"),
    ]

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


def _assert_stage_roundtrip[ShapeT, CfgT](
    defn: engine.StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
    winner_for_shape: Callable[[Any, ShapeT], CfgT] | None = None,
) -> tuple[Any, Any]:
    assert defn.tuning is not None
    assert defn.target_field is not None
    assert defn.prod_cfg is not None
    arch_name = engine.resolve_tuning_arch(defn.tuning, target)
    base = defn.tuning.ARCH_TUNINGS[arch_name]
    pick = defn.prod_cfg if winner_for_shape is None else winner_for_shape
    results = tuple(
        engine.ShapeResult(
            shape=shape,
            winner=pick(base, shape),
            winner_ms=0.01,
            winner_spills=0,
            prod_cfg=defn.prod_cfg(base, shape),
            prod_ms=0.01,
            evaluated=1,
        )
        for shape in defn.resolve_shapes(target)
    )
    report = engine.StageReport(defn.stage_id, results, 0.0, 0.0, 0.0)
    patch = engine.build_stage_patch(defn, report)
    engine.validate_stage_patch(defn, target, patch)
    rebuilt = engine.apply_stage_patch(base, defn.target_field, patch)
    for res in results:
        matched = defn.prod_cfg(rebuilt, res.shape)
        assert matched == res.winner, (arch_name, res.shape, matched, res.winner)
    payload = patch["rules"] if defn.rules_field is not None and isinstance(patch, dict) else patch
    return rebuilt, payload


def test_amd_gemv_and_fused_rule_builders_preserve_all_winners_without_shadowing() -> None:
    """Verify build_amd_gemv_rules and build_amd_gemv_fused_rules round-trip every tier cleanly."""
    amd_tuning = amd_linear_stages.amd_tuning
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    # 1. Prepared GEMV: distinct winners across (bs, rows, n_per_sm, max_k) must not shadow each
    #    other, M>1 K<=4096 LDS rules omit redundant max_in_features=4096 and automatically cover
    #    multi-proj M=1 K>4096 (allow_splitk=False), and matching wave tiers collapse to catch-all.
    def _pick_gemv(
        _base: object, shape: tuple[int, int, int | None, int | None]
    ) -> amd_tuning.AmdGemvConfig:
        bs, rows, n_tier, max_k = shape
        if bs == 256 and rows <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS:
            if rows > 1 and max_k == 4096:
                return amd_tuning.AmdGemvLdsConfig(num_warps=4 if rows == 4 else 8, rows_per_warp=1)
            if rows == 1 and max_k == 2048 and n_tier is None:
                return amd_tuning.AmdGemvLdsConfig(num_warps=8, rows_per_warp=2)
            if rows == 1 and max_k is None:
                return amd_tuning.AmdGemvSplitkConfig(warps_k=8 if n_tier == 128 else 4)
            return amd_tuning.AmdGemvSplitkConfig(warps_k=8)
        if bs == 128:
            return amd_tuning.AmdGemvWaveConfig(unroll_k=4, max_split_k=8 if n_tier == 4 else 1)
        return amd_tuning.AmdGemvWaveConfig(unroll_k=2, max_split_k=8 if n_tier == 4 else 1)

    rebuilt_arch, built_gemv = _assert_stage_roundtrip(amd_linear_stages.GEMV, gfx1201, _pick_gemv)
    # 7 multiwarp rules + 4 wave rules (bs=256 & bs=64 share the universal tail).
    assert len(built_gemv) == 11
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

    # 2. Fused rotquant GEMV: distinct winners across (K, rows, n_per_sm) round-trip cleanly.
    fused_idx = {s: idx for idx, s in enumerate(amd_linear_stages.GEMV_FUSED.shapes)}

    def _pick_fused(
        _base: object, shape: tuple[int, int, int | None]
    ) -> amd_tuning.AmdGemvFusedConfig:
        k, rows, _ = shape
        nw = 16 if (k == 1024 or (k == 2048 and rows <= 2) or (k == 4096 and rows == 1)) else 32
        rpw = (1, 2, 4, 8, 12)[(fused_idx[shape] + rows) % 5]
        return amd_tuning.AmdGemvFusedConfig(num_warps=nw, rows_per_warp=rpw)

    _assert_stage_roundtrip(amd_linear_stages.GEMV_FUSED, gfx1201, _pick_fused)


def test_convrot_int8_conv3d_rule_compression() -> None:
    """Verify ConvRot INT8 Conv3D autotune describe, 100% coverage, and INT8 parity helper."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    for stage_defn, tgt, token, cov in (
        (nv_conv3d_stages.PREPARATION, sm120, "NvidiaPreparationConfig", "16/16"),
        (nv_conv3d_stages.CONVOLUTION, sm120, "NvidiaConvolutionConfig", "24/24"),
        (nv_conv3d_stages.CONVOLUTION, sm89, "NvidiaConvolutionConfig", "24/24"),
        (amd_conv3d_stages.PREPARATION, gfx1201, "AmdPreparationConfig", "6/6"),
        (amd_conv3d_stages.CONVOLUTION, gfx1201, "AmdConvolutionConfig", "25/25"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert f"Production coverage: {cov}" in desc

    # INT8 preparation parity permits rare <=1-LSB FP32 tie-crossings and rejects real drift.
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


def test_convrot_int8_conv3d_amd_boundaries_and_zero_spill() -> None:
    """Verify AMD Conv3D rule-builder boundary contracts and live RDNA4 zero-spill probes."""
    amd_conv_rebuilt, _ = _assert_stage_roundtrip(
        amd_conv3d_stages.CONVOLUTION, AcceleratorTarget("hip", "gfx1201")
    )
    # Narrow outputs / tiny rows keep block_n=64; unaligned outputs (384) keep wide 128-col tiles.
    assert (
        amd_conv3d_stages.amd_tuning.match_convolution_config(
            amd_conv_rebuilt, rows=3072, outputs=32
        ).block_n
        == 64
    )
    assert (
        amd_conv3d_stages.amd_tuning.match_convolution_config(
            amd_conv_rebuilt, rows=18, outputs=384
        ).block_n
        == 64
    )
    assert (
        amd_conv3d_stages.amd_tuning.match_convolution_config(
            amd_conv_rebuilt, rows=20160, outputs=384
        ).block_n
        == 128
    )

    if rdna4_available():
        dev = torch.device("cuda:0")
        target = AcceleratorTarget.from_device(dev)
        prep_harness = amd_conv3d_stages.PREPARATION.prepare(dev, target)
        conv_harness = amd_conv3d_stages.CONVOLUTION.prepare(dev, target)
        assert prep_harness.spills is not None
        assert conv_harness.spills is not None
        for arch_name in ("gfx1200", "gfx1201"):
            arch_tbl = amd_conv3d_stages.amd_tuning.ARCH_TUNINGS[arch_name]
            for prep_rule in arch_tbl.preparation.rules:
                assert prep_harness.spills(prep_rule.max_channels, prep_rule.cfg) == 0, (
                    arch_name,
                    prep_rule,
                )
            for conv_rule in arch_tbl.convolution.rules:
                assert conv_harness.spills((1280, 256), conv_rule.cfg) == 0, (
                    arch_name,
                    conv_rule,
                )


def test_qkv_prepare_autotune_describe_and_rule_compression() -> None:
    """Verify qkv_prepare stage discovery, coverage, 2-D compression, and zero-spill probes."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    assert [s.stage_id for s in engine.select_stages(["qkv_prepare"], target=sm120)] == [
        "qkv_prepare.prepare",
        "qkv_prepare.prepare_pdl",
    ]
    assert [s.stage_id for s in engine.select_stages(["qkv_prepare"], target=gfx1201)] == [
        "qkv_prepare.prepare"
    ]
    for stage, tgt in (
        (nv_qkv_stages.PREPARE, sm120),
        (nv_qkv_stages.PREPARE, sm89),
        (amd_qkv_stages.PREPARE, gfx1201),
        (amd_qkv_stages.PREPARE, gfx1200),
    ):
        desc = engine.describe_stage_space(stage, tgt)
        assert "PrepareConfig" in desc
        assert "Production coverage: 30/30" in desc

    pdl_sm120 = engine.describe_stage_space(nv_qkv_stages.PREPARE_PDL, sm120)
    assert "-> prepare" in pdl_sm120
    assert "Production coverage: 6/6" in pdl_sm120
    pdl_sm89 = engine.describe_stage_space(nv_qkv_stages.PREPARE_PDL, sm89)
    assert "requires hardware PDL support" in pdl_sm89

    qkv_cov = [row for row in engine.stage_coverage_summary() if "_qkv_prepare" in row[0]]
    assert qkv_cov == [
        ("attention/_qkv_prepare/_amd", "prepare", "writable"),
        ("attention/_qkv_prepare/_nvidia", "prepare", "writable"),
    ]

    # Non-identical d tiers keep their sealing catch-all so smaller d never leaks into wider d's
    # max_tokens rules, while identical trailing tiers and 1-point interior ties collapse cleanly.
    c1 = qkv_harness.PrepareConfig(num_warps=1, tokens_per_cta=1)
    c2 = qkv_harness.PrepareConfig(num_warps=2, tokens_per_cta=1)
    c4 = qkv_harness.PrepareConfig(num_warps=4, tokens_per_cta=1)
    c_blip = qkv_harness.PrepareConfig(num_warps=1, tokens_per_cta=8)
    synthetic = engine.StageReport(
        name="qkv_prepare.prepare",
        results=(
            engine.ShapeResult((64, 1), c2, 1.0, 0, c1, 1.0, 4),
            engine.ShapeResult((64, 64), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((64, 256), c_blip, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((64, 1024), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((128, 1), c4, 1.0, 0, c1, 1.0, 4),
            engine.ShapeResult((128, 64), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((128, 1024), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((256, 1), c1, 1.0, 0, c1, 1.0, 4),
            engine.ShapeResult((256, 1024), c1, 1.0, 0, c1, 1.0, 16),
        ),
        prep_s=0.0,
        coarse_s=0.0,
        fine_s=0.0,
    )
    rules = qkv_harness.build_prepare_rules(synthetic)
    assert rules == (
        qkv_harness.PrepareRule(max_head_dim=64, max_tokens=1, cfg=c2),
        qkv_harness.PrepareRule(max_head_dim=64, cfg=c1),
        qkv_harness.PrepareRule(max_head_dim=128, max_tokens=1, cfg=c4),
        qkv_harness.PrepareRule(cfg=c1),
    )
    assert qkv_harness.match_prepare_config(rules, head_dim=64, total_tokens=1) == c2
    assert qkv_harness.match_prepare_config(rules, head_dim=64, total_tokens=256) == c1
    assert qkv_harness.match_prepare_config(rules, head_dim=128, total_tokens=1) == c4
    assert qkv_harness.match_prepare_config(rules, head_dim=256, total_tokens=1) == c1

    if rdna4_available():
        dev = torch.device("cuda:0")
        target = AcceleratorTarget.from_device(dev)
        harness = amd_qkv_stages.PREPARE.prepare(dev, target)
        assert harness.spills is not None
        for rule in amd_qkv_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].prepare.rules:
            head_dim = 1024 if rule.max_head_dim is None else rule.max_head_dim
            assert harness.spills((head_dim, 16), rule.cfg) == 0, (head_dim, rule.cfg)


def _module_stages(module_name: str) -> list[engine.StageDefinition[object, object]]:
    mod = importlib.import_module(module_name)
    return [val for val in vars(mod).values() if isinstance(val, engine.StageDefinition)]


def _check_flat_plugin_layout(
    op: str,
    stages: list[engine.StageDefinition[object, object]],
    flat_path: Path,
    pkg_dir: Path,
) -> list[str]:
    if not flat_path.is_file() or pkg_dir.is_dir():
        return [f"single-stage shared-config op must live in flat scripts/autotune/{op}.py"]
    mod_stage_ids = {id(s) for s in _module_stages(f"scripts.autotune.{op}")}
    missing = [s.stage_id for s in stages if id(s) not in mod_stage_ids]
    return [f"stages not bound on scripts.autotune.{op}: {missing}"] if missing else []


def _check_subpackage_plugin_layout(
    op: str,
    stages: list[engine.StageDefinition[object, object]],
    flat_path: Path,
    pkg_dir: Path,
) -> list[str]:
    if not pkg_dir.is_dir() or flat_path.is_file():
        return [f"multi-stage/vendor-divergent op must live in scripts/autotune/{op}/"]
    issues: list[str] = []
    vendor_stage_ids: dict[str, set[int]] = {}
    for vendor, backend in (("amd", "hip"), ("nvidia", "cuda")):
        if not (pkg_dir / f"{vendor}.py").is_file():
            continue
        vstages = _module_stages(f"scripts.autotune.{op}.{vendor}")
        vendor_stage_ids[backend] = {id(st) for st in vstages}
        for st in vstages:
            if st.backends != (backend,) or st.op != op:
                issues.append(f"{vendor}.py registered {st.stage_id} with backends={st.backends!r}")
    for s in stages:
        if len(s.backends) != 1 or id(s) not in vendor_stage_ids.get(s.backends[0], set()):
            issues.append(
                f"{s.stage_id} ({s.backends}) not registered in matching "
                f"scripts/autotune/{op}/{{amd,nvidia}}.py"
            )
    return issues


def test_autotune_plugin_layout_matches_stage_divergence() -> None:
    """Enforce deterministic 1-file vs. vendor subpackage layout across all autotune ops."""
    autotune_root = _REPO_ROOT / "scripts" / "autotune"
    by_op: dict[str, list[engine.StageDefinition[object, object]]] = {}
    for defn in engine.discover_plugins():
        by_op.setdefault(defn.op, []).append(defn)

    offenders: dict[str, list[str]] = {}
    for op, stages in sorted(by_op.items()):
        distinct_stages = {s.stage_id for s in stages}
        cfg_classes = {
            entry.cfg_cls
            for s in stages
            for entry in s.space
            if isinstance(entry, engine.CandidateFamily)
        }
        has_vendor_cfg = any(cls.__name__.startswith(("Nvidia", "Amd")) for cls in cfg_classes)
        needs_subpackage = len(distinct_stages) > 1 or has_vendor_cfg
        flat_path = autotune_root / f"{op}.py"
        pkg_dir = autotune_root / op
        issues = (
            _check_subpackage_plugin_layout(op, stages, flat_path, pkg_dir)
            if needs_subpackage
            else _check_flat_plugin_layout(op, stages, flat_path, pkg_dir)
        )
        if issues:
            offenders[op] = issues

    assert not offenders, (
        "scripts/autotune/ plugin layout must match stage divergence (1 stage + shared vendor-"
        "neutral *Config -> flat scripts/autotune/<op>.py; >1 stage or Nvidia*/Amd* *Config -> "
        f"scripts/autotune/<op>/{{__init__.py, amd.py, nvidia.py}}): {offenders}"
    )


def test_convrot_int8_sm8x_tier_smoothing_caps_distinct_configs() -> None:
    """Verify SM8x dynamic-M smoothing caps configs, preserves steady, and maps N<=128."""
    sm89_desc = engine.describe_stage_space(nv_int8_stages.GEMM, AcceleratorTarget("cuda", "sm89"))
    assert "Production coverage: 40/40" in sm89_desc
    assert "NvidiaGemmConfig[gluon_tma] (active on 0/40 shapes)" in sm89_desc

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
            # Narrow tier (64) should emit max_out_features=128 on SM8x.
            engine.ShapeResult((16, 64), c_16_a, 1.0, 0, c_16_a, 1.0, 1),
            engine.ShapeResult((8192, 64), c_128_triton, 1.0, 0, c_128_triton, 1.0, 1),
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


def test_composable_series_and_candidate_rule_primitives() -> None:
    """Verify 1-D series smoothing/RLE helpers and StageDefinition.candidate_rule guards."""
    assert sorted([None, 512, 64, 128], key=engine.bound_sort_key) == [64, 128, 512, None]
    assert engine.collapse_interior_ties(["a", "b", "a", "c", "d", "c"]) == [
        "a",
        "a",
        "a",
        "c",
        "c",
        "c",
    ]
    assert engine.enforce_monotonic_key([16, 64, 32, 128], key=int) == [16, 64, 64, 128]
    assert engine.enforce_monotonic_key([16, 256, 64, 128], key=int, preserve_last=True) == [
        16,
        128,
        128,
        128,
    ]
    assert engine.cap_tier_keys(
        [16, 32, 64, 256, 1024],
        [16, 32, 64, 128, 128],
        key=int,
        limit=3,
        can_promote=lambda w, _cur, nxt: w >= nxt,
    ) == [16, 16, 64, 128, 128]
    assert engine.collapse_runs([(96, "a"), (64, "a"), (1280, "b")], min_bound=127) == [
        (127, "a"),
        (None, "b"),
    ]
    assert engine.collapse_runs([(None, "z"), (256, "z"), (64, "a")]) == [(64, "a"), (None, "z")]
    assert engine.prune_identical_tiers(
        {None: [(None, "b")], 64: [(None, "a")], 256: [(None, "b")], 512: [(None, "b")]}
    ) == [64, None]

    # StageDefinition rejects conflicting or report-only candidate_rule declarations.
    dummy_space = (engine.FixedCandidate(1, reason="test"),)
    with pytest.raises(ValueError, match="at most one"):
        engine.StageDefinition(
            stage_id="test.conflict",
            backends=("cuda",),
            description="conflict test",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_conv3d_stages.nv_tuning,
            rules_field="preparation",
            candidate_rule=lambda _s, c: c,
            validate_candidate=lambda _t, _s, _c: None,
        )
    with pytest.raises(ValueError, match="writable tuning"):
        engine.StageDefinition(
            stage_id="test.report_only",
            backends=("cuda",),
            description="report-only test",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_conv3d_stages.nv_tuning,
            rules_field=None,
            candidate_rule=lambda _s, c: c,
        )
    with pytest.raises(ValueError, match="build_rules"):
        engine.StageDefinition(
            stage_id="test.no_build_rules",
            backends=("cuda",),
            description="missing build_rules test",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_conv3d_stages.nv_tuning,
            rules_field="preparation",
            candidate_rule=lambda _s, c: c,
        )
    with pytest.raises(ValueError, match="candidate_rule or validate_candidate"):
        engine.StageDefinition(
            stage_id="test.no_validator",
            backends=("cuda",),
            description="missing validator test",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_conv3d_stages.nv_tuning,
            rules_field="preparation",
            build_rules=lambda _r: (),
        )
    lossy_prep = engine.replace(
        nv_conv3d_stages.PREPARATION,
        build_rules=lambda report: (
            nv_conv3d_stages.nv_tuning.NvidiaPreparationRule(cfg=report.results[-1].winner),
        ),
    )
    with pytest.raises(ValueError, match="round-trip mismatch"):
        engine.validate_stage_space(lossy_prep)


def test_writable_trellis_kv_sparse_union_and_encoder_roundtrip() -> None:
    """Verify writable trellis_kv sparse_union/encoder builders and direct arch resolution."""
    assert (
        engine.resolve_tuning_arch(nv_stages.nv_tuning, AcceleratorTarget("cuda", "sm121"))
        == "sm121"
    )
    with pytest.raises(KeyError, match="Unsupported tuning target"):
        engine.resolve_tuning_arch(nv_stages.nv_tuning, AcceleratorTarget("cuda", "sm90"))

    for arch in ("gfx1200", "gfx1201"):
        _assert_stage_roundtrip(amd_stages.SPARSE_UNION, AcceleratorTarget("hip", arch))
    for arch in ("sm80", "sm89", "sm120"):
        _assert_stage_roundtrip(nv_stages.SPARSE_UNION, AcceleratorTarget("cuda", arch))
    for arch in ("sm80", "sm89", "sm120", "sm121"):
        _assert_stage_roundtrip(nv_stages.ENCODER, AcceleratorTarget("cuda", arch))

    # Regression: mid-tier Hash winner followed by None/Bitonic must not extrapolate max_ucap // 2
    # past blk_tiers[idx + 1], and d=256 merged tail runs must not pop against split d=128 runs.
    nv_t = nv_stages.nv_tuning
    hash_256 = nv_t.SparseUnionHashConfig(bm=64, max_gq=16, max_ratio=8, max_ucap=5120)
    bitonic = nv_t.SparseUnionBitonicConfig(bm=64, max_gq=16, max_ratio=2, max_pad=8192)
    shared_64 = nv_t.SparseUnionSharedConfig(bm=64, max_gq=32)
    shared_128 = nv_t.SparseUnionSharedConfig(bm=128, max_gq=32)

    def _pick_sparse_union_edge(
        _base: object, shape: tuple[bool, int, int, int, int]
    ) -> nv_t.SparseUnionConfig:
        pq, d, gqa, sq, blks = shape
        if pq:
            if blks == 256:
                return hash_256
            return bitonic if (gqa == 4 and blks == 512) else None
        if d == 128 and gqa == 4 and sq == 256 and blks == 512:
            return shared_64
        return shared_128

    _assert_stage_roundtrip(
        nv_stages.SPARSE_UNION,
        AcceleratorTarget("cuda", "sm120"),
        winner_for_shape=_pick_sparse_union_edge,
    )

    # Regression: bpw=3 medium_1pair (benchmarked at 30 pps) must round-trip when distinct from
    # throughput (max_pps must cover 30 rather than clamping at 24).
    bpw3_med = nv_t.NvidiaEncoderConfig(thr=64, st=4, ctas=8, grps=1, pairs=1, dbuf=False)
    bpw3_tp = nv_t.NvidiaEncoderConfig(thr=64, st=4, ctas=6, grps=1, pairs=4, dbuf=False)

    def _pick_encoder_bpw3(
        base: nv_t.NvidiaArchTuning, shape: tuple[str, int, int]
    ) -> nv_t.NvidiaEncoderConfig:
        tier, bpw, _d = shape
        if bpw == 3 and tier == "medium_1pair":
            return bpw3_med
        if bpw == 3 and tier == "throughput":
            return bpw3_tp
        return nv_stages.ENCODER.prod_cfg(base, shape)  # type: ignore[misc]

    rebuilt_enc, _ = _assert_stage_roundtrip(
        nv_stages.ENCODER,
        AcceleratorTarget("cuda", "sm120"),
        winner_for_shape=_pick_encoder_bpw3,
    )
    assert nv_stages.ENCODER.prod_cfg is not None
    assert nv_stages.ENCODER.prod_cfg(rebuilt_enc, ("medium_1pair", 3, 128)) == bpw3_med
    assert nv_stages.ENCODER.prod_cfg(rebuilt_enc, ("throughput", 3, 128)) == bpw3_tp


def _pick_synthetic_winner(core: list[Any], idx: int, mode: str, rng: random.Random) -> Any:
    if mode == "first":
        return core[0]
    if mode == "last":
        return core[-1]
    if mode == "alt":
        return core[idx % min(2, len(core))]
    if mode == "ramp":
        return core[idx % len(core)]
    if mode == "mod3":
        return core[(idx * 7 + 3) % len(core)]
    return rng.choice(core)


def test_lossless_rule_stages_roundtrip_varied_nonconstant_winners() -> None:
    """Verify every lossless rules_field stage round-trips varied synthetic winner patterns."""
    smoothing_stages = {
        ("hip", "convrot_int8_conv3d.convolution"),
        ("cuda", "convrot_int8_conv3d.convolution"),
        ("cuda", "convrot_int8_linear.gemm"),
        ("cuda", "qkv_prepare.prepare"),
        ("hip", "qkv_prepare.prepare"),
    }
    checked = 0
    for defn in engine.discover_plugins():
        key = (defn.backends[0], defn.stage_id)
        if not defn.is_writable or defn.rules_field is None or defn.prod_cfg is None:
            continue
        if key in smoothing_stages:
            continue
        assert defn.tuning is not None
        assert defn.target_field is not None
        mod: Any = defn.tuning
        for arch_name, base_table in mod.ARCH_TUNINGS.items():
            target = AcceleratorTarget(backend=defn.backends[0], architecture=arch_name)
            shapes = defn.resolve_shapes(target)
            validator = engine.make_candidate_validator(defn, target)
            cands = [
                (s, engine.expand_coarse_space(defn.space, target, s, validator=validator)[0])
                for s in shapes
            ]
            for mode in ("first", "last", "alt", "ramp", "mod3", "rand"):
                rng = random.Random(42)
                results = tuple(
                    engine.ShapeResult(
                        s,
                        _pick_synthetic_winner(core, idx, mode, rng),
                        1.0,
                        0,
                        None,
                        None,
                        len(core),
                    )
                    for idx, (s, core) in enumerate(cands)
                )
                rep = engine.StageReport(defn.stage_id, results, 0.0, 0.0, 0.0)
                patch = engine.build_stage_patch(defn, rep)
                patched = engine.apply_stage_patch(base_table, defn.target_field, patch)
                mod.validate_tuning(patched, arch=arch_name)
                for res in results:
                    matched = defn.prod_cfg(patched, res.shape)
                    assert matched == res.winner, (key, arch_name, mode, res.shape, matched)
            checked += 1
    assert checked > 0


def test_scalar_and_regime_crossover_patch_stages_end_to_end(tmp_path: Path) -> None:
    """Verify crossover threshold compression and writable scalar/sub-field patch stages."""

    def _mk_results(
        pairs: tuple[tuple[int, bool], ...],
    ) -> tuple[engine.ShapeResult[int, bool], ...]:
        return tuple(engine.ShapeResult(pt, flag, 1.0, 0, flag, 1.0, 2) for pt, flag in pairs)

    assert engine.compress_crossover_threshold(_mk_results(()), key=int) == 0
    assert (
        engine.compress_crossover_threshold(
            _mk_results(((1, True), (4, True), (16, False), (64, False))), key=int
        )
        == 4
    )
    assert (
        engine.compress_crossover_threshold(
            _mk_results(((1, True), (4, False), (16, True), (64, False))), key=int
        )
        == 16
    )
    assert (
        engine.compress_crossover_threshold(
            _mk_results(((1, False), (4, True), (16, True))), key=int
        )
        == 0
    )
    assert (
        engine.compress_crossover_threshold(
            _mk_results(((1, True), (4, True), (16, True))), key=int
        )
        == 16
    )

    # 1. Sub-dataclass regime-crossover stage patching prepare.pdl_max_tokens while keeping rules.
    pdl_tokens_stage = nv_qkv_stages.PREPARE_PDL
    engine.validate_stage_space(pdl_tokens_stage)
    assert "-> prepare" in engine.describe_stage_space(
        pdl_tokens_stage, AcceleratorTarget("cuda", "sm120")
    )

    qkv_dest = tmp_path / "qkv_tuning.json"
    shutil.copy(nv_qkv_stages.nv_tuning.TUNING_DATA_PATH, qkv_dest)
    before_rules = nv_qkv_stages.nv_tuning.ARCH_TUNINGS["sm120"].prepare.rules
    _, changed = engine.write_stage_patch(
        pdl_tokens_stage,
        AcceleratorTarget("cuda", "sm120"),
        {"pdl_max_tokens": 128},
        provenance={"source": "autotuned", "gpu": "RTX 5090"},
        dest_override=qkv_dest,
    )
    assert changed
    written_qkv = json.loads(qkv_dest.read_text(encoding="utf-8"))
    assert written_qkv["sm120"]["prepare"]["pdl_max_tokens"] == 128
    assert written_qkv["sm120"]["provenance"]["prepare_pdl"]["gpu"] == "RTX 5090"
    reloaded_qkv = engine.load_arch_tunings(qkv_dest, nv_qkv_stages.nv_tuning.NvidiaArchTuning)
    assert reloaded_qkv["sm120"].prepare.pdl_max_tokens == 128
    assert reloaded_qkv["sm120"].prepare.rules == before_rules
    _, changed_again = engine.write_stage_patch(
        pdl_tokens_stage,
        AcceleratorTarget("cuda", "sm120"),
        {"pdl_max_tokens": 128},
        provenance={"source": "autotuned", "gpu": "RTX 5090"},
        dest_override=qkv_dest,
    )
    assert not changed_again

    # 2. Top-level scalar stage patching use_pdl directly (validate_tuning filters SM8x True).
    use_pdl_stage = nv_linear_stages.USE_PDL
    engine.validate_stage_space(use_pdl_stage)
    nv_dest = tmp_path / "nv_linear_tuning.json"
    shutil.copy(nv_linear_stages.nv_tuning.TUNING_DATA_PATH, nv_dest)
    _, changed_nv = engine.write_stage_patch(
        use_pdl_stage,
        AcceleratorTarget("cuda", "sm120"),
        False,
        provenance={"source": "autotuned", "gpu": "RTX 5090"},
        dest_override=nv_dest,
    )
    assert changed_nv
    written_nv = json.loads(nv_dest.read_text(encoding="utf-8"))
    assert written_nv["sm120"]["use_pdl"] is False
    assert written_nv["sm120"]["provenance"]["use_pdl"]["gpu"] == "RTX 5090"

    # 3. StageDefinition guards reject conflicting or incomplete patch_field definitions.
    dummy_space = (engine.FixedCandidate(True, reason="test"),)
    with pytest.raises(ValueError, match="at most one of rules_field and patch_field"):
        engine.StageDefinition(
            stage_id="test.both_fields",
            backends=("cuda",),
            description="both fields",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_stages.nv_tuning,
            rules_field="reduce",
            patch_field="pdl_epilogue",
            build_rules=lambda _r: (),
            candidate_rule=lambda _s, c: c,
        )
    with pytest.raises(ValueError, match="build_patch"):
        engine.StageDefinition(
            stage_id="test.no_build_patch",
            backends=("cuda",),
            description="missing build_patch",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_stages.nv_tuning,
            patch_field="pdl_epilogue",
            candidate_patch=lambda _s, c: c,
        )
    with pytest.raises(ValueError, match="writable tuning and patch_field"):
        engine.StageDefinition(
            stage_id="test.patch_report_only",
            backends=("cuda",),
            description="patch report-only",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            tuning=nv_stages.nv_tuning,
            patch_field=None,
            candidate_patch=lambda _s, c: c,
        )


def test_patch_contract_rejects_dataclasses_and_preserves_inherits_default_overrides(
    tmp_path: Path,
) -> None:
    """Verify inherits default-value overrides reload exactly and dataclass patches are rejected."""
    qkv_t = nv_qkv_stages.nv_tuning
    nv_lin_t = nv_linear_stages.nv_tuning

    pdl_tokens_stage = nv_qkv_stages.PREPARE_PDL
    qkv_dest = tmp_path / "qkv_inherits.json"
    shutil.copy(qkv_t.TUNING_DATA_PATH, qkv_dest)
    sm120_rules = qkv_t.ARCH_TUNINGS["sm120"].prepare.rules

    # Child sm121 inherits sm120 (pdl_max_tokens=128); writing Python default 0 must shadow parent.
    engine.write_stage_patch(
        pdl_tokens_stage,
        AcceleratorTarget("cuda", "sm120"),
        {"pdl_max_tokens": 128},
        dest_override=qkv_dest,
    )
    _, changed_child = engine.write_stage_patch(
        pdl_tokens_stage,
        AcceleratorTarget("cuda", "sm121"),
        {"pdl_max_tokens": 0},
        dest_override=qkv_dest,
    )
    assert changed_child
    reloaded_qkv = engine.load_arch_tunings(qkv_dest, qkv_t.NvidiaArchTuning)
    assert reloaded_qkv["sm120"].prepare.pdl_max_tokens == 128
    assert reloaded_qkv["sm121"].prepare.pdl_max_tokens == 0
    assert reloaded_qkv["sm121"].prepare.rules == sm120_rules

    # Child sm121 inherits sm120 (use_pdl=True); writing default False must shadow parent.
    nv_dest = tmp_path / "nv_linear_inherits.json"
    shutil.copy(nv_lin_t.TUNING_DATA_PATH, nv_dest)
    _, changed_pdl = engine.write_stage_patch(
        nv_linear_stages.USE_PDL,
        AcceleratorTarget("cuda", "sm121"),
        False,
        dest_override=nv_dest,
    )
    assert changed_pdl
    reloaded_nv = engine.load_arch_tunings(nv_dest, nv_lin_t.NvidiaArchTuning)
    assert reloaded_nv["sm120"].use_pdl is True
    assert reloaded_nv["sm121"].use_pdl is False

    # Whole sub-dataclass or nested dataclass patches are rejected (prevents inherits default leak).
    whole_prepare = qkv_t.ARCH_TUNINGS["sm120"].prepare
    with pytest.raises(TypeError, match="field mapping patch"):
        engine.apply_stage_patch(qkv_t.ARCH_TUNINGS["sm121"], "prepare", whole_prepare)
    with pytest.raises(TypeError, match="JSON scalar or sequence"):
        engine.apply_stage_patch(
            qkv_t.ARCH_TUNINGS["sm121"], "prepare", {"pdl_max_tokens": whole_prepare}
        )
    with pytest.raises(TypeError, match="JSON scalar or sequence"):
        engine.write_tuning_patch(qkv_dest, "sm121", "prepare", whole_prepare)
    with pytest.raises(TypeError, match="field mapping patch"):
        engine.write_stage_patch(
            pdl_tokens_stage,
            AcceleratorTarget("cuda", "sm121"),
            whole_prepare,
            dest_override=qkv_dest,
        )


def test_nvidia_int8_gemv_spill_probe_and_multi_gemm_gemv_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GEMV spill probes launch dp4a directly and multi_gemm disables GEMV interception."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    cpu = torch.device("cpu")

    # 1. GEMV spill probes must launch int8_dp4a_gemv_nvidia_kernel even for max_rows=1 candidates.
    gemv_launches: list[object] = []

    def _fake_triton_spills(kernel: object, probes: Any, **_kwargs: Any) -> int:
        assert kernel is nv_int8_stages.nv_kernels.int8_dp4a_gemv_nvidia_kernel
        for probe in probes:
            probe()
        return 0

    monkeypatch.setattr(nv_int8_stages, "triton_spills", _fake_triton_spills)
    monkeypatch.setattr(nv_int8_stages.nv_launch, "launch_dp4a_gemv", gemv_launches.append)

    gemv_harness = nv_int8_stages._prepare_nv_gemv(cpu, sm80)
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

    multi_harness = nv_int8_stages._prepare_nv_multi_gemm(cpu, sm80)
    prod = nv_int8_stages.nv_tuning.ARCH_TUNINGS["sm80"]
    runners = multi_harness.runners("multi_gemm")
    assert not callable(runners)
    for runner in runners:
        runner(prod.multi_gemm)
    assert multi_launches == [4, 8, 16, 4, 16]


def test_trellis_kv_vendor_stage_spill_probes_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD quant and NVIDIA PDL epilogue spill probes handle disabled/enabled candidates."""
    cpu = torch.device("cpu")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")

    dummy_pool = SimpleNamespace(
        key_bitstreams=torch.empty((0,), dtype=torch.uint32),
        key_scale=torch.empty((0,), dtype=torch.float32),
        value_bitstreams=torch.empty((0,), dtype=torch.uint32),
        value_scale=torch.empty((0,), dtype=torch.float32),
    )

    # 1. AMD quant spill probe skips last_cta_max_tokens=0 and probes both group sizes for > 0.
    amd_probe_groups: list[int] = []

    def _fake_amd_spills(kernel: object, probes: Any, *, include_amd_sgpr: bool = False) -> int:
        assert kernel is amd_stages.trellis_kernels.trellis_kv_split_reduce_unrotate_kernel
        assert include_amd_sgpr is True
        for probe in probes:
            probe()
        return 0

    def _fake_amd_run_attn(_q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        amd_probe_groups.append(int(kwargs["convrot_group_size"]))
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(amd_stages, "make_pool", lambda *_args, **_kwargs: dummy_pool)
    monkeypatch.setattr(amd_stages, "run_attn", _fake_amd_run_attn)
    monkeypatch.setattr(amd_stages, "triton_spills", _fake_amd_spills)

    quant_harness = amd_stages._prepare_amd_quant(cpu, gfx1201)
    assert quant_harness.spills is not None
    assert quant_harness.spills("quant", amd_stages.amd_tuning.AmdQuantTuning(0)) == 0
    assert amd_probe_groups == []
    assert quant_harness.spills("quant", amd_stages.amd_tuning.AmdQuantTuning(4)) == 0
    assert amd_probe_groups == [128, 256]

    # 2. NVIDIA pdl_epilogue spill probe skips False and probes both group sizes for True.
    nv_probe_groups: list[int] = []

    def _fake_nv_spills(kernel: object, probes: Any, **_kwargs: Any) -> int:
        assert kernel is nv_stages.trellis_kernels.trellis_kv_split_reduce_unrotate_kernel
        for probe in probes:
            probe()
        return 0

    def _fake_nv_run_attn(_q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        nv_probe_groups.append(int(kwargs["convrot_group_size"]))
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(nv_stages, "make_pool", lambda *_args, **_kwargs: dummy_pool)
    monkeypatch.setattr(nv_stages, "run_attn", _fake_nv_run_attn)
    monkeypatch.setattr(nv_stages, "triton_spills", _fake_nv_spills)

    pdl_harness = nv_stages._prepare_pdl_epilogue(cpu, sm120)
    assert pdl_harness.spills is not None
    assert pdl_harness.spills("pdl_epilogue", False) == 0
    assert nv_probe_groups == []
    assert pdl_harness.spills("pdl_epilogue", True) == 0
    assert nv_probe_groups == [128, 256]


def _make_fake_trellis_pool(
    _dev: torch.device,
    d: int,
    num_pages: int,
    *,
    bpw: int = 4,
    kv_heads: int = nv_stages.KV_HEADS,
) -> SimpleNamespace:
    wpb = (bpw * d) // 32
    bs = torch.zeros((1,), dtype=torch.uint32).expand(num_pages, kv_heads, 64, wpb)
    sc = torch.zeros((1,), dtype=torch.float32).expand(num_pages, kv_heads, 64)
    return SimpleNamespace(
        key_bitstreams=bs,
        key_scale=sc,
        value_bitstreams=bs,
        value_scale=sc,
    )


def _plan_trellis_from_run_attn(
    q: torch.Tensor,
    *,
    backend: Any,
    pool: Any,
    pages: tuple[torch.Tensor | None, torch.Tensor | None, int],
    convrot_group_size: int = 0,
    num_units: int,
    is_amd: bool,
) -> Any:
    pt, np_, hint = pages
    assert pt is None
    assert np_ is not None
    batch, seq_q, q_heads, head_dim = (int(x) for x in q.shape)
    assert tuple(np_.shape) == (batch,)
    num_pool_pages, kv_heads, page_tokens, _ = (int(x) for x in pool.key_bitstreams.shape)
    is_convrot = convrot_group_size > 0
    use_fused_convrot = is_convrot and (
        (convrot_group_size <= head_dim) or (q_heads * head_dim <= 4096)
    )
    inp = AttentionInputs(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=page_tokens,
        max_pages=num_pool_pages,
        max_blocks=0,
        tail_cap=0,
        has_frozen=True,
        has_tail=False,
        is_sparse=False,
        sparse_per_query=False,
        has_sparse_window=False,
        active_pages_hint=hint,
        frozen_left=-1,
        use_fused_convrot=use_fused_convrot,
        needs_rot_buf=use_fused_convrot,
    )
    return backend.plan(inp, num_wgps=num_units) if is_amd else backend.plan(inp, num_sms=num_units)


def test_trellis_kv_nvidia_pdl_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NVIDIA Trellis KV PDL autotune stages distinguish every active candidate."""
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")
    nv_plans: list[tuple[int, Any]] = []

    def _capture_nv_run_attn(q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        plan = _plan_trellis_from_run_attn(
            q,
            backend=kwargs["backend"],
            pool=kwargs["pool"],
            pages=kwargs["pages"],
            convrot_group_size=int(kwargs.get("convrot_group_size", 0)),
            num_units=170,
            is_amd=False,
        )
        nv_plans.append((int(q.shape[0]), plan))
        return torch.empty((1,), dtype=torch.bfloat16)

    monkeypatch.setattr(nv_stages, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(nv_stages, "run_attn", _capture_nv_run_attn)

    # 1. pdl_max_prep_grid_x: every runner stays in decode PDL and straddles every cap.
    prep_cands, _ = engine.expand_coarse_space(
        nv_stages.PDL_MAX_PREP_GRID_X.space, sm120, "pdl_max_prep_grid_x"
    )
    assert len(prep_cands) == 4
    prep_runners = nv_stages._prepare_pdl_max_prep_grid_x(cpu, sm120).runners("pdl_max_prep_grid_x")
    assert not callable(prep_runners)
    prep_sigs: dict[int, tuple[bool, ...]] = {}
    for cap in prep_cands:
        nv_plans.clear()
        for runner in prep_runners:
            runner(cap)
        fires: list[bool] = []
        for batch, plan in nv_plans:
            assert plan.prep_kwargs.get("pdl_launch_dependents") is True
            prep_grid_x = batch * plan.h_eff_frozen * plan.m_pad
            fires.append(prep_grid_x <= int(plan.prep_kwargs["pdl_max_grid_x"]))
        prep_sigs[cap] = tuple(fires)
    assert prep_sigs == {
        64: (True, False, False, False, False),
        128: (True, True, False, False, False),
        256: (True, True, True, False, False),
        512: (True, True, True, True, False),
    }

    # 2. pdl_max_epilogue_tokens: distinct reduce->quant PDL firing vector per cap.
    epi_tok_cands, _ = engine.expand_coarse_space(
        nv_stages.PDL_MAX_EPILOGUE_TOKENS.space, sm120, "pdl_max_epilogue_tokens"
    )
    assert len(epi_tok_cands) == 4
    epi_tok_runners = nv_stages._prepare_pdl_max_epilogue_tokens(cpu, sm120).runners(
        "pdl_max_epilogue_tokens"
    )
    assert not callable(epi_tok_runners)
    epi_tok_sigs: dict[int, tuple[bool, ...]] = {}
    for cap in epi_tok_cands:
        nv_plans.clear()
        for runner in epi_tok_runners:
            runner(cap)
        epi_tok_sigs[cap] = tuple(
            bool(plan.reduce_kwargs.get("pdl_launch_dependents", False))
            and (plan.total_rows <= int(plan.reduce_kwargs["pdl_max_grid_x"]))
            for _, plan in nv_plans
        )
    assert len(set(epi_tok_sigs.values())) == len(epi_tok_cands)

    # 3. pdl_epilogue: False vs True differ in reduce/quant PDL kwargs.
    epi_cands, _ = engine.expand_coarse_space(nv_stages.PDL_EPILOGUE.space, sm120, "pdl_epilogue")
    assert len(epi_cands) == 2
    epi_runners = nv_stages._prepare_pdl_epilogue(cpu, sm120).runners("pdl_epilogue")
    assert not callable(epi_runners)
    epi_sigs: dict[bool, tuple[tuple[bool, bool, bool], ...]] = {}
    for on in epi_cands:
        nv_plans.clear()
        for runner in epi_runners:
            runner(on)
        epi_sigs[on] = tuple(
            (
                bool(plan.reduce_kwargs.get("pdl_launch_dependents", False)),
                bool(plan.quant_groups_kwargs.get("pdl_wait", False)),
                bool(plan.quant_stride64_kwargs.get("pdl_wait", False)),
            )
            for _, plan in nv_plans
        )
    assert len(set(epi_sigs.values())) == 2


def test_trellis_kv_amd_vendor_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD Trellis KV quant and encoder autotune stages distinguish all candidates."""
    cpu = torch.device("cpu")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    amd_plans: list[Any] = []

    def _capture_amd_run_attn(q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        amd_plans.append(
            _plan_trellis_from_run_attn(
                q,
                backend=kwargs["backend"],
                pool=kwargs["pool"],
                pages=kwargs["pages"],
                convrot_group_size=int(kwargs.get("convrot_group_size", 0)),
                num_units=32,
                is_amd=True,
            )
        )
        return torch.empty((1,), dtype=torch.int8)

    monkeypatch.setattr(amd_stages, "make_pool", _make_fake_trellis_pool)
    monkeypatch.setattr(amd_stages, "run_attn", _capture_amd_run_attn)

    quant_cands, _ = engine.expand_coarse_space(amd_stages.QUANT.space, gfx1201, "quant")
    assert len(quant_cands) == 6
    quant_runners = amd_stages._prepare_amd_quant(cpu, gfx1201).runners("quant")
    assert not callable(quant_runners)
    quant_sigs: dict[Any, tuple[bool, ...]] = {}
    for cfg in quant_cands:
        amd_plans.clear()
        for runner in quant_runners:
            runner(cfg)
        quant_sigs[cfg] = tuple(bool(plan.use_last_cta_quant) for plan in amd_plans)
    assert len(set(quant_sigs.values())) == len(quant_cands)

    for arch_name, num_wgps in (("gfx1200", 28), ("gfx1201", 32)):
        target = AcceleratorTarget("hip", arch_name)
        enc_plans: list[tuple[int, int]] = []

        def _capture_amd_freeze(
            key: torch.Tensor,
            *_args: Any,
            key_bpw: int,
            value_bpw: int,
            backend: Any,
            _wgps: int = num_wgps,
            _out: list[tuple[int, int]] = enc_plans,
            **_kwargs: Any,
        ) -> None:
            enc_plan = backend.plan_encoder_for_wgps(
                bpw=key_bpw,
                head_dim=int(key.shape[-1]),
                total_tokens=int(key.shape[0] * key.shape[1] * key.shape[2]),
                fuse_kv=(key_bpw == value_bpw),
                num_wgps=_wgps,
            )
            _out.append((int(enc_plan.rht_num_warps), int(enc_plan.grid_ctas)))

        monkeypatch.setattr(amd_stages, "freeze_trellis_kv_pages_dispatch", _capture_amd_freeze)
        enc_cands, _ = engine.expand_coarse_space(amd_stages.ENCODER.space, target, "encoder")
        assert len(enc_cands) == 21
        enc_runners = amd_stages._prepare_amd_encoder(cpu, target).runners("encoder")
        assert not callable(enc_runners)
        enc_sigs: dict[Any, tuple[tuple[int, int], ...]] = {}
        for cfg in enc_cands:
            enc_plans.clear()
            for runner in enc_runners:
                runner(cfg)
            enc_sigs[cfg] = tuple(enc_plans)
        assert len(set(enc_sigs.values())) == len(enc_cands)


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def test_sampling_and_moe_router_stage_selection_and_describe() -> None:
    """Verify sampling and moe_router stage registration, selection, coverage, and --describe."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    assert [s.stage_id for s in engine.select_stages(["sampling"], target=sm120)] == [
        "sampling.pipeline",
        "sampling.fallback",
    ]
    assert [s.stage_id for s in engine.select_stages(["sampling"], target=gfx1201)] == [
        "sampling.pipeline",
        "sampling.fallback",
    ]
    assert [s.stage_id for s in engine.select_stages(["moe_router"], target=sm120)] == [
        "moe_router.tc",
        "moe_router.simt",
        "moe_router.topk",
        "moe_router.use_pdl",
    ]
    assert [s.stage_id for s in engine.select_stages(["moe_router"], target=gfx1201)] == [
        "moe_router.tc",
        "moe_router.simt",
        "moe_router.topk",
    ]

    for stage_defn, tgt, token in (
        (nv_sampling_stages.PIPELINE, sm120, "PipelineConfig"),
        (nv_sampling_stages.FALLBACK, sm120, "FallbackConfig"),
        (amd_sampling_stages.PIPELINE, gfx1201, "PipelineConfig"),
        (amd_sampling_stages.FALLBACK, gfx1201, "FallbackConfig"),
        (nv_router_stages.TC, sm120, "NvidiaTcConfig"),
        (nv_router_stages.SIMT, sm120, "NvidiaSimtConfig[tma_tc_multi_row]"),
        (nv_router_stages.SIMT, sm89, "NvidiaSimtConfig[multi_row_16bit_simt]"),
        (nv_router_stages.TOPK, sm120, "TopKConfig"),
        (nv_router_stages.USE_PDL, sm120, "PDL"),
        (amd_router_stages.TC, gfx1201, "AmdTcConfig"),
        (amd_router_stages.SIMT, gfx1201, "AmdSimtConfig"),
        (amd_router_stages.TOPK, gfx1201, "TopKConfig"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert "Production coverage: 1/1" in desc

    cov = engine.stage_coverage_summary()
    sampling_cov = [row for row in cov if "ops/_sampling/" in row[0]]
    assert sampling_cov == [
        ("ops/_sampling/_amd", "pipeline", "writable"),
        ("ops/_sampling/_amd", "fallback", "writable"),
        ("ops/_sampling/_nvidia", "pipeline", "writable"),
        ("ops/_sampling/_nvidia", "fallback", "writable"),
    ]
    router_cov = [row for row in cov if "ops/_moe_router/" in row[0]]
    assert router_cov == [
        ("ops/_moe_router/_amd", "tc", "writable"),
        ("ops/_moe_router/_amd", "simt", "writable"),
        ("ops/_moe_router/_amd", "topk", "writable"),
        ("ops/_moe_router/_nvidia", "use_pdl", "writable"),
        ("ops/_moe_router/_nvidia", "tc", "writable"),
        ("ops/_moe_router/_nvidia", "simt", "writable"),
        ("ops/_moe_router/_nvidia", "topk", "writable"),
    ]


def test_sampling_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sampling.pipeline and sampling.fallback distinguish every candidate on all GPUs."""
    cpu = torch.device("cpu")
    targets = (
        (AcceleratorTarget("cuda", "sm80"), 108, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm86"), 80, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm89"), 128, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm120"), 170, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm121"), 48, nv_sampling_stages),
        (AcceleratorTarget("hip", "gfx1200"), 28, amd_sampling_stages),
        (AcceleratorTarget("hip", "gfx1201"), 32, amd_sampling_stages),
    )

    for target, sm_count, mod in targets:
        captured: list[Any] = []

        def _capture_sample(
            logits: torch.Tensor,
            controls: Any,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = sm_count,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=int(logits.shape[0]), vocab_size=int(logits.shape[-1])),
                sm_count=_sms,
            )
            _out.append(("sample", plan, bool((logits == 0).all()), controls.top_k))
            return torch.empty((logits.shape[0],), dtype=torch.int64), torch.empty((1,))

        def _capture_verify(
            target_logits: torch.Tensor,
            draft_tokens: torch.Tensor,
            _draft_probs: Any,
            controls: Any,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = sm_count,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            total_steps = int(draft_tokens.shape[0]) * (int(draft_tokens.shape[1]) + 1)
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=total_steps, vocab_size=int(target_logits.shape[-1])),
                sm_count=_sms,
            )
            _out.append(("verify", plan, bool((target_logits == 0).all()), controls.top_k))
            return (
                torch.empty((draft_tokens.shape[0], draft_tokens.shape[1] + 1), dtype=torch.int64),
                torch.empty((1,), dtype=torch.int32),
                torch.empty((1,), dtype=torch.int64),
            )

        monkeypatch.setattr(sampling_harness, "launch_top_k_top_p_sample", _capture_sample)
        monkeypatch.setattr(sampling_harness, "launch_speculative_verify", _capture_verify)

        pipe_cands = _all_stage_candidates(mod.PIPELINE, target, "pipeline")
        assert len(pipe_cands) == 72
        pipe_runners = mod.PIPELINE.prepare(cpu, target).runners("pipeline")
        assert not callable(pipe_runners)
        pipe_sigs: dict[Any, tuple[Any, ...]] = {}
        for cfg in pipe_cands:
            captured.clear()
            for runner in pipe_runners:
                runner(cfg)
            pipe_sigs[cfg] = tuple(
                (
                    kind,
                    plan.block_v,
                    plan.num_chunks,
                    plan.stage1_warps,
                    plan.compact_warps,
                    plan.reduce_warps,
                )
                for kind, plan, _is_zero, _tk in captured
            )
        assert len(set(pipe_sigs.values())) == len(pipe_cands), (target.architecture, "pipeline")

        fb_cands = _all_stage_candidates(mod.FALLBACK, target, "fallback")
        assert len(fb_cands) == 6
        fb_runners = mod.FALLBACK.prepare(cpu, target).runners("fallback")
        assert not callable(fb_runners)
        fb_sigs: dict[Any, tuple[Any, ...]] = {}
        for cfg in fb_cands:
            captured.clear()
            for runner in fb_runners:
                runner(cfg)
            assert all(is_zero and tk == 0 for _, _, is_zero, tk in captured)
            fb_sigs[cfg] = tuple(
                (kind, plan.fallback_block_v, plan.fallback_warps)
                for kind, plan, _is_zero, _tk in captured
            )
        assert len(set(fb_sigs.values())) == len(fb_cands), (target.architecture, "fallback")


def test_moe_router_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every moe_router autotune stage distinguishes all active candidates on all GPUs."""
    cpu = torch.device("cpu")
    nv_stages_all = (
        nv_router_stages.TC,
        nv_router_stages.SIMT,
        nv_router_stages.TOPK,
        nv_router_stages.USE_PDL,
    )
    amd_stages_all = (amd_router_stages.TC, amd_router_stages.SIMT, amd_router_stages.TOPK)
    targets = (
        (AcceleratorTarget("cuda", "sm80"), 108, nv_stages_all),
        (AcceleratorTarget("cuda", "sm86"), 80, nv_stages_all),
        (AcceleratorTarget("cuda", "sm89"), 128, nv_stages_all),
        (AcceleratorTarget("cuda", "sm120"), 170, nv_stages_all),
        (AcceleratorTarget("cuda", "sm121"), 48, nv_stages_all),
        (AcceleratorTarget("hip", "gfx1200"), 28, amd_stages_all),
        (AcceleratorTarget("hip", "gfx1201"), 32, amd_stages_all),
    )

    for target, num_sms, stages in targets:
        captured: list[Any] = []

        def _capture_router(
            x: torch.Tensor,
            weight: torch.Tensor,
            *,
            top_k: int,
            num_shared_experts: int = 0,
            shared_gate_weight: torch.Tensor | None = None,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = num_sms,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            plan = backend.plan(
                _t,
                MoERouterInputs(
                    rows=int(x.shape[0]),
                    num_experts=int(weight.shape[0]),
                    hidden_size=int(x.shape[-1]),
                    top_k=top_k,
                    num_shared_experts=num_shared_experts,
                    num_shared_gates=(
                        int(shared_gate_weight.shape[0]) if shared_gate_weight is not None else 0
                    ),
                    is_same_16bit=(
                        x.dtype in (torch.float16, torch.bfloat16) and weight.dtype is x.dtype
                    ),
                    has_fp32_routed_weight=weight.dtype is torch.float32,
                    has_fp32_shared_gate=(
                        shared_gate_weight is not None and shared_gate_weight.dtype is torch.float32
                    ),
                ),
                num_sms=_sms,
            )
            _out.append(plan)
            empty_i32 = torch.empty((1,), dtype=torch.int32)
            empty_f32 = torch.empty((1,), dtype=torch.float32)
            return empty_i32, empty_f32, torch.empty((1,), dtype=torch.int8), empty_f32

        monkeypatch.setattr(router_harness, "moe_router_dispatch", _capture_router)

        for stage_defn in stages:
            shape = stage_defn.shapes[0]
            all_cands = _all_stage_candidates(stage_defn, target, shape)
            assert all_cands, (target.architecture, stage_defn.stage_id)
            runners = stage_defn.prepare(cpu, target).runners(shape)
            assert not callable(runners)
            sigs: dict[Any, tuple[Any, ...]] = {}
            for cand in all_cands:
                captured.clear()
                for runner in runners:
                    runner(cand)
                sigs[cand] = tuple(captured)
            assert len(set(sigs.values())) == len(all_cands), (
                target.architecture,
                stage_defn.stage_id,
                len(set(sigs.values())),
                len(all_cands),
            )


def test_convrot_int8_piper_stage_describe_and_coverage() -> None:
    """Dense ConvRot INT8 Piper autotune stages cover all 6 vendor rules and describe cleanly."""
    dense_cov = [row for row in engine.stage_coverage_summary() if "convrot/int8_piper/" in row[0]]
    assert dense_cov == [
        ("attention/_projected/convrot/int8_piper/_amd", "query", "writable"),
        ("attention/_projected/convrot/int8_piper/_amd", "key", "writable"),
        ("attention/_projected/convrot/int8_piper/_amd", "value", "writable"),
        ("attention/_projected/convrot/int8_piper/_nvidia", "query", "writable"),
        ("attention/_projected/convrot/int8_piper/_nvidia", "key", "writable"),
        ("attention/_projected/convrot/int8_piper/_nvidia", "value", "writable"),
    ]

    for stage_defn in (nv_dense_stages.QUERY, nv_dense_stages.KEY, nv_dense_stages.VALUE):
        for arch in ("sm89", "sm120", "sm121"):
            desc = engine.describe_stage_space(stage_defn, AcceleratorTarget("cuda", arch))
            assert "NvidiaProjectionConfig" in desc
            assert "Production coverage: 3/3" in desc
            if arch == "sm89":
                assert "gluon_tma requires TMA hardware" in desc

    for stage_defn in (amd_dense_stages.QUERY, amd_dense_stages.KEY, amd_dense_stages.VALUE):
        for arch in ("gfx1201", "gfx1200"):
            desc = engine.describe_stage_space(stage_defn, AcceleratorTarget("hip", arch))
            assert "AmdProjectionConfig" in desc
            assert "Production coverage: 4/4" in desc


def test_convrot_int8_sparse_piper_autotune_stages_and_distinct_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sparse ConvRot projection autotune registration, describe, and distinct plans."""
    cpu = torch.device("cpu")
    sm89 = AcceleratorTarget("cuda", "sm89")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    expected_ids = [
        "convrot_int8_sparse_piper.query",
        "convrot_int8_sparse_piper.key",
        "convrot_int8_sparse_piper.value",
    ]
    assert [
        s.stage_id for s in engine.select_stages(["convrot_int8_sparse_piper"], target=sm120)
    ] == expected_ids
    assert [
        s.stage_id for s in engine.select_stages(["convrot_int8_sparse_piper"], target=gfx1201)
    ] == expected_ids

    for stage_defn, tgt in (
        (nv_sparse_proj_stages.QUERY, sm120),
        (nv_sparse_proj_stages.KEY, sm120),
        (nv_sparse_proj_stages.VALUE, sm120),
        (nv_sparse_proj_stages.QUERY, sm89),
        (amd_sparse_proj_stages.QUERY, gfx1201),
        (amd_sparse_proj_stages.KEY, gfx1201),
        (amd_sparse_proj_stages.VALUE, gfx1201),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert f"Production coverage: {len(stage_defn.shapes)}/{len(stage_defn.shapes)}" in desc

    sparse_cov = [
        row for row in engine.stage_coverage_summary() if "convrot/int8_sparse_piper/" in row[0]
    ]
    assert sparse_cov == [
        ("attention/_projected/convrot/int8_sparse_piper/_amd", "query", "writable"),
        ("attention/_projected/convrot/int8_sparse_piper/_amd", "key", "writable"),
        ("attention/_projected/convrot/int8_sparse_piper/_amd", "value", "writable"),
        ("attention/_projected/convrot/int8_sparse_piper/_nvidia", "query", "writable"),
        ("attention/_projected/convrot/int8_sparse_piper/_nvidia", "key", "writable"),
        ("attention/_projected/convrot/int8_sparse_piper/_nvidia", "value", "writable"),
    ]

    # Verify every active candidate produces a distinct SparseProjectionPlan on CPU.
    targets = (
        (
            sm89,
            (nv_sparse_proj_stages.QUERY, nv_sparse_proj_stages.KEY, nv_sparse_proj_stages.VALUE),
        ),
        (
            sm120,
            (nv_sparse_proj_stages.QUERY, nv_sparse_proj_stages.KEY, nv_sparse_proj_stages.VALUE),
        ),
        (
            gfx1201,
            (
                amd_sparse_proj_stages.QUERY,
                amd_sparse_proj_stages.KEY,
                amd_sparse_proj_stages.VALUE,
            ),
        ),
    )

    for target, stages in targets:
        captured: list[Any] = []

        def _capture_run(
            fix: sparse_proj_harness.ProjectionFixture,
            backend: Any,
            *,
            target: AcceleratorTarget,
            _out: list[Any] = captured,
        ) -> torch.Tensor:
            spec = fix.spec
            inputs = SparseProjectionInputs(
                operation=spec.operation,
                head_dim=spec.head_dim,
                input_features=spec.input_features,
                heads=spec.heads,
                rotary_dim=spec.rotary_dim,
                operands_aligned=True,
                value_format=spec.value_format,
            )
            _out.append(backend.plan_projection(target, inputs))
            return fix.primary_output

        monkeypatch.setattr(sparse_proj_harness, "run_projection_fixture", _capture_run)

        for stage_defn in stages:
            harness = stage_defn.prepare(cpu, target)
            for shape in stage_defn.shapes:
                all_cands = _all_stage_candidates(stage_defn, target, shape)
                assert all_cands, (target.architecture, stage_defn.stage_id, shape)
                runners = harness.runners(shape)
                assert not callable(runners)
                sigs: dict[Any, tuple[Any, ...]] = {}
                for cand in all_cands:
                    captured.clear()
                    for runner in runners:
                        runner(cand)
                    sigs[cand] = tuple(captured)
                assert len(set(sigs.values())) == len(all_cands), (
                    target.architecture,
                    stage_defn.stage_id,
                    shape,
                    len(set(sigs.values())),
                    len(all_cands),
                )

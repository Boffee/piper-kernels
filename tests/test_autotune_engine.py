"""CPU unit tests for Model C offline autotuner engine, JSON loader, and plugin search spaces."""

from __future__ import annotations

import importlib
import json
import os
import random
import shutil
import sys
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
from scripts.autotune import __main__ as cli_main
from scripts.autotune import _precompile, engine
from scripts.autotune.convrot_int8_conv3d import nvidia as nv_conv3d_stages
from scripts.autotune.convrot_int8_linear import nvidia as nv_int8_linear_stages
from scripts.autotune.moe import amd as amd_moe_stages
from scripts.autotune.moe import nvidia as nv_moe_stages
from scripts.autotune.qkv_prepare import nvidia as nv_qkv_stages
from scripts.autotune.trellis_kv import nvidia as nv_stages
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

    before_sm120_prov = json.loads(before)["sm120"].get("provenance")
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
    assert written["sm120"].get("provenance") == before_sm120_prov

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


def test_all_launched_spills_captures_all_kernels_and_validates_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all_launched_spills captures multi-kernel warmup compiles, SGPR flags, and guards."""

    class _FakeJit(JITFunction):
        def __init__(self, name: str, compiled: object) -> None:
            self._compiled = compiled
            self.__name__ = name

    compiled_clean = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={"amdgcn": "vgpr_spill_count: 0\nsgpr_spill_count: 0\n"},
    )
    compiled_sgpr = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={"amdgcn": "vgpr_spill_count: 0\nsgpr_spill_count: 4\n"},
    )
    compiled_spill = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={"amdgcn": "vgpr_spill_count: 4\nsgpr_spill_count: 0\n"},
    )
    seen_warmups: list[bool] = []

    def _stub_jit_run(jit_self: object, *_args: object, **kwargs: object) -> object:
        seen_warmups.append(bool(kwargs.get("warmup", False)))
        return jit_self._compiled  # type: ignore[attr-defined]

    def _fail_sync() -> None:
        raise AssertionError("all_launched_spills must not synchronize GPU")

    monkeypatch.setattr(JITFunction, "run", _stub_jit_run)
    monkeypatch.setattr(torch.cuda, "synchronize", _fail_sync)

    jit_clean = _FakeJit("jit_clean", compiled_clean)
    jit_sgpr = _FakeJit("jit_sgpr", compiled_sgpr)
    jit_spill = _FakeJit("jit_spill", compiled_spill)
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    assert (
        engine.all_launched_spills(
            sm120,
            lambda: (jit_clean.run(warmup=False), jit_spill.run(warmup=False)),
        )
        == 4
    )
    assert seen_warmups == [True, True]
    assert JITFunction.run is _stub_jit_run

    # AMD targets automatically include SGPR spills (unless overridden); CUDA targets do not.
    assert engine.all_launched_spills(sm120, lambda: jit_sgpr.run(warmup=False)) == 0
    assert engine.all_launched_spills(gfx1201, lambda: jit_sgpr.run(warmup=False)) == 4
    assert (
        engine.all_launched_spills(
            gfx1201, lambda: jit_sgpr.run(warmup=False), include_amd_sgpr=False
        )
        == 0
    )

    # require_kernels validates presence and names any missing kernels.
    assert (
        engine.all_launched_spills(
            sm120,
            lambda: (jit_clean.run(warmup=False), jit_spill.run(warmup=False)),
            require_kernels=(jit_clean, jit_spill),
        )
        == 4
    )
    with pytest.raises(RuntimeError, match="jit_sgpr"):
        engine.all_launched_spills(
            sm120,
            lambda: jit_clean.run(warmup=False),
            require_kernels=(jit_clean, jit_sgpr),
        )

    # Any probe that launches zero kernels fails unless allow_empty=True.
    with pytest.raises(RuntimeError, match="did not launch any Triton/Gluon kernel"):
        engine.all_launched_spills(sm120, [lambda: jit_clean.run(warmup=False), lambda: None])
    assert (
        engine.all_launched_spills(
            sm120,
            [lambda: jit_clean.run(warmup=False), lambda: None],
            allow_empty=True,
        )
        == 0
    )
    with pytest.raises(ValueError, match="at least one probe"):
        engine.all_launched_spills(sm120, [])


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

        # Warp-specialized Gluon kernels expand metadata.num_warps (e.g. 8 -> 12) after lowering;
        # cuda_spill_stores must recover pre-WS num_warps from glir/ttgir before recompiling.
        seen_opts: list[dict[str, object]] = []

        def _fake_compile(
            src: object,
            *,
            target: object,
            options: dict[str, object],
        ) -> SimpleNamespace:
            _ = src, target
            seen_opts.append(dict(options))
            sys.stdout.write("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n")
            return SimpleNamespace(hash="ws_hash", name="ws_kernel")

        class _FakeMeta:
            target = GPUTarget("cuda", 120, 32)
            num_warps = 12

            def _asdict(self) -> dict[str, object]:
                return {"num_warps": 12, "num_stages": 3}

        ws_compiled = SimpleNamespace(
            hash="ws_hash",
            metadata=_FakeMeta(),
            n_spills=0,
            src=object(),
            asm={"glir": 'module attributes {"ttg.num-warps" = 8 : i32} {}'},
        )
        monkeypatch.setattr(triton, "compile", _fake_compile)
        assert _precompile.cuda_spill_stores(ws_compiled) == 0
        assert len(seen_opts) == 1
        assert seen_opts[0]["num_warps"] == 8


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


_REGISTERED_AUTOTUNE_OPS: tuple[str, ...] = tuple(
    sorted({defn.stage_id.split(".", 1)[0] for defn in engine.discover_plugins()})
)


@pytest.mark.parametrize("op_name", _REGISTERED_AUTOTUNE_OPS)
def test_registered_autotune_search_spaces_are_valid_on_cpu(op_name: str) -> None:
    """Exhaustively validate every registered stage's search space for ``op_name`` on CPU."""
    op_stages = [
        defn for defn in engine.discover_plugins() if defn.stage_id.split(".", 1)[0] == op_name
    ]
    assert op_stages

    # Every candidate across every arch in ARCH_TUNINGS must satisfy validate_tuning(),
    # every active family must produce >=1 candidate, every registered stage must be writable
    # with 100% production coverage and lossless round-tripping, and --describe must succeed.
    by_backend: dict[str, list[str]] = {}
    for defn in op_stages:
        assert defn.is_writable, f"Registered autotune stage {defn.stage_id!r} must be writable"
        engine.validate_stage_space(defn)
        for backend in defn.backends:
            by_backend.setdefault(backend, []).append(defn.stage_id)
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
            archs = tuple(defn.tuning.ARCH_TUNINGS)
            probe_archs = (archs[0],) if len(archs) == 1 else (archs[0], archs[-1])
            for arch in probe_archs:
                tgt = AcceleratorTarget(defn.backends[0], arch)
                desc = engine.describe_stage_space(defn, tgt)
                assert f"=== {defn.stage_id} " in desc
                shapes = defn.resolve_shapes(tgt)
                assert (
                    f"Production coverage: {len(shapes)}/{len(shapes)} shapes inside declared space"
                    in desc
                )

    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    for backend, expected_ids in sorted(by_backend.items()):
        probe_target = sm120 if backend == "cuda" else gfx1201
        assert [s.stage_id for s in engine.select_stages([op_name], target=probe_target)] == (
            expected_ids
        )


def test_registered_autotune_global_coverage_and_registry_guards() -> None:
    """Verify full tuning.json stage coverage, partial-shape description, and registry errors."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    # Partial-shape subsets must not drop candidates on missing catch-all dims.
    partial_frozen = engine.replace(nv_stages.FROZEN, shapes=((128, 16),))
    assert "28 coarse / 132 total candidates" in engine.describe_stage_space(partial_frozen, sm120)

    # Every field across all vendor ArchTuning tables is writable (0 manual/report-only).
    coverage = engine.stage_coverage_summary()
    assert coverage
    assert all(status == "writable" for _, _, status in coverage), (
        f"Non-writable tuning.json stages: {coverage}"
    )

    # Duplicate registrations and invalid stage attributes fail loudly.
    with pytest.raises(ValueError, match="Duplicate"):
        engine.register_stage(nv_stages.FROZEN)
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
        engine.select_stages(["nonexistent_op"], target=gfx1201)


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
    with pytest.raises(ValueError, match="smooths_rules requires rules_field"):
        engine.StageDefinition(
            stage_id="test.smooths_without_rules",
            backends=("cuda",),
            description="smooths_rules without rules_field test",
            shapes=(1,),
            space=dummy_space,
            prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: ()),
            smooths_rules=True,
        )
    lossy_prep = engine.replace(
        nv_conv3d_stages.PREPARATION,
        build_rules=lambda report: (
            nv_conv3d_stages.nv_tuning.NvidiaPreparationRule(cfg=report.results[-1].winner),
        ),
    )
    with pytest.raises(ValueError, match="round-trip mismatch"):
        engine.validate_stage_space(lossy_prep)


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
    """Verify rules_field stages validate (and lossless stages round-trip) synthetic winners."""
    lossless_checked = 0
    smoothed_checked = 0
    for defn in engine.discover_plugins():
        key = (defn.backends[0], defn.stage_id)
        if not defn.is_writable or defn.rules_field is None or defn.prod_cfg is None:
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
                if not defn.smooths_rules:
                    for res in results:
                        matched = defn.prod_cfg(patched, res.shape)
                        assert matched == res.winner, (key, arch_name, mode, res.shape, matched)
        if defn.smooths_rules:
            smoothed_checked += 1
        else:
            lossless_checked += 1
    assert lossless_checked > 0
    assert smoothed_checked > 0


def test_compress_interval_rules_denoise_merge_gaps_and_legality() -> None:
    """Verify compress_interval_rules denoises legally, preserves gaps, and merges bands."""
    type _Shape = tuple[str, int | None, int | None, int | None]

    def _mk(items: list[tuple[_Shape, str]]) -> list[engine.ShapeResult[_Shape, str]]:
        return [engine.ShapeResult(sh, cfg, 1.0, 0, cfg, 1.0, 1) for sh, cfg in items]

    # Contiguous run 1..4 with 1-point flip at 2 denoises and merges; gap before 6 stays separate;
    # unbounded (None, None) catch-all stays separate.
    raw = _mk(
        [
            (("k", 1, 1, None), "A"),
            (("k", 2, 2, None), "B"),
            (("k", 3, 3, None), "A"),
            (("k", 4, 4, None), "A"),
            (("k", 6, 6, None), "A"),
            (("k", None, None, None), "A"),
        ]
    )
    assert engine.compress_interval_rules(
        raw,
        exact_key=lambda s: s[0],
        interval_key=lambda s: (s[1], s[2]),
        tier_key=lambda s: s[3],
    ) == [
        ("k", 1, 4, None, "A"),
        ("k", 6, 6, None, "A"),
        ("k", None, None, None, "A"),
    ]
    # denoise=False keeps the interior flip verbatim.
    assert engine.compress_interval_rules(
        raw,
        exact_key=lambda s: s[0],
        interval_key=lambda s: (s[1], s[2]),
        tier_key=lambda s: s[3],
        denoise=False,
    ) == [
        ("k", 1, 1, None, "A"),
        ("k", 2, 2, None, "B"),
        ("k", 3, 4, None, "A"),
        ("k", 6, 6, None, "A"),
        ("k", None, None, None, "A"),
    ]
    # Legality guard blocks illegal replacement at interval 2 while still allowing legal merges.
    assert engine.compress_interval_rules(
        raw,
        exact_key=lambda s: s[0],
        interval_key=lambda s: (s[1], s[2]),
        tier_key=lambda s: s[3],
        is_legal=lambda s, cfg: not (s[1] == 2 and cfg == "A"),
    ) == [
        ("k", 1, 1, None, "A"),
        ("k", 2, 2, None, "B"),
        ("k", 3, 4, None, "A"),
        ("k", 6, 6, None, "A"),
        ("k", None, None, None, "A"),
    ]
    # Tier denoising + collapse_runs + multi-tier band merge across contiguous intervals.
    tiered = _mk(
        [
            (("m", 3, 3, 2047), "A"),
            (("m", 3, 3, 4095), "B"),
            (("m", 3, 3, None), "A"),
            (("m", 4, 4, 2047), "A"),
            (("m", 4, 4, 4095), "A"),
            (("m", 4, 4, None), "A"),
            (("m", 5, 5, 2047), "A"),
            (("m", 5, 5, 4095), "C"),
            (("m", 5, 5, None), "C"),
        ]
    )
    assert engine.compress_interval_rules(
        tiered,
        exact_key=lambda s: s[0],
        interval_key=lambda s: (s[1], s[2]),
        tier_key=lambda s: s[3],
    ) == [
        ("m", 3, 4, None, "A"),
        ("m", 5, 5, 2047, "A"),
        ("m", 5, 5, None, "C"),
    ]


def test_prune_subsumed_rules_wildcards_disjoint_skips_and_conflict_guards() -> None:
    """Verify wildcard exact keys, disjoint skips, and overlap conflict guards in rule pruning."""
    type _Rule = tuple[int | None, int | None, int | None, str]

    def _prune(rules: list[_Rule]) -> list[_Rule]:
        return engine.prune_subsumed_rules(
            rules,
            exact=lambda r: r[0],
            bounds=lambda r: (r[1], r[2]),
            cfg=lambda r: r[3],
        )

    # Wildcard exact (None) subsumes matching specific exact, and disjoint exact (128) is skipped
    # when checking subsumption of 256 by the final wildcard catch-all.
    assert _prune(
        [
            (128, None, 4, "W_NARROW"),
            (None, None, 4, "W_NARROW"),
            (256, 4, None, "W_FAST"),
            (256, 8, None, "W_DEF"),
            (128, None, None, "W_FAST"),
            (None, None, None, "W_DEF"),
        ]
    ) == [
        (None, None, 4, "W_NARROW"),
        (256, 4, None, "W_FAST"),
        (128, None, None, "W_FAST"),
        (None, None, None, "W_DEF"),
    ]

    # An intervening overlapping rule with a different cfg blocks pruning (no shadowing).
    assert _prune(
        [
            (128, None, 4, "B"),
            (None, None, 4, "C"),
            (128, None, None, "B"),
            (None, None, None, "D"),
        ]
    ) == [
        (128, None, 4, "B"),
        (None, None, 4, "C"),
        (128, None, None, "B"),
        (None, None, None, "D"),
    ]

    # Tuple exact keys support element-wise None wildcards as well.
    tuple_rules = [
        ((True, 128), 4, "A"),
        ((False, 128), 4, "B"),
        ((None, None), None, "A"),
    ]
    assert engine.prune_subsumed_rules(
        tuple_rules,
        exact=lambda r: r[0],
        bounds=lambda r: (r[1],),
        cfg=lambda r: r[2],
    ) == [
        ((False, 128), 4, "B"),
        ((None, None), None, "A"),
    ]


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


def test_vendor_plugin_and_pdl_helpers() -> None:
    """Verify VendorPlugin backend/rule builders, prepare_field, and PDL space helpers."""

    @dataclass(frozen=True)
    class _Cfg:
        val: int

    @dataclass(frozen=True)
    class _Rule:
        key: int | None = None
        cfg: _Cfg = _Cfg(0)

    @dataclass(frozen=True)
    class _RuleStage:
        rules: tuple[_Rule, ...]
        cap: int = 10

    @dataclass(frozen=True)
    class _Arch:
        scalar: bool
        field_cfg: _Cfg
        ruled: _RuleStage

    sm80 = AcceleratorTarget("cuda", "sm80")
    sm120 = AcceleratorTarget("cuda", "sm120")
    base = _Arch(scalar=False, field_cfg=_Cfg(1), ruled=_RuleStage(rules=(_Rule(cfg=_Cfg(1)),)))

    def _resolve(target: AcceleratorTarget) -> _Arch | None:
        return base if target == sm120 else None

    built_arch: list[_Arch] = []
    vendor = engine.VendorPlugin(
        ("cuda",),
        nv_linear_stages.nv_tuning,
        _resolve,
        lambda arch: (built_arch.append(arch), arch)[1],
    )

    assert engine.resolve_prod_tuning(_resolve, sm120) is base
    assert vendor.resolve_prod(sm120) is base
    with pytest.raises(ValueError, match="Unsupported CUDA target"):
        vendor.resolve_prod(sm80)

    make_field_be = vendor.field_backend(sm120, "field_cfg")
    be_a = make_field_be(_Cfg(7))
    assert make_field_be(_Cfg(7)) is be_a
    assert be_a.field_cfg == _Cfg(7)
    assert len(built_arch) == 1

    make_single_be = vendor.rules_backend(
        sm120, "ruled", lambda cfg: _Rule(cfg=cfg), stage_overrides={"cap": 0}
    )
    rep_a = make_single_be(_Cfg(9))
    assert make_single_be(_Cfg(9)) is rep_a
    assert rep_a.ruled.rules == (_Rule(cfg=_Cfg(9)),)
    assert rep_a.ruled.cap == 0

    make_prepend_be = vendor.rules_backend(
        sm120,
        "ruled",
        lambda key, cfg: (_Rule(key=key, cfg=cfg), _Rule(key=key + 1, cfg=cfg)),
        prepend=True,
    )
    prep = make_prepend_be(64, _Cfg(5))
    assert prep.ruled.rules == (
        _Rule(key=64, cfg=_Cfg(5)),
        _Rule(key=65, cfg=_Cfg(5)),
        _Rule(cfg=_Cfg(1)),
    )

    seen_prepared: list[int] = []
    prep_cb = vendor.prepare_field(
        "field_cfg",
        lambda _dev, _tgt, make_be: engine.StageHarness(
            runners=lambda _s: (
                lambda cfg: (seen_prepared.append(make_be(cfg).field_cfg.val), None)[1]
            )
        ),
    )
    prepared_harness = prep_cb(torch.device("cpu"), sm120)
    runner = prepared_harness.runners("field_cfg")
    assert callable(runner)
    runner(_Cfg(42))
    assert seen_prepared == [42]

    pdl_space = engine.pdl_toggle_space("custom overlap")
    sm80_core, _ = engine.expand_coarse_space(pdl_space, sm80, "use_pdl")
    sm120_core, _ = engine.expand_coarse_space(pdl_space, sm120, "use_pdl")
    assert sm80_core == [False]
    assert sm120_core == [False, True]
    assert pdl_space[1].when is engine.PDL_SUPPORT_GUARD


def test_workload_and_shaped_stage_harnesses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify build_workload_stage_harness and build_shaped_workload_harness caching & spills."""

    @dataclass(frozen=True)
    class _Cfg:
        val: int

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")
    spill_calls: list[tuple[object, int, bool]] = []

    def _fake_spills(
        kernel: object,
        run_once: object,
        *,
        include_amd_sgpr: bool = False,
    ) -> int:
        probes = (run_once,) if callable(run_once) else tuple(run_once)  # type: ignore[arg-type]
        for p in probes:
            p()
        spill_calls.append((kernel, len(probes), include_amd_sgpr))
        return len(probes)

    monkeypatch.setattr(engine, "triton_spills", _fake_spills)
    made_seeds: list[tuple[str, int]] = []
    ran: list[tuple[str, int]] = []

    def _make_fix(spec: str, seed: int) -> str:
        made_seeds.append((spec, seed))
        return f"{spec}:{seed}"

    def _run_fix(fix: str, be: int) -> torch.Tensor:
        ran.append((fix, be))
        return torch.tensor([be])

    harness = engine.build_workload_stage_harness(
        gfx1201,
        workloads=("w0", "w1"),
        spill_workloads=lambda cfg: ("w0", "w1") if cfg.val > 0 else (),
        make_be=lambda cfg: cfg.val,
        make_fixture=_make_fix,
        run_fixture=_run_fix,
        seed_base=10,
    )
    assert harness.spills is not None
    assert harness.spills("s", _Cfg(3)) == 2
    assert harness.spills("s", _Cfg(0)) == 0
    assert spill_calls == [(None, 2, True)]
    assert made_seeds == [("w0", 510), ("w1", 511)]
    r_list = harness.runners("s")
    assert not callable(r_list)
    assert [int(r(_Cfg(5)).item()) for r in r_list] == [5, 5]
    assert ran[-2:] == [("w0:10", 5), ("w1:11", 5)]

    # Multi-shape harness with custom runner_seed / spill_seed and cached spill fixtures.
    spill_calls.clear()
    made_seeds.clear()
    ran.clear()
    shaped = engine.build_shaped_workload_harness(
        sm120,
        workloads=lambda sh: (f"{sh}_a", f"{sh}_b"),
        spill_workloads=lambda sh, cfg: (f"{sh}_a",) if cfg.val > 0 else (),
        make_be=lambda sh, cfg: sh * 10 + cfg.val,
        make_fixture=_make_fix,
        run_fixture=_run_fix,
        runner_seed=lambda sh, _spec, idx: sh * 100 + idx,
        spill_seed=lambda spec: 900 + len(spec),
    )
    assert shaped.spills is not None
    assert shaped.spills(2, _Cfg(1)) == 1
    assert shaped.spills(2, _Cfg(2)) == 1  # reuses cached spill fixture
    assert shaped.spills(2, _Cfg(0)) == 0
    assert spill_calls == [(None, 1, False), (None, 1, False)]
    assert made_seeds == [("2_a", 903)]
    shaped_runners = shaped.runners(3)
    assert not callable(shaped_runners)
    assert [int(r(_Cfg(4)).item()) for r in shaped_runners] == [34, 34]
    assert ran[-2:] == [("3_a:300", 34), ("3_b:301", 34)]

    no_spill_shaped = engine.build_shaped_workload_harness(
        sm120,
        workloads=lambda sh: (f"{sh}_a",),
        spill_workloads=None,
        make_be=lambda sh, cfg: sh + cfg.val,
        make_fixture=_make_fix,
        run_fixture=_run_fix,
    )
    assert no_spill_shaped.spills is None


def test_tune_stage_materializes_runners_before_precompile_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fixture prep runs outside capture, releases per shape, and batches compile."""
    import weakref  # noqa: PLC0415

    @dataclass(frozen=True)
    class _Cfg:
        val: int

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner_capturing_states: list[bool] = []
    probe_capturing_states: list[bool] = []
    live_fixtures = 0
    peak_live_fixtures = 0
    compiled_batches: list[int] = []
    seen_hash_sets: list[set[str] | None] = []

    class _FakePool:
        def capture(
            self,
            probes: Any,
            *,
            skip_errors: tuple[type[BaseException], ...] = (),
            seen_hashes: set[str] | None = None,
        ) -> list[Any]:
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
        nonlocal live_fixtures
        live_fixtures -= 1

    def _runners(shape: int) -> Any:
        nonlocal live_fixtures, peak_live_fixtures
        runner_capturing_states.append(_precompile.is_capturing())
        token = _FixtureToken()
        live_fixtures += 1
        peak_live_fixtures = max(peak_live_fixtures, live_fixtures)
        weakref.finalize(token, _on_release)

        def _run(cfg: _Cfg, _tok: _FixtureToken = token) -> torch.Tensor:
            _ = _tok
            probe_capturing_states.append(_precompile.is_capturing())
            return torch.tensor([float(shape + cfg.val)])

        return _run

    monkeypatch.setattr(triton.testing, "do_bench", lambda fn, **_kw: (fn(), 1.0)[1])
    defn = engine.StageDefinition[int, _Cfg](
        stage_id="test.precompile_order",
        backends=("hip",),
        description="test",
        shapes=(64, 128),
        space=(engine.CandidateFamily(_Cfg, axes={"val": (1, 2)}),),
        spill_key=lambda s, c: (s, c),
        prod_cfg=None,
        prepare=lambda _d, _t: engine.StageHarness(runners=_runners),
    )

    report = engine.tune_stage(
        defn,
        engine.StageHarness(runners=_runners),
        AcceleratorTarget("hip", "gfx1201"),
        engine.TournamentConfig(compile_workers=2),
        compile_pool=_FakePool(),  # type: ignore[arg-type]
    )
    assert len(report.results) == 2
    assert all(not state for state in runner_capturing_states)
    assert peak_live_fixtures == 1
    assert compiled_batches == [2]
    assert len(seen_hash_sets) == 2
    assert seen_hash_sets[0] is not None
    assert seen_hash_sets[0] is seen_hash_sets[1]
    assert True in probe_capturing_states
    assert False in probe_capturing_states


def test_max_spill_bytes_benchmarking_context_and_provenance_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-stage spill budget, is_benchmarking() contextvar, and provenance status."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = AcceleratorTarget("cuda", "sm120")

    seen_bench_states: list[bool] = []
    c_clean = _SampleCfg(bm=16, warps=2)
    c_budget = _SampleCfg(bm=32, warps=4)
    c_over = _SampleCfg(bm=64, warps=8)
    spills_by_cfg = {c_clean: 0, c_budget: 24, c_over: 32}
    lat_by_cfg = {c_clean: 5.0, c_budget: 2.0, c_over: 1.0}

    def _runner(cfg: _SampleCfg) -> torch.Tensor:
        seen_bench_states.append(engine.is_benchmarking())
        return torch.ones(4, dtype=torch.float32)

    last_cfg: list[_SampleCfg] = []

    def _tracking_runner(cfg: _SampleCfg) -> torch.Tensor:
        last_cfg.append(cfg)
        return _runner(cfg)

    def _fake_bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        assert engine.is_benchmarking() is True
        fn()
        return lat_by_cfg[last_cfg[-1]]

    defn = engine.StageDefinition(
        stage_id="synthetic.spill_budget",
        backends=("cuda",),
        description="Per-stage spill budget test",
        shapes=(1,),
        space=(
            engine.CandidateFamily(
                _SampleCfg,
                axes={("bm", "warps"): ((16, 2), (32, 4), (64, 8))},
            ),
        ),
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: _tracking_runner),
        max_spill_bytes=24,
    )
    harness = engine.StageHarness(
        runners=lambda _s: _tracking_runner,
        spills=lambda _s, cfg: spills_by_cfg[cfg],
    )
    assert engine.is_benchmarking() is False
    report = engine.tune_stage(
        defn,
        harness,
        target,
        engine.TournamentConfig(require_zero_spill=True),
        bench_fn=_fake_bench,
    )
    assert engine.is_benchmarking() is False
    assert report.results[0].winner == c_budget
    assert dict(report.results[0].rejected) == {"spill": 1}
    assert False in seen_bench_states
    assert True in seen_bench_states

    # Source hash is deterministic 12-char hex and provenance status covers registered SM120 stages.
    src_hash = engine.compute_source_hash(nv_stages.nv_tuning)
    assert src_hash is not None
    assert len(src_hash) == 12
    assert src_hash == engine.compute_source_hash(nv_stages.nv_tuning)
    prov = engine.make_provenance(
        gpu_name="Fake GPU",
        target=target,
        source_hash=src_hash,
        require_zero_spill=True,
        cuda_graph=True,
    )
    assert prov["src_hash"] == src_hash
    assert prov["zero_spill"] is True
    assert prov["cuda_graph"] is True

    statuses = engine.stage_provenance_status("sm120", selectors=["trellis_kv.frozen"])
    assert len(statuses) == 1
    assert statuses[0]["stage_id"] == "trellis_kv.frozen"
    assert statuses[0]["status"] in ("FRESH", "STALE", "MANUAL", "INHERITED")


def test_compute_source_hash_scopes_vendor_and_excludes_host_files(tmp_path: Path) -> None:
    """Opposite-vendor and pure-Python host edits must not churn autotune source hashes."""
    feat = tmp_path / "_demo"
    for rel, body in (
        ("__init__.py", "x = 1\n"),
        ("ops.py", "x = 1\n"),
        ("reference.py", "x = 1\n"),
        ("validation.py", "x = 1\n"),
        ("dispatch.py", "x = 1\n"),
        ("kernels/shared.py", "x = 1\n"),
        ("_nvidia/tuning.py", "x = 1\n"),
        ("_nvidia/kernels/attn.py", "x = 1\n"),
        ("_amd/tuning/__init__.py", "x = 1\n"),
        ("_amd/kernels/attn.py", "x = 1\n"),
    ):
        p = feat / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    nv_mod = ModuleType("demo._nvidia.tuning")
    nv_mod.__file__ = str(feat / "_nvidia" / "tuning.py")
    amd_mod = ModuleType("demo._amd.tuning")
    amd_mod.__file__ = str(feat / "_amd" / "tuning" / "__init__.py")

    nv_before = engine.compute_source_hash(nv_mod)
    amd_before = engine.compute_source_hash(amd_mod)
    assert nv_before is not None
    assert amd_before is not None
    assert nv_before != amd_before

    # Pure-Python front-door/reference/validation edits leave both hashes unchanged.
    for host_file in ("__init__.py", "ops.py", "reference.py", "validation.py"):
        (feat / host_file).write_text("x = 2\n", encoding="utf-8")
    assert engine.compute_source_hash(nv_mod) == nv_before
    assert engine.compute_source_hash(amd_mod) == amd_before

    # Opposite-vendor kernel edit only invalidates that vendor's hash.
    (feat / "_amd" / "kernels" / "attn.py").write_text("x = 2\n", encoding="utf-8")
    assert engine.compute_source_hash(nv_mod) == nv_before
    amd_after_own = engine.compute_source_hash(amd_mod)
    assert amd_after_own != amd_before

    (feat / "_nvidia" / "kernels" / "attn.py").write_text("x = 2\n", encoding="utf-8")
    nv_after_own = engine.compute_source_hash(nv_mod)
    assert nv_after_own != nv_before
    assert engine.compute_source_hash(amd_mod) == amd_after_own

    # Shared kernel/dispatch edits invalidate both vendors.
    (feat / "kernels" / "shared.py").write_text("x = 2\n", encoding="utf-8")
    assert engine.compute_source_hash(nv_mod) != nv_after_own
    assert engine.compute_source_hash(amd_mod) != amd_after_own


def test_cold_weight_ring_views_and_benchmarking_rotation() -> None:
    """Verify ColdWeightRing 16B-aligned disjoint views and is_benchmarking() rotation."""
    ring_i8 = engine.ColdWeightRing(
        torch.device("cpu"), dtype=torch.int8, seed=7, min_bytes=4096, max_bytes=4096
    )
    primary = torch.zeros((13, 17), dtype=torch.int8)  # 221 B -> 224 B aligned stride
    views = ring_i8.views(primary, max_slots=8, align_bytes=16)
    assert len(views) == 8
    assert views[0] is primary
    offsets = [v.storage_offset() for v in views[1:]]
    assert offsets == [i * 224 for i in range(7)]
    assert all(v.shape == primary.shape and v.dtype is torch.int8 for v in views)

    ring_u8 = engine.ColdWeightRing(
        torch.device("cpu"), dtype=torch.uint8, seed=9, min_bytes=1024, max_bytes=1024
    )
    bs_primary = torch.zeros(300, dtype=torch.uint8)  # 300 B -> 304 B stride -> floor(1024/304)=3
    bs_views = ring_u8.views(bs_primary, max_slots=16, align_bytes=16)
    assert len(bs_views) == 3
    assert bs_views[0] is bs_primary

    seen_parity: list[torch.Tensor] = []
    out_parity = engine.run_cold_weight_ring(
        views, lambda w: (seen_parity.append(w), int(w.numel()))[1]
    )
    assert out_parity == primary.numel()
    assert len(seen_parity) == 1
    assert seen_parity[0] is primary

    seen_bench: list[torch.Tensor] = []
    tok = engine._BENCHMARKING.set(True)
    try:
        out_bench = engine.run_cold_weight_ring(views, lambda w: (seen_bench.append(w), id(w))[1])
    finally:
        engine._BENCHMARKING.reset(tok)
    assert len(seen_bench) == len(views)
    assert all(a is b for a, b in zip(seen_bench, views, strict=True))
    assert out_bench == id(views[-1])


def test_cold_weight_ring_enforces_256mib_floor_on_amd_hip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AMD HIP ColdWeightRing uses 256 MiB floor despite small reported L2_cache_size."""
    allocated: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _FakeGen:
        def __init__(self, *, device: object) -> None:
            del device

        def manual_seed(self, seed: int) -> _FakeGen:
            del seed
            return self

    monkeypatch.setattr(torch.version, "hip", "10.2.0")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(L2_cache_size=8 * 1024 * 1024),
    )
    monkeypatch.setattr(torch, "Generator", _FakeGen)
    monkeypatch.setattr(
        torch,
        "randint",
        lambda _lo, _hi, shape, *, dtype, **_kw: (
            allocated.append((tuple(shape), dtype)),
            torch.zeros(16, dtype=dtype),
        )[1],
    )
    ring_default = engine.ColdWeightRing(torch.device("cuda"), dtype=torch.uint8)
    assert ring_default.ring_bytes == 256 * 1024 * 1024
    assert allocated[-1] == ((256 * 1024 * 1024,), torch.uint8)

    # Explicit max_bytes below 256 MiB still caps ring_bytes.
    ring_capped = engine.ColdWeightRing(
        torch.device("cuda"), dtype=torch.uint8, max_bytes=128 * 1024 * 1024
    )
    assert ring_capped.ring_bytes == 128 * 1024 * 1024


def test_unaligned_spills_widens_strides_strips_attrs_and_applies_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unaligned_spills widens i32/==1 strides, strips attrs, and handles variants."""

    class _FakeParam:
        def __init__(self, name: str, *, is_constexpr: bool = False) -> None:
            self.name = name
            self.is_constexpr = is_constexpr

    recorded: list[tuple[dict[str, Any], dict[Any, Any], dict[Any, Any], dict[str, Any]]] = []

    def _make_ast(
        _fn: object,
        sig: dict[str, Any],
        constexprs: dict[Any, Any],
        attrs: dict[Any, Any],
    ) -> tuple[dict[str, Any], dict[Any, Any], dict[Any, Any]]:
        return (dict(sig), dict(constexprs), dict(attrs))

    class _FakeKernel:
        params = (
            _FakeParam("x_ptr"),
            _FakeParam("opt_ptr"),
            _FakeParam("stride_x"),
            _FakeParam("stride_unit"),
            _FakeParam("n"),
            _FakeParam("block_k", is_constexpr=True),
        )
        ASTSource = staticmethod(_make_ast)

    fake_cap = _precompile.CapturedKernelAST(
        kernel=_FakeKernel,
        signature={
            "x_ptr": "*bf16",
            "opt_ptr": "constexpr",
            "stride_x": "i32",
            "stride_unit": "constexpr",
            "n": "i32",
            "block_k": "constexpr",
        },
        constexprs={(1,): None, (3,): 1, (5,): 32},
        attrs={(0,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]]},
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )

    def _fake_compile(
        src: tuple[dict[str, Any], dict[Any, Any], dict[Any, Any]],
        *,
        target: object,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        del target
        recorded.append((src[0], src[1], src[2], dict(options)))
        return {"spills": 16 if src[1].get((5,)) == 64 else 0}

    monkeypatch.setattr(engine, "capture_kernel_asts", lambda _fn, kernels=None: [fake_cap])
    monkeypatch.setattr(engine.triton, "compile", _fake_compile)
    monkeypatch.setattr(
        engine, "compiled_spills", lambda compiled, include_amd_sgpr=False: int(compiled["spills"])
    )

    tgt = AcceleratorTarget("cuda", "sm120")
    sp = engine.unaligned_spills(
        tgt,
        lambda: None,
        keep_ptr_div16=True,
        variants=(({}, {}), ({"opt_ptr": "*i32"}, {"block_k": 64})),
    )
    assert sp == 16
    assert len(recorded) == 2

    sig0, const0, attrs0, opts0 = recorded[0]
    assert sig0["stride_x"] == "i64"
    assert sig0["stride_unit"] == "i64"
    assert sig0["n"] == "i32"
    assert (3,) not in const0  # stride_unit == 1 auto-specialization popped
    assert const0[(1,)] is None
    assert const0[(5,)] == 32
    assert attrs0 == {(0,): [["tt.divisibility", 16]]}  # only *bf16 pointer keeps div16
    assert opts0 == {"num_warps": 4}

    sig1, const1, attrs1, _ = recorded[1]
    assert sig1["opt_ptr"] == "*i32"
    assert (1,) not in const1  # opt_ptr promoted out of constexprs
    assert const1[(5,)] == 64
    assert attrs1 == {(0,): [["tt.divisibility", 16]]}

    # keep_ptr_div16=False strips all attrs completely.
    recorded.clear()
    engine.unaligned_spills(tgt, lambda: None, keep_ptr_div16=False)
    assert recorded[0][2] == {}

    # Empty capture raises RuntimeError rather than silently returning 0 spills.
    monkeypatch.setattr(engine, "capture_kernel_asts", lambda _fn, kernels=None: [])
    with pytest.raises(RuntimeError, match="without invoking target kernels"):
        engine.unaligned_spills(tgt, lambda: None)


def test_bench_ms_routes_cold_l2_and_unrolled_cuda_graph_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _bench_ms routes cold_l2 vs unrolled CUDA Graph and falls back cleanly on capture."""
    events: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        engine,
        "bench_cudagraph_cold_ms",
        lambda _fn, *, warmup_ms, rep_ms: (events.append(f"cold:{warmup_ms}:{rep_ms}"), 1.25)[1],
    )
    monkeypatch.setattr(
        engine.triton.testing,
        "do_bench_cudagraph",
        lambda _fn, *, rep, return_mode: (events.append(f"hot:{rep}:{return_mode}"), 0.75)[1],
    )
    monkeypatch.setattr(
        engine.triton.testing,
        "do_bench",
        lambda _fn, *, warmup, rep, return_mode: (
            events.append(f"eager:{warmup}:{rep}:{return_mode}"),
            2.0,
        )[1],
    )

    class _NoopWorkspace:
        def __init__(self, _dev: object) -> None:
            pass

        def __enter__(self) -> _NoopWorkspace:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

    monkeypatch.setattr(engine, "GraphWorkspace", _NoopWorkspace)

    assert engine._bench_ms(lambda: None, warmup_ms=2, rep_ms=5, use_cuda_graph=True) == 1.25
    assert (
        engine._bench_ms(lambda: None, warmup_ms=2, rep_ms=5, use_cuda_graph=True, cold_l2=False)
        == 0.75
    )
    assert engine._bench_ms(lambda: None, warmup_ms=2, rep_ms=5, use_cuda_graph=False) == 2.0
    assert events == ["cold:2:5", "hot:5:median", "eager:2:5:median"]

    # Capture RuntimeError falls back to eager do_bench cleanly.
    def _boom(_fn: object, *, warmup_ms: int, rep_ms: int) -> float:
        del warmup_ms, rep_ms
        raise RuntimeError("graph capture failed")

    monkeypatch.setattr(engine, "bench_cudagraph_cold_ms", _boom)
    assert engine._bench_ms(lambda: None, warmup_ms=3, rep_ms=7, use_cuda_graph=True) == 2.0
    assert events[-1] == "eager:3:7:median"

    # Ring-based GEMVs opt out of cold_l2 graph flushing; MoE decode GEMVs opt into cold-L2 graph.
    assert nv_linear_stages.GEMV.use_cuda_graph is True
    assert nv_linear_stages.GEMV.cold_l2 is False
    assert nv_int8_linear_stages.GEMV.use_cuda_graph is True
    assert nv_int8_linear_stages.GEMV.cold_l2 is False
    assert nv_moe_stages.TRELLIS_GEMV.use_cuda_graph is True
    assert nv_moe_stages.TRELLIS_GEMV.cold_l2 is True
    assert nv_moe_stages.INT8_GEMV.use_cuda_graph is True
    assert nv_moe_stages.INT8_GEMV.cold_l2 is True
    assert amd_moe_stages.TRELLIS_GEMV.use_cuda_graph is True
    assert amd_moe_stages.TRELLIS_GEMV.cold_l2 is True
    assert amd_moe_stages.INT8_GEMV.use_cuda_graph is True
    assert amd_moe_stages.COOP_DECODE.use_cuda_graph is True

    by_key = {(d.backends[0], d.stage_id): d for d in engine.discover_plugins()}
    for hip_decode_stage in (
        "trellis_linear.gemv",
        "trellis_linear.gemv_fused",
        "hyper_connections.m1",
        "hyper_connections.int8_m1",
        "moe_router.tc",
        "moe_router.simt",
        "recurrent.gdn_recurrent",
    ):
        stage_defn = by_key[("hip", hip_decode_stage)]
        assert stage_defn.use_cuda_graph is True, hip_decode_stage
        assert stage_defn.cold_l2 is True, hip_decode_stage

    # Verify tune_stage enables graph timing on HIP targets when use_cuda_graph=True.
    hip_events: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        engine,
        "bench_cudagraph_cold_ms",
        lambda _fn, *, warmup_ms, rep_ms: (hip_events.append(f"hip:{warmup_ms}:{rep_ms}"), 1.0)[1],
    )
    hip_defn = engine.StageDefinition[str, int](
        stage_id="test.hip_graph",
        backends=("hip",),
        description="HIP graph timing routing test.",
        shapes=("s",),
        space=(engine.FixedCandidate(1, reason="only"),),
        use_cuda_graph=True,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: (lambda _c: torch.zeros(1),)),
    )
    engine.tune_stage(
        hip_defn,
        hip_defn.prepare(torch.device("cpu"), AcceleratorTarget("hip", "gfx1201")),
        AcceleratorTarget("hip", "gfx1201"),
        engine.TournamentConfig(compile_workers=1),
    )
    assert hip_events
    assert all(e.startswith("hip:") for e in hip_events)


def test_cli_zero_spill_defaults_enabled_and_allow_spills_opt_out() -> None:
    """Verify autotune CLI enforces zero-spill by default with --allow-spills opt-out."""
    parser = cli_main._build_parser()
    assert parser.parse_args(["moe"]).require_zero_spill is True
    assert parser.parse_args(["moe", "--write"]).require_zero_spill is True
    assert parser.parse_args(["moe", "--require-zero-spill"]).require_zero_spill is True
    assert parser.parse_args(["moe", "--write", "--allow-spills"]).require_zero_spill is False


def test_refine_screens_seeds_and_neighbors_across_all_runners_under_anchor_coarse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify anchor-only coarse screening evaluates Refine seeds+neighbors on ALL runners."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = AcceleratorTarget("cuda", "sm120")

    c_prod = _SampleCfg(bm=16, warps=2)
    c_prod_refined = _SampleCfg(bm=16, warps=4)
    c_anchor_king = _SampleCfg(bm=32, warps=2)
    c_refined_global = _SampleCfg(bm=32, warps=4)  # Refine neighbor of c_anchor_king
    c_slow = _SampleCfg(bm=64, warps=2)

    # On anchor runner 1 alone, c_anchor_king beats c_refined_global (10.0 vs 12.0),
    # so single-anchor Refine would drop c_refined_global when top_k=1. Across all 3
    # runners, c_refined_global wins clearly on geometric mean (3.3 vs 10.0).
    runner_latencies: dict[tuple[int, _SampleCfg], float] = {
        (0, c_prod): 20.0,
        (1, c_prod): 20.0,
        (2, c_prod): 20.0,
        (0, c_prod_refined): 18.0,
        (1, c_prod_refined): 18.0,
        (2, c_prod_refined): 18.0,
        (0, c_anchor_king): 10.0,
        (1, c_anchor_king): 10.0,
        (2, c_anchor_king): 10.0,
        (0, c_refined_global): 2.0,
        (1, c_refined_global): 12.0,
        (2, c_refined_global): 2.0,
        (0, c_slow): 50.0,
        (1, c_slow): 50.0,
        (2, c_slow): 50.0,
    }
    calls: list[tuple[int, _SampleCfg]] = []

    def _make_runner(idx: int) -> Any:
        def _run(cfg: _SampleCfg) -> torch.Tensor:
            calls.append((idx, cfg))
            return torch.ones(4, dtype=torch.float32)

        return _run

    def _fake_bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        before = len(calls)
        fn()
        idx, cfg = calls[before]
        return runner_latencies[(idx, cfg)]

    defn = engine.StageDefinition(
        stage_id="synthetic.refine_all_runners",
        backends=("cuda",),
        description="Refine full-runner screening test",
        shapes=((128, 16),),
        space=(
            engine.CandidateFamily(
                _SampleCfg,
                axes={
                    "bm": (16, 32, 64),
                    "warps": engine.Refine((2, 4), coarse=2),
                },
            ),
        ),
        prod_cfg=lambda _arch, _s: c_prod,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: []),
        coarse_anchor_only=True,
    )
    harness = engine.StageHarness(
        runners=lambda _s: [_make_runner(0), _make_runner(1), _make_runner(2)]
    )
    report = engine.tune_stage(
        defn,
        harness,
        target,
        engine.TournamentConfig(coarse_anchor_only=True, top_k=1),
        bench_fn=_fake_bench,
    )
    res = report.results[0]
    assert res.winner == c_refined_global
    # c_slow never reached Refine and was only evaluated on anchor runner 1.
    assert {idx for idx, cfg in calls if cfg == c_slow} == {1}
    # c_refined_global was evaluated on all 3 runners during Refine.
    assert {idx for idx, cfg in calls if cfg == c_refined_global} == {0, 1, 2}


def test_leaf_coverage_summary_classifies_writable_invariant_and_untuned_fields() -> None:
    """Verify recursive leaf coverage honestly distinguishes tuned, invariant, and untuned knobs."""
    rows = engine.leaf_coverage_summary()
    assert rows
    by_key = {(label, sec, fld): status for label, sec, fld, status in rows}
    assert set(by_key.values()) == {"writable", "invariant", "untuned"}

    # Rule tables and explicitly patched leaf fields are writable.
    assert by_key[("attention/_trellis_kv/_nvidia", "frozen", "rules")] == "writable"
    assert by_key[("attention/_qkv_prepare/_nvidia", "prepare", "pdl_max_tokens")] == "writable"
    assert (
        by_key[("ops/_linear/convrot/trellis/_nvidia", "gemm", "l2_small_weight_max_rows")]
        == "writable"
    )
    assert by_key[("ops/_moe/_nvidia", "int8_gemv", "batched_warps_n")] == "writable"

    # Hardware/ABI policy fields are classified as invariants.
    assert by_key[("attention/_qkv_prepare/_nvidia", "prepare", "default_sm_count")] == "invariant"
    assert (
        by_key[("ops/_conv3d/convrot/int8/_amd", "convolution", "lds_only_fences")] == "invariant"
    )

    # Genuine untuned crossover/policy knobs are surfaced instead of hidden behind section status.
    assert by_key[("ops/_linear/convrot/trellis/_nvidia", "gemm", "max_rows")] == "untuned"
    assert by_key[("attention/_trellis_kv/_nvidia", "encoder", "l2_budget_mb")] == "untuned"
    assert by_key[("attention/_qkv_prepare/_nvidia", "prepare", "min_ctas_per_sm")] == "untuned"


def test_prod_rejection_records_reason_warns_in_report_and_blocks_write_on_parity(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify prod rejections are surfaced loudly and parity failures refuse ``--write``."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    target = AcceleratorTarget("cuda", "sm120")
    c_prod = _SampleCfg(bm=16, warps=2)
    c_alt = _SampleCfg(bm=32, warps=4)

    def _bench(fn: object, _warmup: int, _rep: int) -> float:
        assert callable(fn)
        fn()
        return 1.0

    # 1) Spill rejection on prod is recorded in ShapeResult, report_to_dict, and format_report.
    spill_defn = engine.StageDefinition(
        stage_id="synthetic.prod_spill",
        backends=("cuda",),
        description="Prod spill rejection",
        shapes=((64, 16),),
        space=(engine.CandidateFamily(_SampleCfg, axes={("bm", "warps"): ((16, 2), (32, 4))}),),
        prod_cfg=lambda _arch, _s: c_prod,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: torch.ones(2)),
    )
    spill_harness = engine.StageHarness(
        runners=lambda _s: lambda _c: torch.ones(2),
        spills=lambda _s, c: 16 if c == c_prod else 0,
    )
    spill_report = engine.tune_stage(
        spill_defn,
        spill_harness,
        target,
        engine.TournamentConfig(require_zero_spill=True),
        bench_fn=_bench,
    )
    assert spill_report.results[0].winner == c_alt
    assert spill_report.results[0].prod_ms is None
    assert spill_report.results[0].prod_rejected == "spill(16B>0B)"
    formatted = engine.format_report(spill_report)
    assert "REJECTED:spill(16B>0B)" in formatted
    assert "[WARN] prod rejected on (64, 16) (spill(16B>0B))" in formatted
    serialized = engine.report_to_dict(spill_report, stage_id=spill_defn.stage_id)
    assert serialized["results"][0]["prod_rejected"] == "spill(16B>0B)"

    # 2) Parity rejection on prod refuses --write and exits non-zero without touching files.
    write_called = False

    def _forbid_write(*_args: object, **_kwargs: object) -> tuple[object, bool]:
        nonlocal write_called
        write_called = True
        return ("never", True)

    monkeypatch.setattr(cli_main, "write_stage_rules", _forbid_write)
    parity_defn = engine.StageDefinition(
        stage_id="synthetic.prod_parity",
        backends=("cuda",),
        description="Prod parity rejection",
        tuning=nv_stages.nv_tuning,
        rules_field="tail",
        shapes=((64, 16),),
        space=(engine.CandidateFamily(_SampleCfg, axes={("bm", "warps"): ((16, 2), (32, 4))}),),
        prod_cfg=lambda _arch, _s: c_prod,
        build_rules=lambda rep: tuple(r.winner for r in rep.results),
        validate_candidate=lambda _t, _s, _c: None,
        prepare=lambda _d, _t: engine.StageHarness(runners=lambda _s: lambda _c: torch.ones(2)),
    )
    parity_harness = engine.StageHarness(
        runners=lambda _s: lambda c: torch.zeros(2) if c == c_prod else torch.ones(2),
        check=lambda _ref, out: bool((out == 1.0).all()),
    )
    parity_report = engine.tune_stage(
        parity_defn,
        parity_harness,
        target,
        engine.TournamentConfig(require_zero_spill=False),
        bench_fn=_bench,
    )
    assert parity_report.results[0].prod_rejected == "parity"
    with pytest.raises(SystemExit) as exc_info:
        cli_main._emit_stage_result(
            parity_defn,
            parity_report,
            target,
            write=True,
            provenance={"source": "autotuned"},
        )
    assert exc_info.value.code == 1
    assert not write_called
    out = capsys.readouterr().out
    assert "[REFUSED WRITE]" in out
    assert "prod failed parity" in out


def test_smooth_monotonic_tier_and_pdl_stage_invariants() -> None:
    """Verify shared monotonic tier smoother and CUDA Graph + cold-L2 invariants on PDL stages."""
    c16_a = _SampleCfg(bm=16, warps=2)
    c16_b = _SampleCfg(bm=16, warps=4)
    c32 = _SampleCfg(bm=32, warps=2)
    c64 = _SampleCfg(bm=64, warps=4)
    c128 = _SampleCfg(bm=128, warps=8)

    assert engine.smooth_monotonic_tier([], [], key=lambda c: c.bm) == []
    assert engine.smooth_monotonic_tier([16], [c16_a], key=lambda c: c.bm) == [c16_a]

    # Monotonicity + interior tie collapse + key cap preserving steady cfgs[-1].
    weights = [16, 32, 64, 128, 256, 512, 1024, 2048]
    cfgs = [c16_a, c16_b, c32, c32, c64, c128, c64, c128]
    smoothed = engine.smooth_monotonic_tier(
        weights, cfgs, key=lambda c: c.bm, limit=3, preserve_last=True
    )
    assert len(smoothed) == len(cfgs)
    assert [c.bm for c in smoothed] == sorted(c.bm for c in smoothed)
    assert smoothed[-1] == c128
    assert len({c.bm for c in smoothed}) <= 3

    # Higher limit preserves distinct monotonic keys while still eliminating non-monotonic dips.
    uncapped = engine.smooth_monotonic_tier(
        [16, 32, 64, 128, 256],
        [c16_a, c32, c16_a, c64, c128],
        key=lambda c: c.bm,
        limit=4,
    )
    assert [c.bm for c in uncapped] == [16, 32, 32, 64, 128]

    # Every registered PDL autotune stage must benchmark inside CUDA Graphs with cold L2.
    pdl_stages = [s for s in engine.discover_plugins() if "pdl" in s.stage_id]
    pdl_ids = {s.stage_id for s in pdl_stages}
    assert {"slot_cache.use_pdl", "moe.use_pdl", "trellis_linear.use_pdl"} <= pdl_ids
    for stage in pdl_stages:
        assert stage.use_cuda_graph is True, f"{stage.stage_id} must set use_cuda_graph=True"
        assert stage.cold_l2 is True, f"{stage.stage_id} must set cold_l2=True"

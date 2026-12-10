"""CPU unit tests for the offline autotuner engine and Layer 0 JSON tuning loader."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from scripts.autotune import engine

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
    report = engine.GridTuneReport(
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
    # Child inherits rules via deep-merge while overriding pdl and stage.budget.
    assert loaded["child"] == _MiniArch(
        pdl=True,
        stage=_MiniStage(budget=128, rules=loaded["base"].stage.rules),
    )
    # Non-object provenance fails cleanly on load.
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

    # Directory layout (<dir>/<arch>.json) works identically for read and write.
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

    # Strict validation catches cycles, unknown fields, bool-as-int, and bad union kinds.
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
    from scripts.autotune import trellis_kv as tkv_tune  # noqa: PLC0415

    nv_t = tkv_tune.nv_tuning
    dest = tmp_path / "tuning.json"
    shutil.copy(_NVIDIA_TUNING_JSON, dest)

    # Invalid table (missing d=256 catch-all) fails BEFORE touching disk.
    before = dest.read_text(encoding="utf-8")
    bad_rules = (
        nv_t.Rule(
            d=128,
            cfg=nv_t.DecodeM0Config(bm=16, warps=2, tile=64, ctas=6, maxnreg=168, pdl=True),
        ),
    )
    with pytest.raises(ValueError, match="d=256"):
        engine.write_stage_rules(
            nv_frozen, AcceleratorTarget("cuda", "sm120"), bad_rules, dest_override=dest
        )
    assert dest.read_text(encoding="utf-8") == before

    # Valid update on sm121 keeps inherits="sm120" and records sm121-only provenance.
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

    # Re-writing identical rules + provenance is idempotent.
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
    compiled_spilling = SimpleNamespace(
        metadata=SimpleNamespace(global_scratch_size=0),
        n_spills=0,
        asm={"amdgcn": "vgpr_spill_count: 4\nsgpr_spill_count: 0\n"},
    )
    fake = _FakeKernel({"clean": compiled_clean, "spilling": compiled_spilling})

    s1 = engine.triton_spills(fake, lambda: fake.run("spilling"))
    s2 = engine.triton_spills(fake, lambda: fake.run("spilling"))
    assert s1 == s2 == 4

    worst = engine.triton_spills(
        fake,
        [lambda: fake.run("clean"), lambda: fake.run("spilling")],
    )
    assert worst == 4

    with pytest.raises(RuntimeError, match="did not launch"):
        engine.triton_spills(fake, lambda: None)

    with pytest.raises(ValueError, match="at least one probe"):
        engine.triton_spills(fake, [])


def test_tune_stage_grid_tracks_rejections_clones_refs_and_memoizes_spills(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify screening catches expected skips, checks all runners, clones refs, and memoizes."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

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
    c_bad_inplace = _SampleCfg(bm=32, warps=2)
    c_bad_second = _SampleCfg(bm=64, warps=4)
    c_spilling = _SampleCfg(bm=128, warps=8)
    c_unsup = _SampleCfg(bm=99, warps=2)

    spec = engine.StageSpec(
        name="synthetic",
        shapes=[(128, 16)],
        candidates=lambda _s: [c_prod, c_bad_inplace, c_bad_second, c_spilling, c_unsup],
        bind=lambda _s: [_inplace_runner, _second_runner],
        production_cfg=lambda _s: c_prod,
        spills=lambda _s, c: 8 if c == c_spilling else 0,
    )
    report = engine.tune_stage_grid(
        spec, engine.TournamentConfig(require_zero_spill=True), bench_fn=_fake_bench
    )
    res = report.results[0]
    assert res.winner == c_prod
    assert dict(res.rejected) == {"parity": 2, "spill": 1, "unsupported": 1}
    assert "rej=parity:2,spill:1,unsupported:1" in engine.format_report(report)

    json_path = tmp_path / "run.json"
    engine.write_json_run(
        json_path,
        target=AcceleratorTarget("cuda", "sm120"),
        gpu_name="Fake GPU",
        opts=engine.TournamentConfig(require_zero_spill=True),
        stages=[engine.report_to_dict(report, stage_id="synthetic.stage", rules=[c_prod])],
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["environment"]["architecture"] == "sm120"
    assert payload["stages"][0]["results"][0]["rejected"]["parity"] == 2
    assert payload["stages"][0]["rules"] == [{"bm": 16, "warps": 2}]

    broken_spec = engine.StageSpec(
        name="broken_probe",
        shapes=[(128, 16)],
        candidates=lambda _s: [c_prod],
        bind=lambda _s: lambda _c: torch.zeros(1),
        spills=lambda _s, _c: (_ for _ in ()).throw(RuntimeError("Spill probe did not launch")),
    )
    with pytest.raises(RuntimeError, match="did not launch"):
        engine.tune_stage_grid(broken_spec, bench_fn=_fake_bench)

    spill_calls: list[tuple[int, _SampleCfg]] = []

    def _counting_spills(shape: tuple[int, int], cfg: _SampleCfg) -> int:
        spill_calls.append((shape[0], cfg))
        return 0

    memo_spec = engine.StageSpec(
        name="memo",
        shapes=[(128, 8), (128, 16), (128, 64), (256, 8), (256, 64)],
        candidates=lambda _s: [c_prod],
        bind=lambda _s: lambda _c: torch.zeros(1),
        spills=_counting_spills,
        spill_key=lambda s, c: (s[0], c),
    )
    engine.tune_stage_grid(memo_spec, bench_fn=_fake_bench)
    assert spill_calls == [(128, c_prod), (256, c_prod)]


def test_autotune_registry_discovers_and_filters_stages() -> None:
    """Verify @register_stage auto-discovery, backend filtering, and writable metadata."""
    hip_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("hip", "gfx1201"))
    cuda_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("cuda", "sm120"))
    assert [s.stage_id for s in hip_stages] == [
        "trellis_kv.frozen",
        "trellis_kv.tail",
        "trellis_kv.sparse_union",
    ]
    assert [s.stage_id for s in cuda_stages] == [
        "trellis_kv.frozen",
        "trellis_kv.tail",
    ]
    assert [s.is_writable for s in hip_stages] == [True, True, False]
    assert [s.is_writable for s in cuda_stages] == [True, True]

    for stage in (*hip_stages[:2], *cuda_stages):
        assert stage.tuning is not None
        assert stage.tuning.TUNING_DATA_PATH.is_file()

    with pytest.raises(ValueError, match="Unknown selector"):
        engine.select_stages(["nonexistent_op"], target=AcceleratorTarget("hip", "gfx1201"))

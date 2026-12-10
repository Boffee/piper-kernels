"""CPU unit tests for the reusable offline autotuner engine (scripts/autotune/engine.py)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from scripts.autotune import engine

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NVIDIA_TUNING_DIR = (
    _REPO_ROOT / "src" / "piper_kernels" / "attention" / "_trellis_kv" / "_nvidia" / "tuning"
)


@dataclass(frozen=True, slots=True)
class _SampleCfg:
    bm: int
    warps: int
    pdl: bool = False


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
    assert engine.format_dm_rules(report) == [
        "Rule(d=128, max_m=8, cfg=_SampleCfg(bm=16, warps=2))",
        "Rule(d=128, max_m=64, cfg=_SampleCfg(bm=64, warps=4))",
        "Rule(d=128, cfg=_SampleCfg(bm=128, warps=8))",
        "Rule(d=256, max_m=8, cfg=_SampleCfg(bm=16, warps=2))",
        "Rule(d=256, cfg=_SampleCfg(bm=128, warps=8))",
    ]


def test_update_python_tuple_syncs_common_imports(tmp_path: Path) -> None:
    """Verify AST tuple writes auto-add newly-used ._common classes and prune unused ones."""
    shutil.copy(_NVIDIA_TUNING_DIR / "_common.py", tmp_path / "_common.py")
    sm120 = tmp_path / "sm120.py"
    shutil.copy(_NVIDIA_TUNING_DIR / "sm120.py", sm120)

    decode_rule = (
        "Rule(d=128, max_m=16, "
        "cfg=DecodeM0Config(bm=16, warps=2, tile=64, ctas=6, maxnreg=168, pdl=True))"
    )
    mixed_rules = [
        decode_rule,
        "Rule(d=128, max_m=64, cfg=PrefillM1Config(bm=64, warps=4, tile=64, ctas=2, maxnreg=128))",
        "Rule(d=128, cfg=PrefillM1WSConfig(bm=128, warps=8, tile=64, ctas=1))",
    ]
    assert engine.update_python_tuple(sm120, "FROZEN_RULES", mixed_rules, format_with_ruff=False)
    mixed_text = sm120.read_text(encoding="utf-8")
    assert "    PrefillM1Config,\n" in mixed_text
    assert "    PrefillM1WSConfig,\n" in mixed_text
    # Re-writing identical rules is idempotent.
    assert not engine.update_python_tuple(
        sm120, "FROZEN_RULES", mixed_rules, format_with_ruff=False
    )

    # Replacing all PrefillM1WSConfig entries prunes the now-unused import.
    sync_only_rules = [
        decode_rule,
        "Rule(d=128, cfg=PrefillM1Config(bm=128, warps=8, tile=64, ctas=1))",
    ]
    assert engine.update_python_tuple(
        sm120, "FROZEN_RULES", sync_only_rules, format_with_ruff=False
    )
    sync_text = sm120.read_text(encoding="utf-8")
    assert "    PrefillM1Config,\n" in sync_text
    assert "PrefillM1WSConfig" not in sync_text

    # Unknown config classes fail loudly BEFORE touching the destination file.
    before_bad = sm120.read_text(encoding="utf-8")
    with pytest.raises(NameError, match="DoesNotExistConfig"):
        engine.update_python_tuple(
            sm120,
            "FROZEN_RULES",
            ["Rule(d=128, cfg=DoesNotExistConfig(bm=64))"],
            format_with_ruff=False,
        )
    assert sm120.read_text(encoding="utf-8") == before_bad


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

    # Repeated cached hits return identical non-zero spill counts.
    s1 = engine.triton_spills(fake, lambda: fake.run("spilling"))
    s2 = engine.triton_spills(fake, lambda: fake.run("spilling"))
    assert s1 == s2 == 4

    # Multi-probe takes worst-case max across regimes.
    worst = engine.triton_spills(
        fake,
        [lambda: fake.run("clean"), lambda: fake.run("spilling")],
    )
    assert worst == 4

    # Probe that fails to launch target kernel raises loudly instead of returning 0.
    with pytest.raises(RuntimeError, match="did not launch"):
        engine.triton_spills(fake, lambda: None)

    with pytest.raises(ValueError, match="at least one probe"):
        engine.triton_spills(fake, [])


def test_autotune_registry_discovers_and_filters_stages() -> None:
    """Verify @register_stage auto-discovery filters cleanly by accelerator backend."""
    hip_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("hip", "gfx1201"))
    cuda_stages = engine.select_stages(["trellis_kv"], target=AcceleratorTarget("cuda", "sm120"))
    assert [s.stage_id for s in hip_stages] == [
        "trellis_kv.frozen",
        "trellis_kv.tail",
        "trellis_kv.sparse_union",
    ]
    assert [s.stage_id for s in cuda_stages] == ["trellis_kv.frozen"]

    with pytest.raises(ValueError, match="Unknown selector"):
        engine.select_stages(["nonexistent_op"], target=AcceleratorTarget("hip", "gfx1201"))

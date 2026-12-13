"""CPU and GPU tests for Sparse Piper Model C autotuning stages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, sparse_piper_native_available

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.attention._sparse_piper import contracts
from scripts.autotune import engine
from scripts.autotune.sparse_piper import _harness as sp_harness
from scripts.autotune.sparse_piper import amd as amd_stages
from scripts.autotune.sparse_piper import nvidia as nv_stages


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def test_sparse_piper_stage_selection_coverage_and_describe() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    assert [s.stage_id for s in engine.select_stages(["sparse_piper"], target=sm120)] == [
        "sparse_piper.minmax_score",
        "sparse_piper.attention",
        "sparse_piper.prep",
    ]
    assert [s.stage_id for s in engine.select_stages(["sparse_piper"], target=gfx1201)] == [
        "sparse_piper.minmax_score",
        "sparse_piper.attention",
    ]

    cov = [row for row in engine.stage_coverage_summary() if "_sparse_piper/" in row[0]]
    assert cov == [
        ("attention/_sparse_piper/_amd", "minmax_score", "writable"),
        ("attention/_sparse_piper/_amd", "attention", "writable"),
        ("attention/_sparse_piper/_nvidia", "minmax_score", "writable"),
        ("attention/_sparse_piper/_nvidia", "attention", "writable"),
        ("attention/_sparse_piper/_nvidia", "prep", "writable"),
    ]

    for stage_defn, tgt, cov_token in (
        (nv_stages.MINMAX_SCORE, sm120, "4/4"),
        (nv_stages.MINMAX_SCORE, sm89, "4/4"),
        (nv_stages.ATTENTION, sm120, "7/7"),
        (nv_stages.ATTENTION, sm89, "2/2"),
        (nv_stages.PREP, sm120, "1/1"),
        (nv_stages.PREP, sm89, "1/1"),
        (amd_stages.MINMAX_SCORE, gfx1201, "5/5"),
        (amd_stages.ATTENTION, gfx1201, "2/2"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert f"Production coverage: {cov_token}" in desc


def test_sparse_piper_stages_write_roundtrip_to_temp_json(tmp_path: Path) -> None:
    for stage_defn, backend_name, archs in (
        (nv_stages.MINMAX_SCORE, "cuda", SUPPORTED_NVIDIA_ARCHITECTURES),
        (nv_stages.ATTENTION, "cuda", SUPPORTED_NVIDIA_ARCHITECTURES),
        (nv_stages.PREP, "cuda", SUPPORTED_NVIDIA_ARCHITECTURES),
        (amd_stages.MINMAX_SCORE, "hip", SUPPORTED_AMD_ARCHITECTURES),
        (amd_stages.ATTENTION, "hip", SUPPORTED_AMD_ARCHITECTURES),
    ):
        assert stage_defn.tuning is not None
        assert stage_defn.prod_cfg is not None
        src_json: Path = stage_defn.tuning.TUNING_DATA_PATH
        for arch_name in archs:
            target = AcceleratorTarget(backend_name, arch_name)
            base_table = stage_defn.tuning.ARCH_TUNINGS[arch_name]
            shapes = stage_defn.resolve_shapes(target)
            results = tuple(
                engine.ShapeResult(
                    s,
                    stage_defn.prod_cfg(base_table, s),
                    1.0,
                    0,
                    stage_defn.prod_cfg(base_table, s),
                    1.0,
                    1,
                )
                for s in shapes
            )
            patch = engine.build_stage_patch(
                stage_defn, engine.StageReport(stage_defn.stage_id, results, 0.0, 0.0, 0.0)
            )
            dest = tmp_path / f"{backend_name}_{arch_name}_{stage_defn.stage_name}.json"
            dest.write_text(src_json.read_text(encoding="utf-8"), encoding="utf-8")
            written_path, _changed = engine.write_stage_patch(
                stage_defn,
                target,
                patch,
                provenance={"source": "test"},
                dest_override=dest,
            )
            assert written_path == dest


def test_sparse_piper_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = torch.device("cpu")

    for target, stage_defn in (
        (AcceleratorTarget("cuda", "sm120"), nv_stages.MINMAX_SCORE),
        (AcceleratorTarget("cuda", "sm89"), nv_stages.MINMAX_SCORE),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages.MINMAX_SCORE),
    ):
        captured: list[Any] = []

        def _capture_score(
            query_summary: torch.Tensor,
            _k0: torch.Tensor,
            _k1: torch.Tensor,
            _mode: int,
            *,
            score_scale: float | None = None,
            backend: Any,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured,
        ) -> torch.Tensor:
            del score_scale
            plan = backend.plan_minmax_score(
                _t, contracts.MinmaxScoreInputs(query_blocks=int(query_summary.shape[2]))
            )
            _out.append(plan)
            return torch.empty((1, 1, 1, 1), dtype=torch.float32)

        monkeypatch.setattr(sp_harness, "routing_scores", _capture_score)
        shape = stage_defn.resolve_shapes(target)[0]
        cands = _all_stage_candidates(stage_defn, target, shape)
        runner = stage_defn.prepare(cpu, target).runners(shape)
        assert callable(runner)
        sigs: dict[Any, Any] = {}
        for cand in cands:
            captured.clear()
            runner(cand)
            sigs[cand] = tuple(captured)
        assert len(set(sigs.values())) == len(cands), (target.architecture, stage_defn.stage_id)

    for target, stage_defn in (
        (AcceleratorTarget("cuda", "sm89"), nv_stages.ATTENTION),
        (AcceleratorTarget("cuda", "sm120"), nv_stages.ATTENTION),
        (AcceleratorTarget("cuda", "sm120"), nv_stages.PREP),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages.ATTENTION),
    ):
        captured_attn: list[Any] = []

        def _capture_attn(
            query: torch.Tensor,
            _key: torch.Tensor,
            _value: torch.Tensor,
            _layout: Any,
            *,
            sparse_key_blocks: int,
            backend: Any,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured_attn,
            **_kwargs: Any,
        ) -> torch.Tensor:
            seq = int(query.shape[1])
            d = int(query.shape[-1])
            prep = backend.plan_prep(_t, contracts.PrepInputs(d, seq, contracts.MINMAX_ROUTING))
            plan = backend.plan_attention(
                _t,
                contracts.AttentionInputs(
                    head_dim=d,
                    query_rows=seq,
                    key_rows=seq,
                    skip_dense_routing=prep.skip_dense_routing,
                    has_coarse_residual=False,
                    selected_key_rows=sparse_key_blocks * 64,
                ),
            )
            _out.append((prep, plan))
            return torch.empty_like(query)

        monkeypatch.setattr(sp_harness, "run_sparse_piper_attention", _capture_attn)
        monkeypatch.setattr(
            sp_harness, "compute_reference_attention", lambda fix: torch.zeros_like(fix.query)
        )
        monkeypatch.setattr(sp_harness, "attention_output_parity", lambda _r, _o: True)

        for shape in stage_defn.resolve_shapes(target):
            cands = _all_stage_candidates(stage_defn, target, shape)
            runners = stage_defn.prepare(cpu, target).runners(shape)
            assert not callable(runners)
            sigs = {}
            for cand in cands:
                captured_attn.clear()
                for runner in runners:
                    runner(cand)
                sigs[cand] = tuple(captured_attn)
            assert len(set(sigs.values())) == len(cands), (
                target.architecture,
                stage_defn.stage_id,
                shape,
            )


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU",
)
def test_sparse_piper_autotune_live_gpu_harness_and_spill_probes() -> None:
    dev = torch.device("cuda", 0)
    target = AcceleratorTarget.from_device(dev)
    stages = engine.select_stages(["sparse_piper"], target=target)
    assert stages
    for stage_defn in stages:
        assert stage_defn.tuning is not None
        assert stage_defn.prod_cfg is not None
        base_table = stage_defn.tuning.resolve_arch_tuning(target)
        assert base_table is not None
        shape = stage_defn.resolve_shapes(target)[0]
        prod = stage_defn.prod_cfg(base_table, shape)
        harness = stage_defn.prepare(dev, target)
        raw_runners = harness.runners(shape)
        runners = (raw_runners,) if callable(raw_runners) else tuple(raw_runners)
        assert runners
        outs = [runner(prod) for runner in runners]
        assert harness.check is not None
        for out in outs:
            assert harness.check(out, out)
        assert harness.spills is not None
        spill_bytes = harness.spills(shape, prod)
        assert isinstance(spill_bytes, int)
        assert spill_bytes >= 0
        if rdna4_available() and stage_defn.stage_id == "sparse_piper.attention":
            assert spill_bytes == 0

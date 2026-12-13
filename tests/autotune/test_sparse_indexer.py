"""CPU tests for ``sparse_indexer`` Model C autotuning stages and candidate distinguishability."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer.contracts import (
    SparseIndexerRadixInputs,
    SparseIndexerScoreInputs,
)
from scripts.autotune import engine
from scripts.autotune.sparse_indexer import _harness as indexer_harness
from scripts.autotune.sparse_indexer import amd as amd_stages
from scripts.autotune.sparse_indexer import nvidia as nv_stages

_MAX_SCORE_WORKSPACE_BYTES = 64 * 1024 * 1024

_NV_ARCH_SMS: tuple[tuple[str, int], ...] = (
    ("sm80", 108),
    ("sm86", 80),
    ("sm89", 128),
    ("sm120", 170),
    ("sm121", 48),
)
_AMD_ARCH_WGPS: tuple[tuple[str, int], ...] = (
    ("gfx1200", 28),
    ("gfx1201", 32),
)


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def test_sparse_indexer_stage_selection_describe_and_coverage() -> None:
    """Verify sparse_indexer stage selection, --describe output, and 5/5 writable coverage."""
    for arch, _ in _NV_ARCH_SMS:
        target = AcceleratorTarget("cuda", arch)
        assert [s.stage_id for s in engine.select_stages(["sparse_indexer"], target=target)] == [
            "sparse_indexer.score",
            "sparse_indexer.radix",
            "sparse_indexer.use_pdl",
        ]

    for arch, _ in _AMD_ARCH_WGPS:
        target = AcceleratorTarget("hip", arch)
        assert [s.stage_id for s in engine.select_stages(["sparse_indexer"], target=target)] == [
            "sparse_indexer.score",
            "sparse_indexer.radix",
        ]

    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    for stage_defn, tgt, token in (
        (nv_stages.SCORE, sm120, "NvidiaScoreConfig"),
        (nv_stages.RADIX, sm120, "NvidiaRadixConfig"),
        (nv_stages.USE_PDL, sm120, "2 coarse / 2 total"),
        (nv_stages.USE_PDL, sm89, "1 coarse / 1 total"),
        (amd_stages.SCORE, gfx1200, "AmdScoreConfig"),
        (amd_stages.SCORE, gfx1201, "AmdScoreConfig"),
        (amd_stages.RADIX, gfx1200, "AmdRadixConfig"),
        (amd_stages.RADIX, gfx1201, "AmdRadixConfig"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert "Production coverage: 1/1" in desc

    for stage_defn in (
        nv_stages.SCORE,
        nv_stages.RADIX,
        nv_stages.USE_PDL,
        amd_stages.SCORE,
        amd_stages.RADIX,
    ):
        engine.validate_stage_space(stage_defn)

    cov = [row for row in engine.stage_coverage_summary() if "attention/_sparse_indexer/" in row[0]]
    assert cov == [
        ("attention/_sparse_indexer/_amd", "score", "writable"),
        ("attention/_sparse_indexer/_amd", "radix", "writable"),
        ("attention/_sparse_indexer/_nvidia", "use_pdl", "writable"),
        ("attention/_sparse_indexer/_nvidia", "score", "writable"),
        ("attention/_sparse_indexer/_nvidia", "radix", "writable"),
    ]


def test_sparse_indexer_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every sparse_indexer autotune stage distinguishes all candidates on all 7 GPUs."""
    cpu = torch.device("cpu")
    nv_all = (nv_stages.SCORE, nv_stages.RADIX, nv_stages.USE_PDL)
    amd_all = (amd_stages.SCORE, amd_stages.RADIX)
    targets: tuple[
        tuple[AcceleratorTarget, int, tuple[engine.StageDefinition[Any, Any], ...]], ...
    ] = (
        *((AcceleratorTarget("cuda", arch), sms, nv_all) for arch, sms in _NV_ARCH_SMS),
        *((AcceleratorTarget("hip", arch), wgps, amd_all) for arch, wgps in _AMD_ARCH_WGPS),
    )

    for target, num_sms, stages in targets:
        captured: list[Any] = []

        def _capture_dispatch(
            query: torch.Tensor,
            key: torch.Tensor,
            top_k: int,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = num_sms,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            batch, seq_q, h_idx, d_idx = (int(x) for x in query.shape)
            k_blocks = int(key.shape[1])
            max_rows = max(batch, (_MAX_SCORE_WORKSPACE_BYTES // 4) // k_blocks)
            q_chunk_cap = max(1, max_rows // batch)
            q_chunk_size = min(seq_q, q_chunk_cap)
            is_int8_keys = key.dtype is torch.int8
            is_fp32_score = not is_int8_keys and query.dtype is torch.float32
            score_plan = backend.plan_score(
                _t,
                SparseIndexerScoreInputs(
                    q_chunk=q_chunk_size,
                    k_blocks=k_blocks,
                    h_idx=h_idx,
                    d_idx=d_idx,
                    is_int8=is_int8_keys,
                    is_fp32=is_fp32_score,
                ),
            )
            if q_chunk_size > score_plan.block_q:
                q_chunk_size = (q_chunk_size // score_plan.block_q) * score_plan.block_q
            radix_plan = backend.plan_radix(
                _t,
                SparseIndexerRadixInputs(
                    max_chunk_rows=batch * q_chunk_size,
                    k_blocks=k_blocks,
                    top_k=top_k,
                    q_chunk=q_chunk_size,
                ),
                num_sms=_sms,
            )
            _out.append((score_plan, radix_plan))
            empty_i32 = torch.empty((1,), dtype=torch.int32)
            return empty_i32, empty_i32, empty_i32, empty_i32

        monkeypatch.setattr(indexer_harness, "sparse_indexer_topk_dispatch", _capture_dispatch)

        for stage_defn in stages:
            shape = stage_defn.shapes[0]
            all_cands = _all_stage_candidates(stage_defn, target, shape)
            if stage_defn is nv_stages.SCORE:
                assert len(all_cands) == 96
            elif stage_defn is nv_stages.RADIX:
                assert len(all_cands) == 576
            elif stage_defn is nv_stages.USE_PDL:
                assert len(all_cands) == (2 if target.supports_pdl else 1)
            elif stage_defn is amd_stages.SCORE:
                assert len(all_cands) == 64
            elif stage_defn is amd_stages.RADIX:
                assert len(all_cands) == 320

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


def test_sparse_indexer_stage_spill_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NVIDIA PDL conditional zero_hist spill probe and AMD SGPR spill flag wiring."""
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    empty_i32 = torch.empty((1,), dtype=torch.int32)

    probed: list[tuple[str, bool, int]] = []

    def _noop_dispatch(
        *_args: Any, **_kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return empty_i32, empty_i32, empty_i32, empty_i32

    def _capture_spills(kernel: object, probes: Any, *, include_amd_sgpr: bool = False) -> int:
        probe_list = list(probes)
        for probe in probe_list:
            probe()
        probed.append((getattr(kernel, "__name__", str(kernel)), include_amd_sgpr, len(probe_list)))
        return 0

    monkeypatch.setattr(indexer_harness, "sparse_indexer_topk_dispatch", _noop_dispatch)
    monkeypatch.setattr(indexer_harness, "triton_spills", _capture_spills)

    pdl_harness = nv_stages.USE_PDL.prepare(cpu, sm120)
    assert pdl_harness.spills is not None
    probed.clear()
    assert pdl_harness.spills("use_pdl", False) == 0
    assert all(not sgpr for _, sgpr, _ in probed)
    assert "sparse_indexer_zero_hist_kernel" not in [name for name, _, _ in probed]

    probed.clear()
    assert pdl_harness.spills("use_pdl", True) == 0
    assert all(not sgpr for _, sgpr, _ in probed)
    assert "sparse_indexer_zero_hist_kernel" in [name for name, _, _ in probed]

    amd_prod = amd_stages.amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_score_harness = amd_stages.SCORE.prepare(cpu, gfx1201)
    assert amd_score_harness.spills is not None
    probed.clear()
    assert amd_score_harness.spills("score", amd_prod.score) == 0
    assert probed == [("sparse_indexer_score_kernel", True, 3)]

    amd_radix_harness = amd_stages.RADIX.prepare(cpu, gfx1201)
    assert amd_radix_harness.spills is not None
    probed.clear()
    assert amd_radix_harness.spills("radix", amd_prod.radix) == 0
    assert all(sgpr for _, sgpr, _ in probed)
    assert [name for name, _, _ in probed] == [
        "sparse_indexer_radix_1cta_kernel",
        "sparse_indexer_score_hist_kernel",
        "sparse_indexer_radix_hist_kernel",
        "sparse_indexer_radix_filter_kernel",
        "sparse_indexer_radix_finalize_kernel",
    ]

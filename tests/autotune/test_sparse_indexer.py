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

from ._helpers import assert_stage_distinguishes_all_candidates, make_fake_triton_spills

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


def test_sparse_indexer_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every sparse_indexer autotune stage distinguishes all candidates on all 7 GPUs."""
    cpu = torch.device("cpu")
    meta = torch.device("meta")

    def _meta_indexer_fixture(
        _dev: torch.device,
        spec: indexer_harness.SparseIndexerWorkloadSpec,
        *,
        seed: int,
    ) -> indexer_harness.SparseIndexerFixture:
        del seed
        q_dtype = torch.float32 if spec.is_fp32 else torch.bfloat16
        k_dtype = torch.int8 if spec.is_int8 else q_dtype
        return indexer_harness.SparseIndexerFixture(
            query=torch.empty(
                (spec.batch, spec.seq_q, spec.h_idx, spec.d_idx), dtype=q_dtype, device=meta
            ),
            key=torch.empty((spec.batch, spec.k_blocks, spec.d_idx), dtype=k_dtype, device=meta),
            key_scales=(
                torch.empty((spec.batch, spec.k_blocks), dtype=torch.float32, device=meta)
                if spec.is_int8
                else None
            ),
            head_weights=(
                torch.empty((spec.batch, spec.seq_q, spec.h_idx), dtype=torch.float32, device=meta)
                if spec.has_weights
                else None
            ),
            top_k=spec.top_k,
            block_tokens=spec.block_tokens,
            scale=float(spec.d_idx) ** -0.5,
            query_offset_scalar=spec.k_blocks * spec.block_tokens,
        )

    monkeypatch.setattr(indexer_harness, "make_sparse_indexer_fixture", _meta_indexer_fixture)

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

        expected_counts = {
            id(nv_stages.SCORE): 96,
            id(nv_stages.RADIX): 576,
            id(nv_stages.USE_PDL): 2 if target.supports_pdl else 1,
            id(amd_stages.SCORE): 64,
            id(amd_stages.RADIX): 80,
        }
        for stage_defn in stages:
            assert_stage_distinguishes_all_candidates(
                stage_defn,
                target,
                captured,
                device=cpu,
                expected_count=expected_counts[id(stage_defn)],
            )


def test_sparse_indexer_stage_spill_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NVIDIA PDL and AMD score/radix spill probes run expected workloads & SGPR flags."""
    cpu = torch.device("cpu")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    empty_i32 = torch.empty((1,), dtype=torch.int32)

    probed: list[tuple[str, bool, int]] = []
    dispatched_shapes: list[tuple[int, int, int, bool, int, int]] = []
    active_target: list[AcceleratorTarget] = [sm120]

    def _capture_dispatch(
        query: torch.Tensor,
        key: torch.Tensor,
        top_k: int,
        *,
        backend: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target = active_target[0]
        seq_q = int(query.shape[1])
        k_blocks = int(key.shape[1])
        radix_plan = backend.plan_radix(
            target,
            SparseIndexerRadixInputs(
                max_chunk_rows=seq_q,
                k_blocks=k_blocks,
                top_k=top_k,
                q_chunk=seq_q,
            ),
            num_sms=170 if not target.is_amd_hip else 32,
        )
        dispatched_shapes.append(
            (
                seq_q,
                k_blocks,
                top_k,
                bool(radix_plan.use_pdl),
                radix_plan.finalize_reg_cap,
                radix_plan.finalize_warps,
            )
        )
        return empty_i32, empty_i32, empty_i32, empty_i32

    monkeypatch.setattr(indexer_harness, "sparse_indexer_topk_dispatch", _capture_dispatch)
    monkeypatch.setattr(engine, "triton_spills", make_fake_triton_spills(log=probed))

    pdl_harness = nv_stages.USE_PDL.prepare(cpu, sm120)
    assert pdl_harness.spills is not None
    probed.clear()
    dispatched_shapes.clear()
    assert pdl_harness.spills("use_pdl", False) == 0
    assert probed == [("None", False, 2)]
    assert [(s, k, p) for s, k, _, p, _, _ in dispatched_shapes] == [
        (1, 32768, False),
        (4, 8192, False),
    ]

    probed.clear()
    dispatched_shapes.clear()
    assert pdl_harness.spills("use_pdl", True) == 0
    assert probed == [("None", False, 2)]
    assert [(s, k, p) for s, k, _, p, _, _ in dispatched_shapes] == [
        (1, 32768, True),
        (4, 8192, True),
    ]

    active_target[0] = gfx1201
    amd_prod = amd_stages.amd_tuning.ARCH_TUNINGS["gfx1201"]
    amd_score_harness = amd_stages.SCORE.prepare(cpu, gfx1201)
    assert amd_score_harness.spills is not None
    probed.clear()
    assert amd_score_harness.spills("score", amd_prod.score) == 0
    assert probed == [("None", True, 4)]

    amd_radix_harness = amd_stages.RADIX.prepare(cpu, gfx1201)
    assert amd_radix_harness.spills is not None
    probed.clear()
    dispatched_shapes.clear()
    assert amd_radix_harness.spills("radix", amd_prod.radix) == 0
    assert probed == [("None", True, 4)]
    assert (1, 131072, 2048, False, 4096, 16) in dispatched_shapes
    assert (64, 131072, 2048, False, 4096, 16) in dispatched_shapes

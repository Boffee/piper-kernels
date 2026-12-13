"""CPU unit tests for Model C recurrent autotuning stages, coverage, and candidate harnesses."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.ops._recurrent.contracts import (
    CONV1D_STEP_MAX_SEQ_LEN,
    GDN_CHUNK_MAX_DK,
    GDN_CHUNK_MIN_SEQ_LEN,
    CausalConv1dInputs,
    GdnChunkInputs,
    GdnDtypeKey,
    GdnRecurrentInputs,
)
from scripts.autotune import engine
from scripts.autotune.recurrent import _harness as recurrent_harness
from scripts.autotune.recurrent import amd as amd_recurrent_stages
from scripts.autotune.recurrent import nvidia as nv_recurrent_stages


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _dtype_key(dtype: torch.dtype) -> GdnDtypeKey:
    if dtype is torch.float16:
        return "float16"
    if dtype is torch.bfloat16:
        return "bfloat16"
    if dtype is torch.float32:
        return "float32"
    raise AssertionError(f"Unexpected dtype {dtype}")


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def test_recurrent_stage_selection_describe_and_coverage() -> None:
    """Verify recurrent stage registration, selection, --describe output, and 6/6 coverage."""
    expected_ids = ["recurrent.conv1d", "recurrent.gdn_recurrent", "recurrent.gdn_chunk"]
    for arch in SUPPORTED_NVIDIA_ARCHITECTURES:
        target = AcceleratorTarget("cuda", arch)
        assert [s.stage_id for s in engine.select_stages(["recurrent"], target=target)] == (
            expected_ids
        )
    for arch in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget("hip", arch)
        assert [s.stage_id for s in engine.select_stages(["recurrent"], target=target)] == (
            expected_ids
        )

    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    for stage_defn, target, token in (
        (nv_recurrent_stages.CONV1D, sm120, "Conv1dConfig"),
        (nv_recurrent_stages.GDN_RECURRENT, sm120, "NvidiaGdnRecurrentConfig[bk128_narrow]"),
        (nv_recurrent_stages.GDN_RECURRENT, sm89, "NvidiaGdnRecurrentConfig[bk128_wide]"),
        (nv_recurrent_stages.GDN_CHUNK, sm120, "GdnChunkConfig[16bit]"),
        (amd_recurrent_stages.CONV1D, gfx1201, "Conv1dConfig"),
        (amd_recurrent_stages.GDN_RECURRENT, gfx1201, "AmdGdnRecurrentConfig[bk128]"),
        (amd_recurrent_stages.GDN_CHUNK, gfx1201, "GdnChunkConfig[rdna4_16bit]"),
    ):
        shapes = stage_defn.shapes(target) if callable(stage_defn.shapes) else stage_defn.shapes
        desc = engine.describe_stage_space(stage_defn, target)
        assert token in desc
        assert f"Production coverage: {len(shapes)}/{len(shapes)} shapes inside declared space" in (
            desc
        )

    cov = engine.stage_coverage_summary()
    recurrent_cov = [row for row in cov if "ops/_recurrent/" in row[0]]
    assert len(recurrent_cov) == 6
    assert all(status == "writable" for _mod, _stage, status in recurrent_cov)
    assert set(recurrent_cov) == {
        ("ops/_recurrent/_amd", "conv1d", "writable"),
        ("ops/_recurrent/_amd", "gdn_recurrent", "writable"),
        ("ops/_recurrent/_amd", "gdn_chunk", "writable"),
        ("ops/_recurrent/_nvidia", "conv1d", "writable"),
        ("ops/_recurrent/_nvidia", "gdn_recurrent", "writable"),
        ("ops/_recurrent/_nvidia", "gdn_chunk", "writable"),
    }


def test_recurrent_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every recurrent autotune stage distinguishes all active candidates on all 7 GPUs."""
    cpu = torch.device("cpu")
    targets = (
        *[
            (AcceleratorTarget("cuda", arch), nv_recurrent_stages)
            for arch in SUPPORTED_NVIDIA_ARCHITECTURES
        ],
        *[
            (AcceleratorTarget("hip", arch), amd_recurrent_stages)
            for arch in SUPPORTED_AMD_ARCHITECTURES
        ],
    )

    for target, mod in targets:
        captured: list[Any] = []

        def _capture_conv1d(
            x: torch.Tensor,
            _weight_2d: torch.Tensor,
            _bias: torch.Tensor | None,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> torch.Tensor:
            seq_len = int(x.shape[1])
            channels = int(x.shape[2])
            plan = backend.plan_conv1d(_t, CausalConv1dInputs(channels=channels, seq_len=seq_len))
            if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
                _out.append(("step", plan.block_c, plan.step_warps))
            else:
                _out.append(("prefill", plan.block_c, plan.prefill_block_t, plan.prefill_warps))
            return torch.empty_like(x)

        def _capture_gdn(
            query: torch.Tensor,
            _key: torch.Tensor,
            value: torch.Tensor,
            _g: torch.Tensor | None,
            _beta: torch.Tensor,
            *,
            norm_weight: torch.Tensor | None = None,
            norm_eps: float | None = None,
            norm_gate: torch.Tensor | None = None,
            state: torch.Tensor | None = None,
            pending_len: torch.Tensor | None = None,
            commit: bool = True,
            backend: Any,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> torch.Tensor:
            batch, seq_len, _h_k, d_k = (int(dim) for dim in query.shape)
            h_v = int(value.shape[2])
            d_v = int(value.shape[3])
            block_k = max(16, _next_pow2(d_k))
            if seq_len >= GDN_CHUNK_MIN_SEQ_LEN and d_k <= GDN_CHUNK_MAX_DK and pending_len is None:
                chunk_plan = backend.plan_gdn_chunk(
                    _t,
                    GdnChunkInputs(dtype=_dtype_key(query.dtype), block_k=block_k, d_v=d_v),
                )
                _out.append(("chunk", chunk_plan))
            else:
                has_rms_norm = (
                    norm_weight is not None or norm_eps is not None or norm_gate is not None
                )
                has_state = state is not None and state.shape[0] > 0
                state_contiguous = (not has_state) or (
                    state is not None
                    and state.stride(-1) == 1
                    and state.stride(-2) % 16 == 0
                    and state.stride(1) % 16 == 0
                    and state.stride(0) % 16 == 0
                    and state.data_ptr() % 16 == 0
                    and d_v % 16 == 0
                )
                rec_plan = backend.plan_gdn_recurrent(
                    _t,
                    GdnRecurrentInputs(
                        block_k=block_k,
                        d_v=d_v,
                        has_rms_norm=has_rms_norm,
                        seq_len=seq_len,
                        total_heads=batch * h_v,
                        commit=commit,
                        state_contiguous=state_contiguous,
                    ),
                )
                _out.append(("recurrent", rec_plan))
            return torch.empty((batch, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)

        monkeypatch.setattr(recurrent_harness, "launch_causal_conv1d", _capture_conv1d)
        monkeypatch.setattr(recurrent_harness, "launch_gated_delta_net", _capture_gdn)

        for stage_defn in (mod.CONV1D, mod.GDN_RECURRENT, mod.GDN_CHUNK):
            harness = stage_defn.prepare(cpu, target)
            shapes = stage_defn.shapes(target) if callable(stage_defn.shapes) else stage_defn.shapes
            assert shapes, (target.architecture, stage_defn.stage_id)
            for shape in shapes:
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

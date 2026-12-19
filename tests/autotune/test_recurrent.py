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
from scripts.autotune.recurrent import _harness as recurrent_harness
from scripts.autotune.recurrent import amd as amd_recurrent_stages
from scripts.autotune.recurrent import nvidia as nv_recurrent_stages

from ._helpers import assert_stage_distinguishes_all_candidates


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
            key: torch.Tensor,
            value: torch.Tensor,
            _g: torch.Tensor | None,
            _beta: torch.Tensor,
            *,
            norm: object | None = None,
            pending_len: torch.Tensor | None = None,
            backend: Any,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> torch.Tensor:
            batch, seq_len, _h_k, d_k = (int(dim) for dim in query.shape)
            n_h = int(key.shape[3]) if key.ndim == 5 else 1
            h_v = int(value.shape[2])
            d_v = int(value.shape[-1])
            block_k = max(16, _next_pow2(d_k))
            if seq_len >= GDN_CHUNK_MIN_SEQ_LEN and d_k <= GDN_CHUNK_MAX_DK and pending_len is None:
                chunk_plan = backend.plan_gdn_chunk(
                    _t,
                    GdnChunkInputs(
                        dtype=_dtype_key(query.dtype), block_k=block_k, d_v=d_v, n_h=n_h
                    ),
                )
                _out.append(("chunk", chunk_plan))
            else:
                rec_plan = backend.plan_gdn_recurrent(
                    _t,
                    GdnRecurrentInputs(
                        block_k=block_k,
                        d_v=d_v,
                        has_rms_norm=norm is not None,
                        seq_len=seq_len,
                        n_h=n_h,
                    ),
                )
                _out.append(("recurrent", rec_plan))
            return torch.empty((batch, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)

        monkeypatch.setattr(recurrent_harness, "launch_causal_conv1d", _capture_conv1d)
        monkeypatch.setattr(recurrent_harness, "launch_gated_delta_net", _capture_gdn)

        for stage_defn in (mod.CONV1D, mod.GDN_RECURRENT, mod.GDN_CHUNK):
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


def test_gdn_recurrent_unaligned_variants_respect_equal_to_1_specialization() -> None:
    """Only multi-step (max_seq_len=None) rules override seq_len to dynamic i32."""
    cfg_fused = recurrent_harness.GdnRecurrentConfig(
        block_v=32, num_warps=4, fuse_norm_split_v=True
    )
    m1_variants = recurrent_harness._gdn_recurrent_unaligned_variants(
        (128, 128, True, 1, None), cfg_fused
    )
    assert all("seq_len" not in sig for sig, _ in m1_variants)
    assert ({"state_idx_ptr": "*i32"}, {"has_state_indices": True}) in m1_variants
    assert (
        {"state_idx_ptr": "*i32"},
        {"has_state_indices": True, "use_qk_l2norm": False},
    ) in m1_variants
    assert ({}, {"has_decay_lower_bound": True, "norm_before_gate": False}) in m1_variants

    mt_variants = recurrent_harness._gdn_recurrent_unaligned_variants(
        (128, 128, True, None, 1), cfg_fused
    )
    assert ({"seq_len": "i32", "state_idx_ptr": "*i32"}, {"has_state_indices": True}) in mt_variants
    assert (
        {"seq_len": "i32", "state_idx_ptr": "*i32"},
        {"has_state_indices": True, "use_qk_l2norm": False},
    ) in mt_variants
    assert all("has_decay_lower_bound" not in const for _, const in mt_variants)

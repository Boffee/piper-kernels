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


@pytest.mark.parametrize(
    ("backend", "arch"),
    [
        *[("cuda", arch) for arch in SUPPORTED_NVIDIA_ARCHITECTURES],
        *[("hip", arch) for arch in SUPPORTED_AMD_ARCHITECTURES],
    ],
    ids=[*SUPPORTED_NVIDIA_ARCHITECTURES, *SUPPORTED_AMD_ARCHITECTURES],
)
def test_recurrent_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    arch: str,
) -> None:
    """Verify every recurrent autotune stage distinguishes all active candidates on all 7 GPUs."""
    cpu = torch.device("cpu")
    meta = torch.device("meta")
    dtype_by_key = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    def _meta_conv1d(
        _dev: torch.device,
        *,
        batch: int,
        seq_len: int,
        channels: int,
        commit: bool,
        seed: int,
    ) -> recurrent_harness.Conv1dFixture:
        del seed
        return recurrent_harness.Conv1dFixture(
            x=torch.empty((batch, seq_len, channels), dtype=torch.bfloat16, device=meta),
            weight_2d=torch.empty((channels, 4), dtype=torch.bfloat16, device=meta),
            bias=torch.empty((channels,), dtype=torch.bfloat16, device=meta),
            conv_state=torch.empty((batch, 8, channels), dtype=torch.bfloat16, device=meta),
            conv_state_pos=torch.empty((batch,), dtype=torch.int32, device=meta),
            state_indices=torch.empty((batch,), dtype=torch.int32, device=meta),
            commit=commit,
        )

    def _meta_gdn(
        _dev: torch.device,
        spec: recurrent_harness.GdnWorkloadSpec,
        *,
        seed: int,
    ) -> recurrent_harness.GdnFixture:
        del seed
        dtype = dtype_by_key[spec.dtype_key]
        nh_dim = (spec.n_h,) if spec.n_h > 1 else ()
        norm = (
            recurrent_harness.Norm.rms(
                torch.empty((spec.d_v,), dtype=dtype, device=meta),
                eps=1e-6,
                gate=torch.empty(
                    (spec.batch, spec.seq_len, spec.h_v, spec.d_v), dtype=dtype, device=meta
                ),
            )
            if spec.has_rms_norm
            else None
        )
        pending_len = (
            torch.empty((spec.batch,), dtype=torch.int32, device=meta) if spec.has_pending else None
        )
        return recurrent_harness.GdnFixture(
            query=torch.empty(
                (spec.batch, spec.seq_len, spec.h_k, spec.d_k), dtype=dtype, device=meta
            ),
            key=torch.empty(
                (spec.batch, spec.seq_len, spec.h_k, *nh_dim, spec.d_k), dtype=dtype, device=meta
            ),
            value=torch.empty(
                (spec.batch, spec.seq_len, spec.h_v, *nh_dim, spec.d_v), dtype=dtype, device=meta
            ),
            g=torch.empty((spec.batch, spec.seq_len, spec.h_v), dtype=torch.float32, device=meta),
            beta=torch.empty(
                (spec.batch, spec.seq_len, spec.h_v, *nh_dim), dtype=torch.float32, device=meta
            ),
            a_log=torch.empty((spec.h_v,), dtype=torch.float32, device=meta),
            dt_bias=torch.empty((spec.h_v,), dtype=torch.float32, device=meta),
            scale=spec.d_k**-0.5,
            state=(
                torch.empty(
                    (spec.batch, spec.h_v, spec.d_k, spec.d_v), dtype=torch.float32, device=meta
                )
                if spec.has_state
                else None
            ),
            commit=spec.commit,
            norm=norm,
            pending_len=pending_len,
            update_pending=spec.update_pending,
        )

    monkeypatch.setattr(recurrent_harness, "make_conv1d_fixture", _meta_conv1d)
    monkeypatch.setattr(recurrent_harness, "make_gdn_fixture", _meta_gdn)

    target = AcceleratorTarget(backend, arch)
    mod: Any = nv_recurrent_stages if backend == "cuda" else amd_recurrent_stages
    captured: list[Any] = []

    def _capture_conv1d(
        x: torch.Tensor,
        _weight_2d: torch.Tensor,
        _bias: torch.Tensor | None,
        *,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        seq_len = int(x.shape[1])
        channels = int(x.shape[2])
        plan = backend.plan_conv1d(target, CausalConv1dInputs(channels=channels, seq_len=seq_len))
        if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
            captured.append(("step", plan.block_c, plan.step_warps))
        else:
            captured.append(("prefill", plan.block_c, plan.prefill_block_t, plan.prefill_warps))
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
        **_kwargs: Any,
    ) -> torch.Tensor:
        batch, seq_len, _h_k, d_k = (int(dim) for dim in query.shape)
        n_h = int(key.shape[3]) if key.ndim == 5 else 1
        h_v = int(value.shape[2])
        d_v = int(value.shape[-1])
        block_k = max(16, _next_pow2(d_k))
        if seq_len >= GDN_CHUNK_MIN_SEQ_LEN and d_k <= GDN_CHUNK_MAX_DK and pending_len is None:
            chunk_plan = backend.plan_gdn_chunk(
                target,
                GdnChunkInputs(dtype=_dtype_key(query.dtype), block_k=block_k, d_v=d_v, n_h=n_h),
            )
            captured.append(("chunk", chunk_plan))
        else:
            rec_plan = backend.plan_gdn_recurrent(
                target,
                GdnRecurrentInputs(
                    block_k=block_k,
                    d_v=d_v,
                    has_rms_norm=norm is not None,
                    seq_len=seq_len,
                    n_h=n_h,
                ),
            )
            captured.append(("recurrent", rec_plan))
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

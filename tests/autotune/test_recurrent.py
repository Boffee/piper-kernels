"""CPU unit tests for V2 recurrent autotuning stages and candidate distinguishability."""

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

from ._helpers import (
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)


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
    """Verify every V2 recurrent autotune stage distinguishes all candidates on all 7 GPUs."""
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
        batch = int(x.shape[0])
        seq_len = int(x.shape[1])
        channels = int(x.shape[2])
        plan = backend.plan_conv1d(
            target, CausalConv1dInputs(channels=channels, seq_len=seq_len, batch=batch)
        )
        if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
            captured.append(("step", plan.block_c, plan.step_warps))
        else:
            captured.append(
                ("prefill", plan.prefill_block_c, plan.prefill_block_t, plan.prefill_warps)
            )
        return torch.empty_like(x)

    def _capture_gdn(
        query: torch.Tensor,
        _key: torch.Tensor,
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
        h_v = int(value.shape[2])
        d_v = int(value.shape[-1])
        block_k = max(16, _next_pow2(d_k))
        if seq_len >= GDN_CHUNK_MIN_SEQ_LEN and d_k <= GDN_CHUNK_MAX_DK and pending_len is None:
            chunk_plan = backend.plan_gdn_chunk(
                target,
                GdnChunkInputs(dtype=_dtype_key(query.dtype), block_k=block_k, d_v=d_v),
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
                    parallel_heads=batch * h_v,
                ),
            )
            captured.append(("recurrent", rec_plan))
        return torch.empty((batch, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)

    monkeypatch.setattr(recurrent_harness, "launch_causal_conv1d", _capture_conv1d)
    monkeypatch.setattr(recurrent_harness, "launch_gated_delta_net", _capture_gdn)

    for stage_defn in (
        mod.CONV1D_STEP,
        mod.CONV1D_PREFILL,
        mod.GDN_RECURRENT,
        mod.SPLIT_V_NORM_MAX_SEQ_LEN,
        mod.GDN_CHUNK_WY,
        mod.GDN_CHUNK_SCAN,
        mod.GDN_CHUNK_OUTPUT,
    ):
        assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)
        assert_stage_roundtrip(stage_defn, target)


def _install_spill_probe_stubs(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[str, bool, int]], list[tuple[str, bool | None]]]:
    empty_bf16 = torch.empty((1,), dtype=torch.bfloat16)
    probed: list[tuple[str, bool, int]] = []
    unaligned_log: list[tuple[str, bool | None]] = []

    def _fake_unaligned(
        _tgt: AcceleratorTarget,
        _probe: Any,
        *,
        kernels: Any = None,
        include_amd_sgpr: bool | None = None,
        **_kw: Any,
    ) -> int:
        knames = ",".join(getattr(k, "__name__", str(k)) for k in (kernels or ()))
        unaligned_log.append((knames, include_amd_sgpr))
        return 0

    monkeypatch.setattr(recurrent_harness, "launch_causal_conv1d", lambda *_a, **_kw: empty_bf16)
    monkeypatch.setattr(recurrent_harness, "launch_gated_delta_net", lambda *_a, **_kw: empty_bf16)
    monkeypatch.setattr(engine, "triton_spills", make_fake_triton_spills(log=probed))
    monkeypatch.setattr(recurrent_harness, "unaligned_spills", _fake_unaligned)
    return probed, unaligned_log


def test_recurrent_stage_spill_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify V2 recurrent spill probes scope kernels and SGPR flags on conv1d and decode GDN."""
    cpu = torch.device("cpu")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    probed, unaligned_log = _install_spill_probe_stubs(monkeypatch)
    amd_prod = amd_recurrent_stages.amd_tuning.ARCH_TUNINGS["gfx1201"]

    step_h = amd_recurrent_stages.CONV1D_STEP.prepare(cpu, gfx1201)
    assert step_h.spills is not None
    assert step_h.spills("conv1d_step", amd_prod.conv1d_step) == 0
    assert probed == [("causal_conv1d_step_kernel,causal_conv1d_commit_state_kernel", True, 4)]

    pref_h = amd_recurrent_stages.CONV1D_PREFILL.prepare(cpu, gfx1201)
    assert pref_h.spills is not None
    probed.clear()
    assert pref_h.spills("conv1d_prefill", amd_prod.conv1d_prefill) == 0
    assert probed == [("causal_conv1d_prefill_kernel", True, 3)]

    rec_h = amd_recurrent_stages.GDN_RECURRENT.prepare(cpu, gfx1201)
    assert rec_h.spills is not None
    probed.clear()
    assert rec_h.spills((128,), amd_prod.gdn_recurrent.select(head_dim=128)) == 0
    assert probed == [("gdn_recurrent_kernel", False, 3)]
    assert any(flag is True for _, flag in unaligned_log)

    unaligned_log.clear()
    assert rec_h.spills((256,), amd_prod.gdn_recurrent.select(head_dim=256)) == 0
    assert all(flag is False for _, flag in unaligned_log)

    thr_h = amd_recurrent_stages.SPLIT_V_NORM_MAX_SEQ_LEN.prepare(cpu, gfx1201)
    assert thr_h.spills is not None
    probed.clear()
    assert thr_h.spills(1, True) == 0
    assert probed == [("gdn_recurrent_kernel", True, 2)]


def test_recurrent_chunk_stage_spill_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chunked GDN spill probes run unaligned checks on HIP and skip FP32 IEEE matmuls."""
    cpu = torch.device("cpu")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    probed, unaligned_log = _install_spill_probe_stubs(monkeypatch)
    amd_prod = amd_recurrent_stages.amd_tuning.ARCH_TUNINGS["gfx1201"]

    wy_h = amd_recurrent_stages.GDN_CHUNK_WY.prepare(cpu, gfx1201)
    assert wy_h.spills is not None
    assert wy_h.spills(("bfloat16",), amd_prod.gdn_chunk_wy.select(dtype="bfloat16")) == 0
    assert probed == [("gdn_chunk_wy_kernel", False, 3)]
    assert unaligned_log == [("gdn_chunk_wy_kernel", False)] * 3
    assert wy_h.spills(("float32",), amd_prod.gdn_chunk_wy.select(dtype="float32")) is None

    scan_h = amd_recurrent_stages.GDN_CHUNK_SCAN.prepare(cpu, gfx1201)
    assert scan_h.spills is not None
    probed.clear()
    unaligned_log.clear()
    assert (
        scan_h.spills(
            ("bfloat16", 128), amd_prod.gdn_chunk_scan.select(dtype="bfloat16", head_dim=128)
        )
        == 0
    )
    assert probed == [("gdn_chunk_state_scan_kernel", False, 3)]
    assert unaligned_log == [("gdn_chunk_state_scan_kernel", False)] * 3

    out_h = amd_recurrent_stages.GDN_CHUNK_OUTPUT.prepare(cpu, gfx1201)
    assert out_h.spills is not None
    probed.clear()
    unaligned_log.clear()
    assert out_h.spills(("bfloat16",), amd_prod.gdn_chunk_output.select(dtype="bfloat16")) == 0
    assert probed == [("gdn_chunk_output_kernel", False, 2)]
    assert unaligned_log == [("gdn_chunk_output_kernel", False)] * 2

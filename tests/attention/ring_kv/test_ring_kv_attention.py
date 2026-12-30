"""Validation, reference, GPU parity, compile, and graph tests for ``ring_kv_attention``."""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace

import pytest
import torch
import torch._dynamo.testing
from _accelerators import rdna4_available, sm80_plus_available
from _trellis_fixtures import make_trellis_2d
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
    device_multiprocessor_count,
)
from piper_kernels._tuning import BlockConfig, TileConfig, TraitTable, WaveSchedule, WaveTile
from piper_kernels.attention import prepare_attention_qkv, ring_kv_attention
from piper_kernels.attention._ring_kv import dispatch as _ring_kv_dispatch
from piper_kernels.attention._ring_kv._amd import tuning as _ring_kv_amd_tuning
from piper_kernels.attention._ring_kv._nvidia import tuning as _ring_kv_nv_tuning
from piper_kernels.attention._ring_kv.contracts import CONVROT_LAST_CTA_MIN_WARPS, RingKVInputs
from piper_kernels.attention._ring_kv.reference import ring_kv_attention_reference
from piper_kernels.ops import GraphWorkspace, Norm, PreparedActivation, linear, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8.dispatch import plan_convrot_head_epilogue

_GPU_REQUIRED = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires supported CUDA/ROCm GPU",
)


def _make_inputs(  # noqa: PLR0913 - test builder
    *,
    batch: int = 2,
    seq_q: int = 16,
    q_heads: int = 8,
    kv_heads: int = 2,
    head_dim: int = 128,
    cache_cap: int = 256,
    cache_lens: list[int] | None = None,
    seq_extra: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    cache_len_dtype: torch.dtype = torch.int32,
    device: torch.device | str = "cpu",
    seed: int = 1234,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    dev = torch.device(device)
    if cache_lens is None:
        cache_lens = [cache_cap // 2 + i * 17 for i in range(batch)]
    if dev.type == "meta":
        q = torch.empty((batch, seq_q, q_heads, head_dim), dtype=dtype, device=dev)
        kc = torch.empty((batch, cache_cap, kv_heads, head_dim), dtype=dtype, device=dev)
        vc = torch.empty((batch, cache_cap, kv_heads, head_dim), dtype=dtype, device=dev)
        cl = torch.empty((batch,), dtype=cache_len_dtype, device=dev)
        ke = (
            None
            if seq_extra is None
            else torch.empty((batch, seq_extra, kv_heads, head_dim), dtype=dtype, device=dev)
        )
        ve = (
            None
            if seq_extra is None
            else torch.empty((batch, seq_extra, kv_heads, head_dim), dtype=dtype, device=dev)
        )
        return q, kc, vc, cl, ke, ve

    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((batch, seq_q, q_heads, head_dim), generator=g) * 0.5).to(dtype).to(dev)
    kc = (torch.randn((batch, cache_cap, kv_heads, head_dim), generator=g) * 0.5).to(dtype).to(dev)
    vc = (torch.randn((batch, cache_cap, kv_heads, head_dim), generator=g) * 0.5).to(dtype).to(dev)
    cl = torch.tensor(cache_lens, dtype=cache_len_dtype, device=dev)
    if seq_extra is None:
        ke, ve = None, None
    else:
        ke = (
            (torch.randn((batch, seq_extra, kv_heads, head_dim), generator=g) * 0.5)
            .to(dtype)
            .to(dev)
        )
        ve = (
            (torch.randn((batch, seq_extra, kv_heads, head_dim), generator=g) * 0.5)
            .to(dtype)
            .to(dev)
        )
    return q, kc, vc, cl, ke, ve


def _assert_parity(
    got_out: torch.Tensor,
    ref_out: torch.Tensor,
    got_lse: torch.Tensor | None = None,
    ref_lse: torch.Tensor | None = None,
    *,
    dtype: torch.dtype,
) -> None:
    atol = 2.5e-2 if dtype is torch.bfloat16 else 6e-3
    rtol = 2e-2 if dtype is torch.bfloat16 else 5e-3
    torch.testing.assert_close(got_out, ref_out, atol=atol, rtol=rtol, equal_nan=True)
    if got_lse is not None and ref_lse is not None:
        torch.testing.assert_close(got_lse, ref_lse, atol=2e-2, rtol=1e-2, equal_nan=True)


# ---------------------------------------------------------------------------
# CPU / meta / FakeTensor / contract tests (always run)
# ---------------------------------------------------------------------------


def test_cpu_device_raises_value_error() -> None:
    q, kc, vc, cl, ke, ve = _make_inputs(batch=1, seq_q=4, cache_cap=32, seq_extra=4)
    with pytest.raises(ValueError, match=r"NVIDIA.*AMD RDNA4"):
        ring_kv_attention(q, kc, vc, cl, k_extra=ke, v_extra=ve)


def test_validation_errors() -> None:
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=2,
        seq_q=4,
        q_heads=8,
        kv_heads=2,
        head_dim=128,
        cache_cap=32,
        seq_extra=4,
        device="meta",
    )
    assert ke is not None
    assert ve is not None

    with pytest.raises(TypeError, match="is_causal"):
        ring_kv_attention(q, kc, vc, cl, is_causal=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="return_lse"):
        ring_kv_attention(q, kc, vc, cl, return_lse=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        ring_kv_attention(q.float(), kc.float(), vc.float(), cl)
    with pytest.raises(ValueError, match="head_dim"):
        ring_kv_attention(
            torch.empty((2, 4, 8, 96), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 32, 2, 96), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 32, 2, 96), dtype=torch.bfloat16, device="meta"),
            cl,
        )
    with pytest.raises(ValueError, match="query sequence length"):
        ring_kv_attention(
            torch.empty((2, 0, 8, 128), dtype=torch.bfloat16, device="meta"), kc, vc, cl
        )
    with pytest.raises(ValueError, match="k_cache"):
        ring_kv_attention(
            q,
            torch.empty((2, 0, 2, 128), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 0, 2, 128), dtype=torch.bfloat16, device="meta"),
            cl,
        )
    with pytest.raises(ValueError, match="divisible"):
        ring_kv_attention(
            q,
            torch.empty((2, 32, 3, 128), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 32, 3, 128), dtype=torch.bfloat16, device="meta"),
            cl,
        )
    with pytest.raises(ValueError, match="cache_len"):
        ring_kv_attention(q, kc, vc, cl.float())
    with pytest.raises(ValueError, match="cache_len"):
        ring_kv_attention(q, kc, vc, cl[:1])
    with pytest.raises(ValueError, match="k_extra and v_extra"):
        ring_kv_attention(q, kc, vc, cl, k_extra=ke)
    with pytest.raises(ValueError, match="k_extra and v_extra"):
        ring_kv_attention(q, kc, vc, cl, v_extra=ve)
    with pytest.raises(ValueError, match="k_extra"):
        ring_kv_attention(q, kc, vc, cl, k_extra=ke, v_extra=ve[:, :2])
    with pytest.raises(ValueError, match="sinks"):
        ring_kv_attention(
            q, kc, vc, cl, sinks=torch.empty((4,), dtype=torch.float32, device="meta")
        )
    with pytest.raises(ValueError, match="attn_gate"):
        ring_kv_attention(
            q,
            kc,
            vc,
            cl,
            attn_gate=torch.empty((2, 4, 8, 2), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="scale"):
        ring_kv_attention(q, kc, vc, cl, scale=0.0)
    with pytest.raises(ValueError, match="scale"):
        ring_kv_attention(q, kc, vc, cl, scale=math.nan)
    with pytest.raises(ValueError, match="window_left"):
        ring_kv_attention(q, kc, vc, cl, window_left=-1)
    with pytest.raises(ValueError, match="window_right"):
        ring_kv_attention(q, kc, vc, cl, window_right=-2)
    with pytest.raises(ValueError, match="contiguous"):
        ring_kv_attention(q.transpose(2, 3).contiguous().transpose(2, 3), kc, vc, cl)
    with pytest.raises(ValueError, match="negated or conjugated"):
        ring_kv_attention(torch._neg_view(q), kc, vc, cl)
    with pytest.raises(ValueError, match="prepare_for"):
        ring_kv_attention(
            q,
            kc,
            vc,
            cl,
            prepare_for=torch.empty((64, 512), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="prepare_for"):
        ring_kv_attention(
            q,
            kc,
            vc,
            cl,
            prepare_for=torch.empty((2, 64, 1024), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(TypeError, match="prepare_for"):
        ring_kv_attention(q, kc, vc, cl, prepare_for="bad")  # type: ignore[arg-type]


def test_reject_autograd_reverse_and_forward() -> None:
    q, kc, vc, cl, ke, ve = _make_inputs(batch=1, seq_q=4, cache_cap=16, seq_extra=4, device="meta")
    assert ke is not None
    assert ve is not None
    sinks = torch.empty((8,), dtype=torch.float32, device="meta")
    gate = torch.empty((1, 4, 8, 1), dtype=torch.bfloat16, device="meta")

    with pytest.raises(RuntimeError, match="autograd"):
        ring_kv_attention(q.clone().requires_grad_(True), kc, vc, cl)
    with pytest.raises(RuntimeError, match="autograd"):
        ring_kv_attention(q, kc, vc, cl, k_extra=ke.clone().requires_grad_(True), v_extra=ve)
    with pytest.raises(RuntimeError, match="autograd"):
        ring_kv_attention(q, kc, vc, cl, sinks=sinks.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        ring_kv_attention(q, kc, vc, cl, attn_gate=gate.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        ring_kv_attention(
            q,
            kc,
            vc,
            cl,
            prepare_for=torch.empty((64, 1024), dtype=torch.bfloat16, device="meta").requires_grad_(
                True
            ),
        )
    with pytest.raises(RuntimeError, match="autograd"):
        torch.ops.piper_kernels.ring_kv_attention.default(
            q.clone().requires_grad_(True), kc, vc, cl
        )

    with forward_ad.dual_level():
        dual_q = forward_ad.make_dual(q, torch.empty_like(q))
        with pytest.raises(RuntimeError, match="autograd"):
            ring_kv_attention(dual_q, kc, vc, cl)


def test_meta_and_fake_tensor_tracing() -> None:
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=2,
        seq_q=16,
        q_heads=16,
        kv_heads=2,
        head_dim=128,
        cache_cap=2048,
        seq_extra=16,
        device="meta",
    )
    out = ring_kv_attention(
        q, kc, vc, cl, k_extra=ke, v_extra=ve, is_causal=False, window_left=2047
    )
    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert out.device.type == "meta"

    out2, lse = ring_kv_attention(q, kc, vc, cl, return_lse=True)
    assert out2.shape == q.shape
    assert lse.shape == (2, 16, 16)
    assert lse.dtype == torch.float32

    with FakeTensorMode():
        fq = torch.empty((1, 8, 16, 256), dtype=torch.float16, device="cuda")
        fkc = torch.empty((1, 2048, 4, 256), dtype=torch.float16, device="cuda")
        fvc = torch.empty((1, 2048, 4, 256), dtype=torch.float16, device="cuda")
        fcl = torch.empty((1,), dtype=torch.int32, device="cuda")
        fout, flse = ring_kv_attention(fq, fkc, fvc, fcl, return_lse=True)
        assert fout.shape == fq.shape
        assert flse.shape == (1, 8, 16)
        fw = torch.empty((64, 16 * 256), dtype=torch.float16, device="cuda")
        fprep, fprep_lse = ring_kv_attention(fq, fkc, fvc, fcl, return_lse=True, prepare_for=fw)
        assert isinstance(fprep, PreparedActivation)
        assert fprep.format == "unquantized"
        assert fprep.leading_shape == (1, 8)
        assert fprep.in_features == 16 * 256
        assert fprep_lse.shape == (1, 8, 16)
        fqw = ConvRotInt8Tensor(
            torch.empty((64, 16 * 256), dtype=torch.int8, device="cuda"),
            torch.empty((64, 1), dtype=torch.float32, device="cuda"),
            group_size=256,
            dtype=torch.float16,
        )
        fqprep, fqprep_lse = ring_kv_attention(fq, fkc, fvc, fcl, return_lse=True, prepare_for=fqw)
        assert isinstance(fqprep, PreparedActivation)
        assert fqprep.format == "convrot_int8"
        assert fqprep.data.shape == (1, 8, 16 * 256)
        assert fqprep.data.dtype == torch.int8
        assert fqprep.scale is not None
        assert fqprep.scale.shape == (1, 8)
        assert fqprep.scale.dtype == torch.float32
        assert fqprep_lse.shape == (1, 8, 16)
        with pytest.raises(TypeError, match="scale"):
            ring_kv_attention(fq, fkc, fvc, fcl, scale=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="scale"):
            ring_kv_attention(fq, fkc, fvc, fcl, scale=10**400)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="is_causal"):
            ring_kv_attention(fq, fkc, fvc, fcl, is_causal=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="return_lse"):
            ring_kv_attention(fq, fkc, fvc, fcl, return_lse=1)  # type: ignore[arg-type]
        cpu_q = torch.empty((1, 8, 16, 128), dtype=torch.bfloat16, device="cpu")
        cpu_kc = torch.empty((1, 64, 2, 128), dtype=torch.bfloat16, device="cpu")
        cpu_vc = torch.empty((1, 64, 2, 128), dtype=torch.bfloat16, device="cpu")
        cpu_cl = torch.empty((1,), dtype=torch.int32, device="cpu")
        with pytest.raises(ValueError, match=r"NVIDIA.*AMD RDNA4"):
            ring_kv_attention(cpu_q, cpu_kc, cpu_vc, cpu_cl)


def test_schedule_selection_splits_and_direct_paths() -> None:
    target = AcceleratorTarget("cuda", "sm120")
    # B=1 Muse Glimmer DFlash2 (D=128, Hq=32, Hkv=2, seq_q=16, window=2048) splits for saturation.
    s_draft = _ring_kv_dispatch.select_plan(
        target,
        RingKVInputs(
            batch=1,
            seq_q=16,
            q_heads=32,
            kv_heads=2,
            head_dim=128,
            cache_cap=2048,
            seq_extra=16,
            eff_left=2047,
        ),
        num_multiprocessors=64,
    )
    assert s_draft.pack_gqa is True
    assert s_draft.split_k > 1

    # Large batch / short cache stays single-kernel (split_k == 1).
    s_direct = _ring_kv_dispatch.select_plan(
        target,
        RingKVInputs(
            batch=8,
            seq_q=64,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            cache_cap=64,
            seq_extra=0,
            eff_left=None,
        ),
        num_multiprocessors=64,
    )
    assert s_direct.split_k == 1

    # Continuous-batching B=64 decode saturates SM waves at split_k == 1 without over-splitting.
    s_batched = _ring_kv_dispatch.select_plan(
        target,
        RingKVInputs(
            batch=64,
            seq_q=4,
            q_heads=32,
            kv_heads=4,
            head_dim=128,
            cache_cap=512,
            seq_extra=0,
            eff_left=None,
        ),
        num_multiprocessors=170,
    )
    assert s_batched.pack_gqa is True
    assert s_batched.split_k == 1

    # Non-power-of-2 GQA disables pack_gqa so div/mod stay out of the direct-store loop.
    s_nonpow2 = _ring_kv_dispatch.select_plan(
        target,
        RingKVInputs(
            batch=1,
            seq_q=16,
            q_heads=24,
            kv_heads=8,
            head_dim=128,
            cache_cap=256,
            seq_extra=16,
            eff_left=None,
        ),
        num_multiprocessors=64,
    )
    assert s_nonpow2.pack_gqa is False

    # Pure-CPU 7-target planner invariants: direct short-cache path, multi-chunk Split-KV,
    # vendor LDS-only fence flag, and ConvRot last-CTA warp floor across all NVIDIA/AMD targets.
    all_targets = [
        *(AcceleratorTarget("cuda", a) for a in SUPPORTED_NVIDIA_ARCHITECTURES),
        *(AcceleratorTarget("hip", a) for a in SUPPORTED_AMD_ARCHITECTURES),
    ]
    for tgt in all_targets:
        short = _ring_kv_dispatch.select_plan(
            tgt,
            RingKVInputs(
                batch=2,
                seq_q=4,
                q_heads=8,
                kv_heads=1,
                head_dim=128,
                cache_cap=32,
                eff_left=511,
            ),
        )
        assert short.split_k == 1
        assert short.reduce_block_s == 1
        assert short.lds_only_fences is tgt.is_amd_hip

        direct_d64 = _ring_kv_dispatch.select_plan(
            tgt,
            RingKVInputs(
                batch=2,
                seq_q=4,
                q_heads=16,
                kv_heads=4,
                head_dim=64,
                cache_cap=64,
            ),
        )
        assert direct_d64.split_k == 1

        split_plan = _ring_kv_dispatch.select_plan(
            tgt,
            RingKVInputs(
                batch=2,
                seq_q=4,
                q_heads=8,
                kv_heads=1,
                head_dim=128,
                cache_cap=4096,
                eff_left=4095,
                reduce_min_warps=CONVROT_LAST_CTA_MIN_WARPS,
            ),
        )
        assert split_plan.split_k > split_plan.reduce_block_s
        assert split_plan.reduce_num_warps >= CONVROT_LAST_CTA_MIN_WARPS

    with pytest.raises(ValueError, match="no native backend"):
        _ring_kv_dispatch.select_plan(
            AcceleratorTarget("cpu", "cpu"),
            RingKVInputs(batch=1, seq_q=1, q_heads=8, kv_heads=2, head_dim=128, cache_cap=64),
        )

    # Reduce schema rejects unreachable duplicate num_warps > block_size configs on both vendors.
    for mod, arch in ((_ring_kv_nv_tuning, "sm120"), (_ring_kv_amd_tuning, "gfx1201")):
        base_tbl = mod.ARCH_TUNINGS[arch]
        bad_entries = dict(base_tbl.reduce.entries)
        bad_entries[(256,)] = BlockConfig(block_size=4, num_warps=8)
        bad_tbl = replace(
            base_tbl, reduce=TraitTable(traits=base_tbl.reduce.traits, entries=bad_entries)
        )
        with pytest.raises(ValueError, match="num_warps <= block_size"):
            mod.validate_tuning(bad_tbl, arch=arch)

    # AMD RDNA4 head_dim=256 caps zero-spill tiles at block_m <= 32.
    amd_base = _ring_kv_amd_tuning.ARCH_TUNINGS["gfx1201"]
    bad_d256 = replace(
        amd_base,
        attn_d256=WaveSchedule(
            tiles=(
                WaveTile(
                    TileConfig(block_m=64, block_n=256, block_k=16, num_warps=8, num_stages=1)
                ),
            )
        ),
    )
    with pytest.raises(ValueError, match="block_m"):
        _ring_kv_amd_tuning.validate_tuning(bad_d256, arch="gfx1201")

    # Compact Split-KV partials budget workspace by exact m_real (not padded m_pad): at
    # batch=8192, m_real=1, D=256, bytes_per_split is ~8.4 MB (< 64 MB cap) so split_k > 1,
    # whereas padding to block_m=16 (~135 MB/split) would force split_k == 1.
    compact_plan = _ring_kv_dispatch.select_plan(
        AcceleratorTarget("hip", "gfx1201"),
        RingKVInputs(batch=8192, seq_q=1, q_heads=1, kv_heads=1, head_dim=256, cache_cap=4096),
        num_multiprocessors=65536,
    )
    assert compact_plan.split_k > 1
    assert not hasattr(compact_plan, "m_pad")


# ---------------------------------------------------------------------------
# GPU parity, kernel-launch, opcheck, torch.compile, and Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [False, True])
def test_gpu_parity_dflash2_and_swa_wrapped_ring(
    head_dim: int, dtype: torch.dtype, is_causal: bool
) -> None:
    """Verify ring wrap-around + ephemeral extra KV across D=64/128/256, BF16/FP16, causal/bidir."""
    # Mix pre-wrap, exact-wrap, and multi-wrap lengths across batch elements, plus non-pow2 cap.
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=3,
        seq_q=16,
        q_heads=16,
        kv_heads=2,
        head_dim=head_dim,
        cache_cap=300,
        cache_lens=[45, 300, 1237],
        seq_extra=16,
        dtype=dtype,
        device="cuda",
        seed=100 + head_dim,
    )
    with torch.inference_mode():
        ref_out, ref_lse = ring_kv_attention_reference(
            q,
            kc,
            vc,
            cl,
            k_extra=ke,
            v_extra=ve,
            is_causal=is_causal,
            window_left=255,
            return_lse=True,
        )
        got_out, got_lse = ring_kv_attention(
            q,
            kc,
            vc,
            cl,
            k_extra=ke,
            v_extra=ve,
            is_causal=is_causal,
            window_left=255,
            return_lse=True,
        )
    _assert_parity(got_out, ref_out, got_lse, ref_lse, dtype=dtype)


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize(
    (
        "name",
        "batch",
        "seq_q",
        "q_heads",
        "kv_heads",
        "head_dim",
        "cache_cap",
        "cache_lens",
        "seq_extra",
        "is_causal",
        "window_left",
        "expect_split",
    ),
    [
        # Muse Glimmer 1.5 DFlash2 drafter (Split-KV active at B=1, window=2048)
        ("glimmer_dflash2", 1, 16, 32, 2, 128, 2048, [5000], 16, False, 2047, True),
        # Qwen4 DFlash2 drafter (D=256, Split-KV active at B=1)
        ("qwen4_dflash2", 1, 8, 16, 4, 256, 2048, [4099], 8, False, None, True),
        # Muse Glimmer target SWA verify with padded ring (no k_extra)
        ("glimmer_swa_verify", 1, 16, 32, 2, 128, 2064, [9999], None, True, 2047, True),
        # Muse Glimmer target SWA single-token decode (seq_q=1)
        ("glimmer_swa_decode", 1, 1, 32, 2, 128, 2048, [7777], None, True, 2047, True),
        # Direct single-kernel path (small cache, no split)
        ("direct_small_cache", 2, 16, 8, 2, 128, 64, [40, 100], 16, False, None, False),
        # Prefill seq_q >= 64 (pack_gqa=False)
        ("prefill_no_pack", 1, 96, 8, 2, 128, 256, [200], None, True, 127, False),
        # Multi-head attention without GQA grouping
        ("mha_gqa1", 2, 12, 4, 4, 128, 128, [30, 260], 12, False, None, False),
        # Non-power-of-2 GQA (pack_gqa=False) with wrapped ring + extra KV
        ("nonpow2_gqa3", 2, 12, 12, 4, 128, 128, [30, 260], 12, True, 95, False),
        # Split-KV compact partials with unaligned m_real (m_real % block_m != 0) on both pack modes
        ("split_unaligned_pack", 2, 3, 4, 2, 128, 2048, [100, 2100], 7, True, None, True),
        ("split_unaligned_unpack", 1, 17, 3, 1, 128, 2048, [2100], None, False, None, True),
    ],
)
def test_gpu_target_workloads_and_kernel_dispatch(  # noqa: PLR0913, PLR0917 - parametrized table
    name: str,
    batch: int,
    seq_q: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    cache_cap: int,
    cache_lens: list[int],
    seq_extra: int | None,
    is_causal: bool,
    window_left: int | None,
    expect_split: bool,
) -> None:
    del name
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        cache_cap=cache_cap,
        cache_lens=cache_lens,
        seq_extra=seq_extra,
        dtype=torch.bfloat16,
        device="cuda",
        seed=2026,
    )
    with torch.inference_mode():
        ref_out, ref_lse = ring_kv_attention_reference(
            q,
            kc,
            vc,
            cl,
            k_extra=ke,
            v_extra=ve,
            is_causal=is_causal,
            window_left=window_left,
            return_lse=True,
        )
        with capture_triton_launches() as launches:
            got_out, got_lse = ring_kv_attention(
                q,
                kc,
                vc,
                cl,
                k_extra=ke,
                v_extra=ve,
                is_causal=is_causal,
                window_left=window_left,
                return_lse=True,
            )
    names = list(launches)
    if expect_split:
        assert names == ["ring_kv_attention_kernel", "ring_kv_split_reduce_kernel"]
    else:
        assert names == ["ring_kv_attention_kernel"]
    _assert_parity(got_out, ref_out, got_lse, ref_lse, dtype=torch.bfloat16)


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "expect_pack"),
    [
        (4, 2, True),  # m_real = 3 * 2 = 6 (% block_m != 0), h_eff = 2
        (3, 1, False),  # m_real = 3 (% block_m != 0), h_eff = 3
    ],
)
def test_gpu_single_split_compact_partials_unaligned_m_real(
    q_heads: int, kv_heads: int, expect_pack: bool
) -> None:
    """Verify block_s == 1 compact partial strides with bh_eff > 0 and m_real % block_m != 0."""
    q, kc, vc, cl, _, _ = _make_inputs(
        batch=2,
        seq_q=3,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=128,
        cache_cap=32,
        cache_lens=[17, 45],
        seq_extra=None,
        dtype=torch.bfloat16,
        device="cuda",
        seed=2027 + q_heads,
    )
    plan = _ring_kv_dispatch.select_plan(
        AcceleratorTarget.from_device(q.device),
        RingKVInputs(
            batch=2,
            seq_q=3,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=128,
            cache_cap=32,
            eff_left=511,
        ),
        num_multiprocessors=device_multiprocessor_count(q.device),
    )
    assert plan.pack_gqa is expect_pack
    assert plan.split_k == 1
    assert plan.reduce_block_s == 1
    sinks = torch.linspace(-0.5, 0.5, q_heads, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        ref_out, ref_lse = ring_kv_attention_reference(
            q, kc, vc, cl, sinks=sinks, is_causal=True, window_left=511, return_lse=True
        )
        with capture_triton_launches() as launches:
            got_out, got_lse = ring_kv_attention(
                q, kc, vc, cl, sinks=sinks, is_causal=True, window_left=511, return_lse=True
            )
    assert list(launches) == ["ring_kv_attention_kernel", "ring_kv_split_reduce_kernel"]
    _assert_parity(got_out, ref_out, got_lse, ref_lse, dtype=torch.bfloat16)


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize("force_split", [False, True])
@pytest.mark.parametrize("gate_mode", ["none", "scalar", "elementwise"])
def test_gpu_sinks_attn_gate_and_empty_windows(force_split: bool, gate_mode: str) -> None:
    """Verify sinks (including -inf) + scalar/elementwise attn_gate on both direct & split paths."""
    # B=2, seq_q=4, Hq=8, Hkv=1 -> base_ctas=2; window_left=4095 triggers split_k > block_s
    # (multi-chunk reduce), while cap=32 fits in one KV tile and uses the 1-split (block_s == 1)
    # epilogue path across all NVIDIA and AMD tuning tables.
    cache_cap = 4096 if force_split else 32
    window_left = 4095 if force_split else 511
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=2,
        seq_q=4,
        q_heads=8,
        kv_heads=1,
        head_dim=128,
        cache_cap=cache_cap,
        cache_lens=[0, cache_cap + 123],  # batch 0 has 0 ring tokens; batch 1 wrapped
        seq_extra=None,
        dtype=torch.bfloat16,
        device="cuda",
        seed=333,
    )
    sched = _ring_kv_dispatch.select_plan(
        AcceleratorTarget.from_device(q.device),
        RingKVInputs(
            batch=2,
            seq_q=4,
            q_heads=8,
            kv_heads=1,
            head_dim=128,
            cache_cap=cache_cap,
            seq_extra=0,
            eff_left=window_left,
        ),
        num_multiprocessors=device_multiprocessor_count(q.device),
    )
    if force_split:
        assert sched.split_k > sched.reduce_block_s
    else:
        assert sched.split_k == 1
        assert sched.reduce_block_s == 1
    g = torch.Generator(device="cpu").manual_seed(77)
    sinks = torch.randn((8,), generator=g, dtype=torch.float32).cuda()
    sinks[0] = -float("inf")
    if gate_mode == "none":
        gate = None
    elif gate_mode == "scalar":
        gate = torch.randn((2, 4, 8, 1), generator=g, dtype=torch.bfloat16).cuda()
    else:
        # Non-contiguous stride on dim 3 via slicing to test gate_sd handling.
        gate_backing = torch.randn((2, 4, 8, 256), generator=g, dtype=torch.bfloat16).cuda()
        gate = gate_backing[:, :, :, ::2]

    with torch.inference_mode():
        ref_out, ref_lse = ring_kv_attention_reference(
            q,
            kc,
            vc,
            cl,
            k_extra=ke,
            v_extra=ve,
            sinks=sinks,
            attn_gate=gate,
            is_causal=True,
            window_left=window_left,
            return_lse=True,
        )
        got_out, got_lse = ring_kv_attention(
            q,
            kc,
            vc,
            cl,
            k_extra=ke,
            v_extra=ve,
            sinks=sinks,
            attn_gate=gate,
            is_causal=True,
            window_left=window_left,
            return_lse=True,
        )
    _assert_parity(got_out, ref_out, got_lse, ref_lse, dtype=torch.bfloat16)
    # Batch 0 has 0 visible keys: output must be 0.0, lse == sinks (including -inf at head 0).
    assert torch.all(got_out[0] == 0.0)
    torch.testing.assert_close(got_lse[0], sinks.unsqueeze(0).expand(4, -1))


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_nonzero_window_right_and_partial_empty_causal() -> None:
    """Verify active window_right > 0 masking and partially empty causal rows (total_kv < Q)."""
    # Bidirectional window with window_right=1 excluding trailing keys across wrapped ring + extra.
    q_w, kc_w, vc_w, cl_w, ke_w, ve_w = _make_inputs(
        batch=2,
        seq_q=8,
        q_heads=8,
        kv_heads=2,
        head_dim=128,
        cache_cap=64,
        cache_lens=[40, 100],
        seq_extra=6,
        dtype=torch.bfloat16,
        device="cuda",
        seed=444,
    )
    with torch.inference_mode():
        ref_w, ref_lse_w = ring_kv_attention_reference(
            q_w,
            kc_w,
            vc_w,
            cl_w,
            k_extra=ke_w,
            v_extra=ve_w,
            is_causal=False,
            window_left=2,
            window_right=1,
            return_lse=True,
        )
        got_w, got_lse_w = ring_kv_attention(
            q_w,
            kc_w,
            vc_w,
            cl_w,
            k_extra=ke_w,
            v_extra=ve_w,
            is_causal=False,
            window_left=2,
            window_right=1,
            return_lse=True,
        )
    _assert_parity(got_w, ref_w, got_lse_w, ref_lse_w, dtype=torch.bfloat16)

    # Partially empty causal sequence: seq_q=32 > total_kv=5 (early CTA all empty, later CTA mixed).
    q_p, kc_p, vc_p, cl_p, _, _ = _make_inputs(
        batch=2,
        seq_q=32,
        q_heads=8,
        kv_heads=2,
        head_dim=128,
        cache_cap=16,
        cache_lens=[5, 0],
        seq_extra=None,
        dtype=torch.bfloat16,
        device="cuda",
        seed=445,
    )
    sinks_p = torch.randn((8,), dtype=torch.float32, device="cuda") * 0.2
    for sinks_opt in (None, sinks_p):
        with torch.inference_mode():
            ref_p, ref_lse_p = ring_kv_attention_reference(
                q_p, kc_p, vc_p, cl_p, sinks=sinks_opt, is_causal=True, return_lse=True
            )
            got_p, got_lse_p = ring_kv_attention(
                q_p, kc_p, vc_p, cl_p, sinks=sinks_opt, is_causal=True, return_lse=True
            )
        _assert_parity(got_p, ref_p, got_lse_p, ref_lse_p, dtype=torch.bfloat16)
        assert torch.all(got_p[0, :27] == 0.0)
        assert torch.all(got_p[1] == 0.0)


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_edge_cases_empty_negative_huge_nan_inactive_and_strided() -> None:
    """Test empty batch, cache_len<=0, huge int64 cache_len, inactive NaNs, and strided views."""
    # Empty batch returns empty outputs without launching.
    q0, kc0, vc0, cl0, _, _ = _make_inputs(batch=0, seq_q=4, cache_cap=16, device="cuda")
    with torch.inference_mode():
        out0, lse0 = ring_kv_attention(q0, kc0, vc0, cl0, return_lse=True)
    assert out0.shape == (0, 4, 8, 128)
    assert lse0.shape == (0, 4, 8)

    # Inactive slots filled with NaN + negative cache_len + huge int64 cache_len + zero seq_extra
    q, kc, vc, _, ke0, ve0 = _make_inputs(
        batch=3,
        seq_q=4,
        q_heads=4,
        kv_heads=2,
        head_dim=128,
        cache_cap=17,
        cache_lens=[0, 0, 0],
        seq_extra=0,
        dtype=torch.float16,
        device="cuda",
        seed=99,
    )
    # Batch 0: negative len (-5 -> clamped to 0), Batch 1: len=5 (slots 5..16 are NaN!),
    # Batch 2: huge int64 len > 2**40 (wraps cleanly via int64 mod)
    cl_i64 = torch.tensor([-5, 5, (1 << 42) + 7], dtype=torch.int64, device="cuda")
    kc[1, 5:] = float("nan")
    vc[1, 5:] = float("nan")
    # Strided outer dims via transpose + slice
    q_strided = q.transpose(1, 2).contiguous().transpose(1, 2)
    kc_strided = kc.transpose(1, 2).contiguous().transpose(1, 2)
    vc_strided = vc.transpose(1, 2).contiguous().transpose(1, 2)

    with torch.inference_mode():
        ref_out, ref_lse = ring_kv_attention_reference(
            q_strided,
            kc_strided,
            vc_strided,
            cl_i64,
            k_extra=ke0,
            v_extra=ve0,
            is_causal=False,
            window_left=(1 << 62),
            window_right=3,
            return_lse=True,
        )
        got_out, got_lse = ring_kv_attention(
            q_strided,
            kc_strided,
            vc_strided,
            cl_i64,
            k_extra=ke0,
            v_extra=ve0,
            is_causal=False,
            window_left=(1 << 62),
            window_right=3,
            return_lse=True,
        )
    _assert_parity(got_out, ref_out, got_lse, ref_lse, dtype=torch.float16)
    assert torch.isfinite(got_out[1]).all()
    assert torch.isfinite(got_out[2]).all()

    # INT64_MAX window bounds (no int64 wraparound in kernel or reference) + minimal dims=1
    q1, kc1, vc1, cl1, ke1, ve1 = _make_inputs(
        batch=1,
        seq_q=1,
        q_heads=4,
        kv_heads=1,
        head_dim=256,
        cache_cap=1,
        cache_lens=[5],
        seq_extra=1,
        dtype=torch.bfloat16,
        device="cuda",
        seed=101,
    )
    sinks_bf16 = torch.randn((4,), dtype=torch.bfloat16, device="cuda") * 0.2
    gate_fp32 = torch.randn((1, 1, 4, 256), dtype=torch.float32, device="cuda")
    int64_max = (1 << 63) - 1
    with torch.inference_mode():
        ref1, ref_lse1 = ring_kv_attention_reference(
            q1,
            kc1,
            vc1,
            cl1,
            k_extra=ke1,
            v_extra=ve1,
            sinks=sinks_bf16,
            attn_gate=gate_fp32,
            is_causal=False,
            window_left=int64_max,
            window_right=int64_max,
            return_lse=True,
        )
        got1, got_lse1 = ring_kv_attention(
            q1,
            kc1,
            vc1,
            cl1,
            k_extra=ke1,
            v_extra=ve1,
            sinks=sinks_bf16,
            attn_gate=gate_fp32,
            is_causal=False,
            window_left=int64_max,
            window_right=int64_max,
            return_lse=True,
        )
    _assert_parity(got1, ref1, got_lse1, ref_lse1, dtype=torch.bfloat16)


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize("force_split", [False, True])
@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_gpu_nan_and_posinf_propagate_without_erasure(
    force_split: bool, use_sinks: bool, bad_val: float
) -> None:
    """NaN and +inf in active K/Q must propagate to both out and lse on direct and split paths."""
    # 4096 tokens at B=1, Hkv=2 triggers split_k=32 > block_s=16 (multi-chunk reduce).
    cache_cap = 4096 if force_split else 64
    q, kc, vc, cl, _, _ = _make_inputs(
        batch=1,
        seq_q=4,
        q_heads=8,
        kv_heads=2,
        head_dim=128,
        cache_cap=cache_cap,
        cache_lens=[cache_cap],
        seq_extra=None,
        dtype=torch.bfloat16,
        device="cuda",
        seed=808,
    )
    # Inject bad_val into KV head 0 only; KV head 1 (query heads 4..7) remains finite.
    kc[0, 5, 0, 0] = bad_val
    # Ensure positive dot product on +inf so scores contain +inf rather than -inf.
    if math.isinf(bad_val):
        q[:, :, :4, 0] = 1.0
    sinks = torch.zeros((8,), dtype=torch.float32, device="cuda") if use_sinks else None

    with torch.inference_mode():
        ref_out, ref_lse = ring_kv_attention_reference(
            q, kc, vc, cl, sinks=sinks, is_causal=False, return_lse=True
        )
        got_out, got_lse = ring_kv_attention(
            q, kc, vc, cl, sinks=sinks, is_causal=False, return_lse=True
        )
    assert torch.isnan(got_out[:, :, :4, :]).all()
    assert torch.isnan(got_lse[:, :, :4]).all()
    assert torch.isfinite(got_out[:, :, 4:, :]).all()
    assert torch.isfinite(got_lse[:, :, 4:]).all()
    _assert_parity(got_out, ref_out, got_lse, ref_lse, dtype=torch.bfloat16)


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_end_to_end_dflash2_prepare_qkv_ring_loop() -> None:
    """End-to-end multi-step DFlash2 loop: prepare_attention_qkv scatter -> ring_kv_attention."""
    batch, hq, hkv, head_dim = 1, 16, 2, 128
    ring_cap = 64
    block_size = 8
    g = torch.Generator(device="cpu").manual_seed(42)

    ring_k = torch.full(
        (batch, ring_cap, hkv, head_dim), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    ring_v = torch.full(
        (batch, ring_cap, hkv, head_dim), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    full_k: list[torch.Tensor] = []
    full_v: list[torch.Tensor] = []
    committed = 0

    with torch.inference_mode():
        # Run 12 speculative steps accepting 7 tokens each (84 > ring_cap=64 -> tests wrap-around!)
        for _step in range(12):
            accepted = 7
            raw_ctx_k = (
                (torch.randn((batch, accepted, hkv, head_dim), generator=g) * 0.5).bfloat16().cuda()
            )
            raw_ctx_v = (
                (torch.randn((batch, accepted, hkv, head_dim), generator=g) * 0.5).bfloat16().cuda()
            )
            slots = (
                torch.arange(committed, committed + accepted, dtype=torch.int32, device="cuda")
                % ring_cap
            )
            # KV-only scatter with weightless QK-Norm (Muse Glimmer style)
            k_normed = prepare_attention_qkv(
                None,
                raw_ctx_k,
                value=raw_ctx_v,
                k_norm=Norm.rms(eps=1e-5),
                k_cache=ring_k,
                v_cache=ring_v,
                slot_indices=slots,
                return_k=True,
            )
            full_k.append(k_normed)
            full_v.append(raw_ctx_v)
            committed += accepted

            # Ephemeral draft block: prepare Q/K without touching ring_k/ring_v
            raw_q = (
                (torch.randn((batch, block_size, hq, head_dim), generator=g) * 0.5)
                .bfloat16()
                .cuda()
            )
            raw_bk = (
                (torch.randn((batch, block_size, hkv, head_dim), generator=g) * 0.5)
                .bfloat16()
                .cuda()
            )
            raw_bv = (
                (torch.randn((batch, block_size, hkv, head_dim), generator=g) * 0.5)
                .bfloat16()
                .cuda()
            )
            q_ready, bk_ready = prepare_attention_qkv(
                raw_q,
                raw_bk,
                q_norm=Norm.rms(eps=1e-5),
                k_norm=Norm.rms(eps=1e-5),
                return_k=True,
            )
            cl = torch.tensor([committed], dtype=torch.int32, device="cuda")
            got = ring_kv_attention(
                q_ready, ring_k, ring_v, cl, k_extra=bk_ready, v_extra=raw_bv, is_causal=False
            )

            # Independent ground truth: linear slice of last ring_cap committed tokens + draft block
            lin_k = torch.cat(full_k, dim=1)[:, -ring_cap:]
            lin_v = torch.cat(full_v, dim=1)[:, -ring_cap:]
            cat_k = torch.cat([lin_k, bk_ready], dim=1)
            cat_v = torch.cat([lin_v, raw_bv], dim=1)
            ref = (
                torch.nn.functional.scaled_dot_product_attention(
                    q_ready.transpose(1, 2).float(),
                    cat_k.transpose(1, 2).float(),
                    cat_v.transpose(1, 2).float(),
                    is_causal=False,
                    enable_gqa=True,
                )
                .transpose(1, 2)
                .to(torch.bfloat16)
            )
            _assert_parity(got, ref, dtype=torch.bfloat16)


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_opcheck_compile_and_cuda_graph() -> None:
    """Verify torch.library.opcheck, torch.compile(fullgraph=True, dynamic=True), and Graphs."""
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=1,
        seq_q=16,
        q_heads=16,
        kv_heads=2,
        head_dim=128,
        cache_cap=256,
        cache_lens=[310],
        seq_extra=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=555,
    )
    sinks = torch.randn((16,), dtype=torch.float32, device="cuda") * 0.1
    gate = torch.randn((1, 16, 16, 1), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        torch.library.opcheck(
            torch.ops.piper_kernels.ring_kv_attention.default,
            (q, kc, vc, cl, ke, ve, sinks, gate, None, False, 255, -1, True),
            test_utils=(
                "test_schema",
                "test_faketensor",
                "test_autograd_registration",
                "test_aot_dispatch_static",
                "test_aot_dispatch_dynamic",
            ),
        )

        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
        def _compiled_fn(
            q_: torch.Tensor,
            kc_: torch.Tensor,
            vc_: torch.Tensor,
            cl_: torch.Tensor,
            ke_: torch.Tensor,
            ve_: torch.Tensor,
            sinks_: torch.Tensor,
            gate_: torch.Tensor,
            wl_: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return ring_kv_attention(
                q_,
                kc_,
                vc_,
                cl_,
                k_extra=ke_,
                v_extra=ve_,
                sinks=sinks_,
                attn_gate=gate_,
                is_causal=False,
                window_left=wl_,
                return_lse=True,
            )

        q1, kc1, vc1, cl1, ke1, ve1 = _make_inputs(
            batch=3,
            seq_q=12,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            cache_cap=256,
            cache_lens=[120, 310, 40],
            seq_extra=10,
            dtype=torch.bfloat16,
            device="cuda",
            seed=555,
        )
        gate1 = torch.randn((3, 12, 16, 1), dtype=torch.float32, device="cuda")
        out1, lse1 = _compiled_fn(q1, kc1, vc1, cl1, ke1, ve1, sinks, gate1, 127)
        # Second call with different batch, seq_q, seq_extra, cache_cap, and window reuses 1 frame!
        q2, kc2, vc2, cl2, ke2, ve2 = _make_inputs(
            batch=4,
            seq_q=7,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            cache_cap=300,
            cache_lens=[10, 200, 700, 0],
            seq_extra=5,
            dtype=torch.bfloat16,
            device="cuda",
            seed=556,
        )
        gate2 = torch.randn((4, 7, 16, 1), dtype=torch.float32, device="cuda")
        out2, lse2 = _compiled_fn(q2, kc2, vc2, cl2, ke2, ve2, sinks, gate2, 255)
        assert cnt.frame_count == 1
        ref1, ref_lse1 = ring_kv_attention_reference(
            q1,
            kc1,
            vc1,
            cl1,
            k_extra=ke1,
            v_extra=ve1,
            sinks=sinks,
            attn_gate=gate1,
            is_causal=False,
            window_left=127,
            return_lse=True,
        )
        ref2, ref_lse2 = ring_kv_attention_reference(
            q2,
            kc2,
            vc2,
            cl2,
            k_extra=ke2,
            v_extra=ve2,
            sinks=sinks,
            attn_gate=gate2,
            is_causal=False,
            window_left=255,
            return_lse=True,
        )
        _assert_parity(out1, ref1, lse1, ref_lse1, dtype=torch.bfloat16)
        _assert_parity(out2, ref2, lse2, ref_lse2, dtype=torch.bfloat16)

        # Real Inductor fullgraph + dynamic lowering parity check
        inductor_fn = torch.compile(
            lambda q_, kc_, vc_, cl_, ke_, ve_, s_, g_, wl_: ring_kv_attention(
                q_,
                kc_,
                vc_,
                cl_,
                k_extra=ke_,
                v_extra=ve_,
                sinks=s_,
                attn_gate=g_,
                is_causal=False,
                window_left=wl_,
                return_lse=True,
            ),
            fullgraph=True,
            dynamic=True,
        )
        ind_out, ind_lse = inductor_fn(q1, kc1, vc1, cl1, ke1, ve1, sinks, gate1, 127)
        _assert_parity(ind_out, ref1, ind_lse, ref_lse1, dtype=torch.bfloat16)

        # CUDA/HIP Graph capture and replay with in-place updated cache_len (zero host syncs!)
        q_g, kc_g, vc_g, cl_g, ke_g, ve_g = _make_inputs(
            batch=1,
            seq_q=16,
            q_heads=32,
            kv_heads=2,
            head_dim=128,
            cache_cap=2048,
            cache_lens=[100],
            seq_extra=16,
            dtype=torch.bfloat16,
            device="cuda",
            seed=777,
        )
        # Warmup before capture
        _ = ring_kv_attention(q_g, kc_g, vc_g, cl_g, k_extra=ke_g, v_extra=ve_g, is_causal=False)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = ring_kv_attention(
                q_g, kc_g, vc_g, cl_g, k_extra=ke_g, v_extra=ve_g, is_causal=False
            )
        # Replay with cache_len updated past cache_cap (wrapped ring!)
        cl_g.fill_(3000)
        graph.replay()
        torch.cuda.synchronize()
        ref_g = ring_kv_attention_reference(
            q_g, kc_g, vc_g, cl_g, k_extra=ke_g, v_extra=ve_g, is_causal=False
        )
        _assert_parity(out_g, ref_g, dtype=torch.bfloat16)


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize(
    ("weight_kind", "head_dim", "q_heads", "kv_heads", "seq_q", "group_size"),
    [
        # Decode/verify fused last-CTA paths across D=64/128/256, dynamic INT8, static INT8, Trellis
        ("int8_dyn", 128, 32, 2, 1, 256),
        ("int8_static", 128, 32, 2, 16, 64),
        ("int8_static", 128, 32, 2, 16, 256),
        ("trellis", 128, 32, 2, 16, 256),
        ("trellis", 256, 16, 4, 8, 256),
        ("int8_dyn", 64, 8, 2, 4, 64),
        # Non-power-of-2 q_heads stride-64 path (exercises g_valid masking in stride64 quant)
        ("int8_dyn", 128, 6, 2, 4, 256),
        # Large token count (>16) exercising parallel convrot_quantize_head_*_kernel path
        ("int8_dyn", 128, 8, 2, 24, 64),
        ("int8_dyn", 128, 8, 2, 24, 256),
        # Wide-group fallback (D=64 with gs=256) and unquantized prepare_for
        ("int8_dyn", 64, 8, 2, 4, 256),
        ("float", 128, 8, 2, 4, 0),
    ],
)
def test_gpu_prepare_for_fused_epilogue_and_linear_parity(
    weight_kind: str,
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    seq_q: int,
    group_size: int,
) -> None:
    """Verify fused prepare_for= epilogue parity, launch paths, and downstream ops.linear output."""
    batch = 2 if seq_q <= 8 else 1
    in_features = q_heads * head_dim
    cache_cap = 256
    cache_lens = [0, 310] if batch == 2 else [310]
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        cache_cap=cache_cap,
        cache_lens=cache_lens,
        seq_extra=8,
        dtype=torch.bfloat16,
        device="cuda",
        seed=900 + head_dim + group_size,
    )
    g = torch.Generator(device="cpu").manual_seed(901)
    sinks = torch.randn((q_heads,), generator=g, dtype=torch.float32).cuda() * 0.2
    gate = torch.randn((batch, seq_q, q_heads, head_dim), generator=g, dtype=torch.bfloat16).cuda()
    w_hp = (torch.randn((256, in_features), generator=g) * 0.05).to(torch.bfloat16).cuda()
    if weight_kind == "int8_dyn":
        o_w: torch.Tensor = ConvRotInt8Tensor.from_hp(w_hp, group_size=group_size)
    elif weight_kind == "int8_static":
        o_w = ConvRotInt8Tensor.from_hp(
            w_hp,
            group_size=group_size,
            act_per_tensor_scale=torch.tensor(0.05, dtype=torch.float32, device="cuda"),
        )
    elif weight_kind == "trellis":
        o_w = make_trellis_2d(
            256,
            in_features,
            block_size=256,
            group_size=group_size,
            code_bits=4.0,
            dtype=torch.bfloat16,
            device="cuda",
            seed=902 + head_dim + group_size,
        )
    else:
        o_w = w_hp

    with torch.inference_mode():
        with capture_triton_launches() as launches:
            prep, got_lse = ring_kv_attention(
                q,
                kc,
                vc,
                cl,
                k_extra=ke,
                v_extra=ve,
                sinks=sinks,
                attn_gate=gate,
                is_causal=True,
                window_left=200,
                return_lse=True,
                prepare_for=o_w,
            )
        assert isinstance(prep, PreparedActivation)
        names = list(launches)
        plan = plan_convrot_head_epilogue(
            batch=batch,
            seq_q=seq_q,
            q_heads=q_heads,
            head_dim=head_dim,
            group_size=group_size,
            has_input_scale=(weight_kind == "int8_static"),
            target=AcceleratorTarget.from_device(q.device),
        )
        if plan.use_fused:
            assert "convrot_int8_rotate_quantize_rows_kernel" not in names
            assert "ring_kv_split_reduce_kernel" in names
            if plan.needs_rot_buf and not plan.use_last_cta:
                expected_q = (
                    "convrot_quantize_head_stride64_kernel"
                    if plan.needs_stride64
                    else "convrot_quantize_head_groups_kernel"
                )
                assert names[-1] == expected_q
            else:
                assert names[-1] == "ring_kv_split_reduce_kernel"
        elif group_size > 0:
            assert "convrot_int8_rotate_quantize_rows_kernel" in names
        else:
            assert "convrot_int8_rotate_quantize_rows_kernel" not in names
            assert "convrot_quantize_head_groups_kernel" not in names
            assert "convrot_quantize_head_stride64_kernel" not in names

        ref_prep, ref_lse = ring_kv_attention_reference(
            q,
            kc,
            vc,
            cl,
            k_extra=ke,
            v_extra=ve,
            sinks=sinks,
            attn_gate=gate,
            is_causal=True,
            window_left=200,
            return_lse=True,
            prepare_for=o_w,
        )
        assert isinstance(ref_prep, PreparedActivation)
        assert ref_prep.format == prep.format
        torch.testing.assert_close(got_lse, ref_lse, atol=2e-2, rtol=1e-2, equal_nan=True)
        torch.testing.assert_close(
            linear(prep, o_w).float(),
            linear(ref_prep, o_w).float(),
            atol=1e-1,
            rtol=1e-1,
        )


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_prepare_for_empty_and_direct_fallback() -> None:
    """Verify empty batch, zero-visible-keys, and 1-split direct wide-group ConvRot fallback."""
    o_w = make_trellis_2d(
        256,
        4096,
        block_size=256,
        group_size=256,
        code_bits=4.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=952,
    )
    g = torch.Generator(device="cpu").manual_seed(953)
    with torch.inference_mode():
        q0, kc0, vc0, cl0, _, _ = _make_inputs(
            batch=0, seq_q=4, q_heads=32, kv_heads=2, head_dim=128, cache_cap=64, device="cuda"
        )
        p0 = ring_kv_attention(q0, kc0, vc0, cl0, prepare_for=o_w)
        assert isinstance(p0, PreparedActivation)
        assert p0.data.shape == (0, 4, 4096)

        q_e, kc_e, vc_e, cl_e, _, _ = _make_inputs(
            batch=1,
            seq_q=4,
            q_heads=32,
            kv_heads=2,
            head_dim=128,
            cache_cap=64,
            cache_lens=[0],
            device="cuda",
        )
        prep_e, lse_e = ring_kv_attention(q_e, kc_e, vc_e, cl_e, return_lse=True, prepare_for=o_w)
        assert isinstance(prep_e, PreparedActivation)
        assert prep_e.scale is not None
        assert torch.all(prep_e.data == 0)
        assert torch.all(prep_e.scale == 0.0)
        assert torch.all(torch.isneginf(lse_e))

        # 1-split direct wide-group fallback (D=64, gs=256, no sinks/gate) skips split_reduce
        q_fb, kc_fb, vc_fb, cl_fb, _, _ = _make_inputs(
            batch=2,
            seq_q=4,
            q_heads=8,
            kv_heads=2,
            head_dim=64,
            cache_cap=64,
            cache_lens=[48, 80],
            device="cuda",
            seed=955,
        )
        w_fb = ConvRotInt8Tensor.from_hp(
            (torch.randn((256, 512), generator=g) * 0.05).to(torch.bfloat16).cuda(),
            group_size=256,
        )
        with capture_triton_launches() as fb_launches:
            prep_fb = ring_kv_attention(q_fb, kc_fb, vc_fb, cl_fb, prepare_for=w_fb)
        assert "ring_kv_split_reduce_kernel" not in fb_launches
        assert "convrot_int8_rotate_quantize_rows_kernel" in fb_launches
        ref_fb = ring_kv_attention_reference(q_fb, kc_fb, vc_fb, cl_fb, prepare_for=w_fb)
        torch.testing.assert_close(
            linear(prep_fb, w_fb).float(), linear(ref_fb, w_fb).float(), atol=1e-1, rtol=1e-1
        )


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_prepare_for_opcheck_compile_and_cuda_graph() -> None:
    """Verify opcheck, torch.compile(fullgraph=True, dynamic=True), and Graphs with prepare_for."""
    q, kc, vc, cl, ke, ve = _make_inputs(
        batch=1,
        seq_q=16,
        q_heads=32,
        kv_heads=2,
        head_dim=128,
        cache_cap=2048,
        cache_lens=[3000],
        seq_extra=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=950,
    )
    g = torch.Generator(device="cpu").manual_seed(951)
    gate = torch.randn((1, 16, 32, 128), generator=g, dtype=torch.bfloat16).cuda()
    o_w = make_trellis_2d(
        256,
        4096,
        block_size=256,
        group_size=256,
        code_bits=4.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=952,
    )
    static_scale = torch.tensor(0.05, dtype=torch.float32, device="cuda")

    with torch.inference_mode():
        # opcheck for both dynamic and static ConvRot schema paths
        for sc in (None, static_scale):
            torch.library.opcheck(
                torch.ops.piper_kernels.ring_kv_attention.default,
                (q, kc, vc, cl, ke, ve, None, gate, None, True, 2047, -1, True, 256, sc),
                test_utils=(
                    "test_schema",
                    "test_faketensor",
                    "test_autograd_registration",
                    "test_aot_dispatch_static",
                    "test_aot_dispatch_dynamic",
                ),
            )

        # Fullgraph dynamic compile: ring_kv_attention(..., prepare_for=o_w) -> ops.linear
        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
        def _compiled_step(
            q_: torch.Tensor,
            kc_: torch.Tensor,
            vc_: torch.Tensor,
            cl_: torch.Tensor,
            g_: torch.Tensor,
        ) -> torch.Tensor:
            prep_ = ring_kv_attention(
                q_, kc_, vc_, cl_, attn_gate=g_, is_causal=True, window_left=2047, prepare_for=o_w
            )
            return linear(prep_, o_w)

        q_a, kc_a, vc_a, cl_a, _, _ = _make_inputs(
            batch=3, seq_q=4, q_heads=32, kv_heads=2, head_dim=128, cache_cap=260, device="cuda"
        )
        g_a = torch.randn((3, 4, 32, 128), dtype=torch.bfloat16, device="cuda")
        q_b, kc_b, vc_b, cl_b, _, _ = _make_inputs(
            batch=5, seq_q=7, q_heads=32, kv_heads=2, head_dim=128, cache_cap=300, device="cuda"
        )
        g_b = torch.randn((5, 7, 32, 128), dtype=torch.bfloat16, device="cuda")
        _ = _compiled_step(q_a, kc_a, vc_a, cl_a, g_a)
        _ = _compiled_step(q_b, kc_b, vc_b, cl_b, g_b)
        assert cnt.frame_count == 1

        # Real Inductor fullgraph + dynamic lowering parity check for fused prepare_for -> linear
        inductor_step = torch.compile(
            lambda q_, kc_, vc_, cl_, g_: linear(
                ring_kv_attention(
                    q_,
                    kc_,
                    vc_,
                    cl_,
                    attn_gate=g_,
                    is_causal=True,
                    window_left=2047,
                    prepare_for=o_w,
                ),
                o_w,
            ),
            fullgraph=True,
            dynamic=True,
        )
        ind_y = inductor_step(q_a, kc_a, vc_a, cl_a, g_a)
        ref_y_prep = ring_kv_attention_reference(
            q_a, kc_a, vc_a, cl_a, attn_gate=g_a, is_causal=True, window_left=2047, prepare_for=o_w
        )
        torch.testing.assert_close(
            ind_y.float(), linear(ref_y_prep, o_w).float(), atol=1e-1, rtol=1e-1
        )

        # CUDA/HIP Graph capture + multi-replay (default & zero-memset GraphWorkspace ring!)
        ws = GraphWorkspace(q.device)
        for use_ws in (False, True):
            _ = linear(
                ring_kv_attention(
                    q, kc, vc, cl, attn_gate=gate, is_causal=True, window_left=2047, prepare_for=o_w
                ),
                o_w,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with ws if use_ws else contextlib.nullcontext(), torch.cuda.graph(graph):
                prep_g = ring_kv_attention(
                    q, kc, vc, cl, attn_gate=gate, is_causal=True, window_left=2047, prepare_for=o_w
                )
                out_g = linear(prep_g, o_w)
            for step in range(5):
                cl.fill_(3000 + step * 17)
                graph.replay()
            torch.cuda.synchronize()
            ref_g = ring_kv_attention_reference(
                q, kc, vc, cl, attn_gate=gate, is_causal=True, window_left=2047
            )
            expected_g = linear(prepare_input(ref_g.reshape(1, 16, 4096), o_w), o_w)
            torch.testing.assert_close(out_g.float(), expected_g.float(), atol=1e-1, rtol=1e-1)

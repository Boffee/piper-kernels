"""Contract, parity, compile, opcheck, and CUDA-graph tests for ``ops._sampling``."""

from __future__ import annotations

import math

import pytest
import torch
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.ops import speculative_verify, top_k_top_p_sample, vocab_topk
from piper_kernels.ops._sampling.reference import (
    philox4x32_10_uniforms,
    speculative_verify_reference,
    top_k_top_p_sample_reference,
    vocab_topk_reference,
)


def _gpu_available() -> bool:
    return torch.cuda.is_available()


def _pack_bool_mask(mask: torch.Tensor) -> torch.Tensor:
    """Pack ``bool[..., V]`` into XGrammar-style ``int32[..., ceil(V / 32)]``."""
    leading = mask.shape[:-1]
    vocab = mask.shape[-1]
    words = (vocab + 31) // 32
    pad = words * 32 - vocab
    flat = mask.reshape(-1, vocab)
    if pad > 0:
        flat = torch.cat(
            [flat, torch.zeros((flat.shape[0], pad), device=mask.device, dtype=torch.bool)], dim=-1
        )
    bits = flat.reshape(-1, words, 32).to(torch.int64)
    shifts = torch.arange(32, device=mask.device, dtype=torch.int64)
    packed = (bits << shifts).sum(dim=-1)
    packed = torch.where(packed >= (1 << 31), packed - (1 << 32), packed).to(torch.int32)
    return packed.reshape(*leading, words)


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor / validation contract tests
# ---------------------------------------------------------------------------


def test_cpu_rejection_and_autograd_rejection() -> None:
    logits = torch.randn(2, 64, dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        top_k_top_p_sample(logits)

    tlog = torch.randn(2, 4, 64, dtype=torch.float32)
    dt = torch.zeros(2, 3, dtype=torch.int64)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        speculative_verify(tlog, dt)

    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        vocab_topk(logits, 8)

    meta_grad = torch.empty(2, 64, device="meta", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        top_k_top_p_sample(meta_grad)
    with pytest.raises(RuntimeError, match="autograd"):
        vocab_topk(meta_grad, 8)

    meta_tlog = torch.empty(2, 4, 64, device="meta", dtype=torch.float32, requires_grad=True)
    meta_dt = torch.empty(2, 3, device="meta", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="autograd"):
        speculative_verify(meta_tlog, meta_dt)


def test_validation_error_contracts() -> None:
    logits = torch.empty(2, 64, device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="temperature"):
        top_k_top_p_sample(logits, temperature=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        top_k_top_p_sample(logits, top_k=-2)
    with pytest.raises(ValueError, match="top_p"):
        top_k_top_p_sample(logits, top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        top_k_top_p_sample(logits, top_p=1.1)
    with pytest.raises(ValueError, match="min_p"):
        top_k_top_p_sample(logits, min_p=-0.01)
    with pytest.raises(ValueError, match="repetition_penalty"):
        top_k_top_p_sample(logits, repetition_penalty=0.0)
    with pytest.raises(ValueError, match="pos"):
        top_k_top_p_sample(logits, pos=-1)
    with pytest.raises(ValueError, match="frequency_penalty requires token_counts"):
        top_k_top_p_sample(logits, frequency_penalty=0.5)

    sm = torch.empty(2, 64, device="meta", dtype=torch.bool)
    tc = torch.empty(2, 64, device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="not both"):
        top_k_top_p_sample(logits, seen_mask=sm, token_counts=tc)

    si = torch.empty(2, device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="state_indices requires"):
        top_k_top_p_sample(logits, state_indices=si)

    bad_bm = torch.empty(2, 3, device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="token_bitmask"):
        top_k_top_p_sample(logits, token_bitmask=bad_bm)

    tlog = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16)
    dt = torch.empty(2, 3, device="meta", dtype=torch.int64)
    with pytest.raises(ValueError, match="draft_probs"):
        speculative_verify(tlog, dt, draft_probs=torch.empty(2, 2, 64, device="meta"))
    with pytest.raises(ValueError, match="valid_len"):
        speculative_verify(tlog, dt, valid_len=torch.empty(3, device="meta", dtype=torch.int32))
    with pytest.raises(ValueError, match="2-D"):
        speculative_verify(tlog, dt, logit_offsets=torch.empty(2, device="meta", dtype=torch.int32))
    with pytest.raises(TypeError, match="block_verification"):
        speculative_verify(tlog, dt, block_verification=1)  # type: ignore[arg-type]

    for bad_logits, bad_k in (
        (logits, 0),
        (logits, 65),
        (torch.empty(2, 128, device="meta", dtype=torch.bfloat16), 65),
        (torch.empty(2, 16, device="meta", dtype=torch.bfloat16), 17),
    ):
        with pytest.raises(ValueError, match=r"min\(vocab_size, 64\)"):
            vocab_topk(bad_logits, bad_k)
    with pytest.raises(TypeError, match="k must be an integer"):
        vocab_topk(logits, True)
    with pytest.raises(ValueError, match="at least 1 dimension"):
        vocab_topk(torch.empty((), device="meta", dtype=torch.bfloat16), 1)
    with pytest.raises(ValueError, match="dtype"):
        vocab_topk(torch.empty(2, 64, device="meta", dtype=torch.int32), 4)


def test_logit_transform_validation_contracts() -> None:
    logits = torch.empty(2, 64, device="meta", dtype=torch.bfloat16)
    tlog = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16)
    dt = torch.empty(2, 3, device="meta", dtype=torch.int64)
    for kw_name in ("logit_scale", "logit_softcap"):
        for bad_val in (0.0, -1.0, math.inf, -math.inf, math.nan):
            with pytest.raises(ValueError, match=f"{kw_name} must be finite and positive"):
                top_k_top_p_sample(logits, **{kw_name: bad_val})
            with pytest.raises(ValueError, match=f"{kw_name} must be finite and positive"):
                vocab_topk(logits, 8, **{kw_name: bad_val})
            with pytest.raises(ValueError, match=f"{kw_name} must be finite and positive"):
                speculative_verify(tlog, dt, **{kw_name: bad_val})
        for bad_type in (True, False, 1j, torch.empty((), device="meta", dtype=torch.float32)):
            with pytest.raises(TypeError, match=f"{kw_name} must be finite and positive"):
                top_k_top_p_sample(logits, **{kw_name: bad_type})  # type: ignore[arg-type]
            with pytest.raises(TypeError, match=f"{kw_name} must be finite and positive"):
                vocab_topk(logits, 8, **{kw_name: bad_type})  # type: ignore[arg-type]
            with pytest.raises(TypeError, match=f"{kw_name} must be finite and positive"):
                speculative_verify(tlog, dt, **{kw_name: bad_type})  # type: ignore[arg-type]


def test_meta_and_fake_tensor_tracing() -> None:
    logits = torch.empty(2, 3, 128, device="meta", dtype=torch.bfloat16)
    tok = top_k_top_p_sample(logits, top_k=20, top_p=0.9)
    assert tok.shape == (2, 3)
    assert tok.dtype is torch.int64
    assert tok.device.type == "meta"

    tok2, prob2 = top_k_top_p_sample(logits, return_probs=True)
    assert tok2.shape == (2, 3)
    assert prob2.shape == (2, 3)
    assert prob2.dtype is torch.float32

    tlog = torch.empty(4, 5, 128, device="meta", dtype=torch.bfloat16)
    dt = torch.empty(4, 4, device="meta", dtype=torch.int32)
    ot, na, nt = speculative_verify(tlog, dt)
    assert ot.shape == (4, 5)
    assert ot.dtype is torch.int64
    assert na.shape == (4,)
    assert na.dtype is torch.int32
    assert nt.shape == (4,)
    assert nt.dtype is torch.int64

    ragged_tlog = torch.empty(11, 128, device="meta", dtype=torch.bfloat16)
    offsets = torch.empty(4, device="meta", dtype=torch.int32)
    ot_r, na_r, nt_r = speculative_verify(
        ragged_tlog, dt, logit_offsets=offsets, block_verification=True
    )
    assert ot_r.shape == (4, 5)
    assert na_r.shape == (4,)
    assert nt_r.shape == (4,)

    tv, ti = vocab_topk(logits, 16)
    assert tv.shape == (2, 3, 16)
    assert tv.dtype is torch.bfloat16
    assert ti.shape == (2, 3, 16)
    assert ti.dtype is torch.int64
    assert tv.device.type == "meta"

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        f_logits = torch.empty(3, 256, device="cuda", dtype=torch.bfloat16)
        f_tok, f_prob = top_k_top_p_sample(f_logits, top_k=16, return_probs=True)
        assert f_tok.shape == (3,)
        assert f_prob.shape == (3,)

        f_tv, f_ti = vocab_topk(f_logits, 16)
        assert f_tv.shape == (3, 16)
        assert f_tv.dtype is torch.bfloat16
        assert f_ti.shape == (3, 16)
        assert f_ti.dtype is torch.int64

        f_tlog = torch.empty(3, 4, 256, device="cuda", dtype=torch.bfloat16)
        f_dt = torch.empty(3, 3, device="cuda", dtype=torch.int64)
        f_ot, f_na, f_nt = speculative_verify(f_tlog, f_dt, block_verification=True)
        assert f_ot.shape == (3, 4)
        assert f_na.shape == (3,)
        assert f_nt.shape == (3,)


def test_logit_transform_meta_and_fake_tensor_tracing() -> None:
    logits = torch.empty(2, 3, 128, device="meta", dtype=torch.bfloat16)
    tlog = torch.empty(4, 5, 128, device="meta", dtype=torch.bfloat16)
    dt = torch.empty(4, 4, device="meta", dtype=torch.int32)

    tok_sc = top_k_top_p_sample(logits, top_k=20, logit_scale=0.5, logit_softcap=30.0)
    assert tok_sc.shape == (2, 3)
    tv, ti = vocab_topk(logits, 16, logit_scale=0.5, logit_softcap=30.0)
    assert tv.shape == (2, 3, 16)
    assert ti.shape == (2, 3, 16)
    ot_sc, na_sc, nt_sc = speculative_verify(tlog, dt, logit_scale=0.5, logit_softcap=30.0)
    assert ot_sc.shape == (4, 5)
    assert na_sc.shape == (4,)
    assert nt_sc.shape == (4,)

    with FakeTensorMode(shape_env=ShapeEnv()):
        f_logits = torch.empty(3, 256, device="cuda", dtype=torch.bfloat16)
        f_tok, f_prob = top_k_top_p_sample(
            f_logits, top_k=16, return_probs=True, logit_scale=0.5, logit_softcap=30.0
        )
        assert f_tok.shape == (3,)
        assert f_prob.shape == (3,)
        f_tv, f_ti = vocab_topk(f_logits, 16, logit_scale=0.5, logit_softcap=30.0)
        assert f_tv.shape == (3, 16)
        assert f_ti.shape == (3, 16)
        f_tlog = torch.empty(3, 4, 256, device="cuda", dtype=torch.bfloat16)
        f_dt = torch.empty(3, 3, device="cuda", dtype=torch.int64)
        f_ot, f_na, f_nt = speculative_verify(
            f_tlog, f_dt, block_verification=True, logit_scale=0.5, logit_softcap=30.0
        )
        assert f_ot.shape == (3, 4)
        assert f_na.shape == (3,)
        assert f_nt.shape == (3,)


def test_reference_philox_and_empty_batch() -> None:
    s = torch.tensor([0, 42, -1, 1 << 60], dtype=torch.int64)
    p = torch.tensor([0, 1, 7, 1 << 33], dtype=torch.int64)
    u0, u1 = philox4x32_10_uniforms(s, p)
    assert bool(((u0 >= 0.0) & (u0 < 1.0)).all())
    assert bool(((u1 >= 0.0) & (u1 < 1.0)).all())
    assert not torch.equal(u0, u1)

    empty_logits = torch.empty(0, 64, dtype=torch.float32)
    ids, probs = top_k_top_p_sample_reference(empty_logits, return_probs=True)
    assert ids.shape == (0,)
    assert probs.shape == (0,)

    tv_empty, ti_empty = vocab_topk_reference(empty_logits, 8)
    assert tv_empty.shape == (0, 8)
    assert ti_empty.shape == (0, 8)


# ---------------------------------------------------------------------------
# GPU parity, launch verification, compile, opcheck, and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize(
    ("dtype", "vocab_size"),
    [
        (torch.bfloat16, 1),
        (torch.float16, 17),
        (torch.float32, 64),
        (torch.bfloat16, 1025),
        (torch.float16, 4096),
        (torch.bfloat16, 151936),
        (torch.float32, 151936),
    ],
)
def test_gpu_sample_fast_path_parity_and_launches(dtype: torch.dtype, vocab_size: int) -> None:
    torch.manual_seed(100 + vocab_size)
    logits = torch.randn(4, vocab_size, device="cuda", dtype=dtype)
    logits_orig = logits.clone()

    # Greedy (T = 0): verifies argmax + raw T=1 softmax prob + 2-launch path (no compact/fallback).
    with capture_triton_launches() as launches_g:
        tok_g, prob_g = top_k_top_p_sample(
            logits, temperature=0.0, seed=7, pos=3, return_probs=True
        )
    ref_tok_g, ref_prob_g = top_k_top_p_sample_reference(
        logits, temperature=0.0, seed=7, pos=3, return_probs=True
    )
    assert torch.equal(tok_g, ref_tok_g)
    torch.testing.assert_close(prob_g, ref_prob_g, atol=1e-5, rtol=1e-5)
    assert "sampling_vocab_stats_kernel" in launches_g
    assert "sampling_vocab_reduce_kernel" in launches_g
    assert "sampling_vocab_compact_kernel" not in launches_g
    assert "sampling_sample_fallback_kernel" not in launches_g

    # Bounded top_k = 20 + top_p = 0.8 + min_p = 0.05: 2 launches only, bit-exact token parity.
    with capture_triton_launches() as launches_s:
        tok_s, prob_s = top_k_top_p_sample(
            logits,
            temperature=0.7,
            top_k=20,
            top_p=0.8,
            min_p=0.05,
            seed=42,
            pos=19,
            return_probs=True,
        )
    ref_tok_s, ref_prob_s = top_k_top_p_sample_reference(
        logits,
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        min_p=0.05,
        seed=42,
        pos=19,
        return_probs=True,
    )
    assert torch.equal(tok_s, ref_tok_s)
    torch.testing.assert_close(prob_s, ref_prob_s, atol=1e-5, rtol=1e-5)
    assert "sampling_vocab_top64_kernel" in launches_s
    assert torch.equal(logits, logits_orig)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_sample_fallback_unbounded_ties_and_all_neginf() -> None:
    torch.manual_seed(202)
    # 1. Flat logits with top_k=None, top_p=0.95 -> forces fallback exact binary search.
    flat = torch.randn(6, 4096, device="cuda", dtype=torch.float32) * 0.05
    with capture_triton_launches() as launches:
        tok, prob = top_k_top_p_sample(
            flat, temperature=1.0, top_k=None, top_p=0.95, seed=123, pos=4, return_probs=True
        )
    rtok, rprob = top_k_top_p_sample_reference(
        flat, temperature=1.0, top_k=None, top_p=0.95, seed=123, pos=4, return_probs=True
    )
    assert "sampling_sample_fallback_kernel" in launches
    assert torch.equal(tok, rtok)
    torch.testing.assert_close(prob, rprob, atol=1e-5, rtol=1e-5)

    # 2. Large top_k > 64 (top_k=128) + top_p=0.9 + min_p=0.01.
    tok2, prob2 = top_k_top_p_sample(
        flat,
        temperature=1.0,
        top_k=128,
        top_p=0.9,
        min_p=0.01,
        seed=456,
        pos=9,
        return_probs=True,
    )
    rtok2, rprob2 = top_k_top_p_sample_reference(
        flat,
        temperature=1.0,
        top_k=128,
        top_p=0.9,
        min_p=0.01,
        seed=456,
        pos=9,
        return_probs=True,
    )
    assert torch.equal(tok2, rtok2)
    torch.testing.assert_close(prob2, rprob2, atol=1e-5, rtol=1e-5)

    # 3. Constant / tied logits (exercises exact lowest-ID tie quotas in fast path & fallback).
    tied = torch.zeros(4, 2048, device="cuda", dtype=torch.float32)
    for tk in (1, 20, 150, None):
        for tp in (0.25, 0.75, 1.0):
            t_out, p_out = top_k_top_p_sample(
                tied, temperature=1.0, top_k=tk, top_p=tp, seed=77, pos=11, return_probs=True
            )
            rt_out, rp_out = top_k_top_p_sample_reference(
                tied, temperature=1.0, top_k=tk, top_p=tp, seed=77, pos=11, return_probs=True
            )
            assert torch.equal(t_out, rt_out), f"tied mismatch tk={tk} tp={tp}"
            torch.testing.assert_close(p_out, rp_out, atol=1e-5, rtol=1e-5)

    # 4. All -inf row (fully masked) produces deterministic token 0, prob 0.0 without NaN.
    masked = torch.full((2, 128), -float("inf"), device="cuda", dtype=torch.float32)
    tm, pm = top_k_top_p_sample(masked, temperature=0.8, top_k=16, return_probs=True)
    assert tm.tolist() == [0, 0]
    assert pm.tolist() == [0.0, 0.0]


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_sample_penalties_bitmask_state_indices_and_batch_invariance() -> None:
    torch.manual_seed(303)
    batch, slots, vocab = 8, 12, 2053
    logits = torch.randn(batch, vocab, device="cuda", dtype=torch.bfloat16)

    # Grammar bitmask: allow ~25% of tokens per row, guarantee at least 1 allowed.
    allowed_bool = torch.rand(batch, vocab, device="cuda") < 0.25
    allowed_bool[:, 5] = True
    bitmask = _pack_bool_mask(allowed_bool)
    bitmask_orig = bitmask.clone()

    # Persistent pool with state_indices including -1 (skip penalties for those slots).
    seen_bool = torch.rand(slots, vocab, device="cuda") < 0.3
    seen_packed = _pack_bool_mask(seen_bool)
    counts = torch.randint(0, 5, (slots, vocab), device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([11, -1, 3, 0, -1, 7, 2, 9], device="cuda", dtype=torch.int32)

    # Heterogeneous continuous-batching per-row controls (mix greedy, top_k, unbounded top_p).
    temps = torch.tensor([0.0, 0.7, 1.0, 0.0, 0.9, 1.2, 0.5, 0.8], device="cuda")
    top_ks = torch.tensor([0, 20, 0, 10, 64, 150, 5, 32], device="cuda", dtype=torch.int32)
    top_ps = torch.tensor([1.0, 0.8, 0.95, 1.0, 0.9, 0.92, 0.7, 0.0], device="cuda")
    min_ps = torch.tensor([0.0, 0.05, 0.0, 0.0, 0.1, 0.02, 0.0, 0.0], device="cuda")
    pres = torch.tensor([1.5, 1.5, 0.0, 0.8, 1.2, 0.5, 0.0, 1.0], device="cuda")
    freq = torch.tensor([0.2, 0.0, 0.3, 0.1, 0.0, 0.4, 0.0, 0.2], device="cuda")
    rep = torch.tensor([1.2, 1.0, 1.1, 1.3, 1.0, 1.15, 1.0, 1.05], device="cuda")
    seeds = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], device="cuda", dtype=torch.int64)
    positions = torch.tensor([0, 5, 12, 3, 99, 1, 7, 42], device="cuda", dtype=torch.int64)

    # 1. bool seen_mask vs bit-packed int32 seen_mask vs reference.
    tok_b, prob_b = top_k_top_p_sample(
        logits,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        presence_penalty=pres,
        repetition_penalty=rep,
        seen_mask=seen_bool,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    tok_p, prob_p = top_k_top_p_sample(
        logits,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        presence_penalty=pres,
        repetition_penalty=rep,
        seen_mask=seen_packed,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    rtok_b, rprob_b = top_k_top_p_sample_reference(
        logits,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        presence_penalty=pres,
        repetition_penalty=rep,
        seen_mask=seen_packed,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    assert torch.equal(tok_b, tok_p)
    assert torch.equal(tok_b, rtok_b)
    torch.testing.assert_close(prob_b, prob_p, atol=0.0, rtol=0.0)
    torch.testing.assert_close(prob_b, rprob_b, atol=1e-5, rtol=1e-5)
    assert torch.equal(bitmask, bitmask_orig)

    # 2. token_counts with presence + frequency + repetition penalties.
    tok_c, prob_c = top_k_top_p_sample(
        logits,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        presence_penalty=pres,
        frequency_penalty=freq,
        repetition_penalty=rep,
        token_counts=counts,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    rtok_c, rprob_c = top_k_top_p_sample_reference(
        logits,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        presence_penalty=pres,
        frequency_penalty=freq,
        repetition_penalty=rep,
        token_counts=counts,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    assert torch.equal(tok_c, rtok_c)
    torch.testing.assert_close(prob_c, rprob_c, atol=1e-5, rtol=1e-5)

    # 3. Batch-order invariance for OpenAI seed under continuous batching!
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], device="cuda", dtype=torch.int64)
    tok_perm = top_k_top_p_sample(
        logits[perm],
        temperature=temps[perm],
        top_k=top_ks[perm],
        top_p=top_ps[perm],
        min_p=min_ps[perm],
        presence_penalty=pres[perm],
        frequency_penalty=freq[perm],
        repetition_penalty=rep[perm],
        token_counts=counts,
        state_indices=state_indices[perm],
        token_bitmask=bitmask[perm],
        seed=seeds[perm],
        pos=positions[perm],
    )
    assert torch.equal(tok_perm, tok_c[perm])


def _pack_ragged_verify_inputs(
    target_logits: torch.Tensor,
    bitmask: torch.Tensor,
    valid_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ragged_rows = []
    ragged_bm = []
    offsets_list = []
    cursor = 0
    for b in range(target_logits.shape[0]):
        vl = int(valid_len[b].item())
        if vl < 0:
            offsets_list.append(0)
            continue
        offsets_list.append(cursor)
        ragged_rows.append(target_logits[b, : vl + 1])
        ragged_bm.append(bitmask[b, : vl + 1])
        cursor += vl + 1
    return (
        torch.cat(ragged_rows, dim=0),
        torch.cat(ragged_bm, dim=0),
        torch.tensor(offsets_list, device=target_logits.device, dtype=torch.int32),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("use_draft_probs", [False, True])
@pytest.mark.parametrize("top_k", [20, None])
def test_gpu_speculative_verify_padded_ragged_valid_len_and_intra_round_penalties(
    use_draft_probs: bool, top_k: int | None
) -> None:
    torch.manual_seed(404 + int(use_draft_probs) * 10 + (0 if top_k is None else top_k))
    batch, num_draft, vocab = 6, 4, 3077
    scale = 0.08 if top_k is None else 1.0
    target_logits = torch.randn(batch, num_draft + 1, vocab, device="cuda", dtype=torch.bfloat16)
    target_logits = (target_logits.float() * scale).to(torch.bfloat16)

    # Mix: exact match drafts, random drafts, out-of-range draft ID (-1), valid_len 0 and -1.
    draft_tokens = torch.randint(0, vocab, (batch, num_draft), device="cuda", dtype=torch.int64)
    draft_tokens[0, 0] = target_logits[0, 0].argmax()
    draft_tokens[0, 1] = target_logits[0, 1].argmax()
    draft_tokens[1, 0] = target_logits[1, 0].argmax()
    draft_tokens[2, 0] = -1  # invalid draft token must be cleanly rejected
    valid_len = torch.tensor([4, 2, 3, 0, -1, 1], device="cuda", dtype=torch.int32)

    draft_probs: torch.Tensor | None = None
    if use_draft_probs:
        draft_probs = torch.softmax(
            torch.randn(batch, num_draft, vocab, device="cuda", dtype=torch.float32) * scale,
            dim=-1,
        ).to(torch.bfloat16)

    temps = torch.tensor([0.0, 0.8, 0.9, 0.7, 0.8, 0.0], device="cuda")
    seen_bool = torch.rand(10, vocab, device="cuda") < 0.1
    # Force draft_tokens[0, 0] and draft_tokens[1, 0] UNSEEN pre-round to test intra-round penalty!
    seen_bool[:, int(draft_tokens[0, 0].item())] = False
    seen_bool[:, int(draft_tokens[1, 0].item())] = False
    seen_packed = _pack_bool_mask(seen_bool)
    state_indices = torch.tensor([0, 3, -1, 5, 7, 2], device="cuda", dtype=torch.int32)

    allowed = torch.rand(batch, num_draft + 1, vocab, device="cuda") < 0.6
    allowed[:, :, 0] = True
    bitmask = _pack_bool_mask(allowed)
    seeds = torch.tensor([1, 2, 3, 4, 5, 6], device="cuda", dtype=torch.int64)
    positions = torch.tensor([10, 20, 30, 40, 50, 60], device="cuda", dtype=torch.int64)

    ot, na, nt = speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        temperature=temps,
        top_k=top_k,
        top_p=0.92,
        min_p=0.02,
        presence_penalty=1.5,
        repetition_penalty=1.1,
        seen_mask=seen_packed,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
    )
    rot, rna, rnt = speculative_verify_reference(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        temperature=temps,
        top_k=top_k,
        top_p=0.92,
        min_p=0.02,
        presence_penalty=1.5,
        repetition_penalty=1.1,
        seen_mask=seen_packed,
        state_indices=state_indices,
        token_bitmask=bitmask,
        seed=seeds,
        pos=positions,
    )
    assert torch.equal(ot, rot), f"ot mismatch:\n{ot}\nvs\n{rot}"
    assert torch.equal(na, rna)
    assert torch.equal(nt, rnt)

    # Inactive slot b=4 (valid_len == -1) must output all -1 and num_accepted == 0.
    assert na[4].item() == 0
    assert nt[4].item() == -1
    assert bool((ot[4] == -1).all())

    # Active K=0 slot b=3 (valid_len == 0) must match top_k_top_p_sample BIT-FOR-BIT!
    direct_tok = top_k_top_p_sample(
        target_logits[3:4, 0],
        temperature=temps[3:4],
        top_k=top_k,
        top_p=0.92,
        min_p=0.02,
        presence_penalty=1.5,
        repetition_penalty=1.1,
        seen_mask=seen_packed,
        state_indices=state_indices[3:4],
        token_bitmask=bitmask[3:4, 0],
        seed=seeds[3:4],
        pos=positions[3:4],
    )
    assert na[3].item() == 0
    assert nt[3].item() == direct_tok[0].item()
    assert ot[3, 0].item() == direct_tok[0].item()

    # Ragged 2-D target_logits + logit_offsets must produce IDENTICAL results to padded 3-D!
    ragged_logits, ragged_bitmask, logit_offsets = _pack_ragged_verify_inputs(
        target_logits, bitmask, valid_len
    )

    ot_r, na_r, nt_r = speculative_verify(
        ragged_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        temperature=temps,
        top_k=top_k,
        top_p=0.92,
        min_p=0.02,
        presence_penalty=1.5,
        repetition_penalty=1.1,
        seen_mask=seen_packed,
        state_indices=state_indices,
        token_bitmask=ragged_bitmask,
        seed=seeds,
        pos=positions,
    )
    assert torch.equal(ot_r, ot)
    assert torch.equal(na_r, na)
    assert torch.equal(nt_r, nt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_intra_round_presence_penalty_flips_step1() -> None:
    """Verify step j=1 penalizes draft_tokens[b, 0] even when pre-round seen_mask is None."""
    # Step 0 favors token 7; step 1 has token 7 slightly above token 9 (gap 0.5 < penalty 2.0).
    tlog = torch.full((1, 3, 64), -10.0, device="cuda", dtype=torch.float32)
    tlog[0, 0, 7] = 5.0
    tlog[0, 1, 7] = 5.0
    tlog[0, 1, 9] = 4.5
    tlog[0, 2, 11] = 5.0
    # Draft proposes [7, 7]: step 0 accepts 7; at step 1, intra-round presence_penalty=2.0
    # drops token 7 from 5.0 to 3.0 < 4.5, so step 1 MUST reject 7 and emit 9!
    dt = torch.tensor([[7, 7]], device="cuda", dtype=torch.int64)
    ot, na, nt = speculative_verify(tlog, dt, temperature=0.0, presence_penalty=2.0)
    assert na.tolist() == [1]
    assert nt.tolist() == [9]
    assert ot.tolist() == [[7, 9, -1]]


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("use_draft_probs", [False, True])
def test_gpu_speculative_verify_is_statistically_lossless(use_draft_probs: bool) -> None:
    """Monte Carlo verification that Leviathan/Chen preserves exact target distribution p(x)."""
    # 4-token distribution over V=64 so empirical frequencies converge tightly.
    n_trials = 40000
    vocab = 64
    base_logits = torch.full((vocab,), -100.0, device="cuda", dtype=torch.float32)
    base_logits[:4] = torch.tensor([1.2, 0.7, 0.2, -0.3], device="cuda")
    target_p = torch.softmax(base_logits, dim=0)[:4]

    tlog = base_logits.view(1, 1, vocab).expand(n_trials, 2, vocab).contiguous()
    pos = torch.arange(n_trials, device="cuda", dtype=torch.int64)

    if use_draft_probs:
        # Deliberately mismatched draft distribution over tokens 0..3.
        q_small = torch.tensor([0.15, 0.45, 0.25, 0.15], device="cuda", dtype=torch.float32)
        q_full = torch.zeros((vocab,), device="cuda", dtype=torch.float32)
        q_full[:4] = q_small
        # Sample draft tokens from q using an independent seed.
        floor = torch.tensor(-100.0, device="cuda")
        draft_logits = torch.where(q_full > 0, torch.log(q_full), floor)
        dt = top_k_top_p_sample(
            draft_logits.unsqueeze(0).expand(n_trials, vocab),
            temperature=1.0,
            seed=9999,
            pos=pos,
        ).unsqueeze(1)
        dprobs = q_full.view(1, 1, vocab).expand(n_trials, 1, vocab)
    else:
        # Greedy / Dirac draft always proposes token 1 (not even the argmax!).
        dt = torch.ones((n_trials, 1), device="cuda", dtype=torch.int64)
        dprobs = None

    ot, _, _ = speculative_verify(tlog, dt, dprobs, temperature=1.0, seed=12345, pos=pos)
    emitted_step0 = ot[:, 0]
    counts = torch.bincount(emitted_step0, minlength=4)[:4].float() / n_trials
    torch.testing.assert_close(counts, target_p, atol=0.015, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_custom_ops_pass_opcheck() -> None:
    torch.manual_seed(505)
    logits = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    temps = torch.tensor([0.0, 0.8, 1.0], device="cuda", dtype=torch.float32)
    seeds = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int64)
    torch.library.opcheck(
        torch.ops.piper_kernels.top_k_top_p_sample.default,
        (logits,),
        {
            "temperature_tensor": temps,
            "top_k": 20,
            "top_p": 0.9,
            "min_p": 0.05,
            "seed_tensor": seeds,
        },
        test_utils=("test_schema", "test_faketensor"),
    )

    tlog = torch.randn(3, 4, 256, device="cuda", dtype=torch.bfloat16)
    dt = torch.randint(0, 256, (3, 3), device="cuda", dtype=torch.int64)
    vl = torch.tensor([3, 1, 0], device="cuda", dtype=torch.int32)
    torch.library.opcheck(
        torch.ops.piper_kernels.speculative_verify.default,
        (tlog, dt),
        {
            "valid_len": vl,
            "temperature_tensor": temps,
            "top_k": 20,
            "top_p": 0.9,
            "seed_tensor": seeds,
            "block_verification": True,
        },
        test_utils=("test_schema", "test_faketensor"),
    )

    dp = torch.softmax(torch.randn(3, 3, 256, device="cuda", dtype=torch.float32), dim=-1)
    torch.library.opcheck(
        torch.ops.piper_kernels.speculative_verify.default,
        (tlog, dt, dp),
        {
            "valid_len": vl,
            "temperature_tensor": temps,
            "top_k": 20,
            "top_p": 0.9,
            "seed_tensor": seeds,
            "block_verification": True,
        },
        test_utils=("test_schema", "test_faketensor"),
    )

    for k_chk in (1, 16, 64):
        torch.library.opcheck(
            torch.ops.piper_kernels.vocab_topk.default,
            (logits, k_chk),
            test_utils=("test_schema", "test_faketensor"),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_torch_compile_fullgraph_dynamic_and_cudagraph_replay() -> None:
    torch.manual_seed(606)

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_sample(x: torch.Tensor, temp: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return top_k_top_p_sample(x, temperature=temp, top_k=20, top_p=0.9, seed=7, pos=pos)

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_verify(
        tlog: torch.Tensor, dt: torch.Tensor, vl: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return speculative_verify(
            tlog, dt, valid_len=vl, temperature=0.8, top_k=20, top_p=0.9, seed=7, pos=pos
        )

    for b, v in ((2, 512), (5, 1024)):
        x = torch.randn(b, v, device="cuda", dtype=torch.bfloat16)
        t = torch.full((b,), 0.7, device="cuda", dtype=torch.float32)
        p = torch.arange(b, device="cuda", dtype=torch.int64)
        out = _compiled_sample(x, t, p)
        ref = top_k_top_p_sample_reference(x, temperature=t, top_k=20, top_p=0.9, seed=7, pos=p)
        assert torch.equal(out, ref)

        tlog = torch.randn(b, 4, v, device="cuda", dtype=torch.bfloat16)
        dt = torch.randint(0, v, (b, 3), device="cuda", dtype=torch.int64)
        vl = torch.full((b,), 3, device="cuda", dtype=torch.int32)
        ot, na, nt = _compiled_verify(tlog, dt, vl, p)
        rot, rna, rnt = speculative_verify_reference(
            tlog, dt, valid_len=vl, temperature=0.8, top_k=20, top_p=0.9, seed=7, pos=p
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)

    # CUDA Graph capture & replay with dynamic in-place control mutations (no recapture!).
    b_g, k_g, v_g = 4, 3, 4096
    x_buf = torch.randn(b_g, v_g, device="cuda", dtype=torch.bfloat16)
    tlog_buf = torch.randn(b_g, k_g + 1, v_g, device="cuda", dtype=torch.bfloat16)
    dt_buf = torch.randint(0, v_g, (b_g, k_g), device="cuda", dtype=torch.int64)
    temp_buf = torch.full((b_g,), 0.8, device="cuda", dtype=torch.float32)
    vl_buf = torch.tensor([3, 2, 1, 0], device="cuda", dtype=torch.int32)
    pos_buf = torch.zeros((b_g,), device="cuda", dtype=torch.int64)

    # Warm up Triton compilation outside graph capture.
    top_k_top_p_sample(x_buf, temperature=temp_buf, top_k=20, top_p=0.9, seed=13, pos=pos_buf)
    speculative_verify(
        tlog_buf,
        dt_buf,
        valid_len=vl_buf,
        temperature=temp_buf,
        top_k=20,
        top_p=0.9,
        seed=13,
        pos=pos_buf,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_tok = top_k_top_p_sample(
            x_buf, temperature=temp_buf, top_k=20, top_p=0.9, seed=13, pos=pos_buf
        )
        g_ot, g_na, g_nt = speculative_verify(
            tlog_buf,
            dt_buf,
            valid_len=vl_buf,
            temperature=temp_buf,
            top_k=20,
            top_p=0.9,
            seed=13,
            pos=pos_buf,
        )
    torch.cuda.synchronize()

    # Replay 1: switch batch to mixed greedy + stochastic, advance pos, flip valid_len (incl. -1).
    x_buf.copy_(torch.randn_like(x_buf))
    tlog_buf.copy_(torch.randn_like(tlog_buf))
    dt_buf[:, 0] = tlog_buf[:, 0].argmax(dim=-1)
    temp_buf.copy_(torch.tensor([0.0, 0.9, 0.0, 0.7], device="cuda"))
    vl_buf.copy_(torch.tensor([3, 1, -1, 0], device="cuda", dtype=torch.int32))
    pos_buf.add_(10)
    graph.replay()
    torch.cuda.synchronize()

    exp_tok = top_k_top_p_sample_reference(
        x_buf, temperature=temp_buf, top_k=20, top_p=0.9, seed=13, pos=pos_buf
    )
    exp_ot, exp_na, exp_nt = speculative_verify_reference(
        tlog_buf,
        dt_buf,
        valid_len=vl_buf,
        temperature=temp_buf,
        top_k=20,
        top_p=0.9,
        seed=13,
        pos=pos_buf,
    )
    assert torch.equal(g_tok, exp_tok)
    assert torch.equal(g_ot, exp_ot)
    assert torch.equal(g_na, exp_na)
    assert torch.equal(g_nt, exp_nt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_vocab_topk_and_block_verify_torch_compile() -> None:
    torch.manual_seed(607)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def _compiled_topk_k1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return vocab_topk(x, 1)

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_topk_fast(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return vocab_topk(x, 16)

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_verify_block(
        tlog: torch.Tensor,
        dt: torch.Tensor,
        dp: torch.Tensor,
        vl: torch.Tensor,
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return speculative_verify(
            tlog,
            dt,
            dp,
            valid_len=vl,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            seed=7,
            pos=pos,
            block_verification=True,
        )

    for b, v in ((2, 512), (5, 1024)):
        x = torch.randn(b, v, device="cuda", dtype=torch.bfloat16)
        p = torch.arange(b, device="cuda", dtype=torch.int64)
        for compiled_fn, k_val in ((_compiled_topk_k1, 1), (_compiled_topk_fast, 16)):
            tv, ti = compiled_fn(x)
            rtv, rti = vocab_topk_reference(x, k_val)
            assert torch.equal(tv, rtv)
            assert torch.equal(ti, rti)

        tlog = torch.randn(b, 4, v, device="cuda", dtype=torch.bfloat16)
        dt = torch.randint(0, v, (b, 3), device="cuda", dtype=torch.int64)
        dp = torch.softmax(torch.randn(b, 3, v, device="cuda", dtype=torch.float32), dim=-1)
        vl = torch.full((b,), 3, device="cuda", dtype=torch.int32)
        bot, bna, bnt = _compiled_verify_block(tlog, dt, dp, vl, p)
        rbot, rbna, rbnt = speculative_verify_reference(
            tlog,
            dt,
            dp,
            valid_len=vl,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            seed=7,
            pos=p,
            block_verification=True,
        )
        assert torch.equal(bot, rbot)
        assert torch.equal(bna, rbna)
        assert torch.equal(bnt, rbnt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_vocab_topk_and_block_verify_cudagraph() -> None:
    torch.manual_seed(608)
    b_g, k_g, v_g = 4, 3, 4096
    x_buf = torch.randn(b_g, v_g, device="cuda", dtype=torch.bfloat16)
    tlog_buf = torch.randn(b_g, k_g + 1, v_g, device="cuda", dtype=torch.bfloat16)
    dt_buf = torch.randint(0, v_g, (b_g, k_g), device="cuda", dtype=torch.int64)
    dp_buf = torch.softmax(torch.randn(b_g, k_g, v_g, device="cuda", dtype=torch.float32), dim=-1)
    temp_buf = torch.full((b_g,), 0.8, device="cuda", dtype=torch.float32)
    vl_buf = torch.tensor([3, 2, 1, 0], device="cuda", dtype=torch.int32)
    pos_buf = torch.zeros((b_g,), device="cuda", dtype=torch.int64)
    verify_kw = {
        "valid_len": vl_buf,
        "temperature": temp_buf,
        "top_k": 20,
        "top_p": 0.9,
        "seed": 13,
        "pos": pos_buf,
        "block_verification": True,
    }

    vocab_topk(x_buf, 16)
    speculative_verify(tlog_buf, dt_buf, dp_buf, **verify_kw)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_tv, g_ti = vocab_topk(x_buf, 16)
        g_bot, g_bna, g_bnt = speculative_verify(tlog_buf, dt_buf, dp_buf, **verify_kw)
    torch.cuda.synchronize()

    x_buf.copy_(torch.randn_like(x_buf))
    tlog_buf.copy_(torch.randn_like(tlog_buf))
    dt_buf[:, 0] = tlog_buf[:, 0].argmax(dim=-1)
    dp_buf.copy_(
        torch.softmax(torch.randn(b_g, k_g, v_g, device="cuda", dtype=torch.float32), dim=-1)
    )
    temp_buf.copy_(torch.tensor([0.0, 0.9, 0.0, 0.7], device="cuda"))
    vl_buf.copy_(torch.tensor([3, 1, -1, 0], device="cuda", dtype=torch.int32))
    pos_buf.add_(10)
    graph.replay()
    torch.cuda.synchronize()

    exp_tv, exp_ti = vocab_topk_reference(x_buf, 16)
    exp_bot, exp_bna, exp_bnt = speculative_verify_reference(tlog_buf, dt_buf, dp_buf, **verify_kw)
    assert torch.equal(g_tv, exp_tv)
    assert torch.equal(g_ti, exp_ti)
    assert torch.equal(g_bot, exp_bot)
    assert torch.equal(g_bna, exp_bna)
    assert torch.equal(g_bnt, exp_bnt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("with_draft_probs", [False, True])
def test_gpu_speculative_verify_fully_masked_steps_emit_zero(with_draft_probs: bool) -> None:
    torch.manual_seed(707)
    # Row 0: step 0 all -inf; Row 1: step 0..1 exact match, bonus step 2 masked via token_bitmask.
    b, k, v = 2, 2, 128
    tlog = torch.full((b, k + 1, v), -10.0, device="cuda", dtype=torch.float32)
    tlog[0, :, :] = float("-inf")
    tlog[1, 0, 5] = 20.0
    tlog[1, 1, 9] = 20.0
    tlog[1, 2, 13] = 20.0
    dt = torch.tensor([[3, 4], [5, 9]], device="cuda", dtype=torch.int64)
    bm_words = (v + 31) // 32
    bitmask = torch.full((b, k + 1, bm_words), -1, device="cuda", dtype=torch.int32)
    bitmask[1, 2, :] = 0  # Fully mask bonus step of row 1.
    dp = (
        torch.full((b, k, v), 1.0 / v, device="cuda", dtype=torch.float32)
        if with_draft_probs
        else None
    )

    ot, na, nt = speculative_verify(
        tlog, dt, dp, temperature=1.0, top_k=16, token_bitmask=bitmask, seed=19, pos=3
    )
    rot, rna, rnt = speculative_verify_reference(
        tlog, dt, dp, temperature=1.0, top_k=16, token_bitmask=bitmask, seed=19, pos=3
    )
    assert torch.equal(ot, rot)
    assert torch.equal(na, rna)
    assert torch.equal(nt, rnt)
    assert nt.tolist() == [0, 0]


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_int64_out_of_range_draft_ids_do_not_alias() -> None:
    # 1. V=1 with draft_tokens = 2**32 (low 32 bits == 0): must reject on fast and fallback paths.
    tlog_v1 = torch.zeros((1, 2, 1), device="cuda", dtype=torch.float32)
    dt_v1 = torch.tensor([[1 << 32]], device="cuda", dtype=torch.int64)
    for top_k in (1, None):
        ot, na, nt = speculative_verify(tlog_v1, dt_v1, temperature=1.0, top_k=top_k, seed=5, pos=1)
        rot, rna, rnt = speculative_verify_reference(
            tlog_v1, dt_v1, temperature=1.0, top_k=top_k, seed=5, pos=1
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)
        assert na.item() == 0
        assert nt.item() == 0

    # 2. Fallback path (flat logits, V=512, top_k=None, top_p=0.99) with draft_id = (1 << 32) + 7.
    tlog_fb = torch.zeros((1, 2, 512), device="cuda", dtype=torch.float32)
    dt_fb = torch.tensor([[(1 << 32) + 7]], device="cuda", dtype=torch.int64)
    ot_fb, na_fb, nt_fb = speculative_verify(
        tlog_fb, dt_fb, temperature=1.0, top_k=None, top_p=0.99, seed=11, pos=2
    )
    rot_fb, rna_fb, rnt_fb = speculative_verify_reference(
        tlog_fb, dt_fb, temperature=1.0, top_k=None, top_p=0.99, seed=11, pos=2
    )
    assert torch.equal(ot_fb, rot_fb)
    assert torch.equal(na_fb, rna_fb)
    assert torch.equal(nt_fb, rnt_fb)
    assert na_fb.item() == 0

    # 3. Intra-round penalty must not penalize token 0 when step 0 proposed 2**32.
    tlog_pen = torch.full((1, 3, 64), -10.0, device="cuda", dtype=torch.float32)
    tlog_pen[0, 0, 0] = 20.0
    tlog_pen[0, 1, 0] = 5.0
    tlog_pen[0, 1, 1] = 2.0
    dt_pen = torch.tensor([[1 << 32, 0]], device="cuda", dtype=torch.int64)
    ot_p, na_p, nt_p = speculative_verify(tlog_pen, dt_pen, temperature=0.0, presence_penalty=10.0)
    rot_p, rna_p, rnt_p = speculative_verify_reference(
        tlog_pen, dt_pen, temperature=0.0, presence_penalty=10.0
    )
    assert torch.equal(ot_p, rot_p)
    assert torch.equal(na_p, rna_p)
    assert torch.equal(nt_p, rnt_p)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_torch_compile_handles_unsigned_uint64_scalar_seed() -> None:
    torch.manual_seed(808)
    uint64_seed = (1 << 64) - 1

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_sample(x: torch.Tensor) -> torch.Tensor:
        return top_k_top_p_sample(x, temperature=0.8, top_k=20, top_p=0.9, seed=uint64_seed, pos=3)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def _compiled_verify(
        tlog: torch.Tensor, dt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return speculative_verify(
            tlog, dt, temperature=0.8, top_k=20, top_p=0.9, seed=uint64_seed, pos=3
        )

    logits = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    tok_c = _compiled_sample(logits)
    tok_e = top_k_top_p_sample(
        logits, temperature=0.8, top_k=20, top_p=0.9, seed=uint64_seed, pos=3
    )
    assert torch.equal(tok_c, tok_e)

    tlog = torch.randn(4, 4, 256, device="cuda", dtype=torch.bfloat16)
    dt = torch.randint(0, 256, (4, 3), device="cuda", dtype=torch.int64)
    ot_c, na_c, nt_c = _compiled_verify(tlog, dt)
    ot_e, na_e, nt_e = speculative_verify(
        tlog, dt, temperature=0.8, top_k=20, top_p=0.9, seed=uint64_seed, pos=3
    )
    assert torch.equal(ot_c, ot_e)
    assert torch.equal(na_c, na_e)
    assert torch.equal(nt_c, nt_e)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_extreme_int64_valid_len_and_large_logit_gaps() -> None:
    torch.manual_seed(909)
    b, k, v = 4, 3, 256
    tlog = torch.randn((b, k + 1, v), device="cuda", dtype=torch.float32)
    # Row 0: extreme dynamic range (1e30 vs -1e30) exercising histogram gap clamping.
    tlog[0, :, :] = -1.0e30
    tlog[0, :, 5] = 1.0e30
    dt = torch.randint(0, v, (b, k), device="cuda", dtype=torch.int64)
    dt[0, :] = 5
    # Extreme int64 valid_len values that would wrap sign/value if narrowed to int32 first.
    vl = torch.tensor([(1 << 63) - 1, -(1 << 32), -(1 << 63), 1], device="cuda", dtype=torch.int64)

    for temp in (0.0, 0.8):
        ot, na, nt = speculative_verify(
            tlog, dt, valid_len=vl, temperature=temp, top_k=20, top_p=0.9, seed=17, pos=4
        )
        rot, rna, rnt = speculative_verify_reference(
            tlog, dt, valid_len=vl, temperature=temp, top_k=20, top_p=0.9, seed=17, pos=4
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)
        assert na[0].item() == k
        assert na[1].item() == 0
        assert nt[1].item() == -1
        assert na[2].item() == 0
        assert nt[2].item() == -1


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_online_hist_shift_extreme_logits_and_repeated_draft_penalties() -> None:
    torch.manual_seed(910)
    # 1. Late-vocab spike (+25 nats in final tile) tests online histogram anchor shift-merge.
    v_spike = 16384
    spike = torch.randn(3, v_spike, device="cuda", dtype=torch.float32) * 0.5
    spike[:, -1] = 25.0
    spike[:, -2] = 24.7
    spike[:, -3] = 24.4
    spike[:, 4096] = 24.2
    tok_sp, prob_sp = top_k_top_p_sample(
        spike, temperature=0.8, top_k=16, top_p=0.9, seed=31, pos=5, return_probs=True
    )
    rtok_sp, rprob_sp = top_k_top_p_sample_reference(
        spike, temperature=0.8, top_k=16, top_p=0.9, seed=31, pos=5, return_probs=True
    )
    assert torch.equal(tok_sp, rtok_sp)
    torch.testing.assert_close(prob_sp, rprob_sp, atol=1e-5, rtol=1e-5)

    # 2. Extreme logit magnitude (|g_max| > 1e5) safely guards lattice precision via fallback.
    for offset in (2.5e5, -2.5e5):
        ext = torch.randn(2, 4096, device="cuda", dtype=torch.float32) + offset
        tok_e, prob_e = top_k_top_p_sample(
            ext, temperature=1.0, top_k=16, top_p=0.9, seed=17, pos=2, return_probs=True
        )
        rtok_e, rprob_e = top_k_top_p_sample_reference(
            ext, temperature=1.0, top_k=16, top_p=0.9, seed=17, pos=2, return_probs=True
        )
        assert torch.equal(tok_e, rtok_e)
        torch.testing.assert_close(prob_e, rprob_e, atol=1e-5, rtol=1e-5)

    # 3. Repeated draft tokens must apply presence/repetition idempotently, frequency cumulatively.
    b, k, v = 2, 4, 4096
    tlog = torch.randn(b, k + 1, v, device="cuda", dtype=torch.float32)
    tlog[:, :, 7] += 4.0
    dt = torch.tensor([[7, 7, 7, 7], [7, 13, 7, 13]], device="cuda", dtype=torch.int64)
    seen_bool = torch.zeros(b, v, device="cuda", dtype=torch.bool)
    seen_bool[1, 7] = True
    seen_packed = _pack_bool_mask(seen_bool)
    counts = seen_bool.to(torch.int32)

    for kwargs in (
        {"presence_penalty": 2.0, "repetition_penalty": 1.4},
        {"presence_penalty": 2.0, "repetition_penalty": 1.4, "seen_mask": seen_packed},
        {
            "presence_penalty": 1.5,
            "repetition_penalty": 1.3,
            "frequency_penalty": 0.7,
            "token_counts": counts,
        },
    ):
        ot, na, nt = speculative_verify(
            tlog,
            dt,
            temperature=torch.tensor([0.7, 0.9], device="cuda"),
            top_k=torch.tensor(20, device="cuda", dtype=torch.int32),
            top_p=torch.tensor([0.85, 0.95], device="cuda"),
            min_p=torch.tensor(0.02, device="cuda"),
            seed=torch.tensor([11, 22], device="cuda", dtype=torch.int64),
            pos=torch.tensor(3, device="cuda", dtype=torch.int64),
            **kwargs,
        )
        rot, rna, rnt = speculative_verify_reference(
            tlog,
            dt,
            temperature=torch.tensor([0.7, 0.9], device="cuda"),
            top_k=torch.tensor(20, device="cuda", dtype=torch.int32),
            top_p=torch.tensor([0.85, 0.95], device="cuda"),
            min_p=torch.tensor(0.02, device="cuda"),
            seed=torch.tensor([11, 22], device="cuda", dtype=torch.int64),
            pos=torch.tensor(3, device="cuda", dtype=torch.int64),
            **kwargs,
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_extreme_temperatures_and_lattice_boundary_parity() -> None:
    # 1. Positive temperatures < 1e-30 (e.g. 1e-35) must not clamp inv_t to 1e30.
    logits_tiny = torch.tensor(
        [[0.0, 1e-35], [0.0, 1e-35], [0.0, 1e-35]], device="cuda", dtype=torch.float32
    )
    for temp in (1e-35, torch.tensor([1e-35, 1e-37, 0.5], device="cuda", dtype=torch.float32)):
        for pos in range(4):
            tok, prob = top_k_top_p_sample(
                logits_tiny, temperature=temp, seed=42, pos=pos, return_probs=True
            )
            rtok, rprob = top_k_top_p_sample_reference(
                logits_tiny, temperature=temp, seed=42, pos=pos, return_probs=True
            )
            assert torch.equal(tok, rtok)
            torch.testing.assert_close(prob, rprob, atol=1e-5, rtol=1e-5)

    # Verify tiny temperature on fallback path (V=512 flat ties + 1e-35 peak) and verify op.
    logits_fb = torch.zeros((2, 512), device="cuda", dtype=torch.float32)
    logits_fb[:, 7] = 1e-35
    tok_fb, prob_fb = top_k_top_p_sample(
        logits_fb, temperature=1e-35, top_k=None, top_p=0.99, seed=9, pos=1, return_probs=True
    )
    rtok_fb, rprob_fb = top_k_top_p_sample_reference(
        logits_fb, temperature=1e-35, top_k=None, top_p=0.99, seed=9, pos=1, return_probs=True
    )
    assert torch.equal(tok_fb, rtok_fb)
    torch.testing.assert_close(prob_fb, rprob_fb, atol=1e-5, rtol=1e-5)

    tlog = torch.zeros((2, 3, 2), device="cuda", dtype=torch.float32)
    tlog[:, :, 1] = 1e-35
    dt = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    dp = torch.full((2, 2, 2), 0.5, device="cuda", dtype=torch.float32)
    for use_dp in (None, dp):
        ot, na, nt = speculative_verify(tlog, dt, use_dp, temperature=1e-35, seed=17, pos=2)
        rot, rna, rnt = speculative_verify_reference(
            tlog, dt, use_dp, temperature=1e-35, seed=17, pos=2
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)

    # 2. Very large temperature (> 1e30) with -inf masked logits must not produce NaN.
    logits_huge_t = torch.tensor(
        [[1.0, 2.0, float("-inf"), 3.0]], device="cuda", dtype=torch.float32
    )
    tok_h, prob_h = top_k_top_p_sample(
        logits_huge_t, temperature=1e35, seed=3, pos=0, return_probs=True
    )
    rtok_h, rprob_h = top_k_top_p_sample_reference(
        logits_huge_t, temperature=1e35, seed=3, pos=0, return_probs=True
    )
    assert torch.equal(tok_h, rtok_h)
    torch.testing.assert_close(prob_h, rprob_h, atol=1e-5, rtol=1e-5)

    # 3. Chunks straddling the -1e5 lattice guard (e.g. -100001.1 vs g_max=-99999.0).
    straddle = torch.full((2, 16384), -100001.1, device="cuda", dtype=torch.float32)
    straddle[:, 100] = -100000.6
    straddle[:, -3] = -99999.5
    straddle[:, -2] = -99999.2
    straddle[:, -1] = -99999.0
    tok_s, prob_s = top_k_top_p_sample(
        straddle, temperature=1.0, top_k=16, top_p=0.9, seed=21, pos=4, return_probs=True
    )
    rtok_s, rprob_s = top_k_top_p_sample_reference(
        straddle, temperature=1.0, top_k=16, top_p=0.9, seed=21, pos=4, return_probs=True
    )
    assert torch.equal(tok_s, rtok_s)
    torch.testing.assert_close(prob_s, rprob_s, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_confident_llm_logits_partial_compaction_and_one_hot_early_exit() -> None:
    """Cover #625 confident real-LLM distributions, reduce early exit, and partial compaction."""
    torch.manual_seed(625)
    vocab = 16384

    # 1. 1-hot dominated confident logits (reduce early exit across k=20, k=100, k=None, T=0.1).
    conf_1hot = torch.randn(4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    conf_1hot[:, 0] = 26.0
    conf_1hot[:, 1:6] = torch.tensor(
        [22.0, 19.0, 16.0, 13.0, 10.0], device="cuda", dtype=torch.bfloat16
    )
    for kw in (
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.05},
        {"temperature": 0.1, "top_k": 20, "top_p": 0.9, "min_p": 0.0},
        {"temperature": 1.0, "top_k": None, "top_p": 0.95, "min_p": 0.0},
        {"temperature": 0.7, "top_k": 100, "top_p": 1.0, "min_p": 0.05},
        {"temperature": 0.7, "top_k": 1, "top_p": 1.0, "min_p": 0.0},
    ):
        tok, prob = top_k_top_p_sample(conf_1hot, seed=42, pos=5, return_probs=True, **kw)
        rtok, rprob = top_k_top_p_sample_reference(
            conf_1hot, seed=42, pos=5, return_probs=True, **kw
        )
        assert torch.equal(tok, rtok), f"1-hot mismatch for {kw}"
        torch.testing.assert_close(prob, rprob, atol=1e-5, rtol=1e-5)

    # 2. Multi-token confident logits (4 tokens within 15.75 nats, p_0 < top_p -> partial compact).
    conf_multi = torch.randn(4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    conf_multi[:, 0] = 26.0
    conf_multi[:, 1:4] = torch.tensor([25.6, 25.2, 24.5], device="cuda", dtype=torch.bfloat16)
    for kw in (
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.05},
        {"temperature": 1.0, "top_k": None, "top_p": 0.95, "min_p": 0.0},
        {"temperature": 0.7, "top_k": 100, "top_p": 0.8, "min_p": 0.05},
        {"temperature": 0.7, "top_k": 20, "top_p": 1.0, "min_p": 0.05},
        # Tiny min_p below exp(-15.75) must NOT falsely resolve in top-64 partial compaction!
        {"temperature": 1.0, "top_k": None, "top_p": 1.0, "min_p": 1e-8},
        {"temperature": 1.0, "top_k": 20, "top_p": 1.0, "min_p": 1e-8},
        # Pure top_k with >15.75-nat gap (exercises radix fallback).
        {"temperature": 0.7, "top_k": 20, "top_p": 1.0, "min_p": 0.0},
        {"temperature": 0.3, "top_k": 50, "top_p": 1.0, "min_p": 0.0},
    ):
        tok, prob = top_k_top_p_sample(conf_multi, seed=77, pos=9, return_probs=True, **kw)
        rtok, rprob = top_k_top_p_sample_reference(
            conf_multi, seed=77, pos=9, return_probs=True, **kw
        )
        assert torch.equal(tok, rtok), f"conf_multi mismatch for {kw}"
        torch.testing.assert_close(prob, rprob, atol=1e-5, rtol=1e-5)

    # 3. Knife-edge top_p boundary under partial compaction:
    # token 0 = 26.0, token 1 = 26.0 - ln(4) -> p_0 = 0.800000 exactly without tail,
    # while 18 tokens just past 15.75 nats push p_0 strictly < 0.8 so token 1 MUST survive!
    knife = torch.full((4, vocab), -30.0, device="cuda", dtype=torch.float32)
    knife[:, 0] = 26.0
    knife[:, 1] = 26.0 - float(torch.log(torch.tensor(4.0)).item())
    knife[:, 2:20] = 10.15  # gap = 15.85 nats -> falls into bin 63 overflow
    for pos in range(6):
        tok_k, prob_k = top_k_top_p_sample(
            knife,
            temperature=1.0,
            top_k=20,
            top_p=0.8,
            min_p=0.0,
            seed=19,
            pos=pos,
            return_probs=True,
        )
        rtok_k, rprob_k = top_k_top_p_sample_reference(
            knife,
            temperature=1.0,
            top_k=20,
            top_p=0.8,
            min_p=0.0,
            seed=19,
            pos=pos,
            return_probs=True,
        )
        assert torch.equal(tok_k, rtok_k), f"knife-edge mismatch at pos={pos}"
        torch.testing.assert_close(prob_k, rprob_k, atol=1e-5, rtol=1e-5)

    # 4. Bin-cliff partial compaction: 4 confident tokens in bin 0 + 400 tokens in bin 12 (>256).
    cliff = torch.full((2, vocab), -20.0, device="cuda", dtype=torch.float32)
    cliff[:, :4] = torch.tensor([10.0, 9.7, 9.4, 9.1], device="cuda")
    cliff[:, 4:404] = 6.9
    for tk, tp, mp in ((20, 0.85, 0.05), (None, 0.9, 0.0), (100, 0.9, 0.05)):
        tok_c, prob_c = top_k_top_p_sample(
            cliff,
            temperature=1.0,
            top_k=tk,
            top_p=tp,
            min_p=mp,
            seed=31,
            pos=2,
            return_probs=True,
        )
        rtok_c, rprob_c = top_k_top_p_sample_reference(
            cliff,
            temperature=1.0,
            top_k=tk,
            top_p=tp,
            min_p=mp,
            seed=31,
            pos=2,
            return_probs=True,
        )
        assert torch.equal(tok_c, rtok_c)
        torch.testing.assert_close(prob_c, rprob_c, atol=1e-5, rtol=1e-5)

    # 5. speculative_verify on 1-hot (resolved=3) and multi-token partial compaction,
    # including unnormalized draft_probs > 1.0 that reject the sole 1-hot token.
    tlog = torch.randn(2, 4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    tlog[0, :, 0] = 26.0
    tlog[0, :, 1:6] = torch.tensor(
        [22.0, 19.0, 16.0, 13.0, 10.0], device="cuda", dtype=torch.bfloat16
    )
    tlog[1, :, 0] = 26.0
    tlog[1, :, 1:4] = torch.tensor([25.6, 25.2, 24.5], device="cuda", dtype=torch.bfloat16)
    dt = torch.tensor([[0, 7, 0], [0, 1, 2]], device="cuda", dtype=torch.int64)
    dp = torch.full((2, 3, vocab), 1e-4, device="cuda", dtype=torch.bfloat16)
    dp[0, 0, 0] = 2.0  # forces rejection of 1-hot argmax token 0 with zero residual!
    dp[1, :, :4] = 0.25
    for use_dp in (None, dp):
        ot, na, nt = speculative_verify(
            tlog, dt, use_dp, temperature=0.8, top_k=20, top_p=0.9, min_p=0.05, seed=55, pos=3
        )
        rot, rna, rnt = speculative_verify_reference(
            tlog, dt, use_dp, temperature=0.8, top_k=20, top_p=0.9, min_p=0.05, seed=55, pos=3
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_fallback_radix_and_large_topk_parity(dtype: torch.dtype) -> None:
    """Cover #626 forced fallbacks: top_k=100/400 radix+4-way and flat top_p dual-bracket."""
    torch.manual_seed(626 + (0 if dtype is torch.bfloat16 else 1 if dtype is torch.float16 else 2))
    vocab = 8192
    flat = (torch.randn(6, vocab, device="cuda", dtype=torch.float32) * 0.5).to(dtype)

    # 1. top_k=100 & top_k=400 (radix + 4-way), top_k=None (dual bracket + 4-way).
    for kw in (
        {"temperature": 1.5, "top_k": 100, "top_p": 0.98, "min_p": 0.0},
        {"temperature": 1.5, "top_k": 100, "top_p": 1.0, "min_p": 0.0},
        {"temperature": 1.5, "top_k": 400, "top_p": 0.98, "min_p": 0.0},
        {"temperature": 1.5, "top_k": 400, "top_p": 1.0, "min_p": 0.02},
        {"temperature": 1.0, "top_k": None, "top_p": 0.95, "min_p": 0.0},
        {"temperature": 1.0, "top_k": None, "top_p": 0.25, "min_p": 0.0},
    ):
        tok, prob = top_k_top_p_sample(flat, seed=123, pos=4, return_probs=True, **kw)
        rtok, rprob = top_k_top_p_sample_reference(flat, seed=123, pos=4, return_probs=True, **kw)
        assert torch.equal(tok, rtok), f"fallback mismatch dtype={dtype} kw={kw}"
        torch.testing.assert_close(prob, rprob, atol=1e-5, rtol=1e-5)

    # 2. Mixed continuous batch: fast-path rows + k=100 poison + k=400 + flat top_p + greedy.
    temps = torch.tensor([0.7, 1.5, 1.5, 1.0, 0.0, 0.8], device="cuda", dtype=torch.float32)
    top_ks = torch.tensor([20, 100, 400, 0, 20, 1], device="cuda", dtype=torch.int32)
    top_ps = torch.tensor([0.8, 0.98, 0.95, 0.95, 1.0, 0.9], device="cuda", dtype=torch.float32)
    min_ps = torch.tensor([0.05, 0.0, 0.01, 0.0, 0.0, 0.0], device="cuda", dtype=torch.float32)
    tok_m, prob_m = top_k_top_p_sample(
        flat,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        seed=88,
        pos=12,
        return_probs=True,
    )
    rtok_m, rprob_m = top_k_top_p_sample_reference(
        flat,
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        min_p=min_ps,
        seed=88,
        pos=12,
        return_probs=True,
    )
    assert torch.equal(tok_m, rtok_m)
    torch.testing.assert_close(prob_m, rprob_m, atol=1e-5, rtol=1e-5)

    # 3. speculative_verify forced fallback: k=100, k=400, and k=None.
    tlog = (torch.randn(3, 4, vocab, device="cuda", dtype=torch.float32) * 0.5).to(dtype)
    dt = torch.randint(0, vocab, (3, 3), device="cuda", dtype=torch.int64)
    dp = torch.softmax(
        torch.randn(3, 3, vocab, device="cuda", dtype=torch.float32) * 0.5, dim=-1
    ).to(dtype)
    for tk, tp in ((100, 0.98), (400, 0.98), (None, 0.95)):
        for use_dp in (None, dp):
            ot, na, nt = speculative_verify(
                tlog, dt, use_dp, temperature=1.5, top_k=tk, top_p=tp, seed=91, pos=6
            )
            rot, rna, rnt = speculative_verify_reference(
                tlog, dt, use_dp, temperature=1.5, top_k=tk, top_p=tp, seed=91, pos=6
            )
            assert torch.equal(ot, rot), (
                f"verify fb mismatch dtype={dtype} tk={tk} dp={use_dp is not None}"
            )
            assert torch.equal(na, rna)
            assert torch.equal(nt, rnt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_fallback_topp_multi_exponent_zero_cluster_convergence() -> None:
    """Ensure top_p fallback converges on FP32 logits clustered across many exponents near zero."""
    rows = [
        [4.0 ** (-i) for i in range(40)] + [0.0] * 360,
        [4.0 ** (-i) for i in range(60)] + [0.0] * 340,
        [0.0] * 40 + [-(4.0 ** (-(39 - i))) for i in range(40)] + [-1.0] * 320,
        (
            [4.0 ** (-i) for i in range(50)]
            + [0.0] * 10
            + [-(4.0 ** (-(49 - i))) for i in range(50)]
            + [-0.5] * 290
        ),
        [2.0 ** (-120 - i) for i in range(30)] + [0.0] * 370,
    ]
    # Add 1 extra zero token so uniform subnormals avoid an exact 380/400 == 0.95 FP32 cumsum tie.
    logits = torch.tensor([[*r, 0.0] for r in rows], device="cuda", dtype=torch.float32)

    for top_k in (None, 350):
        for pos in range(4):
            tok, prob = top_k_top_p_sample(
                logits,
                temperature=1.0,
                top_k=top_k,
                top_p=0.95,
                min_p=0.0,
                seed=42,
                pos=pos,
                return_probs=True,
            )
            rtok, rprob = top_k_top_p_sample_reference(
                logits,
                temperature=1.0,
                top_k=top_k,
                top_p=0.95,
                min_p=0.0,
                seed=42,
                pos=pos,
                return_probs=True,
            )
            assert torch.equal(tok, rtok), f"multi-exp mismatch top_k={top_k} pos={pos}"
            torch.testing.assert_close(prob, rprob, atol=1e-5, rtol=1e-5)

    # Also verify exact Codex 400-token row on both sample and speculative_verify.
    codex_row = torch.tensor([rows[0]], device="cuda", dtype=torch.float32)
    tok_c, prob_c = top_k_top_p_sample(
        codex_row,
        temperature=1.0,
        top_k=None,
        top_p=0.95,
        min_p=0.0,
        seed=42,
        pos=0,
        return_probs=True,
    )
    rtok_c, rprob_c = top_k_top_p_sample_reference(
        codex_row,
        temperature=1.0,
        top_k=None,
        top_p=0.95,
        min_p=0.0,
        seed=42,
        pos=0,
        return_probs=True,
    )
    assert torch.equal(tok_c, rtok_c)
    torch.testing.assert_close(prob_c, rprob_c, atol=1e-5, rtol=1e-5)

    tlog = codex_row.unsqueeze(1).expand(1, 3, -1).contiguous()
    dt = torch.tensor([[390, 10]], device="cuda", dtype=torch.int64)
    ot, na, nt = speculative_verify(
        tlog, dt, temperature=1.0, top_k=None, top_p=0.95, min_p=0.0, seed=42, pos=0
    )
    rot, rna, rnt = speculative_verify_reference(
        tlog, dt, temperature=1.0, top_k=None, top_p=0.95, min_p=0.0, seed=42, pos=0
    )
    assert torch.equal(ot, rot)
    assert torch.equal(na, rna)
    assert torch.equal(nt, rnt)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize(
    ("dtype", "vocab_size"),
    [
        (torch.bfloat16, 1),
        (torch.float16, 17),
        (torch.float32, 64),
        (torch.bfloat16, 1025),
        (torch.float16, 4096),
        (torch.bfloat16, 151936),
        (torch.float32, 151936),
    ],
)
def test_gpu_vocab_topk_fast_path_parity_and_launches(dtype: torch.dtype, vocab_size: int) -> None:
    torch.manual_seed(800 + vocab_size)
    logits = torch.randn(4, vocab_size, device="cuda", dtype=dtype)
    logits_orig = logits.clone()

    # k=1: 1-pass argmax path (stats + reduce only, no compaction or fallback).
    with capture_triton_launches() as launches_k1:
        v1, i1 = vocab_topk(logits, 1)
    rv1, ri1 = vocab_topk_reference(logits, 1)
    assert torch.equal(v1, rv1)
    assert torch.equal(i1, ri1)
    assert "sampling_topk_stats_kernel" in launches_k1
    assert "sampling_topk_reduce_kernel" in launches_k1
    assert "sampling_topk_compact_kernel" not in launches_k1
    assert "sampling_topk_top64_kernel" not in launches_k1
    assert "sampling_topk_fallback_kernel" not in launches_k1

    # k <= 64: 2-pass histogram-compacted fast path.
    for k in (5, 16, 64):
        if k > vocab_size:
            continue
        with capture_triton_launches() as launches_fk:
            vk, ik = vocab_topk(logits, k)
        rvk, rik = vocab_topk_reference(logits, k)
        assert torch.equal(vk, rvk)
        assert torch.equal(ik, rik)
        assert "sampling_topk_compact_kernel" in launches_fk
        assert "sampling_topk_top64_kernel" in launches_fk

    assert torch.equal(logits, logits_orig)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_vocab_topk_fallback_and_extremes() -> None:
    torch.manual_seed(801)

    # Extreme rows exercising ties, -inf, +inf, -0.0/+0.0, subnormals, sharp >16-nat gaps,
    # >1e5 values, and k == vocab_size in a single mixed batch + standalone calls.
    vocab = 2048
    mixed = torch.randn(8, vocab, device="cuda", dtype=torch.float32)
    mixed[1].zero_()  # >256 ties -> fallback
    mixed[2].fill_(float("-inf"))  # all -inf -> reduce early exit
    mixed[3].fill_(float("-inf"))
    mixed[3, 17] = 2.5
    mixed[3, 999] = -4.0  # < k finite values -> fallback including -inf lowest-ID ties
    mixed[4, :3] = 50.0  # sharp >15.75-nat gap -> fallback
    mixed[5, 5] = float("inf")
    mixed[5, 2] = float("inf")
    mixed[5, 100] = float("-inf")  # +inf ties -> fallback
    mixed[6].fill_(0.0)
    mixed[6, 0] = -0.0
    mixed[6, 1] = 0.0
    mixed[6, 2] = 1e-40
    mixed[6, 3] = -1e-40
    mixed[7, :2] = 1e7  # exceeds 1e5 lattice guard -> fallback
    for k in (1, 8, 16, 64):
        vals, ids = vocab_topk(mixed, k)
        rvals, rids = vocab_topk_reference(mixed, k)
        assert torch.equal(vals, rvals), f"mixed extreme vals mismatch k={k}"
        assert torch.equal(ids, rids), f"mixed extreme ids mismatch k={k}"

    # k == vocab_size <= 64 with ties and -inf.
    small = torch.tensor([[0.0, -float("inf"), 1.0, 0.0, float("inf")]], device="cuda")
    vs, is_ = vocab_topk(small, 5)
    rvs, ris = vocab_topk_reference(small, 5)
    assert torch.equal(vs, rvs)
    assert torch.equal(is_, ris)

    # Multi-chunk V=151,936 +inf mixtures across chunks (guards against +inf - +inf NaN bins).
    large_inf = torch.randn(4, 151_936, device="cuda", dtype=torch.bfloat16)
    large_inf[0, 12_345] = float("inf")
    large_inf[1, [10, 50_000, 150_000]] = float("inf")
    large_inf[2].fill_(float("inf"))
    large_inf[3, :5] = float("inf")
    large_inf[3, 5:] = float("-inf")
    for k in (1, 2, 16, 64):
        vl, il = vocab_topk(large_inf, k)
        rvl, ril = vocab_topk_reference(large_inf, k)
        assert torch.equal(vl, rvl)
        assert torch.equal(il, ril)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_vocab_topk_shapes_and_non_contiguous() -> None:
    torch.manual_seed(811)
    x_1d = torch.randn(512, device="cuda", dtype=torch.float16)
    v_1d, i_1d = vocab_topk(x_1d, 16)
    rv_1d, ri_1d = vocab_topk_reference(x_1d, 16)
    assert v_1d.shape == (16,)
    assert torch.equal(v_1d, rv_1d)
    assert torch.equal(i_1d, ri_1d)

    x_3d = torch.randn(2, 3, 256, device="cuda", dtype=torch.bfloat16)
    v_3d, i_3d = vocab_topk(x_3d, 16)
    rv_3d, ri_3d = vocab_topk_reference(x_3d, 16)
    assert v_3d.shape == (2, 3, 16)
    assert torch.equal(v_3d, rv_3d)
    assert torch.equal(i_3d, ri_3d)

    x_nc = torch.randn(128, 6, device="cuda", dtype=torch.float32).t()[:, ::2]
    assert not x_nc.is_contiguous()
    v_nc, i_nc = vocab_topk(x_nc, 16)
    rv_nc, ri_nc = vocab_topk_reference(x_nc, 16)
    assert torch.equal(v_nc, rv_nc)
    assert torch.equal(i_nc, ri_nc)

    x_empty = torch.empty(2, 0, 128, device="cuda", dtype=torch.bfloat16)
    v_e, i_e = vocab_topk(x_empty, 16)
    assert v_e.shape == (2, 0, 16)
    assert i_e.shape == (2, 0, 16)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_block_verification_parity_and_launches() -> None:
    torch.manual_seed(802)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        b, k, v = 4, 5, 2048
        tlog_fast = torch.randn(b, k + 1, v, device="cuda", dtype=dtype)
        tlog_fb = (torch.randn(b, k + 1, v, device="cuda", dtype=torch.float32) * 0.05).to(dtype)
        dt = torch.randint(0, v, (b, k), device="cuda", dtype=torch.int64)
        dp = torch.softmax(
            torch.randn(b, k, v, device="cuda", dtype=torch.float32) * 0.5, dim=-1
        ).to(dtype)

        # Dirac and K=1 dense block verification use 7 launches; K>1 dense adds block residual.
        with capture_triton_launches() as launches_dirac:
            ot, na, nt = speculative_verify(
                tlog_fast,
                dt,
                None,
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                seed=11,
                pos=3,
                block_verification=True,
            )
        assert "sampling_verify_fallback_thresholds_kernel" in launches_dirac
        assert "sampling_verify_block_residual_fallback_kernel" not in launches_dirac
        assert len(launches_dirac) == 7
        rot, rna, rnt = speculative_verify_reference(
            tlog_fast,
            dt,
            None,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            seed=11,
            pos=3,
            block_verification=True,
        )
        assert torch.equal(ot, rot)
        assert torch.equal(na, rna)
        assert torch.equal(nt, rnt)

        with capture_triton_launches() as launches_greedy:
            ot_g, na_g, nt_g = speculative_verify(
                tlog_fast, dt, dp, temperature=0.0, seed=11, pos=3, block_verification=True
            )
        assert "sampling_verify_fallback_thresholds_kernel" not in launches_greedy
        assert "sampling_verify_block_residual_fallback_kernel" not in launches_greedy
        rot_g, rna_g, rnt_g = speculative_verify_reference(
            tlog_fast, dt, dp, temperature=0.0, seed=11, pos=3, block_verification=True
        )
        assert torch.equal(ot_g, rot_g)
        assert torch.equal(na_g, rna_g)
        assert torch.equal(nt_g, rnt_g)

        with capture_triton_launches() as launches_k1:
            ot_k1, na_k1, nt_k1 = speculative_verify(
                tlog_fb[:, :2],
                dt[:, :1],
                dp[:, :1],
                temperature=1.0,
                top_k=None,
                top_p=0.95,
                seed=23,
                pos=5,
                block_verification=True,
            )
        assert "sampling_verify_block_residual_fallback_kernel" not in launches_k1
        assert len(launches_k1) == 7
        rot_k1, rna_k1, rnt_k1 = speculative_verify_reference(
            tlog_fb[:, :2],
            dt[:, :1],
            dp[:, :1],
            temperature=1.0,
            top_k=None,
            top_p=0.95,
            seed=23,
            pos=5,
            block_verification=True,
        )
        assert torch.equal(ot_k1, rot_k1)
        assert torch.equal(na_k1, rna_k1)
        assert torch.equal(nt_k1, rnt_k1)

        for tlog_case, tk, tp in (
            (tlog_fast, 20, 0.9),
            (tlog_fb, None, 0.95),
            (tlog_fb, 100, 0.98),
        ):
            with capture_triton_launches() as launches_dense:
                ot_d, na_d, nt_d = speculative_verify(
                    tlog_case,
                    dt,
                    dp,
                    temperature=1.0,
                    top_k=tk,
                    top_p=tp,
                    seed=23,
                    pos=5,
                    block_verification=True,
                )
            assert "sampling_verify_fallback_thresholds_kernel" in launches_dense
            assert "sampling_verify_block_residual_fallback_kernel" in launches_dense
            assert len(launches_dense) == 8
            rot_d, rna_d, rnt_d = speculative_verify_reference(
                tlog_case,
                dt,
                dp,
                temperature=1.0,
                top_k=tk,
                top_p=tp,
                seed=23,
                pos=5,
                block_verification=True,
            )
            assert torch.equal(ot_d, rot_d), f"dense block mismatch dtype={dtype} tk={tk}"
            assert torch.equal(na_d, rna_d)
            assert torch.equal(nt_d, rnt_d)

    # Regression: repeated alternating fast/fallback dense calls must be bit-exact (no RAW race).
    tlog_fast = torch.randn(4, 6, 2048, device="cuda", dtype=torch.bfloat16)
    tlog_fb = (torch.randn(4, 6, 2048, device="cuda", dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dt = torch.randint(0, 2048, (4, 5), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(4, 5, 2048, device="cuda") * 0.5, dim=-1).to(torch.bfloat16)
    rot_rep, rna_rep, rnt_rep = speculative_verify_reference(
        tlog_fb,
        dt,
        dp,
        temperature=1.0,
        top_k=None,
        top_p=0.95,
        seed=23,
        pos=5,
        block_verification=True,
    )
    for _ in range(12):
        speculative_verify(
            tlog_fast,
            dt,
            dp,
            temperature=1.0,
            top_k=20,
            top_p=0.9,
            seed=23,
            pos=5,
            block_verification=True,
        )
        ot_rep, na_rep, nt_rep = speculative_verify(
            tlog_fb,
            dt,
            dp,
            temperature=1.0,
            top_k=None,
            top_p=0.95,
            seed=23,
            pos=5,
            block_verification=True,
        )
        assert torch.equal(ot_rep, rot_rep)
        assert torch.equal(na_rep, rna_rep)
        assert torch.equal(nt_rep, rnt_rep)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_block_verification_mixed_and_ragged() -> None:
    torch.manual_seed(812)
    # 1. Mixed-resolution sequence (fast-path, 1-hot, fallback, all -inf) + edge controls.
    v_mix = 2048
    tlog_mix = torch.zeros(4, 5, v_mix, device="cuda", dtype=torch.float32)
    tlog_mix[0, 0] = torch.randn(v_mix, device="cuda") * 2.5
    tlog_mix[0, 1] = -20.0
    tlog_mix[0, 1, 7] = 25.0  # 1-hot (resolved=3)
    tlog_mix[0, 2] = torch.randn(v_mix, device="cuda") * 0.02  # fallback (resolved=0)
    tlog_mix[0, 3] = float("-inf")  # all masked (resolved=2)
    tlog_mix[0, 4] = torch.randn(v_mix, device="cuda") * 2.0
    tlog_mix[1:] = torch.randn(3, 5, v_mix, device="cuda") * 0.05
    dt_mix = torch.tensor(
        [
            [int(tlog_mix[0, 0].argmax().item()), 7, 13, 5],
            [1 << 32, 2, 3, 4],
            [10, 11, 12, 13],
            [1, 2, 3, 4],
        ],
        device="cuda",
        dtype=torch.int64,
    )
    dp_mix = torch.softmax(torch.randn(4, 4, v_mix, device="cuda") * 0.2, dim=-1)
    dp_mix[0, 0, dt_mix[0, 0]] = 0.0
    dp_mix[2, 1, :] = -0.1
    vl_mix = torch.tensor([4, 3, -1, 0], device="cuda", dtype=torch.int32)
    temps_mix = torch.tensor([1.0, 0.8, 1.0, 0.0], device="cuda", dtype=torch.float32)
    for use_dp in (None, dp_mix):
        ot_m, na_m, nt_m = speculative_verify(
            tlog_mix,
            dt_mix,
            use_dp,
            valid_len=vl_mix,
            temperature=temps_mix,
            top_k=None,
            top_p=0.95,
            seed=37,
            pos=2,
            block_verification=True,
        )
        rot_m, rna_m, rnt_m = speculative_verify_reference(
            tlog_mix,
            dt_mix,
            use_dp,
            valid_len=vl_mix,
            temperature=temps_mix,
            top_k=None,
            top_p=0.95,
            seed=37,
            pos=2,
            block_verification=True,
        )
        assert torch.equal(ot_m, rot_m)
        assert torch.equal(na_m, rna_m)
        assert torch.equal(nt_m, rnt_m)

    # 2. Ragged logit_offsets + grammar bitmask + token_counts + state_indices + penalties.
    b_r, k_r, v_r = 3, 4, 1029
    offsets = torch.tensor([0, 5, 8], device="cuda", dtype=torch.int32)
    ragged_tlog = torch.randn(12, v_r, device="cuda", dtype=torch.bfloat16)
    allowed = torch.rand(12, v_r, device="cuda") < 0.4
    allowed[:, 3] = True
    bm = _pack_bool_mask(allowed)
    counts = torch.randint(0, 4, (5, v_r), device="cuda", dtype=torch.int32)
    s_idx = torch.tensor([2, -1, 4], device="cuda", dtype=torch.int32)
    dt_r = torch.randint(0, v_r, (b_r, k_r), device="cuda", dtype=torch.int64)
    dp_r = torch.softmax(torch.randn(b_r, k_r, v_r, device="cuda", dtype=torch.float32), dim=-1)
    vl_r = torch.tensor([4, 2, 3], device="cuda", dtype=torch.int32)
    for use_dp in (None, dp_r):
        kw = {
            "valid_len": vl_r,
            "logit_offsets": offsets,
            "temperature": 0.9,
            "top_k": 24,
            "top_p": 0.92,
            "min_p": 0.02,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.3,
            "repetition_penalty": 1.15,
            "token_counts": counts,
            "state_indices": s_idx,
            "token_bitmask": bm,
            "seed": 71,
            "pos": 9,
            "block_verification": True,
        }
        ot_r, na_r, nt_r = speculative_verify(ragged_tlog, dt_r, use_dp, **kw)
        rot_r, rna_r, rnt_r = speculative_verify_reference(ragged_tlog, dt_r, use_dp, **kw)
        assert torch.equal(ot_r, rot_r)
        assert torch.equal(na_r, rna_r)
        assert torch.equal(nt_r, rnt_r)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_block_verification_subnormal_draft_probs() -> None:
    """Subnormal positive draft_probs (0 < q < 1e-38) must preserve exact FP32 p / q ratio."""
    sub_tlog = torch.full((64, 2, 8), -1000.0, device="cuda", dtype=torch.float32)
    sub_tlog[:, :, 1] = 0.0
    sub_tlog[:, 0, 0] = -90.5  # exp(-90.5) ~= 4.97e-40 (subnormal FP32)
    sub_dt = torch.zeros((64, 1), device="cuda", dtype=torch.int64)
    sub_dp = torch.zeros((64, 1, 8), device="cuda", dtype=torch.float32)
    sub_dp[:, 0, 0] = 1e-39
    sub_dp[:, 0, 1] = 1.0 - 1e-39
    sub_pos = torch.arange(64, device="cuda", dtype=torch.int64) * 2
    ot_s, na_s, nt_s = speculative_verify(
        sub_tlog, sub_dt, sub_dp, temperature=1.0, seed=42, pos=sub_pos, block_verification=True
    )
    rot_s, rna_s, rnt_s = speculative_verify_reference(
        sub_tlog, sub_dt, sub_dp, temperature=1.0, seed=42, pos=sub_pos, block_verification=True
    )
    assert torch.equal(ot_s, rot_s)
    assert torch.equal(na_s, rna_s)
    assert torch.equal(nt_s, rnt_s)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("use_draft_probs", [False, True])
def test_gpu_speculative_verify_block_verification_is_statistically_lossless(
    use_draft_probs: bool,
) -> None:
    """Monte Carlo proof that Block Verification preserves exact joint p(x_0, x_1) and beats
    token-by-token expected acceptance when draft_probs are supplied."""
    n_trials = 40000
    vocab = 64
    p0_small = torch.tensor([0.25, 0.35, 0.25, 0.15], device="cuda", dtype=torch.float32)
    p1_small = torch.tensor([0.60, 0.20, 0.10, 0.10], device="cuda", dtype=torch.float32)
    p2_small = torch.tensor([0.10, 0.30, 0.40, 0.20], device="cuda", dtype=torch.float32)

    tlog_single = torch.full((3, vocab), -100.0, device="cuda", dtype=torch.float32)
    tlog_single[0, :4] = torch.log(p0_small)
    tlog_single[1, :4] = torch.log(p1_small)
    tlog_single[2, :4] = torch.log(p2_small)
    tlog = tlog_single.unsqueeze(0).expand(n_trials, 3, vocab).contiguous()
    pos = torch.arange(n_trials, device="cuda", dtype=torch.int64) * 3

    if use_draft_probs:
        # Draft over-picks token 0 at step 0 (p/q=0.5) and under-picks token 0 at step 1 (p/q=3.0),
        # so block verification rescues (0, 0) prefixes while preserving exact joint p0 * p1!
        q0_small = torch.tensor([0.50, 0.20, 0.15, 0.15], device="cuda", dtype=torch.float32)
        q1_small = torch.tensor([0.20, 0.30, 0.25, 0.25], device="cuda", dtype=torch.float32)
        q_full = torch.zeros((2, vocab), device="cuda", dtype=torch.float32)
        q_full[0, :4] = q0_small
        q_full[1, :4] = q1_small
        floor = torch.tensor(-100.0, device="cuda")
        dlog0 = torch.where(q_full[0] > 0, torch.log(q_full[0]), floor)
        dlog1 = torch.where(q_full[1] > 0, torch.log(q_full[1]), floor)
        dt0 = top_k_top_p_sample(
            dlog0.unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=7777, pos=pos
        )
        dt1 = top_k_top_p_sample(
            dlog1.unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=8888, pos=pos
        )
        dt = torch.stack([dt0, dt1], dim=1)
        dprobs = q_full.unsqueeze(0).expand(n_trials, 2, vocab).contiguous()
    else:
        dt = torch.tensor([1, 2], device="cuda", dtype=torch.int64).unsqueeze(0).expand(n_trials, 2)
        dprobs = None

    ot_blk, na_blk, _ = speculative_verify(
        tlog, dt, dprobs, temperature=1.0, seed=54321, pos=pos, block_verification=True
    )

    # Check exact marginal p0 on emitted token 0.
    counts0 = torch.bincount(ot_blk[:, 0], minlength=4)[:4].float() / n_trials
    torch.testing.assert_close(counts0, p0_small, atol=0.015, rtol=0.0)

    # Extend sequences that rejected at step 0 with an independent draw from p1 to verify
    # exact joint distribution P(x_0, x_1) == p0(x_0) * p1(x_1)!
    ext_step1 = top_k_top_p_sample(
        tlog_single[1].unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=99999, pos=pos
    )
    tok0 = ot_blk[:, 0]
    tok1 = torch.where(na_blk >= 1, ot_blk[:, 1], ext_step1)
    joint_idx = tok0 * 4 + tok1
    joint_emp = torch.bincount(joint_idx, minlength=16)[:16].float().reshape(4, 4) / n_trials
    joint_exp = p0_small[:, None] * p1_small[None, :]
    torch.testing.assert_close(joint_emp, joint_exp, atol=0.015, rtol=0.0)

    if use_draft_probs:
        _, na_std, _ = speculative_verify(
            tlog, dt, dprobs, temperature=1.0, seed=54321, pos=pos, block_verification=False
        )
        assert float(na_blk.float().mean().item()) > float(na_std.float().mean().item()) + 0.03


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("use_draft_probs", [False, True])
def test_gpu_speculative_verify_block_verification_masked_future_step_lossless(
    use_draft_probs: bool,
) -> None:
    """All-masked (-inf, resolved=2) future draft step must preserve exact marginal p_0."""
    n_trials = 40000
    vocab = 16
    p0 = torch.tensor([0.4, 0.6], device="cuda", dtype=torch.float32)
    tlog_single = torch.full((3, vocab), float("-inf"), device="cuda", dtype=torch.float32)
    tlog_single[0, :2] = torch.log(p0)
    # Step 1 is all -inf (e.g., dead grammar bitmask state -> resolved == 2).
    tlog = tlog_single.unsqueeze(0).expand(n_trials, 3, vocab).contiguous()
    pos = torch.arange(n_trials, device="cuda", dtype=torch.int64) * 3

    if use_draft_probs:
        q0 = torch.tensor([0.8, 0.2], device="cuda", dtype=torch.float32)
        dlog0 = torch.full((vocab,), float("-inf"), device="cuda", dtype=torch.float32)
        dlog0[:2] = torch.log(q0)
        dt0 = top_k_top_p_sample(
            dlog0.unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=1111, pos=pos
        )
        dt = torch.stack([dt0, torch.zeros_like(dt0)], dim=1)
        q_full = torch.zeros((2, vocab), device="cuda", dtype=torch.float32)
        q_full[0, :2] = q0
        q_full[1, :4] = 0.25
        dprobs = q_full.unsqueeze(0).expand(n_trials, 2, vocab).contiguous()
    else:
        dt = torch.zeros((n_trials, 2), device="cuda", dtype=torch.int64)
        dprobs = None

    ot_blk, _, _ = speculative_verify(
        tlog, dt, dprobs, temperature=1.0, seed=12345, pos=pos, block_verification=True
    )
    counts0 = torch.bincount(ot_blk[:, 0], minlength=2)[:2].float() / n_trials
    torch.testing.assert_close(counts0, p0, atol=0.015, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_speculative_verify_block_verification_k3_joint_lossless() -> None:
    """Verify exact 3-step joint distribution P(x_0, x_1, x_2) == p_0 * p_1 * p_2."""
    n_trials = 60000
    vocab = 32
    p0 = torch.tensor([0.25, 0.45, 0.30], device="cuda", dtype=torch.float32)
    p1 = torch.tensor([0.60, 0.25, 0.15], device="cuda", dtype=torch.float32)
    p2 = torch.tensor([0.20, 0.55, 0.25], device="cuda", dtype=torch.float32)
    p3 = torch.tensor([0.30, 0.30, 0.40], device="cuda", dtype=torch.float32)
    q_steps = (
        torch.tensor([0.50, 0.25, 0.25], device="cuda", dtype=torch.float32),
        torch.tensor([0.20, 0.50, 0.30], device="cuda", dtype=torch.float32),
        torch.tensor([0.50, 0.25, 0.25], device="cuda", dtype=torch.float32),
    )

    tlog_single = torch.full((4, vocab), -100.0, device="cuda", dtype=torch.float32)
    for idx, p in enumerate((p0, p1, p2, p3)):
        tlog_single[idx, :3] = torch.log(p)
    tlog = tlog_single.unsqueeze(0).expand(n_trials, 4, vocab).contiguous()
    pos = torch.arange(n_trials, device="cuda", dtype=torch.int64) * 4

    q_full = torch.zeros((3, vocab), device="cuda", dtype=torch.float32)
    dts = []
    for idx, q in enumerate(q_steps):
        q_full[idx, :3] = q
        dlog = torch.full((vocab,), -100.0, device="cuda", dtype=torch.float32)
        dlog[:3] = torch.log(q)
        dts.append(
            top_k_top_p_sample(
                dlog.unsqueeze(0).expand(n_trials, vocab),
                temperature=1.0,
                seed=7000 + idx,
                pos=pos,
            )
        )
    dt = torch.stack(dts, dim=1)
    dp = q_full.unsqueeze(0).expand(n_trials, 3, vocab).contiguous()

    ot_blk, na_blk, _ = speculative_verify(
        tlog, dt, dp, temperature=1.0, seed=54321, pos=pos, block_verification=True
    )
    ext1 = top_k_top_p_sample(
        tlog_single[1].unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=91001, pos=pos
    )
    ext2 = top_k_top_p_sample(
        tlog_single[2].unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=91002, pos=pos
    )
    tok0 = ot_blk[:, 0]
    tok1 = torch.where(na_blk >= 1, ot_blk[:, 1], ext1)
    tok2 = torch.where(na_blk >= 2, ot_blk[:, 2], ext2)
    joint_emp = torch.bincount(tok0 * 9 + tok1 * 3 + tok2, minlength=27)[:27].float() / n_trials
    joint_exp = (p0[:, None, None] * p1[None, :, None] * p2[None, None, :]).reshape(-1)
    torch.testing.assert_close(joint_emp, joint_exp, atol=0.015, rtol=0.0)


def _assert_tensors_equal(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
) -> None:
    for got, ref in zip(actual, expected, strict=True):
        assert torch.equal(got, ref)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize(
    ("dtype", "logit_scale", "logit_softcap"),
    [
        (torch.bfloat16, 0.25, None),
        (torch.float16, 1.0, None),
        (torch.float32, None, 30.0),
        (torch.bfloat16, None, 1e8),
        (torch.float16, 0.5, 12.0),
        (torch.float32, 0.5, 12.0),
    ],
)
def test_gpu_logit_scale_and_softcap_parity_all_ops(
    dtype: torch.dtype,
    logit_scale: float | None,
    logit_softcap: float | None,
) -> None:
    """Verify fused logit_scale + logit_softcap parity across sample, topk, and verify."""
    torch.manual_seed(9101)
    vocab = 1029  # Non-multiple of block_v checks OOB lanes stay -inf (never -softcap).
    xform = {"logit_scale": logit_scale, "logit_softcap": logit_softcap}
    logits = (torch.randn(4, vocab, device="cuda", dtype=torch.float32) * 20.0).to(dtype)
    logits[3].fill_(-120.0)
    logits[3, 5] = -60.0

    for kw in (
        {"temperature": 0.0, "return_probs": True, **xform},
        {
            "temperature": 0.8,
            "top_k": 24,
            "top_p": 0.9,
            "min_p": 0.02,
            "seed": 17,
            "pos": 9,
            "return_probs": True,
            **xform,
        },
    ):
        tok, prob = top_k_top_p_sample(logits, **kw)
        rtok, rprob = top_k_top_p_sample_reference(logits, **kw)
        assert torch.equal(tok, rtok)
        torch.testing.assert_close(prob, rprob, atol=2e-5, rtol=2e-5)

    val_tol = 1e-4 if dtype is torch.float32 else 0.0
    for k_val in (1, 16):
        tv, ti = vocab_topk(logits, k_val, **xform)
        rtv, rti = vocab_topk_reference(logits, k_val, **xform)
        assert tv.dtype is dtype
        assert torch.equal(ti, rti)
        torch.testing.assert_close(tv, rtv, atol=val_tol, rtol=val_tol)

    tlog = (torch.randn(3, 4, vocab, device="cuda", dtype=torch.float32) * 18.0).to(dtype)
    dt = torch.randint(0, vocab, (3, 3), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(3, 3, vocab, device="cuda", dtype=torch.float32), dim=-1)
    for block_v in (False, True):
        vkw = {
            "temperature": 0.9,
            "top_k": 24,
            "top_p": 0.92,
            "seed": 23,
            "pos": 5,
            "block_verification": block_v,
            **xform,
        }
        _assert_tensors_equal(
            speculative_verify(tlog, dt, dp, **vkw),
            speculative_verify_reference(tlog, dt, dp, **vkw),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_logit_transforms_order_bitmask_and_penalties() -> None:
    """Verify scale -> softcap -> bitmask -> penalties order and huge-softcap stability."""
    torch.manual_seed(9102)
    vocab = 517
    x = torch.tensor([[100.0, 20.0, -40.0, 5.0]], device="cuda", dtype=torch.float32)
    vals_both, ids_both = vocab_topk(x, 4, logit_scale=0.2, logit_softcap=5.0)
    torch.testing.assert_close(
        vals_both, 5.0 * torch.tanh((x[:, [0, 1, 3, 2]] * 0.2) / 5.0), atol=1e-5, rtol=1e-5
    )
    assert ids_both.tolist() == [[0, 1, 3, 2]]
    vals_huge, _ = vocab_topk(x, 4, logit_softcap=1e8)
    torch.testing.assert_close(vals_huge, torch.tensor([[100.0, 20.0, 5.0, -40.0]], device="cuda"))

    logits = torch.full((2, vocab), 40.0, device="cuda", dtype=torch.float32)
    logits[0, 17] = -50.0  # Only allowed token in row 0 -> must stay valid with prob 1.0.
    allowed = torch.zeros((2, vocab), device="cuda", dtype=torch.bool)
    allowed[0, 17] = True
    allowed[1, :8] = True
    counts = torch.zeros((2, vocab), device="cuda", dtype=torch.int32)
    counts[1, 0] = 3
    kw = {
        "temperature": 0.7,
        "presence_penalty": 1.0,
        "frequency_penalty": 0.5,
        "repetition_penalty": 1.2,
        "token_counts": counts,
        "token_bitmask": _pack_bool_mask(allowed),
        "seed": 31,
        "pos": 4,
        "return_probs": True,
        "logit_scale": 0.5,
        "logit_softcap": 10.0,
    }
    tok_m, prob_m = top_k_top_p_sample(logits, **kw)
    rtok_m, rprob_m = top_k_top_p_sample_reference(logits, **kw)
    assert tok_m[0].item() == 17
    torch.testing.assert_close(prob_m[0], torch.tensor(1.0, device="cuda"), atol=1e-6, rtol=0.0)
    assert torch.equal(tok_m, rtok_m)
    torch.testing.assert_close(prob_m, rprob_m, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_logit_transforms_fallback_paths() -> None:
    """Exercise all fallback kernels on saturated ties and all--inf rows with scale + softcap."""
    vocab = 517
    xform = {"logit_scale": 0.5, "logit_softcap": 30.0}
    flat_hi = torch.full((3, vocab), 500.0, device="cuda", dtype=torch.float32)
    flat_hi[1].fill_(-float("inf"))
    flat_hi[2, :300] = 600.0
    flat_hi[2, 300:] = -600.0

    with capture_triton_launches() as fb_topk_launches:
        tv_fb, ti_fb = vocab_topk(flat_hi, 16, **xform)
    rtv_fb, rti_fb = vocab_topk_reference(flat_hi, 16, **xform)
    assert "sampling_topk_fallback_kernel" in fb_topk_launches
    assert torch.equal(ti_fb, rti_fb)
    torch.testing.assert_close(tv_fb, rtv_fb, atol=1e-5, rtol=1e-5)

    sample_kw = {
        "temperature": 1.0,
        "top_p": 0.9,
        "seed": 41,
        "pos": 3,
        "return_probs": True,
        **xform,
    }
    with capture_triton_launches() as fb_samp_launches:
        tok_fb, prob_fb = top_k_top_p_sample(flat_hi, **sample_kw)
    rtok_fb, rprob_fb = top_k_top_p_sample_reference(flat_hi, **sample_kw)
    assert "sampling_sample_fallback_kernel" in fb_samp_launches
    assert torch.equal(tok_fb, rtok_fb)
    torch.testing.assert_close(prob_fb, rprob_fb, atol=2e-5, rtol=2e-5)

    tlog_fb = torch.full((2, 3, vocab), 400.0, device="cuda", dtype=torch.float32)
    tlog_fb[1, :, 320:] = -400.0
    dt_fb = torch.tensor([[3, 7], [1, 2]], device="cuda", dtype=torch.int64)
    dp_fb = torch.full((2, 2, vocab), 1.0 / vocab, device="cuda", dtype=torch.float32)
    verify_kw = {
        "temperature": 1.0,
        "top_p": 0.9,
        "seed": 55,
        "pos": 2,
        "block_verification": True,
        **xform,
    }
    with capture_triton_launches() as fb_ver_launches:
        out_fb = speculative_verify(tlog_fb, dt_fb, dp_fb, **verify_kw)
    assert "sampling_verify_fallback_thresholds_kernel" in fb_ver_launches
    assert "sampling_verify_block_residual_fallback_kernel" in fb_ver_launches
    assert "sampling_verify_fallback_sample_kernel" in fb_ver_launches
    _assert_tensors_equal(out_fb, speculative_verify_reference(tlog_fb, dt_fb, dp_fb, **verify_kw))


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_logit_transforms_opcheck_and_compile() -> None:
    """Verify opcheck and torch.compile(fullgraph=True, dynamic=True) with zero shape recompiles."""
    torch.manual_seed(9103)
    xform = {"logit_scale": 0.5, "logit_softcap": 30.0}
    logits = (torch.randn(3, 256, device="cuda") * 15.0).to(torch.bfloat16)
    tlog = (torch.randn(3, 4, 256, device="cuda") * 15.0).to(torch.bfloat16)
    dt = torch.randint(0, 256, (3, 3), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(3, 3, 256, device="cuda"), dim=-1)

    for op, args, kw in (
        (
            torch.ops.piper_kernels.top_k_top_p_sample.default,
            (logits,),
            {"top_k": 20, "top_p": 0.9, **xform},
        ),
        (torch.ops.piper_kernels.vocab_topk.default, (logits, 16), xform),
        (
            torch.ops.piper_kernels.speculative_verify.default,
            (tlog, dt, dp),
            {"top_k": 20, "top_p": 0.9, "block_verification": True, **xform},
        ),
    ):
        torch.library.opcheck(op, args, kw, test_utils=("test_schema", "test_faketensor"))

    torch._dynamo.reset()
    sample_kw = {"temperature": 0.8, "top_k": 20, "top_p": 0.9, "seed": 7, "pos": 3, **xform}
    verify_kw = {**sample_kw, "block_verification": True}
    ccs = (
        CompileCounterWithBackend("eager"),
        CompileCounterWithBackend("eager"),
        CompileCounterWithBackend("inductor"),
    )
    c_sample = torch.compile(
        lambda x: top_k_top_p_sample(x, **sample_kw), backend=ccs[0], fullgraph=True, dynamic=True
    )
    c_topk = torch.compile(
        lambda x: vocab_topk(x, 16, logit_scale=0.5, logit_softcap=30.0),
        backend=ccs[1],
        fullgraph=True,
        dynamic=True,
    )
    c_verify = torch.compile(
        lambda tl_in, dt_in, dp_in: speculative_verify(tl_in, dt_in, dp_in, **verify_kw),
        backend=ccs[2],
        fullgraph=True,
        dynamic=True,
    )
    first_counts: tuple[int, ...] | None = None
    with torch.inference_mode():
        for b, v in ((2, 512), (5, 1024)):
            xb = (torch.randn(b, v, device="cuda") * 15.0).to(torch.bfloat16)
            assert torch.equal(c_sample(xb), top_k_top_p_sample_reference(xb, **sample_kw))
            _assert_tensors_equal(c_topk(xb), vocab_topk_reference(xb, 16, **xform))

            tlb = (torch.randn(b, 4, v, device="cuda") * 15.0).to(torch.bfloat16)
            dtb = torch.randint(0, v, (b, 3), device="cuda", dtype=torch.int64)
            dpb = torch.softmax(torch.randn(b, 3, v, device="cuda"), dim=-1)
            _assert_tensors_equal(
                c_verify(tlb, dtb, dpb), speculative_verify_reference(tlb, dtb, dpb, **verify_kw)
            )
            counts = tuple(cc.frame_count for cc in ccs)
            first_counts = counts if first_counts is None else first_counts
            assert counts == first_counts
    assert ccs[1].frame_count == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_logit_transforms_cudagraph() -> None:
    """Verify CUDA / HIP Graph capture and replay with fused logit_scale + logit_softcap."""
    torch.manual_seed(9104)
    b_g, k_g, v_g = 4, 3, 2048
    xform = {"logit_scale": 0.5, "logit_softcap": 30.0}
    x_buf = (torch.randn(b_g, v_g, device="cuda") * 15.0).to(torch.bfloat16)
    tl_buf = (torch.randn(b_g, k_g + 1, v_g, device="cuda") * 15.0).to(torch.bfloat16)
    dt_buf = torch.randint(0, v_g, (b_g, k_g), device="cuda", dtype=torch.int64)
    dp_buf = torch.softmax(torch.randn(b_g, k_g, v_g, device="cuda"), dim=-1)
    pos_buf = torch.zeros((b_g,), device="cuda", dtype=torch.int64)
    sample_kw = {"temperature": 0.8, "top_k": 20, "top_p": 0.9, "seed": 13, "pos": pos_buf, **xform}
    verify_kw = {**sample_kw, "block_verification": True}

    top_k_top_p_sample(x_buf, **sample_kw)
    vocab_topk(x_buf, 16, **xform)
    speculative_verify(tl_buf, dt_buf, dp_buf, **verify_kw)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_tok = top_k_top_p_sample(x_buf, **sample_kw)
        g_tv, g_ti = vocab_topk(x_buf, 16, **xform)
        g_ver = speculative_verify(tl_buf, dt_buf, dp_buf, **verify_kw)
    torch.cuda.synchronize()

    x_buf.copy_((torch.randn_like(x_buf, dtype=torch.float32) * 15.0).to(torch.bfloat16))
    tl_buf.copy_((torch.randn_like(tl_buf, dtype=torch.float32) * 15.0).to(torch.bfloat16))
    pos_buf.add_(5)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(g_tok, top_k_top_p_sample_reference(x_buf, **sample_kw))
    _assert_tensors_equal((g_tv, g_ti), vocab_topk_reference(x_buf, 16, **xform))
    _assert_tensors_equal(g_ver, speculative_verify_reference(tl_buf, dt_buf, dp_buf, **verify_kw))

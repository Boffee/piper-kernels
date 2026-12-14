"""Contract, parity, compile, opcheck, and CUDA-graph tests for ``ops._sampling``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from triton import knobs as triton_knobs

from piper_kernels.ops import speculative_verify, top_k_top_p_sample
from piper_kernels.ops._sampling.reference import (
    philox4x32_10_uniforms,
    speculative_verify_reference,
    top_k_top_p_sample_reference,
)


def _gpu_available() -> bool:
    return torch.cuda.is_available()


@contextmanager
def _capture_triton_launches() -> Iterator[list[str]]:
    launched: list[str] = []
    runtime_knobs = cast(Any, triton_knobs.runtime)
    prev_hook = runtime_knobs.launch_enter_hook

    def _hook(meta: object) -> None:
        get_fn = getattr(meta, "get", None)
        if callable(get_fn):
            data = get_fn()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

    runtime_knobs.launch_enter_hook = _hook
    try:
        yield launched
    finally:
        runtime_knobs.launch_enter_hook = prev_hook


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

    meta_grad = torch.empty(2, 64, device="meta", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        top_k_top_p_sample(meta_grad)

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
    ot_r, na_r, nt_r = speculative_verify(ragged_tlog, dt, logit_offsets=offsets)
    assert ot_r.shape == (4, 5)
    assert na_r.shape == (4,)
    assert nt_r.shape == (4,)

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        f_logits = torch.empty(3, 256, device="cuda", dtype=torch.bfloat16)
        f_tok, f_prob = top_k_top_p_sample(f_logits, top_k=16, return_probs=True)
        assert f_tok.shape == (3,)
        assert f_prob.shape == (3,)

        f_tlog = torch.empty(3, 4, 256, device="cuda", dtype=torch.bfloat16)
        f_dt = torch.empty(3, 3, device="cuda", dtype=torch.int64)
        f_ot, f_na, f_nt = speculative_verify(f_tlog, f_dt)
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


# ---------------------------------------------------------------------------
# GPU parity, launch verification, compile, opcheck, and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("vocab_size", [1, 17, 64, 1025, 4096, 151936])
def test_gpu_sample_fast_path_parity_and_launches(dtype: torch.dtype, vocab_size: int) -> None:
    torch.manual_seed(100 + vocab_size)
    logits = torch.randn(4, vocab_size, device="cuda", dtype=dtype)
    logits_orig = logits.clone()

    # Greedy (T = 0): verifies argmax + raw T=1 softmax prob + 2-launch path (no Stage 3).
    with _capture_triton_launches() as launches_g:
        tok_g, prob_g = top_k_top_p_sample(
            logits, temperature=0.0, seed=7, pos=3, return_probs=True
        )
    ref_tok_g, ref_prob_g = top_k_top_p_sample_reference(
        logits, temperature=0.0, seed=7, pos=3, return_probs=True
    )
    assert torch.equal(tok_g, ref_tok_g)
    torch.testing.assert_close(prob_g, ref_prob_g, atol=1e-5, rtol=1e-5)
    assert "sampling_vocab_stage1_stats_kernel" in launches_g
    assert "sampling_vocab_stage1_reduce_kernel" in launches_g
    assert "sampling_vocab_stage3_compact_kernel" not in launches_g
    assert "sampling_stage5_fallback_kernel" not in launches_g

    # Bounded top_k = 20 + top_p = 0.8 + min_p = 0.05: 2 launches only, bit-exact token parity.
    with _capture_triton_launches() as launches_s:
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
    assert "sampling_vocab_stage4_top64_kernel" in launches_s
    assert torch.equal(logits, logits_orig)


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_sample_stage3_unbounded_ties_and_all_neginf() -> None:
    torch.manual_seed(202)
    # 1. Flat logits with top_k=None, top_p=0.95 -> forces Stage 3 exact binary search.
    flat = torch.randn(6, 4096, device="cuda", dtype=torch.float32) * 0.05
    with _capture_triton_launches() as launches:
        tok, prob = top_k_top_p_sample(
            flat, temperature=1.0, top_k=None, top_p=0.95, seed=123, pos=4, return_probs=True
        )
    rtok, rprob = top_k_top_p_sample_reference(
        flat, temperature=1.0, top_k=None, top_p=0.95, seed=123, pos=4, return_probs=True
    )
    assert "sampling_stage5_fallback_kernel" in launches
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

    # 3. Constant / tied logits (exercises exact lowest-ID tie quotas in Stage 2 & Stage 3).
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
        },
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

    @torch.compile(fullgraph=True, dynamic=True)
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
    """Cover #625 confident real-LLM distributions, Stage 1b early exit, and partial compaction."""
    torch.manual_seed(625)
    vocab = 16384

    # 1. 1-hot dominated confident logits (Stage 1b early exit across k=20, k=100, k=None, T=0.1).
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

    # 2. Multi-token confident logits (4 tokens within 15.75 nats, p_0 < top_p -> Stage 4 partial).
    conf_multi = torch.randn(4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    conf_multi[:, 0] = 26.0
    conf_multi[:, 1:4] = torch.tensor([25.6, 25.2, 24.5], device="cuda", dtype=torch.bfloat16)
    for kw in (
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.05},
        {"temperature": 1.0, "top_k": None, "top_p": 0.95, "min_p": 0.0},
        {"temperature": 0.7, "top_k": 100, "top_p": 0.8, "min_p": 0.05},
        {"temperature": 0.7, "top_k": 20, "top_p": 1.0, "min_p": 0.05},
        # Tiny min_p below exp(-15.75) must NOT falsely resolve in Stage 4 partial compaction!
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

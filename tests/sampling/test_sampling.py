"""Contract, parity, compile, opcheck, and CUDA-graph tests for ``ops._sampling``."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.ops import (
    candidate_selector,
    speculative_verify,
    top_k_top_p_sample,
    vocab_topk,
)
from piper_kernels.ops._sampling.reference import (
    philox4x32_10_uniforms,
    speculative_verify_reference,
    top_k_top_p_sample_reference,
    vocab_topk_reference,
)

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")


def _pack_bool_mask(mask: torch.Tensor) -> torch.Tensor:
    """Pack ``bool[..., V]`` into XGrammar-style ``int32[..., ceil(V / 32)]``."""
    leading, vocab = mask.shape[:-1], mask.shape[-1]
    words = (vocab + 31) // 32
    flat = mask.reshape(-1, vocab)
    if (pad := words * 32 - vocab) > 0:
        flat = torch.cat(
            [flat, torch.zeros((flat.shape[0], pad), device=mask.device, dtype=torch.bool)], dim=-1
        )
    bits = flat.reshape(-1, words, 32).to(torch.int64)
    packed = (bits << torch.arange(32, device=mask.device, dtype=torch.int64)).sum(dim=-1)
    packed = torch.where(packed >= (1 << 31), packed - (1 << 32), packed).to(torch.int32)
    return packed.reshape(*leading, words)


def _assert_tensors_equal(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
) -> None:
    for got, ref in zip(actual, expected, strict=True):
        assert torch.equal(got, ref)


def _check_sample(
    logits: torch.Tensor,
    *,
    tol: float = 1e-5,
    msg: str = "",
    **kw: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    tok, prob = top_k_top_p_sample(logits, return_probs=True, **kw)
    rtok, rprob = top_k_top_p_sample_reference(logits, return_probs=True, **kw)
    assert torch.equal(tok, rtok), msg or f"sample token mismatch for {kw}"
    torch.testing.assert_close(prob, rprob, atol=tol, rtol=tol)
    return tok, prob


def _check_verify(
    tlog: torch.Tensor,
    dt: torch.Tensor,
    dp: torch.Tensor | None = None,
    *,
    msg: str = "",
    **kw: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = speculative_verify(tlog, dt, dp, **kw)
    ref = speculative_verify_reference(tlog, dt, dp, **kw)
    for got, exp in zip(out, ref, strict=True):
        assert torch.equal(got, exp), msg or f"verify mismatch:\n{got}\nvs\n{exp}"
    return out


def _check_topk(
    logits: torch.Tensor,
    k: int,
    *,
    tol: float = 0.0,
    msg: str = "",
    **kw: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    tv, ti = vocab_topk(logits, k, **kw)
    rtv, rti = vocab_topk_reference(logits, k, **kw)
    assert tv.dtype is logits.dtype
    assert torch.equal(ti, rti), msg or f"topk ids mismatch k={k}"
    if tol == 0.0:
        assert torch.equal(tv, rtv), msg or f"topk vals mismatch k={k}"
    else:
        torch.testing.assert_close(tv, rtv, atol=tol, rtol=tol)
    return tv, ti


def _pack_ragged_verify_inputs(
    target_logits: torch.Tensor,
    bitmask: torch.Tensor,
    valid_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ragged_rows, ragged_bm, offsets = [], [], []
    cursor = 0
    for b in range(target_logits.shape[0]):
        vl = int(valid_len[b].item())
        if vl < 0:
            offsets.append(0)
            continue
        offsets.append(cursor)
        ragged_rows.append(target_logits[b, : vl + 1])
        ragged_bm.append(bitmask[b, : vl + 1])
        cursor += vl + 1
    return (
        torch.cat(ragged_rows, dim=0),
        torch.cat(ragged_bm, dim=0),
        torch.tensor(offsets, device=target_logits.device, dtype=torch.int32),
    )


def _check_sample_grid(
    logits: torch.Tensor,
    configs: tuple[tuple[float, int | None, float, float], ...],
    *,
    seed: int,
    pos: int,
) -> None:
    for t, tk, tp, mp in configs:
        _check_sample(logits, temperature=t, top_k=tk, top_p=tp, min_p=mp, seed=seed, pos=pos)


def _verify_with_launches(
    tlog: torch.Tensor, dt: torch.Tensor, dp: torch.Tensor | None = None, **kw: Any
) -> list[str]:
    with capture_triton_launches() as launched:
        _check_verify(tlog, dt, dp, **kw)
    return launched


def _make_mc_tlog(
    p_steps: tuple[torch.Tensor, ...],
    n_trials: int,
    vocab: int,
    *,
    neg_fill: float = -100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    single = torch.full((len(p_steps), vocab), neg_fill, device="cuda", dtype=torch.float32)
    for idx, p in enumerate(p_steps):
        single[idx, : p.numel()] = torch.log(p)
    return single, single.unsqueeze(0).expand(n_trials, len(p_steps), vocab).contiguous()


def _sample_mc_drafts(
    q_steps: tuple[torch.Tensor, ...],
    n_trials: int,
    vocab: int,
    *,
    seed_base: int,
    pos: torch.Tensor,
    neg_fill: float = -100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent draft tokens & dense ``draft_probs`` from per-step ``q_steps``."""
    floor = torch.tensor(neg_fill, device="cuda")
    dts, q_fulls = [], []
    for idx, q in enumerate(q_steps):
        qf = torch.zeros((vocab,), device="cuda", dtype=torch.float32)
        qf[: q.numel()] = q
        dlog = torch.where(qf > 0, torch.log(qf), floor)
        dts.append(
            top_k_top_p_sample(
                dlog.unsqueeze(0).expand(n_trials, vocab),
                temperature=1.0,
                seed=seed_base + idx,
                pos=pos,
            )
        )
        q_fulls.append(qf)
    dp = torch.stack(q_fulls, dim=0).unsqueeze(0).expand(n_trials, len(q_steps), vocab).contiguous()
    return torch.stack(dts, dim=1), dp


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor / validation contract tests
# ---------------------------------------------------------------------------


def test_cpu_autograd_and_validation_contracts() -> None:
    cpu_logits = torch.randn(2, 64, dtype=torch.float32)
    cpu_tlog = torch.randn(2, 4, 64, dtype=torch.float32)
    cpu_dt = torch.zeros(2, 3, dtype=torch.int64)
    for fn in (
        lambda: top_k_top_p_sample(cpu_logits),
        lambda: speculative_verify(cpu_tlog, cpu_dt),
        lambda: vocab_topk(cpu_logits, 8),
    ):
        with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
            fn()

    meta_grad = torch.empty(2, 64, device="meta", dtype=torch.float32, requires_grad=True)
    meta_tlog = torch.empty(2, 4, 64, device="meta", dtype=torch.float32, requires_grad=True)
    meta_dt = torch.empty(2, 3, device="meta", dtype=torch.int64)
    meta_sp = torch.empty(2, 3, 16, device="meta", dtype=torch.float32, requires_grad=True)
    meta_si = torch.empty(2, 3, 16, device="meta", dtype=torch.int64)
    for fn in (
        lambda: top_k_top_p_sample(meta_grad),
        lambda: vocab_topk(meta_grad, 8),
        lambda: speculative_verify(meta_tlog, meta_dt),
        lambda: speculative_verify(
            torch.empty(2, 4, 64, device="meta", dtype=torch.float32),
            meta_dt,
            meta_sp,
            draft_prob_indices=meta_si,
        ),
    ):
        with pytest.raises(RuntimeError, match="autograd"):
            fn()

    logits = torch.empty(2, 64, device="meta", dtype=torch.bfloat16)
    sm = torch.empty(2, 64, device="meta", dtype=torch.bool)
    tc = torch.empty(2, 64, device="meta", dtype=torch.int32)
    si = torch.empty(2, device="meta", dtype=torch.int32)
    bad_bm = torch.empty(2, 3, device="meta", dtype=torch.int32)
    tlog = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16)
    dt = torch.empty(2, 3, device="meta", dtype=torch.int64)

    sample_bad: list[tuple[str, dict[str, Any]]] = [
        ("temperature", {"temperature": -0.1}),
        ("top_k", {"top_k": -2}),
        ("top_p", {"top_p": 0.0}),
        ("top_p", {"top_p": 1.1}),
        ("min_p", {"min_p": -0.01}),
        ("repetition_penalty", {"repetition_penalty": 0.0}),
        ("pos", {"pos": -1}),
        ("frequency_penalty requires token_counts", {"frequency_penalty": 0.5}),
        ("not both", {"seen_mask": sm, "token_counts": tc}),
        ("state_indices requires", {"state_indices": si}),
        ("token_bitmask", {"token_bitmask": bad_bm}),
    ]
    for match, kw in sample_bad:
        with pytest.raises(ValueError, match=match):
            top_k_top_p_sample(logits, **kw)

    sp16 = torch.empty(2, 3, 16, device="meta")
    si16 = torch.empty(2, 3, 16, device="meta", dtype=torch.int64)
    for exc, match, kw in (
        (ValueError, "draft_probs", {"draft_probs": torch.empty(2, 2, 64, device="meta")}),
        (ValueError, "draft_prob_indices requires draft_probs", {"draft_prob_indices": si16}),
        (
            TypeError,
            "draft_prob_indices must be a torch.Tensor",
            {"draft_probs": sp16, "draft_prob_indices": [[0]]},
        ),
        (
            ValueError,
            "draft_prob_indices must be 3-D",
            {
                "draft_probs": sp16,
                "draft_prob_indices": torch.empty(2, 3, device="meta", dtype=torch.int64),
            },
        ),
        (
            ValueError,
            "draft_prob_indices must have dtype",
            {"draft_probs": sp16, "draft_prob_indices": sp16},
        ),
        (
            ValueError,
            "draft_prob_indices must have shape",
            {
                "draft_probs": sp16,
                "draft_prob_indices": torch.empty(2, 2, 16, device="meta", dtype=torch.int64),
            },
        ),
        (
            ValueError,
            "draft_prob_indices must be on meta",
            {
                "draft_probs": sp16,
                "draft_prob_indices": torch.empty(2, 3, 16, device="cpu", dtype=torch.int64),
            },
        ),
        (
            ValueError,
            "candidate dimension must be >= 1",
            {
                "draft_probs": torch.empty(2, 3, 0, device="meta"),
                "draft_prob_indices": torch.empty(2, 3, 0, device="meta", dtype=torch.int64),
            },
        ),
        (
            ValueError,
            "draft_probs must have shape",
            {"draft_probs": torch.empty(2, 3, 64, device="meta"), "draft_prob_indices": si16},
        ),
        (
            ValueError,
            "negated or conjugated",
            {"draft_probs": torch._neg_view(sp16), "draft_prob_indices": si16},
        ),
        (ValueError, "valid_len", {"valid_len": torch.empty(3, device="meta", dtype=torch.int32)}),
        (ValueError, "2-D", {"logit_offsets": torch.empty(2, device="meta", dtype=torch.int32)}),
        (TypeError, "block_verification", {"block_verification": 1}),
    ):
        with pytest.raises(exc, match=match):
            speculative_verify(tlog, dt, **kw)  # type: ignore[arg-type]

    for exc, match, bad_x, bad_k in (
        (TypeError, "k must be an integer", logits, True),
        (
            ValueError,
            "at least 1 dimension",
            torch.empty((), device="meta", dtype=torch.bfloat16),
            1,
        ),
        (ValueError, "dtype", torch.empty(2, 64, device="meta", dtype=torch.int32), 4),
    ):
        with pytest.raises(exc, match=match):
            vocab_topk(bad_x, bad_k)
    for v_bad, k_bad in ((64, 0), (64, 65), (128, 65), (16, 17)):
        with pytest.raises(ValueError, match=r"min\(vocab_size, 64\)"):
            vocab_topk(torch.empty(2, v_bad, device="meta", dtype=torch.bfloat16), k_bad)

    for kw_name in ("logit_scale", "logit_softcap"):
        msg = f"{kw_name} must be finite and positive"
        for exc, bad_vals in (
            (ValueError, (0.0, -1.0, math.inf, -math.inf, math.nan)),
            (TypeError, (True, False, 1j, torch.empty((), device="meta", dtype=torch.float32))),
        ):
            for bad in bad_vals:
                kw: dict[str, Any] = {kw_name: bad}
                with pytest.raises(exc, match=msg):
                    top_k_top_p_sample(logits, **kw)
                with pytest.raises(exc, match=msg):
                    vocab_topk(logits, 8, **kw)
                with pytest.raises(exc, match=msg):
                    speculative_verify(tlog, dt, **kw)


@pytest.mark.parametrize(
    "xform",
    [{}, {"logit_scale": 0.5, "logit_softcap": 30.0}],
    ids=["plain", "scaled-softcap"],
)
def test_meta_and_fake_tensor_tracing(xform: dict[str, float]) -> None:
    logits = torch.empty(2, 3, 128, device="meta", dtype=torch.bfloat16)
    tok = top_k_top_p_sample(logits, top_k=20, top_p=0.9, **xform)
    assert (tok.shape, tok.dtype, tok.device.type) == ((2, 3), torch.int64, "meta")

    tok2, prob2 = top_k_top_p_sample(logits, return_probs=True, **xform)
    assert (tok2.shape, prob2.shape, prob2.dtype) == ((2, 3), (2, 3), torch.float32)

    tlog = torch.empty(4, 5, 128, device="meta", dtype=torch.bfloat16)
    dt = torch.empty(4, 4, device="meta", dtype=torch.int32)
    ot, na, nt = speculative_verify(tlog, dt, **xform)
    assert (ot.shape, ot.dtype) == ((4, 5), torch.int64)
    assert (na.shape, na.dtype) == ((4,), torch.int32)
    assert (nt.shape, nt.dtype) == ((4,), torch.int64)

    ragged_tlog = torch.empty(11, 128, device="meta", dtype=torch.bfloat16)
    offsets = torch.empty(4, device="meta", dtype=torch.int32)
    sparse_dp = torch.empty(4, 4, 16, device="meta", dtype=torch.float32)
    sparse_idx = torch.empty(4, 4, 16, device="meta", dtype=torch.int32)
    ot_r, na_r, nt_r = speculative_verify(
        ragged_tlog,
        dt,
        sparse_dp,
        draft_prob_indices=sparse_idx,
        logit_offsets=offsets,
        block_verification=True,
        **xform,
    )
    assert (ot_r.shape, na_r.shape, nt_r.shape) == ((4, 5), (4,), (4,))

    tv, ti = vocab_topk(logits, 16, **xform)
    assert (tv.shape, tv.dtype, tv.device.type) == ((2, 3, 16), torch.bfloat16, "meta")
    assert (ti.shape, ti.dtype) == ((2, 3, 16), torch.int64)

    with FakeTensorMode(shape_env=ShapeEnv()):
        f_logits = torch.empty(3, 256, device="cuda", dtype=torch.bfloat16)
        f_tok, f_prob = top_k_top_p_sample(f_logits, top_k=16, return_probs=True, **xform)
        assert (f_tok.shape, f_prob.shape) == ((3,), (3,))

        f_tv, f_ti = vocab_topk(f_logits, 16, **xform)
        assert (f_tv.shape, f_tv.dtype) == ((3, 16), torch.bfloat16)
        assert (f_ti.shape, f_ti.dtype) == ((3, 16), torch.int64)

        f_tlog = torch.empty(3, 4, 256, device="cuda", dtype=torch.bfloat16)
        f_dt = torch.empty(3, 3, device="cuda", dtype=torch.int64)
        f_sp = torch.empty(3, 3, 32, device="cuda", dtype=torch.float32)
        f_si = torch.empty(3, 3, 32, device="cuda", dtype=torch.int64)
        f_ot, f_na, f_nt = speculative_verify(
            f_tlog, f_dt, f_sp, draft_prob_indices=f_si, block_verification=True, **xform
        )
        assert (f_ot.shape, f_na.shape, f_nt.shape) == ((3, 4), (3,), (3,))


def test_reference_philox_and_empty_batch() -> None:
    s = torch.tensor([0, 42, -1, 1 << 60], dtype=torch.int64)
    p = torch.tensor([0, 1, 7, 1 << 33], dtype=torch.int64)
    u0, u1 = philox4x32_10_uniforms(s, p)
    assert bool(((u0 >= 0.0) & (u0 < 1.0)).all())
    assert bool(((u1 >= 0.0) & (u1 < 1.0)).all())
    assert not torch.equal(u0, u1)

    empty_logits = torch.empty(0, 64, dtype=torch.float32)
    ids, probs = top_k_top_p_sample_reference(empty_logits, return_probs=True)
    assert (ids.shape, probs.shape) == ((0,), (0,))
    tv_empty, ti_empty = vocab_topk_reference(empty_logits, 8)
    assert (tv_empty.shape, ti_empty.shape) == ((0, 8), (0, 8))


# ---------------------------------------------------------------------------
# GPU parity, launch verification, compile, opcheck, and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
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
        _check_sample(logits, temperature=0.0, seed=7, pos=3)
    assert {"sampling_vocab_stats_kernel", "sampling_vocab_reduce_kernel"} <= set(launches_g)
    assert "sampling_vocab_compact_kernel" not in launches_g
    assert "sampling_sample_fallback_kernel" not in launches_g

    # Bounded top_k = 20 + top_p = 0.8 + min_p = 0.05: 2 launches only, bit-exact token parity.
    with capture_triton_launches() as launches_s:
        _check_sample(logits, temperature=0.7, top_k=20, top_p=0.8, min_p=0.05, seed=42, pos=19)
    assert "sampling_vocab_top64_kernel" in launches_s
    assert torch.equal(logits, logits_orig)


@pytest.mark.gpu
@_gpu
def test_gpu_sample_fallback_unbounded_ties_and_all_neginf() -> None:
    torch.manual_seed(202)
    flat = torch.randn(6, 4096, device="cuda", dtype=torch.float32) * 0.05
    with capture_triton_launches() as launches:
        _check_sample(flat, temperature=1.0, top_k=None, top_p=0.95, seed=123, pos=4)
    assert "sampling_sample_fallback_kernel" in launches

    _check_sample(flat, temperature=1.0, top_k=128, top_p=0.9, min_p=0.01, seed=456, pos=9)

    tied = torch.zeros(4, 2048, device="cuda", dtype=torch.float32)
    for tk in (1, 20, 150, None):
        for tp in (0.25, 0.75, 1.0):
            _check_sample(
                tied,
                temperature=1.0,
                top_k=tk,
                top_p=tp,
                seed=77,
                pos=11,
                msg=f"tied mismatch tk={tk} tp={tp}",
            )

    masked = torch.full((2, 128), -float("inf"), device="cuda", dtype=torch.float32)
    tm, pm = top_k_top_p_sample(masked, temperature=0.8, top_k=16, return_probs=True)
    assert (tm.tolist(), pm.tolist()) == ([0, 0], [0.0, 0.0])


@pytest.mark.gpu
@_gpu
def test_gpu_sample_penalties_bitmask_state_indices_and_batch_invariance() -> None:
    torch.manual_seed(303)
    batch, slots, vocab = 8, 12, 2053
    logits = torch.randn(batch, vocab, device="cuda", dtype=torch.bfloat16)

    allowed_bool = torch.rand(batch, vocab, device="cuda") < 0.25
    allowed_bool[:, 5] = True
    bitmask = _pack_bool_mask(allowed_bool)
    bitmask_orig = bitmask.clone()

    seen_bool = torch.rand(slots, vocab, device="cuda") < 0.3
    seen_packed = _pack_bool_mask(seen_bool)
    counts = torch.randint(0, 5, (slots, vocab), device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([11, -1, 3, 0, -1, 7, 2, 9], device="cuda", dtype=torch.int32)

    temps = torch.tensor([0.0, 0.7, 1.0, 0.0, 0.9, 1.2, 0.5, 0.8], device="cuda")
    top_ks = torch.tensor([0, 20, 0, 10, 64, 150, 5, 32], device="cuda", dtype=torch.int32)
    top_ps = torch.tensor([1.0, 0.8, 0.95, 1.0, 0.9, 0.92, 0.7, 0.0], device="cuda")
    min_ps = torch.tensor([0.0, 0.05, 0.0, 0.0, 0.1, 0.02, 0.0, 0.0], device="cuda")
    pres = torch.tensor([1.5, 1.5, 0.0, 0.8, 1.2, 0.5, 0.0, 1.0], device="cuda")
    freq = torch.tensor([0.2, 0.0, 0.3, 0.1, 0.0, 0.4, 0.0, 0.2], device="cuda")
    rep = torch.tensor([1.2, 1.0, 1.1, 1.3, 1.0, 1.15, 1.0, 1.05], device="cuda")
    seeds = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], device="cuda", dtype=torch.int64)
    positions = torch.tensor([0, 5, 12, 3, 99, 1, 7, 42], device="cuda", dtype=torch.int64)

    base_kw: dict[str, Any] = {
        "temperature": temps,
        "top_k": top_ks,
        "top_p": top_ps,
        "min_p": min_ps,
        "presence_penalty": pres,
        "repetition_penalty": rep,
        "state_indices": state_indices,
        "token_bitmask": bitmask,
        "seed": seeds,
        "pos": positions,
    }

    # 1. bool seen_mask vs bit-packed int32 seen_mask vs reference.
    tok_b, prob_b = top_k_top_p_sample(logits, seen_mask=seen_bool, return_probs=True, **base_kw)
    tok_p, prob_p = _check_sample(logits, seen_mask=seen_packed, **base_kw)
    assert torch.equal(tok_b, tok_p)
    torch.testing.assert_close(prob_b, prob_p, atol=0.0, rtol=0.0)
    assert torch.equal(bitmask, bitmask_orig)

    # 2. token_counts with presence + frequency + repetition penalties.
    tok_c, _ = _check_sample(logits, frequency_penalty=freq, token_counts=counts, **base_kw)

    # 3. Batch-order invariance for OpenAI seed under continuous batching.
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], device="cuda", dtype=torch.int64)
    perm_kw = {k: v[perm] for k, v in base_kw.items()}
    tok_perm = top_k_top_p_sample(
        logits[perm], frequency_penalty=freq[perm], token_counts=counts, **perm_kw
    )
    assert torch.equal(tok_perm, tok_c[perm])


@pytest.mark.gpu
@_gpu
def test_gpu_confident_llm_logits_partial_compaction_and_one_hot_early_exit() -> None:
    """Cover #625 confident real-LLM distributions, reduce early exit, and partial compaction."""
    torch.manual_seed(625)
    vocab = 16384

    # 1. 1-hot dominated confident logits (reduce early exit across k=20, k=100, k=None, T=0.1).
    conf_1hot = torch.randn(4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    conf_1hot[:, 0] = 26.0
    conf_1hot[:, 1:6] = torch.tensor([22.0, 19.0, 16.0, 13.0, 10.0], device="cuda").bfloat16()
    _check_sample_grid(
        conf_1hot,
        (
            (0.7, 20, 0.8, 0.05),
            (0.1, 20, 0.9, 0.0),
            (1.0, None, 0.95, 0.0),
            (0.7, 100, 1.0, 0.05),
            (0.7, 1, 1.0, 0.0),
        ),
        seed=42,
        pos=5,
    )

    # 2. Multi-token confident logits (4 tokens within 15.75 nats, p_0 < top_p -> partial compact).
    conf_multi = torch.randn(4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    conf_multi[:, 0] = 26.0
    conf_multi[:, 1:4] = torch.tensor([25.6, 25.2, 24.5], device="cuda", dtype=torch.bfloat16)
    _check_sample_grid(
        conf_multi,
        (
            (0.7, 20, 0.8, 0.05),
            (1.0, None, 0.95, 0.0),
            (0.7, 100, 0.8, 0.05),
            (0.7, 20, 1.0, 0.05),
            (1.0, None, 1.0, 1e-8),
            (1.0, 20, 1.0, 1e-8),
            (0.7, 20, 1.0, 0.0),
            (0.3, 50, 1.0, 0.0),
        ),
        seed=77,
        pos=9,
    )

    # 3. Knife-edge top_p boundary under partial compaction (18 tail tokens push p_0 < 0.8).
    knife = torch.full((4, vocab), -30.0, device="cuda", dtype=torch.float32)
    knife[:, 0], knife[:, 1], knife[:, 2:20] = 26.0, 26.0 - math.log(4.0), 10.15
    for pos in range(6):
        _check_sample(knife, temperature=1.0, top_k=20, top_p=0.8, min_p=0.0, seed=19, pos=pos)

    # 4. Bin-cliff partial compaction: 4 confident tokens in bin 0 + 400 tokens in bin 12 (>256).
    cliff = torch.full((2, vocab), -20.0, device="cuda", dtype=torch.float32)
    cliff[:, :4], cliff[:, 4:404] = torch.tensor([10.0, 9.7, 9.4, 9.1], device="cuda"), 6.9
    _check_sample_grid(
        cliff, ((1.0, 20, 0.85, 0.05), (1.0, None, 0.9, 0.0), (1.0, 100, 0.9, 0.05)), seed=31, pos=2
    )

    # 5. speculative_verify on 1-hot (resolved=3) & multi-token, incl. unnormalized dp > 1.0.
    tlog = torch.randn(2, 4, vocab, device="cuda", dtype=torch.bfloat16) * 1.8
    tlog[0, :, 0] = 26.0
    tlog[0, :, 1:6] = torch.tensor([22.0, 19.0, 16.0, 13.0, 10.0], device="cuda").bfloat16()
    tlog[1, :, 0] = 26.0
    tlog[1, :, 1:4] = torch.tensor([25.6, 25.2, 24.5], device="cuda", dtype=torch.bfloat16)
    dt = torch.tensor([[0, 7, 0], [0, 1, 2]], device="cuda", dtype=torch.int64)
    dp = torch.full((2, 3, vocab), 1e-4, device="cuda", dtype=torch.bfloat16)
    dp[0, 0, 0], dp[1, :, :4] = 2.0, 0.25  # forces rejection of 1-hot argmax token 0!
    for use_dp in (None, dp):
        _check_verify(
            tlog, dt, use_dp, temperature=0.8, top_k=20, top_p=0.9, min_p=0.05, seed=55, pos=3
        )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_fallback_radix_large_topk_and_zero_cluster(dtype: torch.dtype) -> None:
    """Cover #626 forced fallbacks: top_k=100/400 radix+4-way, flat dual-bracket & zero-cluster."""
    torch.manual_seed(626 + (0 if dtype is torch.bfloat16 else 1 if dtype is torch.float16 else 2))
    vocab = 8192
    flat = (torch.randn(6, vocab, device="cuda", dtype=torch.float32) * 0.5).to(dtype)

    _check_sample_grid(
        flat,
        (
            (1.5, 100, 0.98, 0.0),
            (1.5, 100, 1.0, 0.0),
            (1.5, 400, 0.98, 0.0),
            (1.5, 400, 1.0, 0.02),
            (1.0, None, 0.95, 0.0),
            (1.0, None, 0.25, 0.0),
        ),
        seed=123,
        pos=4,
    )

    # Mixed continuous batch: fast-path rows + k=100 poison + k=400 + flat top_p + greedy.
    _check_sample(
        flat,
        temperature=torch.tensor([0.7, 1.5, 1.5, 1.0, 0.0, 0.8], device="cuda"),
        top_k=torch.tensor([20, 100, 400, 0, 20, 1], device="cuda", dtype=torch.int32),
        top_p=torch.tensor([0.8, 0.98, 0.95, 0.95, 1.0, 0.9], device="cuda"),
        min_p=torch.tensor([0.05, 0.0, 0.01, 0.0, 0.0, 0.0], device="cuda"),
        seed=88,
        pos=12,
    )

    tlog = (torch.randn(3, 4, vocab, device="cuda", dtype=torch.float32) * 0.5).to(dtype)
    dt = torch.randint(0, vocab, (3, 3), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(3, 3, vocab, device="cuda") * 0.5, dim=-1).to(dtype)
    for tk, tp in ((100, 0.98), (400, 0.98), (None, 0.95)):
        for use_dp in (None, dp):
            _check_verify(
                tlog,
                dt,
                use_dp,
                temperature=1.5,
                top_k=tk,
                top_p=tp,
                seed=91,
                pos=6,
                msg=f"verify fb mismatch dtype={dtype} tk={tk} dp={use_dp is not None}",
            )

    if dtype is torch.float32:
        # Multi-exponent FP32 cluster near zero + exact 400-token Codex row.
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
        cluster = torch.tensor([[*r, 0.0] for r in rows], device="cuda", dtype=torch.float32)
        for tk in (None, 350):
            for pos in range(4):
                _check_sample(
                    cluster, temperature=1.0, top_k=tk, top_p=0.95, min_p=0.0, seed=42, pos=pos
                )
        codex_row = torch.tensor([rows[0]], device="cuda", dtype=torch.float32)
        _check_sample(codex_row, temperature=1.0, top_k=None, top_p=0.95, min_p=0.0, seed=42, pos=0)
        _check_verify(
            codex_row.unsqueeze(1).expand(1, 3, -1).contiguous(),
            torch.tensor([[390, 10]], device="cuda", dtype=torch.int64),
            temperature=1.0,
            top_k=None,
            top_p=0.95,
            min_p=0.0,
            seed=42,
            pos=0,
        )


@pytest.mark.gpu
@_gpu
def test_gpu_numerical_boundaries_hist_shift_and_extreme_temps() -> None:
    torch.manual_seed(910)
    # 1. Late-vocab +25 nat spike tests online histogram anchor shift-merge.
    spike = torch.randn(3, 16384, device="cuda", dtype=torch.float32) * 0.5
    spike[:, -3:] = torch.tensor([24.4, 24.7, 25.0], device="cuda")
    spike[:, 4096] = 24.2
    _check_sample(spike, temperature=0.8, top_k=16, top_p=0.9, seed=31, pos=5)

    # 2. Extreme logit magnitude (|g_max| > 1e5) and chunks straddling the -1e5 lattice guard.
    for offset in (2.5e5, -2.5e5):
        ext = torch.randn(2, 4096, device="cuda", dtype=torch.float32) + offset
        _check_sample(ext, temperature=1.0, top_k=16, top_p=0.9, seed=17, pos=2)
    straddle = torch.full((2, 16384), -100001.1, device="cuda", dtype=torch.float32)
    straddle[:, 100] = -100000.6
    straddle[:, -3:] = torch.tensor([-99999.5, -99999.2, -99999.0], device="cuda")
    _check_sample(straddle, temperature=1.0, top_k=16, top_p=0.9, seed=21, pos=4)

    # 3. Positive temperatures < 1e-30 (must not clamp inv_t) & huge T > 1e30 with -inf.
    logits_tiny = torch.tensor([[0.0, 1e-35]] * 3, device="cuda", dtype=torch.float32)
    for temp in (1e-35, torch.tensor([1e-35, 1e-37, 0.5], device="cuda")):
        for pos in range(4):
            _check_sample(logits_tiny, temperature=temp, seed=42, pos=pos)

    logits_fb = torch.zeros((2, 512), device="cuda", dtype=torch.float32)
    logits_fb[:, 7] = 1e-35
    _check_sample(logits_fb, temperature=1e-35, top_k=None, top_p=0.99, seed=9, pos=1)

    tlog_t = torch.zeros((2, 3, 2), device="cuda", dtype=torch.float32)
    tlog_t[:, :, 1] = 1e-35
    dt_t = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    dp_t = torch.full((2, 2, 2), 0.5, device="cuda", dtype=torch.float32)
    for use_dp in (None, dp_t):
        _check_verify(tlog_t, dt_t, use_dp, temperature=1e-35, seed=17, pos=2)

    logits_huge = torch.tensor([[1.0, 2.0, float("-inf"), 3.0]], device="cuda")
    _check_sample(logits_huge, temperature=1e35, seed=3, pos=0)

    # 4. Repeated draft tokens: presence/repetition idempotent, frequency cumulative.
    tlog_r = torch.randn(2, 5, 4096, device="cuda", dtype=torch.float32)
    tlog_r[:, :, 7] += 4.0
    dt_r = torch.tensor([[7, 7, 7, 7], [7, 13, 7, 13]], device="cuda", dtype=torch.int64)
    seen_bool = torch.zeros(2, 4096, device="cuda", dtype=torch.bool)
    seen_bool[1, 7] = True
    verify_ctrl: dict[str, Any] = {
        "temperature": torch.tensor([0.7, 0.9], device="cuda"),
        "top_k": torch.tensor(20, device="cuda", dtype=torch.int32),
        "top_p": torch.tensor([0.85, 0.95], device="cuda"),
        "min_p": torch.tensor(0.02, device="cuda"),
        "seed": torch.tensor([11, 22], device="cuda", dtype=torch.int64),
        "pos": torch.tensor(3, device="cuda", dtype=torch.int64),
    }
    for pen_kw in (
        {"presence_penalty": 2.0, "repetition_penalty": 1.4},
        {
            "presence_penalty": 2.0,
            "repetition_penalty": 1.4,
            "seen_mask": _pack_bool_mask(seen_bool),
        },
        {
            "presence_penalty": 1.5,
            "repetition_penalty": 1.3,
            "frequency_penalty": 0.7,
            "token_counts": seen_bool.to(torch.int32),
        },
    ):
        _check_verify(tlog_r, dt_r, **verify_ctrl, **pen_kw)


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_masked_oob_int64_and_large_gaps() -> None:
    torch.manual_seed(707)
    # 1. Fully masked steps (-inf row + fully masked bonus bitmask) emit token 0.
    tlog = torch.full((2, 3, 128), -10.0, device="cuda", dtype=torch.float32)
    tlog[0, :, :] = float("-inf")
    tlog[1, 0, 5], tlog[1, 1, 9], tlog[1, 2, 13] = 20.0, 20.0, 20.0
    dt = torch.tensor([[3, 4], [5, 9]], device="cuda", dtype=torch.int64)
    bitmask = torch.full((2, 3, 4), -1, device="cuda", dtype=torch.int32)
    bitmask[1, 2, :] = 0
    dp_u = torch.full((2, 2, 128), 1.0 / 128, device="cuda", dtype=torch.float32)
    for use_dp in (None, dp_u):
        _, _, nt = _check_verify(
            tlog, dt, use_dp, temperature=1.0, top_k=16, token_bitmask=bitmask, seed=19, pos=3
        )
        assert nt.tolist() == [0, 0]

    # 2. Out-of-range int64 draft IDs (2**32) must not alias low 32 bits (fast, fallback, penalty).
    tlog_v1 = torch.zeros((1, 2, 1), device="cuda", dtype=torch.float32)
    dt_v1 = torch.tensor([[1 << 32]], device="cuda", dtype=torch.int64)
    for tk in (1, None):
        _, na, nt = _check_verify(tlog_v1, dt_v1, temperature=1.0, top_k=tk, seed=5, pos=1)
        assert (na.item(), nt.item()) == (0, 0)

    _, na_fb, _ = _check_verify(
        torch.zeros((1, 2, 512), device="cuda"),
        torch.tensor([[(1 << 32) + 7]], device="cuda", dtype=torch.int64),
        temperature=1.0,
        top_k=None,
        top_p=0.99,
        seed=11,
        pos=2,
    )
    assert na_fb.item() == 0

    tlog_pen = torch.full((1, 3, 64), -10.0, device="cuda", dtype=torch.float32)
    tlog_pen[0, 0, 0], tlog_pen[0, 1, 0], tlog_pen[0, 1, 1] = 20.0, 5.0, 2.0
    _check_verify(
        tlog_pen,
        torch.tensor([[1 << 32, 0]], device="cuda", dtype=torch.int64),
        temperature=0.0,
        presence_penalty=10.0,
    )

    # 3. Extreme int64 valid_len values + extreme +/-1e30 logit dynamic range.
    tlog_e = torch.randn((4, 4, 256), device="cuda", dtype=torch.float32)
    tlog_e[0, :, :] = -1.0e30
    tlog_e[0, :, 5] = 1.0e30
    dt_e = torch.randint(0, 256, (4, 3), device="cuda", dtype=torch.int64)
    dt_e[0, :] = 5
    vl_e = torch.tensor(
        [(1 << 63) - 1, -(1 << 32), -(1 << 63), 1], device="cuda", dtype=torch.int64
    )
    for temp in (0.0, 0.8):
        _, na_e, nt_e = _check_verify(
            tlog_e, dt_e, valid_len=vl_e, temperature=temp, top_k=20, top_p=0.9, seed=17, pos=4
        )
        assert (na_e[0].item(), na_e[1].item(), nt_e[1].item()) == (3, 0, -1)
        assert (na_e[2].item(), nt_e[2].item()) == (0, -1)


# ---------------------------------------------------------------------------
# vocab_topk GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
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

    with capture_triton_launches() as launches_k1:
        _check_topk(logits, 1)
    assert {"sampling_topk_stats_kernel", "sampling_topk_reduce_kernel"} <= set(launches_k1)
    assert not (
        {
            "sampling_topk_compact_kernel",
            "sampling_topk_top64_kernel",
            "sampling_topk_fallback_kernel",
        }
        & set(launches_k1)
    )

    for k in (5, 16, 64):
        if k <= vocab_size:
            with capture_triton_launches() as launches_fk:
                _check_topk(logits, k)
            assert {"sampling_topk_compact_kernel", "sampling_topk_top64_kernel"} <= set(
                launches_fk
            )

    assert torch.equal(logits, logits_orig)


@pytest.mark.gpu
@_gpu
def test_gpu_vocab_topk_fallback_extremes_and_shapes() -> None:
    torch.manual_seed(801)
    mixed = torch.randn(8, 2048, device="cuda", dtype=torch.float32)
    mixed[1].zero_()  # >256 ties -> fallback
    mixed[2].fill_(float("-inf"))  # all -inf -> reduce early exit
    mixed[3].fill_(float("-inf"))
    mixed[3, 17], mixed[3, 999] = 2.5, -4.0  # < k finite values
    mixed[4, :3] = 50.0  # sharp >15.75-nat gap
    mixed[5, 5], mixed[5, 2], mixed[5, 100] = float("inf"), float("inf"), float("-inf")
    mixed[6].fill_(0.0)
    mixed[6, :4] = torch.tensor([-0.0, 0.0, 1e-40, -1e-40], device="cuda")
    mixed[7, :2] = 1e7  # exceeds 1e5 lattice guard
    for k in (1, 8, 16, 64):
        _check_topk(mixed, k, msg=f"mixed extreme mismatch k={k}")

    small = torch.tensor([[0.0, -float("inf"), 1.0, 0.0, float("inf")]], device="cuda")
    _check_topk(small, 5)

    # Multi-chunk V=151,936 +inf mixtures across chunks (guards against +inf - +inf NaN bins).
    large_inf = torch.randn(4, 151_936, device="cuda", dtype=torch.bfloat16)
    large_inf[0, 12_345] = float("inf")
    large_inf[1, [10, 50_000, 150_000]] = float("inf")
    large_inf[2].fill_(float("inf"))
    large_inf[3, :5], large_inf[3, 5:] = float("inf"), float("-inf")
    for k in (1, 2, 16, 64):
        _check_topk(large_inf, k)

    # 1-D, 3-D, non-contiguous, and zero-row shapes.
    x_nc = torch.randn(128, 6, device="cuda", dtype=torch.float32).t()[:, ::2]
    assert not x_nc.is_contiguous()
    for x, exp_shape in (
        (torch.randn(512, device="cuda", dtype=torch.float16), (16,)),
        (torch.randn(2, 3, 256, device="cuda", dtype=torch.bfloat16), (2, 3, 16)),
        (x_nc, (6, 16)),
    ):
        vals, _ = _check_topk(x, 16)
        assert vals.shape == exp_shape

    v_e, i_e = vocab_topk(torch.empty(2, 0, 128, device="cuda", dtype=torch.bfloat16), 16)
    assert (v_e.shape, i_e.shape) == ((2, 0, 16), (2, 0, 16))


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("vocab_size", [2048, 8192])
def test_gpu_vocab_topk_fallback_no_intra_cta_race(vocab_size: int) -> None:
    """Guard against intra-CTA scratch races when fallback collects k=64 across warps/tiles."""
    torch.manual_seed(909 + vocab_size)
    logits = torch.randn(64, vocab_size, device="cuda", dtype=torch.float32)
    logits[:32, 0] = 1e7  # exceeds 1e5 lattice guard -> guaranteed fallback
    logits[32:, [0, vocab_size - 1]] = float("inf")  # +inf across tiles -> fallback
    ref_v, ref_i = vocab_topk_reference(logits, 64)

    with capture_triton_launches() as launches:
        got_v, got_i = vocab_topk(logits, 64)
    assert "sampling_topk_fallback_kernel" in launches
    assert torch.equal(got_i, ref_i)
    assert torch.equal(got_v, ref_v)

    # Repeatedly dirty caching-allocator scratch before launching fallback to expose races.
    for trial in range(16):
        junk = torch.randint(0, 1 << 30, (64, 256), device="cuda", dtype=torch.int64)
        del junk
        got_v, got_i = vocab_topk(logits, 64)
        assert torch.equal(got_i, ref_i), f"fallback topk ids race V={vocab_size} trial={trial}"
        assert torch.equal(got_v, ref_v), f"fallback topk vals race V={vocab_size} trial={trial}"


# ---------------------------------------------------------------------------
# speculative_verify (token-by-token & block verification) GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("use_draft_probs", [False, True])
@pytest.mark.parametrize("top_k", [20, None])
def test_gpu_speculative_verify_padded_ragged_valid_len_and_intra_round_penalties(
    use_draft_probs: bool, top_k: int | None
) -> None:
    torch.manual_seed(404 + int(use_draft_probs) * 10 + (0 if top_k is None else top_k))
    batch, num_draft, vocab = 6, 4, 3077
    scale = 0.08 if top_k is None else 1.0
    target_logits = (torch.randn(batch, num_draft + 1, vocab, device="cuda") * scale).bfloat16()

    draft_tokens = torch.randint(0, vocab, (batch, num_draft), device="cuda", dtype=torch.int64)
    draft_tokens[0, 0] = target_logits[0, 0].argmax()
    draft_tokens[0, 1] = target_logits[0, 1].argmax()
    draft_tokens[1, 0] = target_logits[1, 0].argmax()
    draft_tokens[2, 0] = -1  # invalid draft token must be cleanly rejected
    valid_len = torch.tensor([4, 2, 3, 0, -1, 1], device="cuda", dtype=torch.int32)
    draft_probs = (
        torch.softmax(
            torch.randn(batch, num_draft, vocab, device="cuda") * scale, dim=-1
        ).bfloat16()
        if use_draft_probs
        else None
    )

    temps = torch.tensor([0.0, 0.8, 0.9, 0.7, 0.8, 0.0], device="cuda")
    seen_bool = torch.rand(10, vocab, device="cuda") < 0.1
    seen_bool[:, int(draft_tokens[0, 0].item())] = False
    seen_bool[:, int(draft_tokens[1, 0].item())] = False
    seen_packed = _pack_bool_mask(seen_bool)
    state_indices = torch.tensor([0, 3, -1, 5, 7, 2], device="cuda", dtype=torch.int32)
    allowed = torch.rand(batch, num_draft + 1, vocab, device="cuda") < 0.6
    allowed[:, :, 0] = True
    bitmask = _pack_bool_mask(allowed)
    seeds = torch.tensor([1, 2, 3, 4, 5, 6], device="cuda", dtype=torch.int64)
    positions = torch.tensor([10, 20, 30, 40, 50, 60], device="cuda", dtype=torch.int64)

    shared_kw: dict[str, Any] = {
        "valid_len": valid_len,
        "temperature": temps,
        "top_k": top_k,
        "top_p": 0.92,
        "min_p": 0.02,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.1,
        "seen_mask": seen_packed,
        "state_indices": state_indices,
        "seed": seeds,
        "pos": positions,
    }
    ot, na, nt = _check_verify(
        target_logits, draft_tokens, draft_probs, token_bitmask=bitmask, **shared_kw
    )

    # Inactive slot b=4 (valid_len == -1) outputs all -1 and num_accepted == 0.
    assert (na[4].item(), nt[4].item()) == (0, -1)
    assert bool((ot[4] == -1).all())

    # Active K=0 slot b=3 (valid_len == 0) must match top_k_top_p_sample BIT-FOR-BIT.
    row3_kw = {
        k: (v[3:4] if isinstance(v, torch.Tensor) and k != "seen_mask" else v)
        for k, v in shared_kw.items()
        if k != "valid_len"
    }
    direct_tok = top_k_top_p_sample(target_logits[3:4, 0], token_bitmask=bitmask[3:4, 0], **row3_kw)
    assert (na[3].item(), nt[3].item(), ot[3, 0].item()) == (
        0,
        direct_tok[0].item(),
        direct_tok[0].item(),
    )

    # Ragged 2-D target_logits + logit_offsets must match padded 3-D bit-for-bit.
    ragged_logits, ragged_bitmask, logit_offsets = _pack_ragged_verify_inputs(
        target_logits, bitmask, valid_len
    )
    _assert_tensors_equal(
        speculative_verify(
            ragged_logits,
            draft_tokens,
            draft_probs,
            logit_offsets=logit_offsets,
            token_bitmask=ragged_bitmask,
            **shared_kw,
        ),
        (ot, na, nt),
    )

    # Intra-round presence penalty flips step 1 even when pre-round seen_mask is None.
    if not use_draft_probs and top_k == 20:
        tlog_f = torch.full((1, 3, 64), -10.0, device="cuda", dtype=torch.float32)
        tlog_f[0, 0, 7], tlog_f[0, 1, 7], tlog_f[0, 1, 9], tlog_f[0, 2, 11] = 5.0, 5.0, 4.5, 5.0
        dt_f = torch.tensor([[7, 7]], device="cuda", dtype=torch.int64)
        ot_f, na_f, nt_f = speculative_verify(tlog_f, dt_f, temperature=0.0, presence_penalty=2.0)
        assert (na_f.tolist(), nt_f.tolist(), ot_f.tolist()) == ([1], [9], [[7, 9, -1]])


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_block_verification_parity_and_launches() -> None:
    torch.manual_seed(802)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        b, k, v = 4, 5, 2048
        tlog_fast = torch.randn(b, k + 1, v, device="cuda", dtype=dtype)
        tlog_fb = (torch.randn(b, k + 1, v, device="cuda") * 0.05).to(dtype)
        dt = torch.randint(0, v, (b, k), device="cuda", dtype=torch.int64)
        dp = torch.softmax(torch.randn(b, k, v, device="cuda") * 0.5, dim=-1).to(dtype)

        # Dirac and K=1 dense use 7 launches; greedy uses no fallback; K>1 dense uses 8 launches.
        l_dirac = _verify_with_launches(
            tlog_fast,
            dt,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            seed=11,
            pos=3,
            block_verification=True,
        )
        assert "sampling_verify_fallback_thresholds_kernel" in l_dirac
        assert "sampling_verify_block_residual_fallback_kernel" not in l_dirac
        assert len(l_dirac) == 7

        l_greedy = _verify_with_launches(
            tlog_fast, dt, dp, temperature=0.0, seed=11, pos=3, block_verification=True
        )
        assert not (
            {
                "sampling_verify_fallback_thresholds_kernel",
                "sampling_verify_block_residual_fallback_kernel",
            }
            & set(l_greedy)
        )

        l_k1 = _verify_with_launches(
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
        assert "sampling_verify_block_residual_fallback_kernel" not in l_k1
        assert len(l_k1) == 7

        for tlog_case, tk, tp in (
            (tlog_fast, 20, 0.9),
            (tlog_fb, None, 0.95),
            (tlog_fb, 100, 0.98),
        ):
            l_dense = _verify_with_launches(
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
            assert {
                "sampling_verify_fallback_thresholds_kernel",
                "sampling_verify_block_residual_fallback_kernel",
            } <= set(l_dense)
            assert len(l_dense) == 8

    # Regression: repeated alternating fast/fallback dense calls must be bit-exact (no RAW race).
    tlog_fast = torch.randn(4, 6, 2048, device="cuda", dtype=torch.bfloat16)
    tlog_fb = (torch.randn(4, 6, 2048, device="cuda") * 0.05).bfloat16()
    dt = torch.randint(0, 2048, (4, 5), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(4, 5, 2048, device="cuda") * 0.5, dim=-1).bfloat16()
    base_kw: dict[str, Any] = {"temperature": 1.0, "seed": 23, "pos": 5, "block_verification": True}
    ref_rep = speculative_verify_reference(tlog_fb, dt, dp, top_k=None, top_p=0.95, **base_kw)
    for _ in range(12):
        speculative_verify(tlog_fast, dt, dp, top_k=20, top_p=0.9, **base_kw)
        _assert_tensors_equal(
            speculative_verify(tlog_fb, dt, dp, top_k=None, top_p=0.95, **base_kw), ref_rep
        )


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_block_verification_mixed_ragged_and_subnormal() -> None:
    torch.manual_seed(812)
    # 1. Mixed-resolution sequence (fast, 1-hot, fallback, all -inf) + OOB/negative dp controls.
    v_mix = 2048
    tlog_mix = torch.zeros(4, 5, v_mix, device="cuda", dtype=torch.float32)
    tlog_mix[0, 0] = torch.randn(v_mix, device="cuda") * 2.5
    tlog_mix[0, 1], tlog_mix[0, 1, 7] = -20.0, 25.0  # 1-hot (resolved=3)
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
    for use_dp in (None, dp_mix):
        _check_verify(
            tlog_mix,
            dt_mix,
            use_dp,
            valid_len=torch.tensor([4, 3, -1, 0], device="cuda", dtype=torch.int32),
            temperature=torch.tensor([1.0, 0.8, 1.0, 0.0], device="cuda"),
            top_k=None,
            top_p=0.95,
            seed=37,
            pos=2,
            block_verification=True,
        )

    # 2. Ragged logit_offsets + grammar bitmask + token_counts + state_indices + penalties.
    b_r, k_r, v_r = 3, 4, 1029
    ragged_tlog = torch.randn(12, v_r, device="cuda", dtype=torch.bfloat16)
    allowed = torch.rand(12, v_r, device="cuda") < 0.4
    allowed[:, 3] = True
    dt_r = torch.randint(0, v_r, (b_r, k_r), device="cuda", dtype=torch.int64)
    dp_r = torch.softmax(torch.randn(b_r, k_r, v_r, device="cuda"), dim=-1)
    ragged_kw: dict[str, Any] = {
        "valid_len": torch.tensor([4, 2, 3], device="cuda", dtype=torch.int32),
        "logit_offsets": torch.tensor([0, 5, 8], device="cuda", dtype=torch.int32),
        "temperature": 0.9,
        "top_k": 24,
        "top_p": 0.92,
        "min_p": 0.02,
        "presence_penalty": 0.5,
        "frequency_penalty": 0.3,
        "repetition_penalty": 1.15,
        "token_counts": torch.randint(0, 4, (5, v_r), device="cuda", dtype=torch.int32),
        "state_indices": torch.tensor([2, -1, 4], device="cuda", dtype=torch.int32),
        "token_bitmask": _pack_bool_mask(allowed),
        "seed": 71,
        "pos": 9,
        "block_verification": True,
    }
    for use_dp in (None, dp_r):
        _check_verify(ragged_tlog, dt_r, use_dp, **ragged_kw)

    # 3. Subnormal positive draft_probs (0 < q < 1e-38) preserve exact FP32 p / q ratio.
    sub_tlog = torch.full((64, 2, 8), -1000.0, device="cuda", dtype=torch.float32)
    sub_tlog[:, :, 1] = 0.0
    sub_tlog[:, 0, 0] = -90.5  # exp(-90.5) ~= 4.97e-40 (subnormal FP32)
    sub_dp = torch.zeros((64, 1, 8), device="cuda", dtype=torch.float32)
    sub_dp[:, 0, 0], sub_dp[:, 0, 1] = 1e-39, 1.0 - 1e-39
    _check_verify(
        sub_tlog,
        torch.zeros((64, 1), device="cuda", dtype=torch.int64),
        sub_dp,
        temperature=1.0,
        seed=42,
        pos=torch.arange(64, device="cuda", dtype=torch.int64) * 2,
        block_verification=True,
    )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("use_draft_probs", [False, True])
def test_gpu_speculative_verify_statistical_losslessness(use_draft_probs: bool) -> None:
    """Monte Carlo verification of exact marginal & joint distributions (token-by-token & block)."""
    n_trials, vocab = 40000, 64
    pos = torch.arange(n_trials, device="cuda", dtype=torch.int64)

    # 1. Token-by-token Leviathan/Chen preserves exact target marginal p(x).
    target_p = torch.softmax(torch.tensor([1.2, 0.7, 0.2, -0.3], device="cuda"), dim=0)
    _, tlog = _make_mc_tlog((target_p, target_p), n_trials, vocab)
    if use_draft_probs:
        dt, dprobs = _sample_mc_drafts(
            (torch.tensor([0.15, 0.45, 0.25, 0.15], device="cuda"),),
            n_trials,
            vocab,
            seed_base=9999,
            pos=pos,
        )
    else:
        dt, dprobs = torch.ones((n_trials, 1), device="cuda", dtype=torch.int64), None
    ot, _, _ = speculative_verify(tlog, dt, dprobs, temperature=1.0, seed=12345, pos=pos)
    torch.testing.assert_close(
        torch.bincount(ot[:, 0], minlength=4)[:4].float() / n_trials, target_p, atol=0.015, rtol=0.0
    )

    # 2. Block verification (K=2): exact marginal p0, joint p0*p1, and higher acceptance than std.
    p0 = torch.tensor([0.25, 0.35, 0.25, 0.15], device="cuda")
    p1 = torch.tensor([0.60, 0.20, 0.10, 0.10], device="cuda")
    p2 = torch.tensor([0.10, 0.30, 0.40, 0.20], device="cuda")
    tlog_s, tlog_b = _make_mc_tlog((p0, p1, p2), n_trials, vocab)
    pos3 = pos * 3
    if use_draft_probs:
        dt_b, dp_b = _sample_mc_drafts(
            (
                torch.tensor([0.50, 0.20, 0.15, 0.15], device="cuda"),
                torch.tensor([0.20, 0.30, 0.25, 0.25], device="cuda"),
            ),
            n_trials,
            vocab,
            seed_base=7777,
            pos=pos3,
        )
    else:
        dt_b = torch.tensor([[1, 2]], device="cuda", dtype=torch.int64).expand(n_trials, 2)
        dp_b = None
    ot_blk, na_blk, _ = speculative_verify(
        tlog_b, dt_b, dp_b, temperature=1.0, seed=54321, pos=pos3, block_verification=True
    )
    torch.testing.assert_close(
        torch.bincount(ot_blk[:, 0], minlength=4)[:4].float() / n_trials, p0, atol=0.015, rtol=0.0
    )
    ext1 = top_k_top_p_sample(
        tlog_s[1].unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=99999, pos=pos3
    )
    tok1 = torch.where(na_blk >= 1, ot_blk[:, 1], ext1)
    joint_emp = torch.bincount(ot_blk[:, 0] * 4 + tok1, minlength=16)[:16].float().reshape(4, 4)
    torch.testing.assert_close(
        joint_emp / n_trials, p0[:, None] * p1[None, :], atol=0.015, rtol=0.0
    )
    if use_draft_probs:
        _, na_std, _ = speculative_verify(
            tlog_b, dt_b, dp_b, temperature=1.0, seed=54321, pos=pos3, block_verification=False
        )
        assert float(na_blk.float().mean().item()) > float(na_std.float().mean().item()) + 0.03


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_block_k3_and_masked_step_lossless() -> None:
    """Verify K=3 joint distribution p0*p1*p2 and all-masked (-inf) future step marginal p0."""
    # 1. All-masked (-inf, resolved=2) future draft step preserves exact marginal p0.
    n_mask, pos_m = 40000, torch.arange(40000, device="cuda", dtype=torch.int64) * 3
    p0_m = torch.tensor([0.4, 0.6], device="cuda")
    tlog_m = torch.full((3, 16), float("-inf"), device="cuda")
    tlog_m[0, :2] = torch.log(p0_m)
    tlog_m = tlog_m.unsqueeze(0).expand(n_mask, 3, 16).contiguous()
    dt_q, dp_m = _sample_mc_drafts(
        (torch.tensor([0.8, 0.2], device="cuda"), torch.full((4,), 0.25, device="cuda")),
        n_mask,
        16,
        seed_base=1111,
        pos=pos_m,
        neg_fill=float("-inf"),
    )
    dt_q[:, 1] = 0
    for dt_m, use_dp in (
        (torch.zeros((n_mask, 2), device="cuda", dtype=torch.int64), None),
        (dt_q, dp_m),
    ):
        ot_m, _, _ = speculative_verify(
            tlog_m, dt_m, use_dp, temperature=1.0, seed=12345, pos=pos_m, block_verification=True
        )
        torch.testing.assert_close(
            torch.bincount(ot_m[:, 0], minlength=2)[:2].float() / n_mask, p0_m, atol=0.015, rtol=0.0
        )

    # 2. Exact 3-step joint distribution P(x_0, x_1, x_2) == p_0 * p_1 * p_2.
    n_trials, vocab = 60000, 32
    p_steps = tuple(
        torch.tensor(p, device="cuda")
        for p in ((0.25, 0.45, 0.30), (0.60, 0.25, 0.15), (0.20, 0.55, 0.25), (0.30, 0.30, 0.40))
    )
    q_steps = tuple(
        torch.tensor(q, device="cuda")
        for q in ((0.50, 0.25, 0.25), (0.20, 0.50, 0.30), (0.50, 0.25, 0.25))
    )
    tlog_s, tlog_k3 = _make_mc_tlog(p_steps, n_trials, vocab)
    pos = torch.arange(n_trials, device="cuda", dtype=torch.int64) * 4
    dt, dp = _sample_mc_drafts(q_steps, n_trials, vocab, seed_base=7000, pos=pos)
    ot_blk, na_blk, _ = speculative_verify(
        tlog_k3, dt, dp, temperature=1.0, seed=54321, pos=pos, block_verification=True
    )
    ext1 = top_k_top_p_sample(
        tlog_s[1].unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=91001, pos=pos
    )
    ext2 = top_k_top_p_sample(
        tlog_s[2].unsqueeze(0).expand(n_trials, vocab), temperature=1.0, seed=91002, pos=pos
    )
    tok1 = torch.where(na_blk >= 1, ot_blk[:, 1], ext1)
    tok2 = torch.where(na_blk >= 2, ot_blk[:, 2], ext2)
    joint_emp = torch.bincount(ot_blk[:, 0] * 9 + tok1 * 3 + tok2, minlength=27)[:27].float()
    joint_exp = (
        p_steps[0][:, None, None] * p_steps[1][None, :, None] * p_steps[2][None, None, :]
    ).reshape(-1)
    torch.testing.assert_close(joint_emp / n_trials, joint_exp, atol=0.015, rtol=0.0)


# ---------------------------------------------------------------------------
# Fused logit_scale & logit_softcap GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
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
    xform: dict[str, Any] = {"logit_scale": logit_scale, "logit_softcap": logit_softcap}
    logits = (torch.randn(4, vocab, device="cuda") * 20.0).to(dtype)
    logits[3], logits[3, 5] = -120.0, -60.0

    for kw in (
        dict(temperature=0.0, **xform),
        dict(temperature=0.8, top_k=24, top_p=0.9, min_p=0.02, seed=17, pos=9, **xform),
    ):
        _check_sample(logits, tol=2e-5, **kw)

    val_tol = 1e-4 if dtype is torch.float32 else 0.0
    for k_val in (1, 16):
        _check_topk(logits, k_val, tol=val_tol, **xform)

    tlog = (torch.randn(3, 4, vocab, device="cuda") * 18.0).to(dtype)
    dt = torch.randint(0, vocab, (3, 3), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(3, 3, vocab, device="cuda"), dim=-1)
    for block_v in (False, True):
        _check_verify(
            tlog,
            dt,
            dp,
            temperature=0.9,
            top_k=24,
            top_p=0.92,
            seed=23,
            pos=5,
            block_verification=block_v,
            **xform,
        )


@pytest.mark.gpu
@_gpu
def test_gpu_logit_transforms_order_penalties_and_fallbacks() -> None:
    """Verify scale -> softcap -> bitmask -> penalties order, huge softcap, and fallback paths."""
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
    tok_m, prob_m = _check_sample(
        logits,
        tol=2e-5,
        temperature=0.7,
        presence_penalty=1.0,
        frequency_penalty=0.5,
        repetition_penalty=1.2,
        token_counts=counts,
        token_bitmask=_pack_bool_mask(allowed),
        seed=31,
        pos=4,
        logit_scale=0.5,
        logit_softcap=10.0,
    )
    assert tok_m[0].item() == 17
    torch.testing.assert_close(prob_m[0], torch.tensor(1.0, device="cuda"), atol=1e-6, rtol=0.0)

    # Fallback kernels on saturated ties and all--inf rows with scale + softcap.
    xform: dict[str, Any] = {"logit_scale": 0.5, "logit_softcap": 30.0}
    flat_hi = torch.full((3, vocab), 500.0, device="cuda", dtype=torch.float32)
    flat_hi[1].fill_(-float("inf"))
    flat_hi[2, :300], flat_hi[2, 300:] = 600.0, -600.0

    with capture_triton_launches() as fb_topk_launches:
        _check_topk(flat_hi, 16, tol=1e-5, **xform)
    assert "sampling_topk_fallback_kernel" in fb_topk_launches

    with capture_triton_launches() as fb_samp_launches:
        _check_sample(flat_hi, tol=2e-5, temperature=1.0, top_p=0.9, seed=41, pos=3, **xform)
    assert "sampling_sample_fallback_kernel" in fb_samp_launches

    tlog_fb = torch.full((2, 3, vocab), 400.0, device="cuda", dtype=torch.float32)
    tlog_fb[1, :, 320:] = -400.0
    dt_fb = torch.tensor([[3, 7], [1, 2]], device="cuda", dtype=torch.int64)
    dp_fb = torch.full((2, 2, vocab), 1.0 / vocab, device="cuda", dtype=torch.float32)
    with capture_triton_launches() as fb_ver_launches:
        _check_verify(
            tlog_fb,
            dt_fb,
            dp_fb,
            temperature=1.0,
            top_p=0.9,
            seed=55,
            pos=2,
            block_verification=True,
            **xform,
        )
    assert {
        "sampling_verify_fallback_thresholds_kernel",
        "sampling_verify_block_residual_fallback_kernel",
        "sampling_verify_fallback_sample_kernel",
    } <= set(fb_ver_launches)


# ---------------------------------------------------------------------------
# opcheck, torch.compile(fullgraph=True, dynamic=True), and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
def test_gpu_custom_ops_pass_opcheck() -> None:
    torch.manual_seed(505)
    logits = (torch.randn(3, 256, device="cuda") * 15.0).bfloat16()
    temps = torch.tensor([0.0, 0.8, 1.0], device="cuda")
    seeds = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int64)
    tlog = (torch.randn(3, 4, 256, device="cuda") * 15.0).bfloat16()
    dt = torch.randint(0, 256, (3, 3), device="cuda", dtype=torch.int64)
    dp = torch.softmax(torch.randn(3, 3, 256, device="cuda"), dim=-1)
    sp = torch.softmax(torch.randn(3, 3, 16, device="cuda"), dim=-1)
    si = torch.randint(0, 256, (3, 3, 16), device="cuda", dtype=torch.int64)
    vl = torch.tensor([3, 1, 0], device="cuda", dtype=torch.int32)
    xform = {"logit_scale": 0.5, "logit_softcap": 30.0}

    ver_kw: dict[str, Any] = {
        "valid_len": vl,
        "temperature_tensor": temps,
        "top_k": 20,
        "top_p": 0.9,
        "seed_tensor": seeds,
        "block_verification": True,
    }
    cases: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = [
        (
            torch.ops.piper_kernels.top_k_top_p_sample.default,
            (logits,),
            {
                "temperature_tensor": temps,
                "top_k": 20,
                "top_p": 0.9,
                "min_p": 0.05,
                "seed_tensor": seeds,
            },
        ),
        (
            torch.ops.piper_kernels.top_k_top_p_sample.default,
            (logits,),
            {"top_k": 20, "top_p": 0.9, **xform},
        ),
        (torch.ops.piper_kernels.speculative_verify.default, (tlog, dt), ver_kw),
        (torch.ops.piper_kernels.speculative_verify.default, (tlog, dt, dp), {**ver_kw, **xform}),
        (
            torch.ops.piper_kernels.speculative_verify.default,
            (tlog, dt, sp),
            {**ver_kw, **xform, "draft_prob_indices": si},
        ),
        (torch.ops.piper_kernels.vocab_topk.default, (logits, 1), {}),
        (torch.ops.piper_kernels.vocab_topk.default, (logits, 16), xform),
        (torch.ops.piper_kernels.vocab_topk.default, (logits, 64), {}),
    ]
    for op, args, kw in cases:
        torch.library.opcheck(op, args, kw, test_utils=("test_schema", "test_faketensor"))


@pytest.mark.gpu
@_gpu
def test_gpu_torch_compile_fullgraph_dynamic() -> None:
    """Verify fullgraph dynamic torch.compile across all ops, block verify, transforms, uint64."""
    torch.manual_seed(606)
    torch._dynamo.reset()

    def _comp(fn: Any, backend: Any = "inductor") -> Any:
        return torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)

    xform: dict[str, Any] = {"logit_scale": 0.5, "logit_softcap": 30.0}
    base_ver: dict[str, Any] = {"temperature": 0.8, "top_k": 20, "top_p": 0.9, "seed": 7}
    sample_kw: dict[str, Any] = {**base_ver, "pos": 3, **xform}
    verify_kw: dict[str, Any] = {**sample_kw, "block_verification": True}
    ccs = (
        CompileCounterWithBackend("eager"),
        CompileCounterWithBackend("eager"),
        CompileCounterWithBackend("inductor"),
        CompileCounterWithBackend("inductor"),
    )

    c_sample = _comp(
        lambda x, t, p: top_k_top_p_sample(x, temperature=t, top_k=20, top_p=0.9, seed=7, pos=p)
    )
    c_verify = _comp(
        lambda tl, d, vl, p: speculative_verify(tl, d, valid_len=vl, pos=p, **base_ver)
    )
    c_topk_k1 = _comp(lambda x: vocab_topk(x, 1), backend="eager")
    c_topk_16 = _comp(lambda x: vocab_topk(x, 16))
    c_verify_blk = _comp(
        lambda tl, d, dp, vl, p: speculative_verify(
            tl, d, dp, valid_len=vl, pos=p, block_verification=True, **base_ver
        )
    )
    cx_sample = _comp(lambda x: top_k_top_p_sample(x, **sample_kw), backend=ccs[0])
    cx_topk = _comp(lambda x: vocab_topk(x, 16, **xform), backend=ccs[1])
    cx_verify = _comp(lambda tl, d, dp: speculative_verify(tl, d, dp, **verify_kw), backend=ccs[2])
    cx_verify_sparse = _comp(
        lambda tl, d, sp, si: speculative_verify(tl, d, sp, draft_prob_indices=si, **verify_kw),
        backend=ccs[3],
    )

    first_counts: tuple[int, ...] | None = None
    with torch.inference_mode():
        for b, k_d, c_sp, v in ((2, 3, 16, 512), (5, 4, 32, 1024)):
            x = (torch.randn(b, v, device="cuda") * 15.0).bfloat16()
            t = torch.full((b,), 0.7, device="cuda")
            p = torch.arange(b, device="cuda", dtype=torch.int64)
            tlog = (torch.randn(b, k_d + 1, v, device="cuda") * 15.0).bfloat16()
            dt = torch.randint(0, v, (b, k_d), device="cuda", dtype=torch.int64)
            dp = torch.softmax(torch.randn(b, k_d, v, device="cuda"), dim=-1)
            sp = torch.softmax(torch.randn(b, k_d, c_sp, device="cuda"), dim=-1)
            si = torch.randint(0, v, (b, k_d, c_sp), device="cuda", dtype=torch.int64)
            vl = torch.full((b,), k_d, device="cuda", dtype=torch.int32)

            assert torch.equal(
                c_sample(x, t, p),
                top_k_top_p_sample_reference(x, temperature=t, top_k=20, top_p=0.9, seed=7, pos=p),
            )
            _assert_tensors_equal(
                c_verify(tlog, dt, vl, p),
                speculative_verify_reference(tlog, dt, valid_len=vl, pos=p, **base_ver),
            )
            _assert_tensors_equal(c_topk_k1(x), vocab_topk_reference(x, 1))
            _assert_tensors_equal(c_topk_16(x), vocab_topk_reference(x, 16))
            _assert_tensors_equal(
                c_verify_blk(tlog, dt, dp, vl, p),
                speculative_verify_reference(
                    tlog, dt, dp, valid_len=vl, pos=p, block_verification=True, **base_ver
                ),
            )
            assert torch.equal(cx_sample(x), top_k_top_p_sample_reference(x, **sample_kw))
            _assert_tensors_equal(cx_topk(x), vocab_topk_reference(x, 16, **xform))
            _assert_tensors_equal(
                cx_verify(tlog, dt, dp), speculative_verify_reference(tlog, dt, dp, **verify_kw)
            )
            _assert_tensors_equal(
                cx_verify_sparse(tlog, dt, sp, si),
                speculative_verify_reference(tlog, dt, sp, draft_prob_indices=si, **verify_kw),
            )
            counts = tuple(cc.frame_count for cc in ccs)
            first_counts = counts if first_counts is None else first_counts
            assert counts == first_counts
    assert ccs[1].frame_count == 1

    # Unsigned uint64 scalar seed ((1 << 64) - 1) compiles cleanly.
    u_kw: dict[str, Any] = {**base_ver, "seed": (1 << 64) - 1, "pos": 3}
    cu_sample = _comp(lambda x: top_k_top_p_sample(x, **u_kw))
    cu_verify = _comp(lambda tl, d: speculative_verify(tl, d, **u_kw), backend="eager")
    x_u = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    tl_u = torch.randn(4, 4, 256, device="cuda", dtype=torch.bfloat16)
    dt_u = torch.randint(0, 256, (4, 3), device="cuda", dtype=torch.int64)
    assert torch.equal(cu_sample(x_u), top_k_top_p_sample(x_u, **u_kw))
    _assert_tensors_equal(cu_verify(tl_u, dt_u), speculative_verify(tl_u, dt_u, **u_kw))


@pytest.mark.gpu
@_gpu
def test_gpu_cudagraph_capture_and_replay() -> None:
    """Capture & replay all sampling ops (plain, block verify, and scaled/softcapped) in 1 graph."""
    torch.manual_seed(608)
    b_g, k_g, c_g, v_g = 4, 3, 16, 4096
    x_buf = (torch.randn(b_g, v_g, device="cuda") * 15.0).bfloat16()
    tlog_buf = (torch.randn(b_g, k_g + 1, v_g, device="cuda") * 15.0).bfloat16()
    dt_buf = torch.randint(0, v_g, (b_g, k_g), device="cuda", dtype=torch.int64)
    dp_buf = torch.softmax(torch.randn(b_g, k_g, v_g, device="cuda"), dim=-1)
    sp_buf = torch.softmax(torch.randn(b_g, k_g, c_g, device="cuda"), dim=-1)
    si_buf = torch.randint(0, v_g, (b_g, k_g, c_g), device="cuda", dtype=torch.int64)
    temp_buf = torch.full((b_g,), 0.8, device="cuda")
    vl_buf = torch.tensor([3, 2, 1, 0], device="cuda", dtype=torch.int32)
    pos_buf = torch.zeros((b_g,), device="cuda", dtype=torch.int64)

    xform: dict[str, Any] = {"logit_scale": 0.5, "logit_softcap": 30.0}
    plain_kw: dict[str, Any] = {
        "temperature": temp_buf,
        "top_k": 20,
        "top_p": 0.9,
        "seed": 13,
        "pos": pos_buf,
    }
    ver_plain_kw: dict[str, Any] = {**plain_kw, "valid_len": vl_buf}
    ver_blk_kw: dict[str, Any] = {**ver_plain_kw, "block_verification": True}

    def _run_all(samp: Any, ver: Any, topk: Any) -> tuple[torch.Tensor, ...]:
        return (
            samp(x_buf, **plain_kw),
            *ver(tlog_buf, dt_buf, **ver_plain_kw),
            *topk(x_buf, 16),
            *ver(tlog_buf, dt_buf, dp_buf, **ver_blk_kw),
            *ver(tlog_buf, dt_buf, sp_buf, draft_prob_indices=si_buf, **ver_plain_kw),
            *ver(tlog_buf, dt_buf, sp_buf, draft_prob_indices=si_buf, **ver_blk_kw),
            samp(x_buf, **plain_kw, **xform),
            *topk(x_buf, 16, **xform),
            *ver(tlog_buf, dt_buf, dp_buf, **ver_blk_kw, **xform),
            *ver(tlog_buf, dt_buf, sp_buf, draft_prob_indices=si_buf, **ver_blk_kw, **xform),
        )

    _run_all(top_k_top_p_sample, speculative_verify, vocab_topk)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_all(top_k_top_p_sample, speculative_verify, vocab_topk)
    torch.cuda.synchronize()

    # Dynamic in-place mutations (mixed greedy+stochastic, valid_len incl. -1/0, advance pos).
    x_buf.copy_((torch.randn(b_g, v_g, device="cuda") * 15.0).bfloat16())
    tlog_buf.copy_((torch.randn(b_g, k_g + 1, v_g, device="cuda") * 15.0).bfloat16())
    dt_buf[:, 0] = tlog_buf[:, 0].argmax(dim=-1)
    dp_buf.copy_(torch.softmax(torch.randn(b_g, k_g, v_g, device="cuda"), dim=-1))
    sp_buf.copy_(torch.softmax(torch.randn(b_g, k_g, c_g, device="cuda"), dim=-1))
    si_buf.copy_(torch.randint(0, v_g, (b_g, k_g, c_g), device="cuda", dtype=torch.int64))
    temp_buf.copy_(torch.tensor([0.0, 0.9, 0.0, 0.7], device="cuda"))
    vl_buf.copy_(torch.tensor([3, 1, -1, 0], device="cuda", dtype=torch.int32))
    pos_buf.add_(10)
    graph.replay()
    torch.cuda.synchronize()

    expected = _run_all(
        top_k_top_p_sample_reference, speculative_verify_reference, vocab_topk_reference
    )
    _assert_tensors_equal(captured, expected)


def _scatter_sparse_draft_probs(
    sparse_probs: torch.Tensor, sparse_indices: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    # Accumulate in float64 because CUDA float32 scatter_add_ flushes subnormals to zero.
    dense = torch.zeros(
        (*sparse_probs.shape[:-1], vocab_size),
        device=sparse_probs.device,
        dtype=torch.float64,
    )
    idx = sparse_indices.to(torch.int64)
    valid = (idx >= 0) & (idx < vocab_size)
    probs = sparse_probs.to(torch.float32).clamp_min(0.0).to(torch.float64)
    dense.scatter_add_(-1, torch.where(valid, idx, 0), torch.where(valid, probs, 0.0))
    return dense.to(torch.float32)


def _check_verify_sparse(
    tlog: torch.Tensor,
    dt: torch.Tensor,
    sp: torch.Tensor,
    si: torch.Tensor,
    *,
    dense_dp: torch.Tensor | None = None,
    **kw: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_sp = _check_verify(tlog, dt, sp, draft_prob_indices=si, **kw)
    dense = _scatter_sparse_draft_probs(sp, si, tlog.shape[-1]) if dense_dp is None else dense_dp
    _assert_tensors_equal(out_sp, speculative_verify(tlog, dt, dense, **kw))
    return out_sp


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_sparse_parity_launches_and_layouts() -> None:
    """Verify sparse draft_probs parity, launch counts, greedy/K=1/subnormal/strided layouts."""
    torch.manual_seed(9201)

    # 1. Exact parity vs reference & dense scatter across dtypes, C (incl. >64), fast/fallback.
    vocab = 2053
    for dp_dtype, idx_dtype, num_cand in (
        (torch.float32, torch.int64, 1),
        (torch.bfloat16, torch.int32, 16),
        (torch.float16, torch.int64, 64),
        (torch.float32, torch.int32, 96),
    ):
        b, k_d = 4, 5
        tlog_fast = (torch.randn(b, k_d + 1, vocab, device="cuda") * 1.5).to(dp_dtype)
        tlog_fb = (torch.randn(b, k_d + 1, vocab, device="cuda") * 0.05).to(dp_dtype)
        si = torch.randint(0, vocab, (b, k_d, num_cand), device="cuda", dtype=idx_dtype)
        sp = torch.softmax(torch.randn(b, k_d, num_cand, device="cuda"), dim=-1).to(dp_dtype)
        dt = si[:, :, 0].to(torch.int64).clone()
        dt[1, 0] = (int(si[1, 0, 0].item()) + 7) % vocab  # draft token absent from sparse support
        dense_dp = _scatter_sparse_draft_probs(sp, si, vocab)
        for tlog_case, tk, tp in (
            (tlog_fast, 20, 0.9),
            (tlog_fb, None, 0.95),
            (tlog_fb, 100, 0.98),
        ):
            for block_v in (False, True):
                _check_verify_sparse(
                    tlog_case,
                    dt,
                    sp,
                    si,
                    dense_dp=dense_dp,
                    temperature=0.9,
                    top_k=tk,
                    top_p=tp,
                    seed=41,
                    pos=7,
                    block_verification=block_v,
                )

    # 2. Launch-count checks: greedy skips fallbacks; K=1 block uses 7 launches; K>1 uses 8.
    tlog_l = torch.randn(4, 5, vocab, device="cuda", dtype=torch.bfloat16)
    si_l = torch.randint(0, vocab, (4, 4, 16), device="cuda", dtype=torch.int64)
    sp_l = torch.softmax(torch.randn(4, 4, 16, device="cuda"), dim=-1)
    dt_l = si_l[:, :, 0].clone()
    for block_v in (False, True):
        l_g = _verify_with_launches(
            tlog_l, dt_l, sp_l, draft_prob_indices=si_l, temperature=0.0, block_verification=block_v
        )
        assert "sampling_verify_fallback_thresholds_kernel" not in l_g
        assert "sampling_verify_block_residual_fallback_kernel" not in l_g

    l_k1 = _verify_with_launches(
        tlog_l[:, :2],
        dt_l[:, :1],
        sp_l[:, :1],
        draft_prob_indices=si_l[:, :1],
        temperature=1.0,
        top_p=0.95,
        seed=17,
        pos=3,
        block_verification=True,
    )
    assert "sampling_verify_block_residual_fallback_kernel" not in l_k1
    assert len(l_k1) == 7
    l_k4 = _verify_with_launches(
        tlog_l,
        dt_l,
        sp_l,
        draft_prob_indices=si_l,
        temperature=1.0,
        top_k=20,
        top_p=0.9,
        seed=17,
        pos=3,
        block_verification=True,
    )
    assert "sampling_verify_block_residual_fallback_kernel" in l_k4
    assert len(l_k4) == 8

    # 3. Strided views (copied stride(-1) != 1 & zero-copy stride(-1) == 1), subnormals, B=0.
    sp_big = torch.softmax(torch.randn(4, 6, 32, device="cuda"), dim=-1)
    si_big = torch.randint(0, vocab, (4, 6, 32), device="cuda", dtype=torch.int64)
    tlog_nc = torch.randn(4, 4, vocab, device="cuda", dtype=torch.bfloat16)
    sp_copy, si_copy = sp_big[:, ::2, ::2], si_big[:, ::2, ::2]
    sp_zc, si_zc = sp_big[:, ::2, :16], si_big[:, ::2, :16]
    assert sp_copy.stride(-1) != 1
    assert si_copy.stride(-1) != 1
    assert sp_zc.stride(-1) == 1
    assert not sp_zc.is_contiguous()
    assert not si_zc.is_contiguous()
    for sp_v, si_v in ((sp_copy, si_copy), (sp_zc, si_zc)):
        _check_verify_sparse(
            tlog_nc,
            si_v[:, :, 0].clone(),
            sp_v,
            si_v,
            temperature=0.8,
            top_k=24,
            seed=5,
            pos=2,
            block_verification=True,
        )
    sub_tlog = torch.full((32, 2, 8), -1000.0, device="cuda", dtype=torch.float32)
    sub_tlog[:, :, 1], sub_tlog[:, 0, 0] = 0.0, -90.5
    sub_sp = torch.tensor([1e-39, 1.0 - 1e-39], device="cuda").view(1, 1, 2).expand(32, 1, 2)
    sub_si = torch.tensor([0, 1], device="cuda", dtype=torch.int64).view(1, 1, 2).expand(32, 1, 2)
    _check_verify_sparse(
        sub_tlog,
        torch.zeros((32, 1), device="cuda", dtype=torch.int64),
        sub_sp,
        sub_si,
        temperature=1.0,
        seed=42,
        pos=torch.arange(32, device="cuda", dtype=torch.int64) * 2,
        block_verification=True,
    )
    ot0, na0, nt0 = speculative_verify(
        torch.empty(0, 4, 64, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, 3, device="cuda", dtype=torch.int64),
        torch.empty(0, 3, 16, device="cuda", dtype=torch.float32),
        draft_prob_indices=torch.empty(0, 3, 16, device="cuda", dtype=torch.int64),
    )
    assert (ot0.shape, na0.shape, nt0.shape) == ((0, 4), (0,), (0,))


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_sparse_edges_and_fallback() -> None:
    """Verify sparse OOB/duplicate/use_p_fallback/bonus-fallback edge cases."""
    torch.manual_seed(9202)
    # 1. Adversarial edge cases: OOB / -1 / (1<<32)+3 bit-aliasing indices + OOB draft_tokens,
    # duplicate indices summing, negative probs, mixed resolutions (fast/1-hot/fallback/masked).
    v_edge = 2048
    tlog_e = torch.zeros(4, 5, v_edge, device="cuda", dtype=torch.float32)
    tlog_e[0, 0, :], tlog_e[0, 0, :4] = -20.0, torch.tensor([20.0, 19.5, 19.0, 18.5], device="cuda")
    tlog_e[0, 1], tlog_e[0, 1, 7] = -20.0, 25.0  # 1-hot (resolved=3)
    tlog_e[0, 2] = torch.randn(v_edge, device="cuda") * 0.02  # fallback (resolved=0)
    tlog_e[0, 3] = float("-inf")  # also bitmasked off below so resolved=2 even under softcap
    tlog_e[0, 4] = torch.randn(v_edge, device="cuda") * 2.0
    tlog_e[1] = torch.randn(5, v_edge, device="cuda") * 0.02  # all fallback
    tlog_e[2, :, :4] = torch.tensor([20.0, 19.5, 19.0, 18.5], device="cuda")
    tlog_e[2, :, 4:] = -20.0  # fast path with all-zero residual when q >= p
    tlog_e[3, :4, :], tlog_e[3, :4, 5] = -20.0, 20.0  # all 4 accepted -> bonus fallback on b=B-1
    tlog_e[3, 4] = torch.randn(v_edge, device="cuda") * 0.02
    allowed_e = torch.ones((4, 5, v_edge), device="cuda", dtype=torch.bool)
    allowed_e[0, 3] = False  # all masked after logit_softcap (resolved=2)
    bm_e = _pack_bool_mask(allowed_e)

    dt_e = torch.tensor(
        [
            [0, 7, 13, 5],
            [-1, 1 << 32, 3, 4],
            [0, 1, 2, 3],
            [5, 5, 5, 5],
        ],
        device="cuda",
        dtype=torch.int64,
    )
    si_e = torch.full((4, 4, 12), -1, device="cuda", dtype=torch.int64)
    sp_e = torch.zeros((4, 4, 12), device="cuda", dtype=torch.float32)
    si_e[0, :, :8] = torch.tensor(
        [7, 7, 13, 13, -1, v_edge, (1 << 32) + 7, -(1 << 32) + 7], device="cuda"
    )
    sp_e[0, :, :8] = torch.tensor([0.3, 0.4, 0.2, 0.2, 5.0, 5.0, 5.0, 5.0], device="cuda")
    sp_e[0, 0, 8], si_e[0, 0, 8] = -2.0, 0
    si_e[1, :, :4] = torch.tensor([-1, (1 << 32) + 3, 3, 3], device="cuda")
    sp_e[1, :, :4] = torch.tensor([0.9, 0.9, 0.25, 0.25], device="cuda")
    si_e[2, :, :8] = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device="cuda")
    sp_e[2, :, :8] = 0.6
    si_e[3, :, 0], sp_e[3, :, 0] = 5, 0.1
    dense_e = _scatter_sparse_draft_probs(sp_e, si_e, v_edge)
    for block_v in (False, True):
        out_sp = _check_verify_sparse(
            tlog_e,
            dt_e,
            sp_e,
            si_e,
            dense_dp=dense_e,
            valid_len=torch.tensor([4, 3, 4, 4], device="cuda", dtype=torch.int32),
            temperature=torch.tensor([1.0, 0.9, 1.0, 1.0], device="cuda"),
            top_p=0.95,
            token_bitmask=bm_e,
            seed=37,
            pos=2,
            block_verification=block_v,
            logit_scale=0.8,
            logit_softcap=30.0,
        )
        assert out_sp[1][0].item() <= 3
        assert out_sp[1][3].item() == 4

    # 2. True fallback use_p_fallback (total_w == 0 across all 75 surviving top_k tokens).
    tlog_zero = torch.full((2, 3, 512), -20.0, device="cuda", dtype=torch.float32)
    tlog_zero[:, :, :75] = torch.randn(2, 3, 75, device="cuda") * 0.05
    dt_zero = torch.zeros((2, 2), device="cuda", dtype=torch.int64)
    si_zero = torch.arange(80, device="cuda", dtype=torch.int64).view(1, 1, 80).expand(2, 2, 80)
    sp_zero = torch.full((2, 2, 80), 0.5, device="cuda", dtype=torch.float32)
    dense_zero = _scatter_sparse_draft_probs(sp_zero, si_zero, 512)
    for block_v in (False, True):
        _check_verify_sparse(
            tlog_zero,
            dt_zero,
            sp_zero,
            si_zero,
            dense_dp=dense_zero,
            temperature=1.0,
            top_k=75,
            seed=19,
            pos=4,
            block_verification=block_v,
        )


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_sparse_one_hot_and_ragged() -> None:
    """Verify sparse 1-hot (dt != top1_id, C > 64 > V) and ragged+penalties fast/fallback paths."""
    torch.manual_seed(9204)
    # 1. 1-hot (resolved=3) at j>=1 with dt != top1_id and C > 64 > V duplicates/OOB.
    tlog_1h = torch.full((2, 4, 32), -20.0, device="cuda", dtype=torch.float32)
    tlog_1h[:, :, 3] = 20.0
    dt_1h = torch.tensor([[3, 5, 3], [3, 9, 11]], device="cuda", dtype=torch.int64)
    si_1h = torch.full((2, 3, 96), -1, device="cuda", dtype=torch.int64)
    sp_1h = torch.zeros((2, 3, 96), device="cuda", dtype=torch.float32)
    for c_idx, tok_id, prob in ((0, 3, 0.25), (70, 3, 0.35), (75, 32, 0.9), (80, 5, 0.2)):
        si_1h[:, :, c_idx], sp_1h[:, :, c_idx] = tok_id, prob
    _check_verify_sparse(
        tlog_1h,
        dt_1h,
        sp_1h,
        si_1h,
        temperature=1.0,
        top_k=1,
        seed=23,
        pos=1,
        block_verification=True,
    )

    # 2. Ragged 2-D target_logits + bitmask + token_counts + state_indices + penalties
    #    (both top-64 fast path and exact radix/min_p fallback).
    b_r, k_r, c_r, v_r = 3, 4, 24, 1029
    ragged_tlog = torch.randn(12, v_r, device="cuda", dtype=torch.bfloat16)
    allowed = torch.rand(12, v_r, device="cuda") < 0.4
    allowed[:, 3] = True
    si_r = torch.randint(0, v_r, (b_r, k_r, c_r), device="cuda", dtype=torch.int32)
    sp_r = torch.softmax(torch.randn(b_r, k_r, c_r, device="cuda"), dim=-1)
    dt_r = si_r[:, :, 0].to(torch.int64)
    dense_r = _scatter_sparse_draft_probs(sp_r, si_r, v_r)
    base_ragged: dict[str, Any] = {
        "valid_len": torch.tensor([4, 2, 3], device="cuda", dtype=torch.int32),
        "logit_offsets": torch.tensor([0, 5, 8], device="cuda", dtype=torch.int32),
        "temperature": 0.9,
        "presence_penalty": 0.5,
        "frequency_penalty": 0.3,
        "repetition_penalty": 1.15,
        "token_counts": torch.randint(0, 4, (5, v_r), device="cuda", dtype=torch.int32),
        "state_indices": torch.tensor([2, -1, 4], device="cuda", dtype=torch.int32),
        "token_bitmask": _pack_bool_mask(allowed),
        "seed": 71,
        "pos": 9,
        "block_verification": True,
    }
    for top_k_r, min_p_r, scale_r in ((24, 0.02, 1.0), (None, 0.0, 0.02), (None, 0.95, 1.0)):
        _check_verify_sparse(
            ragged_tlog * scale_r if scale_r != 1.0 else ragged_tlog,
            dt_r,
            sp_r,
            si_r,
            dense_dp=dense_r,
            top_k=top_k_r,
            top_p=0.92 if min_p_r == 0.0 else 1.0,
            min_p=min_p_r,
            **base_ragged,
        )


@pytest.mark.gpu
@_gpu
def test_gpu_speculative_verify_sparse_dflash2_handoff_and_losslessness() -> None:
    """Verify zero-glue DFlash2 candidate_selector -> speculative_verify and losslessness."""
    torch.manual_seed(9203)
    # 1. End-to-end DFlash2 zero-glue handoff:
    #    vocab_topk -> candidate_selector(..., return_probs=True) -> speculative_verify(sparse)
    b_df, s_df, k_cand, rank_df, v_df = 4, 8, 32, 64, 4096
    unary_logits, cand_ids = vocab_topk(
        torch.randn(b_df, s_df, v_df, device="cuda", dtype=torch.bfloat16), k_cand
    )
    sel_ids, cand_probs = candidate_selector(
        cand_ids,
        unary_logits,
        torch.randn(b_df, s_df, rank_df, device="cuda", dtype=torch.bfloat16) * 0.2,
        torch.randint(0, v_df, (b_df,), device="cuda", dtype=torch.int64),
        torch.randn(v_df, rank_df, device="cuda", dtype=torch.bfloat16) * 0.2,
        torch.randn(v_df, rank_df, device="cuda", dtype=torch.bfloat16) * 0.2,
        temperature=0.8,
        seed=123,
        pos=0,
        return_probs=True,
    )
    target_logits_df = torch.randn(b_df, s_df + 1, v_df, device="cuda", dtype=torch.bfloat16)
    dense_cand_probs = _scatter_sparse_draft_probs(cand_probs, cand_ids, v_df)
    for block_v in (False, True):
        _check_verify_sparse(
            target_logits_df,
            sel_ids,
            cand_probs,
            cand_ids,
            dense_dp=dense_cand_probs,
            temperature=0.8,
            top_k=32,
            top_p=0.9,
            seed=456,
            pos=10,
            block_verification=block_v,
        )

    # 2. Monte Carlo losslessness with sparse draft_probs (token-by-token & block verify).
    n_mc, v_mc = 40000, 64
    pos_mc = torch.arange(n_mc, device="cuda", dtype=torch.int64) * 3
    p0 = torch.tensor([0.25, 0.35, 0.25, 0.15], device="cuda")
    p1 = torch.tensor([0.60, 0.20, 0.10, 0.10], device="cuda")
    p2 = torch.tensor([0.10, 0.30, 0.40, 0.20], device="cuda")
    tlog_s, tlog_mc = _make_mc_tlog((p0, p1, p2), n_mc, v_mc)
    q_steps = (
        torch.tensor([0.50, 0.20, 0.15, 0.15], device="cuda"),
        torch.tensor([0.20, 0.30, 0.25, 0.25], device="cuda"),
    )
    dt_mc, _ = _sample_mc_drafts(q_steps, n_mc, v_mc, seed_base=8888, pos=pos_mc)
    sp_mc = torch.stack(q_steps, dim=0).unsqueeze(0).expand(n_mc, 2, 4).contiguous()
    si_mc = torch.arange(4, device="cuda", dtype=torch.int64).view(1, 1, 4).expand(n_mc, 2, 4)
    for block_v in (False, True):
        ot_mc, na_mc, _ = speculative_verify(
            tlog_mc,
            dt_mc,
            sp_mc,
            draft_prob_indices=si_mc,
            temperature=1.0,
            seed=54321,
            pos=pos_mc,
            block_verification=block_v,
        )
        torch.testing.assert_close(
            torch.bincount(ot_mc[:, 0], minlength=4)[:4].float() / n_mc, p0, atol=0.015, rtol=0.0
        )
        if block_v:
            ext1 = top_k_top_p_sample(
                tlog_s[1].unsqueeze(0).expand(n_mc, v_mc),
                temperature=1.0,
                seed=99999,
                pos=pos_mc,
            )
            tok1 = torch.where(na_mc >= 1, ot_mc[:, 1], ext1)
            joint_emp = (
                torch.bincount(ot_mc[:, 0] * 4 + tok1, minlength=16)[:16].float().reshape(4, 4)
            )
            torch.testing.assert_close(
                joint_emp / n_mc, p0[:, None] * p1[None, :], atol=0.015, rtol=0.0
            )

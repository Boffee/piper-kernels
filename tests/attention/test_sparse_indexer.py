"""Public-contract tests for block-pooled sparse indexer scoring, top-k, and key compression."""

from __future__ import annotations

import math

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.attention import (
    SparseIndexerKeyCache,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)

_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)

_REQUIRE_GPU = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="sparse indexer compute kernels require a CUDA or ROCm GPU",
)


# ---------------------------------------------------------------------------
# Independent portable PyTorch oracles (no private piper_kernels imports)
# ---------------------------------------------------------------------------


def _oracle_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _oracle_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rope_dim = cos.shape[-1]
    x_rope = x[..., :rope_dim].to(torch.float32)
    rot = x_rope * cos.to(torch.float32) + _oracle_rotate_half(x_rope) * sin.to(torch.float32)
    if rope_dim == x.shape[-1]:
        return rot
    return torch.cat((rot, x[..., rope_dim:].to(torch.float32)), dim=-1)


def _oracle_topk(  # noqa: PLR0912, PLR0913, PLR0915
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    k_group: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = query.device
    batch, seq_q, _h_idx, d_idx = query.shape
    k_blocks = key.shape[1]
    resolved_scale = (d_idx**-0.5) if scale is None else float(scale)
    eff_right = 0 if is_causal else window_right

    if query_offset is None:
        q_off = torch.zeros((batch, 1), dtype=torch.int64, device=dev)
    elif isinstance(query_offset, torch.Tensor):
        q_off = query_offset.to(torch.int64).unsqueeze(1)
    else:
        q_off = torch.full((batch, 1), int(query_offset), dtype=torch.int64, device=dev)

    p_q = q_off + torch.arange(seq_q, dtype=torch.int64, device=dev).unsqueeze(0)
    if num_key_blocks is None:
        avail = torch.full((batch, 1), k_blocks, dtype=torch.int64, device=dev)
    else:
        avail = num_key_blocks.to(torch.int64).clamp(0, k_blocks).unsqueeze(1)

    if eff_right is not None:
        max_tok = p_q + int(eff_right)
        complete = torch.where(
            max_tok >= 0,
            torch.div(max_tok + 1, k_group, rounding_mode="floor"),
            torch.zeros_like(max_tok),
        )
        b_end = torch.minimum(avail, complete)
    else:
        max_tok = None
        complete = avail.expand(batch, seq_q)
        b_end = avail.expand(batch, seq_q)

    if window_left is not None:
        min_tok = p_q - int(window_left)
        b_start = torch.minimum(
            torch.where(
                min_tok > 0,
                torch.div(min_tok, k_group, rounding_mode="floor"),
                torch.zeros_like(min_tok),
            ),
            b_end,
        )
    else:
        min_tok = None
        b_start = torch.zeros_like(b_end)

    visible = (b_end - b_start).clamp_min(0)
    counts = visible.clamp(max=top_k).to(torch.int32)

    if max_tok is not None:
        raw_t_start = complete * k_group
        raw_t_end = (max_tok + 1).clamp_min(0)
        t_start = torch.maximum(raw_t_start, min_tok) if min_tok is not None else raw_t_start
        t_start = torch.where(max_tok >= 0, t_start, torch.zeros_like(t_start))
        t_len = (raw_t_end - t_start).clamp_min(0)
        tail_starts = t_start.to(torch.int32)
        tail_lens = t_len.to(torch.int32)
    else:
        tail_starts = (avail.expand(batch, seq_q) * k_group).to(torch.int32)
        tail_lens = torch.zeros((batch, seq_q), dtype=torch.int32, device=dev)

    if batch == 0 or seq_q == 0 or top_k == 0 or k_blocks == 0:
        ids = torch.full((batch, seq_q, top_k), -1, dtype=torch.int32, device=dev)
        return ids, counts, tail_starts, tail_lens

    dots = torch.matmul(query.float(), key.float().transpose(-1, -2).unsqueeze(1))
    act = torch.relu(dots * resolved_scale)
    if head_weights is not None:
        scores = (act * head_weights.float().unsqueeze(-1)).sum(dim=-2)
    else:
        scores = act.sum(dim=-2)
    scores = torch.where(scores == 0.0, torch.zeros_like(scores), scores)

    k_idx = torch.arange(k_blocks, dtype=torch.int64, device=dev).view(1, 1, k_blocks)
    in_vis = (k_idx >= b_start.unsqueeze(-1)) & (k_idx < b_end.unsqueeze(-1))
    masked = scores.masked_fill(~in_vis, -float("inf"))

    k_sel = min(top_k, k_blocks)
    _, sorted_idx = masked.sort(dim=-1, descending=True, stable=True)
    picked = sorted_idx[..., :k_sel].sort(dim=-1).values
    if k_sel < top_k:
        picked = torch.cat(
            (picked, torch.full((batch, seq_q, top_k - k_sel), -1, dtype=torch.int64, device=dev)),
            dim=-1,
        )

    slot = torch.arange(top_k, dtype=torch.int64, device=dev).view(1, 1, top_k)
    short_ids = torch.where(slot < visible.unsqueeze(-1), b_start.unsqueeze(-1) + slot, -1)
    ids = torch.where((visible <= top_k).unsqueeze(-1), short_ids, picked).to(torch.int32)
    return ids, counts, tail_starts, tail_lens


def _oracle_compress_sequence(
    raw_keys: torch.Tensor,
    *,
    k_group: int,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    weight_offset: float = 1.0,
) -> torch.Tensor:
    """Reference Qwen4 compression over a complete raw key sequence ``[B, S, D]``."""
    batch, seq_len, d_idx = raw_keys.shape
    num_blocks = seq_len // k_group
    if num_blocks == 0:
        return raw_keys.new_empty((batch, 0, d_idx))
    groups = raw_keys[:, : num_blocks * k_group].reshape(batch, num_blocks, k_group, d_idx)
    pooled = groups.to(torch.float32).mean(dim=2)
    if norm_weight is not None:
        var = pooled.pow(2).mean(dim=-1, keepdim=True)
        pooled = pooled * torch.rsqrt(var + norm_eps)
        pooled = pooled * (weight_offset + norm_weight.to(torch.float32))
    if cos is not None and sin is not None:
        g_cos = cos[:, 0 : num_blocks * k_group : k_group]
        g_sin = sin[:, 0 : num_blocks * k_group : k_group]
        pooled = _oracle_apply_rope(pooled, g_cos, g_sin)
    return pooled.to(raw_keys.dtype)


def _assert_topk_close(
    got_ids: torch.Tensor,
    got_counts: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_counts: torch.Tensor,
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    head_weights: torch.Tensor | None = None,
    scale: float | None = None,
    tol: float = 1e-3,
) -> None:
    """Assert exact counts, strict ascending order, valid padding, and score-exact top-k."""
    assert torch.equal(got_counts, ref_counts)
    batch, seq_q, top_k = got_ids.shape
    if torch.equal(got_ids, ref_ids):
        return

    # If BF16/FP16 dot rounding caused a boundary swap between nearly-equal scores,
    # verify every structural invariant and that boundary scores agree within tol.
    resolved_scale = (query.shape[-1] ** -0.5) if scale is None else float(scale)
    dots = torch.matmul(query.float(), key.float().transpose(-1, -2).unsqueeze(1))
    act = torch.relu(dots * resolved_scale)
    scores = (
        (act * head_weights.float().unsqueeze(-1)).sum(dim=-2)
        if head_weights is not None
        else act.sum(dim=-2)
    )
    for b in range(batch):
        for q in range(seq_q):
            cnt = int(got_counts[b, q].item())
            row_got = got_ids[b, q].tolist()
            row_ref = ref_ids[b, q].tolist()
            assert row_got[cnt:] == [-1] * (top_k - cnt)
            valid_got = row_got[:cnt]
            assert valid_got == sorted(set(valid_got)), "selected IDs must be strictly ascending"
            if valid_got == row_ref[:cnt]:
                continue
            got_set = set(valid_got)
            ref_set = set(row_ref[:cnt])
            only_got = got_set - ref_set
            only_ref = ref_set - got_set
            assert len(only_got) == len(only_ref)
            min_got = min(float(scores[b, q, idx].item()) for idx in only_got)
            max_ref = max(float(scores[b, q, idx].item()) for idx in only_ref)
            assert abs(min_got - max_ref) <= tol, (
                f"mismatch at (b={b}, q={q}): min_got={min_got}, max_ref={max_ref}"
            )


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor / validation contract tests
# ---------------------------------------------------------------------------


def test_cache_cpu_staging_and_rejection_without_mutation() -> None:
    cache = SparseIndexerKeyCache.empty(
        2, 16, 128, k_group=4, rope_dim=64, dtype=torch.bfloat16, device="cpu"
    )
    assert cache.batch_size == 2
    assert cache.max_blocks == 16
    assert cache.head_dim == 128
    assert cache.k_group == 4
    assert cache.rope_dim == 64
    assert torch.equal(cache.num_blocks, torch.zeros(2, dtype=torch.int32))
    assert torch.equal(cache.tail_lengths, torch.zeros(2, dtype=torch.int32))

    wrapped = SparseIndexerKeyCache.from_tensors(
        cache.pooled_keys,
        cache.num_tokens,
        k_group=4,
        tail_keys=cache.tail_keys,
        tail_cos=cache.tail_cos,
        tail_sin=cache.tail_sin,
    )
    assert wrapped.pooled_keys.data_ptr() == cache.pooled_keys.data_ptr()

    versions = (
        cache.pooled_keys._version,
        cache.num_tokens._version,
        cache.tail_keys._version if cache.tail_keys is not None else -1,
        cache.tail_cos._version if cache.tail_cos is not None else -1,
        cache.tail_sin._version if cache.tail_sin is not None else -1,
    )
    raw = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    cos = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    sin = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        update_sparse_indexer_keys_(raw, cache, cos=cos, sin=sin)
    assert (
        cache.pooled_keys._version,
        cache.num_tokens._version,
        cache.tail_keys._version if cache.tail_keys is not None else -1,
        cache.tail_cos._version if cache.tail_cos is not None else -1,
        cache.tail_sin._version if cache.tail_sin is not None else -1,
    ) == versions

    q = torch.randn(2, 4, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        sparse_indexer_topk(q, cache.pooled_keys, top_k=8, k_group=4)


def test_validation_errors_on_meta_and_cpu() -> None:
    q_meta = torch.empty((2, 4, 4, 128), dtype=torch.bfloat16, device="meta")
    k_meta = torch.empty((2, 32, 128), dtype=torch.bfloat16, device="meta")

    with pytest.raises(ValueError, match="shape"):
        sparse_indexer_topk(q_meta[0], k_meta, top_k=8)
    with pytest.raises(ValueError, match="dtype"):
        sparse_indexer_topk(q_meta.to(torch.int32), k_meta.to(torch.int32), top_k=8)
    with pytest.raises(ValueError, match="d_idx"):
        sparse_indexer_topk(
            torch.empty((1, 2, 4, 257), dtype=torch.bfloat16, device="meta"),
            torch.empty((1, 8, 257), dtype=torch.bfloat16, device="meta"),
            top_k=4,
        )
    with pytest.raises(ValueError, match="top_k"):
        sparse_indexer_topk(q_meta, k_meta, top_k=-1)
    with pytest.raises(ValueError, match="k_group"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, k_group=0)
    with pytest.raises(ValueError, match="scale"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, scale=0.0)
    with pytest.raises(ValueError, match="scale"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, scale=math.nan)
    with pytest.raises(ValueError, match="window_left"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, window_left=-1)
    with pytest.raises(ValueError, match="window_right"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, window_right=-2)
    with pytest.raises(TypeError, match="is_causal"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, is_causal=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_weights"):
        sparse_indexer_topk(
            q_meta,
            k_meta,
            top_k=4,
            head_weights=torch.empty((2, 4, 8), dtype=torch.float32, device="meta"),
        )
    with pytest.raises(ValueError, match="contiguous last dimension"):
        sparse_indexer_topk(
            q_meta.transpose(-1, -2).transpose(-1, -2)[:, :, :, ::2],
            torch.empty((2, 32, 64), dtype=torch.bfloat16, device="meta"),
            top_k=4,
        )

    # Autograd rejection
    q_grad = torch.randn(1, 2, 4, 64, dtype=torch.float32, requires_grad=True)
    k_cpu = torch.randn(1, 8, 64, dtype=torch.float32)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="autograd"):
        sparse_indexer_topk(q_grad, k_cpu, top_k=4)

    # Negative view rejection
    with pytest.raises(ValueError, match="negated or conjugated"):
        sparse_indexer_topk(q_meta._neg_view(), k_meta, top_k=4)

    # Cache construction validation
    with pytest.raises(ValueError, match="tail_keys is required"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((1, 4, 64), dtype=torch.bfloat16),
            torch.zeros((1,), dtype=torch.int32),
            k_group=4,
        )
    with pytest.raises(ValueError, match="rope_dim"):
        SparseIndexerKeyCache.empty(1, 4, 64, k_group=4, rope_dim=63, device="cpu")
    buf = torch.zeros((1, 8, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not overlap"):
        SparseIndexerKeyCache.from_tensors(
            buf[:, :4, :],
            torch.zeros((1,), dtype=torch.int32),
            k_group=4,
            tail_keys=buf[:, 2:5, :],
        )

    # Overlapping input & cache storage rejection
    cache = SparseIndexerKeyCache.empty(1, 8, 64, k_group=4, device="cpu")
    with pytest.raises(ValueError, match="must not overlap"):
        update_sparse_indexer_keys_(cache.pooled_keys[:, :4, :], cache)

    # Missing tail_cos/tail_sin when cos/sin passed with k_group > 1
    raw = torch.zeros((1, 4, 64), dtype=torch.bfloat16)
    cos = torch.zeros((1, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cache\\.tail_cos and cache\\.tail_sin are required"):
        update_sparse_indexer_keys_(raw, cache, cos=cos, sin=cos)


def test_meta_and_fake_tensor_tracing() -> None:
    q = torch.empty((2, 7, 16, 256), dtype=torch.bfloat16, device="meta")
    k = torch.empty((2, 64, 256), dtype=torch.bfloat16, device="meta")
    w = torch.empty((2, 7, 16), dtype=torch.float32, device="meta")

    ids, cnt = sparse_indexer_topk(q, k, top_k=12, head_weights=w, k_group=4)
    assert ids.shape == (2, 7, 12)
    assert ids.dtype is torch.int32
    assert ids.device.type == "meta"
    assert cnt.shape == (2, 7)
    assert cnt.dtype is torch.int32

    ids2, cnt2, t_s, t_l = sparse_indexer_topk(q, k, top_k=12, k_group=4, return_open_tail=True)
    assert ids2.shape == (2, 7, 12)
    assert cnt2.shape == (2, 7)
    assert t_s.shape == (2, 7)
    assert t_l.shape == (2, 7)

    cache_meta = SparseIndexerKeyCache.empty(2, 64, 256, k_group=4, rope_dim=128, device="meta")
    raw_meta = torch.empty((2, 9, 256), dtype=torch.bfloat16, device="meta")
    cos_meta = torch.empty((1, 9, 128), dtype=torch.bfloat16, device="meta")
    sin_meta = torch.empty((1, 9, 128), dtype=torch.bfloat16, device="meta")
    eff_blocks = update_sparse_indexer_keys_(raw_meta, cache_meta, cos=cos_meta, sin=sin_meta)
    assert eff_blocks.shape == (2,)
    assert eff_blocks.dtype is torch.int32
    assert eff_blocks.device.type == "meta"

    # CUDA FakeTensorMode with symbolic shapes
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_q = shape_env.create_unbacked_symint()
        torch._check(sym_q >= 1)
        fq = torch.empty((2, sym_q, 4, 128), dtype=torch.bfloat16, device="cuda")
        fk = torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda")
        f_ids, f_cnt, f_ts, f_tl = sparse_indexer_topk(
            fq, fk, top_k=32, k_group=4, return_open_tail=True
        )
        assert f_ids.shape == (2, sym_q, 32)
        assert f_cnt.shape == (2, sym_q)
        assert f_ts.shape == (2, sym_q)
        assert f_tl.shape == (2, sym_q)

        fcache = SparseIndexerKeyCache.empty(2, 128, 128, k_group=4, rope_dim=64, device="cuda")
        fraw = torch.empty((2, sym_q, 128), dtype=torch.bfloat16, device="cuda")
        fcos = torch.empty((2, sym_q, 64), dtype=torch.bfloat16, device="cuda")
        f_nb = update_sparse_indexer_keys_(fraw, fcache, cos=fcos, sin=fcos)
        assert f_nb.shape == (2,)
        assert f_nb.dtype is torch.int32


# ---------------------------------------------------------------------------
# Live GPU numerical parity, edge cases, compile, opcheck, and graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("h_idx", "d_idx", "k_group", "weighted", "dtype"),
    [
        pytest.param(4, 128, 4, False, torch.bfloat16, id="flash-next-h4-d128-bf16"),
        pytest.param(4, 256, 4, False, torch.bfloat16, id="qwen4-moe-h4-d256-bf16"),
        pytest.param(16, 256, 4, False, torch.bfloat16, id="qwen4-dense-h16-d256-bf16"),
        pytest.param(16, 256, 4, False, torch.float16, id="qwen4-dense-h16-d256-fp16"),
        pytest.param(4, 128, 4, False, torch.float32, id="qwen4-h4-d128-fp32"),
        pytest.param(32, 128, 1, True, torch.bfloat16, id="dsa-h32-d128-weighted"),
        pytest.param(64, 128, 1, True, torch.bfloat16, id="dsa-h64-d128-weighted"),
        pytest.param(6, 96, 4, True, torch.float32, id="nonpow2-h6-d96-fp32"),
        pytest.param(96, 128, 1, True, torch.bfloat16, id="multi-h-chunk-h96-d128"),
    ],
)
def test_sparse_indexer_topk_shapes_and_weights_parity(
    h_idx: int,
    d_idx: int,
    k_group: int,
    weighted: bool,
    dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(1234 + h_idx * 17 + d_idx)
    batch, seq_q, k_blocks, top_k = 2, 23, 192, 32

    q = torch.randn((batch, seq_q, h_idx, d_idx), device=dev, dtype=dtype, generator=gen)
    k = torch.randn((batch, k_blocks, d_idx), device=dev, dtype=dtype, generator=gen)
    # Signed weights (positive, zero, and negative) exercise full IEEE-754 radix ordering.
    w = (
        torch.randn((batch, seq_q, h_idx), device=dev, dtype=torch.float32, generator=gen)
        if weighted
        else None
    )
    q_off = k_blocks * k_group - seq_q

    with torch.inference_mode():
        got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
            q,
            k,
            top_k,
            head_weights=w,
            k_group=k_group,
            is_causal=True,
            query_offset=q_off,
            return_open_tail=True,
        )
    ref_ids, ref_cnt, ref_ts, ref_tl = _oracle_topk(
        q,
        k,
        top_k,
        head_weights=w,
        k_group=k_group,
        is_causal=True,
        query_offset=q_off,
    )
    assert torch.equal(got_ts, ref_ts)
    assert torch.equal(got_tl, ref_tl)
    tol = 1e-5 if dtype is torch.float32 else 2e-2
    _assert_topk_close(got_ids, got_cnt, ref_ids, ref_cnt, query=q, key=k, head_weights=w, tol=tol)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_ties_short_seq_and_empty_edges() -> None:  # noqa: PLR0915
    dev = torch.device("cuda:0")

    # 1. All-zero ReLU scores (every dot product negative -> exact 0.0 ties everywhere).
    q_neg = torch.ones((1, 3, 4, 128), device=dev, dtype=torch.float32)
    k_neg = -torch.ones((1, 64, 128), device=dev, dtype=torch.float32)
    with torch.inference_mode():
        ids, cnt = sparse_indexer_topk(q_neg, k_neg, top_k=12, is_causal=False)
    expected = torch.arange(12, device=dev, dtype=torch.int32).view(1, 1, 12).expand(1, 3, 12)
    assert torch.equal(ids, expected)
    assert torch.equal(cnt, torch.full((1, 3), 12, dtype=torch.int32, device=dev))

    # 2. Sparse positive spikes + massive 0.0 tie field crossing top_k boundary.
    k_mix = -torch.ones((1, 100, 128), device=dev, dtype=torch.float32)
    hot_blocks = [7, 29, 51, 88, 99]
    for blk in hot_blocks:
        k_mix[0, blk] = 2.0
    with torch.inference_mode():
        ids_mix, cnt_mix = sparse_indexer_topk(q_neg[:, :1], k_mix, top_k=10, is_causal=False)
    # 5 hot blocks + first 5 zero-scoring blocks (0, 1, 2, 3, 4), sorted ascending.
    expected_mix = torch.tensor(
        [[[0, 1, 2, 3, 4, 7, 29, 51, 88, 99]]], dtype=torch.int32, device=dev
    )
    assert torch.equal(ids_mix, expected_mix)
    assert torch.equal(cnt_mix, torch.tensor([[10]], dtype=torch.int32, device=dev))

    # 3. Signed negative weights producing strictly negative and -0.0 scores.
    w_neg = -torch.ones((1, 1, 4), device=dev, dtype=torch.float32)
    k_pos = torch.ones((1, 40, 128), device=dev, dtype=torch.float32)
    for blk in range(40):
        k_pos[0, blk] = float(blk + 1)
    # Score is -4 * (blk+1) * sqrt(128) -> block 0 has highest (least negative) score.
    with torch.inference_mode():
        ids_w, cnt_w = sparse_indexer_topk(
            q_neg[:, :1], k_pos, top_k=8, head_weights=w_neg, is_causal=False
        )
    assert torch.equal(ids_w, torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 8))
    assert torch.equal(cnt_w, torch.tensor([[8]], dtype=torch.int32, device=dev))

    # 4. Short-sequence bypass & Qwen4 512*4 + 3 = 2051 open-tail zero-duplication contract.
    q_2053 = torch.randn((1, 5, 4, 128), device=dev, dtype=torch.bfloat16)
    k_513 = torch.randn((1, 513, 128), device=dev, dtype=torch.bfloat16)
    # Queries at positions 2048, 2049, 2050, 2051, 2052:
    #   2048 -> 512 blocks (<= 512, short bypass), tail_start=2048, tail_len=1
    #   2049 -> 512 blocks, tail_start=2048, tail_len=2
    #   2050 -> 512 blocks, tail_start=2048, tail_len=3 -> 512*4 + 3 = 2051 unique tokens!
    #   2051 -> 513 visible -> top 512 selected, tail_start=2052, tail_len=0
    #   2052 -> 513 visible -> top 512 selected, tail_start=2052, tail_len=1
    with torch.inference_mode():
        ids_q, cnt_q, ts_q, tl_q = sparse_indexer_topk(
            q_2053,
            k_513,
            top_k=512,
            k_group=4,
            is_causal=True,
            query_offset=2048,
            return_open_tail=True,
        )
    assert torch.equal(cnt_q, torch.full((1, 5), 512, dtype=torch.int32, device=dev))
    assert torch.equal(
        ts_q, torch.tensor([[2048, 2048, 2048, 2052, 2052]], dtype=torch.int32, device=dev)
    )
    assert torch.equal(tl_q, torch.tensor([[1, 2, 3, 0, 1]], dtype=torch.int32, device=dev))
    full_512 = torch.arange(512, device=dev, dtype=torch.int32)
    for qi in range(3):
        assert torch.equal(ids_q[0, qi], full_512)
        # Verify zero duplication between selected blocks * 4 and open-group tail tokens.
        blk_tokens = (ids_q[0, qi].unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(-1)
        tail_tokens = torch.arange(
            int(ts_q[0, qi].item()), int(ts_q[0, qi].item()) + int(tl_q[0, qi].item()), device=dev
        )
        all_tokens = torch.cat((blk_tokens, tail_tokens))
        assert all_tokens.numel() == 2048 + qi + 1
        assert torch.unique(all_tokens).numel() == all_tokens.numel()

    # 5. Empty sets, K_blocks == 0, top_k == 0, B == 0, Q == 0, causal q=0..2 with k_group=4.
    with torch.inference_mode():
        e_ids, e_cnt, e_ts, e_tl = sparse_indexer_topk(
            q_neg[:, :3], k_neg[:, :10], top_k=4, k_group=4, is_causal=True, return_open_tail=True
        )
    assert torch.equal(e_cnt, torch.zeros((1, 3), dtype=torch.int32, device=dev))
    assert torch.equal(e_ids, torch.full((1, 3, 4), -1, dtype=torch.int32, device=dev))
    assert torch.equal(e_ts, torch.zeros((1, 3), dtype=torch.int32, device=dev))
    assert torch.equal(e_tl, torch.tensor([[1, 2, 3]], dtype=torch.int32, device=dev))

    with torch.inference_mode():
        z_ids, z_cnt = sparse_indexer_topk(q_neg[:, :2], k_neg[:, :0], top_k=4, k_group=4)
        assert torch.equal(z_ids, torch.full((1, 2, 4), -1, dtype=torch.int32, device=dev))
        assert torch.equal(z_cnt, torch.zeros((1, 2), dtype=torch.int32, device=dev))

        tk0_ids, tk0_cnt = sparse_indexer_topk(q_neg[:, :2], k_neg, top_k=0)
        assert tk0_ids.shape == (1, 2, 0)
        assert torch.equal(tk0_cnt, torch.zeros((1, 2), dtype=torch.int32, device=dev))

        b0_ids, b0_cnt = sparse_indexer_topk(q_neg[:0], k_neg[:0], top_k=4)
        assert b0_ids.shape == (0, 3, 4)
        assert b0_cnt.shape == (0, 3)

        q0_ids, q0_cnt = sparse_indexer_topk(q_neg[:, :0], k_neg, top_k=4)
        assert q0_ids.shape == (1, 0, 4)
        assert q0_cnt.shape == (1, 0)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_windows_variable_batch_and_strided() -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(42)
    batch, seq_q, h_idx, d_idx, k_blocks = 3, 9, 4, 128, 128

    # Strided outer dimensions on Q, K, and head_weights.
    q_big = torch.randn(
        (batch, seq_q * 2, h_idx * 2, d_idx), device=dev, dtype=torch.float32, generator=gen
    )
    k_big = torch.randn(
        (batch, k_blocks * 2, d_idx), device=dev, dtype=torch.float32, generator=gen
    )
    w_big = torch.randn(
        (batch, seq_q * 2, h_idx * 2), device=dev, dtype=torch.float32, generator=gen
    )
    q = q_big[:, ::2, ::2, :]
    k = k_big[:, ::2, :]
    w = w_big[:, ::2, ::2]

    # Mixed batch offsets & lengths: b=0 empty, b=1 short (< top_k), b=2 long (> top_k).
    q_offsets = torch.tensor([0, 40, 400], dtype=torch.int32, device=dev)
    num_key_blocks = torch.tensor([0, 12, 110], dtype=torch.int32, device=dev)

    for is_causal, win_l, win_r in (
        (True, None, None),
        (True, 64, 16),  # causal caps window_right to 0
        (True, 0, None),  # window_left=0 clips blocks and tail to current token
        (False, 80, 20),
        (False, None, None),
    ):
        with torch.inference_mode():
            got = sparse_indexer_topk(
                q,
                k,
                top_k=16,
                head_weights=w,
                k_group=4,
                is_causal=is_causal,
                window_left=win_l,
                window_right=win_r,
                query_offset=q_offsets,
                num_key_blocks=num_key_blocks,
                return_open_tail=True,
            )
        ref = _oracle_topk(
            q,
            k,
            top_k=16,
            head_weights=w,
            k_group=4,
            is_causal=is_causal,
            window_left=win_l,
            window_right=win_r,
            query_offset=q_offsets,
            num_key_blocks=num_key_blocks,
        )
        assert torch.equal(got[2], ref[2])
        assert torch.equal(got[3], ref[3])
        _assert_topk_close(got[0], got[1], ref[0], ref[1], query=q, key=k, head_weights=w, tol=1e-5)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("seq_q", "h_idx", "d_idx", "k_blocks", "top_k", "weighted"),
    [
        pytest.param(1, 4, 256, 16384, 512, False, id="split-row-decode-q1-16k"),
        pytest.param(4, 16, 256, 16384, 512, False, id="split-row-mtp-q4-16k"),
        pytest.param(1, 32, 128, 16384, 2048, True, id="split-row-dsa-q1-top2048"),
        pytest.param(600, 4, 128, 32768, 512, False, id="multi-chunk-prefill-q600-32k"),
    ],
)
def test_sparse_indexer_topk_split_row_and_chunked_paths(
    seq_q: int,
    h_idx: int,
    d_idx: int,
    k_blocks: int,
    top_k: int,
    weighted: bool,
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(999 + seq_q + h_idx)
    q = torch.randn((1, seq_q, h_idx, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, k_blocks, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
    w = (
        torch.randn((1, seq_q, h_idx), device=dev, dtype=torch.float32, generator=gen)
        if weighted
        else None
    )
    k_group = 1 if weighted else 4
    q_off = k_blocks * k_group - seq_q

    with torch.inference_mode():
        got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
            q,
            k,
            top_k,
            head_weights=w,
            k_group=k_group,
            is_causal=True,
            query_offset=q_off,
            return_open_tail=True,
        )

    # Check a subset of query rows against oracle for multi-chunk prefill to keep test fast.
    check_rows = list(range(seq_q)) if seq_q <= 8 else [0, 1, 127, 128, 255, 256, seq_q - 1]
    for qi in check_rows:
        q_slice = q[:, qi : qi + 1]
        w_slice = None if w is None else w[:, qi : qi + 1]
        ref_ids, ref_cnt, ref_ts, ref_tl = _oracle_topk(
            q_slice,
            k,
            top_k,
            head_weights=w_slice,
            k_group=k_group,
            is_causal=True,
            query_offset=q_off + qi,
        )
        assert torch.equal(got_ts[:, qi : qi + 1], ref_ts)
        assert torch.equal(got_tl[:, qi : qi + 1], ref_tl)
        _assert_topk_close(
            got_ids[:, qi : qi + 1],
            got_cnt[:, qi : qi + 1],
            ref_ids,
            ref_cnt,
            query=q_slice,
            key=k,
            head_weights=w_slice,
            tol=2e-2,
        )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_split_row_tie_boundary_determinism() -> None:
    """Verify exact ascending-ID tie-breaking across split-row boundaries."""
    dev = torch.device("cuda:0")
    k_blocks, top_k = 16384, 512
    q = torch.ones((1, 1, 4, 128), device=dev, dtype=torch.float32)
    # All blocks score 0.0 except 10 scattered positive spikes across splits.
    k = -torch.ones((1, k_blocks, 128), device=dev, dtype=torch.float32)
    spikes = [500, 1024, 3000, 4096, 7777, 8192, 12000, 15000, 16000, 16383]
    for s in spikes:
        k[0, s] = 1.5

    with torch.inference_mode():
        ids, cnt = sparse_indexer_topk(q, k, top_k=top_k, is_causal=False)
    ref_ids, ref_cnt, _, _ = _oracle_topk(q, k, top_k=top_k, is_causal=False)
    assert torch.equal(cnt, ref_cnt)
    assert torch.equal(ids, ref_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("d_idx", "rope_dim", "k_group", "weight_offset", "use_norm", "dtype"),
    [
        pytest.param(128, 128, 4, 1.0, True, torch.bfloat16, id="qwen4-full-rope-bf16"),
        pytest.param(256, 64, 4, 1.0, True, torch.bfloat16, id="qwen4-partial-rope-d256-bf16"),
        pytest.param(128, 96, 4, 0.0, True, torch.float32, id="std-norm-partial-rope-fp32"),
        pytest.param(256, None, 4, 1.0, False, torch.float16, id="mean-only-no-rope-fp16"),
        pytest.param(128, 64, 1, 1.0, True, torch.bfloat16, id="kgroup1-dsa-bf16"),
        pytest.param(128, 64, 8, 1.0, True, torch.float32, id="kgroup8-fp32"),
    ],
)
def test_key_compression_prefill_chunked_and_decode_equivalence(
    d_idx: int,
    rope_dim: int | None,
    k_group: int,
    weight_offset: float,
    use_norm: bool,
    dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(77 + d_idx + k_group)
    batch, total_tokens = 2, 35
    max_blocks = (total_tokens // k_group) + 4

    raw = torch.randn((batch, total_tokens, d_idx), device=dev, dtype=dtype, generator=gen)
    cos = (
        torch.randn((batch, total_tokens, rope_dim), device=dev, dtype=dtype, generator=gen)
        if rope_dim is not None
        else None
    )
    sin = (
        torch.randn((batch, total_tokens, rope_dim), device=dev, dtype=dtype, generator=gen)
        if rope_dim is not None
        else None
    )
    norm_w = (
        torch.randn((d_idx,), device=dev, dtype=dtype, generator=gen) * 0.1 if use_norm else None
    )

    ref_pooled = _oracle_compress_sequence(
        raw,
        k_group=k_group,
        cos=cos,
        sin=sin,
        norm_weight=norm_w,
        weight_offset=weight_offset,
    )
    expected_blocks = total_tokens // k_group
    expected_tail = total_tokens % k_group

    # 1. Single full prefill
    cache_full = SparseIndexerKeyCache.empty(
        batch, max_blocks, d_idx, k_group=k_group, rope_dim=rope_dim, dtype=dtype, device=dev
    )
    with torch.inference_mode():
        nb_full = update_sparse_indexer_keys_(
            raw, cache_full, cos=cos, sin=sin, norm_weight=norm_w, weight_offset=weight_offset
        )
    assert torch.equal(
        nb_full, torch.full((batch,), expected_blocks, dtype=torch.int32, device=dev)
    )
    assert torch.equal(
        cache_full.num_tokens, torch.full((batch,), total_tokens, dtype=torch.int32, device=dev)
    )
    assert torch.equal(
        cache_full.tail_lengths, torch.full((batch,), expected_tail, dtype=torch.int32, device=dev)
    )

    atol = 1e-5 if dtype is torch.float32 else 2e-2
    rtol = 1e-5 if dtype is torch.float32 else 2e-2
    torch.testing.assert_close(
        cache_full.pooled_keys[:, :expected_blocks], ref_pooled, atol=atol, rtol=rtol
    )

    # 2. Chunked prefill + token-by-token decode across k_group boundaries
    cache_inc = SparseIndexerKeyCache.empty(
        batch, max_blocks, d_idx, k_group=k_group, rope_dim=rope_dim, dtype=dtype, device=dev
    )
    chunks = [3, 7, 1, 1, 1, 1, 5, 1, 2, 13]
    assert sum(chunks) == total_tokens
    pos = 0
    with torch.inference_mode():
        for step in chunks:
            c_slice = None if cos is None else cos[:, pos : pos + step]
            s_slice = None if sin is None else sin[:, pos : pos + step]
            update_sparse_indexer_keys_(
                raw[:, pos : pos + step],
                cache_inc,
                cos=c_slice,
                sin=s_slice,
                norm_weight=norm_w,
                weight_offset=weight_offset,
            )
            pos += step

    assert torch.equal(cache_inc.num_tokens, cache_full.num_tokens)
    torch.testing.assert_close(
        cache_inc.pooled_keys[:, :expected_blocks],
        cache_full.pooled_keys[:, :expected_blocks],
        atol=1e-6 if dtype is torch.float32 else 1e-3,
        rtol=1e-6 if dtype is torch.float32 else 1e-3,
    )
    if k_group > 1 and expected_tail > 0:
        assert cache_inc.tail_keys is not None
        assert cache_full.tail_keys is not None
        assert torch.equal(
            cache_inc.tail_keys[:, :expected_tail], cache_full.tail_keys[:, :expected_tail]
        )
        if rope_dim is not None:
            assert cache_inc.tail_cos is not None
            assert cache_full.tail_cos is not None
            assert cache_inc.tail_sin is not None
            assert cache_full.tail_sin is not None
            assert torch.equal(cache_inc.tail_cos, cache_full.tail_cos)
            assert torch.equal(cache_inc.tail_sin, cache_full.tail_sin)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_key_compression_mtp_verify_rollback_and_end_to_end_qsa() -> None:  # noqa: PLR0915
    """Verify commit=False preserves tail/committed state and valid_tokens commits per batch."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(2026)
    batch, d_idx, rope_dim, k_group = 3, 256, 128, 4
    prefill_len = 13  # 3 complete blocks + 1 open tail token
    draft_len = 6  # crosses multiple blocks

    raw_pre = torch.randn(
        (batch, prefill_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
    )
    cos_pre = torch.randn(
        (1, prefill_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
    )
    sin_pre = torch.randn(
        (1, prefill_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
    )
    norm_w = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1

    cache = SparseIndexerKeyCache.empty(
        batch, 16, d_idx, k_group=k_group, rope_dim=rope_dim, dtype=torch.bfloat16, device=dev
    )
    with torch.inference_mode():
        nb_pre = update_sparse_indexer_keys_(
            raw_pre, cache, cos=cos_pre, sin=sin_pre, norm_weight=norm_w
        )
    assert torch.equal(nb_pre, torch.tensor([3, 3, 3], dtype=torch.int32, device=dev))

    # Snapshot committed state before speculative MTP verify.
    committed_blocks_snap = cache.pooled_keys[:, :3].clone()
    tail_k_snap = cache.tail_keys.clone() if cache.tail_keys is not None else None
    tail_c_snap = cache.tail_cos.clone() if cache.tail_cos is not None else None
    tail_s_snap = cache.tail_sin.clone() if cache.tail_sin is not None else None
    num_tok_snap = cache.num_tokens.clone()

    raw_draft = torch.randn(
        (batch, draft_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
    )
    cos_draft = torch.randn(
        (1, draft_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
    )
    sin_draft = torch.randn(
        (1, draft_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
    )

    # Speculative verify: commit=False writes block 3 (tokens 12..15) without mutating state.
    with torch.inference_mode():
        nb_verify = update_sparse_indexer_keys_(
            raw_draft, cache, cos=cos_draft, sin=sin_draft, norm_weight=norm_w, commit=False
        )
        assert torch.equal(nb_verify, torch.tensor([4, 4, 4], dtype=torch.int32, device=dev))
        assert torch.equal(cache.pooled_keys[:, :3], committed_blocks_snap)
        assert torch.equal(cache.num_tokens, num_tok_snap)
        assert tail_k_snap is not None
        assert cache.tail_keys is not None
        assert torch.equal(cache.tail_keys, tail_k_snap)
        assert tail_c_snap is not None
        assert cache.tail_cos is not None
        assert torch.equal(cache.tail_cos, tail_c_snap)
        assert tail_s_snap is not None
        assert cache.tail_sin is not None
        assert torch.equal(cache.tail_sin, tail_s_snap)

        # Feed directly into sparse_indexer_topk for MTP verify!
        q_verify = torch.randn(
            (batch, draft_len, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
        )
        ids_v, cnt_v, ts_v, tl_v = sparse_indexer_topk(
            q_verify,
            cache.pooled_keys,
            top_k=3,
            k_group=k_group,
            is_causal=True,
            query_offset=cache.num_tokens,
            num_key_blocks=nb_verify,
            return_open_tail=True,
        )
        # Positions 13, 14, 15, 16, 17, 18 -> open tail lengths 2, 3, 0, 1, 2, 3
        expected_tl = torch.tensor([[2, 3, 0, 1, 2, 3]] * batch, dtype=torch.int32, device=dev)
        assert torch.equal(tl_v, expected_tl)
        assert torch.equal(cnt_v, torch.full((batch, draft_len), 3, dtype=torch.int32, device=dev))
        assert ids_v.shape == (batch, draft_len, 3)
        assert ts_v.shape == (batch, draft_len)

        # Per-batch MTP acceptance: b=0 accepts 0 (rollback), b=1 accepts 2, b=2 accepts 5.
        accepted = torch.tensor([0, 2, 5], dtype=torch.int32, device=dev)
        nb_commit = update_sparse_indexer_keys_(
            raw_draft,
            cache,
            cos=cos_draft,
            sin=sin_draft,
            norm_weight=norm_w,
            valid_tokens=accepted,
            commit=True,
        )

    assert torch.equal(cache.num_tokens, torch.tensor([13, 15, 18], dtype=torch.int32, device=dev))
    assert torch.equal(nb_commit, torch.tensor([3, 3, 4], dtype=torch.int32, device=dev))
    assert torch.equal(cache.tail_lengths, torch.tensor([1, 3, 2], dtype=torch.int32, device=dev))

    # Verify each batch item matches compressing its exact accepted prefix from scratch.
    for b, acc in enumerate((0, 2, 5)):
        full_k = torch.cat((raw_pre[b : b + 1], raw_draft[b : b + 1, :acc]), dim=1)
        full_c = torch.cat((cos_pre, cos_draft[:, :acc]), dim=1)
        full_s = torch.cat((sin_pre, sin_draft[:, :acc]), dim=1)
        ref_b = _oracle_compress_sequence(
            full_k, k_group=k_group, cos=full_c, sin=full_s, norm_weight=norm_w
        )
        nb_b = int(nb_commit[b].item())
        torch.testing.assert_close(cache.pooled_keys[b : b + 1, :nb_b], ref_b, atol=2e-2, rtol=2e-2)

    # Verify overflow capacity guard (no OOB writes when new blocks exceed max_blocks).
    tiny_cache = SparseIndexerKeyCache.empty(1, 2, 64, k_group=4, device=dev)
    with torch.inference_mode():
        eff = update_sparse_indexer_keys_(
            torch.randn((1, 20, 64), device=dev, dtype=torch.bfloat16), tiny_cache
        )
    assert torch.equal(eff, torch.tensor([2], dtype=torch.int32, device=dev))
    tiny_cache.reset_()
    assert torch.equal(tiny_cache.num_tokens, torch.zeros((1,), dtype=torch.int32, device=dev))


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_opcheck() -> None:
    dev = torch.device("cuda:0")
    q = torch.randn((2, 5, 4, 128), device=dev, dtype=torch.bfloat16)
    k = torch.randn((2, 40, 128), device=dev, dtype=torch.bfloat16)
    w = torch.randn((2, 5, 4), device=dev, dtype=torch.float32)
    q_off = torch.tensor([10, 80], dtype=torch.int32, device=dev)
    nkb = torch.tensor([12, 36], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        torch.library.opcheck(
            torch.ops.piper_kernels.sparse_indexer_topk.default,
            (q, k, 8, w, 4, None, True, 32, -1, q_off, 0, nkb, True),
            test_utils=_OPCHECK_UTILS,
        )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_torch_compile() -> None:
    dev = torch.device("cuda:0")

    # 1. torch.compile(fullgraph=True, dynamic=True) captures 1 custom op and reuses graph across Q.
    captured_ops: list[str] = []

    def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        for node in gm.graph.nodes:
            if node.op == "call_function":
                captured_ops.append(str(node.target))
        return gm

    counter = CompileCounterWithBackend(inspect_backend)

    def compiled_topk(q: torch.Tensor, k: torch.Tensor, q_off: torch.Tensor, nkb: torch.Tensor):
        return sparse_indexer_topk(
            q,
            k,
            16,
            k_group=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )

    fn = torch.compile(compiled_topk, fullgraph=True, dynamic=True, backend=counter)
    k = torch.randn((1, 128, 128), device=dev, dtype=torch.bfloat16)
    q_off = torch.tensor([300], dtype=torch.int32, device=dev)
    nkb = torch.tensor([100], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        q1 = torch.randn((1, 4, 4, 128), device=dev, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(q1, 1)
        out1 = fn(q1, k, q_off, nkb)
        ref1 = sparse_indexer_topk(
            q1,
            k,
            16,
            k_group=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )
        for a, b in zip(out1, ref1, strict=True):
            assert torch.equal(a, b)

        q2 = torch.randn((1, 7, 4, 128), device=dev, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(q2, 1)
        out2 = fn(q2, k, q_off, nkb)
        ref2 = sparse_indexer_topk(
            q2,
            k,
            16,
            k_group=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )
        for a, b in zip(out2, ref2, strict=True):
            assert torch.equal(a, b)

    assert counter.frame_count == 1
    assert any("sparse_indexer_topk" in op for op in captured_ops)

    # 2. torch.compile(fullgraph=True, dynamic=True) on update_sparse_indexer_keys_
    cache_c = SparseIndexerKeyCache.empty(1, 32, 128, k_group=4, rope_dim=64, device=dev)
    norm_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)

    def compiled_update(rk: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
        return update_sparse_indexer_keys_(rk, cache_c, cos=c, sin=s, norm_weight=norm_w)

    upd_fn = torch.compile(compiled_update, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        rk = torch.randn((1, 9, 128), device=dev, dtype=torch.bfloat16)
        c = torch.randn((1, 9, 64), device=dev, dtype=torch.bfloat16)
        s = torch.randn((1, 9, 64), device=dev, dtype=torch.bfloat16)
        nb_c = upd_fn(rk, c, s)
    assert torch.equal(nb_c, torch.tensor([2], dtype=torch.int32, device=dev))
    assert torch.equal(cache_c.num_tokens, torch.tensor([9], dtype=torch.int32, device=dev))


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_cuda_graph_replay() -> None:
    dev = torch.device("cuda:0")
    norm_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    g_cache = SparseIndexerKeyCache.empty(1, 64, 128, k_group=4, rope_dim=64, device=dev)
    g_raw = torch.randn((1, 1, 128), device=dev, dtype=torch.bfloat16)
    g_cos = torch.randn((1, 1, 64), device=dev, dtype=torch.bfloat16)
    g_sin = torch.randn((1, 1, 64), device=dev, dtype=torch.bfloat16)
    g_q = torch.randn((1, 1, 4, 128), device=dev, dtype=torch.bfloat16)
    g_out_ids = torch.empty((1, 1, 8), dtype=torch.int32, device=dev)
    g_out_cnt = torch.empty((1, 1), dtype=torch.int32, device=dev)

    # Seed 40 tokens (10 blocks) into cache before capturing decode graph.
    with torch.inference_mode():
        update_sparse_indexer_keys_(
            torch.randn((1, 40, 128), device=dev, dtype=torch.bfloat16),
            g_cache,
            cos=torch.randn((1, 40, 64), device=dev, dtype=torch.bfloat16),
            sin=torch.randn((1, 40, 64), device=dev, dtype=torch.bfloat16),
            norm_weight=norm_w,
        )
        # Warmup before capture
        nb_w = update_sparse_indexer_keys_(
            g_raw, g_cache, cos=g_cos, sin=g_sin, norm_weight=norm_w, commit=False
        )
        ids_w, cnt_w = sparse_indexer_topk(
            g_q,
            g_cache.pooled_keys,
            8,
            k_group=4,
            query_offset=g_cache.num_tokens,
            num_key_blocks=nb_w,
        )
        g_out_ids.copy_(ids_w)
        g_out_cnt.copy_(cnt_w)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            nb_g = update_sparse_indexer_keys_(
                g_raw, g_cache, cos=g_cos, sin=g_sin, norm_weight=norm_w, commit=True
            )
            ids_g, cnt_g = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                8,
                k_group=4,
                query_offset=g_cache.num_tokens - 1,
                num_key_blocks=nb_g,
            )
            g_out_ids.copy_(ids_g)
            g_out_cnt.copy_(cnt_g)

        # Replay 5 decode steps (crosses a k_group=4 block boundary at token 44!).
        for step in range(5):
            g_raw.normal_()
            g_cos.normal_()
            g_sin.normal_()
            g_q.normal_()
            graph.replay()
            torch.cuda.synchronize()
            assert int(g_cache.num_tokens.item()) == 40 + step + 1
            assert int(g_out_cnt.item()) == 8
            # Match eager on the current cache state.
            eager_ids, eager_cnt = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                8,
                k_group=4,
                query_offset=g_cache.num_tokens - 1,
                num_key_blocks=g_cache.num_blocks,
            )
            assert torch.equal(g_out_ids, eager_ids)
            assert torch.equal(g_out_cnt, eager_cnt)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_non_current_gpu_device() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 GPUs")
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    # Skip if cuda:1 is an iGPU or unsupported target; dual RX 9070 XT has identical gfx1201.
    if torch.cuda.get_device_name(dev1) != torch.cuda.get_device_name(dev0):
        pytest.skip("cuda:1 is a different device architecture")

    torch.cuda.set_device(dev0)
    q = torch.randn((1, 4, 4, 128), device=dev1, dtype=torch.bfloat16)
    cache = SparseIndexerKeyCache.empty(1, 32, 128, k_group=4, rope_dim=64, device=dev1)
    raw = torch.randn((1, 48, 128), device=dev1, dtype=torch.bfloat16)
    cos = torch.randn((1, 48, 64), device=dev1, dtype=torch.bfloat16)
    sin = torch.randn((1, 48, 64), device=dev1, dtype=torch.bfloat16)

    with torch.inference_mode():
        nb = update_sparse_indexer_keys_(raw, cache, cos=cos, sin=sin)
        ids, cnt = sparse_indexer_topk(
            q, cache.pooled_keys, 6, k_group=4, query_offset=44, num_key_blocks=nb
        )
    assert torch.cuda.current_device() == 0
    assert ids.device == dev1
    assert cnt.device == dev1
    assert torch.equal(cnt, torch.full((1, 4), 6, dtype=torch.int32, device=dev1))

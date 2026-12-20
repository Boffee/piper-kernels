"""Public-contract tests for block-pooled sparse indexer scoring, top-k, and key compression."""

from __future__ import annotations

import math

import pytest
import torch
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.attention import (
    SparseIndexerKeyCache,
    sparse_indexer_storage_specs,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)
from piper_kernels.attention._sparse_indexer.reference import (
    sparse_indexer_topk_reference,
    update_sparse_indexer_keys_reference_,
)
from piper_kernels.ops import Norm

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
# Reference-backed parity helpers
# ---------------------------------------------------------------------------


def _reference_compress_sequence(
    raw_keys: torch.Tensor,
    *,
    block_tokens: int,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Run authoritative ``update_sparse_indexer_keys_reference_`` over ``[B, S, D]``."""
    batch, seq_len, d_idx = raw_keys.shape
    num_blocks = seq_len // block_tokens
    if num_blocks == 0:
        return raw_keys.new_empty((batch, 0, d_idx))
    rope_dim = None if cos is None else int(cos.shape[-1])
    ref_cache = SparseIndexerKeyCache.empty(
        batch,
        num_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    update_sparse_indexer_keys_reference_(
        raw_keys,
        ref_cache,
        cos=cos,
        sin=sin,
        norm=norm,
    )
    return ref_cache.pooled_keys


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
        2,
        16,
        128,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=64,
        dtype=torch.bfloat16,
        device="cpu",
    )
    assert cache.batch_size == 2
    assert cache.max_blocks == 16
    assert cache.head_dim == 128
    assert cache.block_tokens == 4
    assert cache.tail_ring_size == 16
    assert cache.rope_dim == 64
    assert cache.tail_keys is not None
    assert tuple(cache.tail_keys.shape) == (2, 16, 128)
    assert cache.tail_cos is not None
    assert tuple(cache.tail_cos.shape) == (2, 4, 64)

    wrapped = SparseIndexerKeyCache.from_tensors(
        cache.pooled_keys,
        block_tokens=4,
        tail_keys=cache.tail_keys,
        tail_cos=cache.tail_cos,
        tail_sin=cache.tail_sin,
    )
    assert wrapped.pooled_keys.data_ptr() == cache.pooled_keys.data_ptr()
    assert wrapped.tail_ring_size == 16

    versions = (
        cache.pooled_keys._version,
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
        cache.tail_keys._version if cache.tail_keys is not None else -1,
        cache.tail_cos._version if cache.tail_cos is not None else -1,
        cache.tail_sin._version if cache.tail_sin is not None else -1,
    ) == versions

    q = torch.randn(2, 4, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        sparse_indexer_topk(q, cache.pooled_keys, top_k=8, block_tokens=4)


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
    with pytest.raises(ValueError, match="block_tokens"):
        sparse_indexer_topk(q_meta, k_meta, top_k=4, block_tokens=0)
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


def test_cache_ring_and_start_pos_validation() -> None:
    # Cache construction validation
    with pytest.raises(ValueError, match="tail_keys is required"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((1, 4, 64), dtype=torch.bfloat16),
            block_tokens=4,
        )
    with pytest.raises(ValueError, match="tail_ring_size"):
        SparseIndexerKeyCache.empty(1, 4, 64, block_tokens=4, tail_ring_size=3, device="cpu")
    with pytest.raises(ValueError, match="tail_ring_size"):
        SparseIndexerKeyCache.empty(1, 4, 64, block_tokens=4, tail_ring_size=6, device="cpu")
    with pytest.raises(TypeError, match="tail_ring_size"):
        SparseIndexerKeyCache.empty(
            1,
            4,
            64,
            block_tokens=4,
            tail_ring_size=True,  # type: ignore[arg-type]
            device="cpu",
        )
    with pytest.raises(ValueError, match="ring size"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((1, 4, 64), dtype=torch.bfloat16),
            block_tokens=4,
            tail_keys=torch.empty((1, 6, 64), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="tail_cos must have shape"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((1, 4, 64), dtype=torch.bfloat16),
            block_tokens=4,
            tail_keys=torch.empty((1, 16, 64), dtype=torch.bfloat16),
            tail_cos=torch.empty((1, 2, 32), dtype=torch.bfloat16),
            tail_sin=torch.empty((1, 2, 32), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="rope_dim"):
        SparseIndexerKeyCache.empty(1, 4, 64, block_tokens=4, rope_dim=63, device="cpu")
    buf = torch.zeros((1, 8, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not overlap"):
        SparseIndexerKeyCache.from_tensors(
            buf[:, :4, :],
            block_tokens=4,
            tail_keys=buf[:, 2:6, :],
        )

    # Overlapping input & cache storage rejection
    cache = SparseIndexerKeyCache.empty(1, 8, 64, block_tokens=4, device="cpu")
    with pytest.raises(ValueError, match="must not overlap"):
        update_sparse_indexer_keys_(cache.pooled_keys[:, :4, :], cache)

    # start_pos validation (negative int, bool, wrong dtype/shape/device, overlapping storage)
    raw = torch.zeros((1, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="start_pos"):
        update_sparse_indexer_keys_(raw, cache, start_pos=-1)
    with pytest.raises(TypeError, match="start_pos"):
        update_sparse_indexer_keys_(raw, cache, start_pos=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="start_pos must have dtype int32"):
        update_sparse_indexer_keys_(raw, cache, start_pos=torch.zeros((1,), dtype=torch.int64))
    with pytest.raises(ValueError, match="start_pos must have shape"):
        update_sparse_indexer_keys_(raw, cache, start_pos=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="start_pos must be on"):
        update_sparse_indexer_keys_(
            raw, cache, start_pos=torch.empty((1,), dtype=torch.int32, device="meta")
        )
    sp_overlap = cache.pooled_keys.view(torch.int32).reshape(-1)[:1]
    with pytest.raises(ValueError, match="start_pos must not overlap"):
        update_sparse_indexer_keys_(raw, cache, start_pos=sp_overlap)

    # Missing tail_cos/tail_sin when cos/sin passed with block_tokens > 1
    cos = torch.zeros((1, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cache\\.tail_cos and cache\\.tail_sin are required"):
        update_sparse_indexer_keys_(raw, cache, cos=cos, sin=cos)


def test_key_compression_layer_norm_validation() -> None:
    cache = SparseIndexerKeyCache.empty(1, 8, 64, block_tokens=4, device="cpu")
    raw = torch.zeros((1, 4, 64), dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="norm must be a Norm or None"):
        update_sparse_indexer_keys_(raw, cache, norm="layer")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"norm\.bias must have shape"):
        update_sparse_indexer_keys_(
            raw, cache, norm=Norm.layer(bias=torch.zeros((32,), dtype=torch.bfloat16))
        )
    with pytest.raises(ValueError, match=r"norm\.bias must have shape"):
        update_sparse_indexer_keys_(
            raw, cache, norm=Norm.layer(bias=torch.zeros((1, 64), dtype=torch.bfloat16))
        )
    with pytest.raises(ValueError, match=r"norm\.bias dtype must be"):
        update_sparse_indexer_keys_(
            raw, cache, norm=Norm.layer(bias=torch.zeros((64,), dtype=torch.int32))
        )
    with pytest.raises(ValueError, match=r"norm\.bias must be on"):
        update_sparse_indexer_keys_(
            raw,
            cache,
            norm=Norm.layer(bias=torch.empty((64,), dtype=torch.bfloat16, device="meta")),
        )
    with pytest.raises(ValueError, match=r"norm\.bias must have a contiguous last dimension"):
        update_sparse_indexer_keys_(
            raw,
            cache,
            norm=Norm.layer(bias=torch.zeros((128,), dtype=torch.bfloat16)[::2]),
        )
    with pytest.raises(ValueError, match=r"norm\.bias must not overlap"):
        update_sparse_indexer_keys_(raw, cache, norm=Norm.layer(bias=cache.pooled_keys[0, 0]))
    nb_grad = torch.zeros((64,), dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        update_sparse_indexer_keys_(raw, cache, norm=Norm.layer(bias=nb_grad))
    with forward_ad.dual_level():
        nb_dual = forward_ad.make_dual(
            torch.zeros((64,), dtype=torch.float32),
            torch.ones((64,), dtype=torch.float32),
        )
        with pytest.raises(RuntimeError, match="autograd"):
            update_sparse_indexer_keys_(raw, cache, norm=Norm.layer(bias=nb_dual))


def test_meta_and_fake_tensor_tracing() -> None:
    q = torch.empty((2, 7, 16, 256), dtype=torch.bfloat16, device="meta")
    k = torch.empty((2, 64, 256), dtype=torch.bfloat16, device="meta")
    w = torch.empty((2, 7, 16), dtype=torch.float32, device="meta")

    ids, cnt = sparse_indexer_topk(q, k, top_k=12, head_weights=w, block_tokens=4)
    assert ids.shape == (2, 7, 12)
    assert ids.dtype is torch.int32
    assert ids.device.type == "meta"
    assert cnt.shape == (2, 7)
    assert cnt.dtype is torch.int32

    ids2, cnt2, t_s, t_l = sparse_indexer_topk(
        q, k, top_k=12, block_tokens=4, return_open_tail=True
    )
    assert ids2.shape == (2, 7, 12)
    assert cnt2.shape == (2, 7)
    assert t_s.shape == (2, 7)
    assert t_l.shape == (2, 7)

    cache_meta = SparseIndexerKeyCache.empty(
        2, 64, 256, block_tokens=4, tail_ring_size=16, rope_dim=128, device="meta"
    )
    raw_meta = torch.empty((2, 9, 256), dtype=torch.bfloat16, device="meta")
    cos_meta = torch.empty((1, 9, 128), dtype=torch.bfloat16, device="meta")
    sin_meta = torch.empty((1, 9, 128), dtype=torch.bfloat16, device="meta")
    sp_meta = torch.empty((2,), dtype=torch.int32, device="meta")
    eff_blocks = update_sparse_indexer_keys_(
        raw_meta, cache_meta, start_pos=sp_meta, cos=cos_meta, sin=sin_meta
    )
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
            fq, fk, top_k=32, block_tokens=4, return_open_tail=True
        )
        assert f_ids.shape == (2, sym_q, 32)
        assert f_cnt.shape == (2, sym_q)
        assert f_ts.shape == (2, sym_q)
        assert f_tl.shape == (2, sym_q)

        fcache = SparseIndexerKeyCache.empty(
            2, 128, 128, block_tokens=4, tail_ring_size=16, rope_dim=64, device="cuda"
        )
        fraw = torch.empty((2, sym_q, 128), dtype=torch.bfloat16, device="cuda")
        fcos = torch.empty((2, sym_q, 64), dtype=torch.bfloat16, device="cuda")
        fsp = torch.empty((2,), dtype=torch.int32, device="cuda")
        f_nb = update_sparse_indexer_keys_(fraw, fcache, start_pos=fsp, cos=fcos, sin=fcos)
        assert f_nb.shape == (2,)
        assert f_nb.dtype is torch.int32


def test_key_compression_layer_norm_meta_and_fake_tracing() -> None:
    cache_meta = SparseIndexerKeyCache.empty(
        2, 64, 256, block_tokens=1, rope_dim=128, device="meta"
    )
    raw_meta = torch.empty((2, 9, 256), dtype=torch.bfloat16, device="meta")
    cos_meta = torch.empty((1, 9, 128), dtype=torch.bfloat16, device="meta")
    sin_meta = torch.empty((1, 9, 128), dtype=torch.bfloat16, device="meta")
    sp_meta = torch.empty((2,), dtype=torch.int32, device="meta")
    nw_meta = torch.empty((256,), dtype=torch.float32, device="meta")
    nb_meta = torch.empty((256,), dtype=torch.float32, device="meta")
    eff_ln = update_sparse_indexer_keys_(
        raw_meta,
        cache_meta,
        start_pos=sp_meta,
        cos=cos_meta,
        sin=sin_meta,
        norm=Norm.layer(nw_meta, nb_meta),
    )
    assert eff_ln.shape == (2,)
    assert eff_ln.dtype is torch.int32
    assert eff_ln.device.type == "meta"

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_q = shape_env.create_unbacked_symint()
        torch._check(sym_q >= 1)
        fcache = SparseIndexerKeyCache.empty(
            2, 128, 128, block_tokens=4, tail_ring_size=16, rope_dim=64, device="cuda"
        )
        fraw = torch.empty((2, sym_q, 128), dtype=torch.bfloat16, device="cuda")
        fcos = torch.empty((2, sym_q, 64), dtype=torch.bfloat16, device="cuda")
        fsp = torch.empty((2,), dtype=torch.int32, device="cuda")
        fnw = torch.empty((128,), dtype=torch.bfloat16, device="cuda")
        fnb = torch.empty((128,), dtype=torch.bfloat16, device="cuda")
        f_nb_ln = update_sparse_indexer_keys_(
            fraw,
            fcache,
            start_pos=fsp,
            cos=fcos,
            sin=fcos,
            norm=Norm.layer(fnw, fnb),
        )
        assert f_nb_ln.shape == (2,)
        assert f_nb_ln.dtype is torch.int32


# ---------------------------------------------------------------------------
# Live GPU numerical parity, edge cases, compile, opcheck, and graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("h_idx", "d_idx", "block_tokens", "weighted", "dtype"),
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
    block_tokens: int,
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
    q_off = k_blocks * block_tokens - seq_q

    with torch.inference_mode():
        got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
            q,
            k,
            top_k,
            head_weights=w,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off,
            return_open_tail=True,
        )
    ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
        q,
        k,
        top_k,
        head_weights=w,
        block_tokens=block_tokens,
        is_causal=True,
        query_offset=q_off,
        return_open_tail=True,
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
            block_tokens=4,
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

    # 5. Empty sets, K_blocks == 0, top_k == 0, B == 0, Q == 0, causal q=0..2 with block_tokens=4.
    with torch.inference_mode():
        e_ids, e_cnt, e_ts, e_tl = sparse_indexer_topk(
            q_neg[:, :3],
            k_neg[:, :10],
            top_k=4,
            block_tokens=4,
            is_causal=True,
            return_open_tail=True,
        )
    assert torch.equal(e_cnt, torch.zeros((1, 3), dtype=torch.int32, device=dev))
    assert torch.equal(e_ids, torch.full((1, 3, 4), -1, dtype=torch.int32, device=dev))
    assert torch.equal(e_ts, torch.zeros((1, 3), dtype=torch.int32, device=dev))
    assert torch.equal(e_tl, torch.tensor([[1, 2, 3]], dtype=torch.int32, device=dev))

    with torch.inference_mode():
        z_ids, z_cnt = sparse_indexer_topk(q_neg[:, :2], k_neg[:, :0], top_k=4, block_tokens=4)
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
                block_tokens=4,
                is_causal=is_causal,
                window_left=win_l,
                window_right=win_r,
                query_offset=q_offsets,
                num_key_blocks=num_key_blocks,
                return_open_tail=True,
            )
        ref = sparse_indexer_topk_reference(
            q,
            k,
            top_k=16,
            head_weights=w,
            block_tokens=4,
            is_causal=is_causal,
            window_left=win_l,
            window_right=win_r,
            query_offset=q_offsets,
            num_key_blocks=num_key_blocks,
            return_open_tail=True,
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
        pytest.param(1, 4, 256, 32768, 512, False, id="parallel-hist-decode-q1-32k"),
        pytest.param(1, 32, 128, 32768, 2048, True, id="parallel-hist-dsa-q1-32k-top2048"),
        pytest.param(600, 4, 128, 32768, 512, False, id="multi-chunk-prefill-q600-32k"),
        pytest.param(80, 16, 128, 262144, 512, False, id="multi-chunk-parallel-hist-q80-262k"),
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
    block_tokens = 1 if weighted else 4
    q_off = k_blocks * block_tokens - seq_q

    with torch.inference_mode():
        got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
            q,
            k,
            top_k,
            head_weights=w,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off,
            return_open_tail=True,
        )

    # Check a subset of query rows against oracle for multi-chunk prefill to keep test fast.
    if seq_q <= 8:
        check_rows = list(range(seq_q))
    else:
        check_rows = sorted({0, 1, 63, 64, 65, 127, 128, 255, 256, seq_q - 1} & set(range(seq_q)))
    for qi in check_rows:
        q_slice = q[:, qi : qi + 1]
        w_slice = None if w is None else w[:, qi : qi + 1]
        ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
            q_slice,
            k,
            top_k,
            head_weights=w_slice,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off + qi,
            return_open_tail=True,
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
@pytest.mark.parametrize("k_blocks", [16384, 32768], ids=["1cta-16k", "parallel-hist-32k"])
def test_sparse_indexer_topk_split_row_tie_boundary_determinism(k_blocks: int) -> None:
    """Verify exact ascending-ID tie-breaking across fast-path, exact-zero, and overflow ties."""
    dev = torch.device("cuda:0")
    top_k = 512
    q = torch.ones((1, 1, 4, 128), device=dev, dtype=torch.float32)
    spikes = [500, 1024, 3000, 4096, 7777, 8192, 12000, 15000, k_blocks - 50, k_blocks - 1]

    # 1. Exact-zero massive-tie fallback (non-spike blocks score 0.0 -> n_cands > cand_cap).
    k_zero = -torch.ones((1, k_blocks, 128), device=dev, dtype=torch.float32)
    for s in spikes:
        k_zero[0, s] = 1.5
    with torch.inference_mode():
        ids_z, cnt_z = sparse_indexer_topk(q, k_zero, top_k=top_k, is_causal=False)
    ref_ids_z, ref_cnt_z = sparse_indexer_topk_reference(q, k_zero, top_k=top_k, is_causal=False)
    assert torch.equal(cnt_z, ref_cnt_z)
    assert torch.equal(ids_z, ref_ids_z)

    # 2. Moderate non-zero ties (1000 tied blocks <= cand_cap -> exercises unordered ID tie-break).
    k_med = -torch.ones((1, k_blocks, 128), device=dev, dtype=torch.float32)
    k_med[0, 17 : 17 + 1000 * 15 : 15] = 0.75
    for s in spikes:
        k_med[0, s] = 1.5
    with torch.inference_mode():
        ids_m, cnt_m = sparse_indexer_topk(q, k_med, top_k=top_k, is_causal=False)
    ref_ids_m, ref_cnt_m = sparse_indexer_topk_reference(q, k_med, top_k=top_k, is_causal=False)
    assert torch.equal(cnt_m, ref_cnt_m)
    assert torch.equal(ids_m, ref_ids_m)

    # 3. Massive non-zero ties (12000 identical positive blocks > cand_cap -> overflow fallback).
    k_ovf = -torch.ones((1, k_blocks, 128), device=dev, dtype=torch.float32)
    k_ovf[0, 100 : 100 + 12000] = 0.75
    for s in spikes:
        k_ovf[0, s] = 1.5
    with torch.inference_mode():
        ids_o, cnt_o = sparse_indexer_topk(q, k_ovf, top_k=top_k, is_causal=False)
    ref_ids_o, ref_cnt_o = sparse_indexer_topk_reference(q, k_ovf, top_k=top_k, is_causal=False)
    assert torch.equal(cnt_o, ref_cnt_o)
    assert torch.equal(ids_o, ref_ids_o)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("d_idx", "rope_dim", "block_tokens", "norm_weight_offset", "use_norm", "dtype"),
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
    block_tokens: int,
    norm_weight_offset: float,
    use_norm: bool,
    dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(77 + d_idx + block_tokens)
    batch, total_tokens = 2, 35
    max_blocks = (total_tokens // block_tokens) + 4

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
    norm = (
        Norm.rms(
            torch.randn((d_idx,), device=dev, dtype=dtype, generator=gen) * 0.1,
            weight_offset=norm_weight_offset,
        )
        if use_norm
        else None
    )

    ref_pooled = _reference_compress_sequence(
        raw,
        block_tokens=block_tokens,
        cos=cos,
        sin=sin,
        norm=norm,
    )
    expected_blocks = total_tokens // block_tokens
    expected_tail = total_tokens % block_tokens

    # 1. Single full prefill
    cache_full = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        dtype=dtype,
        device=dev,
    )
    with torch.inference_mode():
        nb_full = update_sparse_indexer_keys_(
            raw,
            cache_full,
            start_pos=0,
            cos=cos,
            sin=sin,
            norm=norm,
        )
    assert torch.equal(
        nb_full, torch.full((batch,), expected_blocks, dtype=torch.int32, device=dev)
    )

    atol = 1e-5 if dtype is torch.float32 else 2e-2
    rtol = 1e-5 if dtype is torch.float32 else 2e-2
    torch.testing.assert_close(
        cache_full.pooled_keys[:, :expected_blocks], ref_pooled, atol=atol, rtol=rtol
    )

    # 2. Chunked prefill + token-by-token decode across block_tokens and ring wraparound boundaries
    cache_inc = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16 if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=dtype,
        device=dev,
    )
    chunks = [3, 7, 1, 1, 1, 1, 5, 1, 2, 13]
    assert sum(chunks) == total_tokens
    pos = 0
    with torch.inference_mode():
        for step in chunks:
            c_slice = None if cos is None else cos[:, pos : pos + step]
            s_slice = None if sin is None else sin[:, pos : pos + step]
            nb_step = update_sparse_indexer_keys_(
                raw[:, pos : pos + step],
                cache_inc,
                start_pos=pos,
                cos=c_slice,
                sin=s_slice,
                norm=norm,
            )
            pos += step
            assert torch.equal(
                nb_step, torch.full((batch,), pos // block_tokens, dtype=torch.int32, device=dev)
            )

    torch.testing.assert_close(
        cache_inc.pooled_keys[:, :expected_blocks],
        cache_full.pooled_keys[:, :expected_blocks],
        atol=1e-6 if dtype is torch.float32 else 1e-3,
        rtol=1e-6 if dtype is torch.float32 else 1e-3,
    )
    if block_tokens > 1 and expected_tail > 0:
        assert cache_inc.tail_keys is not None
        assert cache_full.tail_keys is not None
        group_start = expected_blocks * block_tokens
        inc_slots = [(group_start + i) % cache_inc.tail_ring_size for i in range(expected_tail)]
        full_slots = [(group_start + i) % cache_full.tail_ring_size for i in range(expected_tail)]
        assert torch.equal(cache_inc.tail_keys[:, inc_slots], cache_full.tail_keys[:, full_slots])
        if rope_dim is not None:
            assert cache_inc.tail_cos is not None
            assert cache_full.tail_cos is not None
            assert cache_inc.tail_sin is not None
            assert cache_full.tail_sin is not None
            inc_r = expected_blocks % (cache_inc.tail_ring_size // block_tokens)
            full_r = expected_blocks % (cache_full.tail_ring_size // block_tokens)
            assert torch.equal(cache_inc.tail_cos[:, inc_r], cache_full.tail_cos[:, full_r])
            assert torch.equal(cache_inc.tail_sin[:, inc_r], cache_full.tail_sin[:, full_r])


@pytest.mark.gpu
@_REQUIRE_GPU
def test_key_compression_mtp_verify_rollback_and_end_to_end_qsa() -> None:  # noqa: PLR0915
    """Verify ring-buffer zero-rollback MTP verify across multi-round variable acceptance."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(2026)
    batch, d_idx, rope_dim, block_tokens = 3, 256, 128, 4
    prefill_len = 13  # 3 complete blocks + 1 open tail token (pos 12)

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
        batch,
        32,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=torch.bfloat16,
        device=dev,
    )
    with torch.inference_mode():
        nb_pre = update_sparse_indexer_keys_(
            raw_pre, cache, start_pos=0, cos=cos_pre, sin=sin_pre, norm=Norm.rms(norm_w)
        )
    assert torch.equal(nb_pre, torch.tensor([3, 3, 3], dtype=torch.int32, device=dev))

    # Track per-batch accepted streams to verify multi-round speculative rollback + ring wraparound.
    pos = torch.full((batch,), prefill_len, dtype=torch.int32, device=dev)
    accepted_k = [raw_pre[b : b + 1] for b in range(batch)]
    accepted_c = [cos_pre for _ in range(batch)]
    accepted_s = [sin_pre for _ in range(batch)]

    # Multi-round MTP verify with variable K+1 in {6, 4, 9, 1} and per-batch acceptance including 0
    # (full rollback), partial acceptance, and full acceptance across >2 ring wraparounds.
    rounds: tuple[tuple[int, tuple[int, int, int]], ...] = (
        (6, (0, 2, 5)),
        (4, (4, 1, 3)),
        (9, (7, 0, 9)),
        (6, (3, 6, 2)),
        (1, (1, 1, 1)),
    )
    with torch.inference_mode():
        for round_idx, (seq_len, acc_counts) in enumerate(rounds):
            committed_blocks_snap = [
                cache.pooled_keys[b, : int(pos[b].item()) // block_tokens].clone()
                for b in range(batch)
            ]
            assert cache.tail_keys is not None
            assert cache.tail_cos is not None
            assert cache.tail_sin is not None
            # Snapshot committed open-group ring slots (< pos) before speculative writes.
            committed_tail_snap = []
            for b in range(batch):
                p_b = int(pos[b].item())
                ot = p_b % block_tokens
                ob = p_b // block_tokens
                r_slots = [(ob * block_tokens + i) % cache.tail_ring_size for i in range(ot)]
                r_rope = ob % (cache.tail_ring_size // block_tokens)
                committed_tail_snap.append(
                    (
                        r_slots,
                        r_rope,
                        cache.tail_keys[b, r_slots].clone(),
                        cache.tail_cos[b, r_rope].clone(),
                        cache.tail_sin[b, r_rope].clone(),
                    )
                )

            raw_step = torch.randn(
                (batch, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
            )
            cos_step = torch.randn(
                (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            sin_step = torch.randn(
                (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )

            nb_step = update_sparse_indexer_keys_(
                raw_step, cache, start_pos=pos, cos=cos_step, sin=sin_step, norm=Norm.rms(norm_w)
            )
            expected_nb = (pos + seq_len) // block_tokens
            assert torch.equal(nb_step, expected_nb)

            # Committed blocks and committed open-group ring slots must be untouched.
            for b in range(batch):
                ob = int(pos[b].item()) // block_tokens
                assert torch.equal(cache.pooled_keys[b, :ob], committed_blocks_snap[b])
                r_slots, r_rope, tk_s, tc_s, ts_s = committed_tail_snap[b]
                if r_slots:
                    assert torch.equal(cache.tail_keys[b, r_slots], tk_s)
                    assert torch.equal(cache.tail_cos[b, r_rope], tc_s)
                    assert torch.equal(cache.tail_sin[b, r_rope], ts_s)

            # Feed directly into sparse_indexer_topk on the first round to check QSA integration.
            if round_idx == 0:
                q_verify = torch.randn(
                    (batch, seq_len, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
                )
                ids_v, cnt_v, ts_v, tl_v = sparse_indexer_topk(
                    q_verify,
                    cache.pooled_keys,
                    top_k=3,
                    block_tokens=block_tokens,
                    is_causal=True,
                    query_offset=pos,
                    num_key_blocks=nb_step,
                    return_open_tail=True,
                )
                expected_tl = torch.tensor(
                    [[2, 3, 0, 1, 2, 3]] * batch, dtype=torch.int32, device=dev
                )
                assert torch.equal(tl_v, expected_tl)
                assert torch.equal(
                    cnt_v, torch.full((batch, seq_len), 3, dtype=torch.int32, device=dev)
                )
                assert ids_v.shape == (batch, seq_len, 3)
                assert ts_v.shape == (batch, seq_len)

            # Advance pos by accepted counts — zero replay or commit call!
            for b, acc in enumerate(acc_counts):
                if acc > 0:
                    accepted_k[b] = torch.cat((accepted_k[b], raw_step[b : b + 1, :acc]), dim=1)
                    accepted_c[b] = torch.cat((accepted_c[b], cos_step[:, :acc]), dim=1)
                    accepted_s[b] = torch.cat((accepted_s[b], sin_step[:, :acc]), dim=1)
            pos = pos + torch.tensor(acc_counts, dtype=torch.int32, device=dev)

    # Every batch item's committed pooled_keys must match compressing its accepted stream from 0.
    for b in range(batch):
        ref_b = _reference_compress_sequence(
            accepted_k[b],
            block_tokens=block_tokens,
            cos=accepted_c[b],
            sin=accepted_s[b],
            norm=Norm.rms(norm_w),
        )
        nb_b = int(pos[b].item()) // block_tokens
        torch.testing.assert_close(cache.pooled_keys[b : b + 1, :nb_b], ref_b, atol=2e-2, rtol=2e-2)

    # Verify strided read-only start_pos views (e.g., cache_pos[:, 0]) and negative clamp.
    pos_2d = torch.tensor([[4, 99], [8, 99], [-5, 99]], dtype=torch.int32, device=dev)
    strided_pos = pos_2d[:, 0]
    assert not strided_pos.is_contiguous()
    c_strided = SparseIndexerKeyCache.empty(
        batch, 16, 64, block_tokens=1, dtype=torch.bfloat16, device=dev
    )
    rk_s = torch.randn((batch, 3, 64), device=dev, dtype=torch.bfloat16, generator=gen)
    with torch.inference_mode():
        nb_strided = update_sparse_indexer_keys_(rk_s, c_strided, start_pos=strided_pos)
    assert torch.equal(nb_strided, torch.tensor([7, 11, 3], dtype=torch.int32, device=dev))
    assert torch.equal(c_strided.pooled_keys[0, 4:7], rk_s[0])
    assert torch.equal(c_strided.pooled_keys[1, 8:11], rk_s[1])
    assert torch.equal(c_strided.pooled_keys[2, 0:3], rk_s[2])

    # Verify overflow capacity guard (no OOB writes when new blocks exceed max_blocks).
    tiny_cache = SparseIndexerKeyCache.empty(1, 2, 64, block_tokens=4, device=dev)
    with torch.inference_mode():
        eff = update_sparse_indexer_keys_(
            torch.randn((1, 20, 64), device=dev, dtype=torch.bfloat16), tiny_cache, start_pos=0
        )
    assert torch.equal(eff, torch.tensor([2], dtype=torch.int32, device=dev))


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
            block_tokens=4,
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
            block_tokens=4,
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
            block_tokens=4,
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
    cache_c = SparseIndexerKeyCache.empty(1, 32, 128, block_tokens=4, rope_dim=64, device=dev)
    norm_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)

    def compiled_update(
        rk: torch.Tensor, c: torch.Tensor, s: torch.Tensor, sp: torch.Tensor
    ) -> torch.Tensor:
        return update_sparse_indexer_keys_(
            rk, cache_c, start_pos=sp, cos=c, sin=s, norm=Norm.rms(norm_w)
        )

    upd_fn = torch.compile(compiled_update, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        rk = torch.randn((1, 9, 128), device=dev, dtype=torch.bfloat16)
        c = torch.randn((1, 9, 64), device=dev, dtype=torch.bfloat16)
        s = torch.randn((1, 9, 64), device=dev, dtype=torch.bfloat16)
        sp0 = torch.tensor([0], dtype=torch.int32, device=dev)
        nb_c = upd_fn(rk, c, s, sp0)
        rk2 = torch.randn((1, 3, 128), device=dev, dtype=torch.bfloat16)
        c2 = torch.randn((1, 3, 64), device=dev, dtype=torch.bfloat16)
        s2 = torch.randn((1, 3, 64), device=dev, dtype=torch.bfloat16)
        sp1 = torch.tensor([9], dtype=torch.int32, device=dev)
        nb_c2 = upd_fn(rk2, c2, s2, sp1)
    assert torch.equal(nb_c, torch.tensor([2], dtype=torch.int32, device=dev))
    assert torch.equal(nb_c2, torch.tensor([3], dtype=torch.int32, device=dev))


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_cuda_graph_replay() -> None:
    dev = torch.device("cuda:0")
    norm_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    g_cache = SparseIndexerKeyCache.empty(
        1, 64, 128, block_tokens=4, tail_ring_size=16, rope_dim=64, device=dev
    )
    g_raw = torch.randn((1, 1, 128), device=dev, dtype=torch.bfloat16)
    g_cos = torch.randn((1, 1, 64), device=dev, dtype=torch.bfloat16)
    g_sin = torch.randn((1, 1, 64), device=dev, dtype=torch.bfloat16)
    g_q = torch.randn((1, 1, 4, 128), device=dev, dtype=torch.bfloat16)
    g_pos = torch.tensor([40], dtype=torch.int32, device=dev)
    g_out_ids = torch.empty((1, 1, 8), dtype=torch.int32, device=dev)
    g_out_cnt = torch.empty((1, 1), dtype=torch.int32, device=dev)

    # Seed 40 tokens (10 blocks) into cache before capturing decode graph.
    with torch.inference_mode():
        update_sparse_indexer_keys_(
            torch.randn((1, 40, 128), device=dev, dtype=torch.bfloat16),
            g_cache,
            start_pos=0,
            cos=torch.randn((1, 40, 64), device=dev, dtype=torch.bfloat16),
            sin=torch.randn((1, 40, 64), device=dev, dtype=torch.bfloat16),
            norm=Norm.rms(norm_w),
        )
        # Warmup before capture (does not advance g_pos, so replay starts cleanly at 40).
        nb_w = update_sparse_indexer_keys_(
            g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=Norm.rms(norm_w)
        )
        ids_w, cnt_w = sparse_indexer_topk(
            g_q,
            g_cache.pooled_keys,
            8,
            block_tokens=4,
            query_offset=g_pos,
            num_key_blocks=nb_w,
        )
        g_out_ids.copy_(ids_w)
        g_out_cnt.copy_(cnt_w)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            nb_g = update_sparse_indexer_keys_(
                g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=Norm.rms(norm_w)
            )
            ids_g, cnt_g = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                8,
                block_tokens=4,
                query_offset=g_pos,
                num_key_blocks=nb_g,
            )
            g_out_ids.copy_(ids_g)
            g_out_cnt.copy_(cnt_g)
            g_pos.add_(1)

        # Replay 5 decode steps (crosses a block_tokens=4 block boundary at token 44!).
        g_pos.fill_(40)
        for step in range(5):
            g_raw.normal_()
            g_cos.normal_()
            g_sin.normal_()
            g_q.normal_()
            graph.replay()
            torch.cuda.synchronize()
            assert int(g_pos.item()) == 40 + step + 1
            assert int(g_out_cnt.item()) == 8
            # Match eager on the current cache state.
            eager_ids, eager_cnt = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                8,
                block_tokens=4,
                query_offset=g_pos - 1,
                num_key_blocks=g_pos // 4,
            )
            assert torch.equal(g_out_ids, eager_ids)
            assert torch.equal(g_out_cnt, eager_cnt)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_parallel_hist_cuda_graph_replay() -> None:
    """Verify repeated CUDA Graph replay on the parallel-histogram path (K_blocks=32768)."""
    dev = torch.device("cuda:0")
    g_q_long = torch.randn((1, 1, 4, 128), device=dev, dtype=torch.bfloat16)
    g_k_long = torch.randn((1, 32768, 128), device=dev, dtype=torch.bfloat16)
    g_ids_long = torch.empty((1, 1, 512), dtype=torch.int32, device=dev)
    g_cnt_long = torch.empty((1, 1), dtype=torch.int32, device=dev)

    with torch.inference_mode():
        ids_w2, cnt_w2 = sparse_indexer_topk(
            g_q_long, g_k_long, 512, block_tokens=4, query_offset=32768 * 4 - 1
        )
        g_ids_long.copy_(ids_w2)
        g_cnt_long.copy_(cnt_w2)
        torch.cuda.synchronize()

        long_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(long_graph):
            ids_lg, cnt_lg = sparse_indexer_topk(
                g_q_long, g_k_long, 512, block_tokens=4, query_offset=32768 * 4 - 1
            )
            g_ids_long.copy_(ids_lg)
            g_cnt_long.copy_(cnt_lg)

        for _ in range(3):
            g_q_long.normal_()
            long_graph.replay()
            torch.cuda.synchronize()
            eager_lids, eager_lcnt = sparse_indexer_topk(
                g_q_long, g_k_long, 512, block_tokens=4, query_offset=32768 * 4 - 1
            )
            assert torch.equal(g_ids_long, eager_lids)
            assert torch.equal(g_cnt_long, eager_lcnt)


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
    cache = SparseIndexerKeyCache.empty(1, 32, 128, block_tokens=4, rope_dim=64, device=dev1)
    raw = torch.randn((1, 48, 128), device=dev1, dtype=torch.bfloat16)
    cos = torch.randn((1, 48, 64), device=dev1, dtype=torch.bfloat16)
    sin = torch.randn((1, 48, 64), device=dev1, dtype=torch.bfloat16)

    with torch.inference_mode():
        nb = update_sparse_indexer_keys_(raw, cache, cos=cos, sin=sin)
        ids, cnt = sparse_indexer_topk(
            q, cache.pooled_keys, 6, block_tokens=4, query_offset=44, num_key_blocks=nb
        )
    assert torch.cuda.current_device() == 0
    assert ids.device == dev1
    assert cnt.device == dev1
    assert torch.equal(cnt, torch.full((1, 4), 6, dtype=torch.int32, device=dev1))


# ---------------------------------------------------------------------------
# INT8 quantized pooled key cache & W8A8 scoring contract tests
# ---------------------------------------------------------------------------


def test_int8_cache_cpu_validation() -> None:
    cache = SparseIndexerKeyCache.empty(
        2,
        16,
        128,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=64,
        dtype=torch.int8,
        tail_dtype=torch.bfloat16,
        device="cpu",
    )
    assert cache.dtype is torch.int8
    assert cache.tail_ring_size == 16
    assert cache.key_scales is not None
    assert cache.key_scales.dtype is torch.float32
    assert tuple(cache.key_scales.shape) == (2, 16)
    assert cache.tail_keys is not None
    assert cache.tail_keys.dtype is torch.bfloat16
    assert tuple(cache.tail_keys.shape) == (2, 16, 128)
    assert cache.tail_cos is not None
    assert cache.tail_cos.dtype is torch.bfloat16
    assert tuple(cache.tail_cos.shape) == (2, 4, 64)

    wrapped = SparseIndexerKeyCache.from_tensors(
        cache.pooled_keys,
        block_tokens=4,
        tail_keys=cache.tail_keys,
        tail_cos=cache.tail_cos,
        tail_sin=cache.tail_sin,
        key_scales=cache.key_scales,
    )
    assert wrapped.key_scales is cache.key_scales

    # CPU compute must reject before mutating cache tensors
    versions = (cache.pooled_keys._version, cache.key_scales._version, cache.tail_keys._version)
    raw = torch.randn((2, 8, 128), dtype=torch.bfloat16)
    cos = torch.randn((2, 8, 64), dtype=torch.bfloat16)
    sin = torch.randn((2, 8, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        update_sparse_indexer_keys_(raw, cache, cos=cos, sin=sin)
    assert (
        cache.pooled_keys._version,
        cache.key_scales._version,
        cache.tail_keys._version,
    ) == versions

    # Missing/invalid key_scales, tail_dtype, and aliasing checks
    with pytest.raises(ValueError, match="key_scales is required"):
        SparseIndexerKeyCache.from_tensors(
            cache.pooled_keys, block_tokens=4, tail_keys=cache.tail_keys
        )
    with pytest.raises(ValueError, match="key_scales is only valid"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((2, 16, 128), dtype=torch.bfloat16),
            block_tokens=1,
            key_scales=torch.ones((2, 16), dtype=torch.float32),
        )
    for bad_scales, pattern in (
        (torch.ones((2, 16), dtype=torch.bfloat16), "key_scales must have dtype float32"),
        (torch.ones((2, 8), dtype=torch.float32), "key_scales must have shape"),
        (
            torch.ones((1, 16), dtype=torch.float32).expand(2, 16),
            "must not have overlapping internal strides",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            SparseIndexerKeyCache.from_tensors(
                cache.pooled_keys,
                block_tokens=4,
                tail_keys=cache.tail_keys,
                key_scales=bad_scales,
            )

    with pytest.raises(ValueError, match="tail_dtype"):
        SparseIndexerKeyCache.empty(
            1, 8, 64, dtype=torch.bfloat16, tail_dtype=torch.float16, device="cpu"
        )
    with pytest.raises(ValueError, match="raw_keys must have dtype"):
        update_sparse_indexer_keys_(torch.zeros((2, 4, 128), dtype=torch.int8), cache)
    with pytest.raises(ValueError, match=r"must match cache\.tail_keys dtype"):
        update_sparse_indexer_keys_(torch.randn((2, 4, 128), dtype=torch.float16), cache)

    shared = torch.empty((2 * 16 * 64,), dtype=torch.float32)
    alias_cache = SparseIndexerKeyCache.from_tensors(
        torch.empty((2, 16, 64), dtype=torch.int8),
        block_tokens=1,
        key_scales=shared[: 2 * 16].view(2, 16),
    )
    with pytest.raises(ValueError, match="must not overlap"):
        update_sparse_indexer_keys_(shared[: 2 * 4 * 64].view(2, 4, 64), alias_cache)


def test_int8_meta_and_fake_tensor_tracing() -> None:
    q_meta = torch.empty((2, 4, 4, 128), dtype=torch.bfloat16, device="meta")
    k_meta = torch.empty((2, 32, 128), dtype=torch.int8, device="meta")
    ks_meta = torch.empty((2, 32), dtype=torch.float32, device="meta")

    with pytest.raises(ValueError, match="key_scales is required"):
        sparse_indexer_topk(q_meta, k_meta, 8)
    with pytest.raises(ValueError, match="key_scales is only valid"):
        sparse_indexer_topk(
            q_meta,
            torch.empty((2, 32, 128), dtype=torch.bfloat16, device="meta"),
            8,
            key_scales=ks_meta,
        )
    with pytest.raises(ValueError, match="key_scales must have dtype float32"):
        sparse_indexer_topk(
            q_meta, k_meta, 8, key_scales=torch.empty((2, 32), dtype=torch.bfloat16, device="meta")
        )
    with pytest.raises(ValueError, match="key_scales must have shape"):
        sparse_indexer_topk(
            q_meta, k_meta, 8, key_scales=torch.empty((2, 16), dtype=torch.float32, device="meta")
        )

    ids_m, cnt_m, ts_m, tl_m = sparse_indexer_topk(
        q_meta, k_meta, 8, block_tokens=4, return_open_tail=True, key_scales=ks_meta
    )
    assert ids_m.shape == (2, 4, 8)
    assert ids_m.device.type == "meta"
    assert (cnt_m.shape, ts_m.shape, tl_m.shape) == ((2, 4), (2, 4), (2, 4))

    cache_meta = SparseIndexerKeyCache.empty(
        2, 32, 128, block_tokens=4, rope_dim=64, dtype=torch.int8, device="meta"
    )
    nb_meta = update_sparse_indexer_keys_(
        torch.empty((2, 9, 128), dtype=torch.bfloat16, device="meta"),
        cache_meta,
        cos=torch.empty((2, 9, 64), dtype=torch.bfloat16, device="meta"),
        sin=torch.empty((2, 9, 64), dtype=torch.bfloat16, device="meta"),
    )
    assert nb_meta.shape == (2,)
    assert nb_meta.device.type == "meta"

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_q = shape_env.create_unbacked_symint()
        torch._check(sym_q >= 1)
        fids, fcnt = sparse_indexer_topk(
            torch.empty((2, sym_q, 4, 128), dtype=torch.bfloat16, device="cuda"),
            torch.empty((2, 64, 128), dtype=torch.int8, device="cuda"),
            16,
            block_tokens=4,
            key_scales=torch.empty((2, 64), dtype=torch.float32, device="cuda"),
        )
        assert fids.shape == (2, sym_q, 16)
        assert fcnt.shape == (2, sym_q)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("seq_q", "h_idx", "d_idx", "block_tokens", "weighted", "q_dtype"),
    [
        pytest.param(1, 4, 128, 4, False, torch.bfloat16, id="dec-h4-d128-bf16"),
        pytest.param(1, 4, 256, 4, False, torch.bfloat16, id="dec-h4-d256-bf16"),
        pytest.param(4, 16, 256, 4, True, torch.float16, id="mtp-h16-d256-weighted-fp16"),
        pytest.param(2, 3, 13, 4, True, torch.float32, id="nonpow2-h3-d13-weighted-fp32"),
        pytest.param(23, 4, 256, 4, False, torch.bfloat16, id="prefill-h4-d256-bf16"),
        pytest.param(3, 64, 128, 1, True, torch.bfloat16, id="dsa-h64-d128-weighted"),
        pytest.param(3, 96, 128, 1, True, torch.bfloat16, id="multi-h96-d128-weighted"),
    ],
)
def test_sparse_indexer_topk_int8_exact_integer_parity(
    seq_q: int,
    h_idx: int,
    d_idx: int,
    block_tokens: int,
    weighted: bool,
    q_dtype: torch.dtype,
) -> None:
    """Integer-valued queries quantize losslessly to INT8, giving exact parity with reference.py."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(777 + seq_q * 13 + h_idx * 7 + d_idx)
    batch, k_blocks, top_k = 2, 192, 32

    q_int = torch.randint(-12, 13, (batch, seq_q, h_idx, d_idx), device=dev, generator=gen)
    q_int[..., 0] = 127
    q_int[0, 0, 0, :] = 0  # Exercise all-zero query head guard
    q = q_int.to(q_dtype)

    k = torch.randint(-64, 65, (batch, k_blocks, d_idx), device=dev, generator=gen).to(torch.int8)
    k_scales = (
        torch.randint(1, 9, (batch, k_blocks), device=dev, generator=gen).to(torch.float32) * 0.125
    )
    k_scales[0, 5] = 0.0  # Exercise zero-scale block guard
    w = (
        torch.randint(-3, 4, (batch, seq_q, h_idx), device=dev, generator=gen).to(torch.float32)
        if weighted
        else None
    )
    q_off = torch.tensor(
        [k_blocks * block_tokens - seq_q, k_blocks * block_tokens - 20],
        dtype=torch.int32,
        device=dev,
    )
    nkb = torch.tensor([k_blocks, k_blocks - 11], dtype=torch.int32, device=dev)

    kwargs = {
        "head_weights": w,
        "block_tokens": block_tokens,
        "is_causal": True,
        "window_left": 256,
        "query_offset": q_off,
        "num_key_blocks": nkb,
        "return_open_tail": True,
        "key_scales": k_scales,
    }
    with torch.inference_mode():
        got = sparse_indexer_topk(q, k, top_k, **kwargs)
        ref = sparse_indexer_topk_reference(q, k, top_k, **kwargs)
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a, b)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("seq_q", "h_idx", "k_blocks", "top_k"),
    [
        pytest.param(1, 4, 16384, 512, id="int8-1cta-64k-h4"),
        pytest.param(4, 16, 32768, 512, id="int8-parhist-128k-h16"),
    ],
)
def test_sparse_indexer_topk_int8_recall_and_tie_determinism(
    seq_q: int, h_idx: int, k_blocks: int, top_k: int
) -> None:
    """Verify high top-512 recall on continuous Gaussian inputs and exact ties on long INT8 rows."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9001 + seq_q + h_idx + k_blocks)
    d_idx = 256

    q = torch.randn((1, seq_q, h_idx, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
    k_fp = torch.randn((1, k_blocks, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
    k_f = k_fp.float()
    k_scales = k_f.abs().amax(dim=-1) / 127.0
    inv = torch.where(k_scales > 0.0, 1.0 / k_scales, torch.zeros_like(k_scales))
    k_s = k_f * inv.unsqueeze(-1)
    k_i8 = k_s.round().clamp(-127.0, 127.0).to(torch.int8)
    q_off = k_blocks * 4 - seq_q

    with torch.inference_mode():
        got_ids, got_cnt = sparse_indexer_topk(
            q, k_i8, top_k, block_tokens=4, is_causal=True, query_offset=q_off, key_scales=k_scales
        )
        bf_ids, bf_cnt = sparse_indexer_topk(
            q, k_fp, top_k, block_tokens=4, is_causal=True, query_offset=q_off
        )
        z_ids, z_cnt = sparse_indexer_topk(
            q,
            torch.zeros((1, k_blocks, d_idx), dtype=torch.int8, device=dev),
            top_k,
            block_tokens=4,
            is_causal=True,
            query_offset=q_off,
            key_scales=torch.zeros((1, k_blocks), dtype=torch.float32, device=dev),
        )

    assert torch.equal(got_cnt, bf_cnt)
    for qi in range(seq_q):
        row = got_ids[0, qi].tolist()
        assert row == sorted(set(row))
        assert row[0] >= 0
        assert row[-1] < k_blocks
        overlap = len(set(row) & set(bf_ids[0, qi].tolist())) / top_k
        assert overlap >= 0.96, f"INT8 top-{top_k} recall too low at q={qi}: {overlap:.4f}"

    expected_ties = (
        torch.arange(top_k, dtype=torch.int32, device=dev).view(1, 1, top_k).expand(1, seq_q, top_k)
    )
    assert torch.equal(z_cnt, torch.full((1, seq_q), top_k, dtype=torch.int32, device=dev))
    assert torch.equal(z_ids, expected_ties)


def _assert_int8_blocks_close(
    actual: SparseIndexerKeyCache,
    expected: SparseIndexerKeyCache,
    n: int,
    *,
    exact: bool = False,
) -> None:
    assert actual.key_scales is not None
    assert expected.key_scales is not None
    torch.testing.assert_close(
        actual.key_scales[:, :n], expected.key_scales[:, :n], atol=1e-5, rtol=1e-4
    )
    if exact:
        assert torch.equal(actual.pooled_keys[:, :n], expected.pooled_keys[:, :n])
    else:
        diff = (
            actual.pooled_keys[:, :n].to(torch.int32) - expected.pooled_keys[:, :n].to(torch.int32)
        ).abs()
        assert int(diff.max().item()) <= 1


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("block_tokens", "rope_dim", "tail_dtype"),
    [
        pytest.param(4, 256, torch.bfloat16, id="int8-qwen4-full-rope-bf16"),
        pytest.param(4, 64, torch.float16, id="int8-qwen4-partial-rope-fp16"),
        pytest.param(1, None, torch.float32, id="int8-dsa-no-rope-fp32"),
    ],
)
def test_int8_key_compression_parity_and_mtp_rollback(
    block_tokens: int, rope_dim: int | None, tail_dtype: torch.dtype
) -> None:
    """Verify fused INT8 update_sparse_indexer_keys_ matches reference across prefill/decode/MTP."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(4242 + block_tokens + (rope_dim or 0))
    batch, seq_len, d_idx, max_blocks = 2, 35, 256, 24

    def _new_cache() -> SparseIndexerKeyCache:
        return SparseIndexerKeyCache.empty(
            batch,
            max_blocks,
            d_idx,
            block_tokens=block_tokens,
            tail_ring_size=16 if block_tokens > 1 else None,
            rope_dim=rope_dim,
            dtype=torch.int8,
            tail_dtype=tail_dtype,
            device=dev,
        )

    def _rand_rope(length: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if rope_dim is None:
            return None, None
        return (
            torch.randn((batch, length, rope_dim), device=dev, dtype=tail_dtype, generator=gen),
            torch.randn((batch, length, rope_dim), device=dev, dtype=tail_dtype, generator=gen),
        )

    raw = torch.randn((batch, seq_len, d_idx), device=dev, dtype=tail_dtype, generator=gen)
    raw[0, 4:8] = 0.0  # Exercise exact all-zero block quantization (scale == 0.0)
    cos, sin = _rand_rope(seq_len)
    norm_w = torch.randn((d_idx,), device=dev, dtype=tail_dtype, generator=gen)

    cache_gpu, cache_ref, cache_inc = _new_cache(), _new_cache(), _new_cache()
    with torch.inference_mode():
        nb_gpu = update_sparse_indexer_keys_(
            raw, cache_gpu, start_pos=0, cos=cos, sin=sin, norm=Norm.rms(norm_w)
        )
        nb_ref = update_sparse_indexer_keys_reference_(
            raw, cache_ref, start_pos=0, cos=cos, sin=sin, norm=Norm.rms(norm_w)
        )
        for t in range(seq_len):
            update_sparse_indexer_keys_(
                raw[:, t : t + 1],
                cache_inc,
                start_pos=t,
                cos=None if cos is None else cos[:, t : t + 1],
                sin=None if sin is None else sin[:, t : t + 1],
                norm=Norm.rms(norm_w),
            )

    assert torch.equal(nb_gpu, nb_ref)
    n_blk = int(nb_gpu[0].item())
    _assert_int8_blocks_close(cache_gpu, cache_ref, n_blk)
    _assert_int8_blocks_close(cache_inc, cache_gpu, n_blk, exact=True)

    # Speculative verify + end-to-end scoring + partial acceptance rollback on next verify step
    spec_raw = torch.randn((batch, 4, d_idx), device=dev, dtype=tail_dtype, generator=gen)
    spec_cos, spec_sin = _rand_rope(4)
    pos = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
    assert cache_inc.key_scales is not None
    saved_k = cache_inc.pooled_keys[:, :n_blk].clone()
    saved_s = cache_inc.key_scales[:, :n_blk].clone()
    with torch.inference_mode():
        nb_spec = update_sparse_indexer_keys_(
            spec_raw, cache_inc, start_pos=pos, cos=spec_cos, sin=spec_sin, norm=Norm.rms(norm_w)
        )
        assert torch.equal(cache_inc.pooled_keys[:, :n_blk], saved_k)
        assert torch.equal(cache_inc.key_scales[:, :n_blk], saved_s)

        q_spec = torch.randn((batch, 4, 4, d_idx), device=dev, dtype=tail_dtype, generator=gen)
        ids_s, cnt_s = sparse_indexer_topk(
            q_spec,
            cache_inc.pooled_keys,
            4,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=pos,
            num_key_blocks=nb_spec,
            key_scales=cache_inc.key_scales,
        )
        assert ids_s.shape == (batch, 4, 4)
        assert (cnt_s >= 1).all()

        # Accept [2, 1] tokens and advance pos — next step overwrites rejected tail/blocks cleanly.
        pos = pos + torch.tensor([2, 1], dtype=torch.int32, device=dev)
        next_raw = torch.randn((batch, 5, d_idx), device=dev, dtype=tail_dtype, generator=gen)
        next_cos, next_sin = _rand_rope(5)
        nb_next = update_sparse_indexer_keys_(
            next_raw, cache_inc, start_pos=pos, cos=next_cos, sin=next_sin, norm=Norm.rms(norm_w)
        )

    assert torch.equal(nb_next, ((pos + 5) // block_tokens).clamp(max=max_blocks))
    for b, acc in enumerate((2, 1)):
        full_k = torch.cat((raw[b : b + 1], spec_raw[b : b + 1, :acc], next_raw[b : b + 1]), dim=1)
        full_c = (
            None
            if cos is None or spec_cos is None or next_cos is None
            else torch.cat((cos[b : b + 1], spec_cos[b : b + 1, :acc], next_cos[b : b + 1]), dim=1)
        )
        full_s = (
            None
            if sin is None or spec_sin is None or next_sin is None
            else torch.cat((sin[b : b + 1], spec_sin[b : b + 1, :acc], next_sin[b : b + 1]), dim=1)
        )
        ref_c = SparseIndexerKeyCache.empty(
            1,
            max_blocks,
            d_idx,
            block_tokens=block_tokens,
            rope_dim=rope_dim,
            dtype=torch.int8,
            tail_dtype=tail_dtype,
            device=dev,
        )
        nb_b = update_sparse_indexer_keys_reference_(
            full_k, ref_c, start_pos=0, cos=full_c, sin=full_s, norm=Norm.rms(norm_w)
        )
        cnt = int(nb_b.item())
        assert cnt == int(nb_next[b].item())
        _assert_int8_blocks_close(cache_inc.slice(b, b + 1), ref_c, cnt)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_int8_opcheck_and_compile() -> None:
    """Verify opcheck and torch.compile(fullgraph=True, dynamic=True) for INT8 keys."""
    dev = torch.device("cuda:0")
    q = torch.randn((2, 5, 4, 128), device=dev, dtype=torch.bfloat16)
    k = torch.randint(-127, 128, (2, 40, 128), device=dev, dtype=torch.int8)
    k_scales = torch.rand((2, 40), device=dev, dtype=torch.float32) + 0.01
    w = torch.randn((2, 5, 4), device=dev, dtype=torch.float32)
    q_off = torch.tensor([10, 80], dtype=torch.int32, device=dev)
    nkb = torch.tensor([12, 36], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        torch.library.opcheck(
            torch.ops.piper_kernels.sparse_indexer_topk.default,
            (q, k, 8, w, 4, None, True, 32, -1, q_off, 0, nkb, True, k_scales),
            test_utils=_OPCHECK_UTILS,
        )

    counter = CompileCounterWithBackend("eager")
    fn = torch.compile(
        lambda q_, k_, ks_, qo_, nkb_: sparse_indexer_topk(
            q_,
            k_,
            16,
            block_tokens=4,
            is_causal=True,
            query_offset=qo_,
            num_key_blocks=nkb_,
            return_open_tail=True,
            key_scales=ks_,
        ),
        fullgraph=True,
        dynamic=True,
        backend=counter,
    )
    k_c = torch.randint(-127, 128, (1, 128, 128), device=dev, dtype=torch.int8)
    ks_c = torch.rand((1, 128), device=dev, dtype=torch.float32) + 0.01
    qo_c = torch.tensor([300], dtype=torch.int32, device=dev)
    nkb_c = torch.tensor([100], dtype=torch.int32, device=dev)
    with torch.inference_mode():
        for seq_q in (4, 7):
            qi = torch.randn((1, seq_q, 4, 128), device=dev, dtype=torch.bfloat16)
            torch._dynamo.mark_dynamic(qi, 1)
            out_c = fn(qi, k_c, ks_c, qo_c, nkb_c)
            ref_e = sparse_indexer_topk(
                qi,
                k_c,
                16,
                block_tokens=4,
                is_causal=True,
                query_offset=qo_c,
                num_key_blocks=nkb_c,
                return_open_tail=True,
                key_scales=ks_c,
            )
            for a, b in zip(out_c, ref_e, strict=True):
                assert torch.equal(a, b)
    assert counter.frame_count == 1


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_int8_cuda_graph_replay() -> None:
    """Verify repeated CUDA/HIP Graph replay for INT8 cache updates and parallel-hist decode."""
    dev = torch.device("cuda:0")
    norm_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    g_cache = SparseIndexerKeyCache.empty(
        1, 32768, 128, block_tokens=4, tail_ring_size=16, rope_dim=64, dtype=torch.int8, device=dev
    )
    assert g_cache.key_scales is not None
    g_cache.pooled_keys[:, :32760].random_(-127, 128)
    g_cache.key_scales[:, :32760].uniform_(0.01, 0.5)

    g_raw = torch.randn((1, 1, 128), device=dev, dtype=torch.bfloat16)
    g_cos = torch.randn((1, 1, 64), device=dev, dtype=torch.bfloat16)
    g_sin = torch.randn((1, 1, 64), device=dev, dtype=torch.bfloat16)
    g_q = torch.randn((1, 1, 4, 128), device=dev, dtype=torch.bfloat16)
    g_pos = torch.tensor([32760 * 4], dtype=torch.int32, device=dev)
    g_ids = torch.empty((1, 1, 512), dtype=torch.int32, device=dev)
    g_cnt = torch.empty((1, 1), dtype=torch.int32, device=dev)

    with torch.inference_mode():
        nb_w = update_sparse_indexer_keys_(
            g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=Norm.rms(norm_w)
        )
        ids_w, cnt_w = sparse_indexer_topk(
            g_q,
            g_cache.pooled_keys,
            512,
            block_tokens=4,
            query_offset=g_pos,
            num_key_blocks=nb_w,
            key_scales=g_cache.key_scales,
        )
        g_ids.copy_(ids_w)
        g_cnt.copy_(cnt_w)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            nb_g = update_sparse_indexer_keys_(
                g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=Norm.rms(norm_w)
            )
            ids_g, cnt_g = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                512,
                block_tokens=4,
                query_offset=g_pos,
                num_key_blocks=nb_g,
                key_scales=g_cache.key_scales,
            )
            g_ids.copy_(ids_g)
            g_cnt.copy_(cnt_g)
            g_pos.add_(1)

        g_pos.fill_(32760 * 4)
        for step in range(5):
            g_raw.normal_()
            g_cos.normal_()
            g_sin.normal_()
            g_q.normal_()
            graph.replay()
            torch.cuda.synchronize()
            assert int(g_pos.item()) == 32760 * 4 + step + 1
            eager_ids, eager_cnt = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                512,
                block_tokens=4,
                query_offset=g_pos - 1,
                num_key_blocks=g_pos // 4,
                key_scales=g_cache.key_scales,
            )
            assert torch.equal(g_ids, eager_ids)
            assert torch.equal(g_cnt, eager_cnt)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_fused_score_hist_decode_and_mtp_parity() -> None:
    """Verify fused INT8 decode score+inline-Q+hist & MTP parallel parity and edges."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9101)

    # Exact-integer INT8 decode (Q=1 fused score+hist) & MTP (Q>1 parallel) across
    # Qwen4 (H=4), non-pow2 (H=5, D=96), short-row skip, and DSA (H=64).
    for batch, seq_q, h_idx, d_idx, k_blocks, top_k, block_tokens, use_w, win_l, force_short in [
        (1, 1, 4, 128, 8192, 512, 4, False, None, False),
        (1, 1, 4, 128, 8192, 512, 4, False, None, True),
        (1, 1, 5, 96, 8192, 128, 4, True, 4096, False),
        (1, 1, 64, 128, 16384, 2048, 1, True, None, False),
        (1, 4, 4, 128, 16384, 512, 4, False, 16384, False),
        (2, 2, 5, 96, 8192, 128, 4, True, 4096, False),
    ]:
        # Integer entries in [-127, 127] with max == 127 ensure exact symmetric INT8 quantization.
        q_int = torch.randint(-64, 65, (batch, seq_q, h_idx, d_idx), device=dev, generator=gen)
        q_int[..., 0] = 127
        q_f = q_int.to(torch.float32)
        q_bf = q_int.to(torch.bfloat16)
        k_i8 = torch.randint(-64, 65, (batch, k_blocks, d_idx), device=dev, generator=gen).to(
            torch.int8
        )
        k_sc = torch.ones((batch, k_blocks), device=dev, dtype=torch.float32)
        w = (
            torch.randint(-3, 4, (batch, seq_q, h_idx), device=dev, generator=gen).to(torch.float32)
            if use_w
            else None
        )
        # Exercise short-row skip (<= top_k) and long-row fused/parallel paths.
        if force_short:
            nkb = torch.tensor([top_k // 2], dtype=torch.int32, device=dev)
        elif batch == 2:
            nkb = torch.tensor([top_k // 2, k_blocks - 7], dtype=torch.int32, device=dev)
        else:
            nkb = torch.tensor([k_blocks - 3], dtype=torch.int32, device=dev)
        q_off = torch.full((batch,), k_blocks * block_tokens - seq_q, dtype=torch.int32, device=dev)

        with torch.inference_mode():
            got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
                q_bf,
                k_i8,
                top_k,
                head_weights=w,
                block_tokens=block_tokens,
                scale=1.0,
                is_causal=True,
                window_left=win_l,
                query_offset=q_off,
                num_key_blocks=nkb,
                return_open_tail=True,
                key_scales=k_sc,
            )
        ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
            q_f,
            k_i8.to(torch.float32),
            top_k,
            head_weights=w,
            block_tokens=block_tokens,
            scale=1.0,
            is_causal=True,
            window_left=win_l,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )
        assert torch.equal(got_cnt, ref_cnt)
        assert torch.equal(got_ts, ref_ts)
        assert torch.equal(got_tl, ref_tl)
        assert torch.equal(got_ids, ref_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_inreg_finalize_float_and_tie_edges() -> None:
    """Verify in-register Stage 3 finalize on float MTP, exact-boundary, and tie-break edges."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9102)

    # 1. BF16 & FP16 parallel radix path at KV=64K (k_blocks=16384) with sliding window & tail.
    for dt in (torch.bfloat16, torch.float16):
        q_fp = torch.randn((1, 4, 4, 128), device=dev, dtype=dt, generator=gen)
        k_fp = torch.randn((1, 16384, 128), device=dev, dtype=dt, generator=gen)
        q_off_s = 16384 * 4 - 4
        with torch.inference_mode():
            g_ids, g_cnt, g_ts, g_tl = sparse_indexer_topk(
                q_fp,
                k_fp,
                512,
                block_tokens=4,
                is_causal=True,
                window_left=32768,
                query_offset=q_off_s,
                return_open_tail=True,
            )
        r_ids, r_cnt, r_ts, r_tl = sparse_indexer_topk_reference(
            q_fp,
            k_fp,
            512,
            block_tokens=4,
            is_causal=True,
            window_left=32768,
            query_offset=q_off_s,
            return_open_tail=True,
        )
        assert torch.equal(g_ts, r_ts)
        assert torch.equal(g_tl, r_tl)
        _assert_topk_close(g_ids, g_cnt, r_ids, r_cnt, query=q_fp, key=k_fp, tol=2e-2)

    # 2. Exact tie-breaking inside fused score+hist + in-register finalize (exact boundary & ties).
    k_blocks = 16384
    top_k = 512
    q_tie = torch.ones((1, 1, 4, 128), device=dev, dtype=torch.bfloat16)
    k_sc_1 = torch.ones((1, k_blocks), device=dev, dtype=torch.float32)

    # Exact boundary (n_cands == top_k): top_k blocks at +127, rest at -127 (score 0).
    k_exact = torch.full((1, k_blocks, 128), -127, device=dev, dtype=torch.int8)
    chosen = torch.arange(5, 5 + top_k * 17, 17, device=dev)
    k_exact[0, chosen] = 127
    with torch.inference_mode():
        e_ids, e_cnt = sparse_indexer_topk(
            q_tie, k_exact, top_k, is_causal=False, scale=1.0, key_scales=k_sc_1
        )
    assert torch.equal(e_cnt, torch.tensor([[top_k]], dtype=torch.int32, device=dev))
    assert torch.equal(e_ids[0, 0], chosen.to(torch.int32))

    # Moderate ties (1000 tied blocks <= REG_CAP -> exercises _inreg_select_id_tiebreak).
    k_mod = torch.full((1, k_blocks, 128), -127, device=dev, dtype=torch.int8)
    k_mod[0, 11 : 11 + 1000 * 13 : 13] = 40
    k_mod[0, [100, 5000, 15000]] = 120
    with torch.inference_mode():
        m_ids, m_cnt = sparse_indexer_topk(
            q_tie, k_mod, top_k, is_causal=False, scale=1.0, key_scales=k_sc_1
        )
    rm_ids, rm_cnt = sparse_indexer_topk_reference(
        q_tie.to(torch.float32), k_mod.to(torch.float32), top_k, is_causal=False, scale=1.0
    )
    assert torch.equal(m_cnt, rm_cnt)
    assert torch.equal(m_ids, rm_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_int8_qsubs_k_reuse_parity() -> None:
    """Verify exact INT8 parity for Q_SUBS > 1 K-reuse tiles (DSA H=64 & Qwen4 H=4)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9202)

    for batch, seq_q, h_idx, k_blocks, top_k, block_tokens, win_l, use_w in [
        # DSA H=64, Q=36 -> Q_SUBS=16 (2 full groups + partial 4-row tail), mixed diagonal/short
        (2, 36, 64, 512, 16, 1, 256, True),
        # Qwen4 H=4, Q=40 -> Q_SUBS=2 (1 full 32-row group + partial 8-row tail), causal + window
        (2, 40, 4, 512, 32, 4, 128, False),
    ]:
        q_int = torch.randint(-64, 65, (batch, seq_q, h_idx, 128), device=dev, generator=gen)
        q_int[..., 0] = 127
        q_f = q_int.to(torch.float32)
        q_bf = q_int.to(torch.bfloat16)
        k_i8 = torch.randint(-64, 65, (batch, k_blocks, 128), device=dev, generator=gen).to(
            torch.int8
        )
        k_sc = torch.ones((batch, k_blocks), device=dev, dtype=torch.float32)
        w = (
            torch.randint(-3, 4, (batch, seq_q, h_idx), device=dev, generator=gen).to(torch.float32)
            if use_w
            else None
        )
        # b=0 starts near 0 (exercises visible <= top_k & partial causal diagonal inside Q_SUBS);
        # b=1 sits deep inside context (exercises all_in_window=True fast path).
        q_off = torch.tensor([0, k_blocks * block_tokens - seq_q], dtype=torch.int32, device=dev)
        nkb = torch.tensor([k_blocks - 10, k_blocks], dtype=torch.int32, device=dev)

        with torch.inference_mode():
            got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
                q_bf,
                k_i8,
                top_k,
                head_weights=w,
                block_tokens=block_tokens,
                scale=1.0,
                is_causal=True,
                window_left=win_l,
                query_offset=q_off,
                num_key_blocks=nkb,
                return_open_tail=True,
                key_scales=k_sc,
            )
        ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
            q_f,
            k_i8.to(torch.float32),
            top_k,
            head_weights=w,
            block_tokens=block_tokens,
            scale=1.0,
            is_causal=True,
            window_left=win_l,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )
        assert torch.equal(got_cnt, ref_cnt)
        assert torch.equal(got_ts, ref_ts)
        assert torch.equal(got_tl, ref_tl)
        assert torch.equal(got_ids, ref_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_2pass_1cta_all_branches_determinism() -> None:
    """Verify exact determinism across every branch of 2-pass 1-CTA radix selection.

    Uses ``seq_q=200`` (>= 170 SMs on RTX 5090) and ``k_blocks=8192`` so NVIDIA and AMD
    schedules both select the 2-pass 1-CTA path with ``cand_cap=4096`` and ``REG_CAP=2048``.
    """
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9303)
    seq_q, k_blocks, top_k = 200, 8192, 256

    # Build a shared key matrix whose per-row dot products exercise all 5 1-CTA branches:
    # We use Q[:, r, :, :] crafted per row against K = [8192, 128] float32.
    k = torch.zeros((1, k_blocks, 128), device=dev, dtype=torch.float32)
    # Dim 0: random distinct positive scores
    k[0, :, 0] = torch.rand((k_blocks,), device=dev, generator=gen) * 10.0 + 0.1
    # Dim 1: exact boundary (exactly top_k blocks = 100.0, rest = 0.0)
    exact_idx = torch.arange(7, 7 + top_k * 29, 29, device=dev)
    k[0, exact_idx, 1] = 100.0
    # Dim 2: exact all-zero ties (only 5 spikes > 0, rest == 0.0 -> exact_zero fast exit)
    k[0, [50, 999, 4096, 7000, 8191], 2] = 50.0
    # Dim 3: moderate ties inside REG_CAP=2048 (800 blocks tied at 5.0, 20 spikes at 20.0)
    k[0, 13 : 13 + 800 * 9 : 9, 3] = 5.0
    k[0, 100 : 100 + 20 * 300 : 300, 3] = 20.0
    # Dim 4: multi-tile compacted ties (2500 blocks tied at 5.0 -> REG_CAP < n_cands <= cand_cap)
    k[0, 5 : 5 + 2500 * 3 : 3, 4] = 5.0
    k[0, [2, 1000, 6000], 4] = 20.0
    # Dim 5: massive positive non-zero ties (6000 blocks tied at 5.0 -> n_cands > cand_cap overflow)
    k[0, 100:6100, 5] = 5.0
    k[0, [10, 4000, 7900], 5] = 20.0

    q = torch.zeros((1, seq_q, 4, 128), device=dev, dtype=torch.float32)
    for r in range(seq_q):
        dim_sel = r % 6
        q[0, r, 0, dim_sel] = 1.0

    with torch.inference_mode():
        got_ids, got_cnt = sparse_indexer_topk(
            q, k, top_k, is_causal=False, scale=1.0, window_left=None
        )
    # Check all 6 distinct branch archetypes against exact reference.
    for r in range(6):
        ref_ids, ref_cnt = sparse_indexer_topk_reference(
            q[:, r : r + 1], k, top_k, is_causal=False, scale=1.0, window_left=None
        )
        assert torch.equal(got_cnt[:, r : r + 1], ref_cnt), f"branch {r} count mismatch"
        assert torch.equal(got_ids[:, r : r + 1], ref_ids), f"branch {r} ids mismatch"

    # Also test sliding window (b_start > 0) with ties at the window boundary in 1-CTA mode.
    with torch.inference_mode():
        w_ids, w_cnt, w_ts, w_tl = sparse_indexer_topk(
            q,
            k,
            top_k,
            block_tokens=1,
            scale=1.0,
            is_causal=True,
            window_left=4096,
            query_offset=k_blocks - seq_q,
            return_open_tail=True,
        )
    for r in (0, 1, 2, 3, 4, 5, seq_q - 1):
        ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
            q[:, r : r + 1],
            k,
            top_k,
            block_tokens=1,
            scale=1.0,
            is_causal=True,
            window_left=4096,
            query_offset=k_blocks - seq_q + r,
            return_open_tail=True,
        )
        assert torch.equal(w_cnt[:, r : r + 1], ref_cnt)
        assert torch.equal(w_ts[:, r : r + 1], ref_ts)
        assert torch.equal(w_tl[:, r : r + 1], ref_tl)
        assert torch.equal(w_ids[:, r : r + 1], ref_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_d256_short_medium_long_and_batched_decode_parity() -> None:
    """Verify exact INT8 parity across D>128 (D=192/256), single-tile 8-bit, and batched M=1."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9404)

    for batch, seq_q, h_idx, d_idx, k_blocks, top_k, block_tokens, use_w, win_l in [
        # Short single-tile 8-bit (K<=4096) with D=256 and non-pow2 D=192 + signed weights + window
        (1, 1, 4, 256, 1024, 512, 4, False, None),
        (1, 1, 16, 256, 2048, 512, 4, True, 4096),
        (2, 1, 6, 192, 4096, 512, 4, True, 8192),
        # Medium parallel (32K & 64K, batched B=4 M=1, exact & non-pow2 D>128)
        (1, 1, 4, 256, 8192, 512, 4, False, None),
        (4, 1, 16, 256, 16384, 512, 4, True, 32768),
        (2, 1, 5, 192, 16384, 256, 4, True, None),
        # Long 3-kernel parallel D=256 (128K context, H=4 and H=16, batched M=1)
        (2, 1, 16, 256, 32768, 512, 4, False, 65536),
    ]:
        q_int = torch.randint(-64, 65, (batch, seq_q, h_idx, d_idx), device=dev, generator=gen)
        q_int[..., 0] = 127
        q_f = q_int.to(torch.float32)
        q_bf = q_int.to(torch.bfloat16)
        k_i8 = torch.randint(-64, 65, (batch, k_blocks, d_idx), device=dev, generator=gen).to(
            torch.int8
        )
        k_sc = torch.ones((batch, k_blocks), device=dev, dtype=torch.float32)
        w = (
            torch.randint(-3, 4, (batch, seq_q, h_idx), device=dev, generator=gen).to(torch.float32)
            if use_w
            else None
        )
        # Mix a short row (visible <= top_k) with full rows whenever batch > 1.
        if batch >= 2:
            nkb_vals = [top_k // 2] + [k_blocks - 3 - b for b in range(1, batch)]
            nkb = torch.tensor(nkb_vals, dtype=torch.int32, device=dev)
        else:
            nkb = torch.tensor([k_blocks - 3], dtype=torch.int32, device=dev)
        q_off = torch.full((batch,), k_blocks * block_tokens - seq_q, dtype=torch.int32, device=dev)

        with torch.inference_mode():
            got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
                q_bf,
                k_i8,
                top_k,
                head_weights=w,
                block_tokens=block_tokens,
                scale=1.0,
                is_causal=True,
                window_left=win_l,
                query_offset=q_off,
                num_key_blocks=nkb,
                return_open_tail=True,
                key_scales=k_sc,
            )
        ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
            q_f,
            k_i8.to(torch.float32),
            top_k,
            head_weights=w,
            block_tokens=block_tokens,
            scale=1.0,
            is_causal=True,
            window_left=win_l,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )
        assert torch.equal(got_cnt, ref_cnt)
        assert torch.equal(got_ts, ref_ts)
        assert torch.equal(got_tl, ref_tl)
        assert torch.equal(got_ids, ref_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("k_blocks", [4096, 8192, 16384])
def test_sparse_indexer_topk_d256_tie_determinism_and_graph_replay(k_blocks: int) -> None:
    """Verify exact tie determinism and CUDA/HIP Graph replay at K=4096/8192 (8-bit) and K=16384."""
    dev = torch.device("cuda:0")
    top_k = 512
    q_tie = torch.ones((1, 1, 4, 256), device=dev, dtype=torch.bfloat16)
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=torch.float32)

    # 1. All-zero ties + sparse spikes.
    k_zero = torch.full((1, k_blocks, 256), -127, device=dev, dtype=torch.int8)
    k_zero[0, [17, 1024, k_blocks - 9]] = 127
    # 2. Exact boundary (exactly top_k blocks high, rest zero).
    k_exact = torch.full((1, k_blocks, 256), -127, device=dev, dtype=torch.int8)
    step = k_blocks // (top_k + 4)
    chosen = torch.arange(3, 3 + top_k * step, step, device=dev)
    k_exact[0, chosen] = 127
    # 3. Massive positive non-zero ties (exceeds cand_cap at K=16384, exercises 8-bit ties at 4096).
    k_mass = torch.full((1, k_blocks, 256), 40, device=dev, dtype=torch.int8)
    k_mass[0, [5, 700, k_blocks - 11]] = 120

    for k_case in (k_zero, k_exact, k_mass):
        with torch.inference_mode():
            g_ids, g_cnt = sparse_indexer_topk(
                q_tie, k_case, top_k, is_causal=False, scale=1.0, key_scales=k_sc
            )
        r_ids, r_cnt = sparse_indexer_topk_reference(
            q_tie.to(torch.float32), k_case.to(torch.float32), top_k, is_causal=False, scale=1.0
        )
        assert torch.equal(g_cnt, r_cnt)
        assert torch.equal(g_ids, r_ids)

    # 4. Graph replay across changing queries on the D=256 fused short/medium decode paths.
    gen = torch.Generator(device=dev).manual_seed(9505 + k_blocks)
    g_q = torch.randn((1, 1, 4, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    g_k = torch.randint(-127, 128, (1, k_blocks, 256), device=dev, dtype=torch.int8, generator=gen)
    g_ks = torch.rand((1, k_blocks), device=dev, dtype=torch.float32, generator=gen) + 0.01
    g_ids_buf = torch.empty((1, 1, top_k), dtype=torch.int32, device=dev)
    g_cnt_buf = torch.empty((1, 1), dtype=torch.int32, device=dev)
    q_off = k_blocks * 4 - 1

    with torch.inference_mode():
        w_ids, w_cnt = sparse_indexer_topk(
            g_q, g_k, top_k, block_tokens=4, is_causal=True, query_offset=q_off, key_scales=g_ks
        )
        g_ids_buf.copy_(w_ids)
        g_cnt_buf.copy_(w_cnt)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            c_ids, c_cnt = sparse_indexer_topk(
                g_q, g_k, top_k, block_tokens=4, is_causal=True, query_offset=q_off, key_scales=g_ks
            )
            g_ids_buf.copy_(c_ids)
            g_cnt_buf.copy_(c_cnt)

        for _ in range(4):
            g_q.normal_(generator=gen)
            graph.replay()
            torch.cuda.synchronize()
            e_ids, e_cnt = sparse_indexer_topk(
                g_q, g_k, top_k, block_tokens=4, is_causal=True, query_offset=q_off, key_scales=g_ks
            )
            assert torch.equal(g_ids_buf, e_ids)
            assert torch.equal(g_cnt_buf, e_cnt)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_preserves_counts_at_26bit_boundary() -> None:
    """Verify radix histogram selection preserves full int32 counts at K_blocks = 2**26."""
    dev = torch.device("cuda:0")
    k_blocks = 1 << 26
    top_k = 512
    q = torch.ones((1, 1, 1, 1), dtype=torch.bfloat16, device=dev)
    k = torch.ones((1, k_blocks, 1), dtype=torch.int8, device=dev)
    k_sc = torch.ones((1, k_blocks), dtype=torch.float32, device=dev)

    with torch.inference_mode():
        # Uniform positive scores: single winning bin has count == 2**26 (overflows 26-bit packing).
        ids, cnt = sparse_indexer_topk(q, k, top_k, is_causal=False, scale=1.0, key_scales=k_sc)
        expected = torch.arange(top_k, dtype=torch.int32, device=dev).view(1, 1, top_k)
        assert int(cnt.item()) == top_k
        assert torch.equal(ids, expected)

        # 100 strict winners at the end + (2**26 - 100) ties at the start (overflow + ties).
        k_sc[0, k_blocks - 100 :] = 2.0
        ids2, cnt2 = sparse_indexer_topk(q, k, top_k, is_causal=False, scale=1.0, key_scales=k_sc)
        expected2 = torch.cat(
            [
                torch.arange(top_k - 100, dtype=torch.int32, device=dev),
                torch.arange(k_blocks - 100, k_blocks, dtype=torch.int32, device=dev),
            ]
        ).view(1, 1, top_k)
        assert int(cnt2.item()) == top_k
        assert torch.equal(ids2, expected2)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_dsa_11bit_pdl_and_graph_replay() -> None:
    """Verify exact parity and CUDA/HIP Graph replay on the 11-bit DSA top_k=2048 PDL path."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9606)

    k_blocks, top_k = 16384, 2048
    q_int = torch.randint(-64, 65, (1, 1, 64, 128), device=dev, generator=gen)
    q_int[..., 0] = 127
    k_i8 = torch.randint(-64, 65, (1, k_blocks, 128), device=dev, generator=gen).to(torch.int8)
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=torch.float32)
    w_dsa = torch.rand((1, 1, 64), device=dev, dtype=torch.float32, generator=gen) + 0.1

    with torch.inference_mode():
        got_ids, got_cnt = sparse_indexer_topk(
            q_int.to(torch.bfloat16),
            k_i8,
            top_k,
            head_weights=w_dsa,
            block_tokens=1,
            scale=1.0,
            is_causal=True,
            query_offset=k_blocks - 1,
            key_scales=k_sc,
        )
    ref_ids, ref_cnt = sparse_indexer_topk_reference(
        q_int.to(torch.float32),
        k_i8.to(torch.float32),
        top_k,
        head_weights=w_dsa,
        block_tokens=1,
        scale=1.0,
        is_causal=True,
        query_offset=k_blocks - 1,
    )
    assert torch.equal(got_cnt, ref_cnt)
    assert torch.equal(got_ids, ref_ids)

    ids_buf = torch.empty((1, 1, top_k), dtype=torch.int32, device=dev)
    cnt_buf = torch.empty((1, 1), dtype=torch.int32, device=dev)
    g_q = torch.randn((1, 1, 64, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    with torch.inference_mode():
        w_ids, w_cnt = sparse_indexer_topk(
            g_q,
            k_i8,
            top_k,
            head_weights=w_dsa,
            block_tokens=1,
            is_causal=True,
            query_offset=k_blocks - 1,
            key_scales=k_sc,
        )
        ids_buf.copy_(w_ids)
        cnt_buf.copy_(w_cnt)
        torch.cuda.synchronize()

        dsa_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(dsa_graph):
            c_ids, c_cnt = sparse_indexer_topk(
                g_q,
                k_i8,
                top_k,
                head_weights=w_dsa,
                block_tokens=1,
                is_causal=True,
                query_offset=k_blocks - 1,
                key_scales=k_sc,
            )
            ids_buf.copy_(c_ids)
            cnt_buf.copy_(c_cnt)

        for _ in range(3):
            g_q.normal_(generator=gen)
            dsa_graph.replay()
            torch.cuda.synchronize()
            e_ids, e_cnt = sparse_indexer_topk(
                g_q,
                k_i8,
                top_k,
                head_weights=w_dsa,
                block_tokens=1,
                is_causal=True,
                query_offset=k_blocks - 1,
                key_scales=k_sc,
            )
            assert torch.equal(ids_buf, e_ids)
            assert torch.equal(cnt_buf, e_cnt)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_mtp_m4_pdl_parity() -> None:
    """Verify exact parity on non-fused MTP M=4 PDL chains (INT8 & BF16, K=8192 & 16384)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9607)
    top_k = 512

    for k_blocks in (8192, 16384):
        qm_int = torch.randint(-64, 65, (1, 4, 4, 256), device=dev, generator=gen)
        qm_int[..., 0] = 127
        km_i8 = torch.randint(-64, 65, (1, k_blocks, 256), device=dev, generator=gen).to(torch.int8)
        km_sc = torch.ones((1, k_blocks), device=dev, dtype=torch.float32)
        wm = torch.rand((1, 4, 4), device=dev, dtype=torch.float32, generator=gen) + 0.1
        q_off = k_blocks * 4 - 4

        with torch.inference_mode():
            m_ids, m_cnt = sparse_indexer_topk(
                qm_int.to(torch.bfloat16),
                km_i8,
                top_k,
                head_weights=wm,
                block_tokens=4,
                scale=1.0,
                is_causal=True,
                query_offset=q_off,
                key_scales=km_sc,
            )
        rm_ids, rm_cnt = sparse_indexer_topk_reference(
            qm_int.to(torch.float32),
            km_i8.to(torch.float32),
            top_k,
            head_weights=wm,
            block_tokens=4,
            scale=1.0,
            is_causal=True,
            query_offset=q_off,
        )
        assert torch.equal(m_cnt, rm_cnt)
        assert torch.equal(m_ids, rm_ids)

    # Exercise BF16 key non-fused parallel PDL path at K_blocks=16384.
    k_blocks_bf = 16384
    q_bf = torch.randn((1, 4, 4, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    k_bf = torch.randn((1, k_blocks_bf, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    w_bf = torch.rand((1, 4, 4), device=dev, dtype=torch.float32, generator=gen) + 0.1
    q_off_bf = k_blocks_bf * 4 - 4
    with torch.inference_mode():
        b_ids, b_cnt = sparse_indexer_topk(
            q_bf,
            k_bf,
            top_k,
            head_weights=w_bf,
            block_tokens=4,
            is_causal=True,
            query_offset=q_off_bf,
        )
    rb_ids, rb_cnt = sparse_indexer_topk_reference(
        q_bf, k_bf, top_k, head_weights=w_bf, block_tokens=4, is_causal=True, query_offset=q_off_bf
    )
    _assert_topk_close(
        b_ids, b_cnt, rb_ids, rb_cnt, query=q_bf, key=k_bf, head_weights=w_bf, tol=5e-2
    )


def _clone_sparse_cache(cache: SparseIndexerKeyCache) -> SparseIndexerKeyCache:
    return SparseIndexerKeyCache.from_tensors(
        cache.pooled_keys.clone(),
        block_tokens=cache.block_tokens,
        tail_keys=None if cache.tail_keys is None else cache.tail_keys.clone(),
        tail_cos=None if cache.tail_cos is None else cache.tail_cos.clone(),
        tail_sin=None if cache.tail_sin is None else cache.tail_sin.clone(),
        key_scales=None if cache.key_scales is None else cache.key_scales.clone(),
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_update_sparse_indexer_keys_launch_counts() -> None:
    """Verify single-launch dispatch across decode, MTP, and prefill for block_tokens >= 1."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9701)

    for block_tokens, d_idx, rope_dim, seq_lens in (
        (4, 256, 64, (0, 1, 4, 5, 6, 9, 16, 17, 32, 256)),
        (1, 128, 128, (0, 1, 6, 16, 32)),
    ):
        nw = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1
        start_pos = torch.tensor([13, 15], dtype=torch.int32, device=dev)
        for seq_len in seq_lens:
            cache = SparseIndexerKeyCache.empty(
                2,
                128,
                d_idx,
                block_tokens=block_tokens,
                tail_ring_size=16 if block_tokens > 1 else None,
                rope_dim=rope_dim,
                dtype=torch.int8,
                tail_dtype=torch.bfloat16,
                device=dev,
            )
            raw = torch.randn((2, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
            cos = torch.randn(
                (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            sin = torch.randn(
                (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            with torch.inference_mode():
                # Warm up Triton compilation before checking launch sequence.
                cache_warm = _clone_sparse_cache(cache)
                update_sparse_indexer_keys_(
                    raw, cache_warm, start_pos=start_pos, cos=cos, sin=sin, norm=Norm.rms(nw)
                )
                with capture_triton_launches() as launched:
                    update_sparse_indexer_keys_(
                        raw, cache, start_pos=start_pos, cos=cos, sin=sin, norm=Norm.rms(nw)
                    )
            assert launched == ["sparse_indexer_compress_keys_kernel"], (
                f"block_tokens={block_tokens} S={seq_len}: got {launched}"
            )


def _assert_cache_matches_reference(
    c_gpu: SparseIndexerKeyCache,
    c_ref: SparseIndexerKeyCache,
    nb_ref: torch.Tensor,
    *,
    cache_dtype: torch.dtype,
) -> None:
    batch = int(nb_ref.shape[0])
    for b in range(batch):
        nb_b = int(nb_ref[b].item())
        if cache_dtype is torch.int8:
            assert c_gpu.key_scales is not None
            assert c_ref.key_scales is not None
            diff = (
                c_gpu.pooled_keys[b, :nb_b].to(torch.int32)
                - c_ref.pooled_keys[b, :nb_b].to(torch.int32)
            ).abs()
            assert int(diff.max().item()) <= 1
            torch.testing.assert_close(
                c_gpu.key_scales[b, :nb_b],
                c_ref.key_scales[b, :nb_b],
                atol=1e-4,
                rtol=1e-4,
            )
        else:
            torch.testing.assert_close(
                c_gpu.pooled_keys[b, :nb_b],
                c_ref.pooled_keys[b, :nb_b],
                atol=2e-2,
                rtol=2e-2,
            )
    if c_gpu.tail_keys is not None and c_ref.tail_keys is not None:
        assert torch.equal(c_gpu.tail_keys, c_ref.tail_keys)
        if c_gpu.tail_cos is not None and c_ref.tail_cos is not None:
            assert c_gpu.tail_sin is not None
            assert c_ref.tail_sin is not None
            assert torch.equal(c_gpu.tail_cos, c_ref.tail_cos)
            assert torch.equal(c_gpu.tail_sin, c_ref.tail_sin)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_update_sparse_indexer_keys_mtp_reference_parity() -> None:
    """Verify exact reference parity across tail offsets, ring sizes, and S=0..18."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9702)

    for cache_dtype in (torch.bfloat16, torch.int8):
        for block_tokens, tail_ring_size, d_idx, rope_dim, pre_lens in (
            (4, 16, 256, 64, (12, 13, 14, 15)),
            (4, 4, 96, 48, (12, 13, 14, 15)),
            (1, None, 128, 128, (5, 8)),
        ):
            batch = len(pre_lens)
            nw = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1
            base_cache = SparseIndexerKeyCache.empty(
                batch,
                32,
                d_idx,
                block_tokens=block_tokens,
                tail_ring_size=tail_ring_size,
                rope_dim=rope_dim,
                dtype=cache_dtype,
                tail_dtype=torch.bfloat16,
                device=dev,
            )
            if base_cache.tail_keys is not None:
                base_cache.tail_keys.zero_()
            if base_cache.tail_cos is not None and base_cache.tail_sin is not None:
                base_cache.tail_cos.zero_()
                base_cache.tail_sin.zero_()
            # Seed per-batch heterogeneous prefixes individually at start_pos=0.
            with torch.inference_mode():
                for b, pre_len in enumerate(pre_lens):
                    pre_raw = torch.randn(
                        (1, pre_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
                    )
                    pre_cos = torch.randn(
                        (1, pre_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
                    )
                    pre_sin = torch.randn(
                        (1, pre_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
                    )
                    update_sparse_indexer_keys_(
                        pre_raw,
                        base_cache.slice(b, b + 1),
                        start_pos=0,
                        cos=pre_cos,
                        sin=pre_sin,
                        norm=Norm.rms(nw),
                    )
            start_pos = torch.tensor(pre_lens, dtype=torch.int32, device=dev)

            for seq_len in (0, 1, 5, 6, 9, 13, 18):
                raw = torch.randn(
                    (batch, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
                )
                cos = torch.randn(
                    (batch, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
                )
                sin = torch.randn(
                    (batch, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
                )
                c_gpu = _clone_sparse_cache(base_cache)
                c_ref = _clone_sparse_cache(base_cache)
                with torch.inference_mode():
                    nb_gpu = update_sparse_indexer_keys_(
                        raw,
                        c_gpu,
                        start_pos=start_pos,
                        cos=cos,
                        sin=sin,
                        norm=Norm.rms(nw),
                    )
                    nb_ref = update_sparse_indexer_keys_reference_(
                        raw,
                        c_ref,
                        start_pos=start_pos,
                        cos=cos,
                        sin=sin,
                        norm=Norm.rms(nw),
                    )
                assert torch.equal(nb_gpu, nb_ref)
                _assert_cache_matches_reference(c_gpu, c_ref, nb_ref, cache_dtype=cache_dtype)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_update_sparse_indexer_keys_dynamic_compile() -> None:
    """Verify 1-launch fullgraph=True, dynamic=True across S=3,5,6,9,20 with scalar/tensor pos."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9703)
    d_idx, rope_dim, block_tokens = 256, 64, 4
    nw = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1

    for use_tensor_pos in (False, True):
        cache_c = SparseIndexerKeyCache.empty(
            1,
            64,
            d_idx,
            block_tokens=block_tokens,
            tail_ring_size=16,
            rope_dim=rope_dim,
            dtype=torch.int8,
            device=dev,
        )
        assert cache_c.tail_keys is not None
        assert cache_c.tail_cos is not None
        assert cache_c.tail_sin is not None
        cache_c.tail_keys.zero_()
        cache_c.tail_cos.zero_()
        cache_c.tail_sin.zero_()
        cache_ref = _clone_sparse_cache(cache_c)
        counter = CompileCounterWithBackend("inductor")

        def compiled_update(
            rk: torch.Tensor,
            c: torch.Tensor,
            s: torch.Tensor,
            sp: int | torch.Tensor,
            target_cache: SparseIndexerKeyCache = cache_c,
        ) -> torch.Tensor:
            return update_sparse_indexer_keys_(
                rk, target_cache, start_pos=sp, cos=c, sin=s, norm=Norm.rms(nw)
            )

        fn = torch.compile(compiled_update, fullgraph=True, dynamic=True, backend=counter)
        frames_after_first: int | None = None
        cur_pos = 0
        with torch.inference_mode():
            for seq_len in (5, 3, 6, 9, 20):
                rk = torch.randn(
                    (1, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
                )
                c = torch.randn(
                    (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
                )
                s = torch.randn(
                    (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
                )
                torch._dynamo.mark_dynamic(rk, 1)
                torch._dynamo.mark_dynamic(c, 1)
                torch._dynamo.mark_dynamic(s, 1)
                sp_arg: int | torch.Tensor = (
                    torch.tensor([cur_pos], dtype=torch.int32, device=dev)
                    if use_tensor_pos
                    else cur_pos
                )

                with capture_triton_launches() as launched:
                    nb_c = fn(rk, c, s, sp_arg)
                if frames_after_first is None:
                    frames_after_first = counter.frame_count
                assert launched == ["sparse_indexer_compress_keys_kernel"]
                nb_ref = update_sparse_indexer_keys_reference_(
                    rk, cache_ref, start_pos=sp_arg, cos=c, sin=s, norm=Norm.rms(nw)
                )
                assert torch.equal(nb_c, nb_ref)
                _assert_cache_matches_reference(cache_c, cache_ref, nb_ref, cache_dtype=torch.int8)
                cur_pos += seq_len
        assert frames_after_first is not None
        assert counter.frame_count == frames_after_first


def _pack_aos_slab_views(
    specs: dict[str, tuple[tuple[int, ...], torch.dtype]],
    *,
    device: torch.device | str,
    align: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pack dim-0 specs into a 64B-aligned ``[batch, record_stride]`` AoS slab."""
    offsets: list[tuple[str, tuple[int, ...], torch.dtype, int, int]] = []
    batch_size: int | None = None
    cursor = 0
    for name, (shape, dtype) in specs.items():
        if batch_size is None:
            batch_size = shape[0]
        else:
            assert shape[0] == batch_size
        inner = shape[1:]
        nbytes = math.prod(inner) * dtype.itemsize
        offsets.append((name, inner, dtype, nbytes, cursor))
        cursor = (cursor + nbytes + align - 1) & ~(align - 1)
    assert batch_size is not None
    stride = max(align, cursor)
    slab = torch.empty((batch_size, stride), dtype=torch.uint8, device=device)
    views = {
        name: slab[:, off : off + nbytes].view(dtype).view(batch_size, *inner)
        for name, inner, dtype, nbytes, off in offsets
    }
    return slab, views


def _assert_sliced_cache_matches_ref(
    sub_gpu: SparseIndexerKeyCache,
    sub_ref: SparseIndexerKeyCache,
    num_blocks: torch.Tensor,
    *,
    cache_dtype: torch.dtype,
) -> None:
    for b in range(sub_gpu.batch_size):
        n_blk = int(num_blocks[b].item())
        if cache_dtype is torch.int8:
            assert torch.equal(sub_gpu.pooled_keys[b, :n_blk], sub_ref.pooled_keys[b, :n_blk])
            assert sub_gpu.key_scales is not None
            assert sub_ref.key_scales is not None
            torch.testing.assert_close(
                sub_gpu.key_scales[b, :n_blk],
                sub_ref.key_scales[b, :n_blk],
                rtol=1e-4,
                atol=1e-5,
            )
        else:
            torch.testing.assert_close(
                sub_gpu.pooled_keys[b, :n_blk],
                sub_ref.pooled_keys[b, :n_blk],
                rtol=1e-2,
                atol=1e-2,
            )


def test_sparse_indexer_storage_specs_and_tensors_contracts() -> None:
    """Verify storage_specs matches empty().tensors() and rejects invalid configs."""
    configs: list[dict[str, object]] = [
        {"batch_size": 4, "max_blocks": 32, "head_dim": 128, "block_tokens": 4, "rope_dim": 64},
        {
            "batch_size": 4,
            "max_blocks": 32,
            "head_dim": 128,
            "block_tokens": 4,
            "tail_ring_size": 16,
            "rope_dim": 64,
            "dtype": torch.int8,
            "tail_dtype": torch.float16,
            "rope_dtype": torch.float32,
        },
        {"batch_size": 3, "max_blocks": 16, "head_dim": 64, "block_tokens": 1, "rope_dim": 32},
        {"batch_size": 2, "max_blocks": 8, "head_dim": 64, "block_tokens": 4, "rope_dim": None},
        {"batch_size": 0, "max_blocks": 0, "head_dim": 64, "block_tokens": 4, "rope_dim": 32},
    ]
    for cfg in configs:
        specs = sparse_indexer_storage_specs(**cfg)  # type: ignore[arg-type]
        assert specs == SparseIndexerKeyCache.storage_specs(**cfg)  # type: ignore[arg-type]
        assert "num_tokens" not in specs
        cache = SparseIndexerKeyCache.empty(**cfg, device="cpu")  # type: ignore[arg-type]
        tensors = cache.tensors()
        assert set(tensors.keys()) == set(specs.keys())
        for name, (shape, dtype) in specs.items():
            assert tuple(tensors[name].shape) == shape
            assert tensors[name].dtype is dtype
        wrapped = SparseIndexerKeyCache.from_tensors(
            **tensors,
            block_tokens=int(cfg["block_tokens"]),  # type: ignore[arg-type]
        )
        assert wrapped.tensors().keys() == tensors.keys()

    with pytest.raises(ValueError, match="batch_size"):
        sparse_indexer_storage_specs(-1, 8, 64)
    with pytest.raises(ValueError, match="max_blocks"):
        sparse_indexer_storage_specs(1, -1, 64)
    with pytest.raises(ValueError, match="head_dim"):
        sparse_indexer_storage_specs(1, 8, 257)
    with pytest.raises(ValueError, match="tail_ring_size"):
        sparse_indexer_storage_specs(1, 8, 64, block_tokens=4, tail_ring_size=6)
    with pytest.raises(ValueError, match="rope_dim"):
        sparse_indexer_storage_specs(1, 8, 64, rope_dim=63)
    with pytest.raises(ValueError, match="tail_dtype"):
        sparse_indexer_storage_specs(1, 8, 64, dtype=torch.bfloat16, tail_dtype=torch.float16)


def test_sparse_indexer_aos_slab_wrapping_and_slice_contracts() -> None:
    """Verify PageCache-style interleaved slab wrapping, slice(), and overlap rejection."""
    for dev in ("cpu", "meta"):
        specs = sparse_indexer_storage_specs(
            4,
            16,
            128,
            block_tokens=4,
            tail_ring_size=16,
            rope_dim=64,
            dtype=torch.int8,
            tail_dtype=torch.bfloat16,
        )
        _slab, views = _pack_aos_slab_views(specs, device=dev)
        assert views["pooled_keys"].stride(0) > 16 * 128
        packed_cache = SparseIndexerKeyCache.from_tensors(**views, block_tokens=4)
        assert packed_cache.batch_size == 4
        assert packed_cache.tail_ring_size == 16

        sub_single = packed_cache.slice(2, 3)
        sub_batch = packed_cache.slice(0, 3)
        sub_empty = packed_cache.slice(2, 2)
        assert sub_single.batch_size == 1
        assert sub_batch.batch_size == 3
        assert sub_empty.batch_size == 0
        if dev == "cpu":
            for name, full_t in packed_cache.tensors().items():
                assert sub_batch.tensors()[name].data_ptr() == full_t.data_ptr()

    base = SparseIndexerKeyCache.empty(3, 8, 64, block_tokens=4, device="cpu")
    with pytest.raises(TypeError, match="start"):
        base.slice(False, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="start"):
        base.slice(-1, 2)
    with pytest.raises(ValueError, match="start <= end"):
        base.slice(2, 1)
    with pytest.raises(ValueError, match="exceeds batch_size"):
        base.slice(0, 4)

    broadcast_tk = torch.zeros((1, 4, 64), dtype=torch.bfloat16).expand(4, 4, 64)
    with pytest.raises(ValueError, match="overlapping internal strides"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((4, 8, 64), dtype=torch.bfloat16),
            block_tokens=4,
            tail_keys=broadcast_tk,
        )
    slab = torch.empty((4, 2048), dtype=torch.uint8)
    pk = slab[:, :1024].view(torch.bfloat16).view(4, 8, 64)
    bad_tk = slab[:, 512:1024].view(torch.bfloat16).view(4, 4, 64)
    with pytest.raises(ValueError, match="must not overlap"):
        SparseIndexerKeyCache.from_tensors(pk, block_tokens=4, tail_keys=bad_tk)


def test_sparse_indexer_aos_padded_inner_and_sibling_input_overlap() -> None:
    """Verify padded inner-dim AoS slabs and disjoint/colliding same-slab inputs."""
    for dev in ("cpu", "meta"):
        # Padded inner dim (stride=(2048, 128, 1) -> 1920B inner span).
        slab = torch.empty((4, 4096), dtype=torch.uint8, device=dev)
        padded_pk = slab[:, :2048].view(torch.bfloat16).view(4, 8, 128)[:, :, :64]
        cache = SparseIndexerKeyCache.from_tensors(padded_pk, block_tokens=1)
        assert cache.batch_size == 4

        # Disjoint sibling raw_keys packed in the same AoS slab at +2112B..+2368B.
        rk_disjoint = slab[:, 2112:2368].view(torch.bfloat16).view(4, 2, 64)
        # Colliding raw_keys overlapping pooled_keys at +0..+256B.
        rk_overlap = slab[:, :256].view(torch.bfloat16).view(4, 2, 64)
        if dev == "meta":
            nb = update_sparse_indexer_keys_(rk_disjoint, cache)
            assert nb.shape == (4,)
        with pytest.raises(ValueError, match=r"raw_keys must not overlap cache\.pooled_keys"):
            update_sparse_indexer_keys_(rk_overlap, cache)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.int8], ids=["bf16", "int8"])
def test_sparse_indexer_packed_aos_slab_and_slice_gpu_parity(cache_dtype: torch.dtype) -> None:
    """Verify PageCache-style interleaved AoS slabs, slice(), and ring updates on GPU."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9801 if cache_dtype is torch.bfloat16 else 9802)
    max_batch, max_blocks, d_idx, rope_dim, block_tokens = 4, 32, 128, 64, 4

    specs = sparse_indexer_storage_specs(
        max_batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
    )
    slab, views = _pack_aos_slab_views(specs, device=dev)
    slab.fill_(0x5A)  # Poison uninitialized slab to prove write paths need no zero-init/reset.
    slot3_before = slab[3].clone()
    cache = SparseIndexerKeyCache.from_tensors(**views, block_tokens=block_tokens)

    ref_cache = SparseIndexerKeyCache.empty(
        max_batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
        device=dev,
    )
    nw = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1
    pos = torch.zeros((max_batch,), dtype=torch.int32, device=dev)

    with torch.inference_mode():
        # Step 1: Prefill individual slots across short and multi-block lengths (1 launch each).
        for slot, seq_len in ((0, 17), (1, 11), (2, 19)):
            rk = torch.randn((1, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
            cos = torch.randn(
                (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            sin = torch.randn(
                (1, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            with capture_triton_launches() as launched:
                nb_gpu = update_sparse_indexer_keys_(
                    rk,
                    cache.slice(slot, slot + 1),
                    start_pos=0,
                    cos=cos,
                    sin=sin,
                    norm=Norm.rms(nw, weight_offset=1.0),
                )
            assert launched == ["sparse_indexer_compress_keys_kernel"]
            nb_ref = update_sparse_indexer_keys_reference_(
                rk,
                ref_cache.slice(slot, slot + 1),
                start_pos=0,
                cos=cos,
                sin=sin,
                norm=Norm.rms(nw, weight_offset=1.0),
            )
            assert torch.equal(nb_gpu, nb_ref)
            pos[slot] = seq_len

        assert torch.equal(slab[3], slot3_before)

        # Step 2: Batched decode/MTP/chunk on slice(0, 3) (single launch for every seq_len).
        for seq_len in (1, 4, 9, 17):
            rk = torch.randn((3, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
            cos = torch.randn(
                (3, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            sin = torch.randn(
                (3, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            sub_gpu = cache.slice(0, 3)
            sub_ref = ref_cache.slice(0, 3)
            sub_pos = pos[:3]
            with capture_triton_launches() as launched:
                nb_gpu = update_sparse_indexer_keys_(
                    rk,
                    sub_gpu,
                    start_pos=sub_pos,
                    cos=cos,
                    sin=sin,
                    norm=Norm.rms(nw, weight_offset=1.0),
                )
            assert launched == ["sparse_indexer_compress_keys_kernel"]
            nb_ref = update_sparse_indexer_keys_reference_(
                rk,
                sub_ref,
                start_pos=sub_pos,
                cos=cos,
                sin=sin,
                norm=Norm.rms(nw, weight_offset=1.0),
            )
            assert torch.equal(nb_gpu, nb_ref)
            pos[:3] += seq_len

        assert torch.equal(slab[3], slot3_before)

        # Step 3: Verify stored pooled keys, scales, and top-k scoring on sliced AoS view.
        sub_gpu = cache.slice(0, 3)
        sub_ref = ref_cache.slice(0, 3)
        num_blks = pos[:3] // block_tokens
        _assert_sliced_cache_matches_ref(sub_gpu, sub_ref, num_blks, cache_dtype=cache_dtype)

        q = torch.randn((3, 2, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
        q_off = (pos[:3] - 2).contiguous()
        ids_gpu, cnt_gpu = sparse_indexer_topk(
            q,
            sub_gpu.pooled_keys,
            top_k=4,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=num_blks,
            key_scales=sub_gpu.key_scales,
        )
        ids_ref, cnt_ref = sparse_indexer_topk_reference(
            q,
            sub_ref.pooled_keys,
            top_k=4,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=num_blks,
            key_scales=sub_ref.key_scales,
        )
        assert torch.equal(cnt_gpu, cnt_ref)
        if cache_dtype is torch.int8:
            assert ids_gpu.shape == ids_ref.shape
        else:
            _assert_topk_close(ids_gpu, cnt_gpu, ids_ref, cnt_ref, query=q, key=sub_ref.pooled_keys)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.int8], ids=["bf16", "int8"])
def test_sparse_indexer_packed_aos_cudagraph(cache_dtype: torch.dtype) -> None:
    """Verify explicit CUDA Graph capture & replay over a uint8 PageCache AoS slab."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9811 if cache_dtype is torch.bfloat16 else 9812)
    max_batch, max_blocks, d_idx, rope_dim, block_tokens = 4, 32, 128, 64, 4

    specs = sparse_indexer_storage_specs(
        max_batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
    )
    slab, views = _pack_aos_slab_views(specs, device=dev)
    slab.fill_(0x5A)
    cache = SparseIndexerKeyCache.from_tensors(**views, block_tokens=block_tokens)
    ref_cache = SparseIndexerKeyCache.empty(
        max_batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
        device=dev,
    )
    nw = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1

    with torch.inference_mode():
        # Seed initial blocks so top-k has non-trivial history.
        init_rk = torch.randn((2, 9, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
        init_cos = torch.randn((2, 9, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
        init_sin = torch.randn((2, 9, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
        g_view = cache.slice(0, 2)
        g_ref = ref_cache.slice(0, 2)
        update_sparse_indexer_keys_(
            init_rk,
            g_view,
            start_pos=0,
            cos=init_cos,
            sin=init_sin,
            norm=Norm.rms(nw, weight_offset=1.0),
        )
        update_sparse_indexer_keys_reference_(
            init_rk,
            g_ref,
            start_pos=0,
            cos=init_cos,
            sin=init_sin,
            norm=Norm.rms(nw, weight_offset=1.0),
        )

        g_pos = torch.tensor([9, 9], dtype=torch.int32, device=dev)
        g_rk = torch.randn((2, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
        g_cos = torch.randn((2, 4, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
        g_sin = torch.randn((2, 4, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
        g_q = torch.randn((2, 4, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)

        snap_slab = slab.clone()
        # Warm up inside eager mode, then restore slab before graph capture.
        nb_warm = update_sparse_indexer_keys_(
            g_rk,
            g_view,
            start_pos=g_pos,
            cos=g_cos,
            sin=g_sin,
            norm=Norm.rms(nw, weight_offset=1.0),
        )
        sparse_indexer_topk(
            g_q,
            g_view.pooled_keys,
            top_k=4,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=g_pos,
            num_key_blocks=nb_warm,
            key_scales=g_view.key_scales,
        )
        slab.copy_(snap_slab)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_nb = update_sparse_indexer_keys_(
                g_rk,
                g_view,
                start_pos=g_pos,
                cos=g_cos,
                sin=g_sin,
                norm=Norm.rms(nw, weight_offset=1.0),
            )
            g_ids, g_cnt = sparse_indexer_topk(
                g_q,
                g_view.pooled_keys,
                top_k=4,
                block_tokens=block_tokens,
                is_causal=True,
                query_offset=g_pos,
                num_key_blocks=g_nb,
                key_scales=g_view.key_scales,
            )
        slab.copy_(snap_slab)
        graph.replay()
        torch.cuda.synchronize(dev)

        ref_nb = update_sparse_indexer_keys_reference_(
            g_rk,
            g_ref,
            start_pos=g_pos,
            cos=g_cos,
            sin=g_sin,
            norm=Norm.rms(nw, weight_offset=1.0),
        )
        assert torch.equal(g_nb, ref_nb)
        assert g_ids.shape == (2, 4, 4)
        assert g_cnt.shape == (2, 4)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.int8], ids=["bf16", "int8"])
def test_sparse_indexer_strided_slice_dynamic_compile(cache_dtype: torch.dtype) -> None:
    """Verify fullgraph=True, dynamic=True compile over strided slice() views."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9821 if cache_dtype is torch.bfloat16 else 9822)
    max_batch, max_blocks, d_idx, rope_dim, block_tokens = 4, 32, 128, 64, 4
    specs = sparse_indexer_storage_specs(
        max_batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
    )
    strided_arenas = {
        name: torch.zeros((shape[0], 2, *shape[1:]), dtype=f_dtype, device=dev)
        for name, (shape, f_dtype) in specs.items()
    }
    strided_views = {name: buf[:, 0] for name, buf in strided_arenas.items()}
    sibling_before = {name: buf[:, 1].clone() for name, buf in strided_arenas.items()}
    strided_cache = SparseIndexerKeyCache.from_tensors(**strided_views, block_tokens=block_tokens)
    nw = torch.randn((d_idx,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1

    counter = CompileCounterWithBackend("inductor" if cache_dtype is torch.int8 else "eager")

    def compiled_strided_step(
        rk_in: torch.Tensor,
        c_in: torch.Tensor,
        s_in: torch.Tensor,
        q_in: torch.Tensor,
        pos_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        view = strided_cache.slice(0, 2)
        nb = update_sparse_indexer_keys_(
            rk_in,
            view,
            start_pos=pos_in,
            cos=c_in,
            sin=s_in,
            norm=Norm.rms(nw, weight_offset=1.0),
        )
        return sparse_indexer_topk(
            q_in,
            view.pooled_keys,
            top_k=4,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=pos_in,
            num_key_blocks=nb,
            key_scales=view.key_scales,
        )

    compiled_strided = torch.compile(
        compiled_strided_step, fullgraph=True, dynamic=True, backend=counter
    )
    frames_after_first: int | None = None
    with torch.inference_mode():
        cur_pos = torch.zeros((2,), dtype=torch.int32, device=dev)
        for step_s in (2, 5):
            rk_s = torch.randn((2, step_s, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
            c_s = torch.randn(
                (2, step_s, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            s_s = torch.randn(
                (2, step_s, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            q_s = torch.randn((2, 1, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
            torch._dynamo.mark_dynamic(rk_s, 1)
            torch._dynamo.mark_dynamic(c_s, 1)
            torch._dynamo.mark_dynamic(s_s, 1)
            c_ids, c_cnt = compiled_strided(rk_s, c_s, s_s, q_s, cur_pos)
            if frames_after_first is None:
                frames_after_first = counter.frame_count
            assert c_ids.shape == (2, 1, 4)
            assert c_cnt.shape == (2, 1)
            cur_pos = cur_pos + step_s
    assert frames_after_first is not None
    assert counter.frame_count == frames_after_first
    for name, buf in strided_arenas.items():
        assert torch.equal(buf[:, 1], sibling_before[name])


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_weightless_norm_rms_and_norm_rejections() -> None:
    """Verify weightless ``Norm.rms()`` compression parity and non-mutating Norm rejections."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9845)
    batch, seq_len, d_idx, rope_dim, block_tokens = 2, 12, 128, 64, 4
    cache_act = SparseIndexerKeyCache.empty(
        batch,
        16,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        device=dev,
        dtype=torch.bfloat16,
    )
    cache_ref = SparseIndexerKeyCache.empty(
        batch,
        16,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        device=dev,
        dtype=torch.bfloat16,
    )
    rk = torch.randn((batch, seq_len, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
    cos = torch.randn((batch, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    sin = torch.randn((batch, seq_len, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    pos = torch.zeros((batch,), dtype=torch.int32, device=dev)

    # Rejected Norm variants leave cache untouched (seed sentinel to avoid NaN in uninit VRAM).
    cache_act.pooled_keys.fill_(13.5)
    pooled_before = cache_act.pooled_keys.clone()
    with pytest.raises(ValueError, match="does not support gated Norm"):
        update_sparse_indexer_keys_(
            rk, cache_act, start_pos=pos, cos=cos, sin=sin, norm=Norm.rms(gate=rk)
        )
    assert torch.equal(cache_act.pooled_keys, pooled_before)

    with torch.inference_mode():
        with capture_triton_launches() as launches:
            nb_act = update_sparse_indexer_keys_(
                rk, cache_act, start_pos=pos, cos=cos, sin=sin, norm=Norm.rms(eps=1e-5)
            )
        assert "sparse_indexer_compress_keys_kernel" in launches, launches
        nb_ref = update_sparse_indexer_keys_reference_(
            rk, cache_ref, start_pos=pos, cos=cos, sin=sin, norm=Norm.rms(eps=1e-5)
        )
    assert torch.equal(nb_act, nb_ref)
    num_blocks = seq_len // block_tokens
    torch.testing.assert_close(
        cache_act.pooled_keys[:, :num_blocks],
        cache_ref.pooled_keys[:, :num_blocks],
        rtol=2e-2,
        atol=2e-2,
    )


def _assert_cache_blocks_close(
    got: SparseIndexerKeyCache,
    ref: SparseIndexerKeyCache,
    start: int,
    end: int,
    *,
    raw_dtype: torch.dtype,
    exact_int8: bool = False,
) -> None:
    if got.dtype is torch.int8:
        assert got.key_scales is not None
        assert ref.key_scales is not None
        if exact_int8:
            assert torch.equal(got.pooled_keys[:, start:end], ref.pooled_keys[:, start:end])
            torch.testing.assert_close(
                got.key_scales[:, start:end],
                ref.key_scales[:, start:end],
                atol=1e-6,
                rtol=1e-6,
            )
            return
        got_deq = got.pooled_keys[:, start:end].float() * got.key_scales[:, start:end].unsqueeze(-1)
        ref_deq = ref.pooled_keys[:, start:end].float() * ref.key_scales[:, start:end].unsqueeze(-1)
        torch.testing.assert_close(got_deq, ref_deq, atol=4e-2, rtol=2e-2)
        return
    tol = 1e-5 if raw_dtype is torch.float32 else 2e-2
    torch.testing.assert_close(
        got.pooled_keys[:, start:end],
        ref.pooled_keys[:, start:end],
        atol=tol,
        rtol=tol,
    )


def _alloc_guarded_cache(
    batch: int,
    max_blocks: int,
    d_idx: int,
    *,
    block_tokens: int,
    rope_dim: int | None,
    cache_dtype: torch.dtype,
    tail_dtype: torch.dtype,
    device: torch.device,
    guard_val: int | float,
) -> SparseIndexerKeyCache:
    cache = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16 if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=tail_dtype,
        device=device,
    )
    cache.pooled_keys.fill_(guard_val)
    if cache.key_scales is not None:
        cache.key_scales.fill_(7.25)
    return cache


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    (
        "d_idx",
        "rope_dim",
        "block_tokens",
        "use_weight",
        "use_bias",
        "norm_weight_offset",
        "dtype",
        "cache_dtype",
        "param_dtype",
    ),
    [
        pytest.param(
            128,
            64,
            1,
            True,
            True,
            0.0,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            id="dsa-bt1-d128-rope64-bf16",
        ),
        pytest.param(
            128,
            None,
            1,
            True,
            True,
            0.0,
            torch.bfloat16,
            torch.int8,
            torch.float32,
            id="dsa-bt1-d128-int8-fp32params",
        ),
        pytest.param(
            256,
            128,
            4,
            True,
            True,
            0.0,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            id="pooled-bt4-d256-rope128-bf16",
        ),
        pytest.param(
            96,
            64,
            4,
            True,
            True,
            1.0,
            torch.float32,
            torch.float32,
            torch.float32,
            id="nonpow2-d96-bt4-offset1-fp32",
        ),
        pytest.param(
            192,
            None,
            1,
            False,
            False,
            0.0,
            torch.float32,
            torch.float32,
            torch.float32,
            id="nonpow2-d192-bt1-affine-free-fp32",
        ),
        pytest.param(
            96,
            None,
            1,
            True,
            False,
            0.0,
            torch.float16,
            torch.float16,
            torch.float16,
            id="nonpow2-d96-weight-only-fp16",
        ),
        pytest.param(
            96,
            32,
            4,
            False,
            True,
            0.0,
            torch.float32,
            torch.int8,
            torch.float32,
            id="nonpow2-d96-bias-only-int8",
        ),
        pytest.param(
            1,
            None,
            1,
            True,
            True,
            0.0,
            torch.float32,
            torch.float32,
            torch.float32,
            id="edge-d1-bt1-fp32",
        ),
    ],
)
def test_key_compression_layer_norm_parity_and_chunking(
    d_idx: int,
    rope_dim: int | None,
    block_tokens: int,
    use_weight: bool,
    use_bias: bool,
    norm_weight_offset: float,
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    param_dtype: torch.dtype,
) -> None:
    """Verify LayerNorm parity against ``F.layer_norm`` and reference across dtypes & chunking."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(401 + d_idx + block_tokens)
    batch, total_tokens = 2, 29
    expected_blocks = total_tokens // block_tokens
    max_blocks = expected_blocks + 5

    # Shift mean strongly away from 0 so LayerNorm diverges sharply from RMSNorm and identity.
    raw = torch.randn((batch, total_tokens, d_idx), device=dev, dtype=dtype, generator=gen) + 5.0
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
        torch.randn((d_idx,), device=dev, dtype=param_dtype, generator=gen) * 0.25 + 1.0
        if use_weight
        else None
    )
    norm_b = (
        torch.randn((d_idx,), device=dev, dtype=param_dtype, generator=gen) * 0.5
        if use_bias
        else None
    )
    layer_norm = Norm.layer(norm_w, norm_b, eps=1e-5, weight_offset=norm_weight_offset)

    guard_val = 42 if cache_dtype is torch.int8 else 13.5
    ref_cache = _alloc_guarded_cache(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        cache_dtype=cache_dtype,
        tail_dtype=dtype,
        device=dev,
        guard_val=guard_val,
    )
    gpu_cache = _alloc_guarded_cache(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        cache_dtype=cache_dtype,
        tail_dtype=dtype,
        device=dev,
        guard_val=guard_val,
    )

    nb_ref = update_sparse_indexer_keys_reference_(
        raw,
        ref_cache,
        start_pos=0,
        cos=cos,
        sin=sin,
        norm=layer_norm,
    )
    with torch.inference_mode(), capture_triton_launches() as launched:
        nb_gpu = update_sparse_indexer_keys_(
            raw,
            gpu_cache,
            start_pos=0,
            cos=cos,
            sin=sin,
            norm=layer_norm,
        )
    assert launched == ["sparse_indexer_compress_keys_kernel"]
    assert torch.equal(nb_gpu, nb_ref)

    # Guard slots beyond written blocks must remain untouched.
    assert torch.equal(
        gpu_cache.pooled_keys[:, expected_blocks:],
        torch.full_like(gpu_cache.pooled_keys[:, expected_blocks:], guard_val),
    )
    if gpu_cache.key_scales is not None:
        assert torch.equal(
            gpu_cache.key_scales[:, expected_blocks:],
            torch.full_like(gpu_cache.key_scales[:, expected_blocks:], 7.25),
        )
    _assert_cache_blocks_close(gpu_cache, ref_cache, 0, expected_blocks, raw_dtype=dtype)

    # Cross-check directly against torch.nn.functional.layer_norm when RoPE is disabled.
    if rope_dim is None and cache_dtype is not torch.int8:
        pooled_f32 = (
            raw[:, : expected_blocks * block_tokens]
            .reshape(batch, expected_blocks, block_tokens, d_idx)
            .float()
            .mean(dim=2)
        )
        eff_w = None if norm_w is None else (norm_weight_offset + norm_w.float())
        eff_b = None if norm_b is None else norm_b.float()
        ln_oracle = torch.nn.functional.layer_norm(
            pooled_f32, (d_idx,), weight=eff_w, bias=eff_b, eps=1e-5
        ).to(dtype)
        tol = 1e-5 if dtype is torch.float32 else 2e-2
        torch.testing.assert_close(
            gpu_cache.pooled_keys[:, :expected_blocks], ln_oracle, atol=tol, rtol=tol
        )
        if not use_weight and not use_bias and d_idx > 1:
            mean_abs = gpu_cache.pooled_keys[:, :expected_blocks].float().mean(dim=-1).abs().max()
            assert mean_abs < 1e-5

    # Incremental chunked/decode parity across block and ring boundaries.
    inc_cache = _alloc_guarded_cache(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        cache_dtype=cache_dtype,
        tail_dtype=dtype,
        device=dev,
        guard_val=guard_val,
    )
    pos = 0
    with torch.inference_mode():
        for step in (3, 1, 5, 2, 7, 1, 10):
            c_slice = None if cos is None else cos[:, pos : pos + step]
            s_slice = None if sin is None else sin[:, pos : pos + step]
            nb_step = update_sparse_indexer_keys_(
                raw[:, pos : pos + step],
                inc_cache,
                start_pos=pos,
                cos=c_slice,
                sin=s_slice,
                norm=layer_norm,
            )
            pos += step
            assert torch.equal(
                nb_step, torch.full((batch,), pos // block_tokens, dtype=torch.int32, device=dev)
            )
    _assert_cache_blocks_close(
        inc_cache, gpu_cache, 0, expected_blocks, raw_dtype=dtype, exact_int8=True
    )


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("block_tokens", [1, 4], ids=["bt1", "bt4"])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.int8], ids=["bf16", "int8"])
def test_key_compression_layer_norm_compile(
    block_tokens: int,
    cache_dtype: torch.dtype,
) -> None:
    """Verify fullgraph dynamic torch.compile with captured ``Norm.layer`` in 1 Inductor frame."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(601 + block_tokens)
    batch, max_blocks, d_idx, rope_dim = 2, 32, 128, 64
    norm_w = torch.randn((d_idx,), device=dev, dtype=torch.float32, generator=gen) * 0.2 + 1.0
    norm_b = torch.randn((d_idx,), device=dev, dtype=torch.float32, generator=gen) * 0.3
    layer_norm = Norm.layer(norm_w, norm_b, eps=1e-5)

    cache_c = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16 if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
        device=dev,
    )
    cache_ref = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16 if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
        device=dev,
    )
    counter = CompileCounterWithBackend(
        "inductor"
        if (block_tokens == 1 and cache_dtype is torch.bfloat16)
        or (block_tokens == 4 and cache_dtype is torch.int8)
        else "eager"
    )

    def fn(rk: torch.Tensor, c: torch.Tensor, s: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
        return update_sparse_indexer_keys_(
            rk,
            cache_c,
            start_pos=sp,
            cos=c,
            sin=s,
            norm=layer_norm,
        )

    compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        pos = torch.zeros((batch,), dtype=torch.int32, device=dev)
        for step_s in (3, 5, 2):
            rk = torch.randn(
                (batch, step_s, d_idx), device=dev, dtype=torch.bfloat16, generator=gen
            )
            c = torch.randn(
                (batch, step_s, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            s = torch.randn(
                (batch, step_s, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen
            )
            torch._dynamo.mark_dynamic(rk, 1)
            torch._dynamo.mark_dynamic(c, 1)
            torch._dynamo.mark_dynamic(s, 1)
            nb_c = compiled_fn(rk, c, s, pos)
            nb_r = update_sparse_indexer_keys_reference_(
                rk,
                cache_ref,
                start_pos=pos,
                cos=c,
                sin=s,
                norm=layer_norm,
            )
            assert torch.equal(nb_c, nb_r)
            pos = pos + step_s
    assert counter.frame_count == 1
    written = int(pos[0].item()) // block_tokens
    _assert_cache_blocks_close(cache_c, cache_ref, 0, written, raw_dtype=torch.bfloat16)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("block_tokens", [1, 4], ids=["bt1", "bt4"])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.int8], ids=["bf16", "int8"])
def test_key_compression_layer_norm_cudagraph(
    block_tokens: int,
    cache_dtype: torch.dtype,
) -> None:
    """Verify CUDA Graph capture and replay with ``Norm.layer``."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(701 + block_tokens)
    batch, max_blocks, d_idx, rope_dim = 2, 32, 128, 64
    norm_w = torch.randn((d_idx,), device=dev, dtype=torch.float32, generator=gen) * 0.2 + 1.0
    norm_b = torch.randn((d_idx,), device=dev, dtype=torch.float32, generator=gen) * 0.3
    layer_norm = Norm.layer(norm_w, norm_b, eps=1e-5)

    g_cache = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16 if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
        device=dev,
    )
    g_raw = torch.randn((batch, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen)
    g_cos = torch.randn((batch, 4, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    g_sin = torch.randn((batch, 4, rope_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    g_pos = torch.tensor([0, 0], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        update_sparse_indexer_keys_(
            g_raw,
            g_cache,
            start_pos=g_pos,
            cos=g_cos,
            sin=g_sin,
            norm=layer_norm,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_nb = update_sparse_indexer_keys_(
                g_raw,
                g_cache,
                start_pos=g_pos,
                cos=g_cos,
                sin=g_sin,
                norm=layer_norm,
            )

        g_raw.copy_(
            torch.randn((batch, 4, d_idx), device=dev, dtype=torch.bfloat16, generator=gen) + 3.0
        )
        g_pos.copy_(torch.tensor([4, 4], dtype=torch.int32, device=dev))
        graph.replay()
        torch.cuda.synchronize()

    assert torch.equal(g_nb, torch.full((batch,), 8 // block_tokens, dtype=torch.int32, device=dev))
    ref_step_cache = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16 if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=cache_dtype,
        tail_dtype=torch.bfloat16,
        device=dev,
    )
    update_sparse_indexer_keys_reference_(
        g_raw,
        ref_step_cache,
        start_pos=4,
        cos=g_cos,
        sin=g_sin,
        norm=layer_norm,
    )
    _assert_cache_blocks_close(
        g_cache,
        ref_step_cache,
        4 // block_tokens,
        8 // block_tokens,
        raw_dtype=torch.bfloat16,
    )

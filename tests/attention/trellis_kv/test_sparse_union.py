"""Per-query sparse routing, QSA end-to-end, and sparse block-union decode tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.attention import (
    SparseIndexerKeyCache,
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    sparse_indexer_topk,
    trellis_attention,
    update_sparse_indexer_keys_,
)
from piper_kernels.attention._trellis_kv.reference import trellis_kv_attention_reference

from ._helpers import (
    OPCHECK_UTILS,
    REQUIRE_TRELLIS_KV_GPU,
    SPARSE_BLOCK_TOKENS,
    assert_sparse_parity,
    cosine_sim,
    make_peaky_query,
    make_structured_kv,
)

_BF16, _FP32, _I32 = torch.bfloat16, torch.float32, torch.int32


def _i32(data: Any, dev: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=_I32, device=dev)


def _full_i32(shape: tuple[int, ...], val: int, dev: torch.device) -> torch.Tensor:
    return torch.full(shape, val, dtype=_I32, device=dev)


def _make_frozen_pool_and_pt(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    batch: int = 2,
    page_tokens: int = 64,
    bpw: int = 4,
    seed: int = 0,
    device: torch.device,
    poison_page0: bool = False,
) -> tuple[TrellisKVPagePool, torch.Tensor, torch.Tensor]:
    pool = TrellisKVPagePool.empty(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=bpw,
        value_bpw=bpw,
        device=device,
    )
    if poison_page0:
        pool.key_scale[0].fill_(float("nan"))
        pool.value_scale[0].fill_(float("nan"))
        valid = torch.arange(1, num_pages, dtype=_I32, device=device)
        k_raw, v_raw = make_structured_kv(
            num_pages - 1, kv_heads, page_tokens, head_dim, device=device, dtype=_BF16, seed=seed
        )
        freeze_trellis_kv_pages_(k_raw, v_raw, pool, valid)
        pt = _full_i32((batch, num_pages), -1, device)
        for b in range(batch):
            pt[b, 1:] = valid[torch.randperm(num_pages - 1, device=device)]
        return pool, k_raw, pt

    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=device, dtype=_BF16, seed=seed
    )
    pids = torch.arange(num_pages, dtype=_I32, device=device)
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, pids)
    return pool, k_raw, pids.unsqueeze(0).expand(batch, -1).contiguous()


def _assert_parity(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    pt: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    min_cos: float = 0.999,
    max_lse_err: float = 0.08,
    require_all_finite: bool = False,
    use_sparse_parity: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, lse = trellis_attention(q, pool, pt, num_pages, return_lse=True, **kwargs)
    ref, rlse = trellis_kv_attention_reference(q, pool, pt, num_pages, **kwargs)
    if use_sparse_parity:
        assert_sparse_parity(out, lse, ref, rlse)
    elif require_all_finite:
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()
        assert cosine_sim(out, ref) >= min_cos
        assert (lse - rlse).abs().max().item() <= max_lse_err
    else:
        valid = torch.isfinite(rlse)
        assert torch.equal(torch.isfinite(lse), valid)
        if valid.any():
            assert cosine_sim(out[valid], ref[valid]) >= min_cos
            assert (lse[valid] - rlse[valid]).abs().max().item() <= max_lse_err
        if (~valid).any():
            assert (out[~valid] == 0.0).all()
            assert (lse[~valid] == -float("inf")).all()
    return out, lse, ref, rlse


def _assert_sparse_opcheck(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    pt: torch.Tensor,
    bi: torch.Tensor,
    nb: torch.Tensor,
    *,
    num_pages: torch.Tensor | None = None,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    sinks: torch.Tensor | None = None,
    wl: int = -1,
    q_off: int | torch.Tensor | None = None,
) -> None:
    tk, tv, tl = tail if tail is not None else (None, None, None)
    q_off_t = q_off if isinstance(q_off, torch.Tensor) else None
    q_off_s = q_off if isinstance(q_off, int) else -1
    args = (
        q,
        *pool.buffers(),
        pt,
        num_pages,
        bi,
        nb,
        4,
        tk,
        tv,
        tl,
        sinks,
        None,
        True,
        wl,
        -1,
        q_off_t,
        q_off_s,
    )
    res = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_attention.default, args, test_utils=OPCHECK_UTILS
    )
    assert set(res.values()) == {"SUCCESS"}


def _capture_and_replay_sparse_graph(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    pt: torch.Tensor,
    bi_g: torch.Tensor,
    nb_g: torch.Tensor,
    off_g: torch.Tensor,
    *,
    window_left: int,
    steps: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, ...],
) -> None:
    dev = q.device
    kw: dict[str, Any] = {
        "block_indices": bi_g,
        "num_blocks": nb_g,
        "block_tokens": 4,
        "is_causal": True,
        "window_left": window_left,
        "query_offset": off_g,
    }
    out_g = torch.full_like(q, float("nan"))
    lse_g = torch.full(q.shape[:3], float("nan"), dtype=_FP32, device=dev)
    for _ in range(2):
        trellis_attention(q, pool, pt, return_lse=True, **kw)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_cap, l_cap = trellis_attention(q, pool, pt, return_lse=True, **kw)
        out_g.copy_(o_cap)
        lse_g.copy_(l_cap)
    for step in steps:
        if step is not None:
            bi_g.copy_(step[0])
            nb_g.copy_(step[1])
            off_g.copy_(step[2])
        graph.replay()
        torch.cuda.synchronize(dev)
        ref_g, rlse_g = trellis_kv_attention_reference(q, pool, pt, **kw)
        assert_sparse_parity(out_g, lse_g, ref_g, rlse_g)


def _build_mixed_union_overflow_routes(
    *,
    batch: int,
    kv_heads: int,
    seq_q: int,
    max_blocks: int,
    total_blks: int,
    per_head: bool,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-query sparse routes mixing union, overflow fallback, duplicates, and sentinels."""
    shape = (batch, seq_q, kv_heads, max_blocks) if per_head else (batch, seq_q, max_blocks)
    bi = torch.empty(shape, dtype=_I32, device=dev)
    nb = _full_i32((batch, seq_q), max_blocks, dev)

    base_hi = torch.arange(20, 20 + max_blocks, dtype=_I32, device=dev)
    for sq in range(seq_q):
        bi[:, sq, ...] = (base_hi + (sq % 3)) % total_blks

    # Force 0% overlap (union > u_cap -> MODE 0 fallback); for per_head, overflow ONLY head 0.
    ov_start = 8 if seq_q < 64 else 16
    base_d = torch.arange(max_blocks, dtype=_I32, device=dev)
    for b_idx in range(batch):
        for sq in range(ov_start, min(seq_q, ov_start + 16)):
            disjoint = (base_d + (sq - ov_start) * max_blocks + b_idx * 17) % total_blks
            if per_head:
                bi[b_idx, sq, 0, :] = disjoint
            else:
                bi[b_idx, sq, :] = disjoint

    dup_base = [27, 27, 27, 23, -1, total_blks + 50, 27, 23, 22, -5, 27, 23]
    dup_row = _i32([dup_base[i % len(dup_base)] for i in range(max_blocks)], dev)
    bi[0, 1, ...], bi[1, seq_q - 1, ...] = dup_row, dup_row.flip(0)
    nb[0, 0], nb[1, ov_start], nb[0, 2] = 0, 0, 5
    return bi, nb


def test_trellis_per_query_sparse_and_query_offset_meta_and_fake() -> None:
    """Validate 2-D num_blocks, 3-D/4-D per-query routes, and query_offset on meta and Fake."""
    meta = torch.device("meta")

    def _e(shape: tuple[Any, ...], dev: torch.device, dtype: torch.dtype = _I32) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=dev)

    pool = TrellisKVPagePool.empty(8, 2, 128, page_tokens=16, device=meta)
    q = _e((2, 4, 8, 128), meta, _BF16)
    pt, nb_2d = _e((2, 8), meta), _e((2, 4), meta)
    out_3d, lse_3d = trellis_attention(
        q,
        pool,
        pt,
        block_indices=_e((2, 4, 16), meta),
        num_blocks=nb_2d,
        block_tokens=4,
        query_offset=64,
        is_causal=True,
        return_lse=True,
    )
    assert (out_3d.shape, out_3d.device.type, lse_3d.shape, lse_3d.dtype) == (
        q.shape,
        "meta",
        (2, 4, 8),
        _FP32,
    )

    out_4d = trellis_attention(
        q,
        pool,
        None,
        block_indices=_e((2, 4, 2, 16), meta),
        num_blocks=nb_2d,
        block_tokens=4,
        query_offset=_e((2,), meta),
        is_causal=False,
        window_left=32,
        window_right=8,
    )
    out_sh = trellis_attention(
        q,
        pool,
        pt,
        block_indices=_e((2, 1, 2, 16), meta),
        num_blocks=_e((2, 1), meta),
        block_tokens=4,
    )
    out_hb = trellis_attention(q, pool, pt, block_indices=_e((2, 4, 1, 16), meta), block_tokens=1)
    for out_m in (out_4d, out_sh, out_hb):
        assert (out_m.shape, out_m.device.type) == (q.shape, "meta")

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        fdev = torch.device("cuda")
        sym_q = shape_env.create_unbacked_symint()
        sym_off = shape_env.create_unbacked_symint()
        torch._check(sym_q >= 1)
        torch._check(sym_off >= 0)
        pool_f = TrellisKVPagePool.empty(8, 2, 256, device=fdev)
        q_f = _e((2, sym_q, 16, 256), fdev, _BF16)
        bi_f, nb_f = _e((2, sym_q, 32), fdev), _e((2, sym_q), fdev)
        out_f, lse_f = trellis_attention(
            q_f,
            pool_f,
            _e((2, 8), fdev),
            block_indices=bi_f,
            num_blocks=nb_f,
            block_tokens=4,
            query_offset=sym_off,
            is_causal=True,
            return_lse=True,
        )
        assert (out_f.shape, lse_f.shape) == (q_f.shape, (2, sym_q, 16))


@pytest.mark.parametrize("dev_name", ["meta", "cpu"])
def test_trellis_per_query_sparse_and_query_offset_rejections(dev_name: str) -> None:
    """Validate error rejections for per-query sparse routes and query_offset."""
    dev = torch.device(dev_name)

    def _e(*shape: int, dtype: torch.dtype = _I32) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=dev)

    pool = TrellisKVPagePool.empty(8, 2, 128, page_tokens=16, device=dev)
    q, pt = _e(2, 4, 8, 128, dtype=_BF16), _e(2, 8)
    bi_3d, bi_4d, nb_2d = _e(2, 4, 16), _e(2, 4, 2, 16), _e(2, 4)
    q_off, np_1d = _e(2), _e(2)
    sp: dict[str, Any] = {"block_indices": bi_3d, "num_blocks": nb_2d, "block_tokens": 4}

    def _bad(
        match: str, *, exc: type[Exception] = ValueError, np_arg: Any = None, **kw: Any
    ) -> None:
        with pytest.raises(exc, match=match):
            trellis_attention(q, pool, pt, np_arg, **kw)

    if dev.type == "cpu":
        _bad("requires a supported CUDA or ROCm GPU", **{**sp, "query_offset": 0})
    _bad("query_offset is only supported", np_arg=np_1d, query_offset=0)
    _bad("query_offset must be >= 0", **{**sp, "query_offset": -1})
    _bad("query_offset must be an integer", exc=TypeError, **{**sp, "query_offset": True})
    _bad("query_offset must have shape", **{**sp, "query_offset": _e(2, 1)})
    _bad("query_offset must use int32", **{**sp, "query_offset": _e(2, dtype=torch.int64)})
    _bad("query_offset must be contiguous", **{**sp, "query_offset": _e(4)[::2]})
    _bad("num_blocks must have shape", **{**sp, "num_blocks": _e(2, 3)})
    _bad("num_blocks last dimension must be contiguous", **{**sp, "num_blocks": _e(2, 8)[:, ::2]})
    _bad("num_blocks must have 2 dims", block_indices=bi_4d, num_blocks=_e(2), block_tokens=4)
    _bad(r"3 dims .* or 4 dims", **{**sp, "block_indices": _e(2, 16)})
    _bad("3-D block_indices must have shape", **{**sp, "block_indices": _e(2, 3, 16)})
    _bad("4-D block_indices must have shape", **{**sp, "block_indices": _e(2, 4, 3, 16)})

    bad_args = (
        q,
        *pool.buffers(),
        pt,
        None,
        bi_3d,
        nb_2d,
        4,
        None,
        None,
        None,
        None,
        None,
        True,
        -1,
        -1,
        q_off,
        16,
    )
    with pytest.raises(ValueError, match="query_offsets and query_offset_scalar must not both"):
        torch.ops.piper_kernels.trellis_attention.default(*bad_args)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "page_tokens", "kv_heads", "gqa", "seq_q", "per_head"),
    [
        (128, 4, 2, 6, 4, False),  # MODE 0, D=128, page_tokens=4, 3-D per-query
        (128, 16, 2, 6, 4, False),  # MODE 0, D=128, 3-D per-query
        (128, 32, 2, 8, 5, True),  # MODE 0, D=128, 4-D per-head per-query
        (256, 4, 2, 6, 4, True),  # MODE 0, D=256, page_tokens=4, 4-D per-head per-query
        (256, 64, 2, 12, 4, False),  # FlashNext MTP Q=4 (MODE 0)
        (256, 64, 2, 8, 17, False),  # Qwen4-35B chunked prefill Q=17 (MODE 0)
        (256, 16, 2, 6, 3, True),  # Qwen4-27B 4-D per-head per-query
        (256, 64, 1, 24, 3, False),  # MODE 1 (GQA > 16), per-query sparse
        (128, 4, 1, 24, 3, True),  # MODE 1 D=128, page_tokens=4, 4-D per-query
        (128, 16, 1, 24, 3, True),  # MODE 1 D=128 (GQA > 16), 4-D per-query
    ],
)
def test_trellis_per_query_sparse_and_query_offset_accuracy(
    head_dim: int, page_tokens: int, kv_heads: int, gqa: int, seq_q: int, per_head: bool
) -> None:
    """Verify per-query 3-D/4-D sparse routes, query_offset causal/window masking, tail, sinks."""
    dev = torch.device("cuda")
    torch.manual_seed(101 + head_dim + page_tokens + gqa + seq_q)
    blks_per_page = page_tokens // SPARSE_BLOCK_TOKENS
    total_blks, q_heads = 16 * blks_per_page, kv_heads * gqa
    pool, k_raw, pt = _make_frozen_pool_and_pt(
        16, kv_heads, head_dim, page_tokens=page_tokens, seed=107, device=dev, poison_page0=True
    )

    max_blocks = min(28, total_blks)
    bi_shape = (2, seq_q, kv_heads, max_blocks) if per_head else (2, seq_q, max_blocks)
    bi = torch.randint(-1, total_blks + 2, bi_shape, device=dev, dtype=_I32)
    nb = torch.randint(0, max_blocks + 1, (2, seq_q), dtype=_I32, device=dev)
    nb[0, 0] = 0
    q = make_peaky_query(k_raw, 2, q_heads, seq_q, seed=109)
    tk = torch.randn((2, 12, kv_heads, head_dim), device=dev, dtype=_BF16)
    sinks = torch.randn((q_heads,), device=dev, dtype=_FP32) * 0.5

    # 1. Tensor query_offset + causal + sliding window_left + live tail + sinks.
    _assert_parity(
        q,
        pool,
        pt,
        _full_i32((2,), 16, dev),
        block_indices=bi,
        num_blocks=nb,
        block_tokens=SPARSE_BLOCK_TOKENS,
        tail_key=tk,
        tail_value=torch.randn_like(tk),
        tail_len=_i32([9, 0], dev),
        sinks=sinks,
        is_causal=True,
        window_left=64,
        query_offset=_i32([total_blks * 4 - seq_q - 2, 10], dev),
        require_all_finite=True,
    )
    # 2. Scalar query_offset + physical addressing (page_table=None) + window_right (non-causal).
    bi_phys = torch.where(bi < blks_per_page, blks_per_page, bi)
    _assert_parity(
        q,
        pool,
        block_indices=bi_phys,
        num_blocks=nb,
        block_tokens=SPARSE_BLOCK_TOKENS,
        is_causal=False,
        window_left=48,
        window_right=5,
        query_offset=blks_per_page * 4 + 3,
    )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_broadcast_dims_and_shared_route_causal_offset() -> None:
    """Verify 3-D/4-D broadcast dims, open 4-token block causal masking, and shared+offset."""
    dev = torch.device("cuda")
    torch.manual_seed(202)
    pool, k_raw, _ = _make_frozen_pool_and_pt(
        4, 2, 128, batch=1, page_tokens=16, seed=203, device=dev
    )

    # 1. Explicit 4-D shared-query per-head [1, 1, 2, 4] vs 3-D [1, 2, 4] vs 4-D head-bcast.
    q = make_peaky_query(k_raw, 1, 8, 2, seed=204)
    bi_pq, nb_pq = _i32([[[0, 1, 2, 3], [8, 9, 10, 11]]], dev), _i32([[4, 4]], dev)
    strict = {"block_tokens": 4, "min_cos": 0.9999, "max_lse_err": 0.05, "require_all_finite": True}
    out_ph, _, _, _ = _assert_parity(
        q, pool, block_indices=bi_pq.unsqueeze(1), num_blocks=_i32([[4]], dev), **strict
    )
    out_pq, lse_pq, _, _ = _assert_parity(q, pool, block_indices=bi_pq, num_blocks=nb_pq, **strict)
    out_b1, lse_b1 = trellis_attention(
        q,
        pool,
        None,
        block_indices=bi_pq.unsqueeze(2),
        num_blocks=nb_pq,
        block_tokens=4,
        return_lse=True,
    )
    assert torch.equal(out_b1, out_pq)
    assert torch.equal(lse_b1, lse_pq)
    assert not torch.allclose(out_ph, out_pq, atol=1e-2)

    # 2. Shared-query [B, 1, K] with seq_q=4 & query_offset=5, plus negative offset masking.
    q4 = make_peaky_query(k_raw, 1, 8, 4, seed=205)
    bi_sh, nb_sh = _i32([[[0, 1, 2]]], dev), _i32([[3]], dev)
    _assert_parity(
        q4, pool, block_indices=bi_sh, num_blocks=nb_sh, is_causal=True, query_offset=5, **strict
    )
    out_neg, lse_neg = trellis_attention(
        q4,
        pool,
        None,
        block_indices=bi_sh,
        num_blocks=nb_sh,
        block_tokens=4,
        is_causal=True,
        query_offset=_i32([-10], dev),
        return_lse=True,
    )
    assert (out_neg == 0.0).all()
    assert (lse_neg == -float("inf")).all()

    # 3. Higher bpw (5 & 6 bpw) windowed sparse on D=256 exercises STREAM_SPARSE_WIN path.
    for bpw in (5, 6):
        pool_hi, kh, _ = _make_frozen_pool_and_pt(
            2, 2, 256, batch=1, page_tokens=16, bpw=bpw, seed=210 + bpw, device=dev
        )
        qh, nbh = make_peaky_query(kh, 1, 16, 4, seed=220 + bpw), _i32([[6, 5, 4, 6]], dev)
        for bt_hi in (1, 4):
            bih = torch.randint(0, 32 // bt_hi, (1, 4, 6), dtype=_I32, device=dev)
            _assert_parity(
                qh,
                pool_hi,
                block_indices=bih,
                num_blocks=nbh,
                block_tokens=bt_hi,
                is_causal=True,
                window_left=16,
                query_offset=20,
                max_lse_err=0.06,
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_qwen4_qsa_end_to_end_prefill_mtp_and_decode() -> None:
    """End-to-end Qwen4 QSA flow: SparseIndexerKeyCache + topk -> TrellisKVPagePool."""
    dev = torch.device("cuda")
    torch.manual_seed(303)
    pool = TrellisKVPagePool.empty(4, 2, 256, device=dev)
    idx_cache = SparseIndexerKeyCache.empty(
        batch_size=1,
        max_blocks=72,
        head_dim=128,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=64,
        device=dev,
        dtype=torch.int8,
    )
    cos = torch.ones((1, 128, 64), device=dev, dtype=_BF16)
    sin = torch.zeros((1, 128, 64), device=dev, dtype=_BF16)
    pt, np_pre = _i32([[0, 1, 2, 3]], dev), _i32([4], dev)

    with torch.inference_mode():
        k_pre, v_pre = make_structured_kv(2, 2, 64, 256, device=dev, dtype=_BF16, seed=304)
        freeze_trellis_kv_pages_(k_pre, v_pre, pool, _i32([0, 1], dev))
        num_idx_blks = update_sparse_indexer_keys_(
            torch.randn((1, 128, 128), device=dev, dtype=_BF16), idx_cache, cos=cos, sin=sin
        )

        def _topk(q_len: int, q_off: int) -> tuple[torch.Tensor, torch.Tensor]:
            q_idx = torch.randn((1, q_len, 4, 128), device=dev, dtype=_BF16)
            return sparse_indexer_topk(
                q_idx,
                idx_cache.pooled_keys,
                top_k=16,
                block_tokens=4,
                is_causal=True,
                query_offset=q_off,
                num_key_blocks=num_idx_blks,
                key_scales=idx_cache.key_scales,
            )

        # Stage 1: Chunked sparse prefill (Q=16 at positions 112..127 with open-group block).
        blk_ids, blk_cnts = _topk(16, 112)
        own_blk = ((torch.arange(16, device=dev, dtype=_I32) + 112) // 4).view(1, 16, 1)
        _assert_parity(
            make_peaky_query(k_pre, 1, 12, 16, seed=305),
            pool,
            pt,
            block_indices=torch.cat([blk_ids, own_blk], dim=-1),
            num_blocks=blk_cnts + 1,
            block_tokens=4,
            is_causal=True,
            query_offset=112,
            max_lse_err=0.06,
            require_all_finite=True,
        )

        # Stages 2 & 3: MTP verify (Q=4 at 128 -> accept 2) and decode (Q=1 at 130).
        spec_blks = update_sparse_indexer_keys_(
            torch.randn((1, 4, 128), device=dev, dtype=_BF16),
            idx_cache,
            start_pos=128,
            cos=cos[:, :4],
            sin=sin[:, :4],
        )
        assert int(spec_blks.item()) == 33
        tail_k = torch.randn((1, 16, 2, 256), device=dev, dtype=_BF16)
        tail_v = torch.randn_like(tail_k)
        for q_len, q_off, t_len, seed_q, do_upd in (
            (4, 128, 4, 306, False),
            (1, 130, 3, 307, True),
        ):
            if do_upd:
                k_dec = torch.randn((1, 1, 128), device=dev, dtype=_BF16)
                update_sparse_indexer_keys_(
                    k_dec, idx_cache, start_pos=130, cos=cos[:, :1], sin=sin[:, :1]
                )
            ids, cnts = _topk(q_len, q_off)
            q_cur = make_peaky_query(k_pre, 1, 12, q_len, seed=seed_q)
            _assert_parity(
                q_cur,
                pool,
                pt,
                np_pre,
                block_indices=ids,
                num_blocks=cnts,
                block_tokens=4,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=_i32([t_len], dev),
                is_causal=True,
                max_lse_err=0.06,
                require_all_finite=True,
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_per_query_sparse_compile_and_opcheck() -> None:
    """Verify opcheck and fullgraph dynamic torch.compile for per-query sparse + query_offset."""
    dev = torch.device("cuda:0")
    torch.manual_seed(404)
    with torch.inference_mode():
        pool, k_raw, pt = _make_frozen_pool_and_pt(8, 2, 256, seed=405, device=dev)
        q4 = make_peaky_query(k_raw, 2, 16, 4, seed=406)
        q6 = make_peaky_query(k_raw, 2, 16, 6, seed=407)
        bi4 = torch.randint(0, 128, (2, 4, 20), dtype=_I32, device=dev)
        nb4 = _full_i32((2, 4), 20, dev)
        bi6 = torch.randint(0, 128, (2, 6, 20), dtype=_I32, device=dev)
        nb6 = _full_i32((2, 6), 18, dev)
        q_off, np_t = _i32([120, 96], dev), _full_i32((2,), 8, dev)
        tk = torch.randn((2, 16, 2, 256), device=dev, dtype=_BF16)
        tv = torch.randn_like(tk)
        tl = _i32([7, 11], dev)
        sinks = torch.randn((16,), device=dev, dtype=_FP32)

        _assert_sparse_opcheck(
            q4,
            pool,
            pt,
            bi4,
            nb4,
            num_pages=np_t,
            tail=(tk, tv, tl),
            sinks=sinks,
            wl=64,
            q_off=q_off,
        )
        _assert_sparse_opcheck(q4, pool, pt, bi4, nb4, q_off=100)

        t_kw: dict[str, Any] = {
            "block_tokens": 4,
            "tail_key": tk,
            "tail_value": tv,
            "tail_len": tl,
            "sinks": sinks,
            "is_causal": True,
            "window_left": 64,
        }
        counter_t = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter_t, fullgraph=True, dynamic=True)
        def _comp_t(q_i: torch.Tensor, bi_i: torch.Tensor, nb_i: torch.Tensor, off_i: torch.Tensor):
            return trellis_attention(
                q_i,
                pool,
                pt,
                np_t,
                block_indices=bi_i,
                num_blocks=nb_i,
                query_offset=off_i,
                return_lse=True,
                **t_kw,
            )

        for q_i, bi_i, nb_i in ((q4, bi4, nb4), (q6, bi6, nb6)):
            out_c, lse_c = _comp_t(q_i, bi_i, nb_i, q_off)
            ref_c, rlse_c = trellis_kv_attention_reference(
                q_i, pool, pt, np_t, block_indices=bi_i, num_blocks=nb_i, query_offset=q_off, **t_kw
            )
            assert cosine_sim(out_c, ref_c) >= 0.999
            assert (lse_c - rlse_c).abs().max().item() <= 0.06
        assert counter_t.frame_count == 1

        counter_s = CompileCounterWithBackend("inductor")
        s_kw: dict[str, Any] = {"block_tokens": 4, "is_causal": True}

        @torch.compile(backend=counter_s, fullgraph=True, dynamic=True)
        def _comp_s(q_i: torch.Tensor, bi_i: torch.Tensor, nb_i: torch.Tensor, off_s: int):
            return trellis_attention(
                q_i,
                pool,
                pt,
                block_indices=bi_i,
                num_blocks=nb_i,
                query_offset=off_s,
                return_lse=True,
                **s_kw,
            )

        for q_i, bi_i, nb_i, off_s in ((q4, bi4, nb4, 64), (q6, bi6, nb6, 96)):
            out_s, lse_s = _comp_s(q_i, bi_i, nb_i, off_s)
            ref_s, rlse_s = trellis_kv_attention_reference(
                q_i, pool, pt, block_indices=bi_i, num_blocks=nb_i, query_offset=off_s, **s_kw
            )
            assert cosine_sim(out_s, ref_s) >= 0.999
            assert (lse_s - rlse_s).abs().max().item() <= 0.06
        assert counter_s.frame_count == 1


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_per_query_sparse_graph_replay_and_non_current_gpu() -> None:
    """Verify CUDA/HIP Graph multi-replay and non-current GPU execution for per-query sparse."""
    dev = torch.device("cuda:0")
    torch.manual_seed(408)
    pool, k_raw, pt = _make_frozen_pool_and_pt(8, 2, 256, seed=409, device=dev)
    q = make_peaky_query(k_raw, 2, 16, 4, seed=410)
    bi_g = torch.randint(0, 128, (2, 4, 20), dtype=_I32, device=dev)
    nb_g, off_g = _full_i32((2, 4), 20, dev), _i32([120, 96], dev)

    with torch.inference_mode():
        step1 = (
            torch.randint(0, 128, bi_g.shape, dtype=_I32, device=dev),
            _i32([[12, 0, 19, 8], [15, 20, 7, 16]], dev),
            _i32([60, 110], dev),
        )
        _capture_and_replay_sparse_graph(
            q, pool, pt, bi_g, nb_g, off_g, window_left=64, steps=(None, step1)
        )
        if torch.cuda.device_count() >= 2:
            torch.cuda.set_device(0)
            dev1 = torch.device("cuda:1")
            pool1, k1, _ = _make_frozen_pool_and_pt(
                4, 2, 128, batch=1, page_tokens=16, seed=411, device=dev1
            )
            bi1 = torch.randint(0, 16, (1, 4, 8), dtype=_I32, device=dev1)
            _assert_parity(
                make_peaky_query(k1, 1, 8, 4, seed=412),
                pool1,
                block_indices=bi1,
                num_blocks=_full_i32((1, 4), 8, dev1),
                block_tokens=4,
                is_causal=True,
                query_offset=_i32([48], dev1),
                max_lse_err=0.06,
                require_all_finite=True,
            )
            assert torch.cuda.current_device() == 0


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "seq_q", "kv_heads", "gqa", "per_head", "with_window"),
    [
        (256, 27, 2, 8, False, True),
        (256, 133, 2, 6, True, True),
        (128, 131, 2, 12, False, False),
        (256, 19, 2, 8, True, False),
    ],
)
def test_trellis_sparse_block_union_exact_parity_and_overflow_fallback(
    head_dim: int, seq_q: int, kv_heads: int, gqa: int, per_head: bool, with_window: bool
) -> None:
    """Verify exact MODE 1 block-union, MODE 0 overflow fallback, and duplicate preservation."""
    dev = torch.device("cuda")
    torch.manual_seed(501 + seq_q + head_dim)
    q_heads = kv_heads * gqa
    pool, k_raw, pt = _make_frozen_pool_and_pt(32, kv_heads, head_dim, seed=502, device=dev)
    bi, nb = _build_mixed_union_overflow_routes(
        batch=2,
        kv_heads=kv_heads,
        seq_q=seq_q,
        max_blocks=12,
        total_blks=512,
        per_head=per_head,
        dev=dev,
    )
    extra_kw: dict[str, Any] = {}
    np_u: torch.Tensor | None = None
    if with_window:
        tk = torch.randn((2, 16, kv_heads, head_dim), device=dev, dtype=_BF16) * 0.2
        np_u = _full_i32((2,), 32, dev)
        extra_kw = {
            "tail_key": tk,
            "tail_value": torch.randn_like(tk),
            "tail_len": _i32([11, 5], dev),
            "sinks": torch.linspace(-1.0, 0.5, q_heads, device=dev, dtype=_FP32),
            "window_left": 256,
            "query_offset": _i32([240, 180], dev),
        }

    with torch.inference_mode():
        q = make_peaky_query(k_raw, 2, q_heads, seq_q, seed=503)
        out, lse, ref, rlse = _assert_parity(
            q,
            pool,
            pt,
            np_u,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            is_causal=with_window,
            **extra_kw,
        )
    assert torch.isfinite(rlse).any()
    assert torch.isfinite(rlse[0, 1, :]).all()
    assert cosine_sim(out[0, 1, :, :], ref[0, 1, :, :]) >= 0.999
    assert (lse[0, 1, :] - rlse[0, 1, :]).abs().max().item() <= 0.08


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_block_union_graph_dynamic_overflow_replay() -> None:
    """Verify a single captured graph dynamically switches between union MODE 1 and MODE 0."""
    dev = torch.device("cuda:0")
    torch.manual_seed(511)
    pool, k_raw, pt = _make_frozen_pool_and_pt(32, 2, 256, seed=512, device=dev)
    q = make_peaky_query(k_raw, 2, 16, 32, seed=513)

    base = torch.arange(16, dtype=_I32, device=dev).view(1, 1, 16)
    q_rng = torch.arange(32, device=dev, dtype=_I32).view(1, 32, 1)
    bi_hi = ((base + q_rng) % 512).expand(2, -1, -1).contiguous()
    bi_zero = ((base + q_rng * 16) % 512).expand(2, -1, -1).contiguous()
    bi_mix = bi_hi.clone()
    bi_mix[:, 8:16, :] = bi_zero[:, 8:16, :]
    bi_mix[0, 1, :6] = _i32([5, 5, 5, 5, -1, 521], dev)

    nb_full = _full_i32((2, 32), 16, dev)
    nb_mix = torch.where(torch.arange(32, device=dev) == 3, 0, 16).expand(2, -1).to(_I32)
    off_init = _i32([240, 180], dev)
    steps = (
        (bi_hi, nb_full, off_init),
        (bi_zero, nb_full, _i32([1600, 1200], dev)),
        (bi_mix, nb_mix, _i32([500, 300], dev)),
    )
    with torch.inference_mode():
        _capture_and_replay_sparse_graph(
            q,
            pool,
            pt,
            bi_hi.clone(),
            nb_full.clone(),
            off_init.clone(),
            window_left=512,
            steps=steps,
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_block_union_compile_opcheck_and_1d_mode1() -> None:
    """Verify dynamic torch.compile across Q regimes, opcheck, and 1-D shared MODE 1."""
    dev = torch.device("cuda:0")
    torch.manual_seed(514)
    pool, k_raw, pt = _make_frozen_pool_and_pt(32, 2, 256, seed=515, device=dev)
    off_g = _i32([500, 300], dev)

    with torch.inference_mode():
        # 1. Native MODE 1 for shared-query sparse routes + query_offset (D=128 & D=256).
        pool128, k128, pt128 = _make_frozen_pool_and_pt(16, 2, 128, seed=516, device=dev)
        nb_1d, off_1d = _i32([[24], [19]], dev), _i32([600, 420], dev)
        for p_1d, pt_1d, k_src, blks_hi, seed_q in (
            (pool128, pt128, k128, 256, 517),
            (pool, pt, k_raw, 512, 518),
        ):
            bi_1d = torch.randint(0, blks_hi, (2, 1, 24), dtype=_I32, device=dev)
            q_1d = make_peaky_query(k_src, 2, 16, 129, seed=seed_q)
            _assert_parity(
                q_1d,
                p_1d,
                pt_1d,
                block_indices=bi_1d,
                num_blocks=nb_1d,
                block_tokens=4,
                is_causal=True,
                window_left=300,
                query_offset=off_1d,
                use_sparse_parity=True,
            )

        # 2. torch.compile(fullgraph=True, dynamic=True) across Q=8 -> Q=32 -> Q=132 -> Q=260.
        counter = CompileCounterWithBackend("inductor")
        base = torch.arange(16, dtype=_I32, device=dev).view(1, 1, 16)
        dyn_kw: dict[str, Any] = {"block_tokens": 4, "is_causal": True, "window_left": 512}

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _comp_union(
            q_i: torch.Tensor, bi_i: torch.Tensor, nb_i: torch.Tensor, off_i: torch.Tensor
        ):
            return trellis_attention(
                q_i,
                pool,
                pt,
                block_indices=bi_i,
                num_blocks=nb_i,
                query_offset=off_i,
                return_lse=True,
                **dyn_kw,
            )

        for dyn_q in (8, 32, 132, 260):
            q_d = make_peaky_query(k_raw, 2, 16, dyn_q, seed=520 + dyn_q)
            q_rng = torch.arange(dyn_q, device=dev, dtype=_I32).view(1, dyn_q, 1)
            bi_d = ((base + q_rng) % 512).expand(2, -1, -1).contiguous()
            nb_d = _full_i32((2, dyn_q), 16, dev)
            out_d, lse_d = _comp_union(q_d, bi_d, nb_d, off_g)
            ref_d, rlse_d = trellis_kv_attention_reference(
                q_d, pool, pt, block_indices=bi_d, num_blocks=nb_d, query_offset=off_g, **dyn_kw
            )
            assert_sparse_parity(out_d, lse_d, ref_d, rlse_d)
        assert counter.frame_count == 1

        # 3. opcheck on grouped union + overflow batch.
        q32 = make_peaky_query(k_raw, 2, 16, 32, seed=530)
        bi32, nb32 = _build_mixed_union_overflow_routes(
            batch=2, kv_heads=2, seq_q=32, max_blocks=12, total_blks=512, per_head=False, dev=dev
        )
        _assert_sparse_opcheck(q32, pool, pt, bi32, nb32, wl=512, q_off=off_g)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_bm256_mask32_dense_and_duplicate_overflow_parity(head_dim: int) -> None:
    """Verify BLOCK_M=256 (G_Q=32, 32-bit mask), dense prefill, 1-D shared, and 32/33-dup parity."""
    dev = torch.device("cuda")
    torch.manual_seed(600 + head_dim)
    pool, k_raw, pt = _make_frozen_pool_and_pt(8, 2, head_dim, seed=601 + head_dim, device=dev)
    np_t = _full_i32((2,), 8, dev)
    q = make_peaky_query(k_raw, 2, 16, 260, seed=602 + head_dim)

    with torch.inference_mode():
        for causal, wl in ((False, None), (True, 192)):
            _assert_parity(
                q, pool, pt, np_t, is_causal=causal, window_left=wl, use_sparse_parity=True
            )

        bi_1d = torch.randint(0, 128, (2, 1, 2, 32), dtype=_I32, device=dev)
        _assert_parity(
            q,
            pool,
            pt,
            block_indices=bi_1d,
            num_blocks=_full_i32((2, 1), 32, dev),
            block_tokens=4,
            is_causal=True,
            window_left=200,
            query_offset=200,
            use_sparse_parity=True,
        )

        bi_2d, nb_2d = _build_mixed_union_overflow_routes(
            batch=2, kv_heads=2, seq_q=260, max_blocks=12, total_blks=128, per_head=True, dev=dev
        )
        _assert_parity(
            q,
            pool,
            pt,
            block_indices=bi_2d,
            num_blocks=nb_2d,
            block_tokens=4,
            is_causal=True,
            window_left=256,
            query_offset=220,
            use_sparse_parity=True,
        )

        if head_dim == 256:
            q_dup = q[:, :32, :, :].contiguous()
            for n_dups in (32, 33):
                bi_dup = _full_i32((2, 32, 2, n_dups + 2), 3, dev)
                bi_dup[:, :, :, -2], bi_dup[:, :, :, -1] = 7, 11
                nb_dup = _full_i32((2, 32), n_dups + 2, dev)
                _assert_parity(
                    q_dup,
                    pool,
                    pt,
                    block_indices=bi_dup,
                    num_blocks=nb_dup,
                    block_tokens=4,
                    use_sparse_parity=True,
                )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("per_query", "seq_q", "max_blocks"),
    [
        (False, 20, 12),  # shared-block Triton union path
        (True, 256, 12),  # 32 KB LDS/SMEM hash union
        (True, 16, 1300),  # 64 KB SMEM/LDS hash union on NVIDIA & RDNA4
        (True, 16, 2600),  # MODE 0 sparse fallback on gfx1201 / bitonic union on NVIDIA
        (True, 32, 2600),  # > 5120 u_cap forces Triton per-query bitonic union (D=256)
    ],
)
def test_trellis_sparse_union_int64_window_saturation(
    per_query: bool, seq_q: int, max_blocks: int
) -> None:
    """Extreme int64 window/offset bounds must saturate without signed overflow in union kernels."""
    dev = torch.device("cuda")
    torch.manual_seed(9137 + seq_q + max_blocks)
    int64_max = (1 << 63) - 1
    head_dim = 256 if max_blocks == 2600 else 128
    pool = TrellisKVPagePool.empty(4, 2, head_dim, device=dev)
    k_raw = torch.randn((4, 64, 2, head_dim), dtype=_BF16, device=dev)
    v_raw = torch.randn((4, 64, 2, head_dim), dtype=_BF16, device=dev)
    pids = torch.arange(4, dtype=_I32, device=dev)
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, pids)
    pt = pids.unsqueeze(0).contiguous()

    q = torch.randn((1, seq_q, 8, head_dim), dtype=_BF16, device=dev) * 0.2
    if per_query:
        bi = _full_i32((1, seq_q, 2, max_blocks), -1, dev)
        bi[:, :, :, :12] = torch.arange(12, dtype=_I32, device=dev)
        nb = _full_i32((1, seq_q), 12, dev)
    else:
        bi = (
            torch.arange(12, dtype=_I32, device=dev)
            .view(1, 1, 1, 12)
            .expand(1, 1, 2, 12)
            .contiguous()
        )
        nb = _full_i32((1, 1), 12, dev)

    base_kw: dict[str, Any] = {
        "block_indices": bi,
        "num_blocks": nb,
        "block_tokens": SPARSE_BLOCK_TOKENS,
        "is_causal": False,
    }
    for q_off, wl, wr in (
        (1, None, int64_max),
        (int64_max, int64_max, int64_max),
        (int64_max, 10, None),
        (_i32([-100], dev), int64_max, int64_max),
    ):
        kw = {**base_kw, "window_left": wl, "window_right": wr, "query_offset": q_off}
        out, lse = trellis_attention(q, pool, pt, return_lse=True, **kw)
        ref, rlse = trellis_kv_attention_reference(q, pool, pt, **kw)
        if torch.isfinite(rlse).any():
            assert_sparse_parity(out, lse, ref, rlse)
        else:
            assert torch.equal(out, torch.zeros_like(out))
            assert torch.equal(lse, rlse)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(("head_dim", "gqa", "seq_q"), [(128, 2, 69), (128, 3, 47), (256, 2, 37)])
def test_trellis_sparse_mask32_low_gqa_and_shared_1d_parity(
    head_dim: int, gqa: int, seq_q: int
) -> None:
    """Verify G_Q in 17..32 (u32 mask) per-query union, overflow, and 1-D shared windowing."""
    dev = torch.device("cuda")
    torch.manual_seed(9200 + head_dim + gqa)
    pool, k_raw, pt = _make_frozen_pool_and_pt(32, 2, head_dim, seed=9201, device=dev)
    bi, nb = _build_mixed_union_overflow_routes(
        batch=2, kv_heads=2, seq_q=seq_q, max_blocks=12, total_blks=512, per_head=True, dev=dev
    )
    q_off = _i32([260, 190], dev)
    sp_base = {
        "block_tokens": SPARSE_BLOCK_TOKENS,
        "is_causal": True,
        "query_offset": q_off,
        "use_sparse_parity": True,
    }
    with torch.inference_mode():
        q = make_peaky_query(k_raw, 2, 2 * gqa, seq_q, seed=9202)
        _assert_parity(q, pool, pt, block_indices=bi, num_blocks=nb, window_left=256, **sp_base)
        if head_dim == 128 and gqa == 2:
            bi_1d = torch.randint(0, 512, (2, 1, 2, 48), dtype=_I32, device=dev)
            q_1d = make_peaky_query(k_raw, 2, 8, 133, seed=9203)
            _assert_parity(
                q_1d,
                pool,
                pt,
                block_indices=bi_1d,
                num_blocks=_i32([[48], [37]], dev),
                window_left=300,
                **sp_base,
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_union_hash_64k_and_probe_overflow_parity() -> None:
    """Exercise 64 KB (8192-slot) SMEM/LDS hash union: normal, u_cap overflow, probe overflow."""
    dev = torch.device("cuda")
    torch.manual_seed(9301)
    # 576 pages * 64 tok = 9216 blocks (> 8192 slots to saturate the 64 KB hash table).
    total_blks = 576 * 16
    pool, k_raw, pt = _make_frozen_pool_and_pt(576, 1, 256, batch=1, seed=9302, device=dev)
    q = make_peaky_query(k_raw, 1, 4, 48, seed=9303)

    bi = torch.empty((1, 48, 1536), dtype=_I32, device=dev)
    nb = _full_i32((1, 48), 1536, dev)
    base = torch.arange(1536, dtype=_I32, device=dev)
    for grp, stride in ((0, 8), (1, 330), (2, 576)):
        for sq in range(16):
            bi[0, grp * 16 + sq] = (base + sq * stride) % total_blks

    kw = {
        "block_indices": bi,
        "num_blocks": nb,
        "block_tokens": SPARSE_BLOCK_TOKENS,
        "is_causal": False,
    }
    with torch.inference_mode():
        with capture_triton_launches() as launches:
            out, lse = trellis_attention(q, pool, pt, return_lse=True, **kw)
        for expected in ("sparse_union_hash", "prefill_m1", "decode_m0"):
            assert any(expected in name for name in launches)
        ref, rlse = trellis_kv_attention_reference(q, pool, pt, **kw)
    assert_sparse_parity(out, lse, ref, rlse)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "gqa", "seq_q", "block_tokens", "max_blocks"),
    [
        (256, 16, 32, 1, 16),  # hash union + MODE 0 fallback at block_tokens=1, G_Q<=16
        (128, 2, 68, 1, 16),  # hash union + MODE 0 fallback at block_tokens=1, G_Q=32 (u32 mask)
        (256, 8, 32, 2, 16),  # block_tokens=2 (2 u32 mask words per block)
        (128, 4, 64, 8, 12),  # block_tokens=8 (8 u32 mask words per block)
        (256, 4, 16, 1, 2600),  # bitonic union fallback at block_tokens=1, num_blocks=None
    ],
)
def test_trellis_sparse_union_block_tokens_variants_and_none_num_blocks(
    head_dim: int, gqa: int, seq_q: int, block_tokens: int, max_blocks: int
) -> None:
    """Verify hash union, bitonic union, overflow fallback, and shared union across block_tokens."""
    dev = torch.device("cuda")
    torch.manual_seed(9400 + head_dim + gqa * 3 + block_tokens * 11 + max_blocks)
    total_blks = 32 * (64 // block_tokens)
    pool, k_raw, pt = _make_frozen_pool_and_pt(32, 2, head_dim, seed=9401, device=dev)
    q = make_peaky_query(k_raw, 2, 2 * gqa, seq_q, seed=9402)
    q_off = _i32([total_blks * block_tokens - seq_q, 240], dev)

    if max_blocks <= 32:
        bi, _ = _build_mixed_union_overflow_routes(
            batch=2,
            kv_heads=2,
            seq_q=seq_q,
            max_blocks=max_blocks,
            total_blks=total_blks,
            per_head=False,
            dev=dev,
        )
        bi[0, 0, :], bi[1, -1, -2:] = -1, -1
    else:
        bi = _full_i32((2, seq_q, max_blocks), -1, dev)
        b16 = torch.arange(16, dtype=_I32, device=dev).view(1, 1, 16)
        q_r = torch.arange(seq_q, dtype=_I32, device=dev).view(1, seq_q, 1)
        bi[:, :, :16] = (b16 + q_r) % total_blks

    with torch.inference_mode():
        _assert_parity(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=None,
            block_tokens=block_tokens,
            is_causal=True,
            window_left=256,
            query_offset=q_off,
            use_sparse_parity=True,
        )

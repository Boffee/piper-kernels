"""Per-query sparse routing, QSA end-to-end, and sparse block-union decode tests."""

from __future__ import annotations

import pytest
import torch
from _triton_inspection import record_triton_launches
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
from piper_kernels.attention._trellis_kv.reference import (
    trellis_kv_attention_reference,
)

from ._helpers import (
    OPCHECK_UTILS,
    REQUIRE_TRELLIS_KV_GPU,
    SPARSE_BLOCK_TOKENS,
    assert_sparse_parity,
    cosine_sim,
    make_peaky_query,
    make_structured_kv,
)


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
    bi = torch.empty(shape, dtype=torch.int32, device=dev)
    nb = torch.full((batch, seq_q), max_blocks, dtype=torch.int32, device=dev)

    # Blocks in [20..400] keep active entries AND straddle causal/window boundaries.
    base_hi = torch.arange(20, 20 + max_blocks, dtype=torch.int32, device=dev)
    for sq in range(seq_q):
        row_hi = (base_hi + (sq % 3)) % total_blks
        if per_head:
            bi[:, sq, :, :] = row_hi
        else:
            bi[:, sq, :] = row_hi

    # Force 0% overlap (union > u_cap -> MODE 0 fallback); for per_head, overflow ONLY head 0
    # so head 0 takes MODE 0 fallback while head 1 stays on MODE 1 union in the same group.
    ov_start = 8 if seq_q < 64 else 16
    ov_end = min(seq_q, ov_start + 16)
    for b_idx in range(batch):
        for sq in range(ov_start, ov_end):
            disjoint = (
                torch.arange(max_blocks, dtype=torch.int32, device=dev)
                + (sq - ov_start) * max_blocks
                + b_idx * 17
            ) % total_blks
            if per_head:
                bi[b_idx, sq, 0, :] = disjoint
            else:
                bi[b_idx, sq, :] = disjoint

    dup_base = [27, 27, 27, 23, -1, total_blks + 50, 27, 23, 22, -5, 27, 23]
    dup_row = torch.tensor(
        [dup_base[i % len(dup_base)] for i in range(max_blocks)],
        dtype=torch.int32,
        device=dev,
    )
    if per_head:
        bi[0, 1, :, :] = dup_row
        bi[1, seq_q - 1, :, :] = dup_row.flip(0)
    else:
        bi[0, 1, :] = dup_row
        bi[1, seq_q - 1, :] = dup_row.flip(0)
    nb[0, 0] = 0
    nb[1, ov_start] = 0
    nb[0, 2] = 5
    return bi, nb


def test_trellis_per_query_sparse_and_query_offset_meta_and_fake() -> None:
    """Validate 2-D num_blocks, 3-D/4-D per-query routes, and query_offset on meta and Fake."""
    meta = torch.device("meta")
    pool = TrellisKVPagePool.empty(8, 2, 128, page_tokens=16, key_bpw=4, value_bpw=4, device=meta)
    q = torch.empty((2, 4, 8, 128), dtype=torch.bfloat16, device=meta)
    pt = torch.empty((2, 8), dtype=torch.int32, device=meta)
    bi_3d = torch.empty((2, 4, 16), dtype=torch.int32, device=meta)
    bi_4d = torch.empty((2, 4, 2, 16), dtype=torch.int32, device=meta)
    nb_2d = torch.empty((2, 4), dtype=torch.int32, device=meta)
    q_off = torch.empty((2,), dtype=torch.int32, device=meta)

    out_3d, lse_3d = trellis_attention(
        q,
        pool,
        pt,
        block_indices=bi_3d,
        num_blocks=nb_2d,
        block_tokens=4,
        query_offset=64,
        is_causal=True,
        return_lse=True,
    )
    assert out_3d.shape == q.shape
    assert out_3d.device.type == "meta"
    assert lse_3d.shape == (2, 4, 8)
    assert lse_3d.dtype == torch.float32

    out_4d = trellis_attention(
        q,
        pool,
        None,
        block_indices=bi_4d,
        num_blocks=nb_2d,
        block_tokens=4,
        query_offset=q_off,
        is_causal=False,
        window_left=32,
        window_right=8,
    )
    assert out_4d.shape == q.shape
    assert out_4d.device.type == "meta"

    # Canonical 3-D/4-D broadcast shapes + optional num_blocks=None on meta (zero ambiguity).
    bi_shared_q_ph = torch.empty((2, 1, 2, 16), dtype=torch.int32, device=meta)
    bi_bcast_h = torch.empty((2, 4, 1, 16), dtype=torch.int32, device=meta)
    nb_shared_q = torch.empty((2, 1), dtype=torch.int32, device=meta)
    assert (
        trellis_attention(
            q, pool, pt, block_indices=bi_shared_q_ph, num_blocks=nb_shared_q, block_tokens=4
        ).shape
        == q.shape
    )
    assert trellis_attention(q, pool, pt, block_indices=bi_bcast_h, block_tokens=1).shape == q.shape

    # CUDA FakeTensorMode symbolic shape & SymInt query_offset tracing (no GPU needed)
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        fake_dev = torch.device("cuda")
        sym_q = shape_env.create_unbacked_symint()
        sym_off = shape_env.create_unbacked_symint()
        torch._check(sym_q >= 1)
        torch._check(sym_off >= 0)
        pool_f = TrellisKVPagePool.empty(
            8, 2, 256, page_tokens=64, key_bpw=4, value_bpw=4, device=fake_dev
        )
        q_f = torch.empty((2, sym_q, 16, 256), dtype=torch.bfloat16, device=fake_dev)
        pt_f = torch.empty((2, 8), dtype=torch.int32, device=fake_dev)
        bi_f = torch.empty((2, sym_q, 32), dtype=torch.int32, device=fake_dev)
        nb_f = torch.empty((2, sym_q), dtype=torch.int32, device=fake_dev)
        out_f, lse_f = trellis_attention(
            q_f,
            pool_f,
            pt_f,
            block_indices=bi_f,
            num_blocks=nb_f,
            block_tokens=4,
            query_offset=sym_off,
            is_causal=True,
            return_lse=True,
        )
        assert out_f.shape == q_f.shape
        assert lse_f.shape == (2, sym_q, 16)


@pytest.mark.parametrize("dev_name", ["meta", "cpu"])
def test_trellis_per_query_sparse_and_query_offset_rejections(dev_name: str) -> None:
    """Validate error rejections for per-query sparse routes and query_offset."""
    dev = torch.device(dev_name)
    pool = TrellisKVPagePool.empty(8, 2, 128, page_tokens=16, key_bpw=4, value_bpw=4, device=dev)
    q = torch.empty((2, 4, 8, 128), dtype=torch.bfloat16, device=dev)
    pt = torch.empty((2, 8), dtype=torch.int32, device=dev)
    bi_3d = torch.empty((2, 4, 16), dtype=torch.int32, device=dev)
    bi_4d = torch.empty((2, 4, 2, 16), dtype=torch.int32, device=dev)
    nb_2d = torch.empty((2, 4), dtype=torch.int32, device=dev)
    q_off = torch.empty((2,), dtype=torch.int32, device=dev)
    np_1d = torch.empty((2,), dtype=torch.int32, device=dev)

    if dev.type == "cpu":
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            trellis_attention(
                q, pool, pt, block_indices=bi_3d, num_blocks=nb_2d, block_tokens=4, query_offset=0
            )

    with pytest.raises(ValueError, match="query_offset is only supported"):
        trellis_attention(q, pool, pt, np_1d, query_offset=0)
    with pytest.raises(ValueError, match="query_offset must be >= 0"):
        trellis_attention(
            q, pool, pt, block_indices=bi_3d, num_blocks=nb_2d, block_tokens=4, query_offset=-1
        )
    with pytest.raises(TypeError, match="query_offset must be an integer"):
        trellis_attention(
            q, pool, pt, block_indices=bi_3d, num_blocks=nb_2d, block_tokens=4, query_offset=True
        )
    with pytest.raises(ValueError, match="query_offset must have shape"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=nb_2d,
            block_tokens=4,
            query_offset=torch.empty((2, 1), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match="query_offset must use int32"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=nb_2d,
            block_tokens=4,
            query_offset=torch.empty((2,), dtype=torch.int64, device=dev),
        )
    with pytest.raises(ValueError, match="query_offset must be contiguous"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=nb_2d,
            block_tokens=4,
            query_offset=torch.empty((4,), dtype=torch.int32, device=dev)[::2],
        )
    with pytest.raises(ValueError, match="num_blocks must have shape"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=torch.empty((2, 3), dtype=torch.int32, device=dev),
            block_tokens=4,
        )
    with pytest.raises(ValueError, match="num_blocks last dimension must be contiguous"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=torch.empty((2, 8), dtype=torch.int32, device=dev)[:, ::2],
            block_tokens=4,
        )
    with pytest.raises(ValueError, match="num_blocks must have 2 dims"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_4d,
            num_blocks=torch.empty((2,), dtype=torch.int32, device=dev),
            block_tokens=4,
        )
    with pytest.raises(ValueError, match=r"3 dims .* or 4 dims"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=torch.empty((2, 16), dtype=torch.int32, device=dev),
            num_blocks=nb_2d,
            block_tokens=4,
        )
    with pytest.raises(ValueError, match="3-D block_indices must have shape"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=torch.empty((2, 3, 16), dtype=torch.int32, device=dev),
            num_blocks=nb_2d,
            block_tokens=4,
        )
    with pytest.raises(ValueError, match="4-D block_indices must have shape"):
        trellis_attention(
            q,
            pool,
            pt,
            block_indices=torch.empty((2, 4, 3, 16), dtype=torch.int32, device=dev),
            num_blocks=nb_2d,
            block_tokens=4,
        )
    with pytest.raises(ValueError, match="query_offsets and query_offset_scalar must not both"):
        torch.ops.piper_kernels.trellis_attention.default(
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
    head_dim: int,
    page_tokens: int,
    kv_heads: int,
    gqa: int,
    seq_q: int,
    per_head: bool,
) -> None:
    """Verify per-query 3-D/4-D sparse routes, query_offset causal/window masking, tail, sinks."""
    dev = torch.device("cuda")
    torch.manual_seed(101 + head_dim + page_tokens + gqa + seq_q)
    num_pages = 16
    blks_per_page = page_tokens // SPARSE_BLOCK_TOKENS
    total_blks = num_pages * blks_per_page
    q_heads = kv_heads * gqa
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    # Poison page 0 to ensure invalid/masked block IDs never read page 0.
    pool.key_scale[0].fill_(float("nan"))
    pool.value_scale[0].fill_(float("nan"))
    valid_pids = torch.arange(1, num_pages, dtype=torch.int32, device=dev)
    k_raw, v_raw = make_structured_kv(
        num_pages - 1, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=107
    )
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, valid_pids)

    batch = 2
    max_blocks = min(28, total_blks)
    # Map logical page 0 -> -1 (invalid) and rest -> valid_pids
    pt = torch.full((batch, num_pages), -1, dtype=torch.int32, device=dev)
    for b in range(batch):
        perm = valid_pids[torch.randperm(num_pages - 1, device=dev)]
        pt[b, 1:] = perm

    if per_head:
        bi = torch.randint(-1, total_blks + 2, (batch, seq_q, kv_heads, max_blocks), device=dev)
    else:
        bi = torch.randint(-1, total_blks + 2, (batch, seq_q, max_blocks), device=dev)
    bi = bi.to(torch.int32)
    nb = torch.randint(0, max_blocks + 1, (batch, seq_q), dtype=torch.int32, device=dev)
    nb[0, 0] = 0  # exercise 0 active blocks for one query alongside active sibling queries

    q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=109)
    tk = torch.randn((batch, 12, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([9, 0], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), device=dev, dtype=torch.float32) * 0.5
    q_off_tensor = torch.tensor([total_blks * 4 - seq_q - 2, 10], dtype=torch.int32, device=dev)

    # 1. Tensor query_offset + causal + sliding window_left + live tail + sinks
    np_sp = torch.full((batch,), num_pages, dtype=torch.int32, device=dev)
    out, lse = trellis_attention(
        q,
        pool,
        pt,
        np_sp,
        block_indices=bi,
        num_blocks=nb,
        block_tokens=SPARSE_BLOCK_TOKENS,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        is_causal=True,
        window_left=64,
        query_offset=q_off_tensor,
        return_lse=True,
    )
    ref, rlse = trellis_kv_attention_reference(
        q,
        pool,
        pt,
        np_sp,
        block_indices=bi,
        num_blocks=nb,
        block_tokens=SPARSE_BLOCK_TOKENS,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        is_causal=True,
        window_left=64,
        query_offset=q_off_tensor,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert cosine_sim(out, ref) >= 0.999
    assert (lse - rlse).abs().max().item() <= 0.08

    # 2. Scalar query_offset + physical addressing (page_table=None) + window_right (non-causal)
    bi_phys = torch.where(bi < blks_per_page, blks_per_page, bi)  # avoid poisoned page 0
    out_p, lse_p = trellis_attention(
        q,
        pool,
        None,
        block_indices=bi_phys,
        num_blocks=nb,
        block_tokens=SPARSE_BLOCK_TOKENS,
        is_causal=False,
        window_left=48,
        window_right=5,
        query_offset=blks_per_page * 4 + 3,
        return_lse=True,
    )
    ref_p, rlse_p = trellis_kv_attention_reference(
        q,
        pool,
        None,
        block_indices=bi_phys,
        num_blocks=nb,
        block_tokens=SPARSE_BLOCK_TOKENS,
        is_causal=False,
        window_left=48,
        window_right=5,
        query_offset=blks_per_page * 4 + 3,
    )
    valid_rows = torch.isfinite(rlse_p)
    assert torch.equal(torch.isfinite(lse_p), valid_rows)
    if valid_rows.any():
        assert cosine_sim(out_p[valid_rows], ref_p[valid_rows]) >= 0.999
        assert (lse_p[valid_rows] - rlse_p[valid_rows]).abs().max().item() <= 0.08
    if (~valid_rows).any():
        assert (out_p[~valid_rows] == 0.0).all()
        assert (lse_p[~valid_rows] == -float("inf")).all()


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_broadcast_dims_and_shared_route_causal_offset() -> None:
    """Verify 3-D/4-D broadcast dims, open 4-token block causal masking, and shared+offset."""
    dev = torch.device("cuda")
    torch.manual_seed(202)
    kv_heads, gqa, head_dim, page_tokens = 2, 4, 128, 16
    q_heads = kv_heads * gqa
    num_pages = 4
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=203
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )

    # 1. Explicit 4-D shared-query per-head [1, 1, 2, 4] vs 3-D [1, 2, 4] vs 4-D head-bcast.
    q = make_peaky_query(k_raw, 1, q_heads, 2, seed=204)
    bi_pq = torch.tensor([[[0, 1, 2, 3], [8, 9, 10, 11]]], dtype=torch.int32, device=dev)
    bi_ph = bi_pq.unsqueeze(1)  # [1, 1, 2, 4]: shared across queries, per-KV-head
    out_ph, lse_ph = trellis_attention(
        q,
        pool,
        None,
        block_indices=bi_ph,
        num_blocks=torch.tensor([[4]], dtype=torch.int32, device=dev),
        block_tokens=4,
        return_lse=True,
    )
    ref_ph, rlse_ph = trellis_kv_attention_reference(
        q,
        pool,
        None,
        block_indices=bi_ph,
        num_blocks=torch.tensor([[4]], dtype=torch.int32, device=dev),
        block_tokens=4,
    )
    out_pq, lse_pq = trellis_attention(
        q,
        pool,
        None,
        block_indices=bi_pq,
        num_blocks=torch.tensor([[4, 4]], dtype=torch.int32, device=dev),
        block_tokens=4,
        return_lse=True,
    )
    ref_pq, rlse_pq = trellis_kv_attention_reference(
        q,
        pool,
        None,
        block_indices=bi_pq,
        num_blocks=torch.tensor([[4, 4]], dtype=torch.int32, device=dev),
        block_tokens=4,
    )
    out_b1, lse_b1 = trellis_attention(
        q,
        pool,
        None,
        block_indices=bi_pq.unsqueeze(2),
        num_blocks=torch.tensor([[4, 4]], dtype=torch.int32, device=dev),
        block_tokens=4,
        return_lse=True,
    )
    assert cosine_sim(out_ph, ref_ph) >= 0.9999
    assert (lse_ph - rlse_ph).abs().max().item() <= 0.05
    assert cosine_sim(out_pq, ref_pq) >= 0.9999
    assert (lse_pq - rlse_pq).abs().max().item() <= 0.05
    assert torch.equal(out_b1, out_pq)
    assert torch.equal(lse_b1, lse_pq)
    assert not torch.allclose(out_ph, out_pq, atol=1e-2)

    # 2. Shared-query [B, 1, K] + num_blocks [B, 1] with seq_q=4 and query_offset=5:
    #    block 1 holds tokens 4..7, so q=0..3 (pos 5..8) see 2, 3, 4, 4 tokens of block 1.
    q4 = make_peaky_query(k_raw, 1, q_heads, 4, seed=205)
    bi_shared = torch.tensor([[[0, 1, 2]]], dtype=torch.int32, device=dev)
    nb_shared = torch.tensor([[3]], dtype=torch.int32, device=dev)
    out_s, lse_s = trellis_attention(
        q4,
        pool,
        None,
        block_indices=bi_shared,
        num_blocks=nb_shared,
        block_tokens=4,
        is_causal=True,
        query_offset=5,
        return_lse=True,
    )
    ref_s, rlse_s = trellis_kv_attention_reference(
        q4,
        pool,
        None,
        block_indices=bi_shared,
        num_blocks=nb_shared,
        block_tokens=4,
        is_causal=True,
        query_offset=5,
    )
    assert cosine_sim(out_s, ref_s) >= 0.9999
    assert (lse_s - rlse_s).abs().max().item() <= 0.05

    # 3. Negative per-batch tensor query_offset masks all blocks cleanly (0.0 / -inf).
    neg_off = torch.tensor([-10], dtype=torch.int32, device=dev)
    out_neg, lse_neg = trellis_attention(
        q4,
        pool,
        None,
        block_indices=bi_shared,
        num_blocks=nb_shared,
        block_tokens=4,
        is_causal=True,
        query_offset=neg_off,
        return_lse=True,
    )
    assert (out_neg == 0.0).all()
    assert (lse_neg == -float("inf")).all()

    # 4. Higher bpw (5 & 6 bpw) windowed sparse on D=256 exercises STREAM_SPARSE_WIN path.
    for bpw in (5, 6):
        pool_hi = TrellisKVPagePool.empty(
            2, 2, 256, page_tokens=16, key_bpw=bpw, value_bpw=bpw, device=dev
        )
        kh, vh = make_structured_kv(2, 2, 16, 256, device=dev, dtype=torch.bfloat16, seed=210 + bpw)
        freeze_trellis_kv_pages_(
            kh, vh, pool_hi, torch.tensor([0, 1], dtype=torch.int32, device=dev)
        )
        qh = make_peaky_query(kh, 1, 16, 4, seed=220 + bpw)
        for bt_hi in (1, 4):
            bih = torch.randint(0, 32 // bt_hi, (1, 4, 6), dtype=torch.int32, device=dev)
            nbh = torch.tensor([[6, 5, 4, 6]], dtype=torch.int32, device=dev)
            oh, lh = trellis_attention(
                qh,
                pool_hi,
                None,
                block_indices=bih,
                num_blocks=nbh,
                block_tokens=bt_hi,
                is_causal=True,
                window_left=16,
                query_offset=20,
                return_lse=True,
            )
            rh, rlh = trellis_kv_attention_reference(
                qh,
                pool_hi,
                None,
                block_indices=bih,
                num_blocks=nbh,
                block_tokens=bt_hi,
                is_causal=True,
                window_left=16,
                query_offset=20,
            )
            assert cosine_sim(oh, rh) >= 0.999
            assert torch.equal(torch.isneginf(lh), torch.isneginf(rlh))
            finite = ~torch.isneginf(rlh)
            if finite.any():
                assert (lh[finite] - rlh[finite]).abs().max().item() <= 0.06


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_qwen4_qsa_end_to_end_prefill_mtp_and_decode() -> None:  # noqa: PLR0915
    """End-to-end Qwen4 QSA flow: SparseIndexerKeyCache + topk -> TrellisKVPagePool."""
    dev = torch.device("cuda")
    torch.manual_seed(303)
    batch, kv_heads, gqa, head_dim, page_tokens = 1, 2, 6, 256, 64
    q_heads = kv_heads * gqa
    block_tokens = 4
    top_k = 16
    h_idx, d_idx = 4, 128

    num_pages = 4  # 256 tokens = 64 4-token blocks
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    idx_cache = SparseIndexerKeyCache.empty(
        batch_size=batch,
        max_blocks=num_pages * (page_tokens // block_tokens) + 8,
        head_dim=d_idx,
        block_tokens=block_tokens,
        tail_ring_size=16,
        rope_dim=64,
        device=dev,
        dtype=torch.int8,
    )

    with torch.inference_mode():
        # Stage 1: Chunked sparse prefill — freeze 2 full pages (128 tokens) first, then route Q=16
        # queries at positions 112..127 using sparse_indexer_topk + open-group block + query_offset.
        k_pre, v_pre = make_structured_kv(
            2, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=304
        )
        freeze_trellis_kv_pages_(
            k_pre, v_pre, pool, torch.tensor([0, 1], dtype=torch.int32, device=dev)
        )
        raw_idx_k = torch.randn((batch, 128, d_idx), device=dev, dtype=torch.bfloat16)
        cos = torch.ones((1, 128, 64), device=dev, dtype=torch.bfloat16)
        sin = torch.zeros((1, 128, 64), device=dev, dtype=torch.bfloat16)
        num_idx_blks = update_sparse_indexer_keys_(raw_idx_k, idx_cache, cos=cos, sin=sin)

        q_chunk = 16
        q_off_pre = 128 - q_chunk
        q_idx_pre = torch.randn((batch, q_chunk, h_idx, d_idx), device=dev, dtype=torch.bfloat16)
        blk_ids, blk_cnts = sparse_indexer_topk(
            q_idx_pre,
            idx_cache.pooled_keys,
            top_k=top_k,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off_pre,
            num_key_blocks=num_idx_blks,
            key_scales=idx_cache.key_scales,
        )
        # Append each query's own 4-token group block so open-group causal tokens are included.
        own_blk = (
            (torch.arange(q_chunk, device=dev, dtype=torch.int32) + q_off_pre) // block_tokens
        ).view(1, q_chunk, 1)
        blk_ids_full = torch.cat([blk_ids, own_blk], dim=-1)
        blk_cnts_full = blk_cnts + 1
        # Place own_blk at position blk_cnts when blk_cnts < top_k (here all 16 slots are full).
        q_pre = make_peaky_query(k_pre, batch, q_heads, q_chunk, seed=305)
        pt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
        out_pre, lse_pre = trellis_attention(
            q_pre,
            pool,
            pt,
            block_indices=blk_ids_full,
            num_blocks=blk_cnts_full,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off_pre,
            return_lse=True,
        )
        ref_pre, rlse_pre = trellis_kv_attention_reference(
            q_pre,
            pool,
            pt,
            block_indices=blk_ids_full,
            num_blocks=blk_cnts_full,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=q_off_pre,
        )
        assert cosine_sim(out_pre, ref_pre) >= 0.999
        assert (lse_pre - rlse_pre).abs().max().item() <= 0.06

        # Stage 2: Sparse MTP verify (Q=4 speculative tokens at start_pos=128 -> accept 2)
        q_mtp_idx = torch.randn((batch, 4, h_idx, d_idx), device=dev, dtype=torch.bfloat16)
        raw_mtp_k = torch.randn((batch, 4, d_idx), device=dev, dtype=torch.bfloat16)
        spec_blks = update_sparse_indexer_keys_(
            raw_mtp_k, idx_cache, start_pos=128, cos=cos[:, :4], sin=sin[:, :4]
        )
        mtp_ids, mtp_cnts = sparse_indexer_topk(
            q_mtp_idx,
            idx_cache.pooled_keys,
            top_k=top_k,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=128,
            num_key_blocks=num_idx_blks,  # frozen pages only; speculative tokens stay in live tail
            key_scales=idx_cache.key_scales,
        )
        assert int(spec_blks.item()) == 33
        tail_k = torch.randn((batch, 16, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
        tail_v = torch.randn_like(tail_k)
        tail_len = torch.tensor([4], dtype=torch.int32, device=dev)
        np_pre = torch.tensor([4], dtype=torch.int32, device=dev)
        q_mtp = make_peaky_query(k_pre, batch, q_heads, 4, seed=306)
        out_mtp, lse_mtp = trellis_attention(
            q_mtp,
            pool,
            pt,
            np_pre,
            block_indices=mtp_ids,
            num_blocks=mtp_cnts,
            block_tokens=block_tokens,
            tail_key=tail_k,
            tail_value=tail_v,
            tail_len=tail_len,
            is_causal=True,
            return_lse=True,
        )
        ref_mtp, rlse_mtp = trellis_kv_attention_reference(
            q_mtp,
            pool,
            pt,
            np_pre,
            block_indices=mtp_ids,
            num_blocks=mtp_cnts,
            block_tokens=block_tokens,
            tail_key=tail_k,
            tail_value=tail_v,
            tail_len=tail_len,
            is_causal=True,
        )
        assert cosine_sim(out_mtp, ref_mtp) >= 0.999
        assert (lse_mtp - rlse_mtp).abs().max().item() <= 0.06

        # Accept 2 MTP tokens (pos -> 130) and run single-token decode (Q=1) with zero replay.
        raw_dec_k = torch.randn((batch, 1, d_idx), device=dev, dtype=torch.bfloat16)
        update_sparse_indexer_keys_(
            raw_dec_k,
            idx_cache,
            start_pos=130,
            cos=cos[:, :1],
            sin=sin[:, :1],
        )
        q_dec_idx = torch.randn((batch, 1, h_idx, d_idx), device=dev, dtype=torch.bfloat16)
        dec_ids, dec_cnts = sparse_indexer_topk(
            q_dec_idx,
            idx_cache.pooled_keys,
            top_k=top_k,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=130,
            num_key_blocks=num_idx_blks,
            key_scales=idx_cache.key_scales,
        )
        q_dec = make_peaky_query(k_pre, batch, q_heads, 1, seed=307)
        out_dec, lse_dec = trellis_attention(
            q_dec,
            pool,
            pt,
            np_pre,
            block_indices=dec_ids,
            num_blocks=dec_cnts,
            block_tokens=block_tokens,
            tail_key=tail_k,
            tail_value=tail_v,
            tail_len=torch.tensor([3], dtype=torch.int32, device=dev),
            is_causal=True,
            return_lse=True,
        )
        ref_dec, rlse_dec = trellis_kv_attention_reference(
            q_dec,
            pool,
            pt,
            np_pre,
            block_indices=dec_ids,
            num_blocks=dec_cnts,
            block_tokens=block_tokens,
            tail_key=tail_k,
            tail_value=tail_v,
            tail_len=torch.tensor([3], dtype=torch.int32, device=dev),
            is_causal=True,
        )
        assert cosine_sim(out_dec, ref_dec) >= 0.999
        assert (lse_dec - rlse_dec).abs().max().item() <= 0.06


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_per_query_sparse_compile_and_opcheck() -> None:
    """Verify opcheck and fullgraph dynamic torch.compile for per-query sparse + query_offset."""
    dev = torch.device("cuda:0")
    torch.manual_seed(404)
    with torch.inference_mode():
        pool = TrellisKVPagePool.empty(
            8, 2, 256, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
        )
        k_raw, v_raw = make_structured_kv(8, 2, 64, 256, device=dev, dtype=torch.bfloat16, seed=405)
        freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(8, dtype=torch.int32, device=dev))
        pt = torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0).expand(2, -1).contiguous()
        q = make_peaky_query(k_raw, 2, 16, 4, seed=406)
        bi = torch.randint(0, 128, (2, 4, 20), dtype=torch.int32, device=dev)
        nb = torch.full((2, 4), 20, dtype=torch.int32, device=dev)
        q_off = torch.tensor([120, 96], dtype=torch.int32, device=dev)
        tk = torch.randn((2, 16, 2, 256), device=dev, dtype=torch.bfloat16)
        tv = torch.randn_like(tk)
        tl = torch.tensor([7, 11], dtype=torch.int32, device=dev)
        np_t = torch.full((2,), 8, dtype=torch.int32, device=dev)
        sinks = torch.randn((16,), device=dev, dtype=torch.float32)

        res_t = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention.default,
            (
                q,
                *pool.buffers(),
                pt,
                np_t,
                bi,
                nb,
                4,
                tk,
                tv,
                tl,
                sinks,
                None,
                True,
                64,
                -1,
                q_off,
                -1,
            ),
            test_utils=OPCHECK_UTILS,
        )
        assert set(res_t.values()) == {"SUCCESS"}

        res_s = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention.default,
            (
                q,
                *pool.buffers(),
                pt,
                None,
                bi,
                nb,
                4,
                None,
                None,
                None,
                None,
                None,
                True,
                -1,
                -1,
                None,
                100,
            ),
            test_utils=OPCHECK_UTILS,
        )
        assert set(res_s.values()) == {"SUCCESS"}

        counter = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_sparse_tensor_off(
            q_in: torch.Tensor,
            bi_in: torch.Tensor,
            nb_in: torch.Tensor,
            off_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention(
                q_in,
                pool,
                pt,
                np_t,
                block_indices=bi_in,
                num_blocks=nb_in,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
                window_left=64,
                query_offset=off_in,
                return_lse=True,
            )

        out_c4, lse_c4 = _compiled_sparse_tensor_off(q, bi, nb, q_off)
        ref_c4, rlse_c4 = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            np_t,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            is_causal=True,
            window_left=64,
            query_offset=q_off,
        )
        assert cosine_sim(out_c4, ref_c4) >= 0.999
        assert (lse_c4 - rlse_c4).abs().max().item() <= 0.06
        q6 = make_peaky_query(k_raw, 2, 16, 6, seed=407)
        bi6 = torch.randint(0, 128, (2, 6, 20), dtype=torch.int32, device=dev)
        nb6 = torch.full((2, 6), 18, dtype=torch.int32, device=dev)
        out_c6, lse_c6 = _compiled_sparse_tensor_off(q6, bi6, nb6, q_off)
        ref_c6, rlse_c6 = trellis_kv_attention_reference(
            q6,
            pool,
            pt,
            np_t,
            block_indices=bi6,
            num_blocks=nb6,
            block_tokens=4,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            is_causal=True,
            window_left=64,
            query_offset=q_off,
        )
        assert cosine_sim(out_c6, ref_c6) >= 0.999
        assert (lse_c6 - rlse_c6).abs().max().item() <= 0.06
        assert counter.frame_count == 1

        # Also verify symbolic scalar int query_offset under dynamic=True without recompiling
        counter_s = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter_s, fullgraph=True, dynamic=True)
        def _compiled_sparse_scalar_off(
            q_in: torch.Tensor,
            bi_in: torch.Tensor,
            nb_in: torch.Tensor,
            off_s: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention(
                q_in,
                pool,
                pt,
                block_indices=bi_in,
                num_blocks=nb_in,
                block_tokens=4,
                is_causal=True,
                query_offset=off_s,
                return_lse=True,
            )

        out_s1, lse_s1 = _compiled_sparse_scalar_off(q, bi, nb, 64)
        out_s2, lse_s2 = _compiled_sparse_scalar_off(q6, bi6, nb6, 96)
        ref_s1, rlse_s1 = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            is_causal=True,
            query_offset=64,
        )
        ref_s2, rlse_s2 = trellis_kv_attention_reference(
            q6,
            pool,
            pt,
            block_indices=bi6,
            num_blocks=nb6,
            block_tokens=4,
            is_causal=True,
            query_offset=96,
        )
        assert cosine_sim(out_s1, ref_s1) >= 0.999
        assert (lse_s1 - rlse_s1).abs().max().item() <= 0.06
        assert cosine_sim(out_s2, ref_s2) >= 0.999
        assert (lse_s2 - rlse_s2).abs().max().item() <= 0.06
        assert counter_s.frame_count == 1


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_per_query_sparse_graph_replay_and_non_current_gpu() -> None:
    """Verify CUDA/HIP Graph multi-replay and non-current GPU execution for per-query sparse."""
    dev = torch.device("cuda:0")
    torch.manual_seed(408)
    pool = TrellisKVPagePool.empty(8, 2, 256, page_tokens=64, key_bpw=4, value_bpw=4, device=dev)
    k_raw, v_raw = make_structured_kv(8, 2, 64, 256, device=dev, dtype=torch.bfloat16, seed=409)
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(8, dtype=torch.int32, device=dev))
    pt = torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0).expand(2, -1).contiguous()
    q = make_peaky_query(k_raw, 2, 16, 4, seed=410)
    bi_g = torch.randint(0, 128, (2, 4, 20), dtype=torch.int32, device=dev)
    nb_g = torch.full((2, 4), 20, dtype=torch.int32, device=dev)
    off_g = torch.tensor([120, 96], dtype=torch.int32, device=dev)
    out_g = torch.empty_like(q)
    lse_g = torch.empty((2, 4, 16), dtype=torch.float32, device=dev)

    with torch.inference_mode():
        for _ in range(2):
            trellis_attention(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                is_causal=True,
                window_left=64,
                query_offset=off_g,
                return_lse=True,
            )
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                is_causal=True,
                window_left=64,
                query_offset=off_g,
                return_lse=True,
            )
            out_g.copy_(o_cap)
            lse_g.copy_(l_cap)
        for step in range(2):
            if step == 1:
                bi_g.copy_(torch.randint(0, 128, bi_g.shape, dtype=torch.int32, device=dev))
                nb_g.copy_(
                    torch.tensor([[12, 0, 19, 8], [15, 20, 7, 16]], dtype=torch.int32, device=dev)
                )
                off_g.copy_(torch.tensor([60, 110], dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_g, rlse_g = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                is_causal=True,
                window_left=64,
                query_offset=off_g,
            )
            valid_g = torch.isfinite(rlse_g)
            assert torch.equal(torch.isfinite(lse_g), valid_g)
            assert cosine_sim(out_g[valid_g], ref_g[valid_g]) >= 0.999
            assert (lse_g[valid_g] - rlse_g[valid_g]).abs().max().item() <= 0.08

        if torch.cuda.device_count() >= 2:
            torch.cuda.set_device(0)
            dev1 = torch.device("cuda:1")
            pool1 = TrellisKVPagePool.empty(
                4, 2, 128, page_tokens=16, key_bpw=4, value_bpw=4, device=dev1
            )
            k1, v1 = make_structured_kv(4, 2, 16, 128, device=dev1, dtype=torch.bfloat16, seed=411)
            freeze_trellis_kv_pages_(k1, v1, pool1, torch.arange(4, dtype=torch.int32, device=dev1))
            q1 = make_peaky_query(k1, 1, 8, 4, seed=412)
            bi1 = torch.randint(0, 16, (1, 4, 8), dtype=torch.int32, device=dev1)
            nb1 = torch.full((1, 4), 8, dtype=torch.int32, device=dev1)
            off1 = torch.tensor([48], dtype=torch.int32, device=dev1)
            out1, lse1 = trellis_attention(
                q1,
                pool1,
                None,
                block_indices=bi1,
                num_blocks=nb1,
                block_tokens=4,
                is_causal=True,
                query_offset=off1,
                return_lse=True,
            )
            assert torch.cuda.current_device() == 0
            ref1, rlse1 = trellis_kv_attention_reference(
                q1,
                pool1,
                None,
                block_indices=bi1,
                num_blocks=nb1,
                block_tokens=4,
                is_causal=True,
                query_offset=off1,
            )
            assert cosine_sim(out1, ref1) >= 0.999
            assert (lse1 - rlse1).abs().max().item() <= 0.06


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
    head_dim: int,
    seq_q: int,
    kv_heads: int,
    gqa: int,
    per_head: bool,
    with_window: bool,
) -> None:
    """Verify exact MODE 1 block-union, MODE 0 overflow fallback, and duplicate preservation."""
    dev = torch.device("cuda")
    torch.manual_seed(501 + seq_q + head_dim)
    batch, num_pages, page_tokens, max_blocks = 2, 32, 64, 12
    total_blks = num_pages * (page_tokens // 4)
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=502
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=503)
    bi, nb = _build_mixed_union_overflow_routes(
        batch=batch,
        kv_heads=kv_heads,
        seq_q=seq_q,
        max_blocks=max_blocks,
        total_blks=total_blks,
        per_head=per_head,
        dev=dev,
    )

    q_off = torch.tensor([240, 180], dtype=torch.int32, device=dev) if with_window else None
    win_left = 256 if with_window else None
    tk = (
        torch.randn((batch, 16, kv_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.2
        if with_window
        else None
    )
    tv = torch.randn_like(tk) if tk is not None else None
    tl = torch.tensor([11, 5], dtype=torch.int32, device=dev) if with_window else None
    np_u = torch.full((batch,), num_pages, dtype=torch.int32, device=dev) if with_window else None
    sinks = (
        torch.linspace(-1.0, 0.5, q_heads, device=dev, dtype=torch.float32) if with_window else None
    )

    with torch.inference_mode():
        out, lse = trellis_attention(
            q,
            pool,
            pt,
            np_u,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            is_causal=with_window,
            window_left=win_left,
            query_offset=q_off,
            return_lse=True,
        )
        ref, rlse = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            np_u,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            is_causal=with_window,
            window_left=win_left,
            query_offset=q_off,
        )

    valid = torch.isfinite(rlse)
    assert valid.any()
    assert torch.equal(torch.isfinite(lse), valid)
    assert (out[~valid] == 0.0).all()
    assert cosine_sim(out[valid], ref[valid]) >= 0.999
    assert (lse[valid] - rlse[valid]).abs().max().item() <= 0.08
    assert torch.isfinite(rlse[0, 1, :]).all()
    assert cosine_sim(out[0, 1, :, :], ref[0, 1, :, :]) >= 0.999
    assert (lse[0, 1, :] - rlse[0, 1, :]).abs().max().item() <= 0.08


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_block_union_graph_dynamic_overflow_replay() -> None:
    """Verify a single captured graph dynamically switches between union MODE 1 and MODE 0."""
    dev = torch.device("cuda:0")
    torch.manual_seed(511)
    batch, kv_heads, gqa, head_dim, num_pages, page_tokens = 2, 2, 8, 256, 32, 64
    q_heads, total_blks, seq_q, max_blocks = kv_heads * gqa, num_pages * 16, 32, 16

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=512
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=513)

    base = torch.arange(max_blocks, dtype=torch.int32, device=dev)
    q_rng = torch.arange(seq_q, device=dev, dtype=torch.int32).view(1, seq_q, 1)
    bi_hi = ((base.view(1, 1, max_blocks) + q_rng) % total_blks).expand(batch, -1, -1).contiguous()
    bi_zero = (
        ((base.view(1, 1, max_blocks) + q_rng * max_blocks) % total_blks)
        .expand(batch, -1, -1)
        .contiguous()
    )
    bi_mix = bi_hi.clone()
    bi_mix[:, 8:16, :] = bi_zero[:, 8:16, :]
    bi_mix[0, 1, :6] = torch.tensor([5, 5, 5, 5, -1, total_blks + 9], dtype=torch.int32, device=dev)

    bi_g = bi_hi.clone()
    nb_g = torch.full((batch, seq_q), max_blocks, dtype=torch.int32, device=dev)
    off_g = torch.tensor([240, 180], dtype=torch.int32, device=dev)
    out_g = torch.empty_like(q)
    lse_g = torch.empty((batch, seq_q, q_heads), dtype=torch.float32, device=dev)

    with torch.inference_mode():
        for _ in range(2):
            trellis_attention(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                is_causal=True,
                window_left=512,
                query_offset=off_g,
                return_lse=True,
            )
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                is_causal=True,
                window_left=512,
                query_offset=off_g,
                return_lse=True,
            )
            out_g.copy_(o_cap)
            lse_g.copy_(l_cap)

        nb_mix = (
            torch.where(torch.arange(seq_q, device=dev) == 3, 0, max_blocks)
            .expand(batch, -1)
            .to(torch.int32)
        )
        for bi_step, nb_step, off_step in (
            (
                bi_hi,
                torch.full_like(nb_g, max_blocks),
                torch.tensor([240, 180], dtype=torch.int32, device=dev),
            ),
            (
                bi_zero,
                torch.full_like(nb_g, max_blocks),
                torch.tensor([1600, 1200], dtype=torch.int32, device=dev),
            ),
            (bi_mix, nb_mix, torch.tensor([500, 300], dtype=torch.int32, device=dev)),
        ):
            bi_g.copy_(bi_step)
            nb_g.copy_(nb_step)
            off_g.copy_(off_step)
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_s, rlse_s = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                is_causal=True,
                window_left=512,
                query_offset=off_g,
            )
            valid_s = torch.isfinite(rlse_s)
            assert valid_s.any()
            assert torch.equal(torch.isfinite(lse_g), valid_s)
            assert cosine_sim(out_g[valid_s], ref_s[valid_s]) >= 0.999
            assert (lse_g[valid_s] - rlse_s[valid_s]).abs().max().item() <= 0.08


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_block_union_compile_opcheck_and_1d_mode1() -> None:
    """Verify dynamic torch.compile across Q regimes, opcheck, and 1-D shared MODE 1."""
    dev = torch.device("cuda:0")
    torch.manual_seed(514)
    batch, kv_heads, gqa, num_pages, page_tokens = 2, 2, 8, 32, 64
    q_heads, total_blks, max_blocks = kv_heads * gqa, num_pages * 16, 16

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, 256, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, 256, device=dev, dtype=torch.bfloat16, seed=515
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    off_g = torch.tensor([500, 300], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        # 1. Native MODE 1 for shared-query sparse routes + query_offset (D=128 & D=256).
        nb_1d = torch.tensor([[24], [19]], dtype=torch.int32, device=dev)
        off_1d = torch.tensor([600, 420], dtype=torch.int32, device=dev)
        for hd_1d in (128, 256):
            if hd_1d == 128:
                pool_1d = TrellisKVPagePool.empty(
                    16, kv_heads, 128, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
                )
                k128, v128 = make_structured_kv(
                    16, kv_heads, 64, 128, device=dev, dtype=torch.bfloat16, seed=516
                )
                freeze_trellis_kv_pages_(
                    k128, v128, pool_1d, torch.arange(16, dtype=torch.int32, device=dev)
                )
                pt_1d = (
                    torch.arange(16, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
                )
                q_1d = make_peaky_query(k128, batch, q_heads, 129, seed=517)
                bi_1d = torch.randint(0, 256, (batch, 1, 24), dtype=torch.int32, device=dev)
            else:
                pool_1d, pt_1d = pool, pt
                q_1d = make_peaky_query(k_raw, batch, q_heads, 129, seed=518)
                bi_1d = torch.randint(0, total_blks, (batch, 1, 24), dtype=torch.int32, device=dev)
            out_1d, lse_1d = trellis_attention(
                q_1d,
                pool_1d,
                pt_1d,
                block_indices=bi_1d,
                num_blocks=nb_1d,
                block_tokens=4,
                is_causal=True,
                window_left=300,
                query_offset=off_1d,
                return_lse=True,
            )
            ref_1d, rlse_1d = trellis_kv_attention_reference(
                q_1d,
                pool_1d,
                pt_1d,
                block_indices=bi_1d,
                num_blocks=nb_1d,
                block_tokens=4,
                is_causal=True,
                window_left=300,
                query_offset=off_1d,
            )
            assert_sparse_parity(out_1d, lse_1d, ref_1d, rlse_1d)

        # 2. torch.compile(fullgraph=True, dynamic=True) across Q=8 -> Q=32 -> Q=132 -> Q=260.
        counter = CompileCounterWithBackend("inductor")
        base = torch.arange(max_blocks, dtype=torch.int32, device=dev)

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_union_dyn(
            q_in: torch.Tensor, bi_in: torch.Tensor, nb_in: torch.Tensor, off_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention(
                q_in,
                pool,
                pt,
                block_indices=bi_in,
                num_blocks=nb_in,
                block_tokens=4,
                is_causal=True,
                window_left=512,
                query_offset=off_in,
                return_lse=True,
            )

        for dyn_q in (8, 32, 132, 260):
            q_d = make_peaky_query(k_raw, batch, q_heads, dyn_q, seed=520 + dyn_q)
            q_rng = torch.arange(dyn_q, device=dev, dtype=torch.int32).view(1, dyn_q, 1)
            bi_d = (
                ((base.view(1, 1, max_blocks) + q_rng) % total_blks)
                .expand(batch, -1, -1)
                .contiguous()
            )
            nb_d = torch.full((batch, dyn_q), max_blocks, dtype=torch.int32, device=dev)
            out_d, lse_d = _compiled_union_dyn(q_d, bi_d, nb_d, off_g)
            ref_d, rlse_d = trellis_kv_attention_reference(
                q_d,
                pool,
                pt,
                block_indices=bi_d,
                num_blocks=nb_d,
                block_tokens=4,
                is_causal=True,
                window_left=512,
                query_offset=off_g,
            )
            assert_sparse_parity(out_d, lse_d, ref_d, rlse_d)
        assert counter.frame_count == 1

        # 3. opcheck on grouped union + overflow batch.
        q32 = make_peaky_query(k_raw, batch, q_heads, 32, seed=530)
        bi32, nb32 = _build_mixed_union_overflow_routes(
            batch=batch,
            kv_heads=kv_heads,
            seq_q=32,
            max_blocks=12,
            total_blks=total_blks,
            per_head=False,
            dev=dev,
        )
        res_u = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention.default,
            (
                q32,
                *pool.buffers(),
                pt,
                None,
                bi32,
                nb32,
                4,
                None,
                None,
                None,
                None,
                None,
                True,
                512,
                -1,
                off_g,
                -1,
            ),
            test_utils=OPCHECK_UTILS,
        )
        assert set(res_u.values()) == {"SUCCESS"}


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_bm256_mask32_dense_and_duplicate_overflow_parity(head_dim: int) -> None:
    """Verify BLOCK_M=256 (G_Q=32, 32-bit mask), dense prefill, 1-D shared, and 32/33-dup parity."""
    dev = torch.device("cuda")
    torch.manual_seed(600 + head_dim)
    batch, kv_heads, gqa, page_tokens = 2, 2, 8, 64
    q_heads = kv_heads * gqa
    num_pages = 8
    total_blks = num_pages * (page_tokens // 4)
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages,
        kv_heads,
        page_tokens,
        head_dim,
        device=dev,
        dtype=torch.bfloat16,
        seed=601 + head_dim,
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    np_t = torch.full((batch,), num_pages, dtype=torch.int32, device=dev)
    seq_q = 260  # Exercises G_Q=32 / BLOCK_M=256 plus non-multiple-of-32 tail group (4 queries).
    q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=602 + head_dim)

    with torch.inference_mode():
        # 1. Dense prefill at BLOCK_M=256 (unbounded and causal + sliding window).
        for causal, wl in ((False, None), (True, 192)):
            out_d, lse_d = trellis_attention(
                q,
                pool,
                pt,
                num_pages=np_t,
                is_causal=causal,
                window_left=wl,
                return_lse=True,
            )
            ref_d, rlse_d = trellis_kv_attention_reference(
                q, pool, pt, num_pages=np_t, is_causal=causal, window_left=wl
            )
            assert_sparse_parity(out_d, lse_d, ref_d, rlse_d)

        # 2. Shared-query sparse with causal + sliding window at G_Q=32 (u32 mask).
        bi_1d = torch.randint(
            0, total_blks, (batch, 1, kv_heads, 32), dtype=torch.int32, device=dev
        )
        nb_1d = torch.full((batch, 1), 32, dtype=torch.int32, device=dev)
        out_1d, lse_1d = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_1d,
            num_blocks=nb_1d,
            block_tokens=4,
            is_causal=True,
            window_left=200,
            query_offset=200,
            return_lse=True,
        )
        ref_1d, rlse_1d = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi_1d,
            num_blocks=nb_1d,
            block_tokens=4,
            is_causal=True,
            window_left=200,
            query_offset=200,
        )
        assert_sparse_parity(out_1d, lse_1d, ref_1d, rlse_1d)

        # 3. Per-query sparse at Q=260 with mixed high-overlap + overflow groups + causal window.
        bi_2d, nb_2d = _build_mixed_union_overflow_routes(
            batch=batch,
            kv_heads=kv_heads,
            seq_q=seq_q,
            max_blocks=12,
            total_blks=total_blks,
            per_head=True,
            dev=dev,
        )
        out_2d, lse_2d = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi_2d,
            num_blocks=nb_2d,
            block_tokens=4,
            is_causal=True,
            window_left=256,
            query_offset=220,
            return_lse=True,
        )
        ref_2d, rlse_2d = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi_2d,
            num_blocks=nb_2d,
            block_tokens=4,
            is_causal=True,
            window_left=256,
            query_offset=220,
        )
        assert_sparse_parity(out_2d, lse_2d, ref_2d, rlse_2d)

        # 4. Per-query duplicate multiplicity boundary: 32 identical copies (fits hash table)
        #    and 33 identical copies (overflows 5-bit dup_idx -> zero-sync MODE 0 fallback).
        if head_dim == 256:
            q_dup = q[:, :32, :, :].contiguous()
            for n_dups in (32, 33):
                bi_dup = torch.full(
                    (batch, 32, kv_heads, n_dups + 2), 3, dtype=torch.int32, device=dev
                )
                bi_dup[:, :, :, -2] = 7
                bi_dup[:, :, :, -1] = 11
                nb_dup = torch.full((batch, 32), n_dups + 2, dtype=torch.int32, device=dev)
                out_dup, lse_dup = trellis_attention(
                    q_dup,
                    pool,
                    pt,
                    block_indices=bi_dup,
                    num_blocks=nb_dup,
                    block_tokens=4,
                    return_lse=True,
                )
                ref_dup, rlse_dup = trellis_kv_attention_reference(
                    q_dup, pool, pt, block_indices=bi_dup, num_blocks=nb_dup, block_tokens=4
                )
                assert_sparse_parity(out_dup, lse_dup, ref_dup, rlse_dup)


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
    batch, kv_heads, gqa, page_tokens, num_pages = 1, 2, 4, 64, 4
    total_blks = (num_pages * page_tokens) // SPARSE_BLOCK_TOKENS

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw = torch.randn(
        (num_pages, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=dev
    )
    v_raw = torch.randn(
        (num_pages, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=dev
    )
    page_ids = torch.arange(num_pages, dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, page_ids)
    pt = page_ids.unsqueeze(0).contiguous()

    q = (
        torch.randn((batch, seq_q, kv_heads * gqa, head_dim), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    active_blks = 12
    assert total_blks >= active_blks
    if per_query:
        bi = torch.full((batch, seq_q, kv_heads, max_blocks), -1, dtype=torch.int32, device=dev)
        bi[:, :, :, :active_blks] = torch.arange(active_blks, dtype=torch.int32, device=dev)
        nb = torch.full((batch, seq_q), active_blks, dtype=torch.int32, device=dev)
    else:
        bi = (
            torch.arange(active_blks, dtype=torch.int32, device=dev)
            .view(1, 1, 1, active_blks)
            .expand(batch, 1, kv_heads, active_blks)
            .contiguous()
        )
        nb = torch.full((batch, 1), active_blks, dtype=torch.int32, device=dev)

    cases: list[tuple[int | None, torch.Tensor | None, int | None, int | None]] = [
        (1, None, None, int64_max),
        (int64_max, None, int64_max, int64_max),
        (int64_max, None, 10, None),
        (None, torch.tensor([-100], dtype=torch.int32, device=dev), int64_max, int64_max),
    ]
    for q_off_s, q_off_t, wl, wr in cases:
        out, lse = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            is_causal=False,
            window_left=wl,
            window_right=wr,
            query_offset=q_off_t if q_off_t is not None else q_off_s,
            return_lse=True,
        )
        ref, rlse = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            is_causal=False,
            window_left=wl,
            window_right=wr,
            query_offset=q_off_t if q_off_t is not None else q_off_s,
        )
        if torch.isfinite(rlse).any():
            assert_sparse_parity(out, lse, ref, rlse)
        else:
            assert torch.equal(out, torch.zeros_like(out))
            assert torch.equal(lse, rlse)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "gqa", "seq_q"),
    [
        (128, 2, 69),  # per-query G_Q=32 (u32 mask) + tail group
        (128, 3, 47),  # per-query G_Q=21 (u32 mask, non-pow2 GQA) + tail group
        (256, 2, 37),  # D=256 Split-D per-query G_Q=32 (u32 mask) + tail group
    ],
)
def test_trellis_sparse_mask32_low_gqa_and_shared_1d_parity(
    head_dim: int,
    gqa: int,
    seq_q: int,
) -> None:
    """Verify G_Q in 17..32 (u32 mask) per-query union, overflow, and 1-D shared windowing."""
    dev = torch.device("cuda")
    torch.manual_seed(9200 + head_dim + gqa)
    batch, kv_heads, num_pages, page_tokens, max_blocks = 2, 2, 32, 64, 12
    total_blks = num_pages * (page_tokens // SPARSE_BLOCK_TOKENS)
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9201
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=9202)
    bi, nb = _build_mixed_union_overflow_routes(
        batch=batch,
        kv_heads=kv_heads,
        seq_q=seq_q,
        max_blocks=max_blocks,
        total_blks=total_blks,
        per_head=True,
        dev=dev,
    )
    q_off = torch.tensor([260, 190], dtype=torch.int32, device=dev)
    with torch.inference_mode():
        out, lse = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            is_causal=True,
            window_left=256,
            query_offset=q_off,
            return_lse=True,
        )
        ref, rlse = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            is_causal=True,
            window_left=256,
            query_offset=q_off,
        )
    assert_sparse_parity(out, lse, ref, rlse)

    # Also exercise D=128 GQA=4 shared-query sparse with G_Q=32 / BLOCK_M=128 (u32 mask).
    if head_dim == 128 and gqa == 2:
        q_1d = make_peaky_query(k_raw, batch, kv_heads * 4, 133, seed=9203)
        bi_1d = torch.randint(
            0, total_blks, (batch, 1, kv_heads, 48), dtype=torch.int32, device=dev
        )
        nb_1d = torch.tensor([[48], [37]], dtype=torch.int32, device=dev)
        with torch.inference_mode():
            out_1d, lse_1d = trellis_attention(
                q_1d,
                pool,
                pt,
                block_indices=bi_1d,
                num_blocks=nb_1d,
                block_tokens=SPARSE_BLOCK_TOKENS,
                is_causal=True,
                window_left=300,
                query_offset=q_off,
                return_lse=True,
            )
            ref_1d, rlse_1d = trellis_kv_attention_reference(
                q_1d,
                pool,
                pt,
                block_indices=bi_1d,
                num_blocks=nb_1d,
                block_tokens=SPARSE_BLOCK_TOKENS,
                is_causal=True,
                window_left=300,
                query_offset=q_off,
            )
        assert_sparse_parity(out_1d, lse_1d, ref_1d, rlse_1d)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_union_hash_64k_and_probe_overflow_parity() -> None:
    """Exercise 64 KB (8192-slot) SMEM/LDS hash union: normal, u_cap overflow, probe overflow."""
    dev = torch.device("cuda")
    torch.manual_seed(9301)
    # 576 pages * 64 tok = 36864 tok = 9216 blocks (> 8192 slots to saturate the 64 KB hash table).
    batch, kv_heads, gqa, head_dim, page_tokens, num_pages = 1, 1, 4, 256, 64, 576
    total_blks = num_pages * (page_tokens // SPARSE_BLOCK_TOKENS)
    seq_q, max_blocks = 48, 1536  # 3 groups of G_Q=16, u_cap=4608 -> 64 KB hash on NVIDIA & RDNA4.

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9302
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    q = make_peaky_query(k_raw, batch, kv_heads * gqa, seq_q, seed=9303)

    bi = torch.empty((batch, seq_q, max_blocks), dtype=torch.int32, device=dev)
    nb = torch.full((batch, seq_q), max_blocks, dtype=torch.int32, device=dev)
    base = torch.arange(max_blocks, dtype=torch.int32, device=dev)
    # Group 0 (q 0..15): high overlap (1656 unique blocks <= u_cap=4608 -> stays in MODE 1).
    for sq in range(16):
        bi[0, sq] = (base + sq * 8) % total_blks
    # Group 1 (q 16..31): 6486 unique blocks (fits in 8192 table, overflows u_cap=4608 -> MODE 0).
    for sq in range(16, 32):
        bi[0, sq] = (base + (sq - 16) * 330) % total_blks
    # Group 2 (q 32..47): 9216 unique blocks (> 8192 slots -> HASH_CAP probe overflow -> MODE 0).
    for sq in range(32, 48):
        bi[0, sq] = (base + (sq - 32) * 576) % total_blks

    with torch.inference_mode():
        (out, lse), launches = record_triton_launches(  # type: ignore[misc]
            lambda: trellis_attention(
                q,
                pool,
                pt,
                block_indices=bi,
                num_blocks=nb,
                block_tokens=SPARSE_BLOCK_TOKENS,
                is_causal=False,
                return_lse=True,
            )
        )
        assert any("sparse_union_hash" in name for name in launches)
        assert any("prefill_m1" in name for name in launches)
        assert any("decode_m0" in name for name in launches)
        ref, rlse = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            is_causal=False,
        )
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
    head_dim: int,
    gqa: int,
    seq_q: int,
    block_tokens: int,
    max_blocks: int,
) -> None:
    """Verify hash union, bitonic union, overflow fallback, and shared union across block_tokens."""
    dev = torch.device("cuda")
    torch.manual_seed(9400 + head_dim + gqa * 3 + block_tokens * 11 + max_blocks)
    batch, kv_heads, page_tokens, num_pages = 2, 2, 64, 32
    total_blks = num_pages * (page_tokens // block_tokens)
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9401
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=9402)
    q_off = torch.tensor([total_blks * block_tokens - seq_q, 240], dtype=torch.int32, device=dev)

    if max_blocks <= 32:
        bi, _ = _build_mixed_union_overflow_routes(
            batch=batch,
            kv_heads=kv_heads,
            seq_q=seq_q,
            max_blocks=max_blocks,
            total_blks=total_blks,
            per_head=False,
            dev=dev,
        )
        # Replace zero-count rows with -1 sentinels to exercise num_blocks=None directly.
        bi[0, 0, :] = -1
        bi[1, -1, -2:] = -1
    else:
        bi = torch.full((batch, seq_q, max_blocks), -1, dtype=torch.int32, device=dev)
        bi[:, :, :16] = (
            torch.arange(16, dtype=torch.int32, device=dev).view(1, 1, 16)
            + torch.arange(seq_q, dtype=torch.int32, device=dev).view(1, seq_q, 1)
        ) % total_blks

    with torch.inference_mode():
        out, lse = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=None,
            block_tokens=block_tokens,
            is_causal=True,
            window_left=256,
            query_offset=q_off,
            return_lse=True,
        )
        ref, rlse = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=None,
            block_tokens=block_tokens,
            is_causal=True,
            window_left=256,
            query_offset=q_off,
        )
    assert_sparse_parity(out, lse, ref, rlse)

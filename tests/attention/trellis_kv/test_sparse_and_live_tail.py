"""Sparse live-tail routing and fused small live-tail decode tests."""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available
from _triton_inspection import capture_triton_launches, record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels.attention import (
    SparseIndexerKeyCache,
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    sparse_indexer_topk,
    trellis_attention,
    update_sparse_indexer_keys_,
)
from piper_kernels.attention._trellis_kv.reference import (
    decode_trellis_kv_pool,
    trellis_kv_attention_reference,
)
from piper_kernels.ops import PreparedActivation, linear, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

from ._helpers import (
    OPCHECK_UTILS,
    REQUIRE_TRELLIS_KV_GPU,
    SPARSE_BLOCK_TOKENS,
    assert_sparse_parity,
    make_peaky_query,
    make_structured_kv,
)


def _build_sparse_tail_routes(
    *,
    batch: int,
    kv_heads: int,
    seq_q: int,
    fb0: int,
    tail_blks_max: int,
    per_query: bool,
    per_head: bool,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build unsorted sparse routes mixing frozen, selected tail, duplicate, and OOB block IDs."""
    max_blocks = 14
    last_tb = max(0, tail_blks_max - 1)
    # Include blocks on both sides of the 32-block bitmask word boundary (25 & 33 when cap=160)
    # while leaving block 32 unselected to validate the pre-loop funnel-shift straddle.
    row0 = torch.tensor(
        [
            fb0 + 2,
            1,
            fb0 + 0,
            fb0 + last_tb,
            0,
            fb0 + 2,
            -1,
            fb0 + tail_blks_max + 9,
            2,
            fb0 + 3,
            fb0 + min(25, last_tb),
            fb0 + min(33, last_tb),
        ],
        dtype=torch.int32,
        device=dev,
    )
    row1 = torch.tensor(
        [
            last_tb,
            0,
            2,
            2,
            -3,
            tail_blks_max + 5,
            1,
            3,
            0,
            -1,
            min(25, last_tb),
            min(33, last_tb),
        ],
        dtype=torch.int32,
        device=dev,
    )
    n_row = row0.numel()
    if per_query:
        shape = (batch, seq_q, kv_heads, max_blocks) if per_head else (batch, seq_q, max_blocks)
        bi = torch.full(shape, -1, dtype=torch.int32, device=dev)
        for qi in range(seq_q):
            r0, r1 = row0.roll(qi), row1.roll(qi)
            if per_head:
                bi[0, qi, 0, :n_row], bi[0, qi, 1, :n_row] = r0, r0.flip(0)
                bi[1, qi, 0, :n_row], bi[1, qi, 1, :n_row] = r1, r1.flip(0)
            else:
                bi[0, qi, :n_row], bi[1, qi, :n_row] = r0, r1
        nb = torch.full((batch, seq_q), n_row, dtype=torch.int32, device=dev)
        if seq_q >= 2:
            nb[1, 0] = 0
        return bi, nb

    shape = (batch, 1, kv_heads, max_blocks) if per_head else (batch, 1, max_blocks)
    bi = torch.full(shape, -1, dtype=torch.int32, device=dev)
    if per_head:
        bi[0, 0, 0, :n_row], bi[0, 0, 1, :n_row] = row0, row0.flip(0)
        bi[1, 0, 0, :n_row], bi[1, 0, 1, :n_row] = row1, row1.flip(0)
    else:
        bi[0, 0, :n_row], bi[1, 0, :n_row] = row0, row1
    return bi, torch.tensor([[n_row], [n_row - 1]], dtype=torch.int32, device=dev)


def _flat_textbook_qsa_oracle(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    tk: torch.Tensor,
    tv: torch.Tensor,
    block_indices: torch.Tensor,
    num_blocks: torch.Tensor,
    *,
    active_pages: int,
    active_tail: int,
    q_off: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat FP32 textbook QSA oracle over concatenated dequantized frozen pages + BF16 tail."""
    dev = q.device
    batch, seq_q, q_heads, head_dim = q.shape
    kv_heads = int(pool.kv_heads)
    gqa = q_heads // kv_heads
    frozen_tokens = active_pages * int(pool.page_tokens)
    total_tokens = frozen_tokens + active_tail

    k_pool_f, v_pool_f = decode_trellis_kv_pool(pool)
    k_frz = k_pool_f[:active_pages].permute(1, 0, 2, 3).reshape(kv_heads, frozen_tokens, head_dim)
    v_frz = v_pool_f[:active_pages].permute(1, 0, 2, 3).reshape(kv_heads, frozen_tokens, head_dim)
    k_flat = torch.cat((k_frz, tk[0, :active_tail].transpose(0, 1).to(torch.float32)), dim=1)
    v_flat = torch.cat((v_frz, tv[0, :active_tail].transpose(0, 1).to(torch.float32)), dim=1)
    scale = head_dim**-0.5

    ref_out = torch.zeros((batch, seq_q, q_heads, head_dim), dtype=torch.float32, device=dev)
    ref_lse = torch.full((batch, seq_q, q_heads), -float("inf"), dtype=torch.float32, device=dev)
    pos_flat = torch.arange(total_tokens, device=dev, dtype=torch.int64)
    blk_flat = pos_flat // SPARSE_BLOCK_TOKENS
    for qi in range(seq_q):
        p_q = q_off + qi
        open_start = ((p_q + 1) // SPARSE_BLOCK_TOKENS) * SPARSE_BLOCK_TOKENS
        nb_i = int(num_blocks[0, qi].item())
        sel_blks = block_indices[0, qi, :nb_i].to(torch.int64)
        in_sel = (blk_flat[:, None] == sel_blks[None, :]).any(dim=-1)
        tok_vis = (pos_flat <= p_q) & (in_sel | (pos_flat >= open_start))
        for h_kv in range(kv_heads):
            q_g = q[0, qi, h_kv * gqa : (h_kv + 1) * gqa].to(torch.float32)
            sc = ((q_g @ k_flat[h_kv].T) * scale).masked_fill(~tok_vis[None, :], -float("inf"))
            m = sc.amax(dim=-1)
            ex = torch.exp(sc - m[:, None]).masked_fill(~tok_vis[None, :], 0.0)
            den = ex.sum(dim=-1)
            ref_out[0, qi, h_kv * gqa : (h_kv + 1) * gqa] = (ex @ v_flat[h_kv]) / den[:, None]
            ref_lse[0, qi, h_kv * gqa : (h_kv + 1) * gqa] = m + torch.log(den)
    return ref_out.to(q.dtype), ref_lse


def test_trellis_sparse_tail_validation_and_meta() -> None:
    """Validate canonical sparse+tail num_pages requirement and meta-device tracing."""
    meta = torch.device("meta")
    pool = TrellisKVPagePool.empty(4, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device=meta)
    q = torch.empty((2, 4, 8, 128), dtype=torch.bfloat16, device=meta)
    pt = torch.empty((2, 4), dtype=torch.int32, device=meta)
    np = torch.empty((2,), dtype=torch.int32, device=meta)
    bi = torch.empty((2, 4, 16), dtype=torch.int32, device=meta)
    nb = torch.empty((2, 4), dtype=torch.int32, device=meta)
    tk = torch.empty((2, 64, 2, 128), dtype=torch.bfloat16, device=meta)
    tv = torch.empty((2, 64, 2, 128), dtype=torch.bfloat16, device=meta)
    tl = torch.empty((2,), dtype=torch.int32, device=meta)

    with pytest.raises(ValueError, match="num_pages is required when combining sparse"):
        trellis_attention(
            q,
            pool,
            pt,
            None,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
        )

    with pytest.raises(ValueError, match="num_pages is required when combining sparse"):
        trellis_kv_attention_reference(
            q,
            pool,
            pt,
            None,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
        )

    out, lse = trellis_attention(
        q,
        pool,
        pt,
        np,
        block_indices=bi,
        num_blocks=nb,
        block_tokens=4,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        return_lse=True,
    )
    assert out.device.type == "meta"
    assert out.shape == q.shape
    assert out.dtype is q.dtype
    assert lse.shape == (2, 4, 8)
    assert lse.dtype is torch.float32

    out_cap = trellis_attention(q, pool, pt, np, block_indices=bi, num_blocks=nb, block_tokens=4)
    assert out_cap.device.type == "meta"
    assert out_cap.shape == q.shape


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "page_tokens", "seq_q", "per_query", "per_head", "use_pt", "tail_cap", "causal"),
    [
        (128, 64, 1, False, False, True, 64, True),
        (256, 64, 1, True, False, True, 64, True),
        (256, 64, 4, True, False, True, 64, True),
        (128, 16, 4, True, True, False, 64, True),
        (256, 64, 20, True, False, True, 64, True),
        (128, 64, 4, True, True, True, 160, True),
        (256, 64, 4, True, False, True, 160, False),
        (128, 64, 4, False, True, True, 3, True),
    ],
)
def test_trellis_sparse_tail_exact_parity(
    head_dim: int,
    page_tokens: int,
    seq_q: int,
    per_query: bool,
    per_head: bool,
    use_pt: bool,
    tail_cap: int,
    causal: bool,
) -> None:
    """Verify exact sparse-tail parity, frozen-page capping, unsorted/dup routes, and open tail."""
    dev = torch.device("cuda")
    torch.manual_seed(9800 + head_dim + seq_q + tail_cap)
    batch, kv_heads, gqa, pool_pages = 2, 2, 4, 8
    q_heads = kv_heads * gqa
    blks_per_page = page_tokens // SPARSE_BLOCK_TOKENS

    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        pool_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9801
    )
    # Poison unfrozen pool pages (>= 3) with huge values so any missed frozen-page cap blows up.
    k_raw[3:] = k_raw[3:] * 25.0 + 10.0
    v_raw[3:] = -50.0
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(pool_pages, dtype=torch.int32, device=dev)
    )
    pt = (
        torch.arange(pool_pages, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
        if use_pt
        else None
    )
    np = torch.tensor([3, 0], dtype=torch.int32, device=dev)
    q = make_peaky_query(k_raw[:3], batch, q_heads, seq_q, seed=9802)

    tk = torch.randn((batch, tail_cap, kv_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.4
    tv = torch.randn((batch, tail_cap, kv_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.4
    if tail_cap >= 8:
        tk[0, 4:8], tv[0, 4:8] = 20.0, -40.0
        if tail_cap >= 136:
            # Poison unselected tail block 32 (word 1, bit 0) right at the funnel-shift boundary.
            tk[0, 128:132], tv[0, 128:132] = 20.0, -40.0
        tl0 = min(
            tail_cap,
            (min(tail_cap, max(seq_q + 4, tail_cap - 5)) // 4) * 4 + min(3, tail_cap % 4 or 3),
        )
        tl1 = (min(tail_cap, max(seq_q + 4, tail_cap - 8)) // 4) * 4
    else:
        tl0, tl1 = min(tail_cap, max(seq_q, tail_cap - 1)), min(tail_cap, max(seq_q + 2, 1))
    tl = torch.tensor([tl0, tl1], dtype=torch.int32, device=dev)

    bi, nb = _build_sparse_tail_routes(
        batch=batch,
        kv_heads=kv_heads,
        seq_q=seq_q,
        fb0=3 * blks_per_page,
        tail_blks_max=max(1, tail_cap // 4),
        per_query=per_query,
        per_head=per_head,
        dev=dev,
    )
    sinks = torch.linspace(-0.8, 0.4, q_heads, dtype=torch.float32, device=dev)
    gate = torch.randn((batch, seq_q, q_heads, 1), dtype=torch.bfloat16, device=dev)
    win_left = 96 if causal else None
    win_right = None if causal else 200

    with torch.inference_mode():
        out, lse = trellis_attention(
            q,
            pool,
            pt,
            np,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            attn_gate=gate,
            is_causal=causal,
            window_left=win_left,
            window_right=win_right,
            return_lse=True,
        )
        ref, rlse = trellis_kv_attention_reference(
            q,
            pool,
            pt,
            np,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            attn_gate=gate,
            is_causal=causal,
            window_left=win_left,
            window_right=win_right,
        )
    assert_sparse_parity(out, lse, ref, rlse)

    if tail_cap == 64 and seq_q == 4 and per_query and not per_head:
        # Also verify sparse + num_pages WITHOUT a live tail still caps frozen pages at num_pages.
        with torch.inference_mode():
            out_notail, lse_notail = trellis_attention(
                q,
                pool,
                pt,
                np,
                block_indices=bi,
                num_blocks=nb,
                block_tokens=SPARSE_BLOCK_TOKENS,
                sinks=sinks,
                return_lse=True,
            )
            ref_notail, rlse_notail = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                np,
                block_indices=bi,
                num_blocks=nb,
                block_tokens=SPARSE_BLOCK_TOKENS,
                sinks=sinks,
            )
        assert_sparse_parity(out_notail, lse_notail, ref_notail, rlse_notail)

        bi_zero = torch.empty((batch, seq_q, 0), dtype=torch.int32, device=dev)
        nb_zero = torch.zeros((batch, seq_q), dtype=torch.int32, device=dev)
        with torch.inference_mode():
            out_z, lse_z = trellis_attention(
                q,
                pool,
                pt,
                np,
                block_indices=bi_zero,
                num_blocks=nb_zero,
                block_tokens=SPARSE_BLOCK_TOKENS,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
                return_lse=True,
            )
            ref_z, rlse_z = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                np,
                block_indices=bi_zero,
                num_blocks=nb_zero,
                block_tokens=SPARSE_BLOCK_TOKENS,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
            )
        assert_sparse_parity(out_z, lse_z, ref_z, rlse_z)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("seq_q", "active_tail", "commit"),
    [(1, 39, True), (4, 39, False), (4, 36, False)],
)
def test_trellis_sparse_tail_end_to_end_textbook_qsa(
    seq_q: int, active_tail: int, commit: bool
) -> None:
    """Prove update_sparse_indexer_keys_ + sparse_indexer_topk + sparse tail == textbook QSA."""
    dev = torch.device("cuda")
    torch.manual_seed(9850 + seq_q * 10 + active_tail)
    batch, kv_heads, gqa, head_dim = 1, 2, 4, 128
    q_heads = kv_heads * gqa
    page_tokens, active_pages, pool_pages = 64, 3, 4
    frozen_tokens = active_pages * page_tokens
    total_tokens = frozen_tokens + active_tail
    top_k, idx_heads, idx_dim, rope_dim = 12, 4, 64, 32

    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        pool_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9851
    )
    k_raw[active_pages:], v_raw[active_pages:] = 15.0, -30.0
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(pool_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(pool_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    np = torch.tensor([active_pages], dtype=torch.int32, device=dev)
    tk = torch.randn((batch, 64, kv_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.5
    tv = torch.randn((batch, 64, kv_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.5
    tl = torch.tensor([active_tail], dtype=torch.int32, device=dev)

    # Populate SparseIndexerKeyCache across frozen + tail tokens (with speculative ring verify).
    k_idx_all = torch.randn((batch, total_tokens, idx_dim), device=dev, dtype=torch.bfloat16) * 0.6
    k_idx_all[:, frozen_tokens : frozen_tokens + 4] *= 3.0
    k_idx_all[:, frozen_tokens + 16 : frozen_tokens + 20] *= 3.0
    cos = (
        torch.cos(torch.linspace(0.0, 2.0, total_tokens * rope_dim, device=dev))
        .view(batch, total_tokens, rope_dim)
        .to(torch.bfloat16)
    )
    sin = (
        torch.sin(torch.linspace(0.0, 2.0, total_tokens * rope_dim, device=dev))
        .view(batch, total_tokens, rope_dim)
        .to(torch.bfloat16)
    )
    cache = SparseIndexerKeyCache.empty(
        batch,
        max_blocks=128,
        head_dim=idx_dim,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=torch.bfloat16,
        device=dev,
    )
    committed_len = total_tokens if commit else (total_tokens - seq_q)
    with torch.inference_mode():
        num_blks_c = update_sparse_indexer_keys_(
            k_idx_all[:, :committed_len],
            cache,
            start_pos=0,
            cos=cos[:, :committed_len],
            sin=sin[:, :committed_len],
        )
        if not commit:
            num_blks_c = update_sparse_indexer_keys_(
                k_idx_all[:, committed_len:],
                cache,
                start_pos=committed_len,
                cos=cos[:, committed_len:],
                sin=sin[:, committed_len:],
            )

        q_idx = torch.randn((batch, seq_q, idx_heads, idx_dim), device=dev, dtype=torch.bfloat16)
        q_off = total_tokens - seq_q
        block_indices, num_blocks = sparse_indexer_topk(
            q_idx,
            cache.pooled_keys,
            top_k,
            block_tokens=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=num_blks_c,
            key_scales=cache.key_scales,
        )
        q = make_peaky_query(k_raw[:active_pages], batch, q_heads, seq_q, seed=9852)
        out_exact, lse_exact = trellis_attention(
            q,
            pool,
            pt,
            np,
            block_indices=block_indices,
            num_blocks=num_blocks,
            block_tokens=SPARSE_BLOCK_TOKENS,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            is_causal=True,
            return_lse=True,
        )

    ref_out, ref_lse = _flat_textbook_qsa_oracle(
        q,
        pool,
        tk,
        tv,
        block_indices,
        num_blocks,
        active_pages=active_pages,
        active_tail=active_tail,
        q_off=q_off,
    )
    assert_sparse_parity(out_exact, lse_exact, ref_out, ref_lse)

    # Confirm top-k mixed frozen blocks, selected tail blocks, and excluded complete tail blocks.
    frozen_blocks = active_pages * (page_tokens // SPARSE_BLOCK_TOKENS)
    total_tail_blks = active_tail // SPARSE_BLOCK_TOKENS
    last_sel = block_indices[0, -1, : int(num_blocks[0, -1].item())]
    assert bool((last_sel < frozen_blocks).any().item())
    in_tail = (last_sel >= frozen_blocks) & (last_sel < frozen_blocks + total_tail_blks)
    assert 0 < int(in_tail.sum().item()) < total_tail_blks


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_tail_opcheck_compile_and_graph() -> None:
    """Verify opcheck, fullgraph dynamic torch.compile, and graph replay for sparse + live tail."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9880)
    batch, kv_heads, gqa, head_dim, pool_pages = 2, 2, 4, 128, 8
    q_heads = kv_heads * gqa
    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        pool_pages, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9881
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(pool_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(pool_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    np = torch.tensor([3, 2], dtype=torch.int32, device=dev)
    tk = torch.randn((batch, 64, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tv = torch.randn((batch, 64, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tl = torch.tensor([27, 19], dtype=torch.int32, device=dev)
    q4 = make_peaky_query(k_raw[:3], batch, q_heads, 4, seed=9882)
    bi4 = torch.randint(0, 60, (batch, 4, 16), dtype=torch.int32, device=dev)
    nb4 = torch.full((batch, 4), 14, dtype=torch.int32, device=dev)

    with torch.inference_mode():
        res_op = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention.default,
            (
                q4,
                *pool.buffers(),
                pt,
                np,
                bi4,
                nb4,
                4,
                tk,
                tv,
                tl,
                None,
                None,
                True,
                -1,
                -1,
                None,
                -1,
                None,
                0,
                None,
            ),
            test_utils=OPCHECK_UTILS,
        )
        assert set(res_op.values()) == {"SUCCESS"}

        counter = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_sparse_tail(
            q_in: torch.Tensor, bi_in: torch.Tensor, nb_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention(
                q_in,
                pool,
                pt,
                np,
                block_indices=bi_in,
                num_blocks=nb_in,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                is_causal=True,
                return_lse=True,
            )

        for seq_q_c in (3, 4, 6):
            qc = make_peaky_query(k_raw[:3], batch, q_heads, seq_q_c, seed=9885 + seq_q_c)
            bic = torch.randint(0, 60, (batch, seq_q_c, 16), dtype=torch.int32, device=dev)
            nbc = torch.full((batch, seq_q_c), 12, dtype=torch.int32, device=dev)
            out_c, lse_c = _compiled_sparse_tail(qc, bic, nbc)
            ref_c, rlse_c = trellis_kv_attention_reference(
                qc,
                pool,
                pt,
                np,
                block_indices=bic,
                num_blocks=nbc,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                is_causal=True,
            )
            assert_sparse_parity(out_c, lse_c, ref_c, rlse_c)
        assert counter.frame_count == 1

        # CUDA/HIP Graph capture + multi-step replay mutating num_pages, tail_len, routes.
        np_g = np.clone()
        tl_g = tl.clone()
        bi_g = bi4.clone()
        nb_g = nb4.clone()
        out_g = torch.empty_like(q4)
        lse_g = torch.empty((batch, 4, q_heads), dtype=torch.float32, device=dev)

        for _ in range(2):
            trellis_attention(
                q4,
                pool,
                pt,
                np_g,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                is_causal=True,
                return_lse=True,
            )
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention(
                q4,
                pool,
                pt,
                np_g,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                is_causal=True,
                return_lse=True,
            )
            out_g.copy_(o_cap)
            lse_g.copy_(l_cap)

        for np_step, tl_step, nb_step in (
            ([3, 2], [27, 19], 14),
            ([5, 0], [15, 36], 10),
            ([4, 6], [0, 7], 16),
            ([2, 3], [0, 0], 12),
        ):
            np_g.copy_(torch.tensor(np_step, dtype=torch.int32, device=dev))
            tl_g.copy_(torch.tensor(tl_step, dtype=torch.int32, device=dev))
            bi_g.copy_(torch.randint(0, 100, bi_g.shape, dtype=torch.int32, device=dev))
            nb_g.fill_(nb_step)
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_g, rlse_g = trellis_kv_attention_reference(
                q4,
                pool,
                pt,
                np_g,
                block_indices=bi_g,
                num_blocks=nb_g,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                is_causal=True,
            )
            assert_sparse_parity(out_g, lse_g, ref_g, rlse_g)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_tail_fused_launch_and_tail_only_pool() -> None:
    """Verify sparse tail mask fuses into trellis_kv_prep_query_int8_kernel with 0 frozen pages."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9890)
    batch, kv_heads, gqa, head_dim = 2, 2, 4, 128
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9891
    )
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
    pt = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1).contiguous()
    np = torch.tensor([2, 1], dtype=torch.int32, device=dev)
    tk = torch.randn((batch, 64, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tv = torch.randn((batch, 64, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tl = torch.tensor([27, 19], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        for seq_q in (1, 4):
            q = make_peaky_query(k_raw[:2], batch, q_heads, seq_q, seed=9892 + seq_q)
            bi = torch.randint(0, 40, (batch, seq_q, 16), dtype=torch.int32, device=dev)
            nb = torch.full((batch, seq_q), 12, dtype=torch.int32, device=dev)
            with capture_triton_launches() as launches:
                trellis_attention(
                    q,
                    pool,
                    pt,
                    np,
                    block_indices=bi,
                    num_blocks=nb,
                    block_tokens=4,
                    tail_key=tk,
                    tail_value=tv,
                    tail_len=tl,
                    is_causal=True,
                    return_lse=True,
                )
            assert launches[0] == "trellis_kv_prep_query_int8_kernel"
            assert launches.count("trellis_kv_prep_query_int8_kernel") == 1
            assert not any("tail_mask" in name for name in launches)

        # Cold-start zero-frozen-pages pool exercises HAS_Q_PREP=False, HAS_TAIL_MASK=True.
        empty_pool = TrellisKVPagePool.empty(
            0, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
        )
        tk_cold = tk.clone()
        tv_cold = tv.clone()
        # Poison unselected tail block 1 (tokens 4..7) to prove sparse mask is enforced.
        tk_cold[:, 4:8] = 20.0
        tv_cold[:, 4:8] = -40.0
        q_cold = torch.randn((batch, 4, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        bi_cold = torch.tensor([0, 2, 3, 5], dtype=torch.int32, device=dev)
        bi_cold = bi_cold.view(1, 1, 4).expand(batch, 4, 4).contiguous()
        nb_cold = torch.full((batch, 4), 4, dtype=torch.int32, device=dev)
        np_cold = torch.zeros((batch,), dtype=torch.int32, device=dev)
        with capture_triton_launches() as cold_launches:
            out_cold, lse_cold = trellis_attention(
                q_cold,
                empty_pool,
                num_pages=np_cold,
                block_indices=bi_cold,
                num_blocks=nb_cold,
                block_tokens=4,
                tail_key=tk_cold,
                tail_value=tv_cold,
                tail_len=tl,
                is_causal=True,
                return_lse=True,
            )
        assert cold_launches[0] == "trellis_kv_prep_query_int8_kernel"
        ref_cold, rlse_cold = trellis_kv_attention_reference(
            q_cold,
            empty_pool,
            num_pages=np_cold,
            block_indices=bi_cold,
            num_blocks=nb_cold,
            block_tokens=4,
            tail_key=tk_cold,
            tail_value=tv_cold,
            tail_len=tl,
            is_causal=True,
        )
        assert_sparse_parity(out_cold, lse_cold, ref_cold, rlse_cold)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_fused_small_live_tail_dispatch_and_tail_only(head_dim: int) -> None:
    """Verify small live-tail fusion dispatch boundaries and single-kernel tail-only parity."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9910 + head_dim)
    batch, kv_heads, gqa = 2, 2, 8
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9911 + head_dim
    )
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
    pt = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1).contiguous()
    np_t = torch.tensor([2, 1], dtype=torch.int32, device=dev)
    empty_pool = TrellisKVPagePool.empty(
        0, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((256, q_heads * head_dim), dtype=torch.bfloat16, device=dev) * 0.05,
        group_size=256,
    )

    is_amd = rdna4_available()
    with torch.inference_mode():
        for seq_q, tail_cap, expect_fused in (
            (1, 16, True),
            (1, 64, is_amd),
            (1, 192, is_amd),
            (4, 16, True),
            (4, 192, is_amd),
            (1, 256, False),
            (4, 256, False),
        ):
            q = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tk = torch.randn(
                (batch, tail_cap, kv_heads, head_dim), dtype=torch.bfloat16, device=dev
            )
            tv = torch.randn(
                (batch, tail_cap, kv_heads, head_dim), dtype=torch.bfloat16, device=dev
            )
            tl = torch.tensor([min(7, tail_cap), min(13, tail_cap)], dtype=torch.int32, device=dev)
            for prep_w in (None, o_w):
                _, launches = record_triton_launches(
                    lambda q=q, tk=tk, tv=tv, tl=tl, prep_w=prep_w: trellis_attention(
                        q,
                        pool,
                        pt,
                        np_t,
                        tail_key=tk,
                        tail_value=tv,
                        tail_len=tl,
                        is_causal=True,
                        prepare_for=prep_w,
                    )
                )
                assert ("trellis_kv_live_tail_attn_kernel" not in launches) == expect_fused

        q1 = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
        tk16 = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        tv16 = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        tl_mix = torch.tensor([0, 11], dtype=torch.int32, device=dev)
        sinks = torch.randn((q_heads,), dtype=torch.float32, device=dev) * 0.5
        gate_vec = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
        gate_sc = torch.randn((batch, 1, q_heads, 1), dtype=torch.bfloat16, device=dev)
        np_zero = torch.zeros((batch,), dtype=torch.int32, device=dev)

        for prep_w, gate in ((None, gate_vec), (o_w, gate_vec), (o_w, gate_sc)):
            res, launches = record_triton_launches(
                lambda prep_w=prep_w, gate=gate: trellis_attention(
                    q1,
                    empty_pool,
                    num_pages=np_zero,
                    tail_key=tk16,
                    tail_value=tv16,
                    tail_len=tl_mix,
                    sinks=sinks,
                    attn_gate=gate,
                    is_causal=True,
                    return_lse=True,
                    prepare_for=prep_w,
                )
            )
            assert "trellis_kv_live_tail_attn_kernel" not in launches
            ref_t, rlse_t = trellis_kv_attention_reference(
                q1,
                empty_pool,
                num_pages=np_zero,
                tail_key=tk16,
                tail_value=tv16,
                tail_len=tl_mix,
                sinks=sinks,
                attn_gate=gate,
                is_causal=True,
            )
            if prep_w is None:
                assert len(launches) == 1
                out_t, lse_t = res  # type: ignore[misc]
                torch.testing.assert_close(out_t.float(), ref_t.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(lse_t, rlse_t, atol=2e-2, rtol=2e-2)
            else:
                prep_t, lse_t = res  # type: ignore[misc]
                assert isinstance(prep_t, PreparedActivation)
                ref_prep = prepare_input(ref_t.reshape(batch, 1, q_heads * head_dim), o_w)
                torch.testing.assert_close(lse_t, rlse_t, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(
                    linear(prep_t, o_w).float(),
                    linear(ref_prep, o_w).float(),
                    atol=8e-2,
                    rtol=8e-2,
                )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_fused_small_live_tail_sparse_and_window_parity(head_dim: int) -> None:
    """Verify fused small live-tail sparse/window/non-contig and MTP-4 ConvRot parity."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9920 + head_dim)
    batch, kv_heads, gqa = 2, 2, 8
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9921 + head_dim
    )
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
    pt = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1).contiguous()
    np_t = torch.tensor([2, 1], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), dtype=torch.float32, device=dev) * 0.5
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((256, q_heads * head_dim), dtype=torch.bfloat16, device=dev) * 0.05,
        group_size=256,
    )

    with torch.inference_mode():
        # Non-contiguous strides, fp16/bf16, tail_len clamp, sliding windows, sparse tail mask.
        # Cap=16 exercises fused small tail on both NVIDIA & AMD; cap=64 also tests AMD's M=1 cap.
        bi_ph = torch.tensor(
            [
                [[[0, 2, 32, 34, 35], [1, 3, 32, 35, 36]]],
                [[[0, 1, 16, 18, 19], [0, 2, 16, 18, 20]]],
            ],
            dtype=torch.int32,
            device=dev,
        )
        nb_ph = torch.tensor([[5], [5]], dtype=torch.int32, device=dev)
        is_amd = rdna4_available()
        for dtype in (torch.bfloat16, torch.float16):
            q_nc = (
                torch.randn((batch, 2, 1, q_heads, head_dim), dtype=dtype, device=dev)[:, 1] * 0.4
            )
            for cap_nc, cases_nc in (
                (
                    16,
                    (
                        ([0, 99], None, None, True),
                        ([1, 3], None, None, True),
                        ([11, 15], 8, 0, False),
                        ([9, 13], 1 << 40, None, True),
                    ),
                ),
                (
                    64,
                    (
                        ([27, 63], 12, 0, False),
                        ([19, 41], 1 << 40, None, True),
                    ),
                ),
            ):
                tk_nc = (
                    torch.randn((batch, cap_nc, 2, kv_heads, head_dim), dtype=dtype, device=dev)[
                        :, :, 1
                    ]
                    * 0.3
                )
                tv_nc = (
                    torch.randn((batch, cap_nc, 2, kv_heads, head_dim), dtype=dtype, device=dev)[
                        :, :, 1
                    ]
                    * 0.3
                )
                tk_nc[:, 4:8] = 20.0
                tv_nc[:, 4:8] = -40.0
                for tl_vals, w_left, w_right, causal in cases_nc:
                    tl_cur = torch.tensor(tl_vals, dtype=torch.int32, device=dev)

                    def _call_nc(
                        q_t: torch.Tensor = q_nc,
                        tk_t: torch.Tensor = tk_nc,
                        tv_t: torch.Tensor = tv_nc,
                        tl_t: torch.Tensor = tl_cur,
                        c_flag: bool = causal,
                        wl: int | None = w_left,
                        wr: int | None = w_right,
                    ) -> object:
                        return trellis_attention(
                            q_t,
                            pool,
                            pt,
                            np_t,
                            block_indices=bi_ph,
                            num_blocks=nb_ph,
                            block_tokens=4,
                            tail_key=tk_t,
                            tail_value=tv_t,
                            tail_len=tl_t,
                            sinks=sinks,
                            is_causal=c_flag,
                            window_left=wl,
                            window_right=wr,
                            return_lse=True,
                        )

                    (out_s, lse_s), launches_s = record_triton_launches(_call_nc)  # type: ignore[misc]
                    assert ("trellis_kv_live_tail_attn_kernel" not in launches_s) == (
                        cap_nc <= 16 or is_amd
                    )
                    ref_s, rlse_s = trellis_kv_attention_reference(
                        q_nc,
                        pool,
                        pt,
                        np_t,
                        block_indices=bi_ph,
                        num_blocks=nb_ph,
                        block_tokens=4,
                        tail_key=tk_nc,
                        tail_value=tv_nc,
                        tail_len=tl_cur,
                        sinks=sinks,
                        is_causal=causal,
                        window_left=w_left,
                        window_right=w_right,
                    )
                    assert_sparse_parity(out_s, lse_s, ref_s, rlse_s)

        # MTP-4 per-query + per-head sparse fused small tail (seq_q=4, tail_cap=16) + ConvRot.
        q4 = torch.randn((batch, 4, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        tk4 = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
        tv4 = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
        tk4[:, 4:8] = 20.0
        tv4[:, 4:8] = -40.0
        tl4 = torch.tensor([11, 15], dtype=torch.int32, device=dev)
        # Frozen blocks for b=0 (32 blks) & b=1 (16 blks); tail blks 0 & 2 selected, blk 1 poisoned.
        bi4 = torch.zeros((batch, 4, kv_heads, 6), dtype=torch.int32, device=dev)
        bi4[0, :, :, :4] = torch.tensor([0, 3, 32, 34], dtype=torch.int32, device=dev)
        bi4[1, :, :, :4] = torch.tensor([1, 2, 16, 18], dtype=torch.int32, device=dev)
        nb4 = torch.full((batch, 4), 4, dtype=torch.int32, device=dev)
        gate4 = torch.randn((batch, 4, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
        (prep4, lse4), launches4 = record_triton_launches(
            lambda: trellis_attention(
                q4,
                pool,
                pt,
                np_t,
                block_indices=bi4,
                num_blocks=nb4,
                block_tokens=4,
                tail_key=tk4,
                tail_value=tv4,
                tail_len=tl4,
                sinks=sinks,
                attn_gate=gate4,
                is_causal=True,
                window_left=20,
                return_lse=True,
                prepare_for=o_w,
            )
        )
        assert "trellis_kv_live_tail_attn_kernel" not in launches4
        assert isinstance(prep4, PreparedActivation)
        ref4, rlse4 = trellis_kv_attention_reference(
            q4,
            pool,
            pt,
            np_t,
            block_indices=bi4,
            num_blocks=nb4,
            block_tokens=4,
            tail_key=tk4,
            tail_value=tv4,
            tail_len=tl4,
            sinks=sinks,
            attn_gate=gate4,
            is_causal=True,
            window_left=20,
        )
        ref4_prep = prepare_input(ref4.reshape(batch, 4, q_heads * head_dim), o_w)
        torch.testing.assert_close(lse4, rlse4, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            linear(prep4, o_w).float(),
            linear(ref4_prep, o_w).float(),
            atol=1.2e-1,
            rtol=1.2e-1,
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_fused_small_live_tail_compile_and_graph(head_dim: int) -> None:
    """Verify fused small live-tail torch.compile(fullgraph, dynamic) and CUDA/HIP Graph replay."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9930 + head_dim)
    batch, kv_heads, gqa = 2, 2, 8
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9931 + head_dim
    )
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
    pt = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1).contiguous()
    np_t = torch.tensor([2, 1], dtype=torch.int32, device=dev)
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((256, q_heads * head_dim), dtype=torch.bfloat16, device=dev) * 0.05,
        group_size=256,
    )
    q1 = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tk16 = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tv16 = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    gate1 = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev)

    def _compiled_fn(
        q_in: torch.Tensor,
        tk_in: torch.Tensor,
        tv_in: torch.Tensor,
        tl_in: torch.Tensor,
        g_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_c, lse_c = trellis_attention(
            q_in,
            pool,
            pt,
            np_t,
            tail_key=tk_in,
            tail_value=tv_in,
            tail_len=tl_in,
            attn_gate=g_in,
            is_causal=True,
            return_lse=True,
            prepare_for=o_w,
        )
        return linear(out_c, o_w), lse_c

    with torch.inference_mode():
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(_compiled_fn, backend=counter, fullgraph=True, dynamic=True)
        tl_g = torch.tensor([7, 13], dtype=torch.int32, device=dev)
        out_c, lse_c = compiled(q1, tk16, tv16, tl_g, gate1)
        out_e, lse_e = _compiled_fn(q1, tk16, tv16, tl_g, gate1)
        assert counter.frame_count == 1
        torch.testing.assert_close(out_c.float(), out_e.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse_c, lse_e, atol=1e-3, rtol=1e-3)

        out_g_buf = torch.empty_like(out_e)
        lse_g_buf = torch.empty_like(lse_e)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            og, lg = _compiled_fn(q1, tk16, tv16, tl_g, gate1)
            out_g_buf.copy_(og)
            lse_g_buf.copy_(lg)
        for tl_step in ([0, 0], [5, 11], [16, 1], [0, 0]):
            tl_g.copy_(torch.tensor(tl_step, dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_g, rlse_g = trellis_kv_attention_reference(
                q1,
                pool,
                pt,
                np_t,
                tail_key=tk16,
                tail_value=tv16,
                tail_len=tl_g,
                attn_gate=gate1,
                is_causal=True,
            )
            ref_g_out = linear(
                prepare_input(ref_g.reshape(batch, 1, q_heads * head_dim), o_w),
                o_w,
            )
            torch.testing.assert_close(lse_g_buf, rlse_g, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(
                out_g_buf.float(),
                ref_g_out.float().reshape_as(out_g_buf),
                atol=1.2e-1,
                rtol=1.2e-1,
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_zero_page_fast_skip_parity(head_dim: int) -> None:
    """Verify num_pages==0 fast-skip for dense, 2-word sparse tail (cap=192), and ConvRot."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9950 + head_dim)
    batch, kv_heads, gqa, pool_pages = 2, 2, 8, 4
    q_heads = kv_heads * gqa
    in_feats = q_heads * head_dim

    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        pool_pages, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9951 + head_dim
    )
    # Poison pool pages 2..3 so any missed num_pages==0 fast-skip corrupts b=0 when np=[0, 2].
    k_raw[2:] = 25.0
    v_raw[2:] = -50.0
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(pool_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.tensor([[2, 3, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=dev)
    tk_dense = torch.randn((batch, 192, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tv_dense = torch.randn((batch, 192, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    # Poison unselected tail block 32 (tokens 128..131) across the 2-word bitmask boundary.
    tk_sparse, tv_sparse = tk_dense.clone(), tv_dense.clone()
    tk_sparse[:, 128:132], tv_sparse[:, 128:132] = 20.0, -40.0
    tl = torch.tensor([147, 155], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), dtype=torch.float32, device=dev) * 0.4
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05,
        group_size=256,
    )

    with torch.inference_mode():
        for seq_q in (1, 4):
            q = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            gate = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            for np_vals in ([0, 0], [0, 2]):
                np_cur = torch.tensor(np_vals, dtype=torch.int32, device=dev)
                fb1 = np_vals[1] * 16
                bi_rows = torch.tensor(
                    [[0, 2, 33, 35], [0, 3, fb1 + 0, fb1 + 33]], dtype=torch.int32, device=dev
                )
                bi_cur = bi_rows.unsqueeze(1).expand(batch, seq_q, 4).contiguous()
                nb_cur = torch.full((batch, seq_q), 4, dtype=torch.int32, device=dev)
                for is_sparse in (False, True):
                    kw = {
                        "block_indices": bi_cur if is_sparse else None,
                        "num_blocks": nb_cur if is_sparse else None,
                        "block_tokens": 4 if is_sparse else 1,
                        "tail_key": tk_sparse if is_sparse else tk_dense,
                        "tail_value": tv_sparse if is_sparse else tv_dense,
                        "tail_len": tl,
                        "sinks": sinks,
                        "attn_gate": gate,
                        "is_causal": True,
                    }
                    out_fp, lse_fp = trellis_attention(q, pool, pt, np_cur, **kw, return_lse=True)
                    ref_fp, rlse_fp = trellis_kv_attention_reference(q, pool, pt, np_cur, **kw)
                    assert_sparse_parity(out_fp, lse_fp, ref_fp, rlse_fp)

                    prep_c, lse_c = trellis_attention(
                        q, pool, pt, np_cur, **kw, return_lse=True, prepare_for=o_w
                    )
                    assert isinstance(prep_c, PreparedActivation)
                    ref_prep = prepare_input(ref_fp.reshape(batch, seq_q, in_feats), o_w)
                    torch.testing.assert_close(lse_c, rlse_fp, atol=3e-2, rtol=3e-2)
                    torch.testing.assert_close(
                        linear(prep_c, o_w).float(),
                        linear(ref_prep, o_w).float(),
                        atol=1.5e-1,
                        rtol=1.5e-1,
                    )

        # Frozen-only num_pages=[0, 0] with sinks returns exact zeros + sink LSE.
        q1 = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        out_empty, lse_empty = trellis_attention(
            q1,
            pool,
            pt,
            torch.zeros((batch,), dtype=torch.int32, device=dev),
            sinks=sinks,
            return_lse=True,
        )
        assert (out_empty == 0).all()
        torch.testing.assert_close(
            lse_empty, sinks.view(1, 1, q_heads).expand(batch, 1, q_heads), atol=1e-4, rtol=1e-4
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_zero_page_fast_skip_compile_and_graph(head_dim: int) -> None:
    """Verify fullgraph dynamic compile & CUDA/HIP Graph replay toggling num_pages 0 <-> >0."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9960 + head_dim)
    batch, kv_heads, gqa = 2, 2, 8
    q_heads = kv_heads * gqa
    in_feats = q_heads * head_dim

    pool = TrellisKVPagePool.empty(
        4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9961 + head_dim
    )
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
    pt_clean = (
        torch.tensor([0, 1], dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
    )
    q1 = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tk = torch.randn((batch, 192, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tv = torch.randn((batch, 192, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    sinks = torch.randn((q_heads,), dtype=torch.float32, device=dev) * 0.4
    gate1 = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05,
        group_size=256,
    )

    def _decode_proj(
        q_in: torch.Tensor, np_in: torch.Tensor, tl_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prep_out, lse_out = trellis_attention(
            q_in,
            pool,
            pt_clean,
            np_in,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl_in,
            sinks=sinks,
            attn_gate=gate1,
            is_causal=True,
            return_lse=True,
            prepare_for=o_w,
        )
        return linear(prep_out, o_w), lse_out

    with torch.inference_mode():
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(_decode_proj, backend=counter, fullgraph=True, dynamic=True)
        np_g = torch.tensor([0, 0], dtype=torch.int32, device=dev)
        tl_g = torch.tensor([147, 35], dtype=torch.int32, device=dev)
        y_c, l_c = compiled(q1, np_g, tl_g)
        y_e, l_e = _decode_proj(q1, np_g, tl_g)
        assert counter.frame_count == 1
        torch.testing.assert_close(y_c.float(), y_e.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(l_c, l_e, atol=1e-3, rtol=1e-3)

        y_buf, l_buf = torch.empty_like(y_e), torch.empty_like(l_e)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            yg, lg = _decode_proj(q1, np_g, tl_g)
            y_buf.copy_(yg)
            l_buf.copy_(lg)
        for np_step, tl_step in (
            ([0, 0], [147, 35]),
            ([0, 2], [90, 155]),
            ([2, 0], [12, 140]),
            ([2, 2], [0, 19]),
            ([0, 0], [64, 0]),
        ):
            np_g.copy_(torch.tensor(np_step, dtype=torch.int32, device=dev))
            tl_g.copy_(torch.tensor(tl_step, dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_g, rlse_g = trellis_kv_attention_reference(
                q1,
                pool,
                pt_clean,
                np_g,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                sinks=sinks,
                attn_gate=gate1,
                is_causal=True,
            )
            ref_y = linear(prepare_input(ref_g.reshape(batch, 1, in_feats), o_w), o_w)
            torch.testing.assert_close(l_buf, rlse_g, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(
                y_buf.float(), ref_y.float().reshape_as(y_buf), atol=1.5e-1, rtol=1.5e-1
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "page_tokens", "block_tokens"),
    [
        (256, 64, 1),
        (128, 64, 1),
        (256, 64, 2),
        (256, 64, 8),
        (128, 64, 16),
        (128, 64, 32),
        (128, 16, 1),
        (256, 16, 16),
        (128, 4, 1),
    ],
)
def test_trellis_generalized_block_tokens_and_optional_num_blocks(
    head_dim: int,
    page_tokens: int,
    block_tokens: int,
) -> None:
    """Verify block_tokens=(1..32), num_blocks=None, 4-D broadcast, and >128 sparse tail."""
    dev = torch.device("cuda")
    torch.manual_seed(7700 + head_dim + page_tokens * 7 + block_tokens)
    batch, kv_heads, gqa, pool_pages = 2, 2, 4, 8
    q_heads = kv_heads * gqa
    blks_per_page = page_tokens // block_tokens

    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        pool_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=7701
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(pool_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(pool_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    np_t = torch.tensor([6, 4], dtype=torch.int32, device=dev)
    sinks = torch.linspace(-0.5, 0.5, q_heads, dtype=torch.float32, device=dev)

    # 256-token live tail exercises multi-word per-tile tail_mask (8 words at block_tokens=1,
    # including block_n=64 2-word/tile loads for D=128 and block_n=32 1-word/tile loads for D=256).
    tail_cap = 256
    tk = torch.randn((batch, tail_cap, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tv = torch.randn((batch, tail_cap, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tl = torch.tensor([213, 145], dtype=torch.int32, device=dev)
    max_blk = 4 * blks_per_page + (145 // block_tokens)
    k_slots = min(32, max(8, max_blk))

    with torch.inference_mode():
        # 1. Decode (Q=1) and MTP/prefill (Q=32) with 3-D block_indices + num_blocks=None.
        for seq_q in (1, 32):
            q = make_peaky_query(k_raw[:4], batch, q_heads, seq_q, seed=7710 + seq_q)
            bi = torch.randint(0, max_blk, (batch, seq_q, k_slots), dtype=torch.int32, device=dev)
            bi[:, :, -3:] = -1
            bi[0, 0, :] = -1  # all-sentinel row -> sinks-only / open tail
            out, lse = trellis_attention(
                q,
                pool,
                pt,
                np_t,
                block_indices=bi,
                num_blocks=None,
                block_tokens=block_tokens,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
                window_left=192,
                query_offset=200,
                return_lse=True,
            )
            ref, rlse = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                np_t,
                block_indices=bi,
                num_blocks=None,
                block_tokens=block_tokens,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
                window_left=192,
                query_offset=200,
            )
            assert_sparse_parity(out, lse, ref, rlse)

            # 4-D broadcast head dim [B, Q, 1, K] matches 3-D [B, Q, K] bitwise.
            out_b1, lse_b1 = trellis_attention(
                q,
                pool,
                pt,
                np_t,
                block_indices=bi.unsqueeze(2),
                num_blocks=None,
                block_tokens=block_tokens,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
                window_left=192,
                query_offset=200,
                return_lse=True,
            )
            assert torch.equal(out_b1, out)
            assert torch.equal(lse_b1, lse)

        # 2. Direct physical addressing (page_table=None, num_pages=None) + 4-D per-head.
        q_p = make_peaky_query(k_raw, batch, q_heads, 4, seed=7750)
        bi_4d = torch.randint(
            0,
            pool_pages * blks_per_page,
            (batch, 4, kv_heads, k_slots),
            dtype=torch.int32,
            device=dev,
        )
        bi_4d[..., 0] = -1
        out_p, lse_p = trellis_attention(
            q_p,
            pool,
            None,
            None,
            block_indices=bi_4d,
            num_blocks=None,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=120,
            return_lse=True,
        )
        ref_p, rlse_p = trellis_kv_attention_reference(
            q_p,
            pool,
            None,
            None,
            block_indices=bi_4d,
            num_blocks=None,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=120,
        )
        assert_sparse_parity(out_p, lse_p, ref_p, rlse_p)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_mistral5_nano_block_tokens_1_end_to_end() -> None:
    """End-to-end Mistral 5 Nano (D=256, GQA=16, K=2048, block_tokens=1) indexer -> attention."""
    dev = torch.device("cuda")
    torch.manual_seed(5500)
    batch, kv_heads, gqa, head_dim, page_tokens = 1, 2, 16, 256, 64
    q_heads = kv_heads * gqa
    num_pages = 48  # 3072 frozen tokens
    total_tokens = num_pages * page_tokens
    top_k, idx_heads, idx_dim, rope_dim = 2048, 4, 64, 32

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=5501
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    np_t = torch.tensor([num_pages], dtype=torch.int32, device=dev)

    idx_cache = SparseIndexerKeyCache.empty(
        batch_size=batch,
        max_blocks=total_tokens,
        head_dim=idx_dim,
        block_tokens=1,
        tail_ring_size=16,
        rope_dim=rope_dim,
        dtype=torch.bfloat16,
        device=dev,
    )
    k_idx = torch.randn((batch, total_tokens, idx_dim), dtype=torch.bfloat16, device=dev) * 0.5
    cos = torch.ones((batch, total_tokens, rope_dim), dtype=torch.bfloat16, device=dev)
    sin = torch.zeros((batch, total_tokens, rope_dim), dtype=torch.bfloat16, device=dev)

    with torch.inference_mode():
        num_idx_blks = update_sparse_indexer_keys_(k_idx, idx_cache, start_pos=0, cos=cos, sin=sin)

        # 1. Decode (Q=1): sparse_indexer_topk -> trellis_attention(num_blocks=None, block_tokens=1)
        q_idx_1 = torch.randn((batch, 1, idx_heads, idx_dim), dtype=torch.bfloat16, device=dev)
        ids_1, cnts_1 = sparse_indexer_topk(
            q_idx_1,
            idx_cache.pooled_keys,
            top_k=top_k,
            block_tokens=1,
            is_causal=True,
            query_offset=total_tokens - 1,
            num_key_blocks=num_idx_blks,
            key_scales=idx_cache.key_scales,
        )
        q1 = make_peaky_query(k_raw, batch, q_heads, 1, seed=5502)
        (out_1, lse_1), launches_1 = record_triton_launches(  # type: ignore[misc]
            lambda: trellis_attention(
                q1, pool, pt, np_t, block_indices=ids_1, block_tokens=1, return_lse=True
            )
        )
        assert any("decode_m0" in name for name in launches_1)
        ref_1, rlse_1 = trellis_kv_attention_reference(
            q1, pool, pt, np_t, block_indices=ids_1, num_blocks=cnts_1, block_tokens=1
        )
        assert_sparse_parity(out_1, lse_1, ref_1, rlse_1)

        # 2. Chunked prefill (Q=128): exercises sparse union + prefill at block_tokens=1, K=2048.
        q_idx_128 = torch.randn(
            (batch, 1, idx_heads, idx_dim), dtype=torch.bfloat16, device=dev
        ).expand(batch, 128, idx_heads, idx_dim).contiguous() + 0.05 * torch.randn(
            (batch, 128, idx_heads, idx_dim), dtype=torch.bfloat16, device=dev
        )
        ids_128, cnts_128 = sparse_indexer_topk(
            q_idx_128,
            idx_cache.pooled_keys,
            top_k=top_k,
            block_tokens=1,
            is_causal=True,
            query_offset=total_tokens - 128,
            num_key_blocks=num_idx_blks,
            key_scales=idx_cache.key_scales,
        )
        q128 = make_peaky_query(k_raw, batch, q_heads, 128, seed=5503)
        (out_128, lse_128), launches_128 = record_triton_launches(  # type: ignore[misc]
            lambda: trellis_attention(
                q128,
                pool,
                pt,
                np_t,
                block_indices=ids_128,
                block_tokens=1,
                is_causal=True,
                query_offset=total_tokens - 128,
                return_lse=True,
            )
        )
        assert any("sparse_union" in name or "sparse_block_union" in name for name in launches_128)
        assert any("prefill_m1" in name for name in launches_128)
        ref_128, rlse_128 = trellis_kv_attention_reference(
            q128,
            pool,
            pt,
            np_t,
            block_indices=ids_128,
            num_blocks=cnts_128,
            block_tokens=1,
            is_causal=True,
            query_offset=total_tokens - 128,
        )
        assert_sparse_parity(out_128, lse_128, ref_128, rlse_128)

        # 3. torch.compile(fullgraph=True, dynamic=True) with num_blocks=None, block_tokens=1.
        counter = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_m5(
            q_in: torch.Tensor, bi_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention(
                q_in, pool, pt, np_t, block_indices=bi_in, block_tokens=1, return_lse=True
            )

        oc1, lc1 = _compiled_m5(q128[:, :4], ids_128[:, :4])
        oc2, lc2 = _compiled_m5(q128[:, :8], ids_128[:, :8])
        assert counter.frame_count == 1
        assert torch.isfinite(oc1).all()
        assert torch.isfinite(lc1).all()
        assert torch.isfinite(oc2).all()
        assert torch.isfinite(lc2).all()

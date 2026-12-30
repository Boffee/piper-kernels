"""Sparse live-tail routing and fused small live-tail decode tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from _accelerators import rdna4_available
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.attention import (
    SparseIndexerKeyCache,
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    sparse_indexer_topk,
    trellis_attention,
    update_sparse_indexer_keys_,
)
from piper_kernels.attention._trellis_kv._amd import backend as _trellis_kv_amd_backend
from piper_kernels.attention._trellis_kv._amd.tuning import resolve_arch_tuning as resolve_amd_arch
from piper_kernels.attention._trellis_kv._nvidia import backend as _trellis_kv_nv_backend
from piper_kernels.attention._trellis_kv._nvidia.tuning import (
    resolve_arch_tuning as resolve_nvidia_arch,
)
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs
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

_BF16, _FP16, _FP32, _I32 = torch.bfloat16, torch.float16, torch.float32, torch.int32


def _i32(data: Any, dev: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=_I32, device=dev)


def _full_i32(shape: tuple[int, ...], val: int, dev: torch.device) -> torch.Tensor:
    return torch.full(shape, val, dtype=_I32, device=dev)


def _rand_tail(
    batch: int, cap: int, kv_heads: int, head_dim: int, dev: torch.device, scale: float = 0.4
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (batch, cap, kv_heads, head_dim)
    tk = torch.randn(shape, dtype=_BF16, device=dev) * scale
    tv = torch.randn(shape, dtype=_BF16, device=dev) * scale
    return tk, tv


def _make_pool_and_pt(
    pool_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    batch: int = 2,
    page_tokens: int = 64,
    seed: int = 0,
    poison_from: int | None = None,
    poison_scale: tuple[float, float, float] | None = None,
    device: torch.device,
) -> tuple[TrellisKVPagePool, torch.Tensor, torch.Tensor]:
    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=page_tokens, device=device
    )
    k_raw, v_raw = make_structured_kv(
        pool_pages, kv_heads, page_tokens, head_dim, device=device, dtype=_BF16, seed=seed
    )
    if poison_from is not None:
        if poison_scale is not None:
            mul, add, v_val = poison_scale
            k_raw[poison_from:], v_raw[poison_from:] = k_raw[poison_from:] * mul + add, v_val
        else:
            k_raw[poison_from:], v_raw[poison_from:] = 25.0, -50.0
    pids = torch.arange(pool_pages, dtype=_I32, device=device)
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, pids)
    return pool, k_raw, pids.unsqueeze(0).expand(batch, -1).contiguous()


def _make_convrot_weight(q_heads: int, head_dim: int, dev: torch.device) -> ConvRotInt8Tensor:
    w = torch.randn((256, q_heads * head_dim), dtype=_BF16, device=dev) * 0.05
    return ConvRotInt8Tensor.from_hp(w, group_size=256)


def _assert_sparse_attn(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    pt: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    **kw: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, lse = trellis_attention(q, pool, pt, num_pages, return_lse=True, **kw)
    ref, rlse = trellis_kv_attention_reference(q, pool, pt, num_pages, **kw)
    assert_sparse_parity(out, lse, ref, rlse)
    return out, lse, ref, rlse


def _assert_convrot_parity(
    prep_out: Any,
    lse: torch.Tensor,
    ref: torch.Tensor,
    rlse: torch.Tensor,
    o_w: ConvRotInt8Tensor,
    *,
    lse_tol: float,
    lin_tol: float,
) -> None:
    assert isinstance(prep_out, PreparedActivation)
    ref_prep = prepare_input(ref.reshape(ref.shape[0], ref.shape[1], -1), o_w)
    torch.testing.assert_close(lse, rlse, atol=lse_tol, rtol=lse_tol)
    got_y, ref_y = linear(prep_out, o_w).float(), linear(ref_prep, o_w).float()
    torch.testing.assert_close(got_y, ref_y, atol=lin_tol, rtol=lin_tol)


def _run_indexer_topk(
    cache: SparseIndexerKeyCache,
    q_idx: torch.Tensor,
    *,
    top_k: int,
    block_tokens: int,
    q_off: int,
    num_blks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return sparse_indexer_topk(
        q_idx,
        cache.pooled_keys,
        top_k=top_k,
        block_tokens=block_tokens,
        is_causal=True,
        query_offset=q_off,
        num_key_blocks=num_blks,
        key_scales=cache.key_scales,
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
    last_tb = max(0, tail_blks_max - 1)
    # Straddle the 32-block bitmask boundary (25 & 33 when cap=160), leaving block 32 unselected.
    b25, b33 = min(25, last_tb), min(33, last_tb)
    row0 = _i32(
        [
            fb0 + 2,
            1,
            fb0,
            fb0 + last_tb,
            0,
            fb0 + 2,
            -1,
            fb0 + tail_blks_max + 9,
            2,
            fb0 + 3,
            fb0 + b25,
            fb0 + b33,
        ],
        dev,
    )
    row1 = _i32([last_tb, 0, 2, 2, -3, tail_blks_max + 5, 1, 3, 0, -1, b25, b33], dev)
    n_row, q_dim = row0.numel(), (seq_q if per_query else 1)
    shape = (batch, q_dim, kv_heads, 14) if per_head else (batch, q_dim, 14)
    bi = _full_i32(shape, -1, dev)
    for qi in range(q_dim):
        r0, r1 = (row0.roll(qi), row1.roll(qi)) if per_query else (row0, row1)
        if per_head:
            bi[0, qi, 0, :n_row], bi[0, qi, 1, :n_row] = r0, r0.flip(0)
            bi[1, qi, 0, :n_row], bi[1, qi, 1, :n_row] = r1, r1.flip(0)
        else:
            bi[0, qi, :n_row], bi[1, qi, :n_row] = r0, r1
    if per_query:
        nb = _full_i32((batch, seq_q), n_row, dev)
        if seq_q >= 2:
            nb[1, 0] = 0
        return bi, nb
    return bi, _i32([[n_row], [n_row - 1]], dev)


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
    gqa, frozen_tok = q_heads // kv_heads, active_pages * int(pool.page_tokens)

    k_pool_f, v_pool_f = decode_trellis_kv_pool(pool)
    k_frz = k_pool_f[:active_pages].permute(1, 0, 2, 3).reshape(kv_heads, frozen_tok, head_dim)
    v_frz = v_pool_f[:active_pages].permute(1, 0, 2, 3).reshape(kv_heads, frozen_tok, head_dim)
    k_flat = torch.cat((k_frz, tk[0, :active_tail].transpose(0, 1).to(_FP32)), dim=1)
    v_flat = torch.cat((v_frz, tv[0, :active_tail].transpose(0, 1).to(_FP32)), dim=1)

    ref_out = torch.zeros((batch, seq_q, q_heads, head_dim), dtype=_FP32, device=dev)
    ref_lse = torch.full((batch, seq_q, q_heads), -float("inf"), dtype=_FP32, device=dev)
    pos_flat = torch.arange(frozen_tok + active_tail, device=dev, dtype=torch.int64)
    blk_flat = pos_flat // SPARSE_BLOCK_TOKENS
    for qi in range(seq_q):
        p_q = q_off + qi
        open_start = ((p_q + 1) // SPARSE_BLOCK_TOKENS) * SPARSE_BLOCK_TOKENS
        sel = block_indices[0, qi, : int(num_blocks[0, qi].item())].to(torch.int64)
        vis = (pos_flat <= p_q) & (
            (blk_flat[:, None] == sel[None, :]).any(dim=-1) | (pos_flat >= open_start)
        )
        for h_kv in range(kv_heads):
            q_g = q[0, qi, h_kv * gqa : (h_kv + 1) * gqa].to(_FP32)
            sc = ((q_g @ k_flat[h_kv].T) * (head_dim**-0.5)).masked_fill(
                ~vis[None, :], -float("inf")
            )
            m = sc.amax(dim=-1)
            ex = torch.exp(sc - m[:, None]).masked_fill(~vis[None, :], 0.0)
            den = ex.sum(dim=-1)
            ref_out[0, qi, h_kv * gqa : (h_kv + 1) * gqa] = (ex @ v_flat[h_kv]) / den[:, None]
            ref_lse[0, qi, h_kv * gqa : (h_kv + 1) * gqa] = m + torch.log(den)
    return ref_out.to(q.dtype), ref_lse


def test_trellis_sparse_tail_validation_and_meta() -> None:
    """Validate canonical sparse+tail num_pages requirement and meta-device tracing."""
    meta = torch.device("meta")
    pool = TrellisKVPagePool.empty(4, 2, 128, device=meta)
    q = torch.empty((2, 4, 8, 128), dtype=_BF16, device=meta)
    pt = torch.empty((2, 4), dtype=_I32, device=meta)
    np = torch.empty((2,), dtype=_I32, device=meta)
    bi = torch.empty((2, 4, 16), dtype=_I32, device=meta)
    nb = torch.empty((2, 4), dtype=_I32, device=meta)
    tk = torch.empty((2, 64, 2, 128), dtype=_BF16, device=meta)
    tail_kw: dict[str, Any] = {
        "block_indices": bi,
        "num_blocks": nb,
        "block_tokens": 4,
        "tail_key": tk,
        "tail_value": torch.empty_like(tk),
        "tail_len": torch.empty((2,), dtype=_I32, device=meta),
    }
    for fn in (trellis_attention, trellis_kv_attention_reference):
        with pytest.raises(ValueError, match="num_pages is required when combining sparse"):
            fn(q, pool, pt, None, **tail_kw)

    out, lse = trellis_attention(q, pool, pt, np, return_lse=True, **tail_kw)
    assert (out.device.type, out.shape, out.dtype, lse.shape, lse.dtype) == (
        "meta",
        q.shape,
        q.dtype,
        (2, 4, 8),
        _FP32,
    )
    out_cap = trellis_attention(q, pool, pt, np, block_indices=bi, num_blocks=nb, block_tokens=4)
    assert (out_cap.device.type, out_cap.shape) == ("meta", q.shape)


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
    pool, k_raw, pt_full = _make_pool_and_pt(
        8,
        2,
        head_dim,
        page_tokens=page_tokens,
        seed=9801,
        poison_from=3,
        poison_scale=(25.0, 10.0, -50.0),
        device=dev,
    )
    pt, np = (pt_full if use_pt else None), _i32([3, 0], dev)
    q = make_peaky_query(k_raw[:3], 2, 8, seq_q, seed=9802)

    tk, tv = _rand_tail(2, tail_cap, 2, head_dim, dev)
    if tail_cap >= 8:
        tk[0, 4:8], tv[0, 4:8] = 20.0, -40.0
        if tail_cap >= 136:
            tk[0, 128:132], tv[0, 128:132] = 20.0, -40.0  # poison unselected tail block 32
        tl0 = min(
            tail_cap,
            (min(tail_cap, max(seq_q + 4, tail_cap - 5)) // 4) * 4 + min(3, tail_cap % 4 or 3),
        )
        tl1 = (min(tail_cap, max(seq_q + 4, tail_cap - 8)) // 4) * 4
    else:
        tl0, tl1 = min(tail_cap, max(seq_q, tail_cap - 1)), min(tail_cap, max(seq_q + 2, 1))
    tl = _i32([tl0, tl1], dev)

    bi, nb = _build_sparse_tail_routes(
        batch=2,
        kv_heads=2,
        seq_q=seq_q,
        fb0=3 * (page_tokens // SPARSE_BLOCK_TOKENS),
        tail_blks_max=max(1, tail_cap // 4),
        per_query=per_query,
        per_head=per_head,
        dev=dev,
    )
    sinks = torch.linspace(-0.8, 0.4, 8, dtype=_FP32, device=dev)
    gate = torch.randn((2, seq_q, 8, 1), dtype=_BF16, device=dev)
    tail_kw = {
        "tail_key": tk,
        "tail_value": tv,
        "tail_len": tl,
        "sinks": sinks,
        "block_tokens": SPARSE_BLOCK_TOKENS,
    }

    with torch.inference_mode():
        _assert_sparse_attn(
            q,
            pool,
            pt,
            np,
            block_indices=bi,
            num_blocks=nb,
            attn_gate=gate,
            is_causal=causal,
            window_left=96 if causal else None,
            window_right=None if causal else 200,
            **tail_kw,
        )
        if tail_cap == 64 and seq_q == 4 and per_query and not per_head:
            # Verify sparse + num_pages without tail caps frozen pages, plus 0-block tail.
            _assert_sparse_attn(
                q,
                pool,
                pt,
                np,
                block_indices=bi,
                num_blocks=nb,
                block_tokens=SPARSE_BLOCK_TOKENS,
                sinks=sinks,
            )
            bi0 = torch.empty((2, seq_q, 0), dtype=_I32, device=dev)
            nb0 = torch.zeros((2, seq_q), dtype=_I32, device=dev)
            _assert_sparse_attn(
                q, pool, pt, np, block_indices=bi0, num_blocks=nb0, is_causal=True, **tail_kw
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("seq_q", "active_tail", "commit"), [(1, 39, True), (4, 39, False), (4, 36, False)]
)
def test_trellis_sparse_tail_end_to_end_textbook_qsa(
    seq_q: int, active_tail: int, commit: bool
) -> None:
    """Prove update_sparse_indexer_keys_ + sparse_indexer_topk + sparse tail == textbook QSA."""
    dev = torch.device("cuda")
    torch.manual_seed(9850 + seq_q * 10 + active_tail)
    active_pages, frozen_tok = 3, 192
    total_tok = frozen_tok + active_tail

    pool, k_raw, pt = _make_pool_and_pt(
        4,
        2,
        128,
        batch=1,
        seed=9851,
        poison_from=active_pages,
        poison_scale=(0.0, 15.0, -30.0),
        device=dev,
    )
    tk, tv = _rand_tail(1, 64, 2, 128, dev, scale=0.5)
    k_idx = torch.randn((1, total_tok, 64), device=dev, dtype=_BF16) * 0.6
    k_idx[:, frozen_tok : frozen_tok + 4] *= 3.0
    k_idx[:, frozen_tok + 16 : frozen_tok + 20] *= 3.0
    angles = torch.linspace(0.0, 2.0, total_tok * 32, device=dev).view(1, total_tok, 32)
    cos = torch.cos(angles).to(_BF16)
    sin = torch.sin(angles).to(_BF16)
    cache = SparseIndexerKeyCache.empty(
        1,
        max_blocks=128,
        head_dim=64,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=32,
        dtype=_BF16,
        device=dev,
    )
    c_len = total_tok if commit else (total_tok - seq_q)

    with torch.inference_mode():
        n_blks = update_sparse_indexer_keys_(
            k_idx[:, :c_len], cache, start_pos=0, cos=cos[:, :c_len], sin=sin[:, :c_len]
        )
        if not commit:
            n_blks = update_sparse_indexer_keys_(
                k_idx[:, c_len:], cache, start_pos=c_len, cos=cos[:, c_len:], sin=sin[:, c_len:]
            )
        q_off = total_tok - seq_q
        q_idx = torch.randn((1, seq_q, 4, 64), device=dev, dtype=_BF16)
        bi, nb = _run_indexer_topk(
            cache, q_idx, top_k=12, block_tokens=4, q_off=q_off, num_blks=n_blks
        )
        q = make_peaky_query(k_raw[:active_pages], 1, 8, seq_q, seed=9852)
        out, lse = trellis_attention(
            q,
            pool,
            pt,
            _i32([active_pages], dev),
            block_indices=bi,
            num_blocks=nb,
            block_tokens=SPARSE_BLOCK_TOKENS,
            tail_key=tk,
            tail_value=tv,
            tail_len=_i32([active_tail], dev),
            is_causal=True,
            return_lse=True,
        )

    ref_out, ref_lse = _flat_textbook_qsa_oracle(
        q, pool, tk, tv, bi, nb, active_pages=active_pages, active_tail=active_tail, q_off=q_off
    )
    assert_sparse_parity(out, lse, ref_out, ref_lse)

    frozen_blks, total_tail_blks = active_pages * 16, active_tail // SPARSE_BLOCK_TOKENS
    last_sel = bi[0, -1, : int(nb[0, -1].item())]
    assert bool((last_sel < frozen_blks).any().item())
    in_tail = (last_sel >= frozen_blks) & (last_sel < frozen_blks + total_tail_blks)
    assert 0 < int(in_tail.sum().item()) < total_tail_blks


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_tail_opcheck_compile_and_graph() -> None:
    """Verify opcheck, fullgraph dynamic torch.compile, and graph replay for sparse + live tail."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9880)
    pool, k_raw, pt = _make_pool_and_pt(8, 2, 128, seed=9881, device=dev)
    np, tl = _i32([3, 2], dev), _i32([27, 19], dev)
    tk, tv = _rand_tail(2, 64, 2, 128, dev)
    q4 = make_peaky_query(k_raw[:3], 2, 8, 4, seed=9882)
    bi4 = torch.randint(0, 60, (2, 4, 16), dtype=_I32, device=dev)
    nb4 = _full_i32((2, 4), 14, dev)

    with torch.inference_mode():
        tail_flags = (None, None, True, -1, -1, None, -1, None, 0, None)
        op_args = (q4, *pool.buffers(), pt, np, bi4, nb4, 4, tk, tv, tl, *tail_flags)
        res_op = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention.default, op_args, test_utils=OPCHECK_UTILS
        )
        assert set(res_op.values()) == {"SUCCESS"}

        sp_kw: dict[str, Any] = {
            "block_tokens": 4,
            "tail_key": tk,
            "tail_value": tv,
            "tail_len": tl,
            "is_causal": True,
        }
        counter = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _comp(q_i: torch.Tensor, bi_i: torch.Tensor, nb_i: torch.Tensor):
            return trellis_attention(
                q_i, pool, pt, np, block_indices=bi_i, num_blocks=nb_i, return_lse=True, **sp_kw
            )

        for seq_q_c in (3, 4, 6):
            qc = make_peaky_query(k_raw[:3], 2, 8, seq_q_c, seed=9885 + seq_q_c)
            bic = torch.randint(0, 60, (2, seq_q_c, 16), dtype=_I32, device=dev)
            nbc = _full_i32((2, seq_q_c), 12, dev)
            out_c, lse_c = _comp(qc, bic, nbc)
            ref_c, rlse_c = trellis_kv_attention_reference(
                qc, pool, pt, np, block_indices=bic, num_blocks=nbc, **sp_kw
            )
            assert_sparse_parity(out_c, lse_c, ref_c, rlse_c)
        assert counter.frame_count == 1

        np_g, tl_g, bi_g, nb_g = np.clone(), tl.clone(), bi4.clone(), nb4.clone()
        out_g = torch.full_like(q4, float("nan"))
        lse_g = torch.full((2, 4, 8), float("nan"), dtype=_FP32, device=dev)
        g_kw = {**sp_kw, "block_indices": bi_g, "num_blocks": nb_g, "tail_len": tl_g}
        for _ in range(2):
            trellis_attention(q4, pool, pt, np_g, return_lse=True, **g_kw)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention(q4, pool, pt, np_g, return_lse=True, **g_kw)
            out_g.copy_(o_cap)
            lse_g.copy_(l_cap)

        for np_s, tl_s, nb_s in (
            ([3, 2], [27, 19], 14),
            ([5, 0], [15, 36], 10),
            ([4, 6], [0, 7], 16),
            ([2, 3], [0, 0], 12),
        ):
            np_g.copy_(_i32(np_s, dev))
            tl_g.copy_(_i32(tl_s, dev))
            bi_g.copy_(torch.randint(0, 100, bi_g.shape, dtype=_I32, device=dev))
            nb_g.fill_(nb_s)
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_g, rlse_g = trellis_kv_attention_reference(q4, pool, pt, np_g, **g_kw)
            assert_sparse_parity(out_g, lse_g, ref_g, rlse_g)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_tail_fused_launch_and_tail_only_pool() -> None:
    """Verify sparse tail mask fuses into trellis_kv_prep_query_int8_kernel with 0 frozen pages."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9890)
    pool, k_raw, pt = _make_pool_and_pt(4, 2, 128, seed=9891, device=dev)
    np, tl = _i32([2, 1], dev), _i32([27, 19], dev)
    tk, tv = _rand_tail(2, 64, 2, 128, dev)
    t_kw: dict[str, Any] = {
        "block_tokens": 4,
        "tail_key": tk,
        "tail_value": tv,
        "tail_len": tl,
        "is_causal": True,
    }

    with torch.inference_mode():
        for seq_q in (1, 4):
            q = make_peaky_query(k_raw[:2], 2, 8, seq_q, seed=9892 + seq_q)
            bi = torch.randint(0, 40, (2, seq_q, 16), dtype=_I32, device=dev)
            nb = _full_i32((2, seq_q), 12, dev)
            with capture_triton_launches() as launches:
                trellis_attention(
                    q, pool, pt, np, block_indices=bi, num_blocks=nb, return_lse=True, **t_kw
                )
            assert launches[0] == "trellis_kv_prep_query_int8_kernel"
            assert launches.count("trellis_kv_prep_query_int8_kernel") == 1
            assert not any("tail_mask" in name for name in launches)

        # Cold-start zero-frozen-pages pool exercises HAS_Q_PREP=False, HAS_TAIL_MASK=True.
        empty_pool = TrellisKVPagePool.empty(0, 2, 128, device=dev)
        tk_c, tv_c = tk.clone(), tv.clone()
        tk_c[:, 4:8], tv_c[:, 4:8] = 20.0, -40.0
        q_cold = torch.randn((2, 4, 8, 128), dtype=_BF16, device=dev) * 0.4
        bi_c = _i32([0, 2, 3, 5], dev).view(1, 1, 4).expand(2, 4, 4).contiguous()
        cold_kw = {
            **t_kw,
            "num_pages": _i32([0, 0], dev),
            "block_indices": bi_c,
            "num_blocks": _full_i32((2, 4), 4, dev),
            "tail_key": tk_c,
            "tail_value": tv_c,
        }
        with capture_triton_launches() as cold_launches:
            out_e, lse_e = trellis_attention(q_cold, empty_pool, return_lse=True, **cold_kw)
        assert cold_launches[0] == "trellis_kv_prep_query_int8_kernel"
        ref_c, rlse_c = trellis_kv_attention_reference(q_cold, empty_pool, **cold_kw)
        assert_sparse_parity(out_e, lse_e, ref_c, rlse_c)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_fused_small_live_tail_dispatch_and_tail_only(head_dim: int) -> None:
    """Verify small live-tail fusion dispatch boundaries and single-kernel tail-only parity."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9910 + head_dim)
    pool, _, pt = _make_pool_and_pt(4, 2, head_dim, seed=9911 + head_dim, device=dev)
    np_t = _i32([2, 1], dev)
    empty_pool = TrellisKVPagePool.empty(0, 2, head_dim, device=dev)
    o_w = _make_convrot_weight(16, head_dim, dev)
    target = AcceleratorTarget.from_device(dev)
    arch_cfg = resolve_amd_arch(target) if rdna4_available() else resolve_nvidia_arch(target)
    assert arch_cfg is not None
    fused_thr = arch_cfg.fused_tail_max_cap
    fused_cap = fused_thr.limit
    raw_caps = (16, 128) if fused_cap is None else (16, fused_cap, fused_cap + 64)
    caps = tuple(dict.fromkeys(c for c in raw_caps if c > 0))

    with torch.inference_mode():
        for seq_q in (1, 4):
            # Use B=1 for MTP (seq_q=4) so fused-tail threshold probes stay independent of
            # batched-MTP 2-D live_tail routing on smaller-WGP GPUs (e.g. gfx1200).
            b_case = 1 if seq_q > 1 else 2
            pt_case, np_case = pt[:b_case], np_t[:b_case]
            for cap in caps:
                expect_fused = fused_thr.allows(cap)
                q = torch.randn((b_case, seq_q, 16, head_dim), dtype=_BF16, device=dev)
                tk, tv = _rand_tail(b_case, cap, 2, head_dim, dev, scale=1.0)
                tl = _i32([min(7, cap), min(13, cap)][:b_case], dev)
                for prep_w in (None, o_w):
                    with capture_triton_launches() as launches:
                        trellis_attention(
                            q,
                            pool,
                            pt_case,
                            np_case,
                            tail_key=tk,
                            tail_value=tv,
                            tail_len=tl,
                            is_causal=True,
                            prepare_for=prep_w,
                        )
                    assert ("trellis_kv_live_tail_attn_kernel" not in launches) == expect_fused

        q1 = torch.randn((2, 1, 16, head_dim), dtype=_BF16, device=dev) * 0.5
        tk16, tv16 = _rand_tail(2, 16, 2, head_dim, dev)
        sinks = torch.randn((16,), dtype=_FP32, device=dev) * 0.5
        gate_vec = torch.randn((2, 1, 16, head_dim), dtype=_BF16, device=dev)
        gate_sc = torch.randn((2, 1, 16, 1), dtype=_BF16, device=dev)
        base_kw = {
            "num_pages": _i32([0, 0], dev),
            "tail_key": tk16,
            "tail_value": tv16,
            "tail_len": _i32([0, 11], dev),
            "sinks": sinks,
            "is_causal": True,
        }

        for prep_w, gate in ((None, gate_vec), (o_w, gate_vec), (o_w, gate_sc)):
            with capture_triton_launches() as launches:
                out_or_prep, lse_t = trellis_attention(
                    q1, empty_pool, attn_gate=gate, return_lse=True, prepare_for=prep_w, **base_kw
                )
            assert "trellis_kv_live_tail_attn_kernel" not in launches
            ref_t, rlse_t = trellis_kv_attention_reference(
                q1, empty_pool, attn_gate=gate, **base_kw
            )
            if prep_w is None:
                assert len(launches) == 1
                assert isinstance(out_or_prep, torch.Tensor)
                torch.testing.assert_close(out_or_prep.float(), ref_t.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(lse_t, rlse_t, atol=2e-2, rtol=2e-2)
            else:
                _assert_convrot_parity(
                    out_or_prep, lse_t, ref_t, rlse_t, o_w, lse_tol=2e-2, lin_tol=8e-2
                )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_batched_mtp_routes_to_separate_live_tail(head_dim: int) -> None:
    """High-batch MTP at tail_cap=16 routes to 2-D live_tail once it fills >= 0.5 SM waves."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9950 + head_dim)
    b_mtp = 32
    q_bm = torch.randn((b_mtp, 4, 32, head_dim), dtype=_BF16, device=dev) * 0.5
    pool_bm, _, pt_bm = _make_pool_and_pt(4, 4, head_dim, seed=9950 + head_dim, device=dev)
    pt_bm = pt_bm[:1].expand(b_mtp, -1).contiguous()
    np_bm = _i32([2] * b_mtp, dev)
    tk_bm, tv_bm = _rand_tail(b_mtp, 16, 4, head_dim, dev, scale=0.5)
    tl_bm = _i32([16] * b_mtp, dev)
    with torch.inference_mode():
        with capture_triton_launches() as bm_launches:
            out_bm, lse_bm = trellis_attention(
                q_bm,
                pool_bm,
                pt_bm,
                np_bm,
                tail_key=tk_bm,
                tail_value=tv_bm,
                tail_len=tl_bm,
                is_causal=True,
                return_lse=True,
            )
        assert "trellis_kv_live_tail_attn_kernel" in bm_launches
        ref_bm, ref_lse_bm = trellis_kv_attention_reference(
            q_bm[:2],
            pool_bm,
            pt_bm[:2],
            np_bm[:2],
            tail_key=tk_bm[:2],
            tail_value=tv_bm[:2],
            tail_len=tl_bm[:2],
            is_causal=True,
        )
        assert_sparse_parity(out_bm[:2], lse_bm[:2], ref_bm, ref_lse_bm)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_fused_small_live_tail_sparse_and_window_parity(head_dim: int) -> None:
    """Verify fused small live-tail sparse/window/non-contig and MTP-4 ConvRot parity."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9920 + head_dim)
    pool, _, pt = _make_pool_and_pt(4, 2, head_dim, seed=9921 + head_dim, device=dev)
    np_t = _i32([2, 1], dev)
    sinks = torch.randn((16,), dtype=_FP32, device=dev) * 0.5
    o_w = _make_convrot_weight(16, head_dim, dev)

    with torch.inference_mode():
        bi_ph = _i32(
            [
                [[[0, 2, 32, 34, 35], [1, 3, 32, 35, 36]]],
                [[[0, 1, 16, 18, 19], [0, 2, 16, 18, 20]]],
            ],
            dev,
        )
        nb_ph = _i32([[5], [5]], dev)
        is_amd = rdna4_available()
        cap_cases = (
            (
                16,
                (
                    ([0, 99], None, None, True),
                    ([1, 3], None, None, True),
                    ([11, 15], 8, 0, False),
                    ([9, 13], 1 << 40, None, True),
                ),
            ),
            (64, (([27, 63], 12, 0, False), ([19, 41], 1 << 40, None, True))),
        )
        for dtype in (_BF16, _FP16):
            q_nc = torch.randn((2, 2, 1, 16, head_dim), dtype=dtype, device=dev)[:, 1] * 0.4
            for cap_nc, cases_nc in cap_cases:
                tk_nc = (
                    torch.randn((2, cap_nc, 2, 2, head_dim), dtype=dtype, device=dev)[:, :, 1] * 0.3
                )
                tv_nc = (
                    torch.randn((2, cap_nc, 2, 2, head_dim), dtype=dtype, device=dev)[:, :, 1] * 0.3
                )
                tk_nc[:, 4:8], tv_nc[:, 4:8] = 20.0, -40.0
                nc_base = {
                    "block_indices": bi_ph,
                    "num_blocks": nb_ph,
                    "block_tokens": 4,
                    "tail_key": tk_nc,
                    "tail_value": tv_nc,
                    "sinks": sinks,
                }
                for tl_vals, w_left, w_right, causal in cases_nc:
                    kw = {
                        **nc_base,
                        "tail_len": _i32(tl_vals, dev),
                        "is_causal": causal,
                        "window_left": w_left,
                        "window_right": w_right,
                    }
                    with capture_triton_launches() as l_s:
                        out_s, lse_s = trellis_attention(
                            q_nc, pool, pt, np_t, return_lse=True, **kw
                        )
                    assert ("trellis_kv_live_tail_attn_kernel" not in l_s) == (
                        cap_nc <= 16 or is_amd
                    )
                    ref_s, rlse_s = trellis_kv_attention_reference(q_nc, pool, pt, np_t, **kw)
                    assert_sparse_parity(out_s, lse_s, ref_s, rlse_s)

        # MTP-4 per-query + per-head sparse fused small tail (seq_q=4, tail_cap=12) + ConvRot.
        # tail_cap=12 (<16) exercises all 3 tail blocks (0..3, poisoned 4..7, 8..11) while
        # guaranteeing fused-tail routing on every GPU including 14-WGP gfx1200.
        q4 = torch.randn((2, 4, 16, head_dim), dtype=_BF16, device=dev) * 0.4
        tk4, tv4 = _rand_tail(2, 12, 2, head_dim, dev, scale=0.3)
        tk4[:, 4:8], tv4[:, 4:8] = 20.0, -40.0
        bi4 = torch.zeros((2, 4, 2, 6), dtype=_I32, device=dev)
        bi4[0, :, :, :4], bi4[1, :, :, :4] = _i32([0, 3, 32, 34], dev), _i32([1, 2, 16, 18], dev)
        gate4 = torch.randn((2, 4, 16, head_dim), dtype=_BF16, device=dev)
        mtp_kw: dict[str, Any] = {
            "block_indices": bi4,
            "num_blocks": _full_i32((2, 4), 4, dev),
            "block_tokens": 4,
            "tail_key": tk4,
            "tail_value": tv4,
            "tail_len": _i32([11, 12], dev),
            "sinks": sinks,
            "attn_gate": gate4,
            "is_causal": True,
            "window_left": 20,
        }
        with capture_triton_launches() as launches4:
            prep4, lse4 = trellis_attention(
                q4, pool, pt, np_t, return_lse=True, prepare_for=o_w, **mtp_kw
            )
        assert "trellis_kv_live_tail_attn_kernel" not in launches4
        ref4, rlse4 = trellis_kv_attention_reference(q4, pool, pt, np_t, **mtp_kw)
        _assert_convrot_parity(prep4, lse4, ref4, rlse4, o_w, lse_tol=3e-2, lin_tol=1.2e-1)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    (
        "batch",
        "seq_q",
        "q_heads",
        "kv_heads",
        "head_dim",
        "tail_cap",
        "is_causal",
        "expect_pack",
        "expect_multi_split",
    ),
    [
        # pack_gqa=True, unaligned m_real_tail = 6 (% block_m != 0), multi-split on all 7 GPUs
        (2, 3, 4, 2, 128, 512, True, True, True),
        # pack_gqa=True, seq_q > FUSED_TAIL_MAX_SEQ_Q (8) & tail_cap=16 -> 1-split on all 7 GPUs
        (2, 9, 4, 2, 128, 16, True, True, False),
        # pack_gqa=False (seq_q >= 64), m_real_tail = 67 (% block_m != 0), multi-split on all 7 GPUs
        (2, 67, 4, 2, 128, 512, True, False, True),
        # pack_gqa=False, tail_cap=16 -> 1-split on all 7 GPUs (non-causal keeps all 67 rows live)
        (2, 67, 4, 2, 128, 16, False, False, False),
        # D=256, m_real_tail = 1 (16x compact-partials savings corner), bh_t > 0, multi-split
        (2, 1, 2, 2, 256, 512, True, True, True),
    ],
)
def test_trellis_compact_tail_partials_unaligned_m_real(
    batch: int,
    seq_q: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    tail_cap: int,
    is_causal: bool,
    expect_pack: bool,
    expect_multi_split: bool,
) -> None:
    """Verify separate live-tail compact [..., m_real_tail, D] partials across split/pack modes."""
    dev = torch.device("cuda:0")
    target = AcceleratorTarget.from_device(dev)
    mps = device_multiprocessor_count(dev)
    inp = AttentionInputs(
        batch=batch,
        seq_q=seq_q,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_tokens=16,
        max_pages=0,
        max_blocks=0,
        tail_cap=tail_cap,
        has_frozen=False,
        has_tail=True,
        is_sparse=False,
        sparse_per_query=False,
        has_sparse_window=False,
        frozen_left=-1,
        needs_rot_buf=False,
        block_tokens=1,
    )
    plan = (
        _trellis_kv_amd_backend.BACKEND.plan(target, inp, num_wgps=mps)
        if rdna4_available()
        else _trellis_kv_nv_backend.BACKEND.plan(target, inp, num_sms=mps)
    )
    m_real_tail = (seq_q * (q_heads // kv_heads)) if expect_pack else seq_q
    assert plan.use_fused_small_tail is False
    assert plan.pack_gqa_tail is expect_pack
    assert (plan.tail_split_k > 1) is expect_multi_split
    assert m_real_tail % plan.tail_block_m != 0

    torch.manual_seed(9940 + batch * 13 + seq_q + head_dim + tail_cap)
    empty_pool = TrellisKVPagePool.empty(0, kv_heads, head_dim, device=dev)
    empty_pt = torch.empty((batch, 0), dtype=_I32, device=dev)
    zero_np = torch.zeros((batch,), dtype=_I32, device=dev)
    q = torch.randn((batch, seq_q, q_heads, head_dim), dtype=_BF16, device=dev) * 0.4
    tk, tv = _rand_tail(batch, tail_cap, kv_heads, head_dim, dev, scale=0.3)
    tl = _i32([max(1, tail_cap - ((i * 7) % max(1, min(19, tail_cap)))) for i in range(batch)], dev)
    kw: dict[str, Any] = {
        "tail_key": tk,
        "tail_value": tv,
        "tail_len": tl,
        "is_causal": is_causal,
    }
    with torch.inference_mode():
        with capture_triton_launches() as launches:
            out, lse = trellis_attention(q, empty_pool, empty_pt, zero_np, return_lse=True, **kw)
        assert list(launches) == [
            "trellis_kv_live_tail_attn_kernel",
            "trellis_kv_split_reduce_unrotate_kernel",
        ]
        ref, rlse = trellis_kv_attention_reference(q, empty_pool, empty_pt, zero_np, **kw)
        assert_sparse_parity(out, lse, ref, rlse)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_zero_page_fast_skip_parity(head_dim: int) -> None:
    """Verify num_pages==0 fast-skip for dense, 2-word sparse tail (cap=192), and ConvRot."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9950 + head_dim)
    pool, _, _ = _make_pool_and_pt(4, 2, head_dim, seed=9951 + head_dim, poison_from=2, device=dev)
    pt, tl = _i32([[2, 3, 2, 3], [0, 1, 2, 3]], dev), _i32([147, 155], dev)
    tk_d, tv_d = _rand_tail(2, 192, 2, head_dim, dev, scale=0.3)
    tk_s, tv_s = tk_d.clone(), tv_d.clone()
    tk_s[:, 128:132], tv_s[:, 128:132] = 20.0, -40.0
    sinks = torch.randn((16,), dtype=_FP32, device=dev) * 0.4
    o_w = _make_convrot_weight(16, head_dim, dev)

    with torch.inference_mode():
        for seq_q in (1, 4):
            q = torch.randn((2, seq_q, 16, head_dim), dtype=_BF16, device=dev)
            gate = torch.randn((2, seq_q, 16, head_dim), dtype=_BF16, device=dev)
            for np_vals in ([0, 0], [0, 2]):
                np_cur, fb1 = _i32(np_vals, dev), np_vals[1] * 16
                bi_rows = _i32([[0, 2, 33, 35], [0, 3, fb1, fb1 + 33]], dev)
                bi_cur = bi_rows.unsqueeze(1).expand(2, seq_q, 4).contiguous()
                nb_cur = _full_i32((2, seq_q), 4, dev)
                for is_sp in (False, True):
                    kw: dict[str, Any] = {
                        "block_indices": bi_cur if is_sp else None,
                        "num_blocks": nb_cur if is_sp else None,
                        "block_tokens": 4 if is_sp else 1,
                        "tail_key": tk_s if is_sp else tk_d,
                        "tail_value": tv_s if is_sp else tv_d,
                        "tail_len": tl,
                        "sinks": sinks,
                        "attn_gate": gate,
                        "is_causal": True,
                    }
                    _, _, ref_fp, rlse_fp = _assert_sparse_attn(q, pool, pt, np_cur, **kw)
                    prep_c, lse_c = trellis_attention(
                        q, pool, pt, np_cur, return_lse=True, prepare_for=o_w, **kw
                    )
                    _assert_convrot_parity(
                        prep_c, lse_c, ref_fp, rlse_fp, o_w, lse_tol=3e-2, lin_tol=1.5e-1
                    )

        q1 = torch.randn((2, 1, 16, head_dim), dtype=_BF16, device=dev) * 0.4
        out_empty, lse_empty = trellis_attention(
            q1, pool, pt, _i32([0, 0], dev), sinks=sinks, return_lse=True
        )
        assert (out_empty == 0).all()
        torch.testing.assert_close(
            lse_empty, sinks.view(1, 1, 16).expand(2, 1, 16), atol=1e-4, rtol=1e-4
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("mode", ["small_tail", "zero_page_skip"])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_fused_tail_and_zero_page_skip_compile_and_graph(mode: str, head_dim: int) -> None:
    """Verify fullgraph dynamic compile & CUDA/HIP Graph replay for small tail & num_pages 0<->N."""
    dev = torch.device("cuda:0")
    is_skip = mode == "zero_page_skip"
    torch.manual_seed((9960 if is_skip else 9930) + head_dim)
    pool, _, pt_full = _make_pool_and_pt(
        4, 2, head_dim, seed=(9961 if is_skip else 9931) + head_dim, device=dev
    )
    pt = _i32([[0, 1], [0, 1]], dev) if is_skip else pt_full
    q1 = torch.randn((2, 1, 16, head_dim), dtype=_BF16, device=dev) * 0.4
    tk, tv = _rand_tail(2, 192 if is_skip else 16, 2, head_dim, dev, scale=0.3)
    sinks = torch.randn((16,), dtype=_FP32, device=dev) * 0.4 if is_skip else None
    gate1 = torch.randn((2, 1, 16, head_dim), dtype=_BF16, device=dev)
    o_w = _make_convrot_weight(16, head_dim, dev)
    np_g = _i32([0, 0] if is_skip else [2, 1], dev)
    tl_g = _i32([147, 35] if is_skip else [7, 13], dev)
    lin_tol = 1.5e-1 if is_skip else 1.2e-1
    steps = (
        (
            ([0, 0], [147, 35]),
            ([0, 2], [90, 155]),
            ([2, 0], [12, 140]),
            ([2, 2], [0, 19]),
            ([0, 0], [64, 0]),
        )
        if is_skip
        else ((None, [0, 0]), (None, [5, 11]), (None, [16, 1]), (None, [0, 0]))
    )

    def _run_proj(
        q_i: torch.Tensor,
        np_i: torch.Tensor,
        tk_i: torch.Tensor,
        tv_i: torch.Tensor,
        tl_i: torch.Tensor,
        g_i: torch.Tensor,
    ):
        out_c, lse_c = trellis_attention(
            q_i,
            pool,
            pt,
            np_i,
            tail_key=tk_i,
            tail_value=tv_i,
            tail_len=tl_i,
            sinks=sinks,
            attn_gate=g_i,
            is_causal=True,
            return_lse=True,
            prepare_for=o_w,
        )
        return linear(out_c, o_w), lse_c

    with torch.inference_mode():
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(_run_proj, backend=counter, fullgraph=True, dynamic=True)
        y_c, l_c = compiled(q1, np_g, tk, tv, tl_g, gate1)
        y_e, l_e = _run_proj(q1, np_g, tk, tv, tl_g, gate1)
        assert counter.frame_count == 1
        torch.testing.assert_close(y_c.float(), y_e.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(l_c, l_e, atol=1e-3, rtol=1e-3)

        y_buf = torch.full_like(y_e, float("nan"))
        l_buf = torch.full_like(l_e, float("nan"))
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            yg, lg = _run_proj(q1, np_g, tk, tv, tl_g, gate1)
            y_buf.copy_(yg)
            l_buf.copy_(lg)
        for np_s, tl_s in steps:
            if np_s is not None:
                np_g.copy_(_i32(np_s, dev))
            tl_g.copy_(_i32(tl_s, dev))
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_g, rlse_g = trellis_kv_attention_reference(
                q1,
                pool,
                pt,
                np_g,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                sinks=sinks,
                attn_gate=gate1,
                is_causal=True,
            )
            ref_y = linear(prepare_input(ref_g.reshape(2, 1, -1), o_w), o_w)
            torch.testing.assert_close(l_buf, rlse_g, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(
                y_buf.float(), ref_y.float().reshape_as(y_buf), atol=lin_tol, rtol=lin_tol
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
    head_dim: int, page_tokens: int, block_tokens: int
) -> None:
    """Verify block_tokens=(1..32), num_blocks=None, 4-D broadcast, and >128 sparse tail."""
    dev = torch.device("cuda")
    torch.manual_seed(7700 + head_dim + page_tokens * 7 + block_tokens)
    blks_per_page = page_tokens // block_tokens
    pool, k_raw, pt = _make_pool_and_pt(
        8, 2, head_dim, page_tokens=page_tokens, seed=7701, device=dev
    )
    np_t, tl = _i32([6, 4], dev), _i32([213, 145], dev)
    sinks = torch.linspace(-0.5, 0.5, 8, dtype=_FP32, device=dev)
    tk, tv = _rand_tail(2, 256, 2, head_dim, dev, scale=0.3)
    max_blk = 4 * blks_per_page + (145 // block_tokens)
    k_slots = min(32, max(8, max_blk))

    with torch.inference_mode():
        common: dict[str, Any] = {
            "num_blocks": None,
            "block_tokens": block_tokens,
            "tail_key": tk,
            "tail_value": tv,
            "tail_len": tl,
            "sinks": sinks,
            "is_causal": True,
            "window_left": 192,
            "query_offset": 200,
        }
        for seq_q in (1, 32):
            q = make_peaky_query(k_raw[:4], 2, 8, seq_q, seed=7710 + seq_q)
            bi = torch.randint(0, max_blk, (2, seq_q, k_slots), dtype=_I32, device=dev)
            bi[:, :, -3:], bi[0, 0, :] = -1, -1
            out, lse, _, _ = _assert_sparse_attn(q, pool, pt, np_t, block_indices=bi, **common)
            out_b1, lse_b1 = trellis_attention(
                q, pool, pt, np_t, block_indices=bi.unsqueeze(2), return_lse=True, **common
            )
            assert torch.equal(out_b1, out)
            assert torch.equal(lse_b1, lse)

        bi_4d = torch.randint(0, 8 * blks_per_page, (2, 4, 2, k_slots), dtype=_I32, device=dev)
        bi_4d[..., 0] = -1
        q_p = make_peaky_query(k_raw, 2, 8, 4, seed=7750)
        _assert_sparse_attn(
            q_p,
            pool,
            block_indices=bi_4d,
            num_blocks=None,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=120,
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_mistral5_nano_block_tokens_1_end_to_end() -> None:
    """End-to-end Mistral 5 Nano (D=256, GQA=16, K=2048, block_tokens=1) indexer -> attention."""
    dev = torch.device("cuda")
    torch.manual_seed(5500)
    num_pages, total_tokens = 48, 48 * 64
    pool, k_raw, pt = _make_pool_and_pt(num_pages, 2, 256, batch=1, seed=5501, device=dev)
    np_t = _i32([num_pages], dev)
    idx_cache = SparseIndexerKeyCache.empty(
        batch_size=1,
        max_blocks=total_tokens,
        head_dim=64,
        block_tokens=1,
        tail_ring_size=16,
        rope_dim=32,
        dtype=_BF16,
        device=dev,
    )
    k_idx = torch.randn((1, total_tokens, 64), dtype=_BF16, device=dev) * 0.5
    cos = torch.ones((1, total_tokens, 32), dtype=_BF16, device=dev)
    sin = torch.zeros((1, total_tokens, 32), dtype=_BF16, device=dev)

    with torch.inference_mode():
        n_blks = update_sparse_indexer_keys_(k_idx, idx_cache, start_pos=0, cos=cos, sin=sin)

        # 1. Decode (Q=1): indexer topk -> trellis_attention(num_blocks=None, block_tokens=1).
        q_idx_1 = torch.randn((1, 1, 4, 64), dtype=_BF16, device=dev)
        ids_1, cnts_1 = _run_indexer_topk(
            idx_cache, q_idx_1, top_k=2048, block_tokens=1, q_off=total_tokens - 1, num_blks=n_blks
        )
        q1 = make_peaky_query(k_raw, 1, 32, 1, seed=5502)
        with capture_triton_launches() as l1:
            out_1, lse_1 = trellis_attention(
                q1, pool, pt, np_t, block_indices=ids_1, block_tokens=1, return_lse=True
            )
        assert any("decode_m0" in n for n in l1)
        ref_1, rlse_1 = trellis_kv_attention_reference(
            q1, pool, pt, np_t, block_indices=ids_1, num_blocks=cnts_1, block_tokens=1
        )
        assert_sparse_parity(out_1, lse_1, ref_1, rlse_1)

        # 2. Chunked prefill (Q=128): sparse union + prefill at block_tokens=1, K=2048.
        q_idx_128 = torch.randn((1, 1, 4, 64), dtype=_BF16, device=dev).expand(
            1, 128, 4, 64
        ).contiguous() + 0.05 * torch.randn((1, 128, 4, 64), dtype=_BF16, device=dev)
        ids_128, cnts_128 = _run_indexer_topk(
            idx_cache,
            q_idx_128,
            top_k=2048,
            block_tokens=1,
            q_off=total_tokens - 128,
            num_blks=n_blks,
        )
        q128 = make_peaky_query(k_raw, 1, 32, 128, seed=5503)
        p_kw = {
            "block_indices": ids_128,
            "block_tokens": 1,
            "is_causal": True,
            "query_offset": total_tokens - 128,
        }
        with capture_triton_launches() as l128:
            out_128, lse_128 = trellis_attention(q128, pool, pt, np_t, return_lse=True, **p_kw)
        assert any("sparse_union_hash" in n for n in l128)
        assert any("prefill_m1" in n for n in l128)
        ref_128, rlse_128 = trellis_kv_attention_reference(
            q128, pool, pt, np_t, num_blocks=cnts_128, **p_kw
        )
        assert_sparse_parity(out_128, lse_128, ref_128, rlse_128)

        # 3. torch.compile(fullgraph=True, dynamic=True) with num_blocks=None, block_tokens=1.
        counter = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _comp_m5(q_i: torch.Tensor, bi_i: torch.Tensor):
            return trellis_attention(
                q_i, pool, pt, np_t, block_indices=bi_i, block_tokens=1, return_lse=True
            )

        for q_len in (4, 8):
            oc, lc = _comp_m5(q128[:, :q_len], ids_128[:, :q_len])
            assert torch.isfinite(oc).all()
            assert torch.isfinite(lc).all()
        assert counter.frame_count == 1

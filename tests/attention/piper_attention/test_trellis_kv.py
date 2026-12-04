"""Public-contract tests for TrellisKVPagePool freeze and dense/sparse decode operators."""

from __future__ import annotations

import math

import pytest
import torch
from _accelerators import rdna4_available, sm8x_available, sm12x_available
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    merge_attention_lse,
    trellis_attention_decode,
    trellis_kv_storage_specs,
)

_SPARSE_BLOCK_TOKENS = 4
_STATE_BITS = 11
_SIGNED_HADAMARD_MASK_256 = (
    0xF62B39F3,
    0x802576E6,
    0x910D4CFD,
    0x4F877B5A,
    0x259AFA6F,
    0xA414A619,
    0xA645CCC0,
    0x60F53CF1,
)
_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)

_TRELLIS_KV_GPU_AVAILABLE = rdna4_available() or sm8x_available() or sm12x_available()
_REQUIRE_TRELLIS_KV_GPU = pytest.mark.skipif(
    not _TRELLIS_KV_GPU_AVAILABLE,
    reason=(
        "TrellisKVPagePool compute kernels require an NVIDIA SM8x/SM12x or "
        "AMD RDNA4 (gfx1200/gfx1201) GPU"
    ),
)


def _signed_hadamard_inverse(values: torch.Tensor) -> torch.Tensor:
    head_dim = values.shape[-1]
    offsets = torch.arange(head_dim, device=values.device)
    word_index = offsets // 32
    selected = torch.full_like(word_index, _SIGNED_HADAMARD_MASK_256[0], dtype=torch.int64)
    for idx in range(1, head_dim // 32):
        selected = torch.where(word_index == idx, _SIGNED_HADAMARD_MASK_256[idx], selected)
    signs = (2 * ((selected >> (offsets % 32)) & 1) - 1).to(torch.float32)

    out = values.to(torch.float32)
    step = 1
    while step < head_dim:
        grouped = out.reshape(*out.shape[:-1], -1, 2, step)
        low, high = grouped.unbind(dim=-2)
        out = torch.stack((low + high, low - high), dim=-2).flatten(-3)
        step *= 2
    return (out * (1.0 / math.sqrt(head_dim))) * signs


def _decode_trellis_side(
    bitstreams: torch.Tensor,
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    head_dim: int,
) -> torch.Tensor:
    num_pages, kv_heads, page_tokens, wpb = bitstreams.shape
    total_tokens = num_pages * kv_heads * page_tokens
    if total_tokens == 0:
        return torch.empty(
            (num_pages, kv_heads, page_tokens, head_dim),
            dtype=torch.float32,
            device=bitstreams.device,
        )
    bs_row = bitstreams.reshape(total_tokens, wpb).to(torch.int64) & 0xFFFFFFFF
    seeds_row = seeds.reshape(total_tokens, 1).to(torch.int64) & 0xFFFF
    bs_ext = torch.cat([bs_row, seeds_row, torch.zeros_like(seeds_row)], dim=1)
    elem = torch.arange(head_dim, device=bitstreams.device, dtype=torch.int64)
    bit_off = elem * bpw
    wi = bit_off >> 5
    rel = bit_off & 31
    win = (bs_ext[:, wi] >> rel[None, :]) | (bs_ext[:, wi + 1] << (32 - rel[None, :]))
    states = win & ((1 << _STATE_BITS) - 1)
    h0 = (states * 0x009E3779) & 0xFFFFFFFF
    n0 = (h0 & 255) + ((h0 >> 8) & 255) + ((h0 >> 16) & 255) + (h0 >> 24) - 510
    q_int = ((n0 * 63 + 128) >> 8).to(torch.float32)
    scales_row = scales.reshape(total_tokens, 1).to(torch.float32)
    q_rot = (q_int * scales_row).view(num_pages, kv_heads, page_tokens, head_dim)
    return _signed_hadamard_inverse(q_rot)


def _decode_trellis_pool_ref(pool: TrellisKVPagePool) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = int(pool.head_dim)
    k = _decode_trellis_side(
        pool.key_bitstreams,
        pool.key_seeds,
        pool.key_scale,
        bpw=int(pool.key_bpw),
        head_dim=head_dim,
    )
    v = _decode_trellis_side(
        pool.value_bitstreams,
        pool.value_seeds,
        pool.value_scale,
        bpw=int(pool.value_bpw),
        head_dim=head_dim,
    )
    return k, v


def _trellis_attention_ref(  # noqa: PLR0912, PLR0913, PLR0915
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = query.device
    batch, q_heads, seq_q, head_dim = query.shape
    kv_heads = int(pool.kv_heads)
    page_tokens = int(pool.page_tokens)
    num_pool_pages = int(pool.num_pages)
    gqa = q_heads // kv_heads
    sm_scale = (head_dim**-0.5) if scale is None else float(scale)

    out = torch.zeros((batch, q_heads, seq_q, head_dim), dtype=torch.float32, device=dev)
    lse = torch.full((batch, q_heads, seq_q), -float("inf"), dtype=torch.float32, device=dev)
    if batch == 0:
        return out.to(query.dtype), lse

    k_pool, v_pool = _decode_trellis_pool_ref(pool)
    has_tail = tail_key is not None and tail_value is not None and tail_len is not None
    tail_cap = int(tail_key.shape[2]) if has_tail and tail_key is not None else 0
    blks4_per_page = page_tokens // _SPARSE_BLOCK_TOKENS
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    is_sparse = block_indices is not None

    q_f = query.to(torch.float32)
    sinks_f = sinks.to(torch.float32) if sinks is not None else None

    for b in range(batch):
        active_tail = (
            max(0, min(int(tail_len[b].item()), tail_cap))
            if has_tail and tail_len is not None
            else 0
        )
        for h_kv in range(kv_heads):
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            valid_parts: list[torch.Tensor] = []

            if is_sparse:
                assert block_indices is not None
                assert num_blocks is not None
                max_blks = int(block_indices.shape[-1])
                active_blks = max(0, min(int(num_blocks[b].item()), max_blks))
                row_blks = (
                    block_indices[b, h_kv, :active_blks]
                    if block_indices.ndim == 3
                    else block_indices[b, :active_blks]
                )
                if active_blks > 0:
                    blk_ids = row_blks.to(torch.int64)
                    if page_table is not None:
                        if max_pages > 0:
                            logical_p = blk_ids // blks4_per_page
                            in_tbl = (blk_ids >= 0) & (logical_p < max_pages)
                            safe_lp = torch.where(in_tbl, logical_p, 0)
                            phys_p = page_table[b, safe_lp].to(torch.int64)
                            valid_blk = in_tbl & (phys_p >= 0) & (phys_p < num_pool_pages)
                        else:
                            phys_p = torch.zeros_like(blk_ids)
                            valid_blk = torch.zeros_like(blk_ids, dtype=torch.bool)
                    else:
                        phys_p = blk_ids // blks4_per_page
                        valid_blk = (blk_ids >= 0) & (phys_p < num_pool_pages)
                    safe_p = torch.where(valid_blk, phys_p, 0)
                    b4_in_p = torch.where(valid_blk, blk_ids % blks4_per_page, 0)
                    tok_offs = (
                        b4_in_p[:, None] * _SPARSE_BLOCK_TOKENS
                        + torch.arange(_SPARSE_BLOCK_TOKENS, device=dev, dtype=torch.int64)[None, :]
                    )
                    if num_pool_pages > 0:
                        k_sel = k_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, head_dim)
                        v_sel = v_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, head_dim)
                    else:
                        k_sel = torch.zeros(
                            (active_blks * 4, head_dim), dtype=torch.float32, device=dev
                        )
                        v_sel = torch.zeros(
                            (active_blks * 4, head_dim), dtype=torch.float32, device=dev
                        )
                    v_mask = valid_blk[:, None].expand(-1, _SPARSE_BLOCK_TOKENS).reshape(-1)
                    k_parts.append(k_sel)
                    v_parts.append(v_sel)
                    valid_parts.append(v_mask)
                frozen_tokens = active_blks * _SPARSE_BLOCK_TOKENS
            else:
                assert num_pages is not None
                active_pages = max(0, min(int(num_pages[b].item()), max_pages))
                frozen_tokens = active_pages * page_tokens
                if active_pages > 0:
                    if page_table is not None:
                        phys_p = page_table[b, :active_pages].to(torch.int64)
                    else:
                        phys_p = torch.arange(active_pages, device=dev, dtype=torch.int64)
                    valid_p = (phys_p >= 0) & (phys_p < num_pool_pages)
                    safe_p = torch.where(valid_p, phys_p, 0)
                    if num_pool_pages > 0:
                        k_sel = k_pool[safe_p, h_kv].reshape(-1, head_dim)
                        v_sel = v_pool[safe_p, h_kv].reshape(-1, head_dim)
                    else:
                        k_sel = torch.zeros(
                            (frozen_tokens, head_dim), dtype=torch.float32, device=dev
                        )
                        v_sel = torch.zeros(
                            (frozen_tokens, head_dim), dtype=torch.float32, device=dev
                        )
                    v_mask = valid_p[:, None].expand(-1, page_tokens).reshape(-1)
                    k_parts.append(k_sel)
                    v_parts.append(v_sel)
                    valid_parts.append(v_mask)

            if active_tail > 0 and tail_key is not None and tail_value is not None:
                k_parts.append(tail_key[b, h_kv, :active_tail].to(torch.float32))
                v_parts.append(tail_value[b, h_kv, :active_tail].to(torch.float32))
                valid_parts.append(torch.ones((active_tail,), dtype=torch.bool, device=dev))

            hq_start = h_kv * gqa
            hq_end = hq_start + gqa
            q_grp = q_f[b, hq_start:hq_end]

            if not k_parts:
                if sinks_f is not None:
                    lse[b, hq_start:hq_end] = sinks_f[hq_start:hq_end, None].expand(gqa, seq_q)
                continue

            k_all = torch.cat(k_parts, dim=0)
            v_all = torch.cat(v_parts, dim=0)
            valid_tok = torch.cat(valid_parts, dim=0)
            k_all = torch.where(valid_tok[:, None], k_all, 0.0)
            v_all = torch.where(valid_tok[:, None], v_all, 0.0)
            total_kv = k_all.shape[0]

            scores = torch.einsum("gsd,td->gst", q_grp, k_all) * sm_scale
            mask = valid_tok[None, None, :].expand(gqa, seq_q, total_kv).clone()
            q_idx = torch.arange(seq_q, device=dev, dtype=torch.int64)[:, None]
            t_idx = torch.arange(total_kv, device=dev, dtype=torch.int64)[None, :]

            if is_sparse:
                if active_tail > 0:
                    eff_wr = 0 if is_causal else window_right
                    tail_pos = t_idx - frozen_tokens
                    in_tail = t_idx >= frozen_tokens
                    q_tail_pos = active_tail - seq_q + q_idx
                    tail_ok = torch.ones_like(in_tail)
                    if window_left is not None:
                        tail_ok = tail_ok & (tail_pos >= q_tail_pos - window_left)
                    if eff_wr is not None:
                        tail_ok = tail_ok & (tail_pos <= q_tail_pos + eff_wr)
                    mask = mask & (~in_tail | tail_ok)[None, :, :]
            else:
                has_window = window_left is not None or window_right is not None
                if has_window:
                    eff_wr = 0 if is_causal else window_right
                    q_pos = (frozen_tokens + active_tail) - seq_q + q_idx
                    win_ok = torch.ones((seq_q, total_kv), dtype=torch.bool, device=dev)
                    if window_left is not None:
                        win_ok = win_ok & (t_idx >= q_pos - window_left)
                    if eff_wr is not None:
                        win_ok = win_ok & (t_idx <= q_pos + eff_wr)
                    mask = mask & win_ok[None, :, :]
                elif is_causal and active_tail > 0:
                    tail_pos = t_idx - frozen_tokens
                    in_tail = t_idx >= frozen_tokens
                    q_tail_pos = active_tail - seq_q + q_idx
                    mask = mask & (~in_tail | (tail_pos <= q_tail_pos))[None, :, :]

            scores = torch.where(mask, scores, -float("inf"))
            max_s = scores.amax(dim=-1)
            has_any = max_s > -float("inf")
            safe_m = torch.where(has_any, max_s, 0.0)
            exp_s = torch.where(mask, torch.exp(scores - safe_m.unsqueeze(-1)), 0.0)
            denom = exp_s.sum(dim=-1)
            o_grp = torch.einsum("gst,td->gsd", exp_s, v_all) / torch.where(
                has_any, denom, 1.0
            ).unsqueeze(-1)
            o_grp = torch.where(has_any.unsqueeze(-1), o_grp, 0.0)
            lse_grp = torch.where(
                has_any, safe_m + torch.log(torch.clamp(denom, min=1e-30)), -float("inf")
            )

            if sinks_f is not None:
                s_h = sinks_f[hq_start:hq_end, None]
                m_s = torch.maximum(lse_grp, s_h)
                safe_ms = torch.where(m_s > -float("inf"), m_s, 0.0)
                w_out = torch.where(lse_grp > -float("inf"), torch.exp(lse_grp - safe_ms), 0.0)
                w_sink = torch.where(s_h > -float("inf"), torch.exp(s_h - safe_ms), 0.0)
                den_s = w_out + w_sink
                o_grp = o_grp * torch.where(
                    den_s > 0.0, w_out / torch.clamp(den_s, min=1e-30), 0.0
                ).unsqueeze(-1)
                lse_grp = torch.where(
                    den_s > 0.0, safe_ms + torch.log(torch.clamp(den_s, min=1e-30)), -float("inf")
                )

            out[b, hq_start:hq_end] = o_grp
            lse[b, hq_start:hq_end] = lse_grp

    return out.to(query.dtype), lse


def _sqnr_db(approx: torch.Tensor, ref: torch.Tensor) -> float:
    a = approx.to(torch.float32)
    r = ref.to(torch.float32)
    sig = (r * r).sum().item()
    err = ((a - r) * (a - r)).sum().item()
    if err == 0.0:
        return 100.0
    return 10.0 * math.log10(max(sig, 1e-30) / err)


def _cosine_sim(approx: torch.Tensor, ref: torch.Tensor) -> float:
    a = approx.to(torch.float32).reshape(-1)
    r = ref.to(torch.float32).reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, r, dim=0).item())


def _make_structured_kv(
    num_pages: int,
    kv_heads: int,
    page_tokens: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    k = torch.randn(
        (num_pages, kv_heads, page_tokens, head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    v = torch.randn(
        (num_pages, kv_heads, page_tokens, head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    # Realistic LLM channel outliers + smooth DC bias (no chunk centering needed thanks to RHT)
    k[..., :4] += 2.5
    v[..., :2] -= 1.25
    return k.to(dtype), v.to(dtype)


def _make_peaky_query(
    raw_k: torch.Tensor,
    batch: int,
    q_heads: int,
    seq_q: int,
    *,
    seed: int = 0,
) -> torch.Tensor:
    dev = raw_k.device
    kv_heads = raw_k.shape[1]
    head_dim = raw_k.shape[-1]
    gqa = q_heads // kv_heads
    gen = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(
        (batch, q_heads, seq_q, head_dim),
        generator=gen,
        device=dev,
        dtype=torch.float32,
    )
    k_flat = raw_k.permute(1, 0, 2, 3).reshape(kv_heads, -1, head_dim).to(torch.float32)
    n_tok = k_flat.shape[1]
    for h_kv in range(kv_heads):
        picks = torch.randint(0, n_tok, (batch, gqa, seq_q), generator=gen, device=dev)
        q[:, h_kv * gqa : (h_kv + 1) * gqa] += 0.9 * k_flat[h_kv, picks]
    return q.to(raw_k.dtype)


def _fill_poison(pool: TrellisKVPagePool) -> None:
    for buf in pool.buffers():
        if buf.is_floating_point():
            buf.fill_(float("nan"))
        else:
            buf.fill_(0x5A)


def _make_strided_pool(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    page_tokens: int = 64,
    key_bpw: int = 4,
    value_bpw: int = 4,
    device: torch.device | str,
) -> tuple[TrellisKVPagePool, dict[str, torch.Tensor]]:
    specs = trellis_kv_storage_specs(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
    )
    slabs: dict[str, torch.Tensor] = {}
    views: dict[str, torch.Tensor] = {}
    for name, (shape, dtype) in specs.items():
        # Interleave 2 arenas along dim 1 so stride(0) = 2 * page_elements (16B aligned).
        slab = torch.empty((shape[0], 2, *shape[1:]), device=device, dtype=dtype)
        if slab.is_floating_point():
            slab[:, 0].fill_(float("nan"))
            slab[:, 1].fill_(7.25)
        else:
            slab[:, 0].fill_(0x5A)
            slab[:, 1].fill_(0xA5)
        slabs[name] = slab
        views[name] = slab[:, 0]
    pool = TrellisKVPagePool.from_tensors(**views, head_dim=head_dim)
    return pool, slabs


# ---------------------------------------------------------------------------
# CPU / Meta / FakeTensor / Validation Contract Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("page_tokens", [16, 32, 64])
@pytest.mark.parametrize("key_bpw", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("value_bpw", [2, 4, 6])
def test_trellis_pool_storage_specs_and_construction(
    head_dim: int, page_tokens: int, key_bpw: int, value_bpw: int
) -> None:
    specs = trellis_kv_storage_specs(
        3, 2, head_dim, page_tokens=page_tokens, key_bpw=key_bpw, value_bpw=value_bpw
    )
    assert specs == TrellisKVPagePool.storage_specs(
        3, 2, head_dim, page_tokens=page_tokens, key_bpw=key_bpw, value_bpw=value_bpw
    )
    assert specs["key_bitstreams"] == (
        (3, 2, page_tokens, (key_bpw * head_dim) // 32),
        torch.uint32,
    )
    assert specs["key_seeds"] == ((3, 2, page_tokens), torch.uint16)
    assert specs["key_scale"] == ((3, 2, page_tokens), torch.float32)
    assert specs["value_bitstreams"] == (
        (3, 2, page_tokens, (value_bpw * head_dim) // 32),
        torch.uint32,
    )
    assert specs["value_seeds"] == ((3, 2, page_tokens), torch.uint16)
    assert specs["value_scale"] == ((3, 2, page_tokens), torch.float32)

    pool = TrellisKVPagePool.empty(
        3,
        2,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
        device="cpu",
    )
    assert pool.num_pages == 3
    assert pool.kv_heads == 2
    assert pool.page_tokens == page_tokens
    assert pool.head_dim == head_dim
    assert pool.key_bpw == key_bpw
    assert pool.value_bpw == value_bpw
    assert pool.device == torch.device("cpu")


def test_trellis_pool_strided_and_validation_errors() -> None:
    pool, _ = _make_strided_pool(3, 2, 128, page_tokens=32, key_bpw=4, value_bpw=3, device="cpu")
    assert pool.key_bitstreams.stride(0) > pool.key_bitstreams[0].numel()
    assert pool.page_tokens == 32
    assert pool.key_bpw == 4
    assert pool.value_bpw == 3

    with pytest.raises(ValueError, match="head_dim must be one of 128, 256"):
        trellis_kv_storage_specs(2, 2, 64)
    with pytest.raises(ValueError, match="page_tokens must be one of 16, 32, 64"):
        trellis_kv_storage_specs(2, 2, 128, page_tokens=128)
    with pytest.raises(ValueError, match="key_bpw"):
        trellis_kv_storage_specs(2, 2, 128, key_bpw=1)
    with pytest.raises(ValueError, match="value_bpw"):
        trellis_kv_storage_specs(2, 2, 128, value_bpw=7)
    with pytest.raises(TypeError, match="key_bpw"):
        trellis_kv_storage_specs(2, 2, 128, key_bpw=True)
    with pytest.raises(ValueError, match="num_pages"):
        trellis_kv_storage_specs(-1, 2, 128)
    with pytest.raises(ValueError, match="kv_heads"):
        trellis_kv_storage_specs(1, 0, 128)

    # Wrong dtype
    base = TrellisKVPagePool.empty(2, 2, 128, device="cpu")
    bad_bufs = list(base.buffers())
    bad_bufs[0] = bad_bufs[0].view(torch.int32)
    with pytest.raises(ValueError, match=r"key_bitstreams must use torch\.uint32"):
        TrellisKVPagePool.from_tensors(*bad_bufs, head_dim=128)

    # Overlapping pool tensors
    overlap_bufs = list(base.buffers())
    overlap_bufs[3] = base.key_bitstreams
    with pytest.raises(ValueError, match="must not overlap"):
        TrellisKVPagePool.from_tensors(*overlap_bufs, head_dim=128)

    # Unaligned storage offset (< 16 bytes)
    raw_u32 = torch.empty(base.key_bitstreams.numel() + 1, dtype=torch.uint32)
    unaligned_bufs = list(base.buffers())
    unaligned_bufs[0] = raw_u32[1:].view_as(base.key_bitstreams)
    with pytest.raises(ValueError, match="16-byte"):
        TrellisKVPagePool.from_tensors(*unaligned_bufs, head_dim=128)

    # Disambiguate colliding wpb=16 (D=128 4bpw vs D=256 2bpw) on freeze and decode
    pool_d128 = TrellisKVPagePool.empty(2, 2, 128, key_bpw=4, value_bpw=4, device="meta")
    k_d256 = torch.empty(1, 2, 64, 256, device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_dim"):
        freeze_trellis_kv_pages_(
            k_d256, k_d256, pool_d128, torch.empty(1, device="meta", dtype=torch.int32)
        )
    q_d256 = torch.empty(1, 4, 1, 256, device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_dim"):
        trellis_attention_decode(
            q_d256, pool_d128, None, torch.empty(1, device="meta", dtype=torch.int32)
        )


def test_trellis_cpu_rejection_autograd_views_and_inference_mode() -> None:
    pool = TrellisKVPagePool.empty(2, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device="cpu")
    for buf in pool.buffers():
        buf.fill_(7)
    versions_before = [buf._version for buf in pool.buffers()]
    snapshots = [buf.clone() for buf in pool.buffers()]

    k = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
    pids = torch.tensor([0], dtype=torch.int32)
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4"):
        freeze_trellis_kv_pages_(k, v, pool, pids)
    assert [buf._version for buf in pool.buffers()] == versions_before
    for buf, snap in zip(pool.buffers(), snapshots, strict=True):
        assert torch.equal(buf, snap)

    q = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16)
    npages = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4"):
        trellis_attention_decode(q, pool, None, npages)

    # Autograd rejection (reverse and forward AD)
    k_grad = k.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        freeze_trellis_kv_pages_(k_grad, v, pool, pids)
    q_grad = q.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention_decode(q_grad, pool, None, npages)
    with forward_ad.dual_level():
        q_dual = forward_ad.make_dual(q, torch.ones_like(q))
        with pytest.raises(RuntimeError, match="inference-only"):
            trellis_attention_decode(q_dual, pool, None, npages)

    # Negated views rejected
    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention_decode(torch._neg_view(q), pool, None, npages)
    with pytest.raises(ValueError, match="negated or conjugated"):
        freeze_trellis_kv_pages_(torch._neg_view(k), v, pool, pids)

    # Inference tensor pool outside InferenceMode rejected
    with torch.inference_mode():
        inf_pool = TrellisKVPagePool.empty(1, 2, 128, device="meta")
        k_meta = torch.empty(1, 2, 64, 128, device="meta", dtype=torch.bfloat16)
        v_meta = torch.empty_like(k_meta)
        p_meta = torch.empty(1, device="meta", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="InferenceMode"):
        freeze_trellis_kv_pages_(k_meta, v_meta, inf_pool, p_meta)

    # Input-pool overlap rejected
    pool_big = TrellisKVPagePool.empty(
        8, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device="cpu"
    )
    k_alias = (
        pool_big.key_bitstreams.view(torch.uint8)
        .reshape(-1)[: 2 * 64 * 128 * 2]
        .view(torch.bfloat16)
        .view(1, 2, 64, 128)
    )
    with pytest.raises(ValueError, match="must not overlap"):
        freeze_trellis_kv_pages_(k_alias, v, pool_big, pids)


def test_trellis_sparse_and_sinks_validation() -> None:
    mpool = TrellisKVPagePool.empty(4, 2, 128, device="meta")
    mq = torch.empty(2, 6, 1, 128, device="meta", dtype=torch.bfloat16)
    mbi = torch.empty(2, 8, device="meta", dtype=torch.int32)
    mnb = torch.empty(2, device="meta", dtype=torch.int32)
    mnp = torch.empty(2, device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="num_pages is required"):
        trellis_attention_decode(mq, mpool, None, None)
    with pytest.raises(ValueError, match="block_indices and num_blocks"):
        trellis_attention_decode(mq, mpool, None, mnp, block_indices=mbi)
    with pytest.raises(ValueError, match="block_indices and num_blocks"):
        trellis_attention_decode(mq, mpool, None, mnp, num_blocks=mnb)
    with pytest.raises(ValueError, match="3-D block_indices"):
        trellis_attention_decode(
            mq,
            mpool,
            block_indices=torch.empty(2, 3, 8, device="meta", dtype=torch.int32),
            num_blocks=mnb,
        )
    with pytest.raises(ValueError, match="contiguous"):
        trellis_attention_decode(
            mq,
            mpool,
            block_indices=torch.empty(2, 16, device="meta", dtype=torch.int32)[:, ::2],
            num_blocks=mnb,
        )
    with pytest.raises(ValueError, match="sinks must have shape"):
        trellis_attention_decode(
            mq, mpool, None, mnp, sinks=torch.empty(4, device="meta", dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="sinks must use"):
        trellis_attention_decode(
            mq, mpool, None, mnp, sinks=torch.empty(6, device="meta", dtype=torch.int32)
        )


def test_trellis_meta_and_fake_tensor_tracing() -> None:
    pool_meta = TrellisKVPagePool.empty(
        4, 2, 256, page_tokens=32, key_bpw=5, value_bpw=3, device="meta"
    )
    k_meta = torch.empty(2, 2, 32, 256, device="meta", dtype=torch.bfloat16)
    v_meta = torch.empty_like(k_meta)
    p_meta = torch.empty(2, device="meta", dtype=torch.int32)
    freeze_trellis_kv_pages_(k_meta, v_meta, pool_meta, p_meta)

    q_meta = torch.empty(2, 8, 7, 256, device="meta", dtype=torch.bfloat16)
    pt_meta = torch.empty(2, 4, device="meta", dtype=torch.int32)
    np_meta = torch.empty(2, device="meta", dtype=torch.int32)
    tk_meta = torch.empty(2, 2, 32, 256, device="meta", dtype=torch.bfloat16)
    tv_meta = torch.empty_like(tk_meta)
    tl_meta = torch.empty(2, device="meta", dtype=torch.int32)
    sinks_meta = torch.empty(8, device="meta", dtype=torch.float32)

    # Dense paged + tail + sinks on meta
    out_meta, lse_meta = trellis_attention_decode(
        q_meta,
        pool_meta,
        pt_meta,
        np_meta,
        tail_key=tk_meta,
        tail_value=tv_meta,
        tail_len=tl_meta,
        sinks=sinks_meta,
        window_left=64,
        return_lse=True,
    )
    assert out_meta.shape == q_meta.shape
    assert out_meta.dtype is q_meta.dtype
    assert lse_meta.shape == (2, 8, 7)
    assert lse_meta.dtype is torch.float32

    # 4-token sparse (3-D per-head, num_pages=None) on meta
    bi_meta = torch.empty(2, 2, 16, device="meta", dtype=torch.int32)
    nb_meta = torch.empty(2, device="meta", dtype=torch.int32)
    out_sp, lse_sp = trellis_attention_decode(
        q_meta,
        pool_meta,
        pt_meta,
        block_indices=bi_meta,
        num_blocks=nb_meta,
        sinks=sinks_meta,
        return_lse=True,
    )
    assert out_sp.shape == q_meta.shape
    assert lse_sp.shape == (2, 8, 7)

    # Symbolic CUDA FakeTensorMode tracing (works even without a CUDA GPU)
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_b = shape_env.create_unbacked_symint()
        sym_sq = shape_env.create_unbacked_symint()
        torch._check(sym_b >= 1)
        torch._check(sym_sq >= 1)
        pool_fake = TrellisKVPagePool.empty(
            4, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device="cuda"
        )
        k_fake = torch.empty(2, 2, 64, 128, device="cuda", dtype=torch.float16)
        v_fake = torch.empty_like(k_fake)
        p_fake = torch.empty(2, device="cuda", dtype=torch.int32)
        freeze_trellis_kv_pages_(k_fake, v_fake, pool_fake, p_fake)

        q_fake = torch.empty((sym_b, 8, sym_sq, 128), device="cuda", dtype=torch.float16)
        np_fake = torch.empty((sym_b,), device="cuda", dtype=torch.int32)
        out_fake, lse_fake = trellis_attention_decode(
            q_fake, pool_fake, None, np_fake, return_lse=True
        )
        assert out_fake.shape == (sym_b, 8, sym_sq, 128)
        assert lse_fake.shape == (sym_b, 8, sym_sq)

        bi_fake = torch.empty((sym_b, 16), device="cuda", dtype=torch.int32)
        nb_fake = torch.empty((sym_b,), device="cuda", dtype=torch.int32)
        out_sf, lse_sf = trellis_attention_decode(
            q_fake, pool_fake, block_indices=bi_fake, num_blocks=nb_fake, return_lse=True
        )
        assert out_sf.shape == (sym_b, 8, sym_sq, 128)
        assert lse_sf.shape == (sym_b, 8, sym_sq)


# ---------------------------------------------------------------------------
# GPU Hardware Tests (NVIDIA SM8x/SM12x and AMD RDNA4)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize(
    ("key_bpw", "value_bpw"),
    [(2, 2), (3, 2), (4, 3), (4, 4), (5, 5), (6, 6)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_trellis_freeze_and_decode_accuracy_all_rates(
    head_dim: int, key_bpw: int, value_bpw: int, dtype: torch.dtype
) -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, page_tokens, num_pages = 2, 8, 64, 16
    pool = TrellisKVPagePool.empty(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
        device=dev,
    )
    _fill_poison(pool)

    raw_k, raw_v = _make_structured_kv(
        10, kv_heads, page_tokens, head_dim, device=dev, dtype=dtype, seed=11
    )
    page_ids = torch.tensor([14, 2, 9, 0, 11, 5, 7, 1, 15, 3], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, page_ids)

    # Check decoded storage quality vs original raw K/V (monotonically improves with bpw)
    k_dec, v_dec = _decode_trellis_pool_ref(pool)
    k_sqnr = _sqnr_db(k_dec[page_ids.long()], raw_k)
    v_sqnr = _sqnr_db(v_dec[page_ids.long()], raw_v)
    min_k_sqnr = {2: 11.0, 3: 16.5, 4: 22.0, 5: 27.5, 6: 33.0}[key_bpw]
    min_v_sqnr = {2: 11.0, 3: 16.5, 4: 22.0, 5: 27.5, 6: 33.0}[value_bpw]
    assert k_sqnr >= min_k_sqnr, f"K SQNR {k_sqnr:.2f} < {min_k_sqnr}"
    assert v_sqnr >= min_v_sqnr, f"V SQNR {v_sqnr:.2f} < {min_v_sqnr}"

    page_table = page_ids.unsqueeze(0)
    num_active = torch.tensor([10], dtype=torch.int32, device=dev)

    # Exercise MODE=0 (seq_q=1), MODE=1 BM=64 (seq_q=8), and PACK_GQA=False BM=128 (seq_q=64)
    for seq_q in (1, 8, 64):
        q = _make_peaky_query(raw_k, 1, q_heads, seq_q, seed=20 + seq_q)
        out, lse = trellis_attention_decode(q, pool, page_table, num_active, return_lse=True)
        ref_out, ref_lse = _trellis_attention_ref(q, pool, page_table, num_active)
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()
        assert _cosine_sim(out, ref_out) >= 0.9999
        assert _sqnr_db(out, ref_out) >= 42.0
        assert (lse - ref_lse).abs().max().item() <= 0.05


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("page_tokens", [16, 32, 64])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_page_sizes_and_sub_64_token_batches(page_tokens: int, head_dim: int) -> None:
    """Verify page_tokens={16, 32, 64}, non-multiple-of-64 freeze batches, and partial tiles."""
    dev = torch.device("cuda")
    # Single page of 16 tokens with kv_heads=1 exercises < 64 token tail masking in encoder!
    pool1 = TrellisKVPagePool.empty(
        3, 1, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool1)
    rk1, rv1 = _make_structured_kv(
        1, 1, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=101
    )
    freeze_trellis_kv_pages_(rk1, rv1, pool1, torch.tensor([2], dtype=torch.int32, device=dev))
    q1 = _make_peaky_query(rk1, 1, 3, 1, seed=102)
    pt1 = torch.tensor([[2]], dtype=torch.int32, device=dev)
    np1 = torch.tensor([1], dtype=torch.int32, device=dev)
    out1, lse1 = trellis_attention_decode(q1, pool1, pt1, np1, return_lse=True)
    ref1, rlse1 = _trellis_attention_ref(q1, pool1, pt1, np1)
    assert _cosine_sim(out1, ref1) >= 0.9998
    assert (lse1 - rlse1).abs().max().item() <= 0.05

    # Multi-page non-64-aligned active token count (e.g., 5 pages * 16 = 80 tokens)
    kv_heads, q_heads = 2, 6
    pool = TrellisKVPagePool.empty(
        12, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool)
    rk, rv = _make_structured_kv(
        7, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=103
    )
    pids = torch.tensor([10, 4, 8, 1, 6, 3, 9], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(rk, rv, pool, pids)

    pt = torch.tensor([[10, 4, 8, 1, 6], [3, 9, 10, -1, -1]], dtype=torch.int32, device=dev)
    npages = torch.tensor([5, 3], dtype=torch.int32, device=dev)
    for seq_q in (1, 8):
        q = _make_peaky_query(rk, 2, q_heads, seq_q, seed=104 + seq_q)
        out, lse = trellis_attention_decode(q, pool, pt, npages, return_lse=True)
        ref, rlse = _trellis_attention_ref(q, pool, pt, npages)
        assert _cosine_sim(out, ref) >= 0.9999
        assert (lse - rlse).abs().max().item() <= 0.05


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "kv_heads", "q_heads", "page_tokens"),
    [
        (256, 2, 24, 64),  # Qwen 3.8/4 QSA (G=12, D=256)
        (128, 8, 24, 32),  # Inkling 2 Mini (G=3, D=128)
        (128, 2, 8, 16),  # Small pages (16 tok = 4 blocks/page)
    ],
)
@pytest.mark.parametrize("use_page_table", [False, True])
@pytest.mark.parametrize("per_head_blocks", [False, True])
@pytest.mark.parametrize("seq_q", [1, 8, 64])
def test_trellis_4tok_sparse_microblock_decode(
    head_dim: int,
    kv_heads: int,
    q_heads: int,
    page_tokens: int,
    use_page_table: bool,
    per_head_blocks: bool,
    seq_q: int,
) -> None:
    """Verify physical & logical 4-token sparse decode (2-D & 3-D block_indices) + tail + sinks."""
    dev = torch.device("cuda")
    batch = 2
    num_pool_pages = 20
    pool = TrellisKVPagePool.empty(
        num_pool_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
        device=dev,
    )
    _fill_poison(pool)

    # Populate 14 scattered physical pages
    n_filled = 14
    rk, rv = _make_structured_kv(
        n_filled, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=201
    )
    phys_perm = torch.tensor(
        [18, 2, 15, 7, 0, 11, 4, 19, 9, 13, 6, 1, 16, 10], dtype=torch.int32, device=dev
    )
    freeze_trellis_kv_pages_(rk, rv, pool, phys_perm)

    blks4_per_page = page_tokens // _SPARSE_BLOCK_TOKENS
    if use_page_table:
        pt = torch.stack([phys_perm[:10], phys_perm[4:14]], dim=0)  # [2, 10]
        valid_blks_max = 10 * blks4_per_page
    else:
        pt = None
        # Valid physical blocks from the first 10 filled pages
        valid_pool_blks = torch.cat(
            [
                torch.arange(
                    int(p) * blks4_per_page, (int(p) + 1) * blks4_per_page, dtype=torch.int32
                )
                for p in phys_perm[:10].tolist()
            ]
        ).to(dev)

    gen = torch.Generator(device=dev).manual_seed(202)
    max_blocks = 37  # non-multiple-of-16 to exercise partial 64-token sparse tile!
    bi_shape = (batch, kv_heads, max_blocks) if per_head_blocks else (batch, max_blocks)

    if use_page_table:
        bi = torch.randint(
            0, valid_blks_max, bi_shape, generator=gen, device=dev, dtype=torch.int32
        )
    else:
        pick = torch.randint(0, valid_pool_blks.numel(), bi_shape, generator=gen, device=dev)
        bi = valid_pool_blks[pick]

    # Inject a few invalid / OOB block indices to test safe masking
    bi[..., 0] = -1
    bi[..., -1] = 999999
    num_blocks = torch.tensor([37, 13], dtype=torch.int32, device=dev)

    q = _make_peaky_query(rk, batch, q_heads, seq_q, seed=203)
    tk = torch.randn(
        (batch, kv_heads, 48, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tv = torch.randn(
        (batch, kv_heads, 48, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tl = torch.tensor([29, 0], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32) * 0.5

    out, lse = trellis_attention_decode(
        q,
        pool,
        pt,
        block_indices=bi,
        num_blocks=num_blocks,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        is_causal=True,
        return_lse=True,
    )
    ref_out, ref_lse = _trellis_attention_ref(
        q,
        pool,
        pt,
        block_indices=bi,
        num_blocks=num_blocks,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        is_causal=True,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert _cosine_sim(out, ref_out) >= 0.9998
    assert (lse - ref_lse).abs().max().item() <= 0.06


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_learned_attention_sinks_and_empty_visible(
    sink_dtype: torch.dtype, head_dim: int
) -> None:
    """Verify Inkling-style learned attention sinks across frozen, tail, empty, and -inf cases."""
    dev = torch.device("cuda")
    kv_heads, q_heads = 4, 12  # G=3 (Inkling 2 Mini ratio)
    pool = TrellisKVPagePool.empty(6, kv_heads, head_dim, page_tokens=64, device=dev)
    _fill_poison(pool)
    rk, rv = _make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=301
    )
    freeze_trellis_kv_pages_(rk, rv, pool, torch.arange(4, dtype=torch.int32, device=dev))

    q = _make_peaky_query(rk, 2, q_heads, 4, seed=302)
    pt = torch.tensor([[0, 1, 2, 3], [0, 1, -1, -1]], dtype=torch.int32, device=dev)
    # Batch 0 has 4 pages; batch 1 has 0 pages (empty visible keys -> pure sink!).
    npages = torch.tensor([4, 0], dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(303)
    sinks = (torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32) * 3.0).to(
        sink_dtype
    )
    # Make head 0 have a huge sink (dominates softmax) and head -1 have -inf (disabled sink)
    sinks_mod = sinks.clone()
    sinks_mod[0] = 20.0
    sinks_mod[-1] = -float("inf")

    out, lse = trellis_attention_decode(q, pool, pt, npages, sinks=sinks_mod, return_lse=True)
    ref_out, ref_lse = _trellis_attention_ref(q, pool, pt, npages, sinks=sinks_mod)

    assert _cosine_sim(out[0], ref_out[0]) >= 0.9998
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.06
    # Batch 1 has zero visible keys: output must be 0, finite sink LSE == sink, -inf sink == -inf
    assert (out[1] == 0.0).all()
    assert torch.allclose(
        lse[1, :-1], sinks_mod[:-1].to(torch.float32)[:, None].expand(q_heads - 1, 4), atol=1e-4
    )
    assert torch.isneginf(lse[1, -1]).all()

    # Empty 0-page pool with sinks takes the fast path and must match reference
    empty_pool = TrellisKVPagePool.empty(0, kv_heads, head_dim, device=dev)
    out_e, lse_e = trellis_attention_decode(
        q[:1],
        empty_pool,
        None,
        torch.zeros((1,), dtype=torch.int32, device=dev),
        sinks=sinks_mod,
        return_lse=True,
    )
    assert (out_e == 0.0).all()
    assert torch.allclose(
        lse_e[0, :-1], sinks_mod[:-1].to(torch.float32)[:, None].expand(q_heads - 1, 4), atol=1e-4
    )
    assert torch.isneginf(lse_e[0, -1]).all()


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_q", [1, 2, 8, 63, 64, 128])
@pytest.mark.parametrize("is_causal", [True, False])
def test_trellis_live_tail_and_lse_merge_equivalence(
    head_dim: int, seq_q: int, is_causal: bool
) -> None:
    dev = torch.device("cuda")
    batch, kv_heads, q_heads, page_tokens = 2, 2, 8, 64
    pool = TrellisKVPagePool.empty(
        16, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool)
    raw_k, raw_v = _make_structured_kv(
        12, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=31
    )
    pids = torch.tensor([15, 12, 9, 6, 3, 0, 14, 11, 8, 5, 2, 1], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, pids)

    page_table = torch.tensor(
        [[15, 12, 9, 6, 3, 0], [14, 11, 8, -1, -1, -1]], dtype=torch.int32, device=dev
    )
    num_pages = torch.tensor([6, 3], dtype=torch.int32, device=dev)

    # Non-contiguous outer-strided query and tail tensors + non-64-aligned tail lengths
    q_base = _make_peaky_query(raw_k, batch, q_heads, seq_q, seed=32)
    q = q_base.transpose(1, 2).contiguous().transpose(1, 2)
    gen = torch.Generator(device=dev).manual_seed(33)
    tail_cap = 160
    tk_base = torch.randn(
        (batch, kv_heads, tail_cap, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tv_base = torch.randn(
        (batch, kv_heads, tail_cap, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tk = tk_base.transpose(1, 2).contiguous().transpose(1, 2)
    tv = tv_base.transpose(1, 2).contiguous().transpose(1, 2)
    tail_len = torch.tensor([137, 37], dtype=torch.int32, device=dev)

    out, lse = trellis_attention_decode(
        q,
        pool,
        page_table,
        num_pages,
        tail_key=tk,
        tail_value=tv,
        tail_len=tail_len,
        is_causal=is_causal,
        return_lse=True,
    )
    ref_out, ref_lse = _trellis_attention_ref(
        q,
        pool,
        page_table,
        num_pages,
        tail_key=tk,
        tail_value=tv,
        tail_len=tail_len,
        is_causal=is_causal,
    )
    assert torch.isfinite(out).all()
    assert _cosine_sim(out, ref_out) >= 0.9999
    assert (lse - ref_lse).abs().max().item() <= 0.08

    # Verify two-wave merge_attention_lse equivalence (frozen wave + tail-only wave)
    out_f, lse_f = trellis_attention_decode(q, pool, page_table, num_pages, return_lse=True)
    out_t, lse_t = trellis_attention_decode(
        q,
        pool,
        torch.empty((batch, 0), dtype=torch.int32, device=dev),
        torch.zeros_like(num_pages),
        tail_key=tk,
        tail_value=tv,
        tail_len=tail_len,
        is_causal=is_causal,
        return_lse=True,
    )
    merged_out, merged_lse = merge_attention_lse([out_f, out_t], [lse_f, lse_t])
    assert _cosine_sim(out, merged_out) >= 0.99995
    assert (lse - merged_lse).abs().max().item() <= 1e-3


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize(
    ("seq_q", "window_left", "window_right", "is_causal", "tail_n"),
    [
        (1, 256, None, True, 0),
        (8, 300, None, True, 137),
        (64, 420, None, True, 95),
        (8, 200, 90, False, 111),
        (16, None, 120, False, 0),
        (8, 2**62, None, True, 50),
        (64, 0, None, True, 0),
    ],
)
def test_trellis_sliding_windows(
    head_dim: int,
    seq_q: int,
    window_left: int | None,
    window_right: int | None,
    is_causal: bool,
    tail_n: int,
) -> None:
    dev = torch.device("cuda")
    batch, kv_heads, q_heads, page_tokens = 2, 2, 8, 64
    pool = TrellisKVPagePool.empty(
        16, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool)
    raw_k, raw_v = _make_structured_kv(
        12, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=41
    )
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, torch.arange(12, dtype=torch.int32, device=dev))
    page_table = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [11, 10, 9, 8, 7, 6, 0, 0]], dtype=torch.int32, device=dev
    )
    num_pages = torch.tensor([8, 6], dtype=torch.int32, device=dev)
    q = _make_peaky_query(raw_k, batch, q_heads, seq_q, seed=42)

    if tail_n > 0:
        gen = torch.Generator(device=dev).manual_seed(43)
        tk = torch.randn(
            (batch, kv_heads, 160, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        tv = torch.randn(
            (batch, kv_heads, 160, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        tl = torch.tensor([tail_n, max(0, tail_n - 45)], dtype=torch.int32, device=dev)
    else:
        tk = tv = tl = None

    out, lse = trellis_attention_decode(
        q,
        pool,
        page_table,
        num_pages,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        return_lse=True,
    )
    ref_out, ref_lse = _trellis_attention_ref(
        q,
        pool,
        page_table,
        num_pages,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
    )
    assert torch.isfinite(out).all()
    assert _cosine_sim(out, ref_out) >= 0.999
    assert (lse - ref_lse).abs().max().item() <= 0.08


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_invalid_pages_empty_rows_and_strided_arena() -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, head_dim, page_tokens = 2, 8, 128, 32
    pool, slabs = _make_strided_pool(
        6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=3, device=dev
    )
    sibling_before = {name: slab[:, 1].clone() for name, slab in slabs.items()}

    # Freeze with out-of-range page_ids (-1, 99) mixed with valid pages (4, 0)
    raw_k, raw_v = _make_structured_kv(
        4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=51
    )
    page_ids = torch.tensor([-1, 4, 99, 0], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, page_ids)

    # Sibling arena slices and untouched pages (1, 2, 3, 5) must remain bitwise identical!
    for name, slab in slabs.items():
        assert torch.equal(slab[:, 1], sibling_before[name])
        for untouched in (1, 2, 3, 5):
            buf = getattr(pool, name)[untouched]
            if slab.is_floating_point():
                assert torch.isnan(buf).all()
            else:
                assert (buf == 0x5A).all()

    # Decode with batch 0 valid+invalid pages, batch 1 all invalid pages, batch 2 zero pages
    q = _make_peaky_query(raw_k, 3, q_heads, 8, seed=52)
    page_table = torch.tensor(
        [[4, -1, 0, 99], [-1, 55, -2, 10], [0, 4, -1, -1]], dtype=torch.int32, device=dev
    )
    num_pages = torch.tensor([4, 4, 0], dtype=torch.int32, device=dev)
    out, lse = trellis_attention_decode(
        q, pool, page_table, num_pages, active_pages_hint=2, return_lse=True
    )
    ref_out, ref_lse = _trellis_attention_ref(q, pool, page_table, num_pages)

    assert _cosine_sim(out[0], ref_out[0]) >= 0.9999
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.05
    assert (out[1] == 0.0).all()
    assert (out[2] == 0.0).all()
    assert torch.isneginf(lse[1]).all()
    assert torch.isneginf(lse[2]).all()

    # Zero-page pool and batch=0
    empty_pool = TrellisKVPagePool.empty(0, kv_heads, head_dim, page_tokens=page_tokens, device=dev)
    out_e, lse_e = trellis_attention_decode(
        q[:1], empty_pool, None, torch.zeros((1,), dtype=torch.int32, device=dev), return_lse=True
    )
    assert (out_e == 0.0).all()
    assert torch.isneginf(lse_e).all()

    out_b0, lse_b0 = trellis_attention_decode(
        q[:0], pool, None, torch.empty((0,), dtype=torch.int32, device=dev), return_lse=True
    )
    assert out_b0.shape == (0, q_heads, 8, head_dim)
    assert lse_b0.shape == (0, q_heads, 8)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_compile_and_inference_mode() -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, head_dim, page_tokens = 2, 8, 128, 64

    with torch.inference_mode():
        pool = TrellisKVPagePool.empty(
            8, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
        )
        raw_k, raw_v = _make_structured_kv(
            4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=61
        )
        pids = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)
        freeze_trellis_kv_pages_(raw_k, raw_v, pool, pids)
        q = _make_peaky_query(raw_k, 1, q_heads, 4, seed=62)
        pt = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev)
        npages = torch.tensor([4], dtype=torch.int32, device=dev)
        tk = torch.randn((1, kv_heads, 32, head_dim), device=dev, dtype=torch.bfloat16)
        tv = torch.randn_like(tk)
        tl = torch.tensor([19], dtype=torch.int32, device=dev)
        sinks = torch.randn((q_heads,), device=dev, dtype=torch.float32)
        eager_out, eager_lse = trellis_attention_decode(
            q,
            pool,
            pt,
            npages,
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            return_lse=True,
        )
    assert torch.isfinite(eager_out).all()
    assert torch.isfinite(eager_lse).all()

    pool_c = TrellisKVPagePool.empty(
        8, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    raw_k2, raw_v2 = _make_structured_kv(
        4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=63
    )
    counter = CompileCounterWithBackend("eager")

    def _step(  # noqa: PLR0913, PLR0917
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        pages_in: torch.Tensor,
        q_in: torch.Tensor,
        pt_in: torch.Tensor,
        bi_in: torch.Tensor,
        nb_in: torch.Tensor,
        tk_in: torch.Tensor,
        tv_in: torch.Tensor,
        tl_in: torch.Tensor,
        sinks_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freeze_trellis_kv_pages_(k_in, v_in, pool_c, pages_in)
        return trellis_attention_decode(
            q_in,
            pool_c,
            pt_in,
            block_indices=bi_in,
            num_blocks=nb_in,
            tail_key=tk_in,
            tail_value=tv_in,
            tail_len=tl_in,
            sinks=sinks_in,
            return_lse=True,
        )

    compiled_step = torch.compile(_step, fullgraph=True, dynamic=True, backend=counter)
    q_c1 = _make_peaky_query(raw_k2, 1, q_heads, 5, seed=64)
    q_c2 = _make_peaky_query(raw_k2, 1, q_heads, 9, seed=65)
    pt_c = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev)
    bi_c = torch.arange(0, 32, 2, dtype=torch.int32, device=dev).unsqueeze(0)
    nb_c = torch.tensor([16], dtype=torch.int32, device=dev)
    tk_c = torch.randn((1, kv_heads, 32, head_dim), device=dev, dtype=torch.bfloat16)
    tv_c = torch.randn_like(tk_c)
    tl_c = torch.tensor([17], dtype=torch.int32, device=dev)
    sinks_c = torch.randn((q_heads,), device=dev, dtype=torch.float32)
    pids_c = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)

    out_c1, lse_c1 = compiled_step(
        raw_k2, raw_v2, pids_c, q_c1, pt_c, bi_c, nb_c, tk_c, tv_c, tl_c, sinks_c
    )
    out_c2, lse_c2 = compiled_step(
        raw_k2, raw_v2, pids_c, q_c2, pt_c, bi_c, nb_c, tk_c, tv_c, tl_c, sinks_c
    )
    assert counter.frame_count == 1
    ref_c2, ref_lse_c2 = trellis_attention_decode(
        q_c2,
        pool_c,
        pt_c,
        block_indices=bi_c,
        num_blocks=nb_c,
        tail_key=tk_c,
        tail_value=tv_c,
        tail_len=tl_c,
        sinks=sinks_c,
        return_lse=True,
    )
    assert torch.equal(out_c2, ref_c2)
    assert torch.equal(lse_c2, ref_lse_c2)
    assert torch.isfinite(out_c1).all()
    assert torch.isfinite(lse_c1).all()


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_cuda_graph_and_opcheck() -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, head_dim, page_tokens = 2, 8, 128, 64
    pool_c = TrellisKVPagePool.empty(
        8, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    raw_k2, raw_v2 = _make_structured_kv(
        4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=63
    )
    pids_c = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k2, raw_v2, pool_c, pids_c)

    q_g = _make_peaky_query(raw_k2, 1, q_heads, 4, seed=64)
    pt_c = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev)
    np_g = torch.tensor([2], dtype=torch.int32, device=dev)
    bi_g = torch.arange(0, 32, dtype=torch.int32, device=dev).unsqueeze(0)
    nb_g = torch.tensor([12], dtype=torch.int32, device=dev)
    tk_c = torch.randn((1, kv_heads, 32, head_dim), device=dev, dtype=torch.bfloat16)
    tv_c = torch.randn_like(tk_c)
    tl_g = torch.tensor([10], dtype=torch.int32, device=dev)
    sinks_g = torch.randn((q_heads,), device=dev, dtype=torch.float32)

    # Dense paged HIP/CUDA Graph capture & replay
    for _ in range(2):
        trellis_attention_decode(
            q_g,
            pool_c,
            pt_c,
            np_g,
            tail_key=tk_c,
            tail_value=tv_c,
            tail_len=tl_g,
            sinks=sinks_g,
            return_lse=True,
        )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, lse_g = trellis_attention_decode(
            q_g,
            pool_c,
            pt_c,
            np_g,
            tail_key=tk_c,
            tail_value=tv_c,
            tail_len=tl_g,
            sinks=sinks_g,
            return_lse=True,
        )
    q_g.copy_(_make_peaky_query(raw_k2, 1, q_heads, 4, seed=66))
    np_g.fill_(4)
    tl_g.fill_(25)
    graph.replay()
    torch.cuda.synchronize()
    ref_g, ref_lse_g = trellis_attention_decode(
        q_g,
        pool_c,
        pt_c,
        np_g,
        tail_key=tk_c,
        tail_value=tv_c,
        tail_len=tl_g,
        sinks=sinks_g,
        return_lse=True,
    )
    assert torch.equal(out_g, ref_g)
    assert torch.equal(lse_g, ref_lse_g)

    # 4-token sparse HIP/CUDA Graph capture & replay
    for _ in range(2):
        trellis_attention_decode(
            q_g, pool_c, pt_c, block_indices=bi_g, num_blocks=nb_g, sinks=sinks_g, return_lse=True
        )
    torch.cuda.synchronize()
    graph_sp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_sp):
        out_sp, lse_sp = trellis_attention_decode(
            q_g, pool_c, pt_c, block_indices=bi_g, num_blocks=nb_g, sinks=sinks_g, return_lse=True
        )
    nb_g.fill_(28)
    graph_sp.replay()
    torch.cuda.synchronize()
    ref_sp, ref_lse_sp = trellis_attention_decode(
        q_g, pool_c, pt_c, block_indices=bi_g, num_blocks=nb_g, sinks=sinks_g, return_lse=True
    )
    assert torch.equal(out_sp, ref_sp)
    assert torch.equal(lse_sp, ref_lse_sp)

    # torch.library.opcheck on freeze, dense decode, and sparse decode
    res_freeze = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_kv_freeze_pages_.default,
        (raw_k2, raw_v2, *pool_c.buffers(), pids_c),
        test_utils=_OPCHECK_UTILS,
    )
    assert set(res_freeze.values()) == {"SUCCESS"}

    res_decode_dense = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_attention_decode.default,
        (
            q_g,
            *pool_c.buffers(),
            pt_c,
            np_g,
            None,
            None,
            tk_c,
            tv_c,
            tl_g,
            sinks_g,
            None,
            True,
            0,
            -1,
            -1,
        ),
        test_utils=_OPCHECK_UTILS,
    )
    assert set(res_decode_dense.values()) == {"SUCCESS"}

    res_decode_sparse = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_attention_decode.default,
        (
            q_g,
            *pool_c.buffers(),
            pt_c,
            None,
            bi_g,
            nb_g,
            tk_c,
            tv_c,
            tl_g,
            sinks_g,
            None,
            True,
            0,
            -1,
            -1,
        ),
        test_utils=_OPCHECK_UTILS,
    )
    assert set(res_decode_sparse.values()) == {"SUCCESS"}


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_strided_inputs_all_zero_kv_and_sinks_guards() -> None:
    dev = torch.device("cuda")
    pool = TrellisKVPagePool.empty(4, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device=dev)

    # All-zero K/V tokens + strided page_table + strided sinks[::2]
    kz = torch.zeros((2, 2, 64, 128), device=dev, dtype=torch.bfloat16)
    vz = torch.zeros_like(kz)
    freeze_trellis_kv_pages_(kz, vz, pool, torch.tensor([0, 1], dtype=torch.int32, device=dev))
    q = torch.randn((1, 8, 4, 128), device=dev, dtype=torch.bfloat16)
    pt = torch.tensor([[0, 99, 1, 99]], dtype=torch.int32, device=dev)[:, ::2]
    np_t = torch.tensor([2], dtype=torch.int32, device=dev)
    sinks = torch.randn((16,), device=dev, dtype=torch.float32)[::2]
    out, lse = trellis_attention_decode(q, pool, pt, np_t, sinks=sinks, return_lse=True)
    ref, rlse = _trellis_attention_ref(q, pool, pt, np_t, sinks=sinks)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert torch.allclose(out.float(), ref.float(), atol=1e-4)
    assert torch.allclose(lse, rlse, atol=1e-4)

    # Sinks autograd and negated-view rejection
    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention_decode(q, pool, pt, np_t, sinks=sinks.clone().requires_grad_(True))
    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention_decode(q, pool, pt, np_t, sinks=torch._neg_view(sinks))

    # Strided outer-dim freeze inputs
    k_strided = torch.randn((2, 64, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    v_strided = torch.randn((2, 64, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    freeze_trellis_kv_pages_(
        k_strided, v_strided, pool, torch.tensor([2, 3], dtype=torch.int32, device=dev)
    )
    pt2 = torch.tensor([[2, 3]], dtype=torch.int32, device=dev)
    out2, lse2 = trellis_attention_decode(q, pool, pt2, np_t, return_lse=True)
    ref2, rlse2 = _trellis_attention_ref(q, pool, pt2, np_t)
    assert _cosine_sim(out2, ref2) >= 0.9999
    assert (lse2 - rlse2).abs().max().item() <= 0.05

    # Sparse decode with empty page_table [B, 0] and positive num_blocks (sinks-only & tail-only)
    empty_pt = torch.empty((1, 0), dtype=torch.int32, device=dev)
    bi_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
    nb_pos = torch.tensor([4], dtype=torch.int32, device=dev)
    out_ep, lse_ep = trellis_attention_decode(
        q, pool, empty_pt, block_indices=bi_pos, num_blocks=nb_pos, sinks=sinks, return_lse=True
    )
    ref_ep, rlse_ep = _trellis_attention_ref(
        q, pool, empty_pt, block_indices=bi_pos, num_blocks=nb_pos, sinks=sinks
    )
    assert (out_ep == 0.0).all()
    assert torch.allclose(lse_ep, rlse_ep, atol=1e-4)
    assert torch.equal(out_ep, ref_ep)

    tk = torch.randn((1, 2, 16, 128), device=dev, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([11], dtype=torch.int32, device=dev)
    out_ept, lse_ept = trellis_attention_decode(
        q,
        pool,
        empty_pt,
        block_indices=bi_pos,
        num_blocks=nb_pos,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        return_lse=True,
    )
    ref_ept, rlse_ept = _trellis_attention_ref(
        q,
        pool,
        empty_pt,
        block_indices=bi_pos,
        num_blocks=nb_pos,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
    )
    assert _cosine_sim(out_ept, ref_ept) >= 0.9999
    assert (lse_ept - rlse_ept).abs().max().item() <= 1e-3


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_high_dynamic_range_fp16_and_bf16_freeze_decode() -> None:
    """High-dynamic-range FP16/BF16 inputs whose RHT exceeds FP16 range must stay finite."""
    dev = torch.device("cuda")
    pool_hi = TrellisKVPagePool.empty(2, 1, 256, page_tokens=16, key_bpw=4, value_bpw=4, device=dev)
    offsets = torch.arange(256, device=dev)
    w_idx = offsets // 32
    sel = torch.full_like(w_idx, _SIGNED_HADAMARD_MASK_256[0], dtype=torch.int64)
    for idx in range(1, 8):
        sel = torch.where(w_idx == idx, _SIGNED_HADAMARD_MASK_256[idx], sel)
    signs_256 = (2 * ((sel >> (offsets % 32)) & 1) - 1).to(torch.float32)

    k_fp16_hi = (
        (8192.0 * signs_256).view(1, 1, 1, 256).expand(1, 1, 16, 256).to(torch.float16).contiguous()
    )
    v_fp16_hi = k_fp16_hi.clone()
    freeze_trellis_kv_pages_(
        k_fp16_hi, v_fp16_hi, pool_hi, torch.tensor([0], dtype=torch.int32, device=dev)
    )
    assert torch.isfinite(pool_hi.key_scale[0]).all()
    assert torch.isfinite(pool_hi.value_scale[0]).all()
    assert (pool_hi.key_scale[0] > 0.0).all()

    k_bf16_ext = (
        (1e10 * signs_256).view(1, 1, 1, 256).expand(1, 1, 16, 256).to(torch.bfloat16).contiguous()
    )
    v_bf16_ext = (
        (1e-10 * signs_256).view(1, 1, 1, 256).expand(1, 1, 16, 256).to(torch.bfloat16).contiguous()
    )
    freeze_trellis_kv_pages_(
        k_bf16_ext, v_bf16_ext, pool_hi, torch.tensor([1], dtype=torch.int32, device=dev)
    )
    assert torch.isfinite(pool_hi.key_scale[1]).all()
    assert torch.isfinite(pool_hi.value_scale[1]).all()
    assert (pool_hi.key_scale[1] > 0.0).all()
    assert (pool_hi.value_scale[1] > 0.0).all()

    # Decode against the high-magnitude FP16 page with scaled query
    q_hi = (1e-4 * signs_256).view(1, 1, 1, 256).to(torch.float16).contiguous()
    pt_hi = torch.tensor([[0]], dtype=torch.int32, device=dev)
    np_hi = torch.tensor([1], dtype=torch.int32, device=dev)
    out_hi, lse_hi = trellis_attention_decode(q_hi, pool_hi, pt_hi, np_hi, return_lse=True)
    ref_hi, rlse_hi = _trellis_attention_ref(q_hi, pool_hi, pt_hi, np_hi)
    assert torch.isfinite(out_hi).all()
    assert torch.isfinite(lse_hi).all()
    assert _cosine_sim(out_hi, ref_hi) >= 0.999
    assert (lse_hi - rlse_hi).abs().max().item() <= 0.05


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_multi_gpu_non_current_device_preserves_device_state() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("Multi-GPU non-current device check requires >= 2 GPUs")
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    pool = TrellisKVPagePool.empty(8, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device=dev1)
    k, v = _make_structured_kv(4, 2, 64, 128, device=dev1, dtype=torch.bfloat16, seed=71)
    pids = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev1)
    freeze_trellis_kv_pages_(k, v, pool, pids)
    assert torch.cuda.current_device() == 0

    q = _make_peaky_query(k, 1, 8, 4, seed=72)
    pt = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev1)
    np_t = torch.tensor([4], dtype=torch.int32, device=dev1)
    tk = torch.randn((1, 2, 32, 128), device=dev1, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([17], dtype=torch.int32, device=dev1)
    sinks = torch.randn((8,), device=dev1, dtype=torch.float32)

    out, lse = trellis_attention_decode(
        q, pool, pt, np_t, tail_key=tk, tail_value=tv, tail_len=tl, sinks=sinks, return_lse=True
    )
    assert torch.cuda.current_device() == 0
    ref, rlse = _trellis_attention_ref(
        q, pool, pt, np_t, tail_key=tk, tail_value=tv, tail_len=tl, sinks=sinks
    )
    assert _cosine_sim(out, ref) >= 0.9999
    assert (lse - rlse).abs().max().item() <= 0.05

    # Failed validation on non-current device must restore current_device == 0
    with pytest.raises(ValueError, match="must have shape"):
        freeze_trellis_kv_pages_(k[:, :1], v, pool, pids)
    assert torch.cuda.current_device() == 0


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_invalid_ids_ignore_poisoned_page_zero() -> None:
    """Invalid page/block IDs must not propagate NaNs from uninitialized page 0."""
    dev = torch.device("cuda")
    pool = TrellisKVPagePool.empty(2, 2, 128, page_tokens=16, key_bpw=4, value_bpw=4, device=dev)
    pool.key_scale[0].fill_(float("nan"))
    pool.value_scale[0].fill_(float("nan"))

    k, v = _make_structured_kv(1, 2, 16, 128, device=dev, dtype=torch.bfloat16, seed=81)
    freeze_trellis_kv_pages_(k, v, pool, torch.tensor([1], dtype=torch.int32, device=dev))

    q = _make_peaky_query(k, 1, 8, 2, seed=82)
    tk = torch.randn((1, 2, 16, 128), device=dev, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([7], dtype=torch.int32, device=dev)

    def _assert_matches(
        page_table: torch.Tensor | None,
        num_pages: torch.Tensor | None = None,
        *,
        block_indices: torch.Tensor | None = None,
        num_blocks: torch.Tensor | None = None,
        with_tail: bool = False,
        lse_tol: float = 0.05,
    ) -> None:
        tail_kw = {"tail_key": tk, "tail_value": tv, "tail_len": tl} if with_tail else {}
        out, lse = trellis_attention_decode(
            q,
            pool,
            page_table,
            num_pages,
            block_indices=block_indices,
            num_blocks=num_blocks,
            return_lse=True,
            **tail_kw,
        )
        ref, rlse = _trellis_attention_ref(
            q,
            pool,
            page_table,
            num_pages,
            block_indices=block_indices,
            num_blocks=num_blocks,
            **tail_kw,
        )
        for tensor in (out, lse, ref, rlse):
            assert torch.isfinite(tensor).all()
        assert _cosine_sim(out, ref) >= 0.9999
        assert (lse - rlse).abs().max().item() <= lse_tol

    # Dense: invalid page IDs alongside valid page 1 + live tail, and tail-only with invalid page
    _assert_matches(
        torch.tensor([[-1, 1, 99]], dtype=torch.int32, device=dev),
        torch.tensor([3], dtype=torch.int32, device=dev),
        with_tail=True,
    )
    _assert_matches(
        torch.tensor([[-1]], dtype=torch.int32, device=dev),
        torch.tensor([1], dtype=torch.int32, device=dev),
        with_tail=True,
        lse_tol=1e-3,
    )
    # Sparse physical (blocks 4..5 live in page 1) and sparse logical (logical page 0 -> -1)
    _assert_matches(
        None,
        block_indices=torch.tensor([[-1, 4, 5, 99]], dtype=torch.int32, device=dev),
        num_blocks=torch.tensor([4], dtype=torch.int32, device=dev),
    )
    _assert_matches(
        torch.tensor([[-1, 1]], dtype=torch.int32, device=dev),
        block_indices=torch.tensor([[0, 4, 5, -1, 99]], dtype=torch.int32, device=dev),
        num_blocks=torch.tensor([5], dtype=torch.int32, device=dev),
        with_tail=True,
    )
